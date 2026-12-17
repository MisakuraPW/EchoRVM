"""JG: a 64-parameter correction inside the frozen shared EF readout."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_jg as jg
from research_pipeline.artifacts import file_hash, write_json, run_lock, mark_done, verify_done
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_jd as jd
from tools import run_ar_joint_stream as parent
from tools.ar_rolling_stats import paired
from tools.run_ar_rolling import frames, opaque
from tools.run_patch8_stage_a import read, lock_selection
from utils.checkpoint import atomic_torch_save
from utils.final_temporal_data import _load_manifest, build_manifest

ROOT = parent.FS/'outputs_ar_jg'
JD = 'ar_jd_20261217'


def plan(tag, smoke):
    cfg, templates, p, path = jd.plan(tag, smoke)
    directory = jd.SOURCE
    source = 'JS1'
    if p['eligible']:
        root = jd.ROOT/'result'/JD
        stamps = read(root/'DONE.json')
        for k in ('decision.json', 'TEST_LOCK.json', 'val.json', 'timing.json'):
            if file_hash(root/k) != stamps[k]:
                raise ValueError('Unsealed JD')
        if read(root/'decision.json')['candidate']:
            directory, source = root, 'JD'
            path = jd.ROOT/'ckpt'/JD/'best.pt'
            lock = read(root/'TEST_LOCK.json')
            if lock['parent'] != p['source']['JS1'] or file_hash(path) != lock['JD']['sha256']:
                raise ValueError('Parent drift')
    protocol = dict(source=source, sha256=file_hash(path), smoke=smoke,
                    code=[file_hash(__file__), file_hash(jg.__file__)],
                    inputs='0:16:min(128,T), native soft area top/bottom four of 32, C0 h',
                    train='AdamW .003 wd .01 128 patients FP32 seed42, patient mean L1 pp',
                    selection='minimum VAL instant MAE reads 2-5; earliest, 20 epochs patience5',
                    gate='VAL instant delta <= -.03, >=50 <=+.05, <50 <=+.10, mean5 <=+.05 pp',
                    reference=read(directory/'val.json')['metrics'], anchor=p['source']['anchor'])
    return cfg, templates, protocol, path, directory


def signature(net):
    h = hashlib.sha256()
    for k, v in net.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def real_length(case):
    n = min(128, case['frames']//16*16)
    if n < 64:
        raise ValueError('Not EF eligible')
    return n


class Videos(torch.utils.data.Dataset):
    def __init__(self, cases):
        self.cases = cases

    def __getitem__(self, i):
        c = self.cases[i]
        if Path(c['path']).stat().st_mtime_ns != c['source_mtime_ns']:
            raise ValueError('Source changed')
        return frames(c, 0, real_length(c))

    def __len__(self):
        return len(self.cases)


@torch.no_grad()
def tune(net, cases):
    one = next(c for c in cases if real_length(c) == 128)
    x = frames(one, 0, 128)[None].cuda()
    speeds = {}
    for batch in (4, 8, 16):
        xb = x.expand(batch,-1,-1,-1,-1).contiguous()
        jg.stream(net, xb, route='cache')
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(3):
            jg.stream(net, xb, route='cache')
        torch.cuda.synchronize()
        speeds[str(batch)] = batch*3/(time.perf_counter()-start)
    return dict(batch=int(max(speeds, key=speeds.get)), cases_s=speeds)


@torch.no_grad()
def extract(net, cases, runtime, name):
    start = time.perf_counter()
    groups = {}
    for i,c in enumerate(cases):
        groups.setdefault(real_length(c), []).append(i)
    batches = [indices[j:j+runtime['batch']] for indices in groups.values()
               for j in range(0, len(indices), runtime['batch'])]
    videos = Videos(cases)
    loader = torch.utils.data.DataLoader(videos, batch_sampler=batches, num_workers=2, prefetch_factor=1)
    n = len(cases)
    h = torch.zeros(n,5,64,device='cuda')
    g = torch.zeros(n,5,device='cuda')
    y = torch.zeros_like(g)
    valid = torch.zeros_like(g, dtype=torch.bool)
    seen = 0
    for j, (ix, x) in enumerate(zip(batches, loader, strict=True)):
        pooled, area, old = jg.stream(net, x.cuda(), route='cache')
        count = pooled.size(1)
        h[ix,:count], g[ix,:count], y[ix,:count] = pooled, area, old
        valid[ix,:count] = True
        seen += len(ix)
        if j%40 == 0 or seen == n:
            torch.cuda.synchronize()
            t = time.perf_counter()-start
            print(name, seen, n, round(t, 2), 's ETA', round(t*(n/seen-1)), flush=True)
    if valid.sum(1).tolist() != [real_length(c)//16-3 for c in cases]:
        raise ValueError('Invalid read count')
    torch.testing.assert_close(net.ef.regress(h).squeeze(-1)[valid]*100,y[valid],atol=.0001,rtol=0)
    return dict(h=h,g=g,base=y,valid=valid,target=torch.tensor([float(c['ef']) for c in cases],device='cuda'))


def prediction(model, net, cache):
    return model(net.ef.regress,cache['h'],cache['g'])


def replay(cases, cache, folder, source, smoke=False):
    path = folder/'val_ef.csv'
    if file_hash(path) != read(folder/'DONE.json')[path.name]:
        raise ValueError('Unsealed parent VAL rows')
    with path.open(encoding='utf-8-sig') as f:
        lookup = {r['case']:r for r in csv.DictReader(f)}
    ids = [opaque(c['patient']) for c in cases if real_length(c)==128]
    if not ids or not set(ids)<=set(lookup) or (not smoke and (len(ids)!=1131 or set(ids)!=set(lookup))):
        raise ValueError('Mismatch in parent cases')
    reference = np.array([[float(lookup[k][f'{source}_{t}']) for t in range(64,129,16)] for k in ids])
    labels = np.array([float(lookup[k]['target']) for k in ids])
    use = cache['valid'][:,4]
    np.testing.assert_allclose(labels,cache['target'][use].cpu().numpy(),atol=1e-5,rtol=0)
    actual = cache['base'][use].cpu().numpy()
    np.testing.assert_allclose(reference,actual,atol=.001,rtol=0)
    return dict(n=len(ids),max_difference_pp=float(np.max(np.abs(reference-actual))))


@torch.no_grad()
def metrics(pred, cache):
    keep = cache['valid'][:,4]
    err = pred[keep]-cache['target'][keep,None]
    return dict(instant=float(err[:,1:].abs().mean()),mean5=float(err.mean(1).abs().mean()),
                first=float(err[:,0].abs().mean()),bias=float(err[:,1:].mean()))


def fit(net, model, tr, val, dest, ckpt, protocol):
    opt = torch.optim.AdamW([model.v],lr=.003,weight_decay=.01)
    history, bad, best = [], 0, None
    last = ckpt/'last.pt'
    if last.exists():
        state = torch.load(last,map_location='cpu',weights_only=False)
        if state['protocol'] != protocol:
            raise ValueError('Changed JG inputs')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        history, bad, best = state['history'], state['bad'], state['best']
    for epoch in range(len(history)+1, (1 if protocol['smoke'] else 20)+1):
        if bad >= 5:
            break
        start = time.perf_counter()
        order = torch.randperm(len(tr['g']),generator=torch.Generator().manual_seed(42+epoch))
        total = 0.
        for step, ix in enumerate(order.split(128),1):
            opt.zero_grad(set_to_none=True)
            y = model(net.ef.regress,tr['h'][ix],tr['g'][ix])
            loss = jg.patient_mean((y-tr['target'][ix,None]).abs(),tr['valid'][ix]).mean()
            loss.backward()
            if not torch.isfinite(model.v.grad).all():
                raise ValueError('Nonfinite gradient')
            opt.step()
            total += float(loss)*len(ix)
            if epoch==1 and step==1:
                print('update 1', float(loss), float(model.v.grad.norm()), float(model.v.norm()), flush=True)
                if not model.v.grad.norm()>0 or not model.v.norm()>0:
                    raise ValueError('Disconnected v')
        row = metrics(prediction(model,net,val),val)
        history.append(dict(epoch=epoch,train_loss=total/len(order),seconds=time.perf_counter()-start,
                            norm=float(model.v.norm()),updates=step,**row))
        print(history[-1],flush=True)
        if best is None or row['instant'] < best['instant']:
            best = dict(epoch=epoch,instant=row['instant'],v=model.v.detach().cpu().clone())
            bad = 0
        else:
            bad += 1
        atomic_torch_save(dict(protocol=protocol,history=history,bad=bad,best=best,
                               model=model.state_dict(),opt=opt.state_dict()),last)
        csv_rows(dest/'metrics.csv',history)
    csv_rows(dest/'metrics.csv',history)
    with torch.no_grad():
        model.v.copy_(best['v'])
    final = ckpt/'best.pt'
    if not final.exists():
        atomic_torch_save(dict(source=protocol['sha256'],epoch=best['epoch'],model=model.state_dict()),final)
    data = torch.load(final,map_location='cpu',weights_only=False)
    if (data['source']!=protocol['sha256'] or data['epoch']!=best['epoch']
            or any(not torch.equal(v.cpu(),data['model'][k]) for k,v in model.state_dict().items())):
        raise ValueError('Export mismatch')
    return dict(sha256=file_hash(final),epoch=best['epoch'],instant=best['instant'],epochs=len(history))


@torch.no_grad()
def benchmark(net, model, video):
    result = {}
    for name, route in [('original',None), ('JG',model)]:
        for _ in range(3):
            jg.stream(net,video,route=route,times=[])
        times = []
        torch.cuda.reset_peak_memory_stats()
        for _ in range(20):
            t = []
            jg.stream(net,video,route=route,times=t)
            times.append(t)
        ts = np.array(times)
        pct = lambda x:np.percentile(x,[50,95]).tolist()
        result[name] = dict(all_ms=pct(ts.sum(1)),update_ms=pct(ts[:,4:]),
                            first_ef_ms=pct(ts[:,3]),peak_allocated=torch.cuda.max_memory_allocated())
    result['method'] = 'Batch1 FP32 synchronized L16. Repeated dense masks + EF. No IO, 3 warmups, 20 repeats.'
    result['extra_fifo_bytes'] = 32*4
    return result


@torch.no_grad()
def check(net, model, video):
    a,b = [],[]
    y = jg.stream(net,video,masks=a)
    z = jg.stream(net,video,route=model,masks=b)
    h,g,original = jg.stream(net,video,route='cache')
    if any(not torch.equal(x,v) for x,v in zip(a,b,strict=True)) or len(a)!=8:
        raise ValueError('Mask drift')
    torch.testing.assert_close(y,original,rtol=0,atol=.0001)
    torch.testing.assert_close(z,model(net.ef.regress,h,g),rtol=0,atol=.0001)
    for i in range(5):
        prefix = jg.stream(net,video[:,:64+16*i],route=model)
        torch.testing.assert_close(prefix,z[:,:i+1],rtol=0,atol=.0001)
    return dict(masks_identical=128,causal_reads=5)


@torch.no_grad()
def endpoint(net, model, cases, cache, folder, split, dest, protocol):
    y = cache['target'].double().cpu().numpy()
    a = prediction(model,net,cache).double().cpu().numpy()
    b = cache['base'].double().cpu().numpy()
    g = cache['g'].double().cpu().numpy()
    counts = cache['valid'].sum(1).cpu().numpy()
    full = counts==5
    if (len(cases),int(full.sum())) != ((1279,1131) if split=='val' else (1267,1104)):
        raise ValueError('Unexpected read coverage')
    old = read(folder/(split+'.json'))['metrics']
    stamps = read(folder/'DONE.json')
    if stamps[split+'.json'] != file_hash(folder/(split+'.json')):
        raise ValueError('Unsealed reference')
    def features(pred):
        e = pred-y[:,None]
        return np.column_stack([abs(e),e,abs(e[:,1:]).mean(1),abs(e.mean(1)),e[:,1:].mean(1)])
    keys = [f'{k}_{t}' for k in ('mae','bias') for t in range(64,129,16)]+['instant','mean5','bias_instant']
    groups = {}
    for key, flag in [('all',full),('under40',y<40),('40to50',(y>=40)&(y<50)),
                      ('under50',y<50),('50plus',y>=50)]:
        use = full & flag
        pairs = paired(features(a)[use],features(b)[use])
        groups[key] = dict(n=int(use.sum()),**{k:dict(JG=j,parent=p,delta=d,lo=lo,hi=hi)
                                               for k,(j,p,d,lo,hi) in zip(keys,pairs,strict=True)})
    for k, old_key in [('instant','instant'),('mean5','mae_pp'),('mae_64','mae_64')]:
        if abs(groups['all'][k]['parent']-old[old_key])>.0001:
            raise ValueError('Parent drift: '+k)
    valid = np.arange(5)[None,:]<counts[:,None]
    def eligible(e):
        return dict(first=float(abs(e[:,0]).mean()),patient_mean_abs=float(((abs(e)*valid).sum(1)/counts).mean()))
    report = dict(groups=groups,all_eligible=dict(n=len(cases),reads=int(counts.sum()),updates=int(counts.sum()-len(y)),
                  JG=eligible(a-y[:,None]),parent=eligible(b-y[:,None])),
                  unchanged_seg=dict(dice=old['dice_mean'],global_dice=old['dice_global_mean'],
                                     source_sha256=protocol['sha256'],result_hash=stamps[split+'.json']))
    if split=='val':
        csv_rows(dest/'val_reads.csv',[dict(case=opaque(c['patient']),end=64+16*t,
                 reads=int(counts[i]),target=y[i],parent=b[i,t],JG=a[i,t],g=g[i,t])
                 for i,c in enumerate(cases) for t in range(counts[i])])
        report['joint_score'] = parent.js.score(groups['all']['instant']['JG'],old['dice_mean'],protocol['anchor'])
    write_json(dest/(split+'.json'),report)
    print(split,groups['all']['instant'],flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('--tag',type=safe_name,required=True)
    args = p.parse_args()
    smoke = args.action=='smoke'
    cfg, templates, protocol, path, folder = plan(args.tag,smoke)
    print('JG',protocol,flush=True)
    if args.action=='plan':
        return
    tag = args.tag+('_smoke' if smoke else '')
    dest, ckpt = ROOT/'result'/tag,ROOT/'ckpt'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        ckpt.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(42)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        manifest_path = cfg['data']['ef_recipe']['data']['manifest']
        manifest = _load_manifest(manifest_path)
        tr, va = [manifest[k][:(32 if smoke else None)] for k in ('train','val')]
        dev = {c['patient'] for c in tr+va}
        if ('test' in manifest or len(dev)!=len(tr)+len(va) or
                (not smoke and (len(tr),len(va))!=(7427,1279))):
            raise ValueError('Incorrect development population')
        from tools.run_ar_t2 import load_net
        net = load_net(dict(source='JS1'),path,templates[1])
        protocol.update(frozen=signature(net),manifest=file_hash(manifest_path))
        lock_selection(dest/'protocol.json',protocol)
        runtime = tune(net,tr)
        write_json(dest/'runtime.json',runtime)
        print('Throughput',runtime,flush=True)
        train = extract(net,tr,runtime,'train')
        val = extract(net,va,runtime,'val')
        model = jg.Readout(train['g'],train['valid'])
        if sum(p.numel() for p in model.parameters())!=64 or any(p.requires_grad for p in net.parameters()):
            raise ValueError('Wrong trainable set')
        x = frames(next(c for c in va if real_length(c)==128),0,128)[None].cuda()
        with torch.no_grad():
            delta = float((prediction(model,net,val)-val['base'])[val['valid']].abs().max())
            if delta>.0001:
                raise ValueError('Zero initialization mismatch')
        write_json(dest/'baseline.json',dict(max_difference=delta,train_n=len(tr),
                   parent_replay=replay(va,val,folder,protocol['source'],smoke),
                   train_reads=int(train['valid'].sum()),mu=float(model.mu),sigma=float(model.sigma),
                   val=metrics(val['base'],val)))
        best = fit(net,model,train,val,dest,ckpt,protocol)
        if signature(net)!=protocol['frozen'] or any(p.grad is not None for p in net.parameters()):
            raise ValueError('Frozen path changed')
        audit = check(net,model,x)
        timing = benchmark(net,model,x)
        timing['archived_two_ms'] = read(folder/'timing.json')['two']['all_ms']
        write_json(dest/'timing.json',dict(**timing,**audit))
        names = ['protocol.json','runtime.json','timing.json','metrics.csv','baseline.json']
        if smoke:
            mark_done(dest,names)
            return
        lock_selection(dest/'TEST_LOCK.json',dict(parent=protocol['sha256'],JG=best))
        stats = endpoint(net,model,va,val,folder,'val',dest,protocol)
        if abs(stats['groups']['all']['instant']['JG']-best['instant'])>.00001:
            raise ValueError('VAL lock mismatch')
        lock_selection(dest/'decision.json',dict(candidate=jg.gate(stats['groups']),split='val',
                       joint_score=stats['joint_score']))
        test = build_manifest(Path(manifest['root']),seed=cfg['data']['seed'],recent_frames=64,
                              local_frames=16,max_prefix=0,splits=('test',),minimum_frames=64)['test']
        if dev.intersection(c['patient'] for c in test) or len({c['patient'] for c in test})!=len(test):
            raise ValueError('Split leakage')
        cache = extract(net,test,runtime,'test')
        endpoint(net,model,test,cache,folder,'test',dest,protocol)
        mark_done(dest,names+['TEST_LOCK.json','decision.json','val.json','val_reads.csv','test.json'])


if __name__=='__main__':
    main()
