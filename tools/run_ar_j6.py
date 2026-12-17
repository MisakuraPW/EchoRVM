"""Gate and run the J6 decoder follow-up. Never inherit trained JD or JG parameters."""
import argparse
import copy
import csv
import gc
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from research_pipeline import ar_j6 as j6, ar_jd as jd
from research_pipeline.ar_natural_seg import NaturalVideos
from research_pipeline.artifacts import file_hash, mark_done, write_json, run_lock, verify_done
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_jd as prior, run_ar_joint_stream as parent
from tools.run_ar_jg import JD
from tools.run_ar_natural_seg import paired, pair_stats
from tools.run_patch8_stage_a import read, lock_selection
from utils.checkpoint import atomic_torch_save
from utils.final_temporal_data import _load_manifest

ROOT = parent.FS/'outputs_ar_j6'
PREV = prior.ROOT/'result'/JD
GIB = 1024**3


def plan(tag, smoke):
    cfg, templates, protocol, path = prior.plan(tag, smoke)
    stamps = read(PREV/'DONE.json')
    for key in ('protocol.json','timing.json','TEST_LOCK.json','decision.json','val.json','val_seg.csv'):
        if file_hash(PREV/key)!=stamps[key]:
            raise ValueError('JD not sealed')
    decision = read(PREV/'decision.json')
    metrics = read(PREV/'val.json')['metrics']
    anchor = protocol['source']['anchor']
    prev_lock = read(PREV/'TEST_LOCK.json')
    if (prev_lock['parent']!=protocol['source']['JS1'] or protocol['source']['epoch']!=4
            or read(PREV/'protocol.json')['source']!=protocol['source']
            or abs(parent.js.score(metrics['instant'],metrics['dice_mean'],anchor)-decision['J'])>1e-6
            or abs(metrics['dice_mean']-prev_lock['JD']['dice'])>1e-5):
        raise ValueError('Inconsistent parent replay')
    enabled = j6.eligible(metrics,anchor,decision,read(PREV/'timing.json'))
    protocol.update(eligible=enabled and protocol['eligible'], jd_val=metrics, jd_sha=prev_lock['JD']['sha256'],
        gate='JD misses only VAL patient Dice; J6 requires J<=1, real speedup, same EF and better Dice than JD',
        update='same decoder schedule as JD; plus alpha scalar lr=.001 wd=0',
        format='j6-f12-plus-alpha-ln6-v1',code=[file_hash(x) for x in (__file__,j6.__file__,jd.__file__)])
    return cfg,templates,protocol,path


def available():
    info = Path('/proc/meminfo').read_text().splitlines()
    free = int(next(x for x in info if x.startswith('MemAvailable:')).split()[1])*1024
    for a,b in [('memory.max','memory.current'),('memory/memory.limit_in_bytes','memory/memory.usage_in_bytes')]:
        limit, used = [Path('/sys/fs/cgroup')/k for k in (a,b)]
        if limit.exists() and used.exists() and limit.read_text().strip()!='max':
            free = min(free,int(limit.read_text())-int(used.read_text()))
    return free


@torch.no_grad()
def extract(net, sets, name):
    n,v = len(sets[0]),len(sets)
    total = n*v*2*(196*768*4+112*112)
    free = available()
    if total+8*GIB > free:
        raise MemoryError(f'Cannot fit J6 target cache {total} in {free} bytes')
    tokens = torch.empty((n,v,2,196,768),device='cpu')
    masks = torch.empty((n,v,2,112,112),device='cpu',dtype=torch.uint8)
    reader = j6.Reader(net.backbone)
    start = time.perf_counter()
    stats = []
    for j,data in enumerate(sets):
        if data.records != sets[0].records:
            raise ValueError('View mismatch')
        # No model tensors or full videos are sent to storage.
        loader = torch.utils.data.DataLoader(data,batch_size=12,num_workers=2,prefetch_factor=1,
                                             collate_fn=prior.identity)
        i, changes, clips, pad = 0,0,0,0
        for batch in loader:
            z = reader(batch)
            y = torch.stack([s['mask'] for s in batch])
            if not torch.isfinite(z).all() or y.min()<0 or y.max()>1:
                raise ValueError('Invalid cache')
            tokens[i:i+len(batch),j].copy_(z)
            masks[i:i+len(batch),j].copy_(y)
            changes += sum(s.get('source_start',0)>0 for s in batch)
            clips += sum(len(s['video'])//16 for s in batch)
            pad += sum(s['pad'] for s in batch)
            i += len(batch)
            if i%480==0 or i==n:
                t = time.perf_counter()-start
                print(name,j,i,n,'seconds',round(t,2),'ETA',round(t*((v*n)/(j*n+i)-1)),flush=True)
        if i!=n:
            raise ValueError('Wrong row count')
        stats.append(dict(patients=n,targets=n*2,shifted=changes,clips=clips,pad=pad))
    return (tokens,masks),dict(bytes=total,free_before=free,views=stats,seconds=time.perf_counter()-start)


def tune(head,cache):
    probes = []
    ix = jd.schedule(len(cache[0]),3,1)[:32]
    for micro in (8,16,32):
        model = copy.deepcopy(head)
        opt = j6.optimizer(model)
        torch.cuda.reset_peak_memory_stats()
        jd.update(model,opt,cache,ix,micro)
        if not model.alpha.grad.abs()>0 or not model.alpha.abs()>0 or not model.decoder.pos_embed.grad.norm()>0:
            raise ValueError('Missing alpha or position update')
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(5):
            jd.update(model,opt,cache,ix,micro)
        torch.cuda.synchronize()
        probes.append(dict(micro=micro,cases_s=5*len(ix)/(time.perf_counter()-start),
                           peak=torch.cuda.max_memory_allocated()))
        del model,opt
    return dict(micro=max(probes,key=lambda x:x['cases_s'])['micro'],probes=probes)


def fit(net,tr,val,dest,ckpt,protocol):
    head = net.seg.requires_grad_(True)
    last = ckpt/'last.pt'
    saved = torch.load(last,map_location='cpu',weights_only=False) if last.exists() else None
    if saved and saved['protocol']!=protocol:
        raise ValueError('Protocol changed')
    runtime = saved['runtime'] if saved else tune(head,tr)
    write_json(dest/'runtime.json',runtime)
    print('tune',runtime,flush=True)
    opt = j6.optimizer(head)
    history,bad,best = [],0,None
    if saved:
        history,bad,best = saved['history'],saved['bad'],saved['best']
        head.load_state_dict(saved['model'])
        opt.load_state_dict(saved['opt'])
    for epoch in range(len(history)+1,(1 if protocol['smoke'] else 18)+1):
        if bad>=5:
            break
        start = time.perf_counter()
        order = jd.schedule(len(tr[0]),3,epoch)
        total = 0.
        for step,ix in enumerate(order.split(32),1):
            loss,grad = jd.update(head,opt,tr,ix,runtime['micro'])
            total += float(loss)*len(ix)
            if step==1 or step%80==0:
                print('J6',epoch,step,float(loss),float(grad),float(head.alpha.grad),head.alpha.item(),flush=True)
        row = jd.validate(head,val)
        history.append(dict(epoch=epoch,train_loss=total/len(order),seconds=time.perf_counter()-start,
                            updates=step,alpha=head.alpha.item(),**row))
        print(history[-1],flush=True)
        if best is None or row['dice']>best['dice']:
            best = dict(epoch=epoch,dice=row['dice'],model=copy.deepcopy(head.state_dict()))
            bad = 0
        else:
            bad += 1
        atomic_torch_save(dict(protocol=protocol,runtime=runtime,history=history,bad=bad,
                               best=best,model=head.state_dict(),opt=opt.state_dict()),last)
        csv_rows(dest/'metrics.csv',history)
    head.load_state_dict(best['model'])
    csv_rows(dest/'metrics.csv',history)
    path = ckpt/'best.pt'
    if not path.exists():
        atomic_torch_save(dict(format=protocol['format'],parent=protocol['source']['JS1'],
                               model=net.state_dict(),epoch=best['epoch']),path)
    payload = torch.load(path,map_location='cpu',weights_only=False)
    if (payload['format']!=protocol['format'] or payload['epoch']!=best['epoch'] or
            any(not torch.equal(v.cpu(),payload['model'][k]) for k,v in net.state_dict().items())):
        raise ValueError('Export drift')
    return dict(epoch=best['epoch'],dice=best['dice'],sha256=file_hash(path),
                alpha=head.alpha.item(),trained_epochs=len(history))


def s0_pair(frames):
    path = prior.SOURCE/'val_seg.csv'
    if file_hash(path)!=read(prior.SOURCE/'DONE.json')[path.name]:
        raise ValueError('Wrong S0 archive')
    with path.open(encoding='utf-8-sig') as stream:
        ref = {(r['case'],int(r['f'])):r for r in csv.DictReader(stream)}
    out = []
    for r in frames:
        old = ref.pop((r['case'],r['f']))
        if any(int(old[k])!=int(r[k]) for k in ('t','nframes','pad')) or old['phase']!=r['phase']:
            raise ValueError('Different source frame or mask')
        out.append(dict(r,S0_dice=float(old['reference_dice']),S0_tp=int(old['reference_tp']),
                        S0_p=int(old['reference_p'])))
    if ref:
        raise ValueError('Missing reference traces')
    return out,pair_stats(out)


@torch.no_grad()
def endpoint(net,exp,cfg,templates,x,baseline,best,dest,protocol):
    net.eval().requires_grad_(False).zero_grad(set_to_none=True)
    if not torch.equal(parent.timed_stream([net],x,True)[0],baseline):
        raise ValueError('EF drift')
    timing = parent.benchmark(net,templates,x)
    write_json(dest/'timing.json',timing)
    if protocol['smoke']:
        return
    lock_selection(dest/'TEST_LOCK.json',dict(J6=best,source=protocol['source'],selection='VAL patient Dice'))
    cmp_path = prior.ROOT/'ckpt'/JD/'best.pt'
    if file_hash(cmp_path)!=protocol['jd_sha']:
        raise ValueError('JD checkpoint mismatch')
    previous = torch.load(cmp_path,weights_only=False,map_location='cpu')['model']
    for k,v in net.backbone.source.state_dict().items():
        if not torch.equal(v.cpu(),previous['backbone.'+k]):
            raise ValueError('Different frozen backbone')
    for k,v in net.ef.state_dict().items():
        if not torch.equal(v.cpu(),previous['ef.'+k]):
            raise ValueError('Different EF head')
    for split in ('val','test'):
        data = exp.val if split=='val' else parent.heldout(cfg,exp)
        current = parent.eval_rows(net,data,split+'/J6')
        tap,head = net.backbone,net.seg
        net.backbone = tap.source
        net.seg = copy.deepcopy(head.decoder)
        net.seg.load_state_dict({k[4:]:v for k,v in previous.items() if k.startswith('seg.')})
        comparator = parent.eval_rows(net,data,split+'/JD')
        net.backbone,net.seg = tap,head
        reports = lambda rows,kind:[r for r in rows if r['view']==kind]
        if reports(current,'ef')!=reports(comparator,'ef'):
            raise ValueError('EF predictions changed')
        metrics = parent.js.reduce(current,protocol['source']['anchor'])[0]
        prev = read(PREV/(split+'.json'))['metrics']
        frames,stats = paired(reports(comparator,'seg'),reports(current,'seg'))
        if abs(stats['all']['S0']-prev['dice_mean'])>1e-6 or abs(metrics['instant']-prev['instant'])>1e-6:
            raise ValueError('Unmatched JD baseline')
        def rename(item):
            return {k.replace('S0','JD').replace('S1','J6'):v for k,v in item.items()}
        record = dict(metrics=metrics,seg_vs_JD={k:rename(v) for k,v in stats.items()},
                      ef_identical_to_JD=True,coverage=data.stats())
        if split=='val':
            if abs(metrics['dice_mean']-best['dice'])>1e-5:
                raise ValueError('Cache mismatch')
            ref,other = s0_pair(frames)
            record['seg_vs_S0'] = {k.replace('S1','J6'):v for k,v in other.items()}
            table = []
            for row,row2 in zip(frames,ref,strict=True):
                table.append(dict(rename(row),**{k:v for k,v in row2.items() if k.startswith('S0_')}))
            csv_rows(dest/'val_seg.csv',table)
            faster = timing['shared']['all_ms'][0]<timing['two']['all_ms'][0]
            better = metrics['dice_mean']>prev['dice_mean']
            lock_selection(dest/'decision.json',dict(split='val',J=metrics['joint_score'],faster=faster,
                improved=better,candidate=faster and better and metrics['joint_score']<=1))
        else:
            metrics.pop('joint_score')
        print(split,metrics,flush=True)
        write_json(dest/(split+'.json'),record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('--tag',type=safe_name,required=True)
    args = p.parse_args()
    smoke = args.action=='smoke'
    cfg,templates,protocol,path = plan(args.tag,smoke)
    print('J6',protocol,flush=True)
    if args.action=='plan':
        return
    if not protocol['eligible']:
        raise ValueError('J6 excluded by JD VAL')
    tag = args.tag+('_smoke' if smoke else '')
    dest,ckpt = ROOT/'result'/tag,ROOT/'ckpt'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        ckpt.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(42)
        torch.set_num_threads(2)
        exp = parent.experiment(cfg)
        net = exp.model.eval().requires_grad_(False)
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'],strict=True)
        data = cfg['data']['seg_recipe']['data']
        manifest = _load_manifest(data['coverage_manifest'])
        limit = 32 if smoke else None
        tr = [jd.TrainViews(manifest,data['augmentation'],v,limit) for v in range(3)]
        val = NaturalVideos(manifest,'val',42,limit=limit)
        if (file_hash(data['coverage_manifest'])!=read(PREV/'protocol.json')['manifest']
                or (not smoke and (len(tr[0]),len(val))!=(7460,1288))):
            raise ValueError('Changed development population')
        lock_selection(dest/'protocol.json',protocol)
        i = next(i for i,c in enumerate(val.cases) if c['frames']>=128)
        x = val[i]['video'][None,:128].cuda()
        with torch.no_grad():
            before,masks = parent.timed_stream([net],x,True)
            net.backbone,net.seg = j6.Tap(net.backbone),j6.Exit(net.seg)
            net.eval()
            replay,z = parent.timed_stream([net],x,True)
            if not torch.equal(before,replay) or not torch.equal(masks,z):
                raise ValueError('Failed zero initialization replay')
        del masks,z
        frozen = jd.signature(net)
        dev,vinfo = extract(net,[val],'VAL')
        initial = jd.validate(net.seg,dev)
        if not smoke and abs(initial['dice']-read(prior.SOURCE/'val.json')['metrics']['dice_mean'])>1e-5:
            raise ValueError('Dense-cached baseline drift')
        train,tinfo = extract(net,tr,'TRAIN')
        if not smoke and tinfo['views']!=read(PREV/'cache.json')['train']['views']:
            raise ValueError('TRAIN view counts changed')
        write_json(dest/'cache.json',dict(train=tinfo,val=vinfo,initial=initial,frozen=frozen))
        best = fit(net,train,dev,dest,ckpt,protocol)
        del train,dev
        gc.collect()
        if jd.signature(net)!=frozen:
            raise ValueError('Frozen path changed')
        endpoint(net,exp,cfg,templates,x,before,best,dest,protocol)
        names = ['protocol.json','cache.json','runtime.json','metrics.csv','timing.json']
        if not smoke:
            names += ['TEST_LOCK.json','decision.json','val_seg.csv','val.json','test.json']
        mark_done(dest,names)


if __name__=='__main__':
    main()
