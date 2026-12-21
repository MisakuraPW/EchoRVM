"""T4: JR comparison with frozen segmentation-guided spatial pooling for EF only."""
import argparse
import copy
from functools import partial
import hashlib
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_jm, ar_je, ar_t4 as t4
from research_pipeline.artifacts import file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_t1 as base, run_ar_je as je, run_ar_jm as jm, run_ar_jn as jn
from tools.run_patch8_stage_a import read, lock_selection
from utils.checkpoint import atomic_torch_save

ROOT = je.parent.FS/'outputs_ar_t4'
COMMON = ['protocol.json','runtime.json','baseline.json','mirror.json','val.json','EInside.csv','EContour.csv']
FORMAL = COMMON + ['val_ef.csv','decision.json','TEST_LOCK.json','test.json','timing.json','training.png']


def plan(tag, smoke):
    cfg, p, path, bundle = jn.plan(tag, smoke)
    if p['sha256'] != base.JOD or p['source'] != 'JOD':
        raise ValueError('Not the initial JOD')
    del p['rho_lr']
    p['code'].extend(file_hash(f) for f in (__file__, t4.__file__, jn.__file__, base.__file__, base.t1.__file__))
    p.update(tag=tag, training='JA natural clean+A4 alternating seed42 FP32 AdamW C0 lr1e-5 wd.01, '
             'channel_gate lr.001 wd0; clip1; 32 patients, L1 pp, full retired mass',
             EInside='q = original decoder FG softmax pooled to 14x14',
             EContour='max3(q)-min3(q), not myocardial labels',
             descriptor='g+tanh(a)*sum(w*(z-g))/(1+sum(w)); pre-JF real native tubelets; repeat2',
             gate='JR M128/instant/last: any <=-.03 and all <=+.01 pp; first<=+.05; '
                  'M under50/50plus <=+.10/+.05. Identical segmentation, 128 p50<=1.15x. Lower instant first.')
    return cfg,p,path,bundle


@torch.no_grad()
def features(net, x, check=False):
    state = None
    seq = []
    for clip in x.split(16,1):
        out = net.backbone.stream_clip(clip,state)
        state = out['final_state']
        z = out['features']
        g, d = t4.pool(z,net.seg(z.flatten(0,1),14))
        if check and not torch.equal(z.repeat_interleave(2,1),out['frame_outputs']):
            raise ValueError('Not JA repeat2 descriptors')
        seq.append(torch.stack([g,*[d[k] for k in t4.ARMS]],2))
    return torch.stack(seq,1)


@torch.no_grad()
def tune(net, ds):
    x = ds[ds.lengths.index(max(ds.lengths))][None].cuda()
    trials = []
    for n in (4,8,16):
        torch.cuda.reset_peak_memory_stats()
        batch = x.expand(n,-1,-1,-1,-1).contiguous()
        features(net,batch)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(3):
            features(net,batch)
        torch.cuda.synchronize()
        trials.append(dict(batch=n,cases_s=3*n/(time.perf_counter()-start),peak=torch.cuda.max_memory_allocated()))
        del batch
    batch = max(trials,key=lambda r:r['cases_s'])['batch']
    return dict(batch=batch,trials=trials)


@torch.no_grad()
def extract(net, views, runtime, label):
    ds = views[0]
    shape = (len(ds),len(views),max(ds.lengths),8,3,384)
    size = int(np.prod(shape))*4
    if torch.cuda.mem_get_info()[0] < size + max(t['peak'] for t in runtime['trials']) + 2*2**30:
        raise RuntimeError('Not enough GPU room for bounded descriptors')
    torch.cuda.reset_peak_memory_stats()
    tokens = torch.zeros(shape,device='cuda',dtype=torch.float32)
    order = list(je.batches(ds.lengths,runtime['batch']))
    start = time.perf_counter()
    for v, data in enumerate(views):
        if data.cases is not ds.cases or data.lengths != ds.lengths:
            raise ValueError('Different patient exposure')
        loader = torch.utils.data.DataLoader(data,batch_sampler=order,num_workers=2,prefetch_factor=1)
        count = 0
        for step, (ids,x) in enumerate(zip(order,loader,strict=True)):
            z = features(net,x.cuda())
            if z.size(1) != ds.lengths[ids[0]] or not torch.isfinite(z).all():
                raise ValueError('Invalid frozen features')
            tokens[ids,v,:z.size(1)] = z
            count += len(ids)
            if step%32==0 or count==len(ds):
                elapsed = time.perf_counter()-start
                print(label,v,count,len(ds),round(elapsed,1),'s ETA',
                      round(elapsed*(len(views)*len(ds)/(v*len(ds)+count)-1)),flush=True)
    meta = dict(n=len(ds),views=len(views),real_clips=sum(ds.lengths),reads=sum(t-3 for t in ds.lengths),
                bytes=tokens.numel()*tokens.element_size(),peak=torch.cuda.max_memory_allocated(),
                seconds=time.perf_counter()-start)
    return dict(tokens=tokens,lengths=ds.lengths,info=meta,
                target=torch.tensor([float(c['ef']) for c in ds.cases],device='cuda'))


@torch.no_grad()
def validate(head, cache):
    y = np.full((len(cache['lengths']),5),np.nan)
    squared = cache['target'].new_zeros(2)
    for ids in je.batches(cache['lengths'],32):
        n = cache['lengths'][ids[0]]
        data = cache['tokens'][ids,0,:n]
        base_desc = data[...,0,:]
        z = t4.cached(head,data)
        squared[0] += base_desc.square().sum()
        squared[1] += (z[:,:,::2]-base_desc).square().sum()
        online = ar_je.Online(head,'all')
        reads = [online.push(c) for c in z.unbind(1)][3:]
        y[ids,:n-3] = torch.stack(reads,1).cpu().numpy()
    if not np.array_equal(np.isfinite(y).sum(1),np.array(cache['lengths'])-3):
        raise ValueError('Missing selection reads')
    metrics = je.metrics(y,cache['target'].cpu().numpy())
    a = head.channel_gate
    metrics.update(a_min=float(a.min()),a_median=float(a.median()),a_max=float(a.max()),
                   relative_l2=float((squared[1]/squared[0].clamp_min(1e-12)).sqrt()),
                   gain_abs=float(a.tanh().abs().mean()),gain_max=float(a.tanh().abs().max()))
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError('Nonfinite selection metrics')
    return metrics


def load(net, name, ckpt, lock):
    path = ckpt/(name+'.pt')
    if file_hash(path) != lock['sha256']:
        raise ValueError('Changed T4 checkpoint')
    state = torch.load(path,map_location='cpu',weights_only=True)
    if (state['source'],state['arm'],state['epoch']) != (base.JOD,name,lock['epoch']):
        raise ValueError('Wrong source or guided pooling')
    head = t4.attach(net.ef,name)
    head.load_state_dict(state['head'],strict=True)
    return head.eval().requires_grad_(False)


def fit(net, tr, val, name, dest, ckpt, p):
    head = t4.attach(net.ef,name).requires_grad_(True)
    head.history_type.requires_grad_(False)
    params = [v for v in head.parameters() if v.requires_grad]
    opt = torch.optim.AdamW([dict(params=[v for v in params if v is not head.channel_gate]),
                             dict(params=[head.channel_gate],lr=.001,weight_decay=0.)],
                            lr=1e-5,weight_decay=.01)
    last = ckpt/(name+'_last.pt')
    history,best,bad = [],None,0
    if last.exists():
        saved = torch.load(last,map_location='cpu',weights_only=False)
        if saved['protocol'] != p or saved['arm'] != name:
            raise ValueError('Resume source mismatch')
        head.load_state_dict(saved['head'])
        opt.load_state_dict(saved['opt'])
        history,best,bad = saved['history'],saved['best'],saved['bad']
    n = len(tr['lengths'])
    for epoch in range(len(history)+1,2 if p['smoke'] else 17):
        if bad >= 5:
            break
        start = time.perf_counter()
        order, phase = je.epoch_order(n,epoch)
        total = grad = 0.
        head.train()
        for step, ids in enumerate(order.split(32),1):
            lengths = [tr['lengths'][i] for i in ids.tolist()]
            x = t4.cached(head,tr['tokens'][ids,phase[ids],:max(lengths)])
            opt.zero_grad(set_to_none=True)
            loss = ar_je.patient_loss(head,x,lengths,tr['target'][ids],'all')
            loss.backward()
            if head.channel_gate.grad is None or any(v.grad is None for v in params):
                raise ValueError('Disconnected T4 path')
            grad += float(head.channel_gate.grad.norm())
            norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(ids)
            if step==1 or step%80==0:
                print(name,epoch,step,loss.item(),norm.item(),'gate_grad_sum',grad,flush=True)
        if not grad > 0:
            raise ValueError('No gate gradient')
        train_time = time.perf_counter()-start
        metrics = validate(head.eval(),val)
        history.append(dict(epoch=epoch,loss=total/n,gate_grad_sum=grad,train_seconds=train_time,
                            order_sha=hashlib.sha256(order.numpy().tobytes()+phase.numpy().tobytes()).hexdigest(),
                            seconds=time.perf_counter()-start,updates=step,augmented=int(phase.sum()),**metrics))
        print(name,history[-1],flush=True)
        if best is None or metrics['M'] < best['M']:
            best = dict(epoch=epoch,M=metrics['M'],head=copy.deepcopy(head.state_dict()))
            bad = 0
        else:
            bad += 1
        atomic_torch_save(dict(protocol=p,arm=name,head=head.state_dict(),opt=opt.state_dict(),
                               history=history,best=best,bad=bad),last)
        csv_rows(dest/(name+'.csv'),history)
    csv_rows(dest/(name+'.csv'),history)
    path = ckpt/(name+'.pt')
    if not path.exists():
        atomic_torch_save(dict(source=base.JOD,arm=name,epoch=best['epoch'],head=best['head']),path)
    lock = dict(epoch=best['epoch'],M=best['M'],epochs=len(history),sha256=file_hash(path))
    restored = load(net,name,ckpt,lock)
    if not restored.channel_gate.abs().max()>0 or any(
            not torch.equal(v,best['head'][k].to(v.device)) for k,v in restored.state_dict().items()):
        raise ValueError('Gate or export mismatch')
    return lock


def train(net, tr, va, aug, p, dest, ckpt):
    views = [je.Prefix(tr,192),je.Prefix(tr,192,aug)]
    runtime = tune(net,views[0])
    print('tune',runtime,flush=True)
    write_json(dest/'runtime.json',runtime)
    val = extract(net,[je.Prefix(va,128)],runtime,'val')
    cache = extract(net,views,runtime,'train')
    old = read(jn.jr.JA/'baseline.json')['train']
    if not p['smoke'] and any(cache['info'][k]!=old[k] for k in ('n','real_clips','reads','views')):
        raise ValueError('Different JA exposure')
    write_json(dest/'baseline.json',dict(train=cache['info'],val=val['info']))
    return {k:fit(net,cache,val,k,dest,ckpt,p) for k in t4.ARMS}


def standalone(net, head):
    model = copy.deepcopy(net)
    model.ef = head
    return t4.Live(model.eval())


@torch.no_grad()
def mirror(net, heads, x):
    cache = features(net,x,check=True)
    reference = ar_jm.Live(net)
    zero = {k:standalone(net,t4.attach(net.ef,k)) for k in heads}
    streams = {k:standalone(net,h) for k,h in heads.items()}
    offline = {k:ar_je.Online(h,'all') for k,h in heads.items()}
    errors = {k:0. for k in heads}
    count = 0
    for i, clip in enumerate(x.split(16,1)):
        seg, jr = reference.push(clip)
        count += int(jr is not None)
        for k,h in heads.items():
            old, plain = zero[k].push(clip)
            masks, y = streams[k].push(clip)
            cached = offline[k].push(t4.cached(h,cache[:,i]))
            if not torch.equal(seg,old) or not torch.equal(seg,masks):
                raise ValueError('Mask drift')
            if any((pred is None)!=(jr is None) for pred in (plain,y,cached)):
                raise ValueError('Premature EF')
            if jr is not None:
                if not torch.equal(plain,jr):
                    raise ValueError('Zero gate vs same JR head')
                torch.testing.assert_close(y,cached,atol=1e-4,rtol=0)
                errors[k] = max(errors[k],float((y-cached).abs().max()))
                if streams[k].storage() != 7940:
                    raise ValueError('Unbounded live cache')
    if not count:
        raise ValueError('No qualified readouts')
    return dict(reads=count, zero_JR_bitwise=True, max_abs_pp=errors, mask_disagreements=0,live_bytes=7940)


@torch.no_grad()
def measure(net, heads, x):
    streams = {'JR':ar_jm.Live(net), **{k:standalone(net,h) for k,h in heads.items()}}
    names = list(streams)
    times = {k:[] for k in names}
    peaks = {k:[] for k in names}
    for i in range(23):
        j = i%len(names)
        for k in names[j:]+names[:j]:
            stream = streams[k]
            stream.reset()
            trace, mem = [], []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = torch.cuda.memory_allocated()
            for clip in x.split(16,1):
                t = time.perf_counter()
                masks,y = stream.push(clip)
                torch.cuda.synchronize()
                trace.append((time.perf_counter()-t)*1000)
                if masks.numel()!=16*112*112 or (y is None)!=(len(trace)<4):
                    raise ValueError('Incomplete dense outputs')
                mem.append(stream.storage())
                del masks,y
            if i>=3:
                times[k].append(trace)
                peaks[k].append(torch.cuda.max_memory_allocated()-start)
            if mem[-1]!=7940:
                raise ValueError('Storage changed')
    return {k:dict(je.summarize_times(times[k],mem),peak_increment_bytes=max(peaks[k])) for k in names}


def run(cfg, p, path, bundle, dest, ckpt):
    smoke = p['smoke']
    torch.manual_seed(42)
    torch.set_num_threads(2)
    exp = jm.experiment(cfg)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net = exp.model.cuda().eval().requires_grad_(False)
    je.jod.jo.load_net(net,path)
    mp = cfg['data']['ef_recipe']['data']['manifest']
    manifest = je._load_manifest(mp)
    tr,va = [manifest[k][:32 if smoke else None] for k in ('train','val')]
    if ('test' in manifest or len({c['patient'] for c in tr+va})!=len(tr)+len(va)
            or (not smoke and (len(tr),len(va))!=(7427,1279))):
        raise ValueError('Wrong development population')
    aug, per_frame, preset = je.build_echo_augment_config(cfg['data']['seg_recipe']['data']['augmentation'],112)
    p.update(frozen=je.signature(net),manifest=file_hash(mp),augmentation=preset)
    prior = read(jn.jr.JA/'protocol.json')
    if per_frame or any(p[k]!=prior[k] for k in ('frozen','manifest','augmentation')):
        raise ValueError('Not JA inputs')
    lock_selection(dest/'protocol.json',p)
    lock = dest/'TEST_LOCK.json'
    if smoke and lock.exists():
        raise ValueError('Smoke/formal collision')
    locks = read(lock)['heads'] if lock.exists() else train(net,tr,va,aug,p,dest,ckpt)
    heads = {k:load(net,k,ckpt,locks[k]) for k in t4.ARMS}
    if je.signature(net)!=p['frozen'] or any(v.grad is not None for v in net.parameters()):
        raise ValueError('JOD changed')
    net.cpu()
    torch.cuda.empty_cache()
    stream = ar_jm.load(bundle,'cuda')
    frozen = je.signature(stream)
    x = jm.frames(next(c for c in manifest['train'] if c['frames']>=192),0,192)[None].cuda()
    write_json(dest/'mirror.json',mirror(stream,heads,x))
    timing = None
    if not smoke:
        base.plot(dest,locks,arms=t4.ARMS)
        lock_selection(lock,dict(JR=p['JR']['JR'],heads=locks))
        if not (dest/'timing.json').exists():
            write_json(dest/'timing.json',measure(stream,heads,x[:,:128]))
        timing = read(dest/'timing.json')
    anchor = cfg['stages'][0]['anchor']
    if not (dest/'val.json').exists():
        base.evaluate(stream,heads,exp.val,anchor,dest,'val',locks,smoke,
                      encode_heads=t4.encode_heads,decide=partial(t4.decision,timing=timing))
    if not smoke:
        base.formal_test(cfg,exp,stream,heads,anchor,dest,locks,ckpt,arms=t4.ARMS,encode_heads=t4.encode_heads)
    if frozen!=je.signature(stream):
        raise ValueError('JR changed')
    mark_done(dest,COMMON if smoke else FORMAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',type=safe_name,required=True)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    tag = args.tag + ('_smoke' if smoke else '')
    cfg,p,path,bundle = plan(tag,smoke)
    if args.action=='plan':
        print(p)
        return
    dest,ckpt = ROOT/'result'/tag,ROOT/'ckpt'/tag
    with run_lock(dest):
        if not verify_done(dest):
            run(cfg,p,path,bundle,dest,ckpt)
        elif read(dest/'protocol.json')['smoke']!=smoke:
            raise ValueError('Smoke/formal collision')
        if not smoke:
            base.archive(dest,FORMAL)


if __name__=='__main__':
    main()
