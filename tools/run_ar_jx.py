"""Single-pass covariance readout. No adaptation of C0, segmentation, or backbone."""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_jx as jx
from research_pipeline.artifacts import file_hash,mark_done,run_lock,verify_done,write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_je as je, run_ar_jg as jg, run_ar_jp as jp
from tools.run_ar_joint_stream import benchmark,experiment,js
from tools.run_ar_rolling import opaque,frames
from tools.run_patch8_stage_a import read,lock_selection
from utils.final_temporal_data import _load_manifest,build_manifest

ROOT = je.parent.FS/'outputs_ar_jx'


def plan(tag,smoke):
    cfg,templates,p,folder,path = je.plan(tag,smoke)
    prior = jp.ROOT/'result/ar_jp_20261217'
    if not verify_done(jp.JE) or not verify_done(prior):
        raise ValueError('Wait for JE and JP seals')
    ef = read(jp.JE/'protocol.json')
    if p['sha256']!=ef['sha256'] or p['source']!=ef['source']:
        raise ValueError('Changed base')
    protocol = dict(source=p['source'],sha256=p['sha256'],smoke=smoke,
        code=[file_hash(k) for k in (__file__,jx.__file__,je.__file__,jg.__file__)],
        update='only gamma[64], AdamW .003 wd .01 seed42 batch128, 20 epochs patience5',
        data='origin 0, TRAIN mature reads through 192, FP32 complete clips only; scale by patient-balanced TRAIN RMS',
        select='earliest minimum natural VAL M (80:16:128), no TEST selection',
        gate='M -0.03, under50 M -0.10, high M and first and mean5 loss <=.05; faster than dual; masks unchanged')
    return cfg,templates,protocol,folder,path


@torch.no_grad()
def tune(net,data):
    x = data[data.lengths.index(max(data.lengths))][None].cuda()
    trials = []
    for b in (4,8,16):
        xb = x.expand(b,-1,-1,-1,-1).contiguous()
        torch.cuda.reset_peak_memory_stats()
        jx.stream(net,xb,extract=True)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(2):
            jx.stream(net,xb,extract=True)
        torch.cuda.synchronize()
        trials.append(dict(batch=b,cases_s=2*b/(time.perf_counter()-t),peak=torch.cuda.max_memory_allocated()))
    return dict(batch=max(trials,key=lambda r:r['cases_s'])['batch'],trials=trials)


@torch.no_grad()
def extract(net,data,runtime,split):
    n,width = len(data),max(data.lengths)-3
    h = torch.zeros((n,width,64),device='cuda')
    r = torch.zeros_like(h)
    base = torch.zeros((n,width),device='cuda')
    valid = torch.zeros_like(base,dtype=torch.bool)
    order = list(je.batches(data.lengths,runtime['batch']))
    loader = torch.utils.data.DataLoader(data,batch_sampler=order,num_workers=2,prefetch_factor=1)
    start,count = time.perf_counter(),0
    for j,(idx,x) in enumerate(zip(order,loader,strict=True)):
        a,b,y = jx.stream(net,x.cuda(),extract=True)
        m = data.lengths[idx[0]]-3
        h[idx,:m],r[idx,:m],base[idx,:m] = a,b,y
        valid[idx,:m] = True
        count += len(idx)
        if j%16==0 or count==len(data):
            torch.cuda.synchronize()
            t = time.perf_counter()-start
            print(split,count,n,round(t,1),'ETA',round(t*(n/count-1)),flush=True)
    if valid.sum(1).tolist()!=[t-3 for t in data.lengths] or not torch.isfinite(r).all():
        raise ValueError('Invalid cache')
    torch.testing.assert_close(net.ef.regress(h).squeeze(-1)[valid]*100,base[valid],rtol=0,atol=.0001)
    info = dict(patients=n,reads=int(valid.sum()),seconds=time.perf_counter()-start,bytes=h.numel()*8+base.numel()*5)
    return dict(h=h,g=r,base=base,valid=valid,target=torch.tensor([float(c['ef']) for c in data.cases],device='cuda'),
                info=info)


def first_five(cache):
    return {k:cache[k][:,:5] for k in ('h','g','base','valid')} | dict(target=cache['target'])


@torch.no_grad()
def replay(net,model,x):
    masks,audit = [],[]
    a = jx.stream(net,x,masks=masks)
    b = jx.stream(net,x,model,masks=audit)
    if not all(torch.equal(u,v) for u,v in zip(masks,audit,strict=True)):
        raise ValueError('Mask drift')
    h,r,base = jx.stream(net,x,extract=True)
    torch.testing.assert_close(a,base,atol=0,rtol=0)
    torch.testing.assert_close(b,model(net.ef.regress,h,r),atol=.0001,rtol=0)
    return dict(identical_masks=x.size(1),reads=b.size(1))


@torch.no_grad()
def timing(net,templates,model,x):
    result = benchmark(net,templates,x)
    result['replay'] = replay(net,model,x)
    for name,route in [('parent',None),('JX',model)]:
        for _ in range(3):
            jx.stream(net,x,route,timing=[])
        values = []
        for _ in range(20):
            ts = []
            jx.stream(net,x,route,timing=ts)
            ms,live = zip(*ts)
            if len(set(live[3:]))!=1:
                raise ValueError('Growing cache')
            values.append(ms)
        result[name] = je.summarize_times(values,list(live))
    if result['JX']['live_bytes'][-1]-result['parent']['live_bytes'][-1]!=128:
        raise ValueError('Unexpected persistent storage')
    return result


@torch.no_grad()
def report(net,model,cache,cases,folder,split,anchor,dest):
    valid = cache['valid']
    outputs = {k:y.masked_fill(~valid,float('nan')).cpu().numpy().astype(float)
               for k,y in [('parent',cache['base']),('JX',jg.prediction(model,net,cache))]}
    target = np.array([float(c['ef']) for c in cases])
    if any(not np.array_equal(np.isfinite(y),valid.cpu().numpy()) for y in outputs.values()):
        raise ValueError('Missing real reads')
    cohorts = {str(n):je.groups(outputs,target,n,[('JX','parent')])
               for n in (128,192,256) if outputs['JX'].shape[1]>=n//16-3}
    all_rows = cohorts['128']['all']
    ref = read(folder/(split+'.json'))['metrics']
    if all_rows['n']!=ref['ef128'] or abs(all_rows['M']['parent']-ref['instant'])>.001:
        raise ValueError('Parent mismatch')
    mask_check = replay(net,model,frames(next(c for c in cases if c['frames']>=128),0,128)[None].cuda())
    if split=='val':
        csv_rows(dest/'val_reads.csv',[dict(case=opaque(cases[i]['patient']),end=64+16*j,target=target[i],
                  parent=outputs['parent'][i,j],JX=outputs['JX'][i,j]) for i,j in zip(*valid.cpu().numpy().nonzero())])
    stats = dict(prefix_cohorts=cohorts,cache=cache['info'],dense_check=mask_check,
                 frozen_parent_metrics=ref,bootstrap='5000 patient-paired percentile 95% seed 20261215')
    if split=='val':
        stats['J'] = js.score(all_rows['M']['JX'],ref['dice_mean'],anchor)
    write_json(dest/(split+'.json'),stats)
    print(split,all_rows['M'],flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('plan','smoke','run'))
    parser.add_argument('--tag',type=safe_name,required=True)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg,templates,protocol,folder,path = plan(args.tag,smoke)
    print(protocol,flush=True)
    if args.action=='plan':
        return
    tag = args.tag+('_smoke' if smoke else '')
    dest,ckpt = ROOT/'result'/tag,ROOT/'ckpt'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        ckpt.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(42)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        manifest_path = cfg['data']['ef_recipe']['data']['manifest']
        manifest = _load_manifest(manifest_path)
        tr,va = [manifest[k][:(32 if smoke else None)] for k in ('train','val')]
        dev = {c['patient'] for c in tr+va}
        if 'test' in manifest or len(dev)!=len(tr)+len(va) or (not smoke and (len(tr),len(va))!=(7427,1279)):
            raise ValueError('Incorrect development population')
        net = experiment(cfg).model.cuda()
        je.jod.jo.load_net(net,path)
        net.requires_grad_(False)
        protocol.update(frozen=jg.signature(net),manifest=file_hash(manifest_path))
        lock_selection(dest/'protocol.json',protocol)
        data = je.Prefix(tr,192)
        runtime = tune(net,data)
        print('Throughput',runtime,flush=True)
        write_json(dest/'runtime.json',runtime)
        val = extract(net,je.Prefix(va,256),runtime,'val')
        dev5 = first_five(val)
        audit = jg.replay(va,dev5,folder,protocol['source'],smoke)
        train = extract(net,data,runtime,'train')
        model = jx.Readout(train['g'],train['valid'])
        if sum(p.numel() for p in model.parameters())!=64:
            raise ValueError('Wrong trainable set')
        with torch.no_grad():
            zero = jg.prediction(model,net,val)
            delta = float((zero-val['base'])[val['valid']].abs().max())
            if delta>.0001:
                raise ValueError('Zero initial drift')
        write_json(dest/'baseline.json',dict(parent=audit,train=train['info'],val=val['info'],
                   max_difference=delta,rms=model.rms.tolist()))
        best = jg.fit(net,model,train,dev5,dest,ckpt,protocol)
        model.eval().requires_grad_(False)
        del train
        if jg.signature(net)!=protocol['frozen'] or any(p.grad is not None for p in net.parameters()):
            raise ValueError('Changed frozen network')
        names = ['protocol.json','runtime.json','baseline.json','metrics.csv','timing.json']
        if not (dest/'timing.json').exists():
            x = frames(next(c for c in va if c['frames']>=128),0,128)[None].cuda()
            write_json(dest/'timing.json',timing(net,templates,model,x))
        if smoke:
            mark_done(dest,names)
            return
        lock_selection(dest/'TEST_LOCK.json',dict(parent=protocol['sha256'],JX=best))
        perf = read(dest/'timing.json')
        fast = perf['JX']['all_ms'][0]<perf['two']['all_ms'][0]
        anchor = cfg['stages'][0]['anchor']
        stats = report(net,model,val,va,folder,'val',anchor,dest)
        group = stats['prefix_cohorts']['128']
        if abs(group['all']['M']['JX']-best['instant'])>.0001:
            raise ValueError('Changed selected M')
        lock_selection(dest/'decision.json',dict(split='val',faster=fast,candidate=jx.gate(group,fast),
                       J=stats['J'],shared=stats['J']<=1 and fast))
        test = build_manifest(Path(manifest['root']),seed=cfg['data']['seed'],recent_frames=64,
                              local_frames=16,max_prefix=0,splits=('test',),minimum_frames=64)['test']
        if len(test)!=1267 or dev.intersection(c['patient'] for c in test) or len({c['patient'] for c in test})!=len(test):
            raise ValueError('Invalid held-out population')
        cache = extract(net,je.Prefix(test,256),runtime,'test')
        report(net,model,cache,test,folder,'test',anchor,dest)
        if jg.signature(net)!=protocol['frozen']:
            raise ValueError('Model changed during scoring')
        mark_done(dest,names+['TEST_LOCK.json','decision.json','val.json','val_reads.csv','test.json'])


if __name__=='__main__':
    main()
