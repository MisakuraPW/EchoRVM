"""JO2: sealed, deterministic two-epoch parameter mean. No fitting or neighbor search."""
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline.engine import csv_rows
from research_pipeline.artifacts import file_hash, mark_done, verify_done, write_json, run_lock
from research_pipeline.config import safe_name
from tools import run_ar_jo as jo
from tools.run_patch8_stage_a import lock_selection, read

ROOT = jo.parent.FS/'outputs_ar_jo2'
TAG = 'ar_jo_20261217'
ORIGINAL = jo.ROOT/'result'/TAG


def neighbors(e,n):
    if not 1<=e<=n:
        raise ValueError('Epoch outside completed schedule')
    if n<2:
        return None
    end = e+1 if e%2 and e<n else e
    return end-1,end


def combine(net, a, b):
    params = {k for k,p in net.named_parameters() if p.requires_grad}
    template = net.state_dict()
    if template.keys()!=a.keys() or a.keys()!=b.keys():
        raise ValueError('Mismatched architectures')
    out = {}
    count = 0
    for k,t in template.items():
        x,y = a[k],b[k]
        if (x.shape!=t.shape or y.shape!=t.shape or x.dtype!=y.dtype or t.dtype!=x.dtype
                or not torch.isfinite(x).all() or not torch.isfinite(y).all()):
            raise ValueError('Shape, dtype or finiteness mismatch: '+k)
        if k in params and x.is_floating_point():
            if x.dtype!=torch.float32:
                raise ValueError('Expected FP32 master weights')
            out[k] = x*.5+y*.5
            if not torch.isfinite(out[k]).all():
                raise ValueError('Nonfinite output')
            count += t.numel()
        elif not torch.equal(x,y):
            raise ValueError('Unequal frozen value or buffer: '+k)
        else:
            out[k] = x
    return out,count


def tensors_equal(a,b):
    return a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)


def sources():
    for path in ('joint_stream','sensitivity'):
        if not verify_done(ORIGINAL/path):
            raise ValueError('JO must complete both reports first')
    d,s,best,_ = jo.parent.locked_checkpoint(jo.ROOT,TAG,'JO')
    lock = read(ORIGINAL/'joint_stream/TEST_LOCK.json')
    with (d/'metrics.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    epoch = int(min(rows,key=lambda r:float(r['val_joint_score']))['epoch'])
    if (epoch!=lock['epoch'] or epoch!=s['selected_epoch'] or len(rows)!=s['epoch']
            or lock['JO']!=file_hash(best) or s['smoke'] or s['synthetic']):
        raise ValueError('Locked epoch mismatch')
    return s,best,neighbors(epoch,s['epoch'])


def averaged(net,summary,best,pair):
    load = lambda p:torch.load(p,map_location='cpu',weights_only=False)
    ref = load(best)
    snapshots,stamps = [],{}
    for e in pair:
        path = best.with_name(f'epoch_{e:04d}.pt')
        meta = summary['checkpoints'][path.name]
        sha = file_hash(path)
        if sha!=meta['sha256'] or path.stat().st_size!=meta['bytes']:
            raise ValueError('Snapshot digest mismatch')
        payload = load(path)
        if (payload['epoch']!=e or payload['identity']!=summary['protocol_sha256'] or
                ref['identity']!=payload['identity'] or payload['version']!=ref['version'] or
                payload['source']!=ref['source'] or
                payload['source_ssl_model']!=ref['source_ssl_model']):
            raise ValueError('Unmatched snapshot')
        snapshots.append(payload['model'])
        stamps[path.name] = sha
    i = pair.index(summary['selected_epoch'])
    if ref['epoch']!=summary['selected_epoch'] or not tensors_equal(ref['model'],snapshots[i]):
        raise ValueError('Selected epoch differs from best')
    weights,count = combine(net,*snapshots)
    if count!=summary['trainable_parameters']:
        raise ValueError('Trainable set changed')
    return weights,dict(pair=list(pair),source_sha=stamps,best_sha=file_hash(best),
        selected_epoch=ref['epoch'],training_epochs=summary['epoch'],trainable=count,
        method='FP32 half each on trainable real parameters; fixed and buffer values identical; no new updates')


def labels(d):
    # The JO helpers name first and second systems JO and JS1. Relabel once, not recursively in new names.
    if isinstance(d,dict):
        return {k.replace('JO','JO2').replace('JS1','JO'):labels(v) for k,v in d.items()}
    return d


def report(net,paths,data,dest,split,anchor,timing):
    zero,seven = {},{}
    for key,path in paths.items():
        jo.load_net(net,path)
        zero[key] = jo.parent.eval_rows(net,data,split+'/0/'+key)
        seven[key] = jo.parent.eval_rows(net,jo.jo.OffsetSeven(data),split+'/7/'+key)
    new,original = zero['JO2'],zero['JO']
    metrics = jo.jo.js.reduce(new,anchor)[0]
    prev = jo.jo.js.reduce(original,anchor)[0]
    sealed = read(ORIGINAL/'joint_stream'/(split+'.json'))['metrics']
    if any(abs(prev[k]-sealed[k])>1e-6 for k in ('instant','dice_mean','dice_global_mean','mae_pp')):
        raise ValueError('Natural JO replay drift')
    seg = lambda rows:[r for r in rows if r['view']=='seg']
    frames,stats = jo.seg_pairs(seg(original),seg(new))
    rename = lambda r:jo.remap(jo.remap(r,'S1','JO2'),'S0','JO')
    ef_rows,ef = jo.parent.ef_report(new,split)
    groups = {k:{n:jo.remap(s,'JS1','JO2') if isinstance(s,dict) else s for n,s in v.items()}
              for k,v in ef.items()}
    diff = labels(jo.ef0(new,original))
    # Reuse paired patient bootstrap and the exact JO offset eligibility.
    to_old = lambda d:dict(JO=d['JO2'],JS1=d['JO'])
    shifted = labels(jo.offset_report(to_old(zero),to_old(seven),data.stats()))
    old_offset = read(ORIGINAL/'sensitivity'/(split+'.json'))
    for task in ('ef','seg'):
        if shifted[task+'_n']!=old_offset[task+'_n']:
            raise ValueError('Sensitivity cohort drift')
        for k,r in shifted[task]['metrics'].items():
            if abs(r['JO']-old_offset[task]['metrics'][k]['JO'])>1e-6:
                raise ValueError('Offset reference drift')
    if split=='val':
        prior = {jo.parent.opaque(k):r['readings'] for k,r in jo.row_map(original,'ef').items()}
        csv_rows(dest/'val_ef.csv',[dict(jo.remap(r,'JS1','JO2'),
            **{f'JO_{t}':prior[r['case']][i] for i,t in enumerate(range(64,129,16))}) for r in ef_rows])
        csv_rows(dest/'val_seg.csv',[rename(r) for r in frames])
        faster = timing['shared']['all_ms'][0]<timing['two']['all_ms'][0]
        score = float(metrics['joint_score'])
        original_score = float(prev['joint_score'])
        lock_selection(dest/'decision.json',dict(split='val',J=score,JO=original_score,
                       faster=faster,candidate=score<=1 and faster and score<original_score))
    else:
        metrics.pop('joint_score')
    print(split,metrics,flush=True)
    write_json(dest/(split+'.json'),dict(metrics=metrics,ef_vs_B1=groups,ef_vs_JO=diff,
               seg_vs_JO={k:rename(v) for k,v in stats.items()},sensitivity=shifted,
               coverage=data.stats(),reference_JO=sealed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('--tag',type=safe_name,required=True)
    args = p.parse_args()
    smoke = args.action=='smoke'
    if args.action=='plan':
        print('JO2: average the selected JO epoch and its fixed cycle mate. No scores used for neighbor choice.')
        return
    summary,best,pair = sources()
    if pair is None:
        print('Skipped: no second completed snapshot')
        return
    tag = args.tag+('_smoke' if smoke else '')
    cfg,templates = jo.plan(TAG,smoke)
    dest,ckpt = ROOT/'result'/tag,ROOT/'ckpt'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        exp = jo.parent.experiment(cfg)
        net = exp.model.eval()
        weights,provenance = averaged(net,summary,best,pair)
        print(provenance,flush=True)
        path = ckpt/'mean.pt'
        if not path.exists():
            from utils.checkpoint import atomic_torch_save
            ckpt.mkdir(parents=True,exist_ok=True)
            atomic_torch_save(dict(model=weights,provenance=provenance),path)
        payload = torch.load(path,map_location='cpu',weights_only=False)
        if payload['provenance']!=provenance or not tensors_equal(payload['model'],weights):
            raise ValueError('Wrong mean')
        net.load_state_dict(weights,strict=True)
        lock_selection(dest/'protocol.json',dict(**provenance,code=file_hash(__file__),smoke=smoke,
                       selection='fixed JO cycle mate; natural VAL J<=1, strictly lower than JO, faster shared p50'))
        with torch.inference_mode():
            if smoke:
                rows = jo.parent.eval_rows(net,exp.val,'JO2 smoke')
                if not np.isfinite(jo.jo.js.reduce(rows,cfg['stages'][0]['anchor'])[0]['instant']):
                    raise ValueError('Bad averaged output')
                mark_done(dest,['protocol.json'])
                return
            i = next(i for i,c in enumerate(exp.val.cases) if c['frames']>=128)
            if not (dest/'timing.json').exists():
                write_json(dest/'timing.json',jo.parent.benchmark(net,templates,exp.val[i]['video'][None,:128].cuda()))
            timing = read(dest/'timing.json')
            lock_selection(dest/'TEST_LOCK.json',dict(JO2=file_hash(path),JO=file_hash(best),pair=list(pair)))
            for split in ('val','test'):
                if not (dest/(split+'.json')).exists():
                    data = exp.val if split=='val' else jo.parent.heldout(cfg,exp)
                    report(net,dict(JO2=path,JO=best),data,dest,split,cfg['stages'][0]['anchor'],timing)
            mark_done(dest,['protocol.json','timing.json','TEST_LOCK.json','decision.json','val.json','test.json',
                            'val_ef.csv','val_seg.csv'])


if __name__=='__main__':
    main()
