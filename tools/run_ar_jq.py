"""JQ: single EF readout fit on the frozen JM deployment source."""
import argparse
import copy
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from research_pipeline import ar_jq as jq, ar_je, ar_jm, ar_joint_stream as js, ar_jc
from research_pipeline.artifacts import file_hash,mark_done,run_lock,verify_done,write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_jm as jm, run_ar_je as je, run_ar_jh as jh
from tools.run_patch8_stage_a import read,lock_selection

ROOT = je.parent.FS/'outputs_ar_jq'
JH = jh.ROOT/'result/ar_jh_20261218'


def plan(tag,smoke):
    cfg,templates,p,_,path = je.plan(tag,smoke)
    if not verify_done(JH) or not verify_done(jh.JM):
        raise ValueError('Missing completed JM or JH')
    src = read(jh.JM/'TEST_LOCK.json')
    bundle = jm.ROOT/'ckpt'/jh.JM.name/'JM.pt'
    if (src['JOD']!=p['sha256'] or file_hash(bundle)!=src['bundle']
            or src['JF']!=read(jm.JF/'TEST_LOCK.json')['JF']['sha256']):
        raise ValueError('Wrong JM signature')
    p.pop('strong')
    p.update(code=[file_hash(k) for k in (__file__,jq.__file__,ar_jc.__file__,ar_je.__file__,
              ar_jm.__file__,je.__file__,jm.__file__)],JM=src,seal=file_hash(jh.JM/'DONE.json'),
              gate='VAL M or mean_all improves .03pp and other <=+.01; first/high<=+.05 low<=+.10; identical masks; latency <=105% JM and faster than dual',
              calibration='initial JOD project before positions, TRAIN natural only, patient equal, scale floor .001',
              training=p['training']+'; JQ adds 4096 zero-initialized regression weights')
    return cfg,templates,p,path,bundle


def fit(net,tr,va,cfg,p,dest,ckpt):
    aug,per_frame,_ = je.build_echo_augment_config(cfg['data']['seg_recipe']['data']['augmentation'],112)
    if per_frame:
        raise ValueError('Incoherent augmentation')
    views = [je.Prefix(tr,192),je.Prefix(tr,192,aug)]
    runtime = je.tune(net,views[0])
    write_json(dest/'runtime.json',runtime)
    print('tune',runtime,flush=True)
    val = je.extract(net,[je.Prefix(va,128)],runtime,'val')
    train = je.extract(net,views,runtime,'train')
    # Match frozen projection flags for bitwise GPU replay. je.fit enables the
    # full trainable C0 on its independent copy after the zero-branch check.
    head = jq.Readout.from_parent(net.ef).eval().requires_grad_(False)
    head.detail.requires_grad_(True)
    jq.calibrate(head,train)
    sample = train['tokens'][:8,0].cuda()
    lengths = train['lengths'][:8]
    with torch.no_grad():
        a,_ = ar_je.packed(net.ef,sample,lengths,True)
        b,_ = ar_je.packed(head,sample,lengths,True)
        if not all(torch.equal(v,w) for v,w in zip(a,b,strict=True)):
            raise ValueError('Zero detail drift')
    loss = ar_je.patient_loss(head,sample,lengths,train['target'][:8],True)
    grad = float(torch.autograd.grad(loss,head.detail)[0].norm())
    if not np.isfinite(grad) or grad<=0:
        raise ValueError('No moment gradient')
    write_json(dest/'baseline.json',dict(train=train['info'],val=val['info'],zero_exact=True,
              W_gradient=grad,mu=head.mu.tolist(),scale=head.scale.tolist()))
    print('zero ok, gradient',grad,flush=True)
    initial = torch.nn.Module()
    initial.ef = head
    trained,lock = je.fit(initial,train,val,'JQ',dest,ckpt,p)
    if not torch.equal(head.mu,trained.mu) or not torch.equal(head.scale,trained.scale) or not trained.detail.norm()>0:
        raise ValueError('Calibration changed or no update')
    return trained,lock


@torch.no_grad()
def mirror(net,head,x):
    reference = copy.deepcopy(net)
    reference.ef = head
    projected = ar_jm.Live(reference)
    original = ar_je.Online(head,True)
    state = None
    delta = []
    for clip in x.split(16,1):
        masks,y = projected.push(clip)
        out = net.backbone.stream_clip(clip,state)
        state = out['final_state']
        seg = net.refiner.dense(clip,net.seg(out['features'].flatten(0,1),14))>0
        pred = original.push(out['frame_outputs'].mean(2))
        if not torch.equal(masks[0],seg) or (pred is None)!=(y is None):
            raise ValueError('Changed mask or premature EF')
        if pred is not None:
            delta.append(float((pred-y).abs().max()))
    if not np.isfinite(delta).all() or max(delta)>.0001 or projected.storage()!=7940:
        raise ValueError('Wrong projected deployment')
    return dict(max_abs_pp=max(delta),live_bytes=projected.storage(),mask_disagreements=0)


@torch.no_grad()
def evaluate(net,head,data,anchor,dest,split,selected,smoke):
    old,new = [],[]
    start = time.perf_counter()
    for i in range(0,len(data),8):
        batch = [data[j] for j in range(i,min(i+8,len(data)))]
        a,seg,b = ar_jm.packed(net,batch,alt_head=head)
        old.extend(js.rows_for(batch,a,seg))
        new.extend(js.rows_for(batch,b,seg))
        if i%128==0 or i+8>=len(data):
            print(split,i+len(batch),len(data),round(time.perf_counter()-start,1),flush=True)
    ref = jm.summary(old,data,anchor,dest,split,smoke)
    stats = js.reduce(new,anchor)[0]
    if any(stats[k]!=ref['metrics'][k] for k in ('dice_mean','dice_global_mean','patients','source_frames')):
        raise ValueError('Segmentation changed')
    patients = {c['patient']:c['frames'] for c in data.cases}
    a,b = [{r['patient']:r for r in v if r['view']=='ef'} for v in (old,new)]
    ids = sorted(a)
    n = np.array([patients[k] for k in ids])
    target = np.array([a[k]['target'] for k in ids])
    y = {k:np.full((len(n),max(9,int(n.max())//16-3)),np.nan) for k in ('JM','JQ')}
    rows = []
    for i,k in enumerate(ids):
        if a[k]['target']!=b[k]['target']:
            raise ValueError('Label drift')
        width = int(n[i]//16-3)
        y['JM'][i,:width] = a[k]['readings']
        y['JQ'][i,:width] = b[k]['readings']
        if split=='val':
            rows.extend(dict(case=jm.opaque(k),end=64+t*16,nframes=int(n[i]),target=float(target[i]),
                             JM=float(y['JM'][i,t]),JQ=float(y['JQ'][i,t])) for t in range(width))
    groups = {str(t):je.groups(dict(y,parent=y['JM']),target,t,[('JQ','JM')]) for t in (128,192)}
    full = ar_jc.full_video(y,target,n,je.paired,('JM','JQ'))
    report = dict(metrics=stats,reference=ref,full_video=full,prefix_cohorts=groups,
                  same_masks=True,mask_basis='one shared JF map per frame',seconds=time.perf_counter()-start,
                  parent_column='JM')
    if split=='val' and not smoke:
        if abs(groups['128']['all']['M']['JQ']-selected['M'])>.0001:
            raise ValueError('Locked head drift')
        csv_rows(dest/'val_ef.csv',rows)
        decision = jq.decision(report,read(dest/'timing.json')['128'])
        lock_selection(dest/'decision.json',decision)
    write_json(dest/(split+'.json'),report)
    print(split,stats,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run','finish'])
    parser.add_argument('--tag',type=safe_name,required=True)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg,templates,p,path,bundle = plan(args.tag,smoke)
    if args.action=='plan':
        print(p)
        return
    tag = args.tag+('_smoke' if smoke else '')
    ckpt,dest = ROOT/'ckpt'/tag,ROOT/'result'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        exp = jm.experiment(cfg)
        net = exp.model.cuda().eval().requires_grad_(False)
        je.jod.jo.load_net(net,path)
        manifest_path = cfg['data']['ef_recipe']['data']['manifest']
        manifest = je._load_manifest(manifest_path)
        tr,va = [manifest[k][:32 if smoke else None] for k in ('train','val')]
        p.update(frozen=je.signature(net),manifest=file_hash(manifest_path))
        source = read(jm.jc.ja.JE/'protocol.json')
        if ('test' in manifest or len({c['patient'] for c in tr+va})!=len(tr)+len(va) or
                p['frozen']!=source['frozen'] or p['manifest']!=source['manifest']):
            raise ValueError('Not the original JE data and source')
        lock = dest/'TEST_LOCK.json'
        finish = args.action=='finish'
        if finish:
            # 195040c locked the head and timings, but looked up anchor in the
            # trainer protocol rather than the joint stage before scoring.
            original = read(dest/'protocol.json')
            if (not lock.is_file() or not (dest/'timing.json').is_file()
                    or original['code'][0]!='646c067978ef012f9699fa5b28b423e7ded2fbaa7c59f70a8f2c36b8914214d1'
                    or original!=dict(p,code=[original['code'][0],*p['code'][1:]])
                    or read(lock)['JM']!=p['JM']):
                raise ValueError('Not the locked pre-evaluation JQ build')
            lock_selection(dest/'evaluation.json',dict(code=p['code'],anchor=cfg['stages'][0]['anchor'],
                           original=file_hash(dest/'protocol.json'),lock=file_hash(lock)))
        else:
            lock_selection(dest/'protocol.json',p)
        if lock.exists():
            selected = read(lock)['JQ']
            if file_hash(ckpt/'JQ.pt')!=selected['sha256']:
                raise ValueError('Locked checkpoint changed')
            head = jq.Readout().cuda().eval().requires_grad_(False)
            head.load_state_dict(torch.load(ckpt/'JQ.pt',map_location='cpu',weights_only=False)['head'])
        else:
            head,selected = fit(net,tr,va,cfg,p,dest,ckpt)
        if je.signature(net)!=p['frozen'] or any(v.grad is not None for v in net.parameters()):
            raise ValueError('JOD changed')
        net.cpu()
        stream = ar_jm.load(bundle,'cuda')
        frozen = je.signature(stream)
        x = jm.frames(next(c for c in manifest['train'] if c['frames']>=192),0,192)[None].cuda()
        if not finish:
            write_json(dest/'mirror.json',mirror(stream,head,x))
        names = ['protocol.json','baseline.json','mirror.json','runtime.json','JQ.csv']
        if finish:
            names.append('evaluation.json')
        if not smoke:
            lock_selection(lock,dict(JM=p['JM'],JQ=selected))
            if not (dest/'timing.json').exists():
                other = copy.deepcopy(stream)
                other.ef = copy.deepcopy(head)
                write_json(dest/'timing.json',jm.benchmark(stream,templates,x[:,:128],extra=other,extra_key='JQ'))
                del other
            for split in ('val','test'):
                if not (dest/(split+'.json')).exists():
                    data = exp.val if split=='val' else jm.heldout(cfg,exp)
                    evaluate(stream,head,data,cfg['stages'][0]['anchor'],dest,split,selected,False)
            names += ['timing.json','TEST_LOCK.json','val.json','test.json','decision.json','val_ef.csv','val_seg.csv']
        if frozen!=je.signature(stream):
            raise ValueError('Deployment drift')
        mark_done(dest,names)


if __name__=='__main__':
    main()
