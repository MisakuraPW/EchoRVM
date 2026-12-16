"""S1 continuous segmentation. All labels scored once, from natural origin."""
import argparse
import copy
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline.ar_natural_seg import NaturalVideos,decode,objective,observations,bin_name
from research_pipeline.artifacts import file_hash,layout,mark_done,run_lock,verify_done,write_json
from research_pipeline.cli import configure,execute
from research_pipeline.config import safe_name,stage_config,validate
from research_pipeline.engine import build_experiment,csv_rows
from research_pipeline.metrics import summarize
from tools.crmae_atlas_probe import LOCKS,model
from tools.crmae_figure_atlas import opaque
from tools.evaluate_patch8_test import locked_checkpoint
from tools.run_ar_rolling import FS
from tools.run_ar_rolling_ft import SSL
from tools.run_patch8_stage_a import lock_selection,read,verify_inputs
from utils.final_temporal_data import _load_manifest,build_manifest
from utils.final_temporal_streaming import _storage_bytes

ROOT = FS/'outputs_ar_natural_seg'


def plan(tag,smoke):
    ref = locked_checkpoint(FS/'outputs_cr_stage_a','patch8_stage_a_v1_AR','seg_full_coverage_ft')
    d,s,ckpt,job = ref
    cfg = copy.deepcopy(job['config'])
    protocol = verify_inputs(d)
    if (s['selected_epoch']!=48 or file_hash(ckpt)!=LOCKS['seg'][1] or file_hash(job['source'])!=SSL
            or protocol['source']!=SSL or s['synthetic'] or s['smoke']):
        raise ValueError('S0 must be the original A-R FT48')
    stage = cfg.pop('stage')
    stage.update(id='S1',source=job['source'])
    cfg.update(adapter='research_pipeline.ar_natural_seg:build',stages=[stage],
               run=dict(root=str(ROOT),tag=tag+('_smoke' if smoke else '')))
    cfg['training'].update(epochs=32,patience=6,effective_batch=16,eval_every=1,resume_every=1,
                           min_delta=.0001,monitor='task')
    cfg['runtime'].update(batch_candidates=[2,4,8,16],worker_candidates=[2,4],
                          probe_warmup_updates=1,probe_updates=5,evict_completed_feature_caches=False)
    t = cfg['training']
    if (t['lr'],t['weight_decay'],t['betas'],t['lr_schedule'],t['clip_norm'],cfg['runtime']['precision'])!=(
            .0001,.0001,[.9,.999],'constant',1.,'bf16'):
        raise ValueError('Changed S0 recipe')
    if smoke:
        cfg.update(smoke=True)
        cfg['runtime'].update(autotune=False,micro_batch=2,worker_candidates=[0])
        cfg['training'].update(epochs=1,effective_batch=4,tensorboard=False)
        cfg['data'].update(limit_train=16,limit_val=8)
    return validate(cfg),ref


def check_decoder(net,rows):
    with torch.inference_mode():
        sparse = decode(net,rows)
        full = decode(net,rows,dense=True)
        different = int((sparse.argmax(1)!=full.argmax(1)).sum())
        return dict(pixels=full.numel()//2,max_logit_difference=float((sparse-full).abs().max()),
                    different_labels=different)


def probe(cfg,source,dest):
    c = stage_config(cfg,cfg['stages'][0])
    configure(c)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    exp = build_experiment(c,source,torch.device('cuda'))
    net = exp.model.eval()
    i = next(i for i,(_,ts,n,p) in enumerate(exp.train.records) if max(ts)>=16 and n<=144)
    row = exp.train[i]
    check = check_decoder(net,[row,exp.train[(i+1)%len(exp.train)]])
    x = row['video'].cuda().requires_grad_(True)
    net.train()
    data = [dict(row,video=x)]
    loss = objective(decode(net,data,recompute=True),data)
    loss.backward()
    norms = dict(first=float(x.grad[:16].norm()))
    for k,mod in [('reader',net.backbone.feature_fusion),('writer',net.backbone.memory),('decoder',net.head)]:
        norms[k] = sum(float(p.grad.norm()) for p in mod.parameters() if p.grad is not None)
    if not all(np.isfinite(v) and v>0 for v in norms.values()):
        raise RuntimeError(norms)
    net.zero_grad(set_to_none=True)
    print('S1 TRAIN dense/sparse, gradient check',check,norms,flush=True)
    write_json(dest/'probe.json',dict(decoder=check,gradient=norms))


def timing(net,device):
    def stream(video):
        hist = None
        times,storage = [],[]
        torch.cuda.synchronize()
        for clip in video.split(16,1):
            start = time.perf_counter()
            out = net.backbone.stream_clip(clip,hist)
            hist = out['final_state']
            labels = net.head(out['features'].flatten(0,1),14).argmax(1)
            assert labels.shape==(8,112,112)
            del labels,out
            torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-start))
            storage.append(_storage_bytes([hist]))
        return times,storage
    video = device[:,:128]
    stream(video)
    torch.cuda.reset_peak_memory_stats()
    times,storage = zip(*(stream(video) for _ in range(12)))
    if set(np.ravel(storage))!={1536}:
        raise ValueError('Unexpected state storage')
    return dict(method='FP32 CUDA sync B1 L16 8 native masks; 12 warmed passes on same 128 frames',
                first_ms=np.percentile(np.array(times)[:,0],[50,95]).tolist(),
                update_ms=np.percentile(np.array(times)[:,1:],[50,95]).tolist(),
                persistent_bytes=1536,peak_allocated_bytes=torch.cuda.max_memory_allocated())


def audit_indices(records):
    first = next((i for i,(_,_,n,_) in enumerate(records) if n>=128),
                 max(range(len(records)),key=lambda i:records[i][2]))
    # Prioritize a real tail target without requiring it to exist.
    def priority(i):
        _,ts,n,p = records[i]
        return (p>0 and max(ts)>=n+p-16,p>0,i!=first)
    other = max(range(len(records)),key=priority)
    return list(dict.fromkeys([first,other]))


def scores(net,videos,name):
    net.eval()
    indices = audit_indices(videos.records)
    audit = check_decoder(net,[videos[i] for i in indices])
    audit['actual_tail_targets'] = videos.stats()['targets_in_tail']
    runtime = timing(net,videos[indices[0]]['video'][:128][None].cuda())
    begin = time.perf_counter()
    rows = []
    for first in range(0,len(videos),8):
        batch = [videos[i] for i in range(first,min(len(videos),first+8))]
        rows.extend(observations(decode(net,batch,dense=True),batch))
        if first%128==0 or first+8>=len(videos):
            print(name,first+len(batch),len(videos),round(time.perf_counter()-begin,1),'s',flush=True)
    runtime.update(wall_seconds=time.perf_counter()-begin,dense_check=audit,
                   policy='full dense decode both models; sparse audit not used for final scores')
    return rows,runtime


def pair_stats(rows):
    by_case = {}
    for r in rows:
        by_case.setdefault(r['case'],[]).append(r)
    # Each video is sampled as a unit, including both traces when in stratum.
    values = np.array([[np.mean([r[k+'_dice'] for r in group]) for k in ('S0','S1')]+
                       [sum(r[k+'_tp'] for r in group)*2 for k in ('S0','S1')]+
                       [sum(r[k+'_p']+r['t'] for r in group) for k in ('S0','S1')]
                       for group in by_case.values()])
    def metrics(v):
        return np.concatenate([v[...,:2],v[...,2:4]/v[...,4:6]],axis=-1)
    s0,s1,g0,g1 = metrics(values.mean(0))
    rng = np.random.default_rng(20261215)
    n = len(values)
    draws = np.concatenate([metrics(values[rng.integers(n,size=(100,n))].mean(1)) for _ in range(50)])
    intervals = np.percentile((draws[:,[1,3]]-draws[:,[0,2]])*100,[2.5,97.5],axis=0)
    return dict(patients=n,targets=len(rows),S0=s0,S1=s1,delta_pp=(s1-s0)*100,
                ci_pp=intervals[:,0].tolist(),global_S0=g0,global_S1=g1,
                global_delta_pp=(g1-g0)*100,global_ci_pp=intervals[:,1].tolist())


def paired(b,c):
    def index(obs):
        keys = {(v['patient'],int(v['source_frame'])):v for v in obs}
        if len(keys)!=len(obs):
            raise ValueError('Duplicate annotation')
        return keys
    x,y = index(b),index(c)
    if x.keys()!=y.keys():
        raise ValueError('Population mismatch')
    rows = []
    for (case,f),a in x.items():
        v = y[case,f]
        if any(a[k]!=v[k] for k in ('nframes','fps','tail','pad','phase','target_pixels')):
            raise ValueError('Different paired targets')
        rows.append(dict(case=opaque(case),f=f,nframes=a['nframes'],fps=a['fps'],tail=a['tail'],
                         pad=a['pad'],bin=bin_name(f),phase=a['phase'],t=a['target_pixels'],
                         S0_tp=a['intersection'],S0_p=a['predicted_pixels'],S0_dice=a['dice'],
                         S1_tp=v['intersection'],S1_p=v['predicted_pixels'],S1_dice=v['dice']))
    groups = dict(all=rows,early=[r for r in rows if r['f']<64],later=[r for r in rows if r['f']>=64],
                  tail=[r for r in rows if r['tail']],non_tail=[r for r in rows if not r['tail']])
    for key in ('phase','bin'):
        for name in sorted({r[key] for r in rows}):
            groups[name] = [r for r in rows if r[key]==name]
    return rows,{k:pair_stats(v) for k,v in groups.items() if v}


def endpoint(cfg,ref,dest):
    tag = cfg['run']['tag']
    d,s,path,req = locked_checkpoint(ROOT,tag,'S1')
    if (req['config']['adapter']!=cfg['adapter'] or s['smoke'] or s['synthetic']
            or verify_inputs(d)['source']!=SSL):
        raise ValueError('Wrong S1 trained endpoint')
    lock_selection(dest/'TEST_LOCK.json',dict(S0=file_hash(ref[2]),S1=file_hash(path),epoch=s['selected_epoch'],
                   selection='VAL natural patient mean Dice',precision='fp32'))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    seed = cfg['data']['seed']
    manifest = _load_manifest(cfg['data']['coverage_manifest'])
    dev = {c['patient'] for split in ('train','val') for c in manifest[split]}
    results = {}
    for split in ('val','test'):
        if split=='test':
            manifest = build_manifest(Path(manifest['root']),seed=seed,recent_frames=64,local_frames=16,
                                      max_prefix=0,splits=('test',),minimum_frames=1)
            if dev.intersection(c['patient'] for c in manifest[split]):
                raise ValueError('Supervised split overlap')
        data = NaturalVideos(manifest,split,seed,allow_test=split=='test')
        runtime,obs = {},{}
        with torch.inference_mode():
            for name in ('S0','S1'):
                net = model(ref[2],'seg',torch.device('cuda'))
                if name=='S1':
                    payload = torch.load(path,map_location='cpu',weights_only=False)
                    if payload['epoch']!=s['selected_epoch']:
                        raise ValueError('Not VAL-locked S1')
                    net.load_state_dict(payload['model'],strict=True)
                obs[name],runtime[name] = scores(net,data,split+'/'+name)
                del net
        rows,stats = paired(obs['S0'],obs['S1'])
        if stats['all']['targets']!=data.stats()['targets'] or stats['all']['patients']!=len(data):
            raise ValueError('Source coverage lost')
        for name in obs:
            ref_metrics = summarize(obs[name],'seg')[0]
            if (abs(ref_metrics['dice_mean']-stats['all'][name])>1e-9 or
                    abs(ref_metrics['dice_global_mean']-stats['all']['global_'+name])>1e-9):
                raise ValueError('Paired estimator disagrees with native metrics')
        if split=='val':
            csv_rows(dest/'val_frames.csv',rows)
            lock_selection(dest/'decision.json',dict(split='val',candidate=bool(
                stats['all']['delta_pp']>=.1 and stats['all']['global_delta_pp']>=-.05 and
                min(stats['early']['delta_pp'],stats['later']['delta_pp'])>=-.15)))
        waits = [(min(((f//16)+1)*16,c['frames'])-1-f)/c['fps']
                 for c in data.cases for f in range(c['frames'])]
        results[split] = dict(stats=stats,runtime=runtime,coverage=data.stats(),
            excluded_no_trace=len(manifest[split])-len(data),manifest_sha256=manifest['manifest_sha256'],
            collection_wait_all_frames_seconds_p50_p95_max=np.percentile(waits,[50,95,100]).tolist(),
            phase_note='Larger traced area labelled ED, smaller ES for descriptive strata only. Ties unknown.')
        print(split,stats['all'],flush=True)
        write_json(dest/(split+'.json'),results[split])
    mark_done(dest,['protocol.json','TEST_LOCK.json','decision.json','val_frames.csv','val.json','test.json'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('--tag',required=True,type=safe_name)
    args = p.parse_args()
    smoke = args.action=='smoke'
    cfg,ref = plan(args.tag,smoke)
    print(cfg['run'],cfg['training'],flush=True)
    if args.action=='plan':
        return
    dest = layout(cfg)['result']/'natural'
    with run_lock(dest):
        if verify_done(dest):
            return
        if shutil.disk_usage(ROOT).free<5*1024**3:
            raise OSError('Insufficient free space')
        lock_selection(dest/'protocol.json',dict(config=cfg,ssl=SSL,reference=file_hash(ref[2]),
            bootstrap='paired by patient; 5000 percentile seed 20261215',code=file_hash(__file__),
            decision='patient >=0.10 pp, global >=-0.05 pp, both before and from 64 >=-0.15 pp on VAL'))
        if smoke:
            probe(cfg,ref[3]['source'],dest)
            torch.cuda.empty_cache()
        execute(cfg,only=['S1'])
        if smoke:
            mark_done(dest,['protocol.json','probe.json'])
            return
        endpoint(cfg,ref,dest)


if __name__=='__main__':
    main()
