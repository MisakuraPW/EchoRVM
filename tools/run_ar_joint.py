"""A-R SSL400 -> one shared EF + segmentation FT -> locked VAL/TEST."""

import argparse
import copy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_joint as joint
from research_pipeline.artifacts import code_identity, digest, export_results, file_hash, layout, mark_done, run_lock, verify_done, write_json
from research_pipeline.cli import configure, execute
from research_pipeline.config import safe_name, stage_config, validate
from research_pipeline.engine import Heartbeat, amp_context, build_experiment, evaluate, make_scaler, update_step
from research_pipeline.metrics import paired_bootstrap, summarize
from research_pipeline.mt_observe import build_bank, donors_for
from tools.evaluate_patch8_test import locked_checkpoint
from tools.run_variable_clip import original, read
from tools.watch_pipeline_progress import StageDisplay
from utils.final_temporal_data import build_manifest
from utils.final_temporal_execution import encode_window


STAGE = 'joint_ft'


def make_plan(ref, recipes, source, *, root, tag, smoke=False, cpu=False):
    cfg = copy.deepcopy(ref)
    cfg.pop('stage',None)
    seed = recipes['ef']['data'].get('seed',42)
    if recipes['seg']['data'].get('seed',42)!=seed:
        raise ValueError('Shared datasets need the same original seed')
    cfg.update(run=dict(root=str(root),tag=safe_name(tag+('_smoke' if smoke else ''))),
               adapter='research_pipeline.ar_joint:build',smoke=smoke,
               stages=[dict(id=STAGE,kind='joint',mode='finetune',source=str(source),loss_scales=dict(ef=1.,seg=1.))])
    cfg['data'] = dict(ef_recipe=recipes['ef'],seg_recipe=recipes['seg'],seed=seed,local_frames=16,
                       pair_draws=4 if smoke else 8108,patient_cap=8 if smoke else None)
    cfg['model'] = recipes['ef']['model']
    cfg['evaluation'] = dict(cfg['evaluation'],cache_frozen=False,boundaries=False)
    cfg['training'].update(seed=42,epochs=1 if smoke else 16,eval_every=1 if smoke else 2,patience=None if smoke else 4,
                           min_epochs=8 if not smoke else 0,min_delta=0.,effective_batch=2 if smoke else 16,
                           lr=3e-5,weight_decay=.01,warmup_epochs=0,lr_schedule='constant',monitor='val_loss',
                           resume_every=1,checkpoint_every=8,keep_snapshots=0,save_epochs=[],schedule_epochs=None,
                           run_until_epoch=None,tensorboard=not smoke)
    cfg['runtime'].update(device='cpu' if cpu else 'cuda',precision='fp32' if cpu else 'bf16',
                          autotune=not smoke,micro_batch=1 if smoke else 2,batch_candidates=[1,2,4,8,16],
                          worker_candidates=[0] if smoke else [0,2,4], checkpoint_candidates=[False,True],
                          thread_candidates=[1,2,4],probe_warmup_updates=1,probe_updates=3,probe_timeout_seconds=300,
                          min_free_gb=5,evict_completed_feature_caches=False)
    return validate(cfg)


def replay(exp,samples):
    model = exp.model.eval()
    found = {}
    with torch.no_grad():
        for sample in samples:
            key = joint.canonical_key(sample)
            video = sample['video'].unsqueeze(0).to(next(model.parameters()).device)
            pad = key[3]
            if pad:
                video = torch.cat((video[:,:1].expand(-1,pad,-1,-1,-1),video),1)
            labels = [r for r in sample['labels'] if r['view']=='seg']
            target = labels[0]['target_index']+pad if labels else None
            original = encode_window(model.backbone,video,target_index=[target] if target is not None else None)
            d,m,s = model.encode(video,targets=[(0,target)] if target is not None else ())
            torch.testing.assert_close(d,original['sequences']['final'],rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(s[-1],original['final_state'],rtol=1e-5,atol=1e-6)
            if target is not None:
                torch.testing.assert_close(m[0,target],original['maps']['final'][0],rtol=1e-5,atol=1e-6)
            if video.shape[1]>16:
                perturb = [(x+1.,torch.ones((1,1,1),device=x.device,dtype=torch.bool)) for x in s[:-1]]
                changed,m2,s2 = model.encode(video,read_states=perturb,targets=[(0,0)])
                torch.testing.assert_close(changed[:,:16],d[:,:16],atol=0,rtol=0)
                torch.testing.assert_close(s2[0],s[0],atol=0,rtol=0)
                _,_,s3 = model.encode(video,pooling=False)
                torch.testing.assert_close(s3[-1],s[-1],atol=0,rtol=0)
                found['shared_trajectory_and_first_clip_invariant'] = True
            found['boundary' if pad else 'complete'] = True
    return found


def preflight(cfg, source, beat):
    sc = stage_config(cfg,cfg['stages'][0]); configure(sc)
    dev = torch.device(sc['runtime']['device'])
    exp = build_experiment(sc,source,dev)
    if exp.model.backbone.embed_dim!=384:
        raise ValueError('Formal source must preserve the original 384-dimensional recurrent state')
    train,val = exp.train,exp.val
    bank = val.bank
    ids = [next(i for i,k in enumerate(bank.keys) if k[2]==64)]
    boundary = next((i for i,k in enumerate(bank.keys) if k[2]%16),None)
    if boundary is not None:
        ids.append(boundary)
    replayed = replay(exp,[val[i] for i in ids])
    beat(force=True,phase='train_scale')
    count = min(4 if cfg['smoke'] else 64,len(train))
    probes = np.random.default_rng(9942).choice(len(train),count,replace=False).tolist()
    pairs = []
    with torch.no_grad(), amp_context(sc,dev):
        for i in range(0,count,2):
            e,s = exp.loss_parts([train[j] for j in probes[i:i+2]])
            pairs.append((float(e),float(s),len(probes[i:i+2])))
    scales = {task:max(floor,sum(row[i]*row[2] for row in pairs)/count)
              for i,(task,floor) in enumerate((('ef',1.),('seg',.05)))}
    exp.scales = scales
    exp.train_mode()
    params = {n:p for n,p in exp.model.named_parameters() if p.requires_grad}
    groups = {label:[n for n in params if n.startswith(prefix)] for label,prefix in (
        ('encoder','backbone.blocks.0.'),('reader','backbone.feature_fusion.'),('writer','backbone.memory.'),
        ('ef_head','ef.'),('seg_head','seg.'))}
    before = {n:params[n].detach().cpu().clone() for names in groups.values() for n in names}
    opt = torch.optim.AdamW(params.values(),lr=sc['training']['lr'],weight_decay=sc['training']['weight_decay'])
    scaler = make_scaler(sc,dev)
    stress = exp.calibration_samples(1)
    beat(force=True,phase='gradient_smoke')
    def step():
        opt.zero_grad(set_to_none=True)
        with amp_context(sc,dev):
            value = exp.loss(stress)
        scaler.scale(value).backward()
        if not update_step(exp.model,opt,scaler,1.):
            raise ValueError('Preflight skipped a shared optimizer update')
    step()  # EF head's original all-zero last weight has to move once first.
    norms = {}
    names = groups['reader']+groups['writer']
    for i,task in enumerate(('ef','seg')):
        with amp_context(sc,dev):
            value = exp.loss_parts(stress)[i]
        grads = dict(zip(names,torch.autograd.grad(value,[params[n] for n in names],allow_unused=True),strict=True))
        norms[task] = {}
        for part in ('reader','writer'):
            selected = [grads[n] for n in groups[part] if grads[n] is not None]
            norm = sum(float(g.detach().float().square().sum()) for g in selected)**.5
            if not 0<norm<float('inf'):
                raise ValueError(f'{task} has no usable {part} gradient: {norm}')
            norms[task][part] = norm
    step()
    moved = {part:any(not torch.equal(before[n],params[n].detach().cpu()) for n in ns) for part,ns in groups.items()}
    if not all(moved.values()):
        raise ValueError(f'Stress updates did not change all shared blocks/heads: {moved}')
    return dict(scales=scales,train_scale_pairs=count,train_only_scales=True,replay=replayed,
                separate_task_gradient_norms=norms,changed_after_updates=moved,
                note='Disposable warm-up; formal optimizer and weights are reinitialized from A-R SSL400')


def donor_map(keys):
    keys = sorted(set(tuple(k) for k in keys))
    active = {(p,s,48+n+pad*65):(p,s,n,pad) for p,s,n,pad in keys if n+pad>16}
    if len(active)!=sum(k[2]+k[3]>16 for k in keys):
        raise ValueError('Donor strata identity collided')
    out = {k:k for k in keys}
    out.update((active[k],active[d]) for k,d in donors_for(active,731).items())
    if any((k[2:]!=d[2:]) or (k!=d and k[0]==d[0]) for k,d in out.items()):
        raise ValueError('Donors must have matching real/padded prefixes, different patients')
    return out


def paired_history(clean,swap):
    def key(row):
        return row['view'],row['sample_id'],tuple(row['key']),row.get('source_frame')
    a,b = sorted(clean,key=key),sorted(swap,key=key)
    if len(a)!=len(b) or [key(r) for r in a]!=[key(r) for r in b]:
        raise ValueError('History intervention changed observations')
    result = {}
    for view,task in joint.VIEWS.items():
        pairs = [(l,r) for l,r in zip(a,b,strict=True) if l['view']==view]
        result[view] = dict(total=len(pairs),actual=sum(r['history_intervened'] for _,r in pairs))
        for population in ('all','intervened'):
            chosen = [(l,r) for l,r in pairs if population=='all' or r['history_intervened']]
            if chosen:
                _,u = summarize([x for x,_ in chosen],task)
                _,v = summarize([y for _,y in chosen],task)
                result[view][population] = paired_bootstrap(u,v,'absolute_error' if task=='ef' else 'dice')
        keep = [(l,r) for l,r in pairs if not r['history_intervened']]
        fields = ('prediction',) if task=='ef' else ('intersection','predicted_pixels')
        result[view]['unaffected_exact'] = all(all(l[k]==r[k] for k in fields) for l,r in keep)
        if not result[view]['unaffected_exact']:
            raise ValueError('A no-prior/no-donor output changed during read-only intervention')
    return result


def formal_eval(config, args, output, historical):
    if config['smoke']:
        raise ValueError('A smoke experiment cannot open TEST')
    tag = config['run']['tag']
    d,summary,checkpoint,request = locked_checkpoint(args.root,tag,STAGE)
    if summary.get('smoke') or summary['kind']!='joint':
        raise ValueError('Expected a formal joint VAL selection')
    chosen = dict(epoch=summary['selected_epoch'],sha256=file_hash(checkpoint),selected_on='complete VAL composite only')
    bind(output/'endpoint_lock.json',chosen)
    cfg = request['config']; configure(cfg)
    exp = build_experiment(cfg,request['source'],torch.device(cfg['runtime']['device']))
    exp.model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'],strict=True)
    exp.model.requires_grad_(False).eval()
    runtime = read(d/'runtime.json')['selected']
    beat = Heartbeat(output,15)
    seed = cfg['data']['seed']
    recipes = cfg['data']
    ef = recipes['ef_recipe']['data']['manifest']
    seg = recipes['seg_recipe']['data']['coverage_manifest']
    for split in ('val','test'):
        target = output/split
        if verify_done(target):
            continue
        if split=='test':
            # The only place formal TEST labels are opened, after endpoint_lock.
            m = build_manifest(args.data_root,seed=seed,recent_frames=64,local_frames=16,max_prefix=0,
                               splits=('test',),minimum_frames=1)
            ef=seg=m
        bank = build_bank(ef,seg,split,seed,include_five=True)
        if split=='test':
            forbidden=set()
            for manifest in (recipes['ef_recipe']['data']['manifest'],recipes['seg_recipe']['data']['coverage_manifest']):
                dev = read(manifest)
                forbidden.update(r['patient'] for s in ('train','val') for r in dev[s])
            if set(bank.cases)&forbidden:
                raise ValueError('TEST overlaps supervised TRAIN or VAL')
        exp.val = joint.FixedEval(bank)
        exp.collect_states = split=='val'
        exp.donors,exp.clean_states = None,{}
        start = time.monotonic()
        def progress(**values):
            beat(**dict(values,phase=split+('_swap' if exp.donors is not None else '_natural')))
        _,metrics,patients,rows = evaluate(exp,cfg,runtime,progress)
        write_json(target/'natural.json',dict(metrics=metrics,patients=patients,observations=rows,checkpoint=chosen))
        from research_pipeline.variable_clip_eval import historical_result, historical_keys
        references = {}
        for task in ('ef','seg'):
            old = historical_result(split,task,historical[task]['checkpoint_sha256'],args.baseline_ef,
                                    args.source_root,args.source_tag)
            for view,kind in joint.VIEWS.items():
                if kind!=task:
                    continue
                obs = [r for r in rows if r['view']==view]
                ref = old['five' if view=='ef_five' else 'single'] if old else None
                keys = (sorted((r['patient'],r['key'][1],r['target']) for r in obs) if task=='ef' else historical_keys(obs,task))
                references[view] = (dict(metrics=ref['metrics'],location=ref['evidence'],matched=keys==ref['keys'])
                                    if ref else dict(matched=None,reason='sealed historical result not available'))
        write_json(target/'historical_references.json',dict(comparison='descriptive; independent FT recipes and budget differ',views=references))
        files=['natural.json','historical_references.json']
        if split=='val':
            exp.collect_states = False
            exp.donors = donor_map(exp.clean_states)
            _,different,_,swap = evaluate(exp,cfg,runtime,progress)
            report = paired_history(rows,swap)
            write_json(target/'read_swap.json',dict(metrics=different,pairs=report,donor_seed=731,
                       donors=[dict(recipient=k,donor=v) for k,v in exp.donors.items()],
                       intervention='only read receives independent natural donor prefix; writer prior is never replaced; effects can propagate naturally',
                       independently_trained_control=False))
            files.append('read_swap.json')
        write_json(target/'timing.json',dict(seconds=time.monotonic()-start,unique_windows=len(bank)))
        mark_done(target,files+['timing.json'])
        exp.clean_states = {}
    return chosen


def bind(path,value):
    if path.exists() and read(path)!=value:
        raise ValueError(f'Artifact binding changed: {path}; use a fresh tag')
    if not path.exists():
        write_json(path,value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('--tag',required=True)
    p.add_argument('--root',type=Path,default=Path('/root/autodl-fs/outputs_ar_joint'))
    p.add_argument('--source-root',type=Path,default=Path('/root/autodl-fs/outputs_cr_stage_a'))
    p.add_argument('--source-tag',default='patch8_stage_a_v1_AR')
    p.add_argument('--data-root',type=Path,default=Path('/root/autodl-tmp/datasets/EchoNet-Dynamic'))
    p.add_argument('--baseline-ef',type=Path,default=Path('/root/autodl-fs/outputs_ar_ef_pairing/result/ef_pair_20261125/ef_pairing'))
    p.add_argument('--cpu',action='store_true')
    args = p.parse_args()
    if args.cpu and args.action!='smoke':
        p.error('CPU is only for a smoke run')
    ref,recipes,source,history = original(args.source_root,args.source_tag)
    for recipe in recipes.values():
        if Path(read(recipe['data']['manifest'])['root']).resolve()!=args.data_root.resolve():
            raise ValueError('EchoNet root differs from original TRAIN/VAL')
    cfg = make_plan(ref,recipes,source,root=args.root,tag=args.tag,smoke=args.action=='smoke',cpu=args.cpu)
    if args.action=='plan':
        print(json.dumps(dict(source=source,training=cfg['training'],validation_reference=joint.VAL_REFERENCE,
                              stages=[STAGE],pairs_per_epoch=cfg['data']['pair_draws']),indent=2))
        return
    output = layout(cfg)['result']
    verify = output/'joint_control'
    beat = Heartbeat(verify,15)
    with run_lock(verify):
        identity = dict(source=file_hash(source),plan=digest(cfg),code=digest(code_identity([__file__])))
        bind(verify/'preflight_identity.json',identity)
        path = verify/'preflight.json'
        if not path.exists():
            beat(force=True,phase='preflight')
            write_json(path,preflight(cfg,source,beat))
        proof = read(path)
        cfg['stages'][0]['loss_scales'] = proof['scales']
        write_json(verify/'historical_independent_references.json',history)
        print(json.dumps(proof),flush=True)
        # Release the disposable preflight allocator's cached blocks before worker autotuning.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        execute(cfg)
        if args.action=='smoke':
            print('Joint smoke complete; no TEST read.',flush=True)
            return
        with StageDisplay(verify,'joint_locked_evaluation'):
            formal_eval(cfg,args,verify,history)
        tag=cfg['run']['tag']
        print(export_results(output,args.root/'exports'/f'{tag}.zip'),flush=True)
        beat(force=True,phase='done')


if __name__=='__main__':
    main()
