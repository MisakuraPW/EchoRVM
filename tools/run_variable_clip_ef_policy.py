"""One learned-cut EF candidate: VAL-locked M warm start, then fresh joint FT."""

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_pipeline.artifacts import ROOT, export_results, layout, mark_done, run_lock, verify_done, write_json
from research_pipeline.cli import execute
from research_pipeline.config import safe_name, stage_config, validate
from tools.evaluate_patch8_test import locked_checkpoint
from tools.run_variable_clip import read


PARENT_TAG = 'variable_clip_m_20261204_probe_fix'
PARENT_SHA256 = '04f0fecb03fc9dbcebc2c75aa1f40906a0485cc2204f08d275c34a61c7dd0248'


def build_plan(parent, endpoint, selected, *, tag, joint_epochs=12, smoke=False):
    if joint_epochs not in (8, 12):
        raise ValueError('Lock either 8 or 12 learner epochs before running')
    cfg = copy.deepcopy(parent)
    m, = [s for s in cfg['stages'] if s['id']=='M_ef' and s['kind']=='ef' and s.get('compare_variable')]
    m.pop('compare_variable')
    cfg['run']['tag'] = safe_name(tag+('_smoke' if smoke else ''))
    cfg['smoke'] = smoke
    warm, joint, actor_batch = (1,1,2) if smoke else (2,joint_epochs,16)
    a = dict(copy.deepcopy(m), id='A_ef', source=str(endpoint), phase='actor', partition='sample',
             eval_partition='argmax', epoch_offset=selected['epoch'], actor_batch=actor_batch)
    a['training'].update(epochs=warm, effective_batch=actor_batch, patience=None, min_delta=0.,
                         eval_every=1, lr=1e-4, weight_decay=1e-4, lr_schedule='constant', clip_norm=1.)
    j = dict(copy.deepcopy(m), id='J_ef', source='@A_ef/final', phase='joint', partition='mix',
             eval_partition='argmax', epoch_offset=selected['epoch']+warm, warm_actor_epochs=warm,
             actor_batch=actor_batch, fresh_learner_optimizer=True, compare_learned_cuts=True,
             joint_actor_epochs=list(range(0,joint,4)))
    j['training'].update(epochs=joint, patience=None, min_delta=0., eval_every=1, select_from_epoch=1,
                         monitor='task', lr=1e-5, warmup_epochs=0, lr_schedule='constant')
    cfg['stages'] = [a,j]
    for s in cfg['stages']:
        s['runtime'].update(probe_warmup_updates=1, probe_updates=3)
        if smoke:
            s['runtime'].update(autotune=False, micro_batch=1, worker_candidates=[0])
            s['data'].update(limit_train=4, limit_val=2)
            s['training'].update(effective_batch=2, tensorboard=False)
    cfg['policy_parent'] = dict(checkpoint=str(endpoint), sha256=selected['checkpoints'][selected['best_file']]['sha256'],
                                selected_epoch=selected['selected_epoch'], trained_epochs=selected['epoch'],
                                optimizer='fresh learner AdamW; only the new policy warm-up optimizer is carried')
    return validate(cfg)


def replay(parent_request, cfg, endpoint):
    import torch
    from research_pipeline.cli import configure
    from research_pipeline.engine import amp_context, build_experiment
    from research_pipeline.variable_clip_eval import frame_coverage

    warm = stage_config(cfg,cfg['stages'][0])
    configure(warm)
    device = torch.device(warm['runtime']['device'])
    reference = build_experiment(parent_request['config'],parent_request['source'],device)
    reference.model.load_state_dict(torch.load(endpoint,map_location='cpu',weights_only=False)['model'],strict=True)
    candidate = build_experiment(warm,str(endpoint),device)
    reference.model.eval()
    candidate.model.eval()
    if (not any(p.requires_grad for p in candidate.model.policy.parameters()) or
            any(p.requires_grad for p in candidate.backbone.parameters()) or
            any(p.requires_grad for p in candidate.model.head.parameters())):
        raise ValueError('Warm-up must train only the policy')
    differences, counts = {}, {}
    with torch.no_grad(), amp_context(warm,device):
        for split in ('train','val'):
            dataset = getattr(reference,split)
            counts[split] = min(2,len(dataset))
            if not counts[split]:
                raise ValueError(f'M replay requires a nonempty {split} split')
            samples = [dataset[i] for i in range(counts[split])]
            _, ref = reference.evaluate_paths(samples,mode=16)
            _, got = candidate.evaluate_paths(samples,mode=16)
            if frame_coverage(ref)!=frame_coverage(got):
                raise ValueError('The M replay changed source frames')
            differences[split] = max(abs(a['prediction']-b['prediction']) for a,b in zip(ref,got,strict=True))
            if differences[split] > 1e-5:
                raise ValueError(f'Fixed16 replay differs from M: {differences[split]} pp')
    return dict(max_replay_error_pp=differences, cases=counts, evaluation='TRAIN/VAL only')


def report(cfg, parent_root, output):
    from research_pipeline.metrics import paired_bootstrap
    from research_pipeline.variable_clip import path_stats
    from research_pipeline.variable_clip_eval import frame_coverage

    root = layout(cfg)['result']
    history = read(parent_root/'variable_clip_control'/'comparison.json')
    result = dict(source=cfg['policy_parent'], stage='J_ef',
                  selection='minimum complete single-window VAL argmax MAE; earliest on tie',
                  interpretation='Only same-weight controls isolate cut choice; improvements over M or A-R may be extra FT.')
    for split, suffix in [('val','val_full'),('test','test')]:
        stages = root.with_name(root.name+'_'+suffix)
        parents = parent_root.with_name(parent_root.name+'_'+suffix)
        native = stages/'J_ef'
        fixed = stages/'partition_fixed16'/'J_ef'
        permuted = stages/'partition_permuted'/'J_ef'
        prior = parents/'M_ef'
        if not all(verify_done(p) for p in (native,fixed,permuted,prior)):
            raise ValueError('A J-EF comparison arm is not sealed')
        obs = read(native/'observations.json')
        cases = frame_coverage(obs)
        score = result[split] = dict(native=read(native/'summary.json'), paths={}, deltas={}, controls={})
        candidate = read(native/'patients.json')
        native_paths = [tuple(r['partition_lengths']) for r in obs]
        for label, directory in [('native',native),('fixed16',fixed),('permuted',permuted),('M_fixed16',prior)]:
            other = read(directory/'observations.json')
            if cases != frame_coverage(other):
                raise ValueError(f'J-EF comparison is not window-matched for {split}/{label}')
            summary = read(directory/'summary.json')
            expected = cfg['policy_parent']['sha256'] if label == 'M_fixed16' else score['native']['checkpoint_sha256']
            if summary['checkpoint_sha256'] != expected:
                raise ValueError(f'Mismatched locked checkpoint for {split}/{label}')
            paths = [tuple(r['partition_lengths']) for r in other]
            score['paths'][label] = dict(path_stats(paths,[len(r['source_frame_ids']) for r in other]),
                                         different_from_native=sum(a != b for a,b in zip(native_paths,paths))/len(obs),
                                         distinct_paths=len(set(paths)))
            if label != 'native':
                score['controls'][label] = summary
                score['deltas'][label] = paired_bootstrap(read(directory/'patients.json'),candidate,'absolute_error')
        from collections import Counter
        donor_paths = read(permuted/'permutation.json')['paths']
        if Counter(native_paths) != Counter(tuple(p) for p in donor_paths.values()):
            raise ValueError('Permuted controls no longer preserve the native path distribution')
        if any(tuple(r['partition_lengths']) != tuple(donor_paths[r['sample_id']])
               for r in read(permuted/'observations.json')):
            raise ValueError('The permutation was not used for prediction')
        score['M_fixed16_five'] = read(prior/'multiwindow.json')['metrics']
        score['AR400_historical'] = {w:e['AR400'] for w,e in history[split]['M_ef']['endpoints'].items()}
    write_json(output/'comparison.json',result)
    mark_done(output,['comparison.json','replay.json'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True)
    parser.add_argument('--root',type=Path,default=Path('/root/autodl-fs/outputs_variable_clip'))
    parser.add_argument('--data-root',type=Path,default=Path('/root/autodl-tmp/datasets/EchoNet-Dynamic'))
    parser.add_argument('--joint-epochs',type=int,choices=[8,12],default=12)
    args = parser.parse_args()
    parent_root = args.root/'result'/PARENT_TAG
    _, selected, endpoint, request = locked_checkpoint(args.root,PARENT_TAG,'M_ef')
    if (selected['selected_epoch'],selected['checkpoints'][selected['best_file']]['sha256']) != (19,PARENT_SHA256):
        raise ValueError('Expected the locked M-EF epoch 19, not the final epoch')
    parent = read(parent_root/'plan.json')
    data = read(request['config']['data']['manifest'])
    if 'test' in data or Path(data['root']).resolve()!=args.data_root.resolve():
        raise ValueError('Expected the original TRAIN/VAL manifest and data root')
    cfg = build_plan(parent,endpoint,selected,tag=args.tag,joint_epochs=args.joint_epochs,smoke=args.action=='smoke')
    if args.action=='plan':
        print(json.dumps(cfg,indent=2))
        return
    root = layout(cfg)['result']
    output = root/'learned_cut_comparison'
    with run_lock(output):
        if not (output/'replay.json').exists():
            write_json(output/'replay.json',replay(request,cfg,endpoint))
        execute(cfg)
        if args.action=='smoke':
            print('Policy warm-up and full learner smoke complete; TEST labels unopened.',flush=True)
            return
        tag = cfg['run']['tag']
        command = [sys.executable,'-u',str(ROOT/'tools/evaluate_patch8_test.py'),'--root',str(args.root),
                   '--tag',tag,'--data-root',str(args.data_root),'--stages','J_ef']
        for split in ('val_full','test'):
            for variant in ([],['--partition-variant','fixed16'],['--partition-variant','permuted']):
                subprocess.run([*command,'--split',split,*variant],cwd=ROOT,check=True)
        report(cfg,parent_root,output)
        for suffix in ('','_val_full','_test'):
            export_results(root.with_name(tag+suffix),args.root/'exports'/f'{tag}{suffix}.zip')


if __name__=='__main__':
    main()
