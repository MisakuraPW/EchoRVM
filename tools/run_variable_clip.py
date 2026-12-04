"""Matched variable-Clip continuation; smoke and plan never open TEST labels."""

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_pipeline.artifacts import ROOT, code_identity, export_results, file_hash, layout, run_lock, verify_done, write_json
from research_pipeline.cli import execute, source_path
from research_pipeline.config import safe_name, validate
from tools.evaluate_patch8_test import locked_checkpoint


AR_SSL400 = 'b2a06c2f7f8f61b58089053906aebcbe4525c1f71309969c2fe3ce85cacfcecb'
TASKS = {'ef': 'ef_l1_ft', 'seg': 'seg_full_coverage_ft'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def original(root, tag):
    from tools.run_patch8_stage_a import verify_inputs

    directory = root/'result'/tag/'pretrain'
    if not verify_done(directory):
        raise ValueError('The source must be the sealed independent A-R SSL400 run')
    request = read(directory/'request.json')['config']
    source = source_path(request, dict(source='@pretrain/epoch_0400'))
    summary = read(directory/'summary.json')
    if (file_hash(source) != AR_SSL400 or summary['epoch'] != 400 or
            summary['ssl_data_exposure'] != 'transductive_all_splits_unlabeled'):
        raise ValueError('Unexpected A-R SSL400 source or data exposure')
    ssl = verify_inputs(directory)
    if request['data'] != ssl['data'] or not request['data'].get('ssl_manifest'):
        raise ValueError('A-R request and sealed unlabeled data inventory do not match')
    configs = {}
    for task, name in TASKS.items():
        trained, _, _, fitted = locked_checkpoint(root,tag,name)
        protocol = verify_inputs(trained)
        config = fitted['config']
        if (protocol['source'] != AR_SSL400 or config['data'] != protocol['data'] or
                config['evaluation'] != protocol['evaluation'] or
                {k:v for k,v in config['training'].items() if k!='run_until_epoch'} != protocol['training']):
            raise ValueError(f'{task}: request does not match the sealed A-R task protocol')
        configs[task] = config
        path = Path(config['data']['manifest'])
        if 'test' in read(path):
            raise ValueError('Downstream manifest must not contain TEST')
        if task == 'seg' and 'test' in read(config['data']['coverage_manifest']):
            raise ValueError('Coverage manifest must not contain TEST')
    return request, configs, source


def build_plan(ref, task_cfgs, source, *, root, tag, cap=64, ft_epochs=100, smoke=False, cpu=False):
    if not 16 <= cap <= 64 or not 1 <= ft_epochs <= 100:
        raise ValueError('Require 16..64 length cap and 1..100 matched FT epochs')
    result = copy.deepcopy(ref)
    result.pop('stage', None)
    result.update(adapter='research_pipeline.variable_clip:build',
                  run=dict(root=str(root), tag=safe_name(tag+('_smoke' if smoke else ''))),
                  smoke=smoke, stages=[])
    def stage(name, request, ckpt, mode, evaluation, **extra):
        options = {key:copy.deepcopy(request[key]) for key in ('data','model','runtime','training','evaluation')}
        options['model']['overrides'] = {}
        options['runtime'].update(precision='bf16', batch_candidates=[1,2,4,8,16,32],
                                  checkpoint_candidates=[False,True], evict_completed_feature_caches=False)
        options['runtime']['probe_timeout_seconds'] = max(420, options['runtime']['probe_timeout_seconds'])
        options['training'].update(schedule_epochs=None, run_until_epoch=None, resume_every=1,
                                   keep_snapshots=0, save_epochs=[])
        if smoke or cpu:
            options['runtime'].update(autotune=False, micro_batch=1, worker_candidates=[0])
        if cpu:
            options['runtime'].update(device='cpu', precision='fp32')
        if smoke:
            options['data'].update(limit_train=4, limit_val=2, diagnostic_cases=2)
            options['training'].update(effective_batch=2, eval_every=1, tensorboard=False)
        value = dict(id=name, kind=request['stage']['kind'], mode='finetune', source=ckpt,
                     length_cap=cap, partition=mode, eval_partition=evaluation, **options, **extra)
        for key in ('exit_name','append_boundary','head_dim','head_depth','head_heads','ef_temporal_relation'):
            if key in request['stage']:
                value[key] = request['stage'][key]
        result['stages'].append(value)
        return value
    ssl, ft, actor, more = (1,1,1,1) if smoke else (40,ft_epochs,2,20)
    for arm, mode in (('F',16), ('M','random')):
        s = stage(f'{arm}_ssl', ref, source, mode, 16)
        s['data']['augmentation'] = {'enabled':False}
        s['training'].update(epochs=ssl, lr=2e-5, warmup_epochs=min(2,ssl), patience=None,
                             eval_every=1 if smoke else 10, save_epochs=[] if smoke else [0,10,20,40])
    for task, request in task_cfgs.items():
        for arm, mode in (('F',16), ('M','random')):
            value = stage(f'{arm}_{task}', request, f'@{arm}_ssl/final', mode, 16, common_ssl=source)
            # A predeclared common endpoint makes the optimizer forks exact; VAL still selects inference weights.
            value['training'].update(epochs=ft, patience=None, warmup_epochs=0,
                                     checkpoint_every=10, save_epochs=[] if smoke else [10] if ft>=10 else [])
        value = stage(f'A_{task}', request, f'@M_{task}/final', 'sample','argmax', phase='actor',
                      actor_batch=2 if smoke else 16)
        value['training'].update(epochs=actor, effective_batch=2 if smoke else 16, patience=None,
                                 lr=1e-4, weight_decay=1e-4, warmup_epochs=0, lr_schedule='constant', clip_norm=1.)
        for arm, parent, train, infer in (('Fplus','F',16,16), ('Mplus','M','random',16), ('J','M','mix','argmax')):
            value = stage(f'{arm}_{task}', request, f'@{parent}_{task}/final' if arm!='J' else f'@A_{task}/final',
                          train, infer, phase='joint' if arm=='J' else 'continue', learner_parent=f'{parent}_{task}',
                          epoch_offset=ft, warm_actor_epochs=actor, actor_batch=2 if smoke else 16)
            value['training'].update(epochs=more, patience=None, warmup_epochs=0, select_from_epoch=max(1,more-1))
    return validate(result)


def preflight(config, source):
    """Stress both full task heads, encoder and SSL decoder at the locked cap."""
    import torch
    from research_pipeline.cli import configure
    from research_pipeline.config import stage_config
    from research_pipeline.engine import amp_context, build_experiment
    from models.variable_clip import segment

    reports = {}
    for kind in ('mae','ef','seg'):
        stage = next(s for s in config['stages'] if s['kind']==kind)
        cfg = stage_config(config, stage)
        configure(cfg)
        device = torch.device(cfg['runtime']['device'])
        exp = build_experiment(cfg, source, device)
        exp.set_checkpointing(True)
        exp.model.train()
        cap = stage['length_cap']
        video = torch.rand(1, cap, exp.backbone.in_chans, exp.backbone.img_size, exp.backbone.img_size, device=device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        with amp_context(cfg, device):
            past = video.new_zeros(1,1,exp.backbone.embed_dim)
            visible = torch.arange(exp.backbone.visible_spatial_tokens(0),device=device)[None] if kind=='mae' else None
            native, state, decoded = segment(exp.backbone, video, past, visible)
            if kind=='mae':
                result = decoded
            elif kind=='ef':
                result = exp.model.head(native.mean(2).repeat_interleave(2,1)[:,:cap],0)
            else:
                result = exp.model.head(native[:,-1],exp.backbone.token_grid[1])
            loss = result.float().square().mean()+state.float().square().mean()
        loss.backward()
        if not bool(loss.isfinite()) or not any(p.grad is not None and bool(p.grad.isfinite().all())
                                               for p in exp.backbone.blocks.parameters()):
            raise ValueError('Preflight failed to produce a finite encoder gradient')
        reports[kind] = dict(length=cap, loss=float(loss.detach()), peak_allocated_bytes=
                             torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0)
        print(f'P0 {kind}: cap={cap} forward/backward OK',flush=True)
        del exp, loss, result, native, state, decoded
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True)
    parser.add_argument('--root',type=Path,default=Path('/root/autodl-fs/outputs_variable_clip'))
    parser.add_argument('--source-root',type=Path,default=Path('/root/autodl-fs/outputs_cr_stage_a'))
    parser.add_argument('--source-tag',default='patch8_stage_a_v1_AR')
    parser.add_argument('--data-root',type=Path,default=Path('/root/autodl-tmp/datasets/EchoNet-Dynamic'))
    parser.add_argument('--length-cap',type=int,default=64)
    parser.add_argument('--ft-epochs',type=int,default=100)
    parser.add_argument('--cpu',action='store_true',help='Only for smoke')
    args = parser.parse_args()
    if args.cpu and args.action!='smoke':
        parser.error('--cpu is for smoke only')
    ref, task_cfgs, source = original(args.source_root,args.source_tag)
    for request in task_cfgs.values():
        if Path(read(request['data']['manifest'])['root']).resolve() != args.data_root.resolve():
            raise ValueError('Dataset root differs from the sealed A-R TRAIN/VAL protocol')
    cfg = build_plan(ref,task_cfgs,source,root=args.root,tag=args.tag,cap=args.length_cap,
                     ft_epochs=args.ft_epochs,smoke=args.action=='smoke',cpu=args.cpu)
    if args.action=='plan':
        print(json.dumps(cfg,indent=2)); return
    out = layout(cfg)['result']/'variable_clip_control'
    with run_lock(out):
        fingerprint = dict(config=cfg,source=file_hash(source),code=code_identity([__file__]))
        path = out/'preflight.json'
        if path.exists():
            if read(path)['identity'] != fingerprint:
                raise ValueError('Preflight identity changed; use a fresh tag')
        else:
            write_json(path, dict(identity=fingerprint, trials=preflight(cfg,source)))
        execute(cfg)
        from research_pipeline.variable_clip_eval import audits, matched_summary
        audits(cfg,out)
        if args.action=='smoke':
            print('Smoke finished, TEST labels unopened.',flush=True)
            return
        stages = [s['id'] for s in cfg['stages'] if s['kind'] in TASKS]
        subprocess.run([sys.executable,'-u',str(ROOT/'tools/evaluate_patch8_test.py'),
                        '--root',str(args.root),'--tag',cfg['run']['tag'],'--data-root',str(args.data_root),
                        '--stages',*stages],cwd=ROOT,check=True)
        matched_summary(cfg,out)
        export_results(layout(cfg)['result'],args.root/'exports'/f"{cfg['run']['tag']}.zip")
        export_results(args.root/'result'/(cfg['run']['tag']+'_test'),
                       args.root/'exports'/f"{cfg['run']['tag']}_test.zip")


if __name__=='__main__':
    main()
