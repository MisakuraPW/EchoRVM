"""E0 then EC. Independent pretraining stages, fixed final checkpoints, no task labels."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from research_pipeline import ar_ec
from research_pipeline.artifacts import file_hash,layout,verify_done,write_json
from research_pipeline.config import DEFAULTS,merge,stage_config,validate
from research_pipeline.cli import execute
from tools.run_patch8_stage_a import read

FS = Path('/root/autodl-fs')
ROOT = FS/'outputs_ar_ec'
PARENT = FS/'outputs_cr_stage_a'
TAG = 'patch8_stage_a_v1_AR'
SOURCE = PARENT/'ckpt'/TAG/'pretrain/epoch_0400.pt'


def plan(tag,smoke):
    prior = PARENT/'result'/TAG/'pretrain'
    if not verify_done(prior) or file_hash(SOURCE)!=ar_ec.SOURCE:
        raise ValueError('Original run or weight not sealed')
    ref = read(prior/'request.json')['config']
    cfg = merge(DEFAULTS,dict(adapter='research_pipeline.ar_ec:build',
                run=dict(root=str(ROOT),tag=tag+('_smoke' if smoke else '')),
                data=ref['data'],runtime=ref['runtime'],training=ref['training'],smoke=smoke,
                stages=[dict(id=k,kind='mae',source=str(SOURCE)) for k in ('E0','EC')]))
    data = cfg['data']
    if (data['recent_frames'],data['max_prefix'],data['augmentation']['enabled'])!=(64,0,False):
        raise ValueError('Wrong source data protocol')
    data.pop('manifest',None)
    data['ssl_train_only'] = True
    pins = [] if smoke else [10,20,40]
    cfg['training'].update(epochs=1 if smoke else 40,lr=2e-5,warmup_epochs=1 if smoke else 2,
            patience=None,eval_every=1 if smoke else 10,checkpoint_every=10,resume_every=1,
            effective_batch=2 if smoke else 64,save_epochs=pins,pin_resume_epochs=pins,tensorboard=False)
    cfg['runtime'].update(evict_completed_feature_caches=False,precision='bf16',min_free_gb=6)
    if smoke:
        data.update(limit_train=4,limit_val=2,diagnostic_cases=2)
        cfg['runtime'].update(autotune=False,micro_batch=1,worker_candidates=[0])
    return validate(cfg)


def audit(cfg):
    from research_pipeline.mae_execution import active_clip_loss
    from research_pipeline.artifacts import digest
    checks = {}
    for stage in cfg['stages']:
        exp = ar_ec.build(stage_config(cfg,stage),stage,SOURCE,'cuda')
        exp.train.set_epoch(400)
        exp.train_mode()
        sample = exp.calibration_samples(1)[0]
        sample['video'] = sample['video'][:64]
        m = exp.model
        normal = exp._mae([sample])['loss']
        fast = active_clip_loss(m,[sample],42+400*1000003)
        torch.testing.assert_close(normal,fast,atol=2e-5,rtol=2e-5)
        fast.backward()
        def norm(layer):
            return float(sum(p.grad.float().square().sum() for p in layer.parameters() if p.grad is not None)**.5)
        grads = {name:norm(getattr(m,name)) for name in ('feature_fusion','memory','memory_to_decoder','memory_fusion')}
        import math
        if any(not math.isfinite(v) or (v==0)!=(k=='memory_to_decoder' and stage['id']=='EC')
               for k,v in grads.items()):
            raise ValueError(grads)
        key = digest([exp.train[i]['frame_indices'].tolist() for i in range(4)])
        checks[stage['id']] = dict(grads=grads,loss=float(fast.detach()),window_digest=key)
        del normal,fast,m,exp
    if checks['E0']['window_digest']!=checks['EC']['window_digest']:
        raise ValueError('Unmatched draws')
    print('Real TRAIN audit',checks,flush=True)
    write_json(layout(cfg)['result']/'smoke_audit.json',checks)


def verify(cfg):
    for stage in cfg['stages']:
        d = layout(cfg,stage['id'])
        report = read(d['result']/'summary.json')
        if (not verify_done(d['result']) or report['epoch']!=cfg['training']['epochs'] or
                report['selected_epoch']!=report['epoch'] or report['ssl_data_exposure']!='train_only_unlabeled'):
            raise ValueError('Incomplete continuation')
        for epoch in cfg['training']['pin_resume_epochs']:
            saved = torch.load(d['ckpt']/f'resume_epoch_{epoch:04d}.pt',map_location='cpu',weights_only=False)
            if saved['progress']['epoch']!=epoch or not saved['optimizer']['state']:
                raise ValueError('Missing optimizer recovery')
            del saved


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True)
    args = parser.parse_args()
    cfg = plan(args.tag,args.action=='smoke')
    if args.action=='plan':
        print(cfg)
    else:
        if args.action=='smoke':
            audit(cfg)
        execute(cfg)
        verify(cfg)
