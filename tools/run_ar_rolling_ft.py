"""B1: only EF supervision changes. Independent held-out evaluation after VAL lock."""
import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch

from research_pipeline.artifacts import file_hash, layout, run_lock, write_json, verify_done, mark_done
from research_pipeline.cli import configure, execute
from research_pipeline.config import safe_name, stage_config, validate
from research_pipeline.engine import build_experiment
from tools.run_ar_motion_ft import plan as matched
from tools.run_ar_rolling import trajectory, ROOT, FS, LOCKS
from tools.run_patch8_stage_a import lock_selection

SSL = 'b2a06c2f7f8f61b58089053906aebecb4525c1f71309969c2fe3ce85cacfcecb'


def plan(args):
    cfg,ref,manifest = matched(args)
    stage = cfg['stages'][0]
    stage.pop('motion_arm')
    stage.update(id='B1')
    cfg.update(adapter='research_pipeline.ar_rolling:build',stages=[stage])
    if file_hash(stage['source'])!=SSL or file_hash(ref[2])!=LOCKS['ef'][1]:
        raise ValueError('Wrong A-R parent')
    if args.action!='smoke':
        cfg['training'].update(epochs=32,patience=8,resume_every=1,min_delta=0.)
        cfg['runtime'].update(batch_candidates=[2,4,8,16,32],worker_candidates=[2,4],
                              probe_warmup_updates=1,probe_updates=3)
        assert cfg['training']['effective_batch']==32
    return validate(cfg),ref,manifest


def probe(cfg,source,dest):
    settings = stage_config(cfg,cfg['stages'][0])
    configure(settings)
    device = torch.device(settings['runtime']['device'])
    exp = build_experiment(settings,source,device)
    row = exp.calibration_samples(1)[0]
    x = row['video'][None].to(device)
    assert x.size(1)==128 and torch.equal(row['frame_indices'].diff(),torch.ones(127,dtype=torch.long))
    net = exp.model.train()
    opt = torch.optim.AdamW(net.parameters(),lr=1e-5)
    exp.loss([row]).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    net.eval()
    norms = {}
    if hasattr(net,'query'):
        from types import SimpleNamespace
        from tools.probe_ar_compact_cache import run_stream
        with torch.no_grad():
            assert not torch.count_nonzero(net.query.weight)
            plain = SimpleNamespace(head=net.head,backbone=net.backbone)
            torch.testing.assert_close(trajectory(net,x),trajectory(plain,x),atol=0,rtol=0)
        exp.loss([row]).backward()
        norms['query_loss'] = float(net.query.weight.grad.norm())
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            assert torch.count_nonzero(net.query.weight)
            compact,_ = run_stream(net,x,True,True)
            torch.testing.assert_close(trajectory(net,x),compact,atol=.0001,rtol=0)
    with torch.no_grad():
        reads = trajectory(net,x)
        standard = net([dict(video=x[0,:64],prefix_frames=0)])*100
        torch.testing.assert_close(reads[:,0],standard,atol=.0001,rtol=0)
        varied = x.clone()
        varied[:,64:] = 0
        torch.testing.assert_close(trajectory(net,varied)[:,0],reads[:,0],atol=.0001,rtol=0)
        expected = (reads-row['target'].item()).abs().mean()
        torch.testing.assert_close(exp.loss([row]),expected)
    x.requires_grad_(True)
    trajectory(net,x)[:,-1].sum().backward()
    norms['outside_fifo'] = float(x.grad[:,:16].norm())
    for name in ('feature_fusion','memory'):
        norms[name] = sum(float(p.grad.norm()) for p in getattr(net.backbone,name).parameters() if p.grad is not None)
    if not all(0<v<float('inf') for v in norms.values()):
        raise ValueError(norms)
    write_json(dest/'gradient_check.json',dict(norms=norms,first_delta=float(abs(standard-reads[:,0])),
               future_check=True,real_frames=128,discarded_update=True))
    print('Real TRAIN probe:',norms,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('--tag',required=True,type=safe_name)
    p.set_defaults(cpu=False,stage_a_root=FS/'outputs_cr_stage_a',stage_a_tag='patch8_stage_a_v1_AR',
                   root=ROOT,data_root=Path('/root/autodl-tmp/datasets/EchoNet-Dynamic'),
                   e0=FS/'outputs_ar_ef_pairing/result/ef_pair_20261125/ef_pairing')
    args = p.parse_args()
    cfg,ref,manifest = plan(args)
    source = ref[3]['source']
    print(cfg['run'],cfg['training'],flush=True)
    if args.action=='plan':
        return
    dest = layout(cfg)['result']/'rolling'
    smoke = args.action=='smoke'
    with run_lock(dest):
        if verify_done(dest):
            return
        if shutil.disk_usage(ROOT).free<5*1024**3:
            raise OSError('Require 5 GiB free')
        lock_selection(dest/'protocol.json',dict(config=cfg,ssl=SSL,baseline=file_hash(ref[2]),
            selection='VAL real 128 from start 0, MAE of five-read mean; earlier exact ties',
            code={f.name:file_hash(f) for f in (Path(__file__),Path(__file__).with_name('run_ar_rolling.py'))}))
        if smoke:
            probe(cfg,source,dest)
            torch.cuda.empty_cache()
        execute(cfg,only=['B1'])
        if smoke:
            mark_done(dest,['protocol.json','gradient_check.json'])
            return
        from tools.ar_rolling_endpoint import evaluate
        evaluate(cfg,args,ref,manifest,dest)


if __name__=='__main__':
    main()
