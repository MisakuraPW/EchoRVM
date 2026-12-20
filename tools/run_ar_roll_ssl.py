"""Run matched RR/RS and, by default, locked probes. No refit of earlier arms."""
import argparse
import csv
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from research_pipeline import ar_roll_ssl as roll
from research_pipeline.ssl_data import train_subset,load_ssl_manifest
from research_pipeline.artifacts import layout,verify_done,digest,file_hash,write_json
from research_pipeline.config import stage_config,validate
from tools import run_ar_ec as ec, run_ar_ec_probes as probes
from tools.run_patch8_stage_a import read


def plan(tag,smoke):
    cfg = ec.plan(tag,smoke)
    cfg['adapter'] = 'research_pipeline.ar_roll_ssl:build'
    for stage,name in zip(cfg['stages'],('RR','RS'),strict=True):
        stage['id'] = name
    cfg['training'].update(epochs=1 if smoke else 20,effective_batch=2 if smoke else 32,
        warmup_epochs=1,eval_every=1 if smoke else 5,
        save_epochs=[] if smoke else [20],checkpoint_every=20,
        pin_resume_epochs=[] if smoke else [10,20])
    cfg['runtime'].update(batch_candidates=[8,16,32],thread_candidates=[2],
                          probe_updates=4,probe_warmup_updates=1)
    return validate(cfg)


def audit(cfg):
    rows = {}
    for stage in cfg['stages']:
        exp = roll.build(stage_config(cfg,stage),stage,ec.SOURCE,'cuda')
        exp.train.set_epoch(400)
        sample = exp.calibration_samples(1)
        trace = []
        val = roll.objective(exp.model,sample,42+400*1000003,exp.carry,trace)
        errors,states,masks = zip(*trace)
        late = torch.stack(errors[4:]).sum()
        grad = torch.autograd.grad(late,states[3],allow_unused=True)[0]
        if len(trace)!=8 or not torch.isfinite(val).all() or (exp.carry and
                (grad is None or not grad.isfinite().all() or not grad.norm()>0)) or (not exp.carry and grad is not None):
            raise ValueError('Boundary gradient failed')
        rows[stage['id']] = dict(gradient=0 if grad is None else float(grad.norm()),
                 prefix=[float(v.detach()) for v in errors[:4]],
                 windows=digest(sample[0]['frame_indices'].tolist()),
                 masks=digest(torch.stack(masks).cpu().tolist()))
        del exp,trace,late,errors,states,val
    for key in ('prefix','windows','masks'):
        if rows['RR'][key]!=rows['RS'][key]:
            raise ValueError('Mismatched '+key)
    print('RR/RS boundary',rows,flush=True)
    write_json(layout(cfg)['result']/'boundary.json',rows)


def budget(cfg):
    src = read(ec.PARENT/'result'/ec.TAG/'pretrain/request.json')['config']['data']
    inventory = train_subset(load_ssl_manifest(src['ssl_manifest']))
    cases = inventory['videos']
    signatures = []
    windows = sum(min(c['frames']//16,4)*16 for c in cases)
    for epoch in range(cfg['training']['epochs']):
        draws = [roll.draw(c,400+epoch) for c in cases]
        if sum(a[0] for a in draws)!=windows:
            raise ValueError('Budget drift')
        signatures.append(digest(draws))
    count = len(cases)
    n = sum(c['frames']>=128 for c in cases)
    if count!=7465 or 20*((count+31)//32)!=40*((count+63)//64):
        raise ValueError('Physical budget no longer matched')
    return dict(train=count,adjacent=n,short=count-n,frames_per_epoch=2*windows,
                formal_updates=20*((count+31)//32),draw_digests=signatures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg = plan(args.tag,smoke)
    info = budget(cfg)
    print('Physical budget',info,flush=True)
    if args.action=='plan':
        return
    if smoke:
        audit(cfg)
    write_json(layout(cfg)['result']/'physical_budget.json',info)
    ec.execute(cfg)
    ec.verify(cfg)
    paths = {}
    prior = None
    for stage in cfg['stages']:
        name = stage['id']
        d = layout(cfg,name)
        src = d['ckpt']/'final.pt'
        if not verify_done(d['result']) or file_hash(src)!=read(d['result']/'summary.json')['checkpoints']['final.pt']['sha256']:
            raise ValueError('Rolling source not sealed')
        with (d['result']/'metrics.csv').open(encoding='utf-8-sig') as f:
            records = list(csv.DictReader(f))
        keys = ('epoch','successful_updates','observed_frames','visited_windows','window_sequence_sha256')
        actual = [tuple(row[k] for k in keys) for row in records]
        if prior is not None and prior!=actual:
            raise ValueError('Different RR/RS exposure')
        if not smoke and (len(records)!=20 or int(records[-1]['successful_updates'])!=info['formal_updates']
                or any(int(r['observed_frames'])!=info['frames_per_epoch'] for r in records)):
            raise ValueError('Wrong physical budget')
        prior = actual
        paths[name] = src
    probes.run(args.tag,smoke,rolling_sources=paths)


if __name__=='__main__':
    main()
