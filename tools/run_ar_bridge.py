"""Nested-view SSL continuation with paired, frozen EF and segmentation transfer."""
import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from research_pipeline import ar_bridge, ar_ec, mae_execution
from research_pipeline.artifacts import digest, file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name, stage_config, validate
from tools import report_ar_ec as report, run_ar_ec as ec, run_ar_ec_probes as probes
from tools.run_ar_ep import panel
from tools.run_ar_extension import check_exposure, source
from tools.run_ar_t1 import archive
from tools.run_ar_t7 import align
from tools.run_patch8_stage_a import lock_selection, read

ROOT = ec.FS / 'outputs_ar_bridge'
ARM = 'EBridge'
SSL_FILES = ['metrics.csv', 'summary.json', 'runtime.json', 'frozen_integrity.json']
TRANSFER = ['ef.csv', 'seg.csv', 'lock.json', 'val_ef.csv', 'val_seg.csv', 'val.json']
COMMON = SSL_FILES + TRANSFER + ['protocol.json', 'calibration.json', 'mechanism.json',
                                 'decision.json', 'probe.json']
FORMAL = COMMON + ['TEST_LOCK.json', 'test.json', 'test_reference.json', 'training.png']


def plan(tag, smoke):
    cfg = ec.plan(tag, smoke)
    cfg['adapter'] = 'research_pipeline.ar_bridge:build'
    cfg['stages'] = [dict(id=ARM, kind='mae', source=str(ec.SOURCE))]
    if not smoke:
        cfg['runtime'].update(batch_candidates=[16, 32], checkpoint_candidates=[False],
                              thread_candidates=[2, 4], probe_updates=4, probe_warmup_updates=1)
    return validate(cfg)


def calibrate(cfg):
    """Set auxiliary strength once on a TRAIN panel. Bound gradient load on both paths."""
    stage = cfg['stages'][0]
    cfg['model']['bridge'] = dict(source=ar_ec.SOURCE, weight=.1)
    exp = ar_bridge.build(stage_config(cfg, stage), stage, ec.SOURCE, 'cuda')
    m = exp.model.cuda().eval()
    samples = panel(exp)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pixel, space, motion = exp.components(samples)
        with torch.no_grad():
            baseline = mae_execution.active_clip_loss(m, samples, exp.seed + 400 * 1000003)
            torch.testing.assert_close(pixel, baseline, atol=2e-5, rtol=2e-5)
    params = [p for layer in (m.memory, m.feature_fusion, m.blocks[6]) for p in layer.parameters()]
    def norms(loss):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        squares = {id(p): g.float().square().sum() for p, g in zip(params, grads) if g is not None}
        return torch.stack([sum(squares[id(p)] for p in layer.parameters() if id(p) in squares).sqrt()
                            for layer in (m.memory, m.feature_fusion, m.blocks[6])])
    base, auxiliary = norms(pixel), norms(.5 * (space + motion))
    if not all(torch.isfinite(x).all() and x.min() > 0 for x in (base, auxiliary)):
        raise ValueError('No gradient into a recurrent or shared layer')
    # Aim for 20% on the shared block, with <=50% on either recurrent path.
    ratio = base / auxiliary
    weight = min(.25, .2 * float(ratio[2]), .5 * float(ratio[:2].min()))
    info = dict(weight=weight, source=ar_ec.SOURCE, teacher_signature=probes.signature(exp.teacher),
                train_cases=len(samples), visible_sites=[19, 38], initial_pixel=pixel.item(),
                initial_spatial=space.item(), initial_temporal=motion.item(),
                gradient_order=['write', 'read', 'block7'], base_grad=base.tolist(),
                aux_grad=auxiliary.tolist(), scaled_ratio=(weight / ratio).tolist(),
                panel=digest([(int(s['record_index']), s['frame_indices'].tolist()) for s in samples]))
    print('TRAIN calibration:', info, flush=True)
    return info


def run(tag, cfg, dest):
    smoke = cfg['smoke']
    name = cfg['run']['tag']
    root = ec.ROOT / 'result' / name
    ref = ec.ROOT / 'result' / ('ar_ec_20261220' + ('_smoke' if smoke else ''))
    control = read(ref / 'E0/request.json')['config']
    if (not verify_done(ref / 'E0') or not verify_done(ref / 'probes')
            or any(control[k] != cfg[k] for k in ('data', 'training', 'model'))):
        raise ValueError('Unmatched E0')
    if shutil.disk_usage(ROOT).free < 12 * 2**30:
        raise OSError('Insufficient free space')
    lock_selection(dest / 'protocol.json', dict(smoke=smoke, tag=name, parent=ar_ec.SOURCE,
        reference=file_hash(ref / 'probes/DONE.json'),
        code=[file_hash(f) for f in (__file__, ar_bridge.__file__, mae_execution.__file__, probes.__file__)],
        selection='Last TRAIN-only continuation epoch after all-split unlabeled parent; '
                  'VAL-locked EF and segmentation probes. Must pass both E0 and AR400.',
        objective='Pixel E0 plus centered spatial maps and ordered movement relative to previous clip mean. '
                  'Frozen nested-view teacher, no additional inference weights.'))
    lock = dest / 'calibration.json'
    if not lock.exists():
        lock_selection(lock, calibrate(cfg))
    cfg['model']['bridge'] = read(lock)
    torch.cuda.empty_cache()
    ec.execute(cfg)
    ec.verify(cfg)
    exposure = check_exposure(root / ARM, ref / 'E0', smoke)
    path = source(name, ARM)
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if (payload['config']['pretraining_data_protocol']['bridge'] != cfg['model']['bridge']
            or any('teacher' in key for key in payload['model'])
            or read(root / ARM / 'frozen_integrity.json')['teacher_signature'] != cfg['model']['bridge']['teacher_signature']):
        raise ValueError('Unexpected model export or teacher drift')
    del payload
    probes.run(tag, smoke, rolling_sources={ARM: path}, reference=ref / 'probes')
    folder = root / 'probes'
    candidate = folder / ARM
    aligned = align(candidate, ref / 'probes')
    if (not verify_done(folder) or read(candidate / 'protocol.json')['source'] != file_hash(path)
            or not smoke and aligned != dict(ef=1279, seg=2576)):
        raise ValueError('Incompatible probe or endpoint counts')
    write_json(dest / 'mechanism.json', dict(exposure=exposure, matched=aligned, source=file_hash(path),
               probe_seal=file_hash(folder / 'DONE.json'), added_inference_parameters=0))
    decision = read(folder / 'decision.json')
    write_json(dest / 'decision.json', dict(decision, split='val',
               candidate=bool(decision['meets_E0'] and decision['meets_AR400'])))
    for src, files in ((root / ARM, SSL_FILES), (candidate, TRANSFER)):
        for item in files:
            shutil.copyfile(src / item, dest / item)
    shutil.copyfile(candidate / 'protocol.json', dest / 'probe.json')
    if not smoke:
        for item in ['TEST_LOCK.json', 'test_reference.json']:
            shutil.copyfile(folder / item, dest / item)
        shutil.copyfile(candidate / 'test.json', dest / 'test.json')
        if read(dest / 'TEST_LOCK.json')['weights'][ARM] != read(dest / 'lock.json'):
            raise ValueError('Unmatched TEST lock')
        report.plot(root, dest / 'training.png', ('E0', ARM), ('AR400', 'E0', ARM), ref)
    mark_done(dest, COMMON if smoke else FORMAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'smoke', 'run'])
    parser.add_argument('--tag', required=True, type=safe_name)
    args = parser.parse_args()
    smoke = args.action == 'smoke'
    cfg = plan(args.tag, smoke)
    if args.action == 'plan':
        print(cfg['run'], cfg['training'], cfg['runtime'])
        return
    dest = ROOT / 'result' / cfg['run']['tag']
    with run_lock(dest):
        if not verify_done(dest):
            run(args.tag, cfg, dest)
        elif read(dest / 'protocol.json')['smoke'] != smoke:
            raise ValueError('Smoke/formal collision')
        if not smoke:
            archive(dest, FORMAL)


if __name__ == '__main__':
    main()
