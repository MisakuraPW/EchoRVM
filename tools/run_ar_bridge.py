"""Nested-view SSL continuation with paired, frozen EF and segmentation transfer."""
import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from research_pipeline import ar_bridge, ar_ec, mae_execution
from research_pipeline import ar_rellag, ar_seam, ar_a01
from utils.checkpoint import atomic_torch_save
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
OBJECTIVES = {
    'A01': 'Pixel and quarter-sampled segmentation-consistent teacher future delta prediction.',
    'ESeam': 'Pixel plus local directional L9 change across adjacent eight-frame halves.',
    'ERelLag': 'Pixel plus student prediction of local block-9 teacher distances at 16/32 frames.',
    'EBridge': 'Pixel plus spatial and temporal alignment at the output.',
    'ELevels': 'Pixel plus spatial alignment at a fixed intermediate block, temporal alignment at the output.',
    'ELatent': 'Only output spatial and temporal alignment; pixel error logged with no pixel gradient.',
}
SSL_FILES = ['metrics.csv', 'summary.json', 'runtime.json', 'frozen_integrity.json']
TRANSFER = ['ef.csv', 'seg.csv', 'lock.json', 'val_ef.csv', 'val_seg.csv', 'val.json']
COMMON = SSL_FILES + TRANSFER + ['protocol.json', 'calibration.json', 'mechanism.json',
                                 'decision.json', 'probe.json']
FORMAL = COMMON + ['TEST_LOCK.json', 'test.json', 'test_reference.json', 'training.png']


def plan(tag, smoke, arm=ARM, spatial_block=0):
    if arm not in OBJECTIVES or (spatial_block not in (3, 6, 9) if arm == 'ELevels' else spatial_block != 0):
        raise ValueError('Only ELevels needs an intermediate block (3, 6, or 9)')
    cfg = ec.plan(tag, smoke)
    cfg['adapter'] = 'research_pipeline.ar_bridge:build'
    cfg['stages'] = [dict(id=arm, kind='mae', source=str(ec.SOURCE), spatial_block=spatial_block)]
    if not smoke:
        cfg['runtime'].update(batch_candidates=[16, 32], checkpoint_candidates=[False],
                              thread_candidates=[2, 4], probe_updates=4, probe_warmup_updates=1)
    return validate(cfg)


def calibrate(cfg):
    """Set auxiliary strength once on a TRAIN panel. Bound gradient load on both paths."""
    stage = cfg['stages'][0]
    allocation = dict(spatial_block=stage['spatial_block'], latent_only=stage['id']=='ELatent')
    cfg['model']['bridge'] = dict(source=ar_ec.SOURCE, weight=.1, **allocation)
    exp = ar_bridge.build(stage_config(cfg, stage), stage, ec.SOURCE, 'cuda')
    m = exp.model.cuda().eval()
    samples = panel(exp)
    lag = stage['id']=='ERelLag'
    seam = stage['id']=='ESeam'
    future = stage['id']=='A01'
    stats = {}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        if future:
            pixel,res = ar_a01.components(m,exp.teacher,samples,exp.seed+400*1000003,400,panel=True)
            y = res[-1]
            rms = float(y.square().mean().sqrt())
            if not 1e-6<rms<100 or y.var(0).mean()<=1e-9:
                raise ValueError('Collapsed TRAIN future target')
            stats = dict(rms=rms,target_mean=y.mean(0).tolist(),teacher_block=9,
                         paths=[list(p) for p in ar_a01.PATHS],sampling='(record+epoch)%4==0; weight x4')
            space,diag = ar_a01.errors(res,rms,stats['target_mean'])
            stats.update({k:float(v) for k,v in diag.items()})
            motion = space.new_zeros(())
        elif seam:
            pixel, observer = exp.observe(samples)
            stats = ar_seam.calibration(exp.teacher,observer,samples)
            space = observer.loss(stats['rms'])
            motion = space.new_zeros(())
        elif lag:
            pixel, observer = exp.observe(samples)
            targets = [torch.cat([y for _,k,_,y in observer.rows if k==j]) for j in range(2)]
            if [len(t) for t in targets] != [3*len(samples),2*len(samples)]:
                raise ValueError('Incomplete TRAIN calibration pairs')
            center = [float(t.mean()) for t in targets]
            scale = [float(t.std(unbiased=False)) for t in targets]
            if not all(s>1e-6 for s in scale):
                raise ValueError('Degenerate distances')
            space,motion = observer.losses(center,scale)
            now = observer.past[-1][0]
            static = float(ar_rellag.distance(now,now).abs().max())
            if static > 1e-5:
                raise ValueError('Identical-view distance mismatch')
            stats = dict(center=center,scale=scale,pairs=[len(t) for t in targets],
                         same_view_max=static,teacher_block=9)
        else:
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
    base, auxiliary = norms(pixel), norms((1 if lag or seam or future else .5) * (space + motion))
    if not all(torch.isfinite(x).all() and x.min() > 0 for x in (base, auxiliary)):
        raise ValueError('No gradient into a recurrent or shared layer')
    # Aim for 20% on the shared block, with <=50% on either recurrent path.
    ratio = base / auxiliary
    weight = min(.25, .2 * float(ratio[2]), .5 * float(ratio[:2].min()))
    reference = None
    if stage['id'] != ARM and not lag and not seam and not future and not cfg['smoke']:
        reference = matched_calibration(samples, exp.teacher)
        weight = reference['weight']
        if not 0 < weight <= .25 or (weight / ratio).max() > 1:
            raise ValueError('Original auxiliary strength not safe for this readout')
    info = dict(weight=weight, source=ar_ec.SOURCE, teacher_signature=probes.signature(exp.teacher), **allocation,
                train_cases=len(samples), visible_sites=[19, 38], initial_pixel=pixel.item(),
                initial_spatial=space.item(), initial_temporal=motion.item(),
                gradient_order=['write', 'read', 'block7'], base_grad=base.tolist(),
                aux_grad=auxiliary.tolist(), scaled_ratio=(weight / ratio).tolist(),
                panel=digest([(int(s['record_index']), s['frame_indices'].tolist()) for s in samples]))
    if future:
        info.update(stats,initial_future=info.pop('initial_spatial'))
        info.pop('initial_temporal')
    elif seam:
        info.update(stats,initial_seam=info.pop('initial_spatial'))
        info.pop('initial_temporal')
    elif lag:
        info.update(stats,initial_lag16=info.pop('initial_spatial'),initial_lag32=info.pop('initial_temporal'))
    print('TRAIN calibration:', info, flush=True)
    return info


def matched_calibration(samples, teacher):
    parent = ROOT / 'result' / 'ar_bridge_20261224'
    cal = read(parent / 'calibration.json')
    if (not verify_done(parent) or cal['source'] != ar_ec.SOURCE
            or cal['teacher_signature'] != probes.signature(teacher)
            or cal['panel'] != digest([(int(s['record_index']), s['frame_indices'].tolist()) for s in samples])):
        raise ValueError('The nested teacher or the matched TRAIN panel changed')
    return cal


def run(tag, cfg, dest):
    smoke = cfg['smoke']
    arm = cfg['stages'][0]['id']
    spatial_block = cfg['stages'][0]['spatial_block']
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
        arm=arm, spatial_block=spatial_block,
        reference=file_hash(ref / 'probes/DONE.json'),
        code=[file_hash(f) for f in (__file__, ar_bridge.__file__, mae_execution.__file__, probes.__file__,
                                    ar_rellag.__file__,ar_seam.__file__,ar_a01.__file__)],
        selection='Last TRAIN-only continuation epoch after all-split unlabeled parent; '
                  'VAL-locked EF and segmentation probes. Must pass both E0 and AR400.',
        objective=OBJECTIVES[arm] + ' Frozen nested-view teacher, no additional inference weights.'))
    lock = dest / 'calibration.json'
    if not lock.exists():
        lock_selection(lock, calibrate(cfg))
    cfg['model']['bridge'] = read(lock)
    torch.cuda.empty_cache()
    ec.execute(cfg)
    ec.verify(cfg)
    exposure = check_exposure(root / arm, ref / 'E0', smoke)
    path = source(name, arm)
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if (payload['config']['pretraining_data_protocol']['bridge'] != cfg['model']['bridge']
            or any('teacher' in key for key in payload['model'])
            or read(root / arm / 'frozen_integrity.json')['teacher_signature'] != cfg['model']['bridge']['teacher_signature']):
        raise ValueError('Unexpected model export or teacher drift')
    if arm in ('ERelLag','ESeam','A01'):
        clean = payload['model_state_dict']
        keys = {k for k in payload['model'] if k.startswith('lag_predictor.')}
        if len(keys)!=4 or set(payload['model'])-keys!=set(clean):
            raise ValueError('Invalid auxiliary training head')
        stripped = path.with_name('backbone.pt')
        parent = file_hash(path)
        if not stripped.exists():
            atomic_torch_save(dict(model=clean,config=dict(model=payload['config']['model']),
                                   epoch=payload['epoch'],parent_sha256=parent),stripped,min_free_gb=6)
        saved = torch.load(stripped,map_location='cpu',weights_only=False)
        if (saved['parent_sha256']!=parent or saved['model'].keys()!=clean.keys() or
                any(not torch.equal(v,saved['model'][k]) for k,v in clean.items())):
            raise ValueError('Stripped backbone weights changed')
        path = stripped
        del saved
    del payload
    probes.run(tag, smoke, rolling_sources={arm: path}, reference=ref / 'probes')
    folder = root / 'probes'
    candidate = folder / arm
    aligned = align(candidate, ref / 'probes')
    if (not verify_done(folder) or read(candidate / 'protocol.json')['source'] != file_hash(path)
            or not smoke and aligned != dict(ef=1279, seg=2576)):
        raise ValueError('Incompatible probe or endpoint counts')
    write_json(dest / 'mechanism.json', dict(exposure=exposure, matched=aligned, source=file_hash(path),
               probe_seal=file_hash(folder / 'DONE.json'), added_inference_parameters=0))
    decision = read(folder / 'decision.json')
    write_json(dest / 'decision.json', dict(decision, split='val',
               candidate=bool(decision['meets_E0'] and decision['meets_AR400'])))
    for src, files in ((root / arm, SSL_FILES), (candidate, TRANSFER)):
        for item in files:
            shutil.copyfile(src / item, dest / item)
    shutil.copyfile(candidate / 'protocol.json', dest / 'probe.json')
    if not smoke:
        for item in ['TEST_LOCK.json', 'test_reference.json']:
            shutil.copyfile(folder / item, dest / item)
        shutil.copyfile(candidate / 'test.json', dest / 'test.json')
        if read(dest / 'TEST_LOCK.json')['weights'][arm] != read(dest / 'lock.json'):
            raise ValueError('Unmatched TEST lock')
        report.plot(root, dest / 'training.png', ('E0', arm), ('AR400', 'E0', arm), ref)
    mark_done(dest, COMMON if smoke else FORMAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'smoke', 'run'])
    parser.add_argument('--tag', required=True, type=safe_name)
    parser.add_argument('--arm', choices=OBJECTIVES, default=ARM)
    parser.add_argument('--spatial-block', type=int, default=0)
    args = parser.parse_args()
    smoke = args.action == 'smoke'
    cfg = plan(args.tag, smoke, args.arm, args.spatial_block)
    if args.action == 'plan':
        print(cfg['run'], cfg['training'], cfg['runtime'])
        return
    dest = ROOT / 'result' / cfg['run']['tag']
    with run_lock(dest):
        if not verify_done(dest):
            run(args.tag, cfg, dest)
        else:
            saved = read(dest / 'protocol.json')
            if (saved['smoke'], saved.get('arm', ARM), saved.get('spatial_block', 0)) != (
                    smoke, args.arm, args.spatial_block):
                raise ValueError('Tag belongs to a different nested-view experiment')
        if not smoke:
            archive(dest, FORMAL)


if __name__ == '__main__':
    main()
