"""A5: older context as corrections to recent-only patch estimates. Fixed RS budget."""
import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from research_pipeline import ar_innovation as innov, ar_roll_ssl as roll
from research_pipeline.artifacts import digest, file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name, stage_config, validate
from tools import run_ar_roll_ssl as matched, run_ar_ec as ec, run_ar_ec_probes as probes
from tools import run_ar_history as history, report_ar_ec as report
from tools.run_ar_extension import check_exposure, source
from tools.run_ar_t1 import archive
from tools.run_ar_t7 import align
from tools.run_patch8_stage_a import lock_selection, read
from utils.checkpoint import atomic_torch_save

ARM = 'EInnov'
ROOT = ec.FS / 'outputs_ar_innovation'
COMMON = history.COMMON + ['calibration.json']
FORMAL = history.FORMAL + ['calibration.json']


def plan(tag, smoke):
    cfg = matched.plan(tag, smoke)
    cfg['adapter'] = 'research_pipeline.ar_innovation:build'
    cfg['stages'] = [dict(id=ARM, kind='mae', source=str(ec.SOURCE))]
    return validate(cfg)


def build(cfg):
    stage = cfg['stages'][0]
    return innov.build(stage_config(cfg, stage), stage, ec.SOURCE, 'cuda')


def calibrate(cfg):
    dataset = roll.Pairs(matched.train_subset(matched.load_ssl_manifest(cfg['data']['ssl_manifest'])), True)
    dataset.set_epoch(400)
    stats = innov.panel(dataset, 16 if cfg['smoke'] else 128)
    diagnostic = innov.panel(dataset, 32 if cfg['smoke'] else 768, first=128)
    for obj in stats.values():
        obj['projection'] = max(0., min(1., obj['projection']))
    cfg['model']['innovation'] = dict(weight=.01, parent=innov.SOURCE, panel=stats)
    exp = build(cfg)
    exp.train.set_epoch(400)
    net = exp.model.eval()
    pool = [i for i, c in enumerate(exp.train.dataset.records) if c['frames'] >= 128]
    samples = [exp.train[i] for i in pool[:4]]
    trace = []
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pixel, aux, null, _, _ = exp.components(samples, trace)
        with torch.no_grad():
            ref = roll.objective(net, samples, exp.seed + 400 * 1000003, True).mean()
            torch.testing.assert_close(pixel, ref, rtol=2e-5, atol=2e-5)
    layers = [net.memory, net.feature_fusion, net.blocks[6]]
    def norms(loss):
        sizes = []
        for layer in layers:
            gradients = torch.autograd.grad(loss, tuple(layer.parameters()), retain_graph=True, allow_unused=True)
            sizes.append(torch.stack([v.float().square().sum() for v in gradients if v is not None]).sum().sqrt())
        return torch.stack(sizes)
    base, added = norms(pixel), norms(aux)
    first, fourth, head = torch.autograd.grad(aux, [trace[0][1], trace[3][1], net.innovation.predict.weight])
    small = torch.stack([v.float().norm() for v in (first, fourth, head)])
    if not all(torch.isfinite(z).all() and z.min()>0 for z in (base, added, small)):
        raise ValueError('Missing auxiliary gradient')
    ratio = base / added
    weight = min(.08, .20*float(ratio[2]), .5*float(ratio[:2].min()))
    info = dict(parent=innov.SOURCE, weight=weight, panel=stats, independent_train_slice=diagnostic,
        pixel=float(pixel.detach()), aux=float(aux.detach()), null=float(null),
        draws=digest([s['frame_indices'].tolist() for s in samples]), initial_grad=base.tolist(),
        extra_grad=added.tolist(), early_boundary_head_grad=small.tolist(), ratio=(weight/ratio).tolist())
    print('A5: reference matched; weight, gradients', weight, info['ratio'], info['early_boundary_head_grad'],
          flush=True)
    return info


@torch.no_grad()
def strip_export(cfg, path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    clean = saved['model_state_dict']
    if (not any(k.startswith('innovation.') for k in saved['model'])
            or any(k.startswith('innovation.') for k in clean)
            or any(not torch.equal(saved['model'][k], v) for k, v in clean.items())):
        raise ValueError('Invalid training-only head removal')
    exp = build(cfg)
    exp.model.load_state_dict(saved['model'], strict=True)
    exp.model.eval()
    exp.train.set_epoch(400)
    samples = [exp.train[i] for i,c in enumerate(exp.train.dataset.records[:16]) if c['frames'] >= 128][:4]
    if digest([s['frame_indices'].tolist() for s in samples]) != exp.calibration['draws']:
        raise ValueError('Changed calibration samples')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pixel, aux, null, gain, _ = exp.components(samples)
    del exp.model.innovation
    exp.model.load_state_dict(clean, strict=True)
    export = path.parent/'backbone.pt'
    if not export.exists():
        atomic_torch_save(dict(model=clean, config=dict(model=exp.native_config), epoch=saved['epoch'],
                               parent_sha256=file_hash(path)), export, min_free_gb=6)
    payload = torch.load(export, map_location='cpu', weights_only=False)
    if (payload['parent_sha256'] != file_hash(path) or payload['model'].keys() != clean.keys()
            or any(not torch.equal(payload['model'][k], v) for k, v in clean.items())):
        raise ValueError('Unexpected stripped export')
    return export, dict(pixel=float(pixel), aux=float(aux), null=float(null), gain=float(gain))


def plot(dest, rs):
    import matplotlib.pyplot as plt
    rows = report.rows(dest/'metrics.csv')
    base = report.rows(rs/'metrics.csv')
    epochs = [int(r['epoch']) for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout='constrained')
    for k, label, data in [('train_loss','RS',base), ('train_pixel','A5',rows)]:
        axes[0].plot(epochs, [float(r[k]) for r in data], label=label)
    axes[0].set(title='Pixel reconstruction', ylabel='MSE')
    axes[0].legend(frameon=False)
    axes[1].plot(epochs, [float(r['train_correction'])/float(r['train_zero_correction']) for r in rows])
    axes[1].axhline(1, ls=':', color='grey')
    axes[1].set(title='Correction vs no change', ylabel='Normalized error ratio')
    axes[2].plot(epochs, [1e6*float(r['train_correction_gain']) for r in rows])
    axes[2].axhline(0, ls=':', color='grey')
    axes[2].set(title='Correction on hidden sites', ylabel='MSE reduction x 1e6')
    for ax in axes:
        ax.set_xlabel('Epoch (TRAIN)')
        ax.spines[['right', 'top']].set_visible(False)
    fig.savefig(dest/'training.png', dpi=160)
    plt.close(fig)


def run(tag, cfg, dest):
    smoke = cfg['smoke']
    name = cfg['run']['tag']
    root = ec.ROOT/'result'/name
    suffix = '_smoke' if smoke else ''
    rs = ec.ROOT/'result'/('ar_roll_20261220'+suffix)
    ref = ec.ROOT/'result'/('ar_ec_20261220'+suffix)/'probes'
    control = read(rs/'RS/request.json')['config']
    if not all(verify_done(d) for d in (rs/'RS', rs/'probes', ref)) or any(
            cfg[k] != control[k] for k in ('data', 'training', 'model')):
        raise ValueError('Invalid RS matched protocol')
    if shutil.disk_usage(ROOT).free < 12*2**30:
        raise OSError('Insufficient storage')
    lock_selection(dest/'protocol.json', dict(tag=name, arm=ARM, smoke=smoke, parent=innov.SOURCE,
        comparison=file_hash(rs/'probes/DONE.json'), data='TRAIN-only continuation; all-split unlabeled parent',
        code=[file_hash(s) for s in (__file__, innov.__file__, roll.__file__, probes.__file__)],
        selection='20 fixed epochs, frozen VAL heads. Require original gate vs RS and AR400. TEST last.',
        objective='Matched RS + predict older-history correction on hidden sites at clips 6-8. '
                  'Dense history for target construction only. No decoder or extra head at inference.'))
    if not (dest/'calibration.json').exists():
        lock_selection(dest/'calibration.json', calibrate(cfg))
    cfg['model']['innovation'] = read(dest/'calibration.json')
    torch.cuda.empty_cache()
    ec.execute(cfg)
    ec.verify(cfg)
    exposure = check_exposure(root/ARM, rs/'RS', smoke, epochs=20)
    path = source(name, ARM)
    export, detail = strip_export(cfg, path)
    write_json(dest/'mechanism.json', dict(exposure=exposure, source=file_hash(export), train=file_hash(path),
        final_train_panel=detail, added_inference_parameters=0))
    torch.cuda.empty_cache()
    probes.run(tag, smoke, rolling_sources={ARM:export}, reference=ref, rolling_reference=rs/'probes')
    folder, candidate = root/'probes', root/'probes'/ARM
    aligned = align(candidate, ref)
    if (not verify_done(folder) or read(candidate/'protocol.json')['source'] != file_hash(export)
            or not smoke and aligned != dict(ef=1279, seg=2576)):
        raise ValueError('Unmatched frozen transfer')
    d = read(folder/'decision.json')
    write_json(dest/'decision.json', dict(d, split='val', primary='RS',
               candidate=bool(d['meets_RS'] and d['meets_AR400'])))
    for src, files in ((root/ARM, history.SSL), (candidate, history.TRANSFER)):
        for item in files:
            shutil.copyfile(src/item, dest/item)
    shutil.copyfile(candidate/'protocol.json', dest/'probe.json')
    if not smoke:
        for item in ['TEST_LOCK.json', 'test_reference.json']:
            shutil.copyfile(folder/item, dest/item)
        shutil.copyfile(candidate/'test.json', dest/'test.json')
        if read(dest/'TEST_LOCK.json')['weights'][ARM] != read(dest/'lock.json'):
            raise ValueError('Unmatched test lock')
        plot(dest, rs/'RS')
    mark_done(dest, COMMON if smoke else FORMAL)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'smoke', 'run'])
    parser.add_argument('--tag', required=True, type=safe_name)
    args = parser.parse_args()
    cfg = plan(args.tag, args.action == 'smoke')
    if args.action == 'plan':
        print(matched.budget(cfg))
    else:
        dest = ROOT/'result'/cfg['run']['tag']
        with run_lock(dest):
            if not verify_done(dest):
                run(args.tag, cfg, dest)
            elif read(dest/'protocol.json')['arm'] != ARM:
                raise ValueError('Existing run has a different identity')
            if not cfg['smoke']:
                archive(dest, FORMAL)
