"""Matched T6 refit with learned causal within-clip dynamics, without changing L16."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from models import lag_readout, anatomy_reader
from research_pipeline import ar_joint_stream as joint_stream

from models import recurrent_delta as motion, forward_temporal_mae, final_temporal_mae, task_contrast
from research_pipeline import ar_dynamics, ar_joint
from research_pipeline.artifacts import file_hash, run_lock, verify_done, write_json
from research_pipeline.config import safe_name, validate
from tools import run_ar_t6 as recipe, run_ar_t11 as ref
from tools import fit_cr_cycle
from tools.run_patch8_stage_a import lock_selection, read

ROOT = recipe.ROOT.with_name('outputs_ar_dynamics')
COMMON = recipe.COMMON + ['motion.json']
FORMAL = recipe.FORMAL + ['motion.json']
ARMS = {'directed': 'BDyn', 'trajectory': 'BCycle', 'contrast': 'CContrast', 'lag': 'B7',
        'anatomy': 'C5', 'assoc': 'BAssoc', 'regional':'R2', 'detail':'U3', 'weighted':'R3'}


def plan(tag, smoke, mode):
    cfg, p = recipe.plan(tag, smoke)
    if (not verify_done(ref.BASE) or file_hash(ref.BASE/'DONE.json') != ref.SEAL
            or file_hash(ref.CKPT/'T6.pt') != ref.SOURCE
            or read(ref.BASE/'TEST_LOCK.json')['T6'] != ref.SOURCE):
        raise ValueError('Unsealed T6')
    cfg['run']['root'] = str(ROOT.with_name('outputs_ar_dynamics_joint'))
    cfg['adapter'] = 'research_pipeline.ar_dynamics:build'
    cfg['stages'][0]['dynamics'] = mode
    p.pop('JR')
    p.update(arm=ARMS[mode], mode=mode, T6=ref.SOURCE, seal=ref.SEAL, new_lr=1e-4,
             matched='T6 JO training, same spatial and temporal origins and JOD/JA/JF refits. '
                     'Original global S plus one directed motion statistic. No added labels or test views.',
             reference='T6 for both gates; no TEST selection.')
    p['code'].extend(file_hash(f) for f in (__file__, ref.__file__, recipe.__file__, recipe.live.__file__,
        motion.__file__, forward_temporal_mae.__file__, final_temporal_mae.__file__, ar_joint.__file__,
        ar_dynamics.__file__, recipe.report.jr.__file__))
    if mode == 'detail':
        from models import pair_detail
        from research_pipeline import ar_p3, ar_jc
        p['code'].extend(file_hash(m.__file__) for m in (pair_detail,ar_p3,ar_jc,joint_stream))
        p['matched'] = 'T6 with signed native-pair corrections to EF descriptors and foreground logits'
    elif mode in ('regional','weighted'):
        from models import regional_motion, local_association
        p['code'].extend(file_hash(f) for f in (regional_motion.__file__,local_association.__file__,joint_stream.__file__))
        p['matched'] = 'T6 + 4 regional sufficient statistics at L6, ridge .1; no additional labels'
        if mode=='weighted':
            from models import regional_write
            p['code'].append(file_hash(regional_write.__file__))
            p['matched'] += '; R3 shared mass-preserving gate, +.05 next-clip relative MSE (gate only)'
    elif mode == 'assoc':
        from models import local_association
        p['code'].extend(file_hash(f) for f in (local_association.__file__, joint_stream.__file__))
        p['matched'] = ('T6 with 6x8x8 centered local association. Block 6 reads the previous '
                        'matrix before block 12 supplies values. One delta step with leakage .05.')
    elif mode == 'anatomy':
        p['code'].extend(file_hash(f) for f in (anatomy_reader.__file__, joint_stream.__file__))
        p['matched'] = ('T6, shared occupancy: additive local spatial signal and log mass plus '
                        'central second moments on EF tokens. Seg loss adds .02 patch BCE on TRAIN traces.')
    elif mode == 'lag':
        p['code'].append(file_hash(lag_readout.__file__))
        p['matched'] = ('T6 + squared differences within latest 32 native tubelets at lags '
                        '2/4/8/12, projected before positions. No extra recurrent state.')
    elif mode == 'trajectory':
        p['code'].append(file_hash(fit_cr_cycle.__file__))
        p['matched'] = ('T6 JO + JOD/JA/JF. Four overlapping sectors of relative area and its '
                        'derivative; axis fixed from TRAIN annotation pairs at C12. No masks at inference.')
    elif mode == 'contrast':
        p['code'].append(file_hash(task_contrast.__file__))
        p['matched'] = ('T6 JO + JOD/JA/JF. One unmodified state and write path; rank-32 shared '
                        'state-conditioned spatial (seg) and temporal (EF) contrast residuals at exit.')
    return validate(cfg), p


def check_exposure(rows, original):
    recipe.t6.verify_exposure(rows, original)
    reference = recipe.jm.table(ref.BASE/'JO.csv')
    for a, b in zip(rows, reference, strict=True):
        if any(a[k] != b[k] for k in ('spatial_applied', 'spatial_fallback', 'spatial_hist_yx',
                                       'window_sequence_sha256', 'successful_updates')):
            raise ValueError('Training exposure differs from T6')


@torch.no_grad()
def mechanism(net, cfg, smoke):
    """Measure input-dependent read amplitude on genuine, unlabelled TRAIN windows."""
    counts = []
    def record(matrix, delta, base):
        dims = (1, 2)
        def rms(x):
            return x.float().square().mean(dims).sqrt()
        counts.append(torch.stack((rms(matrix), rms(base), rms(delta),
            rms(delta - delta.mean(1, keepdim=True))), 1).cpu())

    def record_views(ds, de, x, gate):
        def rms(x):
            return x.float().square().flatten(1).mean(1).sqrt()
        counts.append(torch.stack((rms(ds), rms(de), rms(x), rms(gate),
            rms(ds.mean(2)), rms(de.mean(1))), 1).cpu())

    multi = net.backbone.task_contrast is not None
    reader = net.backbone.task_contrast if multi else net.backbone.feature_fusion
    regional = net.backbone.dynamics in ('regional','weighted')
    assoc = net.backbone.dynamics in ('assoc','regional','weighted')
    updates = []
    if assoc:
        reader = net.backbone.motion_writer
    if regional:
        diagnostic = []
        def capture(h,axis):
            diagnostic.append(torch.stack((h.mean((1,2,3)),axis.var(1,unbiased=False).mean(1)),1).cpu())
        reader.diagnostics = capture
    ef_data = cfg['data']['ef_recipe']['data']
    train = [c for c in recipe.jf._load_manifest(ef_data['manifest'])['train']
             if c['frames'] >= 128][:(4 if smoke else 32)]
    if hasattr(net,'pair_detail'):
        for j in range(0,len(train),4):
            x = torch.stack([recipe.jm.frames(c,0,128) for c in train[j:j+4]]).cuda()
            state = None
            for clip in x.split(16,1):
                out = net.backbone.stream_clip(clip,state)
                state = out['final_state']
                base = out['frame_outputs'].mean(2)
                desc,h = net.pair_detail(clip,out['features'],base,[16]*len(clip))
                counts.append(torch.stack([(desc-base).square().mean(),net.pair_detail.mask(h).square().mean()]))
        rms = torch.stack(counts).mean(0).sqrt()
        if not torch.isfinite(rms).all() or not (rms>0).all():
            raise ValueError('Inactive pair detail')
        return dict(split='train',cases=len(train),stage='JO2',ef_delta_rms=float(rms[0]),
                    mask_delta_rms=float(rms[1]),extra_fifo_bytes=6144)
    if isinstance(net.ef, lag_readout.LagReadout):
        for j in range(0, len(train), 4):
            x = torch.stack([recipe.jm.frames(c, 0, 128) for c in train[j:j+4]]).cuda()
            state, clips = None, []
            for clip in x.split(16, 1):
                out = net.backbone.stream_clip(clip, state)
                state = out['final_state']
                clips.append(out['frame_outputs'].mean(2))
                if len(clips) >= 4:
                    desc = torch.cat(clips[-4:], 1)
                    if not torch.equal(desc[:, ::2], desc[:, 1::2]):
                        raise ValueError('Expected repeat expansion')
                    d = lag_readout.energy(net.ef.project(desc[:, ::2]))
                    residual = net.ef.lag(d.flatten(1))
                    counts.append(torch.cat((d.mean(2), residual.square().mean(1, True).sqrt()), 1))
        mean = torch.cat(counts).mean(0)
        if not torch.isfinite(mean).all() or not (mean > 0).all():
            raise ValueError('Inactive B7 residual')
        return dict(split='train', cases=len(train), stage='JO2', pairs=[30,28,24,20],
                    cross_pairs=[6,12,24,20], lag_frames=[4,8,16,24], energy=mean[:-1].tolist(),
                    residual_rms=float(mean[-1]), extra_state=0, extra_parameters=16384)
    reader.observe = record_views if multi else record
    try:
        for j in range(0, len(train), 4):
            x = torch.stack([recipe.jm.frames(c, 0, 128) for c in train[j:j+4]]).cuda()
            state = None
            for clip in x.split(16, 1):
                prev = state
                state = net.backbone.stream_clip(clip, state)['final_state']
                if assoc:
                    diff = state[:,1] if prev is None else state[:,1]-prev[:,1]
                    updates.append(diff.square().mean(1).sqrt())
    finally:
        reader.observe = None
        if regional:
            reader.diagnostics = None
    stats = torch.cat(counts)
    if multi:
        mean = stats.mean(0)
        if (len(stats) != len(train)*7 or not torch.isfinite(stats).all()
                or torch.any(mean[:4] <= 0) or torch.any(mean[4:] > 1e-5)):
            raise ValueError('Inactive or non-centered history residual')
        return dict(split='train', cases=len(train), history_reads=len(stats), extra_state=0,
            rms=dict(zip(('spatial','temporal','base','gate','spatial_drift','temporal_drift'),
                         mean.tolist())),
            extra_parameters=sum(t.numel() for t in reader.parameters()),
            description='Residual amplitude and centering on TRAIN; not a performance score.')
    if (len(stats) != len(train)*7 or not torch.isfinite(stats).all()
            or torch.any(stats.mean(0) <= 0)):
        raise ValueError('Motion contribution missing or invalid')
    if assoc:
        details = {}
        if regional:
            values = torch.cat(diagnostic)
            if not torch.isfinite(values).all():
                raise ValueError('Invalid R2 read statistics')
            details = dict(leverage=float(values[:,0].mean()),coordinate_variance=float(values[:,1].mean()),
                           ratio=float(stats[:,2].mean()/stats[:,1].mean()),extra_bytes=1536)
        return dict(split='train', cases=len(train),history_reads=len(stats),
                    **details,
                    extra_parameters=sum(t.numel() for t in reader.parameters()),extra_state=384,
                    update_rms=float(torch.cat(updates).mean()),
                    rms=dict(zip(('field','global','local','token_variation'),stats.mean(0).tolist())))
    return dict(split='train', cases=len(train), history_reads=len(stats),
        rms=dict(zip(('state', 'original_read', 'motion_read', 'within_clip_centered_read'),
                     stats.mean(0).tolist())),
        ratio=float(stats[:, 2].mean()/stats[:, 1].mean()),
        extra_parameters=sum(t.numel() for m in (net.backbone.motion_writer, reader.query, reader.output)
                             for t in m.parameters()),
        description='Amplitude at fusion only; not an estimate of clinical benefit.')


def check_anatomy(exp):
    """Verify separate main-task gradients, excluding auxiliary supervision."""
    reader = exp.model.backbone.anatomy
    samples = []
    for i in range(min(32, len(exp.train))):
        sample = exp.train[i]
        if sample['targets'] and sample['ef'] is not None:
            samples.append(sample)
        if len(samples) == 2:
            break
    if not samples:
        raise ValueError('Missing dual-task TRAIN check')
    stats = []
    def observe(q, coords, ds, de):
        stats.append(torch.stack([q.detach().mean(), coords.detach().std(),
                                  ds.detach().square().mean().sqrt(), de.detach().square().mean().sqrt()]))
    reader.observe = observe
    weight = reader.local.weight.requires_grad_(True)
    try:
        losses = joint_stream.parts(samples, *joint_stream.forward(exp.model, samples))
        norms = [torch.autograd.grad(loss, weight, retain_graph=i==0)[0].norm()
                 for i, loss in enumerate(losses)]
    finally:
        reader.observe = None
        weight.requires_grad_(False)
    checks = torch.cat((torch.stack(norms), torch.stack(stats).mean(0)))
    if not torch.isfinite(checks).all() or not (checks > 0).all():
        raise ValueError('Disconnected C5 reader')
    return dict(split='train', stage='JO2', cases=len(samples), extra_state=0,
                extra_parameters=sum(p.numel() for p in reader.parameters()),
                **dict(zip(('ef_grad','seg_grad','mean_q','coord_std','seg_rms','ef_rms'),checks.tolist())))


@torch.no_grad()
def next_clip(exp,smoke):
    writer = exp.model.backbone.motion_writer
    scores,counts = [],[]
    n = min(32,len(exp.val)) if smoke else len(exp.val)
    for start in range(0,n,8):
        samples = [exp.val[j] for j in range(start,min(start+8,n))]
        with writer.capture() as rows:
            joint_stream.forward(exp.model,samples)
        x,c = writer.scores(rows)
        scores.append(x.cpu())
        counts.append(c.cpu())
    c = torch.cat(counts)
    a = torch.cat(scores)[c>0].mean(0)
    if not torch.isfinite(a).all() or a[2]<=0 or a[3]<=0:
        raise ValueError('Invalid write activity')
    return dict(split='val',stage='JO2',patients=n,eligible=int((c>0).sum()),boundaries=int(c.sum()),
                weighted=float(a[1]),uniform=float(a[2]),relative_drop=float(1-a[1]/a[2]),
                weight_rms_deviation=float(a[3]))


def run(cfg, p, dest, ckpt):
    lock_selection(dest/'protocol.json', p)
    common, formal = COMMON, FORMAL
    if p['mode'] == 'trajectory':
        path = dest/'phase.json'
        if not path.exists():
            lock_selection(path, fit_cr_cycle.reference(cfg, p['smoke']))
        cal = read(path)
        print('TRAIN shape axis', cal['before'], flush=True)
        cfg['model']['trajectory_axis'] = cal['axis']
        common, formal = COMMON + ['phase.json'], FORMAL + ['phase.json']
        torch.cuda.empty_cache()
    exp, initial, origin = recipe.joint(cfg, p, dest, ckpt, check_exposure=check_exposure)
    if recipe.je.signature(initial) != read(ref.BASE/'features.json')['initial_jf']:
        raise ValueError('Changed JF initialization')
    trace = (check_anatomy(exp) if p['mode']=='anatomy' else mechanism(exp.model, cfg, p['smoke']))
    if p['mode'] == 'trajectory':
        trace['axis_after'] = fit_cr_cycle.check(exp, p['smoke'], cal)
    if p['mode']=='weighted':
        trace['local_prediction'] = next_clip(exp,p['smoke'])
    write_json(dest/'motion.json', trace)
    print('TRAIN motion', trace, flush=True)
    ref.finish(cfg, p, exp, initial, origin, dest, ckpt, arm=p['arm'], base='JO2',
               common=common, formal=formal)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'smoke', 'run'])
    parser.add_argument('--tag', type=safe_name, required=True)
    parser.add_argument('--mode', choices=ARMS, default='directed')
    args = parser.parse_args()
    cfg, p = plan(args.tag, args.action == 'smoke', args.mode)
    print(p['source'], p['arm'], p['gate'], flush=True)
    if args.action != 'plan':
        dest, ckpt = ROOT/'result'/p['tag'], ROOT/'ckpt'/p['tag']
        ckpt.mkdir(parents=True, exist_ok=True)
        with run_lock(dest):
            if not verify_done(dest):
                run(cfg, p, dest, ckpt)
            elif read(dest/'protocol.json') != p:
                raise ValueError('Different sealed study')
            if not p['smoke']:
                recipe.archive(dest, FORMAL + (['phase.json'] if args.mode == 'trajectory' else []))
