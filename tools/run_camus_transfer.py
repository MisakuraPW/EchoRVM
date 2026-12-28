"""One T6 shared transfer on the official CAMUS train/validation/test split."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research_pipeline.artifacts import (digest, export_results, file_hash, mark_done,
                                         run_lock, verify_done, write_json)
from research_pipeline.camus_biplane import centered_view_targets, fit_train
from research_pipeline.camus_transfer import Cines, losses, model, probe, varied_lengths
from research_pipeline.camus_transfer_data import DATA, prepare, patients
from research_pipeline.camus_transfer_metrics import evaluate
from utils.checkpoint import atomic_torch_save

SOURCE = Path('/root/autodl-fs/outputs_ar_t6/ckpt/ar_t6_20261221/T6.pt')
T6_HASH = '61c7d5ecee2df544fca89f03930dc44ac8fdba2c402b62544bd5765176834993'
OUT = Path('/root/autodl-tmp/outputs_cr_camus')
RATES = dict(backbone=1e-5, ef=3e-5, seg=1e-4, head=4e-4, refiner=1e-4, detail=1.e-3)
SEED = 20261221
BATCH = 16


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def optimizer(net):
    groups = {name: [] for name in RATES}
    for key, p in net.named_parameters():
        if p.requires_grad:
            group = 'head' if key.startswith('seg.head.') else key.split('.')[0]
            groups[group].append(p)
    return torch.optim.AdamW([dict(params=g, lr=RATES[k], group=k) for k,g in groups.items() if g],
                             weight_decay=.01, fused=True)


def train(net, opt, data, epoch, epochs, micro, seed=SEED):
    net.train()
    torch.manual_seed(seed+epoch)
    if data.pace_rng is not None:
        data.pace_rng.manual_seed(seed+1000+epoch)
    if data.durations is not None:
        data.durations = varied_lengths(data.lengths,seed+2000+epoch)
    rng = np.random.default_rng(seed+epoch)
    if hasattr(net, 'geometry'):
        if micro % 2:
            raise ValueError('A paired microbatch must contain both views')
        order = [2*int(p)+v for p in rng.permutation(len(data.paths)//2) for v in (0,1)]
    else:
        order = rng.permutation(len(data.paths)).tolist()
    if len(order) % BATCH or BATCH % micro:
        raise ValueError('Incomplete update')
    n = len(order)//BATCH
    meter = torch.zeros(3, device='cuda')
    for step in range(n):
        t = epoch-1+(step+1)/n
        warmup = min(3, epochs)
        scale = t/warmup if t <= warmup else .05+.475*(1+math.cos(math.pi*(t-warmup)/(epochs-warmup)))
        for group in opt.param_groups:
            group['lr'] = RATES[group['group']]*scale
        opt.zero_grad(set_to_none=True)
        for j in range(step*BATCH, (step+1)*BATCH, micro):
            values = losses(net, data.batch(order[j:j+micro], True), direct_targets=data.direct_targets)
            (values[0]*(micro/BATCH)).backward()
            meter += values.detach()*micro
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step == 0 or (step+1) % 10 == 0:
            print(f'CAMUS train {epoch}/{epochs} {step+1}/{n} loss={float(meter[0])/((step+1)*BATCH):.5f}'
                  f' grad={float(norm):.3f} peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB', flush=True)
    return (meter/len(order)).tolist(), RATES['backbone']*scale


def record(out, history, plot=False):
    tmp = out/'history.tmp'
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    tmp.replace(out/'history.csv')
    if not plot:
        return
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10,6), layout='constrained')
    best = min(history, key=lambda r:r['score'])['epoch']
    for ax, (keys, title) in zip(axes.flat, [
            (['loss'], 'Training loss'), (['mae'], 'VAL EF MAE (pp), primary readout'),
            (['macro','LV','MYO','LA'], 'VAL Dice (%), 112 px'), (['score'], 'VAL selection score (lower is better)')]):
        for key in keys:
            ax.plot([r['epoch'] for r in history], [r[key] for r in history], label=key)
        ax.set(title=title, xlabel='Epoch')
        ax.axvline(best, color='0.4', ls=':', lw=1)
        ax.grid(alpha=.18)
        if len(keys)>1:
            ax.legend(ncol=2, fontsize=8)
    fig.suptitle('CAMUS | T6 shared transfer')
    fig.savefig(out/'training.png', dpi=150)
    plt.close(fig)


def fit(args, net, train_set, val, ckpt, out, protocol):
    epochs = protocol['epochs']
    opt = optimizer(net)
    runtime = out/'runtime.json'
    if not runtime.exists():
        micro, trials = probe(net, train_set, BATCH)
        write_json(runtime, dict(micro=micro, trials=trials, gpu=torch.cuda.get_device_name(),
                                 torch=str(torch.__version__), cuda=torch.version.cuda))
    micro = read(runtime)['micro']
    print(f'CAMUS effective={BATCH} micro={micro} epochs={epochs}', flush=True)
    last, history, best = ckpt/'last.pt', [], None
    if last.is_file():
        saved = torch.load(last, map_location='cpu', weights_only=True)
        if saved['protocol'] != digest(protocol) or saved['micro'] != micro:
            raise ValueError('Resume protocol mismatch')
        net.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        history, best = saved['history'], saved['best']
        del saved
        print('Resuming after epoch', len(history), flush=True)
    while len(history) < epochs and (not best or len(history)-best['epoch'] < protocol['patience']):
        epoch = len(history)+1
        start = time.monotonic()
        (total, seg, ef), lr = train(net, opt, train_set, epoch, epochs, micro, protocol['seed'])
        metrics = evaluate(net, val, micro)
        score = metrics['score']
        dice = metrics['segmentation112']
        mae = metrics['ef_pp'][metrics['primary']]['mae']
        if not all(math.isfinite(x) for x in (score, total, mae)):
            raise RuntimeError('Invalid epoch')
        row = dict(epoch=epoch, loss=total, seg_loss=seg, ef_smooth_l1=ef, lr=lr, score=score,
                   mae=mae, seconds=time.monotonic()-start,
                   **{c:dice[c]['dice_pct'] for c in ('macro','LV','MYO','LA')})
        if train_set.durations is not None:
            clips = [(n+15)//16 for n in train_set.durations]
            row.update(encoded_clips=sum(clips), duration_changes=sum(
                c != (n+15)//16 for c,n in zip(clips,train_set.lengths)))
        history.append(row)
        old = best
        if not best or score < best['score']:
            name = f'best_{epoch:03d}.pt'
            atomic_torch_save(dict(model=net.state_dict(), epoch=epoch, protocol=digest(protocol)),
                              ckpt/name, min_free_gb=1)
            best = dict(epoch=epoch, score=score, name=name, sha256=file_hash(ckpt/name))
        atomic_torch_save(dict(model=net.state_dict(), optimizer=opt.state_dict(), protocol=digest(protocol),
                               history=history, best=best, micro=micro), last, min_free_gb=1)
        if old and old != best:
            (ckpt/old['name']).unlink(missing_ok=True)
        record(out, history, plot=epoch%5==0)
        print(f"VAL {epoch}/{epochs} MAE={mae:.4f} Dice112={row['macro']:.4f}% score={score:.5f}"
              f" best={best['epoch']} seconds={row['seconds']:.1f}", flush=True)
    record(out, history, plot=True)
    lock = dict(**best, protocol=digest(protocol), split='validation', smoke=args.smoke,
                epochs_trained=len(history), history_hash=file_hash(out/'history.csv'))
    write_json(out/'VAL_LOCK.json', lock)


def restore(net, ckpt, out, protocol):
    lock = read(out/'VAL_LOCK.json')
    if (lock['protocol'] != digest(protocol) or lock['split'] != 'validation'
            or lock['smoke'] != protocol['smoke']
            or lock['history_hash'] != file_hash(out/'history.csv')
            or lock['name'] != f"best_{lock['epoch']:03d}.pt"):
        raise ValueError('Invalid validation lock')
    src = ckpt/lock['name']
    if file_hash(src) != lock['sha256']:
        raise ValueError('Selected weights changed')
    saved = torch.load(src, map_location='cpu', weights_only=True)
    if saved['epoch'] != lock['epoch'] or saved['protocol'] != lock['protocol']:
        raise ValueError('Wrong locked checkpoint')
    net.load_state_dict(saved['model'], strict=True)
    return lock


def run(args, out, ckpt):
    if verify_done(out):
        print('Already sealed; no training or test repeat')
        return
    if file_hash(args.source) != T6_HASH:
        raise ValueError('Expected the verified T6 bundle')
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    cache = args.output/'cache/v1'
    train_paths, val_paths = [prepare(args.data_root, cache, name, limit=limit, side=args.side,
                                      detail=args.detail)
                              for name,limit in [('training', 16 if args.smoke else None),
                                                 ('validation', 4 if args.smoke else None)]]
    training = Cines(train_paths, 'cuda', args.sampling, regularize=args.regularize, pace=args.pace,
                     area_targets=args.area_targets, duration=args.duration)
    validation = Cines(val_paths, 'cuda', args.sampling)
    if training.side != args.side or validation.side != args.side:
        raise ValueError('Cache resolution mismatch')
    geometry = fit_train(training, transverse=args.transverse) if args.biplane else None
    if args.centered_views:
        training.direct_targets, centered_fits = centered_view_targets(training)
    mono_fit = [list(fit_train(training, view=i)) for i in (0, 1)] if args.single_view else None
    net = model(args.source, 'cuda', side=args.side, geometry=geometry, detail=args.detail,
                align_tail=args.align_tail, mono_fit=mono_fit, view_detail=args.view_detail,
                deep_detail=args.deep_detail, transverse=args.transverse, motion_detail=args.motion_detail,
                token_detail=args.token_detail, plane_context=args.plane_context, xview=args.xview,
                cbalance=args.cbalance,xcov=args.xcov)
    net.wall = args.wall
    net.balance_backbone = args.balance_backbone
    net.contraction = args.contraction
    if args.view_contrast:
        fits = [list(fit_train(training, view=i)) for i in (0, 1)]
        net.register_buffer('contrast_fit', torch.tensor(fits, device='cuda'), persistent=False)
    files = [Path(__file__), ROOT/'research_pipeline/camus_biplane.py', ROOT/'research_pipeline/camus_detail.py',
             ROOT/'research_pipeline/camus_augment.py']
    files += sorted((ROOT/'research_pipeline').glob('camus_transfer*.py'))
    if args.cbalance:
        files.append(ROOT/'models/phase_balance.py')
    protocol = dict(arm='T6_CAMUS_shared', source_sha256=T6_HASH, seed=args.seed, smoke=args.smoke,
                    code={p.name:file_hash(p) for p in files}, split=digest(patients(args.data_root)),
                    dev=digest(training.stamps+validation.stamps), train_views=len(train_paths),
                    val_views=len(val_paths), epochs=1 if args.smoke else 50, patience=12,
                    optimizer='AdamW, wd=0.01, warmup 3 epochs, cosine to 5%, clip norm 1, bf16',
                    rates={k:v for k,v in RATES.items() if k!='detail' or args.detail},
                    effective_views=BATCH, classes=['background','LV','MYO','LA'],
                    sampling=args.sampling, side=args.side,
                    input=f'stored half-cine; fit {args.side}; L16; separate view states; ' + (
                        'linear, endpoint-preserving 32 positions in stored order' if args.sampling=='phase32'
                        else 'repeat last; last <=64 real descriptors'),
                    shift='train only; integer [-4,3] x,y, same across cine, no loss of annotated foreground',
                    loss='1-soft foreground Dice + 0.3 CE + smoothL1(EF pp,beta=2)/20; per view',
                    selection='minimum VAL patient mean-view EF MAE pp + 0.5*(100-macro 112 Dice %), earliest tie',
                    test='official held-out patients, one locked checkpoint, both native ED/ES ends per view',
                    native='crop padding, bilinear logits; Dice/IoU mean over images & foreground classes',
                    surface='mm, max directional HD95 and mean directional ASD; omit empty surfaces and count them')
    if args.biplane:
        protocol.update(arm='T6_CAMUS_paired', geometry_fit=list(geometry),
                        geometry='TRAIN affine on LV mask change; predicted LV probability squared at inference',
                        primary='joint_biplane = 0.5 mean_views + 0.5 shape',
                        loss='seg as T6_CAMUS_shared + (smoothL1(view) + smoothL1(joint_biplane))/40, beta=2',
                        selection='minimum VAL joint_biplane MAE pp + 0.5*(100-macro 112 Dice %), earliest tie')
    if args.transverse:
        protocol.update(arm=protocol['arm']+'_width', transverse=True,
                        geometry='TRAIN affine on paired A/L changes; squared predicted LV probabilities; '
                                 'single-view ablation, if used, retains A/sqrt(L)')
    if args.detail:
        protocol.update(arm=protocol['arm']+'_detail', detail=True,
                        detail_parameters=sum(p.numel() for p in net.detail.parameters()),
                        detail_input='112 video; aligned 224 first/last image, stored order; one shared encoder',
                        segmentation_loss='0.25 * 112 loss + 0.75 * 224 loss, same foreground Dice + 0.3 CE')
    if args.view_detail:
        protocol.update(arm=protocol['arm']+'_view', view_detail=True,
                        detail_output='2CH and 4CH each have a 1x1 residual projection; all earlier layers shared')
    if args.deep_detail:
        protocol.update(arm=protocol['arm']+'_deep', deep_detail=True,
                        detail_context='Two extra skip scales at 28 and 14 on endpoint images only')
    if args.motion_detail:
        protocol.update(arm=protocol['arm']+'_motion', motion_detail=True,
                        motion_input='Residual at 112 grid: endpoint minus local mean and population std '
                                     'over min(length,16) real frames of the corresponding endpoint clip')
    if args.token_detail:
        protocol.update(arm=protocol['arm']+'_token', token_detail=True,
                        lateral='Endpoint features used by coarse mask decoder, normalized and projected '
                                'by a zero-initialized linear map onto the aligned 14x14 detail grid')
    if args.centered_views:
        protocol.update(arm=protocol['arm']+'_centered', centered_fits=centered_fits,
                        centered_views='TRAIN direct labels only: EF + q_view - mean(q), '
                                       'q=affine(100*(1-exp(-2*abs(dlog(A/L))))) from TRAIN LV masks. '
                                       'Fused target, evaluation labels and inference unchanged.')
    if args.balance_backbone:
        protocol.update(arm=protocol['arm']+'_balance',
                        direct_ef_to_encoder='TRAIN only: 1/6 gradient at temporal readout input; '
                                             'no scaling through masks or within the EF head')
    if args.area_targets:
        protocol.update(arm=protocol['arm']+'_area', area_targets=True,
                        occupancy='TRAIN only: native one-hot masks resized by INTER_AREA to 224; '
                                  'fractional targets for detail Dice and CE, coarse masks unchanged')
    if args.pace:
        protocol.update(arm=protocol['arm']+'_pace',
                        pace='TRAIN only: nearest frame at t+c*t*(last-t)/last, c uniform [-.4,.4]; '
                             'true length and endpoints retained; RNG seed + 1000 + epoch')
    if args.duration:
        protocol.update(arm=protocol['arm']+'_duration', duration=True,
                        pace='TRAIN only: intervals rounded after U[0.8,1.2] scaling (seed+2000+epoch); '
                             'map t+c*t*(last-t)/last to original interval, c uniform [-.4,.4] '
                             '(seed+1000+epoch); nearest real frame, both ends fixed. Native evaluation.')
    if args.plane_context:
        protocol.update(arm=protocol['arm']+'_plane_context', plane_context=True,
                        detail_output='Separate 1x1 exits and a signed per-channel affine at 14x14, '
                                      'zero initialized, 2CH negative and 4CH positive.')
    if args.regularize:
        protocol.update(arm=protocol['arm']+'_regularized',
                        regularize='TRAIN only: 65% rotation +/-7 deg, scale 0.90..1.10 with clipping guard; '
                                   '70% gamma 0.82..1.18, gain 0.88..1.12, depth ramp +/-10%; cine-consistent')
    if args.align_tail:
        protocol.update(arm=protocol['arm']+'_aligned', align_tail=True,
                        input=f'stored half-cine; fit {args.side}; separate view states; L16; '
                              'repeat last for <16; otherwise right-align short tail using real overlap; '
                              'no extra recurrent steps; only new descriptors for EF, last <=64')
    if args.single_view:
        protocol.update(arm=protocol['arm']+'_mono', mono_fit=mono_fit,
                        single_view='2CH,4CH: average raw view regressor with same-view shape; '
                                    'mean_views always denotes the mean of the two raw regressors',
                        loss='seg + (0.25 direct + 0.25 single-view fusion + 0.5 joint_biplane) / 20; '
                             'smoothL1 beta=2; primary biplane calculation unchanged')
    if args.wall:
        protocol.update(arm=protocol['arm']+'_wall',
                        wall='TRAIN only; replace 25% of the CE term on each canvas with '
                             'mean binary CE in LV and LV+MYO edge bands, radius round(side/112); '
                             'no change to predictions or evaluation')
    if args.contraction:
        protocol.update(arm=protocol['arm']+'_contract',
                        contraction='TRAIN only: add 0.15/20 * smoothL1(100 * signed change in log(A/L) '
                                    'per acquisition, beta=2) on final predicted LV vs same-view labels; '
                                    'skip empty targets. No test-time change.')
    if args.view_contrast:
        protocol.update(arm=protocol['arm']+'_contrast', contrast_fit=fits,
                        contrast='TRAIN only: add 0.25/20 * smoothL1(half difference of direct EF predictions '
                                 'vs half difference of calibrated A^2/L contraction proxies from TRAIN masks, '
                                 'beta=2); unchanged patient EF targets and inference.')
    if args.cbalance or args.xcov:
        if not args.smoke:
            ref = OUT/'result/camus_t6_contrast_20261221'
            if (file_hash(ref/'DONE.json')!='a42ce30686392d54d66c0906b2b6a38126f96f94d2a4aad37e2b94bdb7974c7c'
                    or read(ref/'DONE.json')['protocol.json']!=file_hash(ref/'protocol.json')):
                raise ValueError('Unsealed V reference')
            baseline = read(ref/'protocol.json')
            for k in ('arm','source_sha256','split','dev','train_views','val_views','epochs','patience',
                      'rates','effective_views','sampling','side','geometry_fit','contrast_fit','selection'):
                if protocol[k]!=baseline[k]:
                    raise ValueError('V protocol differs: '+k)
    if args.cbalance:
        protocol.update(arm=protocol['arm']+'_CBalance',cbalance=True,
                        polarity='TRAIN .04 BCE, .9/.1 by LV size at 112, skip ties and single pairs')
    if args.xcov:
        protocol.update(arm=protocol['arm']+'_XCov',xcov=True,
                        condition='2CH centered 12x32 covariance; every 4CH L6 conditioned after own history')
    if args.xview:
        protocol.update(arm=protocol['arm']+'_XView',xview=True,
                        condition='4CH terminal S -> rank 32 residual after 2CH block 6 once; independent state reset')
    if (out/'protocol.json').exists() and read(out/'protocol.json') != protocol:
        raise ValueError('Existing run differs; use a new tag')
    write_json(out/'protocol.json', protocol)
    if not (out/'VAL_LOCK.json').exists():
        fit(args, net, training, validation, ckpt, out, protocol)
    del training
    lock = restore(net, ckpt, out, protocol)
    micro = read(out/'runtime.json')['micro']
    print('Restored VAL lock', lock, flush=True)
    if args.xcov:
        net.backbone.xcov.measure = []
    val = evaluate(net, validation, micro, native=True)
    if args.xcov:
        from research_pipeline.camus_transfer_xcov import benchmark
        layer = net.backbone.xcov
        power = torch.stack(layer.measure).sum(0)
        layer.measure = None
        val['xcov'] = dict(residual_ratio=float((power[0]/power[1]).sqrt()),
                           transfer_bytes=1536,conditioned='4CH',**benchmark(net,validation))
    if not math.isclose(val['score'], lock['score'], abs_tol=1e-4):
        raise RuntimeError('VAL lock replay mismatch')
    write_json(out/'validation.json', val)
    names = ['protocol.json','runtime.json','history.csv','training.png','VAL_LOCK.json','validation.json']
    if not args.smoke:
        paths = prepare(args.data_root, cache, 'testing', lock=out/'VAL_LOCK.json',
                        side=args.side, detail=args.detail)
        test = evaluate(net, Cines(paths, 'cuda', args.sampling), micro, native=True)
        if test['patients'] != 50 or test['native']['all']['frames'] != 200:
            raise RuntimeError('Incomplete official test coverage')
        write_json(out/'testing.json', test)
        names.append('testing.json')
        print('Locked TEST', test['ef_pp'][test['primary']], test['native']['all']['macro'], flush=True)
    mark_done(out, names)
    verify_done(out)
    print('CAMUS complete', out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--data-root', type=Path, default=DATA)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--tag', required=True)
    p.add_argument('--seed', type=int, default=SEED, help='Initialization, training order, shifts and cadence')
    p.add_argument('--sampling', choices=('native', 'phase32'), default='native')
    p.add_argument('--side', type=int, choices=(112, 160), default=112)
    p.add_argument('--biplane', action='store_true', help='Train views as pairs and couple EF to predicted contours')
    p.add_argument('--transverse', action='store_true', help='Use A/L change in the paired EF readout')
    p.add_argument('--contraction', action='store_true', help='Supervise each training view on its own change in LV width')
    p.add_argument('--view-contrast', action='store_true', help='Explain paired EF differences using TRAIN silhouettes')
    p.add_argument('--xview', action='store_true', help='Condition first 2CH clip on final 4CH state')
    p.add_argument('--xcov',action='store_true',help='Condition 4CH on paired 2CH covariance')
    p.add_argument('--cbalance',action='store_true',help='Use polarity covariance in direct EF readout')
    p.add_argument('--centered-views', action='store_true', help='Train direct view contributions with a fixed patient mean')
    p.add_argument('--balance-backbone', action='store_true', help='Damp only direct EF gradients to the encoder')
    p.add_argument('--detail', action='store_true', help='Refine segmentation on aligned 224-pixel images')
    p.add_argument('--view-detail', action='store_true', help='Separate only the final detail projection by view')
    p.add_argument('--deep-detail', action='store_true', help='Expand the endpoint refiner to 28 and 14 pixels')
    p.add_argument('--plane-context', action='store_true', help='Condition the shared contour context on the view')
    p.add_argument('--motion-detail', action='store_true', help='Condition detail on motion within the observed clip')
    p.add_argument('--token-detail', action='store_true', help='Feed each endpoint patch grid to the deep detail head')
    p.add_argument('--area-targets', action='store_true', help='Use TRAIN class occupancy for the 224 detail loss')
    p.add_argument('--regularize', action='store_true', help='Cine-consistent pose and gain augmentation on TRAIN')
    p.add_argument('--pace', action='store_true', help='Vary the interior frame cadence on TRAIN only')
    p.add_argument('--duration', action='store_true', help='Also vary the number of sampled intervals on TRAIN')
    p.add_argument('--align-tail', action='store_true', help='Use real left context in the incomplete final block')
    p.add_argument('--single-view', action='store_true', help='Also train a same-view EF estimate when the other view is absent')
    p.add_argument('--wall', action='store_true', help='Balance training errors on LV and LV+MYO boundaries')
    p.add_argument('--smoke', action='store_true', help='Development subset; never read TEST images or labels')
    args = p.parse_args()
    if args.xcov and args.cbalance:
        p.error('XCov and CBalance are independent')
    if (args.cbalance or args.xcov) and not (args.view_contrast and args.biplane and args.align_tail and args.side==112
                              and args.deep_detail and args.view_detail and args.transverse and args.pace and not args.xview):
        p.error('CBalance requires the original V protocol')
    if args.xview and not (args.view_contrast and args.biplane and args.align_tail and args.side==112):
        p.error('XView expects paired native V protocol')
    if not re.fullmatch('[a-zA-Z0-9_-]+', args.tag):
        p.error('Invalid tag')
    if not 0 <= args.seed < 2**32:
        p.error('--seed must be an unsigned 32-bit integer')
    if args.contraction and not args.transverse:
        p.error('--contraction requires --transverse')
    if args.view_contrast and not args.biplane:
        p.error('--view-contrast requires --biplane')
    if args.centered_views and (not args.transverse or args.single_view or args.view_contrast or args.regularize):
        p.error('--centered-views requires --transverse without --single-view, --view-contrast or --regularize')
    if args.detail and args.side != 112:
        p.error('--detail requires --side 112')
    if (args.view_detail or args.deep_detail) and not args.detail:
        p.error('--view-detail and --deep-detail require --detail')
    if args.motion_detail and not (args.detail and args.align_tail):
        p.error('--motion-detail requires --detail and --align-tail')
    if args.token_detail and not (args.detail and args.deep_detail):
        p.error('--token-detail requires --detail and --deep-detail')
    if args.area_targets and (not args.detail or args.regularize or args.wall):
        p.error('--area-targets requires --detail without --regularize or --wall')
    if args.align_tail and args.sampling != 'native':
        p.error('--align-tail is only defined for native sampling')
    if args.pace and args.sampling != 'native':
        p.error('--pace requires --sampling native')
    if args.duration and not args.pace:
        p.error('--duration requires --pace')
    if args.plane_context and not (args.view_detail and args.deep_detail):
        p.error('--plane-context requires --view-detail and --deep-detail')
    if args.single_view and not args.biplane:
        p.error('--single-view requires --biplane')
    if args.transverse and not args.biplane:
        p.error('--transverse requires --biplane')
    name = args.tag + ('_smoke' if args.smoke else '')
    out, ckpt = args.output/'result'/name, args.output/'ckpt'/name
    with run_lock(out):
        run(args, out, ckpt)
        print(export_results(out, args.output/'exports'/f'{name}.zip'), flush=True)


if __name__ == '__main__':
    main()
