"""C3: paired incoming-state horizons at constant targets and retired statistics; no TEST."""
import argparse
from collections import defaultdict
from copy import copy
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_jc, ar_jm, ar_joint_stream as js
from research_pipeline.artifacts import file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_t6 as t6, run_ar_t11 as ref
from tools.ar_rolling_stats import paired
from tools.run_ar_rolling import frames
from tools.run_ar_t1 import archive
from tools.run_patch8_stage_a import lock_selection

ROOT = t6.ROOT.with_name('outputs_cr_horizon')
FILES = ['protocol.json', 'train_spectrum.json', 'val_ef.csv', 'val_seg.csv', 'effects.json']
RANKS = (32, 128)


def data(tag, smoke):
    cfg, _ = t6.plan(tag, smoke)
    if (file_hash(ref.CKPT/'T6.pt') != ref.SOURCE or file_hash(ref.BASE/'DONE.json') != ref.SEAL
            or not verify_done(ref.BASE)):
        raise ValueError('Unsealed T6 checkpoint')
    em = js._load_manifest(cfg['data']['ef_recipe']['data']['manifest'])
    sm = js._load_manifest(cfg['data']['seg_recipe']['data']['coverage_manifest'])
    if 'test' in em or 'test' in sm:
        raise ValueError('TRAIN and VAL only')
    val = js.Union(sm, em, 'val', 42)
    tr = [c for c in em['train'] if c['frames'] >= 128]
    if {s['patient'] for s in tr} & {s['patient'] for s in val.cases}:
        raise ValueError('Leaking PCA rows')
    return tr, val


def advance(model, clips, state=None, reader=None):
    values = []
    for x in clips:
        out = model.backbone.stream_clip(x, state)
        state = out['final_state']
        if reader is not None:
            v = reader.push(out['frame_outputs'][:, ::2].mean(2))
            if v is not None:
                values.append(v)
    return state, values


def basis(samples):
    x = samples.reshape(-1, samples.shape[-1]).double()
    center = x.mean(0)
    x = x - center
    eigen, vectors = torch.linalg.eigh(x.T @ x)
    values = eigen.flip(0).clamp_min(0)
    if not torch.isfinite(values).all() or values.sum() <= 0:
        raise ValueError('Degenerate TRAIN states')
    fraction = values.cumsum(0) / values.sum()
    return center.float(), vectors.flip(1).float(), fraction


def compress(state, projection, rank):
    center, vectors = projection
    bank = vectors[:, :rank]
    return ((state - center) @ bank) @ bank.T + center


def fit_basis(net, train, smoke, device):
    size = 24 if smoke else 384
    index = np.random.default_rng(241225).choice(len(train), size, replace=False)
    all_states = []
    for i in range(0, len(index), 8):
        x = torch.stack([frames(train[j], 0, 128) for j in index[i:i+8]]).to(device)
        s = None
        for clip in x.split(16, 1):
            s = net.backbone.stream_clip(clip, s)['final_state']
            all_states.append(s.cpu())
    center, vectors, fraction = basis(torch.cat(all_states))
    stats = dict(train_patients=size, samples=size*8, ranks={str(k): float(fraction[k-1]) for k in RANKS},
                 dimensions95=int((fraction < .95).sum())+1, variance=fraction.tolist())
    return (center.to(device), vectors.to(device)), stats


def histories(net, prefix, full, projection):
    # S changes at one junction. Reuse the actual full state for long-enough budgets.
    states = {'full': full}
    for k in (1, 2, 4):
        states['L'+str(k)] = full if len(prefix) <= k else advance(net, prefix[-k:])[0]
    for rank in RANKS:
        states['K'+str(rank)] = compress(full, projection, rank)
    return states


def fork(reader):
    other = copy(reader)
    other.d = reader.d.copy()
    return other


def ef_replay(net, clips, projection):
    if len(clips) != 8:
        raise ValueError('C3 EF needs eight genuine clips')
    initial = ar_jc.Stream(net.ef, 'projected', ar_jc.positions(net.ef), balanced=False)
    full, _ = advance(net, clips[:4], reader=initial)
    bundle = histories(net, clips[:4], full, projection)
    outputs = {}
    for name, state in bundle.items():
        # All arms start from identical FIFO + retired mass. At the final report,
        # the four original clips have retired exactly once, irrespective of S.
        reader = fork(initial)
        _, pred = advance(net, clips[4:], state, reader)
        outputs[name] = torch.stack(pred, dim=1).cpu()
    if not torch.equal(outputs['L4'], outputs['full']):
        raise ValueError('Full prefix failed to reproduce itself')
    return outputs


def ef_rows(net, val, projection, prior, smoke, device):
    ids = [i for i, c in enumerate(val.cases) if c['frames'] >= 128 and val.labels[i] is not None]
    if not smoke and len(ids) != 1131:
        raise ValueError('Unexpected W128 cohort')
    if smoke:
        ids = ids[:16]
    rows = []
    start = time.monotonic()
    for j in range(0, len(ids), 8):
        subset = ids[j:j+8]
        x = torch.stack([frames(val.cases[i], 0, 128) for i in subset]).to(device)
        predictions = ef_replay(net, x.split(16, 1), projection)
        for b, i in enumerate(subset):
            case = t6.jm.opaque(val.cases[i]['patient'])
            for k, end in enumerate((80, 96, 112, 128)):
                ref_row = prior[case, end]
                if float(ref_row['target']) != val.labels[i]:
                    raise ValueError('Different VAL label')
                rows.append(dict(case=case, end=end, fps=val.cases[i]['fps'], target=val.labels[i],
                    replay_error=abs(float(ref_row['T6']) - predictions['full'][b, k].item()),
                    **{a: float(v[b, k]) for a, v in predictions.items()}))
        if j % 160 == 0 or j+8 >= len(ids):
            print('EF', j+len(subset), len(ids), round(time.monotonic()-start, 1), flush=True)
    return rows


def seg_rows(net, val, projection, prior, smoke, device):
    groups = defaultdict(list)
    for i, (_, targets, _, _) in enumerate(val.records):
        for j, t in enumerate(targets):
            groups[t//16].append((i, j, t))
    if not smoke and sum(map(len, groups.values())) != 2576:
        raise ValueError('Unexpected annotation count')
    rows = []
    start = time.monotonic()
    for d in sorted(groups):
        if d == 0 or smoke and d > 5:
            continue
        selected = groups[d][:4] if smoke else groups[d]
        for lo in range(0, len(selected), 8):
            jobs = selected[lo:lo+8]
            samples = [val[i] for i, _, _ in jobs]
            clips = torch.stack([s['video'][:16*(d+1)] for s in samples]).to(device).split(16, 1)
            full = advance(net, clips[:-1])[0]
            states = histories(net, clips[:-1], full, projection)
            times = [t % 16 for _, _, t in jobs]
            idx = torch.arange(len(jobs), device=device)
            truth = torch.stack([s['mask'][j] for s, (_, j, _) in zip(samples, jobs)]).bool().to(device)
            scores = {}
            for arm, state in states.items():
                if state is full and 'full' in scores:
                    scores[arm] = scores['full']
                    continue
                z = net.backbone.stream_clip(clips[-1], state)['features']
                logits = net.seg(z[idx, [t//2 for t in times]], 14)
                margin = logits[:, 1] - logits[:, 0]
                pred = net.refiner(clips[-1][idx, times, 0], margin)[0] > 0
                den = pred.sum((1, 2)) + truth.sum((1, 2))
                scores[arm] = (200 * (pred & truth).sum((1, 2)).double() / den.clamp_min(1)).tolist()
            for b, (i, j, t) in enumerate(jobs):
                case = t6.jm.opaque(val.cases[i]['patient'])
                r = prior[case, t]
                if int(r['t']) != int(samples[b]['mask'][j].sum()):
                    raise ValueError('Changed segmentation target')
                rows.append(dict(case=case, f=t, history=d, phase=r['phase'], fps=val.cases[i]['fps'],
                    replay_error=abs(float(r['dice'])*100 - scores['full'][b]),
                    **{a: v[b] for a, v in scores.items()}))
        print('SEG', d, len(rows), round(time.monotonic()-start, 1), flush=True)
    return rows, len(groups[0])


def effects(rows, task, arms):
    def measure(r, name):
        return abs(r[name]-r['target']) if task == 'ef' else r[name]
    out = {}
    if not rows:
        return out
    cases = defaultdict(list)
    for row in rows:
        cases[row['case']].append(row)
    def values(key):
        return np.array([np.mean([measure(r, key) for r in v]) for v in cases.values()])
    baseline = values('full')
    for key in arms:
        effect = paired(values(key), baseline)[0]
        out[key] = dict(metric=effect[0], delta=effect[2], ci=effect[3:].tolist(),
                        absolute_prediction_or_score_shift=float(np.mean([abs(r[key]-r['full']) for r in rows])))
    return dict(cases=len(cases), observations=len(rows), full=float(baseline.mean()), comparisons=out)


def matched_junction(ef, seg, arms):
    # Make the intervention on the exact same incoming S, not just the same patient.
    by_case = {r['case']: r for r in ef if r['end'] == 80}
    annotated = [r for r in seg if 64 <= r['f'] < 80 and r['case'] in by_case]
    ids = sorted({r['case'] for r in annotated})
    return dict(ef=effects([by_case[i] for i in ids], 'ef', arms),
                seg=effects(annotated, 'seg', arms))


def summarize(ef, seg, first):
    if not ef or not seg or any(not np.isfinite(r[k]) for r in ef+seg for k in
                               ('L1', 'L2', 'L4', 'K32', 'K128', 'full', 'replay_error')):
        raise ValueError('Missing C3 replay')
    drift = {k: dict(mean=np.mean([r['replay_error'] for r in v]), maximum=max(r['replay_error'] for r in v))
             for k, v in [('ef', ef), ('seg', seg)]}
    # GEMM batching differs from deployment. Reject meaningful replay discrepancies.
    if drift['ef']['maximum'] > .002 or drift['seg']['mean'] > .005 or drift['seg']['maximum'] > .2:
        raise ValueError('T6 replay drift: ' + str(drift))
    arms = ('L1', 'L2', 'L4', 'K32', 'K128')
    return dict(replay=drift, first_clip_targets_without_history=first,
        matched_clip5=matched_junction(ef, seg, arms),
        ef={'M128': effects(ef, 'ef', arms), **{str(t): effects([r for r in ef if r['end']==t], 'ef', arms)
                                             for t in (80, 96, 112, 128)}},
        seg={str(k): effects([r for r in seg if r['history'] >= k], 'seg', arms) for k in (1, 2, 4, 5, 8)},
        phase={name: effects([r for r in seg if r['history'] >= 2 and r['phase']==name], 'seg', arms)
               for name in ('ED', 'ES')})


@torch.no_grad()
def run(tag, smoke, dest):
    train, val = data(tag, smoke)
    device = torch.device('cuda')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net = ar_jm.load(ref.CKPT/'T6.pt', device)
    lock_selection(dest/'protocol.json', dict(tag=tag, smoke=smoke, T6=ref.SOURCE, script=file_hash(__file__),
        design='VAL only. One incoming S bottleneck, no retraining. Lk replays most recent k real clips, '
               'Kk projects full incoming S onto k TRAIN PCs once. EF: first four original clips and H '
               'held fixed, intervene before clip 5 then roll through 8; segmentation: before target clip. '
               'These are local sensitivities, not the minimum capacity of a retrained system.'))
    bank, profile = fit_basis(net, train, smoke, device)
    write_json(dest/'train_spectrum.json', profile)
    ef_prior = {(r['case'], int(r['end'])):r for r in t6.jm.table(ref.BASE/'val_ef.csv')}
    seg_prior = {(r['case'], int(r['f'])):r for r in t6.jm.table(ref.BASE/'val_seg.csv') if r['model']=='T6'}
    ef = ef_rows(net, val, bank, ef_prior, smoke, device)
    seg, first = seg_rows(net, val, bank, seg_prior, smoke, device)
    csv_rows(dest/'val_ef.csv', ef)
    csv_rows(dest/'val_seg.csv', seg)
    write_json(dest/'effects.json', summarize(ef, seg, first))
    mark_done(dest, FILES)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['smoke', 'diagnose'])
    parser.add_argument('--tag', required=True, type=safe_name)
    args = parser.parse_args()
    smoke = args.action == 'smoke'
    dest = ROOT/'result'/(args.tag + ('_smoke' if smoke else ''))
    with run_lock(dest):
        if not verify_done(dest):
            run(args.tag, smoke, dest)
        if not smoke:
            archive(dest, FILES)
