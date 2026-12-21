"""Replay locked CAMUS weights on VAL only, with paired differences by cine length."""
import argparse
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.run_camus_transfer import OUT, SOURCE, T6_HASH, read, restore
from research_pipeline.camus_transfer_data import CLASSES, DATA, patients, prepare
from research_pipeline.camus_biplane import single_view
from research_pipeline.camus_transfer import Cines, forward, from_protocol, refine
from research_pipeline.camus_transfer_metrics import evaluate
from research_pipeline.artifacts import digest, file_hash, write_json


def paired(a, b, use):
    """Resample patients, never individual images or repeated EF estimates."""
    x, y = np.asarray(a, float)[use], np.asarray(b, float)[use]
    if len(x) == 0:
        return dict(n=0)
    delta = y-x
    idx = np.random.default_rng(20261221).integers(len(x), size=(5000,len(x)))
    ci = np.quantile(delta[idx].mean(1), [.025,.975])
    return dict(n=len(x), baseline=float(x.mean()), candidate=float(y.mean()),
                delta=float(delta.mean()), ci95=ci.tolist())


def compare(a, b):
    for key in ('length', 'ef', 'poor'):
        if not np.array_equal(a[key], b[key]):
            raise ValueError('Mismatched VAL patients or views')
    total = len(a['mae'])
    short = (a['length'] <= 16).any(axis=1)
    tail = (a['length'] > 16) & ((a['length']-1)%16 < 4)
    partitions = {'all':np.ones(total,bool), 'any_at_most_16':short, 'both_over_16':~short,
                  'any_tail_1_to_4':tail.any(axis=1), 'no_tail_1_to_4':~tail.any(axis=1)}
    result = {}
    for name, use in partitions.items():
        entry = dict(mae=paired(a['mae'],b['mae'],use),
                     dice_pct=paired(a['dice'].mean(1),b['dice'].mean(1),use),
                     mean_true_ef=float(a['ef'][use].mean()) if use.any() else None,
                     any_poor=int(a['poor'][use].any(1).sum()))
        if 'transfer_only' in a:
            entry['same_formula_without_joint_training'] = paired(a['transfer_only'],b['mae'],use)
        if 'structures' in a:
            for c, label in enumerate(CLASSES):
                entry[label] = paired(a['structures'][:,c], b['structures'][:,c], use)
        result[name] = entry
    for i, view in enumerate(('2CH','4CH')):
        length = a['length'][:,i]
        result[view] = {}
        for key, use in [('all', np.ones(total,bool)), ('at_most_16',length<=16),
                         ('over_16',length>16), ('tail_1_to_4',tail[:,i]),
                         ('good_medium', ~a['poor'][:,i]), ('poor',a['poor'][:,i])]:
            result[view][key] = dict(single_view_mae=paired(a['per_view'][:,i],b['per_view'][:,i],use),
                                     dice_pct=paired(a['dice'][:,i],b['dice'][:,i],use))
            if 'single_direct_error' in b:
                result[view][key]['vs_same_weights_direct'] = paired(
                    b['single_direct_error'][:,i], b['per_view'][:,i], use)
    return result


@torch.inference_mode()
def isolated_four_chamber(net, data, rows):
    """No opposite-view image enters these 4CH model calls. Export only aggregate diagnostics."""
    if any(p.parent.name != 'validation' for p in data.paths):
        raise ValueError('Single-view replay is validation only')
    net.eval()
    predictions = []
    view = torch.ones(1, device=data.labels.device, dtype=torch.long)
    for j in range(1, len(data.paths), 2):
        _, x, lengths, _, _, *extra = data.batch([j])
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
            direct, logits = forward(net,x,lengths)
            if data.detail:
                logits = refine(net, extra[0], logits, [j], x, lengths)
        predictions.append(.5*(direct + single_view(logits,net.mono_fit,view)))
    pred = torch.cat(predictions).cpu().numpy()
    err = abs(pred-rows['single_predictions'][:,1])
    return dict(n=len(pred), isolated_mae=float(abs(pred-rows['ef']).mean()),
                batch_mae=float(rows['per_view'][:,1].mean()), max_abs_diff=float(err.max()),
                mean_abs_diff=float(err.mean()))


def replay(args, tag, reference_fit=None):
    out = args.output/'result'/tag
    protocol = read(out/'protocol.json')
    if (protocol['smoke'] or protocol['source_sha256'] != T6_HASH
            or digest(patients(args.data_root)) != protocol['split']):
        raise ValueError('Incompatible CAMUS run')
    side = protocol.get('side',112)
    detail = protocol.get('detail',False)
    paths = prepare(args.data_root, args.output/'cache/v1', 'validation', side=side, detail=detail)
    data = Cines(paths, 'cuda', protocol.get('sampling','native'))
    if len(paths) != 100:
        raise ValueError('Not all validation views are present')
    net = from_protocol(args.source, 'cuda', protocol)
    lock = restore(net, args.output/'ckpt'/tag, out, protocol)
    rows = {}
    metrics = evaluate(net, data, read(out/'runtime.json')['micro'], native=True, quality=True,
                       validation_rows=rows, reference_fit=reference_fit)
    if hasattr(net, 'mono_fit'):
        rows['standalone'] = isolated_four_chamber(net, data, rows)
    prev = read(out/'validation.json')
    for actual, expected in [(metrics['score'],lock['score']),
                             (metrics['native']['all']['macro']['dice_pct'],
                              prev['native']['all']['macro']['dice_pct'])]:
        if not math.isclose(actual,expected,abs_tol=1.e-4):
            raise RuntimeError(f'VAL replay mismatch {actual} vs {expected}')
    print(f'{tag} VAL replay passed: {lock["epoch"]}', flush=True)
    return rows, lock['sha256'], metrics['quality']


def control_pairs(groups, candidates):
    pairs = []
    for group in groups:
        if (len(group) < 2 or len(set(group)) != len(group)
                or not set(group).issubset(candidates)):
            raise ValueError('Paired control must identify distinct candidates')
        pairs.extend((group[0], target) for target in group[1:])
    if len(set(pairs)) != len(pairs):
        raise ValueError('Duplicate paired contrast')
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', required=True)
    p.add_argument('--candidate', required=True, nargs='+')
    p.add_argument('--data-root', type=Path, default=DATA)
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--name', required=True)
    p.add_argument('--paired-control', nargs='+', metavar='TAG', action='append', default=[],
                   help='First candidate is the reference for the other named candidates; repeat for more controls')
    args = p.parse_args()
    if not all(re.fullmatch('[A-Za-z0-9_-]+', v) for v in (args.name, args.baseline, *args.candidate)):
        p.error('Invalid tag')
    if file_hash(args.source) != T6_HASH:
        raise ValueError('Source mismatch')
    contrasts = control_pairs(args.paired_control, args.candidate)
    needed = {tag for pair in contrasts for tag in pair}
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    dest = args.output/'comparisons'/f'{args.name}.json'
    if dest.exists():
        raise FileExistsError(dest)
    configs = {tag:read(args.output/'result'/tag/'protocol.json') for tag in [args.baseline,*args.candidate]}
    side = configs[args.baseline].get('side',112)
    fits = {tuple(c['geometry_fit']) for c in configs.values() if c.get('side',112)==side and c.get('geometry_fit')}
    # The optional diagnostic is a post-hoc A/sqrt(L) estimate on a direct-only model.
    use_reference = not configs[args.baseline].get('geometry_fit') and not any(
        c.get('transverse') for c in configs.values())
    ref = next(iter(fits)) if use_reference and len(fits)==1 else None
    baseline, sha, quality = replay(args, args.baseline, ref)
    report = dict(baseline=args.baseline, sha256=sha, split='validation', counts='patients',
                  bootstrap='5000 paired patient resamples; descriptive after model selection', arms={},
                  quality=quality)
    retained = {}
    for tag in args.candidate:
        rows, candidate_sha, quality = replay(args, tag)
        control = baseline
        if configs[tag].get('side',112) != side or tuple(configs[tag].get('geometry_fit',[])) != ref:
            control = {k:v for k,v in baseline.items() if k != 'transfer_only'}
        report['arms'][tag] = dict(sha256=candidate_sha, paired=compare(control,rows),quality=quality)
        if 'standalone' in rows:
            report['arms'][tag]['standalone_4CH'] = rows['standalone']
        if tag in needed:
            retained[tag] = rows
    if contrasts:
        report['contrasts'] = [dict(baseline=source, candidate=target,
                                    paired=compare(retained[source],retained[target]))
                               for source,target in contrasts]
    write_json(dest,report)
    print(dest,file_hash(dest),flush=True)


if __name__ == '__main__':
    main()
