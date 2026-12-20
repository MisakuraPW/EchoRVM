"""TRAIN-only endpoint supervision for JR's unchanged projected EF readout."""
import csv
import hashlib
import math
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import ar_je

ARMS = ('Espan', 'Esize')


def training_sizes(path, cases):
    """Parse EDV/ESV only after both the official split and the train manifest agree."""
    eligible = {c['patient']: c for c in cases}
    if len(eligible) != len(cases):
        raise ValueError('Duplicate train patient')
    selected = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['Split'].strip().lower() != 'train':
                continue
            key = Path(row['FileName']).stem
            if key not in eligible:
                continue
            edv, esv = float(row['EDV']), float(row['ESV'])
            ef = float(eligible[key]['ef'])
            if (key in selected or not math.isfinite(edv) or not 0 < esv <= edv
                    or not 0 <= ef < 100 or abs(100*(1-esv/edv)-ef) > .050001):
                raise ValueError('Invalid TRAIN volume or EF identity')
            selected[key] = (edv, esv)
    if selected.keys() != eligible.keys():
        raise ValueError('Missing TRAIN volume')
    return selected


def supervision(cases, sizes):
    frames, scales, reasons = [], [], Counter()
    digest = hashlib.sha256()
    for c in cases:
        n = c['frames']
        end = 16 * min(12, n//16)
        ts = sorted(r['frame'] for r in c['traces'])
        if end < 64 or any(not isinstance(f, int) or not 0 <= f < n for f in ts):
            raise ValueError('Invalid source index')
        if len(ts) != 2:
            reason = 'not_two'
        elif ts[-1] >= end:
            reason = 'outside_prefix'
        elif ts[0]//2 == ts[1]//2:
            reason = 'same_tubelet'
        else:
            reason = 'paired'
        reasons[reason] += 1
        frames.append(ts if reason == 'paired' else [-1, -1])
        edv, esv = sizes[c['patient']]
        scales.append((math.log(edv/100) + math.log(esv/100))/2)
        digest.update(repr((c['patient'], end, ts, edv, esv)).encode())
    return dict(frames=torch.tensor(frames), size=torch.tensor(scales, dtype=torch.float32),
                audit=dict(n=len(cases), volumes=len(sizes), reasons=dict(reasons), sha256=digest.hexdigest()))


def predictor():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        return nn.Linear(64, 1)


def auxiliary(head, readout, x, lengths, target, frames, scale=None):
    """One value per real endpoint. Neither sign, time nor position is a model input."""
    n = len(lengths)
    if frames.shape != (n, 2) or target.shape != (n,) or len(x) != n:
        raise ValueError('Endpoint supervision does not match the batch')
    valid = frames[:, 0] >= 0
    if (not torch.all(frames[~valid] == -1) or (frames[valid] < 0).any()
            or (frames[valid] >= 16*frames.new_tensor(lengths)[valid, None]).any()
            or (frames[valid, 0]//2 == frames[valid, 1]//2).any()):
        raise ValueError('Invalid endpoint pair')
    ids = valid.nonzero().flatten()
    if len(ids) == 0:
        return x.new_zeros(()), x.new_zeros(()), 0
    # Gather only eligible real rows, never cache slack or the -1 sentinels.
    ti = frames[ids].to(x.device)
    ids = ids.to(x.device)
    z = x[ids[:, None], ti//16, ti%16]
    u, v = readout(head.norm(head.project(z))).squeeze(-1).unbind(1)
    span_target = -torch.log1p(-target[ids]/100.)
    span = F.smooth_l1_loss((u-v).abs(), span_target, reduction='sum', beta=.2)/n
    size = span.new_zeros(())
    if scale is not None:
        size = F.smooth_l1_loss((u+v)/2, scale.to(x.device)[ids], reduction='sum', beta=.2)/n
    return span, size, len(ids)


def objective(head, readout, cache, info, ids, phase, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    lengths = [cache['lengths'][i] for i in ids.tolist()]
    target = cache['target'][ids]
    x = cache['tokens'][ids, phase[ids], :max(lengths)].to(target.device)
    base = ar_je.patient_loss(head, x, lengths, target, 'all')
    span, size, pairs = auxiliary(head, readout, x, lengths, target, info['frames'][ids],
                                  info['size'][ids] if arm == 'Esize' else None)
    parts = torch.stack((base, span, size))
    return base + .2*(span+size), parts.detach(), pairs
