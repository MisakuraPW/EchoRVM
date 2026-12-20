"""Independent replacements for the JF refiner. No change to JR's encoder or EF readout."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from . import ar_jf, ar_jm

ARMS = ('SContrast', 'SWide')


def contrast(x, p):
    """Local two-sided appearance cue; inspired by doi:10.1109/TIP.2008.2002304."""
    avg = F.avg_pool2d(torch.cat((p, p*x, (1-p)*x, x, x.square()), 1),
                       9, 1, 4, count_include_pad=False)
    s, px, ox, mean, second = avg.chunk(5, 1)
    s = s.clamp(0., 1.)
    inside = px / s.clamp_min(1e-6)
    outside = ox / (1-s).clamp_min(1e-6)
    difference = inside-outside
    signal = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False) - .5*(inside+outside)
    variance = (second-mean.square()).clamp_min(0)
    cue = 4*s*(1-s)*difference*signal / (variance+difference.square()+.02**2)
    return cue.clamp(-1., 1.)


class Refiner(ar_jf.Refiner):
    def __init__(self, arm, initial):
        nn.Module.__init__(self)
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.layers = copy.deepcopy(initial.layers)
        if arm == 'SContrast':
            old = self.layers[0]
            with torch.random.fork_rng(devices=[]):
                first = nn.Conv2d(4, 8, 3, padding=1).to(old.weight)
            with torch.no_grad():
                first.weight[:, :3].copy_(old.weight)
                first.weight[:, 3].zero_()
                first.bias.copy_(old.bias)
            self.layers[0] = first

    def forward(self, image, margin):
        if image.shape != margin.shape or image.ndim != 3:
            raise ValueError('Mismatched gray image and margin')
        x = image[:, None]
        p = margin.sigmoid()[:, None]
        features = [x, x-F.avg_pool2d(x, 7, 1, 3, count_include_pad=False), p]
        if self.arm == 'SContrast':
            features.append(contrast(x, p))
            u = ar_jf.edge(p)
        else:
            u = F.max_pool2d(p, 9, 1, 4) + F.max_pool2d(-p, 9, 1, 4)
        residual = self.layers(torch.cat(features, 1))
        return margin.clamp(-2, 2) + (u*residual)[:, 0], u[:, 0]


@torch.no_grad()
def packed(net, heads, batch):
    """Use JR's packed path once. Its second output carries SContrast; collect SWide after dense inference."""
    order = sorted(range(len(batch)), key=lambda i: -len(batch[i]['video']))
    selected = {}
    start = 0

    class Compare:
        def dense(self, x, logits):
            nonlocal start
            first = heads['SContrast'].dense(x, logits)
            second = heads['SWide'].dense(x, logits).view(len(x), 16, 112, 112) > 0
            # Only the scorer knows the target positions, after predicting every plane.
            for row, i in enumerate(order[:len(x)]):
                for f in batch[i]['targets']:
                    if start <= f < start+16:
                        selected[i, f] = second[row, f-start].clone()
            start += 16
            return first

    ef, pair = ar_jm.packed(net, batch, extra=Compare())
    if pair is None:
        return ef, dict.fromkeys(('JR', *ARMS))
    hard = torch.stack([selected[i, f] for i, s in enumerate(batch) for f in s['targets']]).float()
    return ef, dict(JR=pair[:, 0], SContrast=pair[:, 1], SWide=torch.stack((1-hard, hard), 1))


def decompose(pred, target, tp):
    if not 0 <= tp <= min(pred, target):
        raise ValueError('Invalid overlap')
    den = max(pred+target, 1)
    return abs(pred-target)/den, 2*(min(pred,target)-tp)/den


def decision(reports, timings):
    results = {}
    for k in ARMS:
        stats = reports[k]['seg']
        overhead = timings[k]['all_ms'][0]/timings['JR']['all_ms'][0] - 1
        ok = (stats['all']['delta_pp'] >= .03 and stats['all']['global_delta_pp'] >= -.02
              and min(stats['ED']['delta_pp'], stats['ES']['delta_pp']) >= -.02
              and reports[k]['ef_identical'] and overhead <= .15)
        results[k] = dict(candidate=bool(ok), overhead=overhead)
    eligible = [k for k in ARMS if results[k]['candidate']]
    return dict(split='val', arms=results, selected=max(
        eligible, key=lambda k: reports[k]['metrics']['dice_mean'], default=None))
