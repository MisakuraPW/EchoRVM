"""Joint decoder / JF optimization. Only TRAIN masks create distance fields."""
import copy

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn

from . import ar_jd, ar_t1

ARMS = ('SFinal', 'SDist')


def signed_distance(y):
    # Truncated, area-normalized variant of Kervadec et al., MIDL 2019.
    mask = np.asarray(y, dtype=bool)
    if mask.ndim != 2:
        raise ValueError('Expected one real 2D mask')
    if not mask.any() or mask.all():
        return np.full(mask.shape, -1. if mask.all() else 1., dtype=np.float32)
    phi = distance_transform_edt(~mask) - distance_transform_edt(mask)
    return (phi.clip(-4, 4)/4).astype(np.float32)


def training_batch(samples):
    # Executes in the loader workers, after the view geometry has been applied.
    for s in samples:
        s['phi'] = torch.from_numpy(np.stack([signed_distance(t) for t in s['mask']]))
    return samples


class Output(nn.Module):
    def __init__(self, decoder, refiner):
        super().__init__()
        self.seg = copy.deepcopy(decoder)
        self.refiner = copy.deepcopy(refiner)
        self.requires_grad_(True)

    def forward(self, tokens, gray):
        z = self.seg(tokens, 14)
        r, _ = self.refiner(gray, z[:, 1]-z[:, 0])
        return z, r


def terms(model, tokens, gray, mask, phi=None):
    z, r = model(tokens, gray)
    q = (3*r).sigmoid()
    y = mask.float()
    if q.shape != y.shape or y.ndim != 3 or len(y) % 2:
        raise ValueError('Expected two real masks per patient')
    area = y.sum((1, 2))
    final = 1 - (2*(q*y).sum((1, 2))+1e-5)/(q.sum((1, 2))+area+1e-5)
    distance = q.new_zeros(())
    if phi is not None:
        if phi.shape != y.shape:
            raise ValueError('Distance grid not aligned')
        distance = ((phi*(q-y)).sum((1, 2))/area.clamp_min(1)).mean()
    return torch.stack((ar_jd.dice_loss(z, mask), final.mean(), distance))


def check_grad(model, batch):
    # Neither the raw Dice nor the boundary term may satisfy this check.
    final = terms(model, *batch[:3])[1]
    gradients = torch.autograd.grad(final, (model.seg.head.weight, model.refiner.layers[-1].weight))
    norms = [float(g.norm()) for g in gradients]
    if not np.isfinite(norms).all() or min(norms) <= 0:
        raise ValueError('Final mask Dice disconnected')
    return dict(decoder=norms[0], refiner=norms[1])


def optimizer(model):
    return torch.optim.AdamW([dict(params=model.seg.parameters(), lr=3e-5),
                              dict(params=model.refiner.parameters(), lr=1e-3)], weight_decay=.01)


def update(model, opt, cache, order, micro, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    model.train()
    opt.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    total = torch.zeros(4, device=device)
    for sub in order.split(micro):
        batch = ar_jd.fetch(cache if arm == 'SDist' else cache[:3], sub, device)
        values = terms(model, *batch)
        loss = .5*(values[0]+values[1])+.15*values[2]
        w = len(sub)/len(order)
        (loss*w).backward()
        total += torch.cat((loss[None], values)).detach()*w
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return total, norm


@torch.no_grad()
def validate(model, cache, keep=False):
    model.eval()
    values, margins = [], []
    for batch in zip(*(a.split(32) for a in cache), strict=True):
        tokens, gray, y = [a.flatten(0, 2).to(next(model.parameters()).device) for a in batch]
        _, margin = model(tokens, gray)
        hard = margin > 0
        den = hard.sum((1, 2))+y.sum((1, 2))
        values.append(torch.stack(((hard & y.bool()).sum((1, 2)), den)))
        if keep:
            margins.append(margin.cpu())
    tp, den = torch.cat(values, 1).double()
    return (dict(dice=float(torch.where(den>0, 2*tp/den, 1.).mean()),
                 global_dice=float(2*tp.sum()/den.sum())), torch.cat(margins) if keep else None)


@torch.no_grad()
def packed(net, outputs, samples):
    """One encoder, one unmodified JA EF path. Score targets only after dense prediction."""
    systems = {'JR': net, **outputs}

    def encode(live, x, _):
        out = net.backbone.stream_clip(x, live.state)
        live.state = out['final_state']
        tokens = out['features'].flatten(0, 1)
        hard = [h.refiner.dense(x, h.seg(tokens, 14)).reshape(len(x), 16, 112, 112)>0
                for h in systems.values()]
        return torch.stack(hard, 2), {'JR': out['frame_outputs'][:, ::2].mean(2)}

    reads, logits = ar_t1.shared_batch(net, {}, samples, encode_heads=encode)
    return reads['JR'], {k: None if logits is None else logits[:, :, i] for i, k in enumerate(systems)}


def decision(arms):
    results = {}
    for k in ARMS:
        seg = arms[k]['seg']
        ok = (seg['all']['delta_pp'] >= .03 and seg['all']['global_delta_pp'] >= -.02
              and min(seg['ED']['delta_pp'], seg['ES']['delta_pp']) >= -.02
              and arms[k]['ef_identical'])
        results[k] = dict(candidate=bool(ok))
    return dict(split='val', arms=results, selected=max(
        (k for k in ARMS if results[k]['candidate']), key=lambda k: arms[k]['metrics']['dice_mean'], default=None))
