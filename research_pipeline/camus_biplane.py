"""A training-only fit of a biplane change proxy, then joint EF/contour adaptation.

These proxies are not Simpson volume measurements. The larger endpoint serves
as the reference per view, without access to a ground-truth phase label.
"""
import math

import torch


def log_change(masks, *, transverse=False):
    """Signed change in stored frame order for each acquisition, before view fusion."""
    if masks.ndim != 4 or masks.shape[1] != 2:
        raise ValueError('Expected two endpoints per view')
    h, w = masks.shape[-2:]
    y = torch.linspace(-1, 1, h, device=masks.device)[:, None]
    x = torch.linspace(-1, 1, w, device=masks.device)[None, :]
    m = masks.float().flatten(0, 1)
    area = m.sum((-1, -2)).clamp_min(1.)
    weights = m/area[:, None, None]
    dx = x - (weights*x).sum((-1, -2), keepdim=True)
    dy = y - (weights*y).sum((-1, -2), keepdim=True)
    xx = (weights*dx.square()).sum((-1, -2))
    yy = (weights*dy.square()).sum((-1, -2))
    xy = (weights*dx*dy).sum((-1, -2))
    # Principal spread provides a rotation-invariant long-axis proxy.
    major = .5*(xx + yy + ((xx-yy).square()+4*xy.square()+1.e-12).sqrt())
    length = major.clamp_min(1.e-5).sqrt().view(-1, 2)
    area = area.view(-1, 2)
    # A/L approximates transverse extent. The original A/sqrt(L) retains more
    # longitudinal shortening. All coordinate conversion constants cancel.
    exponent = 1. if transverse else .5
    return (area.log().diff(dim=-1) - exponent*length.log().diff(dim=-1)).squeeze(-1)


def change(masks, *, transverse=False):
    """[patient, view, endpoint, height, width] -> one volume-change proxy in pp."""
    if masks.ndim != 5 or masks.shape[1:3] != (2, 2):
        raise ValueError('Expected two views and two endpoints for each patient')
    log_r = log_change(masks.flatten(0, 1), transverse=transverse).view(-1, 2)
    return 100 * (-torch.expm1(-log_r.abs().sum(1)))


def contraction_loss(logits, targets):
    """Train each view on its own signed log-width change, not the patient's joint EF."""
    if (logits.ndim != 4 or logits.shape[1] != 4 or len(logits) % 2 or
            targets.shape != logits[:, 1].shape):
        raise ValueError('Need matching pairs of CAMUS logits and target masks')
    shape = (-1, 2, *targets.shape[-2:])
    prob = logits.float().softmax(1)[:, 1].square().reshape(shape)
    actual = (targets == 1).reshape(shape)
    predicted = log_change(prob, transverse=True)
    reference = log_change(actual, transverse=True)
    valid = actual.flatten(2).any(-1).all(-1)
    error = torch.nn.functional.smooth_l1_loss(
        100*predicted, 100*reference, beta=2., reduction='none')
    return (error*valid).sum()/valid.sum().clamp_min(1)


def single_change(masks):
    """For one view, approximate the change of A^2/L without the opposite acquisition."""
    if masks.ndim != 4 or masks.shape[1] != 2:
        raise ValueError('Single-view geometry requires two endpoints per view')
    return change(masks[:, None].expand(-1, 2, -1, -1, -1))


def fit_train(data, view=None, *, transverse=False):
    """Derive the affine map once from TRAIN masks and EF. No model predictions or VAL."""
    if not data.paths or any(p.parent.name != 'training' for p in data.paths):
        raise ValueError('The biplane scale is fit on training patients only')
    masks = data.masks.reshape(-1, 2, 2, data.side, data.side)
    if view not in (None, 0, 1):
        raise ValueError('Expected 2CH or 4CH')
    if view is not None and transverse:
        raise ValueError('Transverse readout is defined only for a pair')
    if view is None:
        x = torch.cat([change(block == 1, transverse=transverse) for block in masks.split(32)]).double()
    else:
        x = torch.cat([single_change(block[:,view] == 1) for block in masks.split(32)]).double()
    return _fit_affine(x, data.labels)


def _fit_affine(x, labels):
    y = labels[::2].double()
    if len(x) != len(y) or len(x) < 4 or not torch.equal(y, labels[1::2].double()):
        raise ValueError('Unpaired EF labels')
    xc = x-x.mean()
    slope = float((xc*(y-y.mean())).sum()/xc.square().sum())
    intercept = float(y.mean()-slope*x.mean())
    if not math.isfinite(intercept) or not 0 < slope < 3:
        raise ValueError('Invalid training geometry fit')
    return round(slope, 6), round(intercept, 6)


@torch.no_grad()
def centered_view_targets(data):
    """Assign view-local training targets whose within-patient mean is the measured EF."""
    if not data.paths or any(p.parent.name != 'training' for p in data.paths):
        raise ValueError('View targets require training cases only')
    if len(data.masks) != len(data.labels) or len(data.labels) % 2:
        raise ValueError('Need both acquisitions of every patient')
    widths = []
    for batch in data.masks.split(32):
        masks = batch == 1
        if not masks.flatten(2).any(-1).all():
            raise ValueError('Empty endpoint in training geometry')
        d = log_change(masks, transverse=True).double().abs()
        widths.append(-100*torch.expm1(-2*d))
    scores = torch.cat(widths).view(-1, 2)
    fits = [_fit_affine(x, data.labels) for x in scores.unbind(1)]
    a, b = scores.new_tensor(fits).unbind(1)
    q = scores*a + b
    targets = data.labels.view(-1, 2) + (q - q.mean(1, keepdim=True))
    if not torch.isfinite(targets).all():
        raise ValueError('Nonfinite view targets')
    return targets.flatten().float(), [list(fit) for fit in fits]


def biplane(logits, params, *, transverse=False):
    """Rows in patient order: 2CH first/last then 4CH first/last, no annotations."""
    prob = logits.float().softmax(1)[:, 1].square()
    raw = change(prob.reshape(-1, 2, 2, *prob.shape[-2:]), transverse=transverse)
    return params[0]*raw + params[1]


def single_view(logits, params, views):
    """Use only the current view's predicted logits and its TRAIN fit, even for a singleton."""
    if len(logits) != len(views)*2 or params.shape != (2, 2):
        raise ValueError('Invalid view count or calibration')
    prob = logits.float().softmax(1)[:, 1].square()
    raw = single_change(prob.reshape(-1, 2, *prob.shape[-2:]))
    slope, intercept = params[views].unbind(-1)
    return slope*raw + intercept


def contrast_loss(predictions, targets, params):
    """TRAIN only: explain the antisymmetric part of paired predictions by visible motion."""
    if (predictions.ndim != 2 or predictions.shape[1] != 2 or params.shape != (2, 2)
            or targets.ndim != 3 or len(targets) != predictions.numel()*2):
        raise ValueError('Expected two ordered acquisitions and four masks per patient')
    masks = (targets == 1).reshape(-1, 2, *targets.shape[-2:])
    valid = masks.flatten(2).any(-1).view(-1, 4).all(1)
    proxy = single_change(masks).view(-1, 2)*params[:, 0] + params[:, 1]
    observed = .5*(proxy[:, 0]-proxy[:, 1])
    estimated = .5*(predictions[:, 0]-predictions[:, 1])
    diff = torch.nn.functional.smooth_l1_loss(estimated, observed, beta=2., reduction='none')
    return (diff*valid).sum()/valid.sum().clamp_min(1)


def pair_order(ids):
    order = sorted(range(len(ids)), key=ids.__getitem__)
    if (len(ids) % 2 or len(set(ids)) != len(ids) or any(
            ids[i] % 2 or ids[i]+1 != ids[j] for i,j in zip(order[::2], order[1::2]))):
        raise ValueError('Incomplete biplane batch')
    return order
