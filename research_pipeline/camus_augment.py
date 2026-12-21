"""Cine-consistent pose, scale and gain perturbations for the small CAMUS train split."""
import math

import torch
from torch.nn import functional as F


def _theta(angles, scale):
    cs = angles.cos()/scale
    sn = angles.sin()/scale
    z = torch.zeros_like(cs)
    return torch.stack((cs, sn, z, -sn, cs, z), dim=1).view(-1, 2, 3)


def _fits(y, angle, scale):
    # Analytical forward map in pixel-center coordinates. Reject an unsafe
    # transform for the entire acquisition, including its higher-resolution view.
    h, w = y.shape[-2:]
    yy = (2*torch.arange(h, device=y.device).float()+1)/h-1
    xx = (2*torch.arange(w, device=y.device).float()+1)/w-1
    cs = (angle.cos()*scale)[:,None,None]
    sn = (angle.sin()*scale)[:,None,None]
    a = cs*xx[None,None,:] - sn*yy[None,:,None]
    b = sn*xx[None,None,:] + cs*yy[None,:,None]
    inside = (a.abs() < 1-1/w) & (b.abs() < 1-1/h)
    return ~(y.bool().any(1) & ~inside).flatten(1).any(1)


def _apply(images, targets, theta, gamma, gain, depth, active):
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    xx = F.grid_sample(images.float(), grid, mode='bilinear', align_corners=False)
    yy = F.grid_sample(targets.float(), grid, mode='nearest', align_corners=False)
    xx = torch.where(active, xx, images)
    yy = torch.where(active, yy.to(targets.dtype), targets)
    ramp = (2*torch.arange(images.shape[-2], device=images.device)+1)/images.shape[-2]-1
    intensity = xx.clamp(0,1).pow(gamma) * gain * (1+depth*ramp[None,None,:,None])
    return intensity.clamp(0,1), yy


def augment(x, y, images=None, targets=None):
    """Training only. Poses and gains are shared over all frames, never over unrelated cines."""
    values = torch.rand(7, len(x), device=x.device)
    angle = (values[0]*2-1)*math.radians(7)
    scale = .90+.20*values[1]
    ok = (values[2]<.65) & _fits(y,angle,scale)
    if images is not None:
        ok &= _fits(targets,angle,scale)
    active = ok[:,None,None,None]
    theta = _theta(angle, scale)
    use = (values[3]<.70).float()
    gamma, gain, depth = [(base + use*(values[i]*2-1)*delta)[:,None,None,None]
                          for i,base,delta in [(4,1.,.18),(5,1.,.12),(6,0.,.10)]]
    params = theta, gamma, gain, depth, active
    result = _apply(x, y, *params)
    if images is not None:
        return *result, *_apply(images, targets, *params)
    return result
