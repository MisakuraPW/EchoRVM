"""Causal directed or phase-indexed movement, alongside the original global S."""
import torch
from torch import nn
from torch.nn import functional as F


def temporal_groups(encoded, steps, mask, valid):
    if mask is not None:
        valid = valid[~mask].reshape(len(encoded), -1)
    weights = valid.reshape(len(encoded), steps, -1)
    count = weights.sum(2)
    x = encoded.reshape(len(encoded), steps, -1, encoded.shape[-1])
    x = x.masked_fill(~weights.bool()[..., None], 0).float().sum(2)
    return x / count.clamp_min(1)[..., None], count > 0


def directed(z, valid):
    """Oriented consecutive pairs in homogeneous coordinates, including open arcs."""
    with torch.autocast(device_type=z.device.type, enabled=False):
        z = z.float()
        z = torch.cat((z, torch.ones_like(z[..., :1])), -1)
        pairs = (valid[:, :-1] & valid[:, 1:])[:, :, None, None]
        a, b = z[:, :-1], z[:, 1:]
        # Subtract before accumulation: the symmetric a @ a.T cancels anyway,
        # and a completely still trajectory now produces an exact zero.
        moment = torch.einsum('bthi,bthj->bhij', (b - a) * pairs, a)
        skew = moment - moment.transpose(-1, -2)
        return skew / pairs.sum(1, keepdim=True).clamp_min(1)


class TransitionWriter(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.heads = dim // 64
        self.project = nn.Linear(dim, self.heads * 7, bias=False)

    def forward(self, encoded, steps, mask, valid, previous=None):
        x, good = temporal_groups(encoded, steps, mask, valid)
        mean = x.sum(1, keepdim=True) / good.sum(1)[:, None, None].clamp_min(1)
        centered = (x - mean) * good[..., None]
        rms = (centered.square().mean((1, 2), keepdim=True) + 1e-4).sqrt()
        z = self.project(centered / rms).reshape(len(encoded), steps, self.heads, 7)
        return directed(z, good).reshape(len(encoded), 1, -1)


def phase_weights(area, good, center=None):
    """Four overlapping sectors: large, contracting, small, expanding.

    The axis is scaled in TRAIN half-excursion units. Derivatives stay within
    the current L16. A still, centered segment casts no phase vote.
    """
    if area.shape != good.shape or area.shape[1] < 2:
        raise ValueError('Expected time-aligned area values and validity')
    if center is None:
        center = (area*good).sum(1, keepdim=True)/good.sum(1, keepdim=True).clamp_min(1)
    left = torch.cat((area[:, :1], area[:, :-1]), 1)
    right = torch.cat((area[:, 1:], area[:, -1:]), 1)
    prev = F.pad(good[:, :-1], (1, 0), value=False)
    nxt = F.pad(good[:, 1:], (0, 1), value=False)
    # One observed neighbour supplies only half the directional evidence at a boundary.
    slope = .5*((area - left)*prev + (right - area)*nxt)
    u, v = (area - center), -4*slope
    radius2 = u.square() + v.square()
    confidence = radius2/(radius2+.0625)
    directions = torch.stack((u, v, -u, -v), 2) / (radius2+.01).sqrt()[..., None]
    return (3*directions).softmax(2) * (confidence*good)[..., None]


class TrajectoryWriter(nn.Module):
    def __init__(self, dim):
        super().__init__()
        if dim != 384:
            raise ValueError('Trajectory bundle expects 384 channels')
        self.project = nn.Linear(dim, 94, bias=False)
        self.register_buffer('axis', torch.zeros(dim))
        self.register_buffer('bias', torch.zeros(()))

    def forward(self, encoded, steps, mask, valid, previous=None):
        x, good = temporal_groups(encoded, steps, mask, valid)
        with torch.autocast(device_type=encoded.device.type, enabled=False):
            area = (x @ self.axis + self.bias).clamp(-5, 5)
            local = (area*good).sum(1, keepdim=True)/good.sum(1, keepdim=True).clamp_min(1)
            center = local
            if previous is not None:
                bank = previous[:, 1].float().reshape(len(x), 4, 96)
                mass = bank[:, :, -1].sum(1, keepdim=True)
                center = (local + bank[:, :, -2].sum(1, keepdim=True))/(1 + mass)
            weights = phase_weights(area, good, center)/good.sum(1)[:, None, None].clamp_min(1)
            values = torch.cat((self.project(x), area[..., None], torch.ones_like(area[..., None])), 2)
            # Update numerator and mass together. Unseen sectors add no pseudo-observations.
            return torch.bmm(weights.transpose(1, 2), values).reshape(len(x), 1, -1)


class MotionState(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, tokens, state=None):
        if tokens.shape[1] != 2 or (state is not None and state.shape != tokens.shape):
            raise ValueError('Expected global vector and directed statistic')
        prev = None if state is None else state[:, :1]
        out, new = self.core(tokens[:, :1], prev)
        update = tokens[:, 1:] if state is None else .5 * (tokens[:, 1:] + state[:, 1:])
        return out, torch.cat((new, update), dim=1)


class MotionRead(nn.Module):
    def __init__(self, block, dim, trajectory=False):
        super().__init__()
        self.block = block
        self.heads = dim // 64
        self.query = nn.Linear(dim, 94 if trajectory else self.heads * 7, bias=False)
        self.output = nn.Linear(94 if trajectory else self.heads * 8, dim, bias=False)
        nn.init.zeros_(self.output.weight)
        self.observe = None

    def response(self, q, matrix):
        z = self.query(q).reshape(len(q), q.shape[1], self.heads, 7)
        z = torch.cat((z, torch.ones_like(z[..., :1])), -1)
        operator = matrix.reshape(len(q), self.heads, 8, 8)
        return torch.einsum('bhij,bnhj->bnhi', operator, z).flatten(2)

    def forward(self, x, state):
        if state.shape != (len(x), 2, x.shape[-1]):
            raise ValueError('Need exactly one global and one motion statistic')
        b = self.block
        q = b.norm_q(x)
        base = b.cross(q, b.norm_ctx(state[:, :1]))
        delta = self.output(self.response(q, state[:, 1:]))
        if self.observe is not None:
            self.observe(state[:, 1:].detach(), delta.detach(), base.detach())
        x = x + b.drop_path(base + delta)
        x = x + b.drop_path(b.mlp(b.norm_mlp(x)))
        return x + b.drop_path(b.self_attn(b.norm_self(x)))


class TrajectoryRead(MotionRead):
    def response(self, q, matrix):
        bank = matrix.reshape(len(q), 4, 96).float()
        mass = bank[:, :, -1:]
        value = bank[:, :, :94]
        # The ordinary S already carries an appearance summary. Only read deviations.
        mean = value.sum(1, keepdim=True)/mass.sum(1, keepdim=True).clamp_min(1e-5)
        diff = value/mass.clamp_min(1e-5) - mean
        diff = diff * (mass/(mass+.02))
        query = F.normalize(self.query(q).float(), dim=-1, eps=.01)
        key = F.normalize(diff, dim=-1, eps=.05)
        logits = 8*torch.bmm(query, key.transpose(1, 2)).float() + mass.transpose(1, 2).clamp_min(1e-6).log()
        return torch.bmm(logits.softmax(-1), diff)


def make_dynamics(dim, memory, fusion, mode):
    if mode not in ('directed', 'trajectory') or dim % 64:
        raise ValueError('Expected directed or phase-indexed memory')
    device = next(memory.parameters()).device
    # Do not change the downstream task-head RNG stream.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        if mode == 'trajectory':
            writer = TrajectoryWriter(dim)
            reader = TrajectoryRead(fusion, dim, trajectory=True)
        else:
            writer = TransitionWriter(dim)
            reader = MotionRead(fusion, dim)
    return writer.to(device), MotionState(memory), reader.to(device)
