"""B3: a causal memory of directed movement, alongside the original global S."""
import torch
from torch import nn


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

    def forward(self, encoded, steps, mask, valid):
        x, good = temporal_groups(encoded, steps, mask, valid)
        mean = x.sum(1, keepdim=True) / good.sum(1)[:, None, None].clamp_min(1)
        centered = (x - mean) * good[..., None]
        rms = (centered.square().mean((1, 2), keepdim=True) + 1e-4).sqrt()
        z = self.project(centered / rms).reshape(len(encoded), steps, self.heads, 7)
        return directed(z, good).reshape(len(encoded), 1, -1)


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
    def __init__(self, block, dim):
        super().__init__()
        self.block = block
        self.heads = dim // 64
        self.query = nn.Linear(dim, self.heads * 7, bias=False)
        self.output = nn.Linear(self.heads * 8, dim, bias=False)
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


def make_dynamics(dim, memory, fusion, mode):
    if mode != 'directed' or dim % 64:
        raise ValueError('Expected directed motion with 64-dimensional blocks')
    device = next(memory.parameters()).device
    # Do not change the downstream task-head RNG stream.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        writer = TransitionWriter(dim)
        reader = MotionRead(fusion, dim)
    return writer.to(device), MotionState(memory), reader.to(device)
