"""Variable-length chronological execution over the unchanged A-R weights."""

from collections import defaultdict
from functools import lru_cache
from math import exp, log

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .video_mae import flat_sinusoid, get_3d_sincos_pos_embed, tubelet_patchify


def fixed_partition(frames, length=16):
    return tuple(min(length, frames-i) for i in range(0, frames, length))


def random_partition(frames, cap, rng):
    if rng.random() < .25:
        return fixed_partition(frames, min(cap, 16))
    lo, hi = min(4, frames), min(32, frames)
    p = 1/exp(rng.uniform(log(lo), log(hi)))
    breaks = rng.random(frames-1) < p
    start, result = 0, []
    for end in range(1, frames+1):
        if end == frames or end-start == cap or breaks[end-1]:
            result.append(end-start)
            start = end
    return tuple(result)


def fold_tail(logits, remaining):
    values = logits.float().log_softmax(-1)
    if remaining < values.shape[-1]:
        values = torch.cat((values[..., :remaining-1],
                            values[..., remaining-1:].logsumexp(-1, keepdim=True)), -1)
    # An exactly deterministic tail should contribute exactly zero gradient.
    return values if values.shape[-1] != 1 else values*0


class LengthPolicy(nn.Module):
    def __init__(self, dim, cap):
        super().__init__()
        if not 16 <= cap <= 64:
            raise ValueError('Length cap must preserve the fixed L16 control')
        self.cap = cap
        self.observe = nn.Sequential(nn.Conv2d(1, 16, 5, 2, 2), nn.GroupNorm(4, 16), nn.GELU(),
                                     nn.Conv2d(16, 32, 3, 2, 1), nn.GroupNorm(8, 32), nn.GELU(),
                                     nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(128, 64))
        self.state = nn.Linear(dim, 64, bias=False)
        self.hidden = nn.Sequential(nn.Linear(64*3+4, 128), nn.GELU())
        self.out = nn.Linear(128, cap)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.fill_(log(.5/(cap-1)))
            self.out.bias[15] = log(.5)

    def forward(self, first, preceding, state, offset, remaining, stride_seconds):
        # Only the first arrived frame, its immediate predecessor, and old S.
        frames = first[None] if preceding is None else torch.stack((first, preceding))
        descriptions = self.observe(F.interpolate(frames[:, :1].float(), size=(32, 32), mode='area'))
        now = descriptions[:1]
        past = torch.zeros_like(now) if preceding is None else descriptions[1:2]
        history = torch.zeros_like(now) if state is None else self.state(state.detach().reshape(1, -1))
        time = now.new_tensor([[offset/64, remaining/64, float(preceding is not None), stride_seconds]])
        return fold_tail(self.out(self.hidden(torch.cat((now, now-past, history, time), -1))).squeeze(0), remaining)


def credit_loss(sample_loss, greedy_loss, log_probs, target_actions, scale, weights=None):
    """A target credits decisions only through the segment providing its features."""
    advantage = (sample_loss-greedy_loss).detach().flatten()
    prefix = torch.stack(log_probs).cumsum(0)
    terms = advantage * prefix[list(target_actions)] / max(float(scale), 1e-6)
    if weights is None:
        return terms.mean(), advantage
    weights = torch.as_tensor(weights, device=terms.device, dtype=terms.dtype)
    return (terms*weights).sum()/weights.sum(), advantage


def permute_paths(window_ids, lengths, paths, seed):
    """Permute whole paths among equal-size windows; deterministic by stable ID."""
    groups, result, donors = defaultdict(list), {}, {}
    if len(set(window_ids)) != len(window_ids):
        raise ValueError('Window IDs must be unique')
    for key, length, path in zip(window_ids, lengths, paths, strict=True):
        if sum(path) != length:
            raise ValueError('Donor path does not cover its window')
        groups[length].append((key, tuple(path)))
    rng = np.random.default_rng(seed)
    for length in sorted(groups):
        group = sorted(groups[length])
        order = rng.permutation(len(group))
        for i, index in enumerate(order):
            key = group[index][0]
            donor, path = group[order[(i+1) % len(group)]]
            result[key], donors[key] = path, donor
    return result, donors


@lru_cache(maxsize=64)
def analytic_position(flat, dim, groups, h, w):
    return flat_sinusoid(dim, groups*h*w) if flat else get_3d_sincos_pos_embed(dim, groups, h, w)


def position(model, name, value, groups):
    fixed = getattr(model, name)
    if groups <= model.token_grid[0]:
        return fixed[:, :value.shape[1]].to(value)
    _, h, w = model.token_grid
    return analytic_position(model.variable_flat_position, value.shape[-1], groups, h, w).to(value)


def pad_even(video):
    return torch.cat((video, video[:, -1:]), 1) if video.shape[1] % 2 else video


def frame_targets(model, video):
    """Compute one fixed-window target; segments only repack its frame offsets."""
    b, n = video.shape[:2]
    spatial = model.token_grid[1]*model.token_grid[2]
    value = tubelet_patchify(model._normalize_input(pad_even(video)), 2, model.patch_size)
    value = value.reshape(b, -1, spatial, 2, model.patch_size**2*model.in_chans)
    if model.norm_pix_loss:
        both = value.flatten(-2)
        all_frames = (both-both.mean(-1, keepdim=True))/(both.var(-1, keepdim=True, unbiased=False)+1e-6).sqrt()
        value = all_frames.reshape_as(value)
        if n % 2:
            last = both[:, -1:, :, :both.shape[-1]//2]
            last = (last-last.mean(-1, keepdim=True))/(last.var(-1, keepdim=True, unbiased=False)+1e-6).sqrt()
            value = torch.cat((value[:, :-1], torch.stack((last, last), -2)), 1)
    return value.transpose(2, 3).flatten(1, 2)[:, :n]


def segment(model, clip, past, visible=None):
    """One exact-shape bucket: no all-invalid attention rows are constructed."""
    length = clip.shape[1]
    groups = (length+1)//2
    spatial = model.token_grid[1]*model.token_grid[2]
    padded = pad_even(clip)
    tokens = model.patch_embed.proj(model._normalize_input(padded).permute(0, 2, 1, 3, 4)).flatten(2).transpose(1, 2)
    tokens = tokens + position(model, 'pos_embed', tokens, groups)
    indices = None
    if visible is not None:
        indices = (visible[:, None]+torch.arange(groups, device=clip.device)[None, :, None]*spatial).flatten(1)
        tokens = tokens.gather(1, indices[..., None].expand(-1, -1, model.embed_dim))
    tokens = model.run_blocks(tokens, model.blocks[:model.read_after_block])
    if past is not None:
        tokens = model._call(model.feature_fusion, tokens, past.to(tokens))
    tokens = model.norm(model.run_blocks(tokens, model.blocks[model.read_after_block:]))
    shaped = tokens.reshape(len(clip), groups, -1, tokens.shape[-1])
    if length % 2:
        weights = tokens.new_tensor([2]*(groups-1)+[1]).float()
        mean = (shaped.float().mean(2)*weights[None, :, None]).sum(1)/length
    else:
        mean = tokens.mean(1)
    _, state = model._call(model.memory, mean[:, None].to(tokens), past)
    if visible is None:
        return shaped, state, None
    value = model.decoder_embed(tokens)
    dense = model.mask_token.to(value).expand(len(clip), groups*spatial, -1)
    dense = dense.scatter(1, indices[..., None].expand_as(value), value)
    dense = dense + position(model, 'decoder_pos_embed', dense, groups)
    if past is not None:
        dense = model.memory_fusion(dense, model.memory_to_decoder(past).to(dense))
    pred = model.decoder_pred(model.decoder_norm(model.run_blocks(dense, model.decoder_blocks)))
    return shaped, state, pred.reshape(len(clip), groups, spatial, 2, -1).transpose(2, 3).flatten(1, 2)[:, :length]


def rollout(model, videos, partitions, *, policy=None, generators=None, fps=None,
            targets=None, visibility=None, task='ef', bucket=True, policy_grad=False):
    """Keep independent graph-connected S per window; bucket only ready segments."""
    size = len(videos)
    if not size or len(partitions) != size or any(not 0 < len(x) <= 64 for x in videos):
        raise ValueError('Expected nonempty chronological windows of at most 64 real frames')
    for video, path in zip(videos, partitions):
        if not isinstance(path, str) and (sum(path) != len(video) or min(path, default=0) < 1):
            raise ValueError('Invalid explicit partition')
    offsets, states, result = [0]*size, [None]*size, []
    for _ in videos:
        result.append(dict(lengths=[], logs=[], entropy=[], reads=0, fifo=[],
                           target_maps={}, target_actions={}, error=None))
    truth = [frame_targets(model, x[None])[0] for x in videos] if visibility is not None else None
    while any(start < len(x) for start, x in zip(offsets, videos)):
        ready = defaultdict(list)
        for i, (start, video, path, rec) in enumerate(zip(offsets, videos, partitions, result)):
            if start == len(video):
                continue
            if isinstance(path, str):
                with torch.set_grad_enabled(torch.is_grad_enabled() and policy_grad and path == 'sample'):
                    logp = policy(video[start], None if not start else video[start-1], states[i], start,
                                  len(video)-start, 1/fps[i] if fps and fps[i] > 0 else 0.)
                    action = (torch.multinomial(logp.detach().exp(), 1, generator=generators[i]).item()
                              if path == 'sample' else logp.argmax().item())
                    length = action+1
                    rec['logs'].append(logp[action]); rec['entropy'].append(-(logp.exp()*logp).sum())
            else:
                length = path[len(rec['lengths'])]
            ready[(length, states[i] is not None, 0 if bucket else i)].append(i)
        for (length, has_past, _), indices in ready.items():
            clips = torch.stack([videos[i][offsets[i]:offsets[i]+length] for i in indices])
            past = torch.cat([states[i] for i in indices]) if has_past else None
            visible = torch.stack([visibility[i] for i in indices]) if visibility is not None else None
            native, next_state, pred = segment(model, clips, past, visible)
            for k, i in enumerate(indices):
                rec, start = result[i], offsets[i]
                states[i] = next_state[k:k+1]
                rec['reads'] += int(has_past)
                if pred is not None:
                    spatial = pred.shape[-2]
                    mask = torch.ones(spatial, device=pred.device, dtype=torch.bool).scatter(0, visible[k], False)
                    error = (pred[k].float()-truth[i][start:start+length].float()).square()
                    term = error.masked_fill(~mask[None, :, None], 0).sum()
                    rec['error'] = term if rec['error'] is None else rec['error']+term
                elif task == 'ef':
                    frames = native[k].mean(1).repeat_interleave(2, 0)[:length]
                    rec['fifo'].append(frames)
                else:
                    for t in targets[i]:
                        if start <= t < start+length:
                            rec['target_maps'][t] = native[k, (t-start)//2]
                            rec['target_actions'][t] = len(rec['lengths'])
                rec['lengths'].append(length)
                offsets[i] += length
    for i, rec in enumerate(result):
        rec['state'] = states[i]
        if visibility is not None:
            spatial = model.token_grid[1]*model.token_grid[2]
            rec['loss'] = rec.pop('error')/(len(videos[i])*(spatial-len(visibility[i]))*model.patch_size**2*model.in_chans)
        elif task == 'ef':
            rec['features'] = torch.cat(rec.pop('fifo'), 0)[-64:]
    return result
