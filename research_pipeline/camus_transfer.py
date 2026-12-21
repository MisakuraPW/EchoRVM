"""T6 short-cine transfer: one recurrent encoding for EF and both endpoint masks."""
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.video_mae import flat_sinusoid
from .ar_jm import load
from .camus_transfer_data import VIEWS


class Cines:
    """The development data fit on a single GPU in fp16, without the native masks."""
    def __init__(self, paths, device):
        self.paths = paths
        self.lengths, self.qualities, self.first, self.stamps = [], [], [], []
        videos, masks, labels = [], [], []
        for i, path in enumerate(paths):
            with np.load(path, allow_pickle=False) as d:
                view = VIEWS[i % 2]
                if str(d['view']) != view or not path.stem.endswith('_' + view):
                    raise ValueError('Missing or misordered CAMUS view')
                videos.append(d['video'])
                masks.append(d['masks'])
                labels.append(float(d['ef']))
                self.lengths.append(len(videos[-1]))
                self.qualities.append(str(d['quality']))
                self.first.append(bool(d['ed_first']))
                self.stamps.append(str(d['stamp']))
            if i % 2 and (paths[i-1].stem[:-4] != path.stem[:-4] or labels[-2] != labels[-1]):
                raise ValueError('CAMUS patient or EF mismatch')
        if len(paths) % 2:
            raise ValueError('Unpaired views')
        self.labels = torch.tensor(labels, device=device)
        self.masks = torch.as_tensor(np.stack(masks), device=device)
        length = math.ceil(max(self.lengths)/16)*16
        self.video = torch.empty(len(paths), length, 112, 112, dtype=torch.float16, device=device)
        for i, v in enumerate(videos):
            self.video[i, :len(v)] = torch.as_tensor(v, device=device)
            if len(v) < length:
                self.video[i, len(v):] = self.video[i, len(v)-1:len(v)]
        self.by_length = sorted(range(len(paths)), key=lambda i: -self.lengths[i])

    def batch(self, ids, train=False):
        ids = sorted(ids, key=lambda i: -self.lengths[i])
        lengths = [self.lengths[i] for i in ids]
        idx = torch.tensor(ids, device=self.labels.device)
        x = self.video[idx, :math.ceil(lengths[0]/16)*16].float()
        y = self.masks[idx]
        if train:
            x, y = translate(x, y)
        return ids, x, lengths, self.labels[idx], y.flatten(0, 1).long()


def translate(x, y):
    """One integer translation per cine. Reject moves truncating any annotated foreground."""
    n, _, h, w = x.shape
    offset = torch.randint(-4, 4, (n, 2), device=x.device)
    grid = torch.arange(h*w, device=x.device)
    yy = grid[None] // w - offset[:, 0:1]
    xx = grid[None] % w - offset[:, 1:2]
    valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    indices = (yy*w + xx).clamp(0, h*w-1)
    def move(t):
        flat = t.flatten(2).gather(2, indices[:, None].expand(-1, t.shape[1], -1))
        return (flat * valid[:, None]).view_as(t)
    a = move(y)
    ok = ((a > 0).sum((1,2,3)) == (y > 0).sum((1,2,3)))[:, None, None, None]
    return torch.where(ok, move(x), x), torch.where(ok, a, y)


def expand_seg(seg):
    """Split background log mass across background, myocardium and LA, preserving LV odds."""
    old = seg.head
    p = seg.patch_size**2
    if old.out_features != 2*p:
        raise ValueError('Expected the T6 two-class patch decoder')
    head = nn.Linear(old.in_features, 4*p).to(old.weight)
    with torch.no_grad():
        head.weight.copy_(old.weight.view(p, 2, -1)[:, [0, 1, 0, 0]].reshape_as(head.weight))
        b = old.bias.view(p, 2)[:, [0, 1, 0, 0]]
        b[:, [0, 2, 3]] -= math.log(3)
        head.bias.copy_(b.flatten())
    seg.head = head
    seg.num_classes = 4


def model(source, device):
    net = load(source)
    expand_seg(net.seg)
    net.requires_grad_(True).train()
    # The short-cine readout has no separate history token.
    net.ef.history_type.requires_grad_(False)
    return net.to(device)


def read_ef(head, sequence, lengths):
    h = head.project(sequence)
    h = head.norm(h + flat_sinusoid(h.shape[-1], h.shape[1]).to(h))
    t = torch.arange(h.shape[1], device=h.device)[None]
    valid = (t < lengths[:, None]) & (t >= lengths[:, None]-64)
    weights = head.score(h).float().masked_fill(~valid[:, :, None], -torch.inf).softmax(1)
    return head.regress((h.float()*weights).sum(1)).squeeze(-1).float()*100


def forward(net, x, lengths):
    """Longest first. Retired rows are never passed to the next recurrent step."""
    if sorted(lengths, reverse=True) != lengths or len(x) != len(lengths) or min(lengths) < 2:
        raise ValueError('Bad CAMUS batch')
    count = len(x)
    ll = torch.tensor(lengths, device=x.device)
    state, chunks, ends = None, [], []
    for t in range(0, lengths[0], 16):
        k = sum(n > t for n in lengths)
        video = x[:k, t:t+16, None].expand(-1, -1, 3, -1, -1)
        out = net.backbone.stream_clip(video, state[:k] if state is not None else None)
        state = out['final_state']
        z = out['features']
        if not t:
            start = z[:, 0]
        keep = sum(n > t+16 for n in lengths)
        if keep < k:
            rows = torch.arange(keep, k, device=x.device)
            ends.append(z[rows, (ll[keep:k]-t-1)//2])
        chunks.append(F.pad(out['frame_outputs'].mean(2), (0, 0, 0, 0, 0, count-k)))
    pred = read_ef(net.ef, torch.cat(chunks, 1), ll)
    planes = torch.stack((start, torch.cat(ends[::-1])), 1).flatten(0, 1)
    logits = net.seg(planes, 14).float()
    # Keep the original frame-level LV boundary residual against the pooled non-LV logit.
    gray = torch.stack((x[:, 0], x[torch.arange(count, device=x.device), ll-1]), 1).flatten(0, 1)
    margin = logits[:, 1] - logits[:, [0, 2, 3]].logsumexp(1)
    refined, _ = net.refiner(gray, margin)
    lv = logits[:, 1] + (refined - margin.clamp(-2, 2))
    return pred, torch.cat((logits[:, :1], lv[:, None], logits[:, 2:]), 1)


def losses(net, batch):
    _, x, lengths, labels, y = batch
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
        pred, z = forward(net, x, lengths)
    ef = F.smooth_l1_loss(pred, labels, beta=2.)
    target = (y[:, None] == torch.arange(1, 4, device=x.device)[None, :, None, None]).float()
    prob = z.softmax(1)[:, 1:]
    dice = (2*(target*prob).sum((2,3)) + 1)/((target+prob).sum((2,3))+1)
    seg = 1-dice.mean() + .3*F.cross_entropy(z, y)
    return torch.stack((seg + ef/20, seg, ef))


def probe(net, data, effective):
    trials = []
    net.train()
    for b in (16, 8, 4, 2, 1):
        if b > effective:
            continue
        ids = data.by_length[:b]
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            for i in range(3):
                net.zero_grad(set_to_none=True)
                if i == 1:
                    torch.cuda.synchronize()
                    start = time.monotonic()
                loss = losses(net, data.batch(ids, True))[0]
                loss.backward()
                del loss
            torch.cuda.synchronize()
            elapsed = time.monotonic()-start
            peak = torch.cuda.max_memory_allocated()
            free, _ = torch.cuda.mem_get_info()
            headroom = free + torch.cuda.memory_reserved() - peak
            norms = {}
            for name in ('backbone', 'ef', 'seg', 'refiner'):
                grads = [p.grad.norm() for p in getattr(net,name).parameters() if p.grad is not None]
                norm = float(torch.stack(grads).norm())
                if not 0 < norm < math.inf:
                    raise RuntimeError(f'Bad {name} gradient')
                norms[name] = norm
            trial = dict(micro=b, views_s=2*b/elapsed, gib=peak/2**30,
                         safe=headroom>2*2**30, gradients=norms)
        except torch.cuda.OutOfMemoryError:
            trial = dict(micro=b, safe=False, oom=True)
        finally:
            net.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        print('CAMUS probe', trial, flush=True)
        trials.append(trial)
        if sum(t['safe'] for t in trials) >= 3:
            break
    valid = [t for t in trials if t['safe']]
    if not valid:
        raise RuntimeError('No safe microbatch')
    return max(valid, key=lambda t:t['views_s'])['micro'], trials
