"""Decoder-only adaptation on coherent, shifted natural streams from JS1."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .ar_natural_seg import NaturalVideos, decode, extent, pad_tail
from utils.final_temporal_data import _close, _prepare_video, _rng, _trace_mask, read_echo_input


def eligible(metrics, anchor, timing):
    return (metrics['instant'] <= anchor['instant']+.05
            and metrics['dice_mean'] < anchor['dice']-.001
            and timing['shared']['all_ms'][0] < timing['two']['all_ms'][0])


def crop(n, targets, seed, i, view):
    if view not in (0, 1, 2) or len(targets) != 2 or len(set(targets)) != 2:
        raise ValueError('Expected a known view and two real targets')
    odd = range(1, min(15, min(targets))+1, 2)
    s = int(_rng(seed, 'jd-offset', i).choice(odd)) if view == 2 and odd else 0
    shifted = tuple(f-s for f in targets)
    real, pad = extent(n-s, shifted, True)
    return s, shifted, real, pad


class TrainViews(NaturalVideos):
    def __init__(self, manifest, augmentation, view, limit=None):
        super().__init__(manifest, 'train', 42, augmentation, limit)
        self.view = view
        self.windows = [crop(c['frames'], r[1], 42, i, view)
                        for i, (c, r) in enumerate(zip(self.cases, self.records))]

    def __getitem__(self, i):
        c = self.cases[i]
        s, targets, real, pad = self.windows[i]
        path = Path(c['path'])
        if path.stat().st_size != c['source_bytes'] or path.stat().st_mtime_ns != c['source_mtime_ns']:
            raise ValueError('Source changed')
        raw = read_echo_input(path, 'gray_repeat3')
        try:
            if len(raw) != c['frames'] or raw.shape[1:3] != (112, 112):
                raise ValueError('Wrong source')
            x = np.array(raw[s:s+real], copy=True)
        finally:
            _close(raw)
        masks = np.stack([_trace_mask(t) for t in sorted(c['traces'], key=lambda t:t['frame'])], -1)
        seed = int(_rng(42, 'jd-aug', i, self.view).integers(2**32))
        video, mask = _prepare_video(x, masks, self.aug if self.view else None, seed)
        return dict(video=pad_tail(video, pad), targets=targets, mask=mask.permute(2, 0, 1).contiguous(),
                    source_start=s, patient=c['patient'], nframes=c['frames']-s, pad=pad)


def schedule(n, views, epoch):
    # Each case has its own starting phase; never resample its phase on resume.
    phases = torch.randint(views, (n,), generator=torch.Generator().manual_seed(42))
    order = torch.randperm(n, generator=torch.Generator().manual_seed(42+epoch))
    return torch.stack((order, (phases[order]+epoch-1) % views), dim=1)


class TokenReader(torch.nn.Module):
    """Use S1's packed natural stream but stop immediately before the decoder."""
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def head(self, tokens, grid_size):
        if tokens.shape[1:] != (196, 384) or grid_size != 14:
            raise ValueError('Unexpected token grid')
        return tokens

    @torch.no_grad()
    def forward(self, samples):
        return decode(self, samples).reshape(len(samples), 2, 196, 384)


def signature(net):
    h = hashlib.sha256()
    modules = [('shared', net.backbone), ('ef', net.ef)]
    if hasattr(net, 'pair_detail'):
        modules.append(('detail', net.pair_detail))
    for prefix, part in modules:
        for k, v in part.state_dict().items():
            h.update((prefix+k).encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def dice_loss(pred, target):
    # Both real targets are present, so the per-frame mean equals the per-patient mean.
    p = pred.float().softmax(1)
    y = F.one_hot(target.long(), 2).permute(0, 3, 1, 2).float()
    score = (2*(p*y).sum((2, 3))+1e-5)/(p.sum((2, 3))+y.sum((2, 3))+1e-5)
    return (1-score).mean()


def fetch(cache, indices, device):
    i, j = indices.to(cache[0].device).T
    return [a[i, j].flatten(0, 1).to(device) for a in cache]


def decode_cached(dec, tokens):
    # U3 appends the signed 8x8 foreground correction to each frozen patch.
    if tokens.shape[-1] != 448:
        return dec(tokens, 14)
    z = dec(tokens[..., :384], 14)
    delta = tokens[..., 384:].reshape(-1,14,14,8,8).transpose(2,3).reshape(-1,112,112)
    return torch.stack((z[:,0], z[:,1]+delta), 1)


def update(dec, opt, cache, ix, micro, *, objective=dice_loss):
    dec.train()
    opt.zero_grad(set_to_none=True)
    device = next(dec.parameters()).device
    total = torch.zeros((), device=device)
    for sub in ix.split(micro):
        tokens, mask = fetch(cache, sub, device)
        loss = objective(decode_cached(dec, tokens), mask)*(len(sub)/len(ix))
        loss.backward()
        total += loss.detach()
    grad = torch.nn.utils.clip_grad_norm_(dec.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return total, grad


@torch.no_grad()
def validate(dec, cache):
    dec.eval()
    values = []
    for x, y in zip(cache[0].split(32), cache[1].split(32)):
        device = next(dec.parameters()).device
        pred = decode_cached(dec, x.flatten(0, 2).to(device)).argmax(1).bool()
        label = y.flatten(0, 2).to(device).bool()
        tp = (pred & label).sum((1, 2))
        den = pred.sum((1, 2))+label.sum((1, 2))
        values.append(torch.stack((tp, den)))
    tp, den = torch.cat(values, 1).double()
    return dict(dice=float(torch.where(den>0, 2*tp/den, 1.).mean()),
                global_dice=float(2*tp.sum()/den.sum()))
