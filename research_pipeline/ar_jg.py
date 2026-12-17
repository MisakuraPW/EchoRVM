"""Causal soft-area readout for an already shared A-R model."""
from collections import deque
import time

import torch
from torch import nn

from models.video_mae import flat_sinusoid


def amplitude(area):
    if area.shape[-1] != 32:
        raise ValueError('Exactly four sets of eight native planes required')
    hi = area.topk(4, dim=-1).values.mean(-1)
    lo = area.topk(4, dim=-1, largest=False).values.mean(-1)
    return (hi-lo)/hi.clamp_min(1e-6)


def pool(head, desc):
    if hasattr(head, 'relation') or desc.shape[1] != 64:
        raise ValueError('Expected C0 with four segments')
    x = head.project(desc)
    x = head.norm(x+flat_sinusoid(64, 64).to(x))
    return (x*head.score(x).softmax(1)).sum(1)


def patient_mean(x, valid):
    return (x*valid).sum(1)/valid.sum(1)


class Readout(nn.Module):
    def __init__(self, train_g, valid):
        super().__init__()
        if not valid.any(1).all() or not torch.isfinite(train_g).all():
            raise ValueError('Invalid training cache')
        mu = patient_mean(train_g, valid).mean()
        sigma = patient_mean((train_g-mu).square(), valid).mean().sqrt()
        self.register_buffer('mu', mu.detach().clone())
        self.register_buffer('sigma', sigma.clamp_min(1e-6).detach().clone())
        self.v = nn.Parameter(train_g.new_zeros(64))

    def forward(self, regress, h, g):
        z = (g-self.mu)/self.sigma
        return regress(h+z[..., None]*self.v).squeeze(-1)*100


@torch.no_grad()
def stream(net, video, *, route=None, times=None, masks=None):
    """No labels, padding or event locations. Cache only recent descriptors and native areas."""
    n = video.shape[1]
    if n < 64 or n % 16:
        raise ValueError('Whole real clips only')
    state = None
    fifo, areas = deque(maxlen=4), deque(maxlen=4)
    rows = []
    for start in range(0, n, 16):
        if times is not None:
            torch.cuda.synchronize()
            begin = time.perf_counter()
        step = net.backbone.stream_clip(video[:, start:start+16], state)
        state = step['final_state']
        fifo.append(step['frame_outputs'].mean(2))
        logits = net.seg(step['features'].flatten(0, 1), 14)
        del step
        if masks is not None or times is not None:
            out = logits.argmax(1).repeat_interleave(2, 0)
            if masks is not None:
                masks.append(out)
            del out
        # 'cache' extracts h,g; None measures the original C0 without area measurement.
        if route is not None:
            areas.append((logits[:, 1]-logits[:, 0]).sigmoid().mean((1,2)).reshape(len(video),8))
        del logits
        if len(fifo) == 4:
            desc = torch.cat(tuple(fifo), 1)
            if route is None:
                rows.append(net.ef(desc, 0)*100)
            else:
                h = pool(net.ef, desc)
                g = amplitude(torch.cat(tuple(areas), 1))
                if route == 'cache':
                    rows.append((h, g, net.ef(desc, 0)*100))
                else:
                    rows.append(route(net.ef.regress, h, g))
        if times is not None:
            torch.cuda.synchronize()
            times.append((time.perf_counter()-begin)*1000)
    if route == 'cache':
        return tuple(torch.stack(seq, 1) for seq in zip(*rows))
    return torch.stack(rows, 1)


def gate(groups):
    return bool(groups['all']['instant']['delta'] <= -.03 and
            groups['50plus']['instant']['delta'] <= .05 and
            groups['under50']['instant']['delta'] <= .10 and
            groups['all']['mean5']['delta'] <= .05)
