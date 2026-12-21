"""Frozen native LV probabilities condition EF descriptors before JR's full-mass FIFO."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from . import ar_jm, ar_t1

ARMS = ('EInside', 'EContour')


def attach(source, name):
    if name not in ARMS:
        raise ValueError(name)
    head = copy.deepcopy(source)
    head.full_mass = True
    head.guidance = name
    head.register_parameter('channel_gate', nn.Parameter(head.project.weight.new_zeros(384)))
    return head


def grids(logits, names=ARMS):
    if logits.ndim != 4 or logits.shape[1:] != (2,112,112):
        raise ValueError('Expected original, pre-JF binary logits')
    q = F.avg_pool2d(logits.softmax(1)[:,1:2], 8, 8)
    result = {}
    if 'EInside' in names:
        result['EInside'] = q.flatten(1)
    if 'EContour' in names:
        result['EContour'] = (F.max_pool2d(q,3,1,1)+F.max_pool2d(-q,3,1,1)).flatten(1)
    return result


def pool(z, logits, names=ARMS):
    if z.ndim != 4 or z.shape[1:] != (8,196,384) or len(logits) != 8*len(z):
        raise ValueError('Expected eight 14x14 grids per real L16')
    g = z.mean(2)
    if not names:
        return g, {}
    weights = grids(logits, names)
    w = torch.stack([weights[k] for k in names], dim=1)
    # Flat weights (including empty maps) have exactly zero contrast.
    d = torch.bmm(w, (z-g.unsqueeze(2)).flatten(0,1))/(1+w.sum(2,keepdim=True))
    d = torch.where(w.amax(2,keepdim=True)==w.amin(2,keepdim=True), 0., d)
    return g, {k:d[:,i].reshape_as(g) for i,k in enumerate(names)}


def guided(head, g, d):
    return g + head.channel_gate.tanh()*d


def cached(head, parts):
    """Only expand the eight native tubelets after applying the gate."""
    g = parts[...,0,:]
    d = parts[...,1+ARMS.index(head.guidance),:]
    return guided(head,g,d).repeat_interleave(2,dim=-2)


@torch.no_grad()
def encode_heads(stream, x, heads):
    if stream.closed or x.shape[1:] != (16,3,112,112) or x.dtype != torch.float32:
        raise ValueError('Expected an open FP32 L16 stream')
    if stream.state is not None and len(stream.state) != len(x):
        raise ValueError('Reset before changing batch membership')
    model = stream.model
    out = model.backbone.stream_clip(x, stream.state)
    stream.state = out['final_state']
    stream.steps += 1
    z = out['features']
    logits = model.seg(z.flatten(0,1),14)
    masks = model.refiner.dense(x,logits).reshape(len(x),16,112,112)>0
    g, residual = pool(z, logits, tuple(heads))
    return masks, dict(JR=g, **{k:guided(head,g,residual[k]) for k,head in heads.items()})


class Live(ar_jm.Live):
    """Single-head deployment; no retained masks, probabilities or spatial tokens."""
    def encode(self, x):
        head = self.model.ef
        masks, descriptors = encode_heads(self,x,{head.guidance:head})
        return masks, descriptors[head.guidance]


def decision(full, groups, arms, timing):
    result = ar_t1.decide(full, groups, arms)
    for name, row in result['arms'].items():
        ratio = timing[name]['all_ms'][0]/timing['JR']['all_ms'][0]
        row.update(overhead=ratio-1, candidate=row['candidate'] and ratio <= 1.15)
    candidates = [k for k in arms if result['arms'][k]['candidate']]
    result['selected'] = min(candidates, key=lambda k:result['arms'][k]['delta']['instant'], default=None)
    return result
