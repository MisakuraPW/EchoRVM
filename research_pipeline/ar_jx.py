"""JX: area/content covariance at the native tubelet frequency."""
from collections import deque
import time

import torch
from torch import nn

from models.video_mae import flat_sinusoid
from utils.final_temporal_streaming import _storage_bytes


def covariance(area,content):
    if area.shape!=content.shape[:-1] or content.shape[-2:]!=(32,64):
        raise ValueError('Expected 32 paired areas and projected descriptors')
    mu = area.mean(-1,keepdim=True)
    centered = content-content.mean(-2,keepdim=True)
    r = (((area-mu)/mu.clamp_min(1/112**2)).unsqueeze(-1)*centered).mean(-2)
    # An exactly constant stream must return the parent even with FP32 reduction noise.
    constant = (area==area[...,:1]).all(-1,keepdim=True) | (content==content[...,:1,:]).all(-2)
    return r.masked_fill(constant,0.)


def pool(head,desc,area):
    v = head.project(desc)
    x = head.norm(v+flat_sinusoid(64,64).to(v))
    h = (x*head.score(x).softmax(1)).sum(1)
    return h,covariance(area,v[:,::2])


class Readout(nn.Module):
    def __init__(self,r,valid):
        super().__init__()
        if (r.shape!=(*valid.shape,64) or not torch.isfinite(r).all() or not valid.any(1).all()):
            raise ValueError('Invalid real TRAIN reads')
        weight = valid/valid.sum(1,keepdim=True)
        rms = (weight[...,None]*r.square()).sum(1).mean(0).sqrt().clamp_min(1e-6)
        self.register_buffer('rms',rms.detach())
        self.gamma = nn.Parameter(torch.zeros_like(rms))

    @property
    def v(self):
        # Shared JG trainer uses this name for the sole vector parameter.
        return self.gamma

    def forward(self,regress,h,r):
        return regress(h+self.gamma*(r/self.rms)).squeeze(-1)*100


@torch.no_grad()
def stream(net,video,model=None,*,extract=False,timing=None,masks=None):
    if video.size(1)%16 or video.size(1)<64 or (extract and model is not None):
        raise ValueError('Real complete L16 only')
    fifo,areas = deque(maxlen=4),deque(maxlen=4)
    state = None
    result = []
    for clip in video.split(16,1):
        if timing is not None:
            torch.cuda.synchronize()
            start = time.perf_counter()
        out = net.backbone.stream_clip(clip,state)
        state = out['final_state']
        desc = out['frame_outputs'].mean(2)
        if extract and not torch.equal(desc[:,::2],desc[:,1::2]):
            raise ValueError('Expected repeat expansion')
        fifo.append(desc)
        logits = net.seg(out['features'].flatten(0,1),14)
        del out
        if masks is not None or timing is not None:
            hard = logits.argmax(1).reshape(len(video),8,112,112).repeat_interleave(2,dim=1)
            if masks is not None:
                masks.append(hard)
            del hard
        if extract or model is not None:
            areas.append(logits.float().softmax(1)[:,1].mean((1,2)).reshape(len(video),8))
        del logits
        if len(fifo)==4:
            d = torch.cat(tuple(fifo),1)
            if extract or model is not None:
                h,r = pool(net.ef,d,torch.cat(tuple(areas),1))
                y = (h,r,net.ef(d,0)*100) if extract else model(net.ef.regress,h,r)
                del h,r
            else:
                y = net.ef(d,0)*100
            if timing is None:
                result.append(y)
            del d,y
        if timing is not None:
            torch.cuda.synchronize()
            timing.append(((time.perf_counter()-start)*1000,_storage_bytes([state,*fifo,*areas])))
    if timing is None:
        if extract:
            return tuple(torch.stack(seq,1) for seq in zip(*result))
        return torch.stack(result,1)


def gate(groups,fast):
    def diff(group,k):
        r = groups[group][k]
        return r['JX']-r['parent']
    return bool(fast and diff('all','M')<=-.03 and diff('under50','M')<=-.10
                and diff('50plus','M')<=.05 and diff('all','mae64')<=.05 and diff('all','mean5')<=.05)
