"""Fixed-head inference only: exactly schedule C0 sufficient statistics by future slot."""
from collections import deque
import math
from typing import NamedTuple

import torch
from models.video_mae import flat_sinusoid
from utils.final_temporal_streaming import _storage_bytes


class Summary(NamedTuple):
    mean: torch.Tensor
    mass: torch.Tensor  # logarithm of the attention partition function


def summarize(head,x):
    score = head.score(x)
    return Summary((x*score.softmax(-2)).sum(-2),score.logsumexp(-2))


def merge(one,two):
    if one is None:
        return two
    if two is None:
        return one
    # Center first: subtracting a rounded logaddexp at large common offsets
    # would otherwise perturb the relative weights of equally strong groups.
    mass = torch.logaddexp(one.mass,two.mass)
    mean = torch.lerp(one.mean,two.mean,torch.sigmoid(two.mass-one.mass))
    return Summary(mean,mass)


def positions(head):
    if head.training or hasattr(head,'relation') or head.project.weight.shape!=(64,384):
        raise ValueError('Only frozen, independent per-row C0 scores are supported')
    return flat_sinusoid(64,64).to(head.project.weight)


class Stream:
    def __init__(self,head,mode,pos,*,balanced=True):
        if mode not in ('raw','projected','folded') or head.training or hasattr(head,'relation'):
            raise ValueError('Invalid deployment mode')
        self.head,self.mode,self.pos,self.balanced = head,mode,pos,balanced
        self.reset()

    def reset(self):
        self.d = deque(maxlen=4 if self.mode=='raw' else 3)
        self.h = self.u = self.v = None
        self.count = 0

    def storage(self,state):
        tensors = [state]
        for item in [self.h,self.u,self.v,*self.d]:
            if isinstance(item,Summary):
                tensors.extend(item)
            elif item is not None:
                tensors.append(item)
        return _storage_bytes(tensors)

    def history(self):
        if self.h is None or not self.balanced:
            return self.h
        return Summary(self.h.mean,self.h.mass-math.log(self.count))

    def retire(self,value):
        self.h = merge(self.h,value)
        self.count += 1

    def fold(self,z):
        b = len(z)
        x = self.head.norm(z.repeat_interleave(2,dim=1)[:,None]+self.pos.reshape(1,4,16,64))
        s = summarize(self.head,x.reshape(b,4,16,64))
        # Clone slots individually: neither a view nor contiguous() on B=1 guarantees ownership.
        c0,c1,c2,c3 = [Summary(s.mean[:,i].clone(),s.mass[:,i].clone()) for i in range(4)]
        out = None
        if len(self.d)==3:
            out = merge(self.history(),merge(self.d[0],merge(self.u,c3)))
            self.retire(self.d[0])
        self.d.append(c0)
        self.u,self.v = merge(self.v,c2),c1
        return out

    @torch.no_grad()
    def push(self,desc):
        if desc.ndim!=3 or desc.shape[1:]!=(16 if self.mode=='raw' else 8,384):
            raise ValueError('Expected one real L16 with repeat or native descriptors')
        if self.mode=='folded':
            out = self.fold(self.head.project(desc))
        else:
            if self.mode=='raw':
                self.d.append(desc)
                if len(self.d)<4:
                    return None
                z = self.head.project(torch.cat(tuple(self.d),1))
            else:
                latest = self.head.project(desc)
                if len(self.d)<3:
                    self.d.append(latest)
                    return None
                z = torch.cat((*self.d,latest),1).repeat_interleave(2,dim=1)
                self.d.append(latest)
            x = self.head.norm(z+self.pos)
            a = self.head.score(x)
            def pool(n):
                return Summary((x[:,:n]*a[:,:n].softmax(1)).sum(1),a[:,:n].logsumexp(1))
            out = merge(pool(64),self.history())
            self.retire(pool(16))
        return None if out is None else self.head.regress(out.mean).squeeze(-1)*100
