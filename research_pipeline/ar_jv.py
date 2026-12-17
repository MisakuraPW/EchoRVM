"""JV: centered redistribution of one A-R history message. No separate task state."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import ar_joint_stream as js
from .ar_je import read, History


def gate_stats(g):
    a = g.reshape(len(g),8,196)
    t,s = a.mean(2,keepdim=True),a.mean(1,keepdim=True)
    residual = a-t-s+a.mean((1,2),keepdim=True)
    return torch.stack((a.mean((1,2)),a.std((1,2),unbiased=False),(a-1).abs().amax((1,2)),
                        t.var((1,2),unbiased=False),s.var((1,2),unbiased=False),
                        residual.square().mean((1,2))),1)


class SpatialRead(nn.Module):
    def __init__(self,block):
        super().__init__()
        self.block = block
        self.z = nn.Parameter(torch.zeros(384,device=next(block.parameters()).device))
        self.monitor = None

    def weights(self,x,u):
        with torch.autocast(x.device.type,enabled=False):
            q = F.layer_norm(x.float(),(384,))
            h = F.layer_norm(u[:,:1].float(),(384,))
            r = ((q*(h*self.z)).sum(-1,keepdim=True)/math.sqrt(384)).tanh()
            return 1+.5*(r-r.mean(1,keepdim=True))

    def forward(self,x,context):
        if context.shape!=(len(x),1,384):
            raise ValueError('Requires one A-R key per case')
        b = self.block
        u = b.cross(b.norm_q(x),b.norm_ctx(context))
        g = self.weights(x,u)
        if self.monitor is not None:
            with torch.no_grad():
                self.monitor.append(gate_stats(g).cpu())
        x = x+b.drop_path(u*g.to(u))
        x = x+b.drop_path(b.mlp(b.norm_mlp(x)))
        return x+b.drop_path(b.self_attn(b.norm_self(x)))


class RetiredReader:
    """Track the actual EF subset, not packed row numbers (tails and missing labels)."""
    def __init__(self):
        self.history = None
        self.index = {}

    def __call__(self,head,desc,ids):
        old = self.history
        if old is not None:
            ix = [self.index[i] for i in ids]
            old = History(old.mean[ix],old.log_z[ix],old.count)
        with torch.autocast(desc.device.type,enabled=False):
            pred,self.history = read(head,desc.float(),old,True)
        self.index = {i:k for k,i in enumerate(ids)}
        return pred


def stream(net,samples,**kwargs):
    return js.forward(net,samples,ef_reader=RetiredReader(),**kwargs)


def accumulate(net,batch,micro):
    n = len(batch)
    den = n,sum(s['ef'] is not None for s in batch),sum(bool(s['targets']) for s in batch)
    total = next(net.parameters()).new_zeros(())
    for i in range(0,n,micro):
        sub = batch[i:i+micro]
        replay = sum(len(s['video']) for s in sub)>640
        with torch.autocast(total.device.type,dtype=torch.bfloat16,enabled=total.is_cuda):
            pieces = js.parts(sub,*stream(net,sub,recompute=replay))
            loss = js.scaled(sub,pieces,den)*(len(sub)/n)
        if loss.requires_grad:
            loss.backward()
        total += loss.detach()
    return total


def criterion(stats,ref):
    return max((stats['instant']-ref['instant'])/.03,
               (ref['dice_mean']-stats['dice_mean'])*100/.03)


def decision(stats,ref,groups,times):
    m = ref['instant']-stats['instant']
    d = 100*(stats['dice_mean']-ref['dice_mean'])
    def delta(group,metric):
        pair = groups[group][metric]
        return pair['JV']-pair['JE']
    tests = dict(gain=(m>=.03 and d>=-.02) or (d>=.03 and m>=-.02),
                 shared=stats['joint_score']<=1,first=delta('all','mae64')<=.05,
                 lower=delta('under50','M')<=.10,higher=delta('50plus','M')<=.05,
                 overhead=times['JV']<=1.1*times['JE'],faster=times['JV']<times['dual'])
    return dict(dice_gain_pp=d,instant_gain_pp=m,checks={k:bool(v) for k,v in tests.items()},
                candidate=all(tests.values()))
