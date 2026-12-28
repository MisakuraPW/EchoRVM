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
    if hasattr(head,'field') and not head.training:
        return flat_sinusoid(64,64).to(head.project.content.weight)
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
        if self.h is not None and hasattr(self.head,'rho_logit'):
            return Summary(self.h.mean,self.h.mass-torch.log1p(
                (self.count-1)*self.head.rho_logit.sigmoid()))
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
    def push(self,desc,*,state=None,regional=None):
        if (hasattr(self.head,'rquery') or hasattr(self.head,'chord')) and (
                state is None or self.mode!='projected' or self.balanced):
            raise ValueError('This head requires current state and projected full mass')
        individual = self.mode=='projected' and getattr(self.head,'individual_frames',False)
        if desc.ndim!=3 or desc.shape[1:]!=(16 if self.mode=='raw' or individual else 8,getattr(self.head,'desc_dim',384)):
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
                native = torch.cat((*self.d,latest),1)
                z = native if individual else native.repeat_interleave(2,dim=1)
                self.d.append(latest)
            if hasattr(self.head,'chord'):
                y,self.h,md = self.head.chord.read(self.head,z,self.pos,state,self.h)
                if regional is not None:
                    regional.append(md.detach().cpu())
                return y
            if hasattr(self.head,'rquery'):
                y,self.h = self.head.rquery.read(self.head,z,self.pos,state,self.h)
                return y
            if getattr(self.head,'qef',False):
                from .ar_qef import evidence,median
                self.h,_,_ = evidence(self.head,z,self.pos,self.h)
                return median(self.h)
            if hasattr(self.head,'balance'):
                x,a = self.head.balance.moments(self.head,z,self.pos)
            else:
                x = self.head.norm(z+self.pos)
                a = self.head.score(x)
            def pool(n):
                return Summary((x[:,:n]*a[:,:n].softmax(1)).sum(1),a[:,:n].logsumexp(1))
            recent,history = pool(64),self.history()
            if hasattr(self.head,'revision') and history is not None:
                from .ar_je import revised_mass
                if self.mode!='projected' or self.balanced:
                    raise ValueError('JR projected history required')
                history = Summary(history.mean,revised_mass(self.head,z,self.pos[:,:16],
                                  history.mean,history.mass,self.count))
            if hasattr(self.head,'record_mass'):
                self.head.record_mass(self.count,recent,history)
            out = merge(recent,history)
            self.retire(pool(16))
        if out is not None and hasattr(self.head,'balance'):
            return self.head.balance.predict(self.head,out.mean)
        if out is not None and hasattr(self.head,'regress_moments'):
            if self.mode!='projected':
                raise ValueError('JQ requires the projected FIFO')
            return self.head.regress_moments(out.mean,native)
        return None if out is None else self.head.regress(out.mean).squeeze(-1)*100


def full_video(predictions,target,lengths,bootstrap,names=('JOD','JE')):
    """Patient-equal summaries; never flatten all available reads across patients."""
    import numpy as np
    lengths = np.asarray(lengths)
    target = np.asarray(target)
    counts = lengths//16-3
    if len(counts)!=len(target) or not len(target) or counts.min()<1:
        raise ValueError('No mature EF')
    features = {}
    for k in names:
        y = np.asarray(predictions[k],dtype=float)
        valid = np.arange(y.shape[1])[None,:]<counts[:,None]
        if y.shape[1]<counts.max() or not np.array_equal(np.isfinite(y),valid):
            raise ValueError('Unmatched mature outputs')
        err = y-target[:,None]
        features[k] = dict(first=err[:,0],last_real=err[np.arange(len(y)),counts-1],
                           mean_all=np.nansum(err,1)/counts,instant=np.nanmean(abs(err),1))
    result = {}
    for name,keep in [('all',lengths>=64),('short',lengths<128),('long',lengths>=128)]:
        if not keep.any():
            continue
        item = dict(n=int(keep.sum()),reads=int(counts[keep].sum()),unused_physical_frames=int((lengths[keep]%16).sum()),
                    incomplete_tails=int(((lengths[keep]%16)!=0).sum()))
        contrasts = {}
        for k,row in features.items():
            item[k] = {}
            for metric,e in row.items():
                z = e[keep]
                if metric=='instant':
                    valid = predictions[k][keep]-target[keep,None]
                    item[k][metric] = dict(mae=float(z.mean()),bias=float(np.nanmean(valid,1).mean()),
                                           rmse=float(np.sqrt(np.nanmean(valid**2,1).mean())))
                else:
                    item[k][metric] = dict(mae=float(abs(z).mean()),bias=float(z.mean()),rmse=float(np.sqrt((z**2).mean())))
            contrasts[k+'_mean_all_minus_last'] = abs(row['mean_all'][keep])-abs(row['last_real'][keep])
        if len(names)==2:
            base,new = names
            for metric in features[new]:
                contrasts[new+'_minus_'+base+'_'+metric] = abs(features[new][metric][keep])-abs(features[base][metric][keep])
        diffs = np.column_stack(list(contrasts.values()))
        intervals = bootstrap(diffs,np.zeros_like(diffs))
        item['paired_mae_delta_lo_hi'] = {k:v[2:].tolist() for k,v in zip(contrasts,intervals)}
        result[name] = item
    return result
