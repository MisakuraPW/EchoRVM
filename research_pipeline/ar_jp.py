"""JP: preserve the two true target masks' fractional area change, never a clinical EF label."""
from collections import defaultdict

import numpy as np
from torch.nn import functional as F

from .ar_jd import dice_loss


def penalty(area,truth):
    if area.shape != truth.shape or truth.ndim!=2 or truth.size(1)!=2:
        raise ValueError('Expected paired areas')
    v,idx = truth.float().sort(dim=1,descending=True)
    p = area.float().gather(1,idx)
    # Always order by the reference, including when the model has reversed the two frames.
    valid = (v[:,0]>v[:,1]) & (v[:,1]>0)
    gt = 1-v[:,1]/v[:,0].clamp_min(1)
    pred = 1-p[:,1]/p[:,0].clamp_min(32)
    return F.smooth_l1_loss(pred,gt,reduction='none',beta=.03)*valid


def loss(logits,target):
    if len(logits)!=len(target) or not len(target) or len(target)%2:
        raise ValueError('Missing paired annotations')
    area = logits.float().softmax(1)[:,1].sum((1,2)).view(-1,2)
    truth = target.sum((1,2)).view(-1,2)
    return dice_loss(logits,target)+.15*penalty(area,truth).mean()


def counts(mask):
    a = mask.sum((-1,-2))
    return dict(pairs=a.numel()//2,zero=int((a==0).any(-1).sum()),
                tie=int((a[...,0]==a[...,1]).sum()),both_zero=int((a==0).all(-1).sum()))


def patients(rows):
    data = defaultdict(list)
    for r in rows:
        data[r['case']].append(r)
    out = []
    for case,pair in sorted(data.items()):
        if len(pair)!=2 or pair[0]['f']==pair[1]['f'] or pair[0]['nframes']!=pair[1]['nframes']:
            raise ValueError('Expected two different source frames per patient')
        large,small = sorted(pair,key=lambda r:r['t'],reverse=True)
        row = dict(case=case,nframes=large['nframes'],large=large['t'],small=small['t'])
        row['valid'] = large['t']>small['t']>0
        for prefix in ('base','JP'):
            p,q = (r[prefix+'_p'] for r in (large,small))
            row[prefix+'_empty'] = int(p==0)+int(q==0)
            if row['valid']:
                for name,r,a in [('large',large,p),('small',small,q)]:
                    row[prefix+'_'+name+'_dice'] = r[prefix+'_dice']*100
                    row[prefix+'_'+name+'_bias_px'] = a-r['t']
                    row[prefix+'_'+name+'_mae_px'] = abs(a-r['t'])
                # Predeclare an empty hard denominator as one pixel, never remove failures.
                err = 100*(small['t']/large['t']-q/max(p,1))
                row[prefix+'_g_bias_pp'] = err
                row[prefix+'_g_mae_pp'] = abs(err)
                row[prefix+'_ge5'] = int(abs(err)>=5)
                row[prefix+'_reverse'] = int(q>p)
        out.append(row)
    return out


def summary(data,bootstrap):
    valid = [r for r in data if r['valid']]
    if not valid:
        raise ValueError('No eligible nonempty pairs')
    names = [k[5:] for k in valid[0] if k.startswith('base_') and k!='base_empty']
    def values(prefix):
        return np.array([[r[prefix+'_'+k] for k in names] for r in valid],dtype=float)
    rows = bootstrap(values('JP'),values('base'))
    def counts_for(prefix):
        return sum(r[prefix+'_empty'] for r in data)
    return dict(n=len(data),valid=len(valid),empty_gt=sum(r['small']==0 for r in data),
                tied_gt=sum(r['small']==r['large'] for r in data),
                empty_predictions=dict(base=counts_for('base'),JP=counts_for('JP')),
                metrics={k:dict(zip(('JP','base','delta','lo','hi'),v.tolist())) for k,v in zip(names,rows)})


def gates(g,d,j,fast):
    return dict(geometry=bool(g<=-.10 and d>=-.02),segmentation=bool(d>=.03 and g<=.05),
                shared=bool(j<=1 and fast))
