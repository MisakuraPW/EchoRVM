"""Four ordered trace groups as TRAIN targets for a C/H by current-S readout."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from utils.final_temporal_data import _trace_mask
from .ar_jc import Summary,merge

VERSION = 'RChord.regional.v1'


def target(traces):
    if len(traces)!=2 or traces[0]['frame']==traces[1]['frame']:
        return None
    if any(len(t['points'])!=21 for t in traces):
        return None
    p = np.asarray([t['points'] for t in traces],dtype=np.float64)
    length = np.linalg.norm(p[:,:,:2]-p[:,:,2:],axis=-1)
    if not np.isfinite(length).all() or length.min()<=0:
        return None
    area = np.array([_trace_mask(t).sum() for t in traces])
    if not area.min() or area[0]==area[1]:
        return None
    v = length[:,:1]*(length[:,1:].reshape(2,4,5)**2).sum(-1)
    big,small = v[area.argmax()],v[area.argmin()]
    f = 1-small/big
    return np.stack((big/big.sum(),f-f.mean()))


def calibrate(seg,ef):
    ids = {c['patient'] for c in ef['train']}
    pairs = {c['patient']:y for c in seg['train']
             if c['patient'] in ids and (y:=target(c['traces'])) is not None}
    if len(ids)!=7427 or len(pairs)!=7360:
        raise ValueError('Expected 7360 valid TRAIN pairs of 7427 EF patients')
    all_y = np.stack(list(pairs.values()))
    stats = np.stack([all_y.mean(0),all_y.std(0)])
    if not np.isfinite(stats).all() or stats[1].min()<=0:
        raise ValueError('Invalid regional statistics')
    return pairs,stats


class Chord(nn.Module):
    def __init__(self,stats):
        super().__init__()
        self.register_buffer('stats',torch.as_tensor(stats,dtype=torch.float32))
        self.shape = nn.Linear(64,4)
        self.delta = nn.Linear(384,4)
        for p in self.parameters():
            nn.init.zeros_(p)

    def read(self,head,z,pos,state,old):
        x = head.norm(z+pos)
        a = head.score(x)
        def group(n):
            w = a[:,:n]
            return Summary((w.softmax(1)*x[:,:n]).sum(1),w.logsumexp(1))
        values = merge(old,group(64)).mean
        h = head.regress[1](head.regress[0](values))
        b = head.regress[2](h).flatten()
        m = (self.stats[0,0].log()+self.shape(F.layer_norm(h,(64,)))).softmax(-1)
        d = self.delta(F.layer_norm(state.float().reshape(len(h),384),(384,)))
        d = .1*(d-d.mean(-1,keepdim=True))
        return 100*(b+(m*d).sum(-1)),merge(old,group(16)),torch.stack([m,d],1)


def install(head,stats=None):
    with torch.random.fork_rng(devices=[]):
        head.chord = Chord(torch.ones(2,2,4) if stats is None else stats)


def auxiliary(head,reader,samples,pairs,diagnostics=None):
    ids,values,truth = [],[],[]
    for end,rows,pred in reader.regions:
        for j,i in enumerate(rows):
            r = samples[i]
            if r['patient'] in pairs and len(r['targets'])==2 and max(r['targets'])<end:
                ids.append(i)
                values.append(pred[j])
                truth.append(pairs[r['patient']])
    if not values:
        return None
    v = torch.stack(values)
    y = v.new_tensor(np.stack(truth))
    mu,sd = head.chord.stats
    if diagnostics is not None:
        m,d = v.unbind(1)
        diagnostics.update(patients=len(set(ids)),reads=len(ids),
            mae_md=(v-y).abs().mean((0,2)).tolist(),mean_baseline=(mu-y).abs().mean((0,2)).tolist(),
            term_std_pp=float(100*(m*d).sum(1).std(unbiased=False)),
            interaction_std_pp=float(100*((m-mu[0])*d).sum(1).std(unbiased=False)))
    loss = F.smooth_l1_loss((v-y)/sd,torch.zeros_like(v),reduction='none').mean(-1).sum(-1)
    per_read = v.new_tensor(1/np.bincount(ids)[ids])
    return (loss*per_read).sum()/len(samples)


def validation_receipt(predictions,data,stats):
    """Score already-complete validation predictions, never used to select a checkpoint."""
    rows = []
    cohort = 0
    for c,label in zip(data.cases,data.labels,strict=True):
        if c['frames']<128 or label is None:
            continue
        pred = predictions[c['patient']]
        cohort += 1
        ts = c['traces']
        if len(ts)==2 and max(t['frame'] for t in ts)<128:
            truth = target(ts)
            if truth is not None:
                rows.append((pred,truth))
    p,y = map(np.stack,zip(*rows))
    mu = stats[0].detach().cpu().numpy()
    def metric(x):
        return np.abs(x-y).mean((0,2)).tolist()
    def interaction(center):
        a,b = [100*((v[:,0]-center)*v[:,1]).sum(1) for v in (p,y)]
        return dict(pred_std=float(a.std()),truth_std=float(b.std()),mae=float(np.abs(a-b).mean()),
                    r=float(np.corrcoef(a,b)[0,1]) if min(a.std(),b.std())>0 else None)
    return dict(ef128=cohort,valid=len(p),mae_md=metric(p),train_mean_mae_md=metric(mu),
                term_pp=interaction(0),centered_pp=interaction(mu[0]))
