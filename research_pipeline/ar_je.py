"""JT/JE: mature EF readouts with bounded, single-count retired evidence."""
import math
from collections import deque
from typing import NamedTuple

import torch
from models.video_mae import flat_sinusoid


class History(NamedTuple):
    mean: torch.Tensor
    log_z: torch.Tensor
    count: int


def scores(head, desc):
    if desc.shape[1:] != (64,getattr(head,'desc_dim',384)) or hasattr(head,'relation'):
        raise ValueError('Expected the original four-slot C0')
    x = head.norm(head.project(desc)+flat_sinusoid(64,64).to(desc))
    return x,head.score(x)


def merge(x, a, old=None, *, balance=False):
    """Combine attention masses on one common scale, without exponentiating raw scores."""
    h = (x*a.softmax(1)).sum(1)
    log_z = a.logsumexp(1)
    if old is not None:
        log_old = old.log_z-math.log(old.count) if balance else old.log_z
        log_z = torch.logaddexp(log_z,log_old)
        h = torch.lerp(h,old.mean,(log_old-log_z).exp())
    return h,log_z


def revised_mass(head,z,slot,memory,log_z,count):
    """Compare four disjoint segments using the same oldest-slot positions as H."""
    if count<2:
        return log_z
    x = head.norm(z.reshape(-1,4,16,64)+slot.reshape(1,1,16,64))
    u = (x*head.score(x).softmax(2)).sum(2)
    avg = u.mean(1)
    d = (avg-memory).square().mean(1,keepdim=True)
    v = (u-avg[:,None]).square().mean((1,2))[:,None]
    b,w,t = head.revision.unbind()
    rho = torch.sigmoid(b+w*d/(d+v+1e-6)+t*torch.log1p(d))
    return log_z-torch.log1p((count-1)*rho)


def read(head, desc, history, retain, *, shares=None):
    if not retain:
        return head(desc,0)*100,None
    if hasattr(head,'balance'):
        if retain!='all':
            raise ValueError('CBalance requires full retired mass')
        x,a = head.balance.moments(head,head.project(desc),flat_sinusoid(64,64).to(desc))
    else:
        x,a = scores(head,desc)
    # Apply redundancy only to the current vote, never to the retiring accumulator.
    vote = history
    learned = hasattr(head,'rho_logit')
    if hasattr(head,'revision') and history is not None:
        if learned or retain!='all':
            raise ValueError('JRev requires JR full mass')
        vote = history._replace(log_z=revised_mass(head,head.project(desc),flat_sinusoid(64,64).to(desc)[:,:16],
                                                   history.mean,history.log_z,history.count))
    if learned and history is not None:
        vote = history._replace(log_z=history.log_z-torch.log1p(
            (history.count-1)*head.rho_logit.sigmoid()))
    if shares is not None:
        # Before retirement: only the mass already outside this read's four slots.
        with torch.no_grad():
            if history is None:
                shares.append(a.new_zeros(len(a)))
            else:
                old = vote.log_z if learned or retain=='all' else history.log_z-math.log(history.count)
                shares.append(torch.sigmoid(old-a.logsumexp(1)).flatten())
    # True is JE (average old mass); 'all' is JA (each retired slot keeps its full mass).
    h,_ = merge(x,a,vote,balance=not learned and retain!='all')
    # Prepare the retiring slot for the NEXT read only. No overlapping window is summed twice.
    mean,mass = merge(x[:,:16],a[:,:16],history)
    pending = History(mean,mass,1 if history is None else history.count+1)
    if hasattr(head,'balance'):
        return head.balance.predict(head,h),pending
    if hasattr(head,'regress_moments'):
        return head.regress_moments(h,head.project(desc[:,::2])),pending
    return head.regress(h).squeeze(-1)*100,pending


class Online:
    """Create one instance per patient trajectory; the caller owns the encoder state."""
    def __init__(self,head,retain):
        self.head,self.retain = head,retain
        self.fifo = deque(maxlen=4)
        self.history = None

    def push(self,clip,*,shares=None):
        if clip.shape[1:]!=(16,384):
            raise ValueError('Not a real complete L16')
        self.fifo.append(clip)
        if len(self.fifo)<4:
            return None
        y,self.history = read(self.head,torch.cat(tuple(self.fifo),1),self.history,self.retain,shares=shares)
        return y


def packed(head, tokens, lengths, retain):
    """Only activate true reads, returning one real trajectory per input case."""
    if len(lengths)!=len(tokens) or min(lengths)<4 or max(lengths)>tokens.size(1):
        raise ValueError('Missing or invalid clip count')
    order = sorted(range(len(tokens)),key=lambda i:-lengths[i])
    data = tokens[order]
    outputs = []
    history = None
    for end in range(4,max(lengths)+1):
        n = sum(t>=end for t in lengths)
        if history is not None:
            history = History(history.mean[:n],history.log_z[:n],history.count)
        y,history = read(head,data[:n,end-4:end].flatten(1,2),history,retain)
        outputs.append(y)
    return outputs,order


def patient_loss(head,tokens,lengths,targets,retain):
    rows,order = packed(head,tokens,lengths,retain)
    y = targets[order]
    counts = y.new_tensor([lengths[i]-3 for i in order])
    return sum(((p-y[:len(p)]).abs()/counts[:len(p)]).sum() for p in rows)/len(order)


def useful(stats, arm, fast):
    def diff(group,metric):
        return stats[group][metric][arm]-stats[group][metric]['parent']
    return bool(fast and diff('all','M')<=-.03 and diff('all','mae64')<=.05
                and diff('all','mean5')<=.05 and diff('under50','M')<=.10
                and diff('50plus','M')<=.05)


def strong(stats,longer):
    if not longer:
        return False
    return all(stats['all']['M']['JE']<=stats['all']['M'][other]-.03
               and stats['all']['mae128']['JE']<stats['all']['mae128'][other]
               and longer['all']['late']['JE']<longer['all']['late'][other]
               for other in ('JT','cumulative'))
