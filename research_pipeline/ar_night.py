"""Independent one-change JR branches. All constants fixed before overnight runs."""
import torch
from torch import nn
from torch.nn import functional as F

from . import ar_jo as jo
from .artifacts import digest

ARMS = ('JRev','JCarry','JShape','JRecover','JGuard','JRevCarry')


def attach(net,arm):
    if arm in ('JRev','JRevCarry'):
        net.ef.revision = nn.Parameter(next(net.parameters()).new_tensor([-4.,0.,0.]))
    if arm in ('JCarry','JRevCarry'):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            net.carry = nn.Sequential(nn.LayerNorm(384),nn.Linear(384,48)).to(next(net.parameters()).device)


class Recover(jo.Origins):
    def __getitem__(self,index):
        s = super().__getitem__(index)
        key = int(digest([42,'recover',self.base.epoch.value,s['patient']])[:16],16)
        slots = min(3,s['nframes']//16)
        # Require at least one subsequent real segment for recovery.
        slots = min(slots,s['nframes']//16-1)
        s['blurred'] = -1
        if slots>0 and key%3==0:
            s['blurred'] = key//3%slots
            start = 16*s['blurred']
            x = s['video'][start:start+16]
            y = F.avg_pool2d(x,5,stride=1,padding=2,count_include_pad=False)
            s['video'] = s['video'].clone()
            s['video'][start:start+16] = .8*y+.2*x.mean((-1,-2),keepdim=True)
        return s


class Carry:
    def __init__(self,head):
        self.head,self.rows = head,{}

    def __call__(self,state,start,live):
        # Emit all 48 slots from the current updated state, without label inputs.
        scores = self.head(state[:,0]).float()
        for row,i in enumerate(live):
            self.rows[i,start] = scores[row]

    def loss(self,samples):
        errors = []
        for i,s in enumerate(samples):
            if not s['targets']:
                continue
            a,b = s['targets']
            start = b//16*16
            if not start-32<=a<start or not b<s['nframes']:
                continue
            area = s['mask'].float().sum((-1,-2))
            if not (area>0).all():
                continue
            scores = self.rows[i,start]
            pred = scores[b-start+32]-scores[a-start+32]
            errors.append(pred-(area[1]/area[0]).log().to(pred))
        if not errors:
            return None,0
        x = torch.stack(errors)
        return F.smooth_l1_loss(x,torch.zeros_like(x),beta=.1),len(errors)


def shape(logits,samples):
    target = torch.stack([s['mask'] for s in samples if s['targets']]).float().to(logits.device).sum((-1,-2))
    pred = logits.float().softmax(1)[:,1].sum((-1,-2)).view(-1,2)
    ok = (target>0).all(1)
    diff = pred.clamp_min(1.).log()-target.clamp_min(1.).log()
    def penalty(x):
        return F.smooth_l1_loss(x,torch.zeros_like(x),beta=.1,reduction='none')
    return ((penalty(diff).mean(1)+penalty(diff[:,1]-diff[:,0]))*ok).mean()


def guard(pred,samples):
    errors = []
    for y,s in zip(pred,samples):
        if s['ef'] is not None:
            err = (y-s['ef']).abs()
            excess = F.softplus(err.mean()-5)
            worse = (err[1:]-err[0].detach()).relu().mean() if len(err)>1 else err.new_zeros(())
            errors.append(.2*(excess+worse))
    return torch.stack(errors).mean()


def auxiliary(arm,observer,samples,pred,logits,den):
    n,e,s = den
    seg = sum(bool(r['targets']) for r in samples)
    ef = sum(r['ef'] is not None for r in samples)
    scale = n/len(samples)
    if observer is not None and seg:
        loss,count = observer.loss(samples)
        if count:
            return .15*loss*count/s*scale,count
    if arm=='JShape' and seg:
        return .15*shape(logits,samples)*seg/s*scale,seg
    if arm=='JGuard' and ef:
        return .5/4*guard(pred,samples)*ef/e*scale,ef
    return None,0
