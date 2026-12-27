"""Attention-weighted content/polarity covariance, with no endpoint inputs."""
import torch
from torch import nn
import torch.nn.functional as F

VERSION = 'CBalance.polarity.v1'


class Balance(nn.Module):
    def __init__(self):
        super().__init__()
        self.polarity = nn.Linear(64,1)
        self.delta = nn.Linear(64,64,bias=False)
        nn.init.zeros_(self.polarity.weight)
        nn.init.zeros_(self.polarity.bias)

    def moments(self,head,z,pos):
        x = head.norm(z+pos)
        v = F.layer_norm(z,(64,))
        p = self.polarity(v).sigmoid()
        return torch.cat((x,v,p*v,p),-1),head.score(x)

    def terms(self,head,mean):
        x,v,pv,p = mean.split((64,64,64,1),-1)
        p = p.clamp(0,1)
        contrast = (pv-p*v)/(p*(1-p)+.01).sqrt()
        return head.regress[0](x),self.delta(contrast)

    def predict(self,head,mean):
        base,delta = self.terms(head,mean)
        return head.regress[2](head.regress[1](base+delta)).squeeze(-1)*100


def install(head):
    with torch.random.fork_rng(devices=[]):
        head.balance = Balance()


def endpoints(head,desc):
    with torch.autocast(desc.device.type,enabled=False):
        z = head.project(desc.float())
        return head.balance.polarity(F.layer_norm(z,(64,))).squeeze(-1)


def anchor(logits,area,distinct):
    with torch.autocast(logits.device.type,enabled=False):
        use = distinct & (area[:,0]!=area[:,1])
        large = area>area.flip(1)
        loss = F.binary_cross_entropy_with_logits(logits.float(),.1+.8*large.float(),reduction='none')
        return loss.mean(1)*use


def training(head,samples,planes,stats=None):
    ids = [i for i,s in enumerate(samples) if len(s['targets'])==2
           and s['targets'][0]//2!=s['targets'][1]//2]
    if not ids:
        return None
    x = torch.stack([torch.stack([planes[i,0],planes[i,1]]) for i in ids])
    logits = endpoints(head,x)
    area = torch.stack([samples[i]['mask'].sum((-1,-2)) for i in ids]).to(x.device)
    distinct = area[:,0]!=area[:,1]
    if stats is not None:
        p = logits.detach().sigmoid()
        stats.update(pairs=int(distinct.sum()),large=float(p[area>area.flip(1)].mean()),
                     small=float(p[area<area.flip(1)].mean()))
    return anchor(logits,area,distinct).sum()/len(samples)
