"""R3: redistribute a fixed per-region write budget, with a training-only next-clip score."""
from contextlib import contextmanager
import torch
from torch import nn
from .regional_motion import Regional


class Weighted(Regional):
    def __init__(self,dim=384):
        super().__init__(dim)
        self.gate = nn.Sequential(nn.Linear(6,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.record = None

    @contextmanager
    def capture(self):
        if self.record is not None:
            raise RuntimeError('Nested field trace')
        rows = []
        self.record = rows.append
        try:
            yield rows
        finally:
            # Non-reentrant checkpoint replay must not duplicate training examples.
            self.record = None

    def inputs(self,field,phi,z):
        response,h = self.query(field,phi,z)
        def rms(a):
            return (a.square().mean(-1,keepdim=True)+1e-8).sqrt()
        motion = torch.diff(z,dim=2,prepend=z[:,:,:1])
        coord = phi[:,None,:,1:].expand(-1,4,-1,-1)
        return torch.cat((coord,rms(z),rms(motion),rms(response*(1+h)),h.log1p()*(field[:,:,:1,None]>0)),3)

    def weights(self,inputs,mask):
        score = self.gate(inputs).squeeze(-1).tanh()
        mean = (score*mask).sum(-1,keepdim=True)/mask.sum(-1,keepdim=True).clamp_min(1)
        return (1+.4*(score-mean))*mask

    def add(self,field,phi,z,w):
        weighted = phi.transpose(1,2)[:,None]*w[:,:,None,:]
        gram = (weighted@phi[:,None]).flatten(2).index_select(2,self.triangle)
        return field+torch.cat((gram,(weighted@z).flatten(2)),2)

    def write(self,encoded,keys,field,valid):
        phi,z = keys
        with torch.autocast(field.device.type,enabled=False):
            mask = valid.reshape(len(field),8,196).all(2)[:,None].float()
            features = self.inputs(field,phi,z)
            if self.record is not None:
                self.record(tuple(t.detach() for t in (field,phi,z,mask,features)))
            return self.add(field,phi,z,self.weights(features,mask)).reshape(-1,1,384)

    def scores(self,rows):
        # Longest first; the next active batch is a prefix of the previous one.
        batch = len(rows[0][0])
        with torch.autocast(rows[0][0].device.type,enabled=False):
            totals = rows[0][0].new_zeros((batch,5))
            for old,new in zip(rows,rows[1:]):
                _,q,target,valid,_ = new
                n = len(q)
                field,phi,z,mask,x = (v[:n] for v in old)
                ok = (valid.sum((1,2))>0)&(mask.sum((1,2))==8)
                w = self.weights(x,mask)
                def mse(weights):
                    state = self.add(field,phi,z,weights)
                    error,h = self.query(state,q,target)
                    sq = (error*(1+h)).square().mean((1,3))
                    return (sq*valid[:,0]).sum(1)/valid.sum((1,2)).clamp_min(1)
                learned = mse(w)
                uniform = mse(mask.expand_as(w)).detach()
                values = torch.stack([learned/(uniform+1e-5),learned,uniform,
                                      (w-1).square().mean((1,2)).sqrt().detach(),ok.float()],1)
                totals = totals+torch.nn.functional.pad(values*ok[:,None],(0,0,0,batch-n))
            return totals[:,:4]/totals[:,4:].clamp_min(1),totals[:,4]


def make(dim,device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        return Weighted(dim).to(device)
