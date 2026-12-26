"""Within-tubelet antisymmetric exits. The recurrent write is unchanged."""
import torch
from torch import nn


class PairDetail(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.patch = nn.Conv2d(1,width,8,stride=8,bias=False)
        self.gate = nn.Linear(384,width)
        self.ef = nn.Linear(width,384,bias=False)
        self.mask = nn.Linear(width,64,bias=False)
        nn.init.zeros_(self.ef.weight)
        nn.init.zeros_(self.mask.weight)

    def forward(self,x,z,base,remaining):
        # Image pairs follow the sampled origin, not absolute video parity.
        b = len(x)
        d = (x[:,1::2,0]-x[:,::2,0])*.5
        local = self.patch(d.reshape(-1,1,112,112)).flatten(2).transpose(1,2).reshape(b,8,196,-1)
        complete = torch.arange(2,17,2,device=x.device)[None]<=torch.as_tensor(remaining,device=x.device)[:,None]
        h = local*self.gate(z).sigmoid()*complete[:,:,None,None]
        change = self.ef(h.mean(2))
        desc = base+torch.stack((-change,change),2).flatten(1,2)
        return desc,h

    def adjustment(self,h):
        y = self.mask(h).reshape(-1,14,14,8,8)
        return y.transpose(2,3).reshape(-1,112,112)

    def dense(self,x,h,logits,refiner):
        d = self.adjustment(h)
        base = logits[:,1]-logits[:,0]
        m = torch.stack([base-d,base+d],1).flatten(0,1)
        return refiner(x[:,:,0].flatten(0,1),m)[0]
