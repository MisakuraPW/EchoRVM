"""History-relative temporal read from a single recurrent state."""
import torch
from torch import nn
import torch.nn.functional as F


def centered(x, valid):
    weight = valid.to(x)[...,None]
    x = x-x.mean(-1,keepdim=True)
    return (x-(x*weight).sum(1,keepdim=True)/weight.sum(1,keepdim=True).clamp_min(1))*weight


class Orbit(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(384),nn.Linear(384,16,bias=False))
        self.keys = nn.Sequential(nn.LayerNorm(384),nn.Linear(384,24*16,bias=False))
        self.out = nn.Linear(24,384,bias=False)
        nn.init.normal_(self.out.weight,std=.02)

    def forward(self,tokens,state,step,remaining=None):
        m = 8*min(step,3)
        if not m or state.shape!=(len(tokens),1,384):
            raise ValueError('Expected the previous single state and positive clip index')
        with torch.autocast(tokens.device.type,enabled=False):
            local = tokens.reshape(len(tokens),8,-1,384).float().mean(2)
            q = self.query(local)
            keys = self.keys(state.float()).reshape(len(tokens),24,16)[:,-m:]
            valid = torch.ones_like(q[...,0],dtype=torch.bool)
            if remaining is not None:
                valid = 2*torch.arange(8,device=q.device)<torch.as_tensor(remaining,device=q.device)[:,None]
            b = centered((q @ keys.transpose(1,2))/4,valid)
            return self.out(F.pad(b,(24-m,0))),b
