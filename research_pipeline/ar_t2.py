"""Two binary foreground margins per native tubelet, with fixed center."""
import torch
from torch import nn
from torch.nn import functional as F

FORMAT = 'ar-t2-interleaved-even-odd-margins-v1'


def grid(z):
    return z.reshape(-1,14,14,8,8,2).permute(0,5,1,3,2,4).reshape(-1,2,112,112)


class TwoTimes(nn.Module):
    def __init__(self,head):
        super().__init__()
        if head.weight.shape!=(128,192) or head.bias is None:
            raise ValueError('Expected interleaved 8x8 binary logits')
        for name,src in (('center',head.weight),('bias',head.bias)):
            self.register_buffer(name,(src[1::2]-src[::2]).detach().clone())
        self.delta = nn.Linear(192,64).to(self.center)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def margins(self,z):
        center = F.linear(z,self.center,self.bias)
        d = self.delta(z)
        return grid(torch.stack([center-d,center+d],-1))

    def labeled(self,z,offset):
        return self.margins(z)[torch.arange(len(z),device=z.device),offset]

    @torch.no_grad()
    def fold(self):
        def join(m,d):
            return torch.stack([m-d,m+d],1).flatten(0,1)
        return dict(format=FORMAT,weight=join(self.center,self.delta.weight),bias=join(self.bias,self.delta.bias))


def folded(z,packed):
    if packed.get('format')!=FORMAT:
        raise ValueError('Do not interpret a two-class checkpoint as two timestamps')
    return grid(F.linear(z,packed['weight'],packed['bias']))


def mask_loss(margin,target):
    x = torch.stack([torch.zeros_like(margin),margin],1).softmax(1)
    y = torch.stack([~target,target],1).float()
    return (1-(2*(x*y).sum((2,3))+1e-5)/(x.sum((2,3))+y.sum((2,3))+1e-5)).mean(1)


def choose(js,valid,timing):
    faster = timing['shared']['all_ms'][0]<timing['two']['all_ms'][0]
    return 'JS1' if js<=1 and valid and faster else 'S0'


def accepted(stats):
    return bool(stats['all']['delta_pp']>=.03 and stats['all']['global_delta_pp']>=-.03
                and min(stats[k]['delta_pp'] for k in ('ED','ES','offset0','offset1'))>=-.10)
