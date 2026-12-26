"""Local bounded resampling of P3 margins, without changing shared features."""
import torch
from torch import nn
from torch.nn import functional as F
from .ar_jf import edge


class Warp(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(5,8,3,padding=1),nn.SiLU(),
                                    nn.Conv2d(8,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,2,1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        axis = torch.arange(112,dtype=torch.float32)*2/111-1
        y,x = torch.meshgrid(axis,axis,indexing='ij')
        self.register_buffer('grid',torch.stack((x,y),-1)[None],persistent=False)

    def displacement(self,inputs):
        x,d,m = inputs.split(1,1)
        p = m.sigmoid()
        u = edge(p)
        high = x-F.avg_pool2d(x,7,1,3,count_include_pad=False)
        offset = 2*u*self.layers(torch.cat((x,high,d,p,u),1)).tanh()
        return offset.permute(0,2,3,1),u[:,0]

    def forward(self,inputs,margin):
        delta,u = self.displacement(inputs)
        def sample(grid):
            return F.grid_sample(margin[:,None],grid,padding_mode='border',align_corners=True)[:,0]
        # Subtract the interpolated identity before adding back the exact input.
        grid = self.grid.expand(len(inputs),-1,-1,-1)
        return margin+(sample(grid+delta*(2/111))-sample(grid)),u

    @staticmethod
    def loss(pred,u,y):
        p = pred.sigmoid()
        y = y.float()
        dice = (2*(p*y).sum((1,2))+1e-5)/((p+y).sum((1,2))+1e-5)
        bce = F.binary_cross_entropy_with_logits(pred,y,reduction='none')
        return (1-dice+.1*(bce*u).sum((1,2))/u.sum((1,2)).clamp_min(1)).mean()


class Refined(nn.Module):
    def __init__(self,base,warp):
        super().__init__()
        self.base,self.warp = base,warp

    def dense(self,x,logits):
        gray = x[:,:,0].reshape(-1,2,112,112)
        d = .5*(gray-gray.flip(1))
        m = (logits[:,1]-logits[:,0]).repeat_interleave(2,0)
        inputs = torch.stack([gray.flatten(0,1),d.flatten(0,1),m],1)
        return self.warp(inputs,self.base.dense(x,logits))[0]


@torch.no_grad()
def prepare(cache,base):
    x,m,y = cache
    inputs = torch.cat((x,m.unsqueeze(3)),3)
    for image,margin in zip(inputs.flatten(0,2).split(96),m.flatten(0,2).split(96),strict=True):
        margin.copy_(base(image[:,0],image[:,2])[0])
    return inputs,m,y
