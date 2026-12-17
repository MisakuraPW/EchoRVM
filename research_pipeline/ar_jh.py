"""JH: add only the signed, view-local half difference to JF."""
import torch
from torch import nn
from torch.nn import functional as F
from .ar_jf import Refiner,edge


def paired_input(batch,image):
    # Local t after crop/augmentation. A true unpaired last frame sees a repeated copy.
    other = torch.stack([s['video'][t^1,0] for s in batch for t in s['targets']]).to(image)
    return torch.stack((image,(image-other)*.5),1)


class PairRefiner(Refiner):
    def __init__(self):
        super().__init__()
        old = self.layers[0]
        with torch.random.fork_rng(devices=[]):
            first = nn.Conv2d(4,8,3,padding=1)
        with torch.no_grad():
            first.weight[:,:3].copy_(old.weight)
            first.weight[:,3].zero_()
            first.bias.copy_(old.bias)
        self.layers[0] = first

    def forward(self,image,margin):
        if image.shape!=(len(margin),2,*margin.shape[1:]) or margin.ndim!=3:
            raise ValueError('Expected frame and signed detail')
        x,d = image.split(1,1)
        p = margin.sigmoid()[:,None]
        u = edge(p)
        local = x-F.avg_pool2d(x,7,1,3,count_include_pad=False)
        residual = self.layers(torch.cat([x,local,p,d],1))
        return margin.clamp(-2,2)+(u*residual)[:,0],u[:,0]

    def dense(self,x,logits):
        if x.shape[1:]!=(16,3,112,112) or logits.shape!=(len(x)*8,2,112,112):
            raise ValueError('Expected complete L16 and eight native planes')
        margin = (logits[:,1]-logits[:,0]).repeat_interleave(2,0)
        gray = x[:,:,0].reshape(-1,2,112,112)
        detail = .5*(gray-gray.flip(1))
        return self(torch.stack((gray.flatten(0,1),detail.flatten(0,1)),1),margin)[0]


def accept(stats,times):
    base,new,dual = [times[k]['all_ms'][0] for k in ('JM','JH','dual')]
    return bool(stats['all']['delta_pp']>=.02 and min(stats['all']['global_delta_pp'],
                stats['ED']['delta_pp'],stats['ES']['delta_pp'])>=-.02 and new<=1.05*base and new<dual)
