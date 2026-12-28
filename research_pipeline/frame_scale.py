"""Frame-only segmentation exits. No recurrent or EF inputs are modified."""
import torch
from torch import nn
from torch.nn import functional as F
from .ar_jf import edge
from .ar_u4 import Warp


def block(cin,cout,stride=1):
    return nn.Sequential(nn.Conv2d(cin,cout,3,stride,padding=1,bias=False),
                         nn.GroupNorm(4,cout),nn.SiLU())


class Scale(nn.Module):
    def __init__(self,classes):
        super().__init__()
        self.start = nn.Sequential(nn.PixelUnshuffle(2),block(4*(classes+2),12))
        self.mid = block(12,20,2)
        self.low = nn.Sequential(block(20,32,2),block(32,32))
        self.up = block(52,20)
        self.finish = nn.Sequential(block(32,12),nn.Conv2d(12,4*classes,1),nn.PixelShuffle(2))
        nn.init.zeros_(self.finish[1].weight)
        nn.init.zeros_(self.finish[1].bias)

    def forward(self,gray,p):
        def join(x,y):
            return torch.cat([x,F.interpolate(y,size=x.shape[-2:],mode='bilinear',align_corners=False)],1)
        x = gray[:,None].float()
        high = x-F.avg_pool2d(x,7,1,3,count_include_pad=False)
        a = self.start(torch.cat([x,high,p],1))
        b = self.mid(a)
        return self.finish(join(a,self.up(join(b,self.low(b)))))


class EchoScale(Scale):
    lr = 3e-4
    loss = staticmethod(Warp.loss)

    def __init__(self):
        super().__init__(1)

    def forward(self,inputs,margin):
        p = margin[:,None].sigmoid()
        return margin.clamp(-3,3)+super().forward(inputs[:,0],p)[:,0],edge(p)[:,0]


class CamusScale(Scale):
    def __init__(self):
        super().__init__(4)

    def forward(self,gray,logits):
        # Do not clip before interpolation back to the native acquisition grid.
        return logits+super().forward(gray,logits.softmax(1))

    def loss(self,gray,logits,y):
        pred = self(gray,logits)
        p = pred.softmax(1)[:,1:]
        gt = F.one_hot(y.long(),4).movedim(-1,1)[:,1:].float()
        dice = (2*(gt*p).sum((2,3))+1e-5)/((gt+p).sum((2,3))+1e-5)
        w = edge(logits.softmax(1)).amax(1)
        ce = F.cross_entropy(pred,y.long(),reduction='none')
        return 1-dice.mean()+.1*((ce*w).sum((1,2))/w.sum((1,2)).clamp_min(1)).mean()
