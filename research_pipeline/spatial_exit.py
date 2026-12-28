"""Independent dense segmentation from local appearance and frozen semantic grids."""
import torch
from torch import nn
from torch.nn import functional as F
from .frame_scale import block


def registered(tokens,small,large):
    y,x,h,w = small
    i,j,a,b = large
    centers = (torch.arange(14,device=tokens.device)+.5)*16
    v,u = torch.meshgrid((y+(centers-i)*h/a)/56-1,(x+(centers-j)*w/b)/56-1,indexing='ij')
    grid = torch.stack((u,v),-1).expand(len(tokens),-1,-1,-1)
    z = tokens.float().transpose(1,2).reshape(-1,384,14,14)
    return F.grid_sample(z,grid,align_corners=False,padding_mode='border')


class SpatialExit(nn.Module):
    semantic = True

    def __init__(self,classes):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(384,48,1,bias=False),nn.GroupNorm(8,48),nn.SiLU())
        self.down = nn.ModuleList([nn.Sequential(nn.PixelUnshuffle(2),block(8,12)),
                                   block(12,20,2),block(20,28,2),block(28,32,2)])
        self.combine = nn.Sequential(block(80,48),block(48,48))
        self.up = nn.ModuleList([block(76,32),block(52,24),block(36,16)])
        self.output = nn.Sequential(block(16,16),nn.Conv2d(16,4*classes,1),nn.PixelShuffle(2))

    def forward(self,gray,semantic):
        x = gray[:,None]
        z = torch.cat([x,x-F.avg_pool2d(x,7,1,3,count_include_pad=False)],1)
        skips = []
        for layer in self.down:
            z = layer(z)
            skips.append(z)
        z = self.combine(torch.cat([self.project(semantic),z],1))
        for up,skip in zip(self.up,skips[-2::-1]):
            z = up(torch.cat([F.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
        return self.output(z)
