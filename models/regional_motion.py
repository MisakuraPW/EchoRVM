"""Four independent ridge summaries conditioned on a learned 2D motion coordinate."""
import torch
from torch import nn
from torch.nn import functional as F


def quadrants(x):
    # Raster grid -> TL,TR,BL,BR. No temporal pooling.
    return x.reshape(len(x),8,2,7,2,7,-1).mean((3,5)).reshape(len(x),8,4,-1)


def broadcast(x):
    return x.reshape(len(x),8,2,1,2,1,-1).expand(-1,-1,-1,7,-1,7,-1).reshape(len(x),1568,-1)


class Regional(nn.Module):
    def __init__(self,dim=384):
        super().__init__()
        if dim!=384:
            raise ValueError('Expected A-R width')
        self.value = nn.Linear(dim,30,bias=False)
        self.coord = nn.Linear(2*dim,2)
        self.output = nn.Linear(30,dim,bias=False)
        nn.init.zeros_(self.output.weight)
        self.observe = None
        self.diagnostics = None
        self.register_buffer('triangle',torch.tensor([0,1,2,4,5,8]),persistent=False)
        self.register_buffer('expand',torch.tensor([0,1,2,1,3,4,2,4,5]),persistent=False)
        self.register_buffer('ridge',torch.eye(3)*.1,persistent=False)

    def features(self,x):
        regions = F.layer_norm(quadrants(x.float()),(384,))
        content = regions.mean(2)
        velocity = torch.diff(content,dim=1,prepend=content[:,:1])
        axis = F.normalize(self.coord(torch.cat([content,velocity],-1)),dim=-1,eps=1e-3)
        phi = torch.cat([torch.ones_like(axis[:,:,:1]),axis],-1)
        return phi,self.value(regions).transpose(1,2)

    def query(self,field,phi,z):
        gram = field[:,:,:6].index_select(2,self.expand).reshape(-1,4,3,3)
        rhs = phi.transpose(1,2)[:,None].expand(-1,4,-1,-1)
        # One factorization for both the regression and leverage, in FP32.
        solved = torch.linalg.solve_ex(gram+self.ridge,rhs)[0].transpose(-1,-2)
        h = (solved*phi[:,None]).sum(-1,keepdim=True).clamp_min(0)
        m = solved @ field[:,:,6:].reshape(-1,4,3,30)
        support = field[:,:,:1,None]>0
        return ((m-z)/(1+h))*support,h

    def read(self,block,x,previous,valid):
        with torch.autocast(x.device.type,enabled=False):
            phi,z = self.features(x)
            field = x.new_zeros((len(x),4,96),dtype=torch.float32) if previous is None else previous[:,1].float().reshape(-1,4,96)
            if previous is None:
                return x,(phi,z),field
            response,h = self.query(field,phi,z)
            delta = broadcast(self.output(response.transpose(1,2))).to(x)
        base = block.cross(block.norm_q(x),block.norm_ctx(previous[:,:1].to(x)))
        if self.observe is not None:
            self.observe(field.flatten(1)[:,None],delta,base)
        if self.diagnostics is not None:
            self.diagnostics(h,phi[:,:,1:])
        x = x+block.drop_path(base+delta)
        x = x+block.drop_path(block.mlp(block.norm_mlp(x)))
        x = x+block.drop_path(block.self_attn(block.norm_self(x)))
        return x,(phi,z),field

    def write(self,encoded,keys,field,valid):
        # No dependence on the post-read representation, including on recomputation.
        phi,z = keys
        with torch.autocast(field.device.type,enabled=False):
            w = valid.reshape(len(field),8,196).all(2)
            weighted = phi.transpose(1,2)*w[:,None]
            gram = (weighted@phi).flatten(1).index_select(1,self.triangle)
            cross = (weighted[:,None]@z).flatten(2)
            return (field+torch.cat([gram[:,None].expand(-1,4,-1),cross],2)).reshape(-1,1,384)


def make(dim,device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        return Regional(dim).to(device)
