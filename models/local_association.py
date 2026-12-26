"""BAssoc: a patient-local fast weight field beside the original global state."""
import torch
from torch import nn
from torch.nn import functional as F


def center(x, valid):
    x = F.normalize(x.float(), dim=-1, eps=1e-6)
    mask = valid[:,None,:,None]
    x = x.masked_fill(~mask,0)
    return (x - x.sum(2,keepdim=True)/mask.sum(2,keepdim=True).clamp_min(1))*mask


def update(matrix, keys, values, valid):
    with torch.autocast(device_type=matrix.device.type,enabled=False):
        count = valid.sum(1)[:,None,None,None]
        error = values - keys @ matrix
        delta = keys.transpose(-2,-1) @ error / count.clamp_min(1)
        return torch.where(count>0, .95*matrix + delta, matrix)


class Association(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.heads = dim//64
        self.key = nn.Linear(dim,self.heads*8,bias=False)
        self.value = nn.Linear(dim,self.heads*8,bias=False)
        self.output = nn.Linear(self.heads*8,dim,bias=False)
        nn.init.zeros_(self.output.weight)
        self.observe = None

    def project(self,layer,x,valid):
        z = layer(x).reshape(len(x),x.size(1),self.heads,8).transpose(1,2)
        return center(z,valid)

    def read(self,block,x,previous,valid):
        q = block.norm_q(x)
        keys = self.project(self.key,q,valid)
        if previous is None:
            matrix = keys.new_zeros(len(x),self.heads,8,8)
        else:
            matrix = previous[:,1].float().reshape(len(x),self.heads,8,8)
            base = block.cross(q,block.norm_ctx(previous[:,:1].to(x)))
            with torch.autocast(device_type=x.device.type,enabled=False):
                response = keys @ matrix
            delta = self.output(response.transpose(1,2).flatten(2))
            if self.observe is not None:
                self.observe(matrix.flatten(1)[:,None],delta,base)
            x = x + block.drop_path(base+delta)
            x = x + block.drop_path(block.mlp(block.norm_mlp(x)))
            x = x + block.drop_path(block.self_attn(block.norm_self(x)))
        return x,keys,matrix

    def write(self,x,keys,matrix,valid):
        values = self.project(self.value,x,valid)
        return update(matrix,keys,values,valid).reshape(len(x),1,-1)


def make(dim,device):
    if dim%64:
        raise ValueError('Expected 64 channels per head')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        return Association(dim).to(device)


def tail_options(model, remaining, device):
    """Ignore incomplete tubelets in M, without masking real odd-tail segmentation."""
    if getattr(model,'dynamics',None) not in ('assoc','regional','weighted') or min(remaining)>=16:
        return {}
    ends = torch.arange(2,17,2,device=device)
    return dict(association_valid=ends[None,:]<=torch.tensor(remaining,device=device)[:,None])
