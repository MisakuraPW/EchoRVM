"""Condition 4CH on within-cine temporal covariance of the paired 2CH."""
import time
import torch
from torch import nn
from torch.nn import functional as F


class Covariance(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Linear(384,12,bias=False)
        self.value = nn.Linear(384,32,bias=False)
        self.query = nn.Linear(384,12,bias=False)
        self.out = nn.Linear(32,384,bias=False)
        nn.init.zeros_(self.out.weight)
        self.measure = None

    def summarize(self,sequence,lengths):
        with torch.autocast(sequence.device.type,enabled=False):
            valid = torch.arange(sequence.size(1),device=sequence.device)[None,:]<lengths[:,None]
            n = lengths[:,None,None].float()
            x = F.layer_norm(sequence.float(),(384,))
            def centered(w):
                a = w(x).masked_fill(~valid[...,None],0)
                return (a-a.sum(1,keepdim=True)/n).masked_fill(~valid[...,None],0)
            m = centered(self.key).transpose(1,2) @ centered(self.value)/n
            return m/(m.square().mean((1,2),keepdim=True)+1e-4).sqrt()

    def forward(self,x,g):
        with torch.autocast(x.device.type,enabled=False):
            q = F.normalize(self.query(F.layer_norm(x.float(),(384,))),dim=-1,eps=1e-6)
            delta = self.out(q @ g)
            if self.measure is not None:
                self.measure.append(torch.stack([delta.square().sum(),x.float().square().sum()]).detach())
            return x+delta.to(x)


def step(backbone,video,previous,g):
    if backbone.read_after_block!=6 or backbone.forward_variant!='mid_read' or g.shape!=(len(video),12,32):
        raise ValueError('Expected T6 mid-read and matched covariance')
    x = backbone.patch_embed(backbone._normalize_input(video))
    x = backbone.run_blocks(x+backbone.pos_embed.to(x),backbone.blocks[:6])
    if previous is not None:
        x = backbone.feature_fusion(x,previous.to(x))
    x = backbone.xcov(x,g)
    x = backbone.norm(backbone.run_blocks(x,backbone.blocks[6:]))
    valid = torch.ones(x.shape[:2],device=x.device,dtype=torch.bool)
    pooled = backbone.write_summary(x,None,valid,previous)
    _,state = backbone.memory(pooled,previous)
    z = x.reshape(len(x),8,196,384)
    _,desc = backbone._frame_exits(z,None,valid.reshape(len(x),8,196))
    return dict(features=z,final_state=state,frame_outputs=desc)


def paired(net,x,lengths,ids,forward):
    a = [j for j,i in enumerate(ids) if not i%2]
    b = [j for j,i in enumerate(ids) if i%2]
    src = {ids[j]//2:k for k,j in enumerate(a)}
    if len(set(ids))!=len(ids) or len(a)!=len(b) or set(src)!={ids[j]//2 for j in b}:
        raise ValueError('Missing or repeated paired view')
    bank = []
    two = forward(net,x[a],[lengths[i] for i in a],return_planes=True,bank=bank)
    g = bank[0][[src[ids[j]//2] for j in b]]
    four = forward(net,x[b],[lengths[i] for i in b],return_planes=True,context=g)
    undo = torch.tensor(a+b,device=x.device).argsort()
    return tuple(torch.cat([u,v]).reshape(len(x),-1,*u.shape[1:])[undo].flatten(0,1)
                 for u,v in zip(two,four,strict=True))


@torch.no_grad()
def benchmark(net,data):
    from .camus_transfer import predict
    ids,x,lengths,_,_,detail,*_ = data.batch([0,1])
    times = []
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(23):
            torch.cuda.synchronize()
            t = time.perf_counter()
            predict(net,x,lengths,ids,detail)
            torch.cuda.synchronize()
            if i>=3:
                times.append(1000*(time.perf_counter()-t))
    return dict(pair_ms=torch.tensor(times).quantile(torch.tensor([.5,.95])).tolist(),
                lengths=list(map(int,lengths)),scope='First VAL pair; direct EF and segmentation; no CPU geometry')
