"""One-way paired cine conditioning. No recurrent or temporal queue handoff."""
import torch
from torch import nn


def condition():
    with torch.random.fork_rng(devices=[]):
        layers = nn.Sequential(nn.LayerNorm(384,elementwise_affine=False),nn.Linear(384,32,bias=False),
                               nn.GELU(),nn.Linear(32,384,bias=False))
        nn.init.zeros_(layers[-1].weight)
    return layers


def first(backbone,video,context):
    if backbone.read_after_block!=6 or backbone.frame_readout!='repeat' or context.shape!=(len(video),1,384):
        raise ValueError('Expected A-R400 L16 and one global state per patient')
    x = backbone.patch_embed(backbone._normalize_input(video))
    x = backbone.run_blocks(x+backbone.pos_embed.to(x),backbone.blocks[:6])
    x = x+backbone.xview(context).to(x)
    x = backbone.norm(backbone.run_blocks(x,backbone.blocks[6:]))
    valid = torch.ones(x.shape[:2],device=x.device,dtype=torch.bool)
    pooled = backbone.write_summary(x,None,valid,None)
    _,state = backbone.memory(pooled,None)
    z = x.reshape(len(x),8,196,384)
    _,desc = backbone._frame_exits(z,None,valid.reshape(len(x),8,196))
    return dict(features=z,final_state=state,frame_outputs=desc)


def paired(net,x,lengths,ids,forward):
    # Each half retains the caller's longest-first order. State slices retire shortest first.
    a = [j for j,i in enumerate(ids) if i%2]
    b = [j for j,i in enumerate(ids) if not i%2]
    src = {ids[j]//2:k for k,j in enumerate(a)}
    if len(set(ids))!=len(ids) or len(a)!=len(b) or set(src)!={ids[j]//2 for j in b}:
        raise ValueError('Incomplete or repeated view pair')
    tails = []
    four = forward(net,x[a],[lengths[i] for i in a],return_planes=True,terminals=tails)
    terminal = torch.cat(tails[::-1],0)
    context = terminal[[src[ids[j]//2] for j in b]]
    two = forward(net,x[b],[lengths[i] for i in b],return_planes=True,context=context)
    undo = torch.tensor(a+b,device=x.device).argsort()
    return tuple(torch.cat([u,v]).reshape(len(x),-1,*u.shape[1:])[undo].flatten(0,1)
                 for u,v in zip(four,two,strict=True))
