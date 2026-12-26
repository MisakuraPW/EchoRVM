"""U5: use two shallow streams, a shared trunk and two exits with tied weights."""
import torch
from torch.nn import functional as F


def encode(net,clip,mask,state,indices=None):
    x = net._normalize_input(clip)
    b = len(x)
    proj = net.patch_embed.proj
    single = F.conv2d(x.flatten(0,1),proj.weight.sum(2),proj.bias,stride=8)
    single = single.flatten(2).transpose(1,2).reshape(b,8,2,196,384)
    single = single.transpose(1,2).reshape(b,2,1568,384)
    pair = net.patch_embed(x)
    tokens = torch.cat((pair[:,None],single),1)+net.pos_embed.to(pair)[:,None]
    if indices is not None:
        tokens = tokens.gather(2,indices[:,None,:,None].expand(-1,3,-1,384))
    elif mask is not None:
        tokens = tokens.transpose(1,2)[~mask].reshape(b,-1,3,384).transpose(1,2)
    e = tokens[:,1:]
    u = net.run_blocks(e.flatten(0,1),net.blocks[:2]).reshape_as(e)
    merged = tokens[:,0]+(u-e).mean(1)
    merged = net.run_blocks(merged,net.blocks[2:6])
    if state is not None:
        merged = net._call(net.feature_fusion,merged,state.to(merged))
    merged = net.run_blocks(merged,net.blocks[6:-1])
    separated = merged[:,None]+(u-u.mean(1,keepdim=True))
    return net.norm(net.run_blocks(separated.flatten(0,1),net.blocks[-1:])).reshape_as(e)


def decode(net,paths,mask,state,indices=None):
    def twice(t):
        return None if t is None else t.repeat_interleave(2,0)
    pred = net._decode(paths.flatten(0,1),twice(mask),twice(state),visible_indices=twice(indices))
    # The original tubelet target is [token, offset, h, w, channel].
    slots = pred.reshape(len(paths),2,pred.size(1),2,-1)
    return torch.cat((slots[:,0,:,0],slots[:,1,:,1]),-1)


def frames(paths):
    return paths.reshape(len(paths),2,8,196,384).transpose(1,2).flatten(1,2)
