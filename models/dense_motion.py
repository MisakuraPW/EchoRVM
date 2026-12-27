"""Patient-local soft patch displacements, not optical flow."""
import torch
from torch import nn
import torch.nn.functional as F

VERSION = 'DMove.first_clip.v1'


class Split(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.content = nn.Linear(384, 48)
        self.motion = nn.Linear(98, 16, bias=False)
        with torch.no_grad():
            self.content.weight.copy_(original.weight[:48])
            self.content.bias.copy_(original.bias[:48])

    def forward(self, x):
        return torch.cat([self.content(x[..., :384]), self.motion(x[..., 384:])], -1)


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Linear(384, 16)
        xy = torch.cartesian_prod(torch.arange(14), torch.arange(14)).float()
        self.register_buffer('xy', xy)
        self.register_buffer('bias', -(xy[:, None]-xy).square().sum(-1)/(2*1.75**2))

    def match(self, current, reference):
        return (10*(current @ reference.transpose(-1,-2))+self.bias).softmax(-1)

    def displacement(self, keys, anchor):
        delta = self.match(keys, anchor[:,None]) @ self.xy - self.xy
        delta = delta - delta.mean(-2, keepdim=True)
        return delta.reshape(*delta.shape[:2],7,2,7,2,2).mean((3,5)).flatten(2)

    def forward(self, z, anchor):
        with torch.autocast(z.device.type, enabled=False):
            projected = self.key(z.float())
            if anchor is None:
                anchor = F.normalize(projected.mean(1), dim=-1)
            keys = F.normalize(projected, dim=-1)
            field = self.displacement(keys, anchor)
            desc = torch.cat([z.mean(2).float(),field], -1)
            return desc,anchor,keys

    def transfer(self, samples, selected, diagnostics=None):
        ids = [i for i,s in enumerate(samples) if len(s['targets'])==2
               and s['targets'][0]//2 != s['targets'][1]//2]
        if not ids:
            return None
        keys = torch.stack([torch.stack([selected[i,0],selected[i,1]]) for i in ids])
        with torch.autocast(keys.device.type, enabled=False):
            masks = torch.stack([samples[i]['mask'] for i in ids]).to(keys.device).float()
            target = F.avg_pool2d(masks,8).flatten(2)
            pred = (self.match(keys,keys.flip(1)) @ target.flip(1).unsqueeze(-1)).squeeze(-1)
            def error(p):
                dice = 2*(p*target).sum(-1)/((p.square()+target.square()).sum(-1)+1e-6)
                return .5*((p-target).abs().mean(-1)+1-dice).mean()
            value = error(pred)
            if diagnostics is not None:
                diagnostics.update(pairs=len(ids),transfer=float(value.detach()),
                                   same_site=float(error(target.flip(1))))
            return value


def install(head):
    with torch.random.fork_rng(devices=[]):
        head.project = Split(head.project)
        head.field = Field()
    head.desc_dim = 482
