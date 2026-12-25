"""C5: one spatial occupancy map shared by segmentation and functional readout."""
import torch
from torch import nn
from torch.nn import functional as F


def geometry(q):
    # Coordinates in patch units relative to the centroid, not the scanner origin.
    q = q.float()
    side = q.shape[-1]
    if q.size(-2) != side:
        raise ValueError('Square token grid required')
    axis = torch.arange(side, device=q.device, dtype=q.dtype) * (2. / side)
    total = q.sum((-2, -1), keepdim=True).clamp_min(1e-6)
    mass = q / total
    def moment(x):
        return (mass * x).sum((-2, -1), keepdim=True)
    x, y = axis - moment(axis), axis[:, None] - moment(axis[:, None])
    return torch.cat(((total / (side * side)).log(), moment(x*x), moment(y*y),
                      moment(x*y)), -1).squeeze(-2)


class AnatomyReader(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.local = nn.Linear(dim, 1)
        self.spatial = nn.Linear(1, dim, bias=False)
        self.temporal = nn.Linear(4, dim, bias=False)
        nn.init.zeros_(self.spatial.weight)
        nn.init.zeros_(self.temporal.weight)
        self.observe = None

    def forward(self, native, valid):
        b,t,n,d = native.shape
        side = int(n**.5)
        logits = self.local(native).float().reshape(b,t,side,side)
        q = logits.sigmoid()
        coords = geometry(q)
        ds = self.spatial(q.reshape(b,t,n,1)).to(native)
        de = self.temporal(coords).to(native).unsqueeze(2)
        mask = valid[...,None,None]
        if self.observe is not None:
            self.observe(q,coords,ds,de)
        return native + ds*mask, native + de*mask, logits


def attach(backbone):
    if (backbone.task_contrast is not None or backbone.dynamics or backbone.anatomy is not None
            or backbone.frame_readout != 'repeat' or backbone.forward_variant != 'mid_read'):
        raise ValueError('C5 requires an unmodified A-R')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        reader = AnatomyReader(backbone.embed_dim)
    backbone.anatomy = reader.to(next(backbone.parameters()))


def coverage_loss(logits, truth):
    target = F.avg_pool2d(truth.float().unsqueeze(1), 8, 8).squeeze(1)
    return F.binary_cross_entropy_with_logits(logits.float(), target)
