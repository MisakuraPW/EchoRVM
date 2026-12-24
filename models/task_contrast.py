"""Read one incoming state along spatial and temporal contrasts, without writing twice."""
import torch
from torch import nn
import torch.nn.functional as F


class TaskContrast(nn.Module):
    """Two conditional outputs; no persistent memory beyond the normal encoder state."""
    def __init__(self, dim, rank=32):
        super().__init__()
        self.query = nn.Linear(dim, rank, bias=False)
        self.history = nn.Linear(dim, rank, bias=False)
        self.shape_out = nn.Linear(rank, dim, bias=False)
        self.motion_out = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.shape_out.weight)
        nn.init.zeros_(self.motion_out.weight)
        self.observe = None

    def forward(self, native, previous, valid=None):
        if previous is None:
            return native, native
        b, steps, _, d = native.shape
        if previous.shape != (b, 1, d):
            raise ValueError('Expected a single incoming global state')
        if valid is None:
            valid = torch.ones((b, steps), device=native.device, dtype=torch.bool)
        if valid.shape != (b, steps) or valid.dtype != torch.bool:
            raise ValueError('Expected valid tubelet times')
        valid = valid[..., None, None]
        projected = self.query(F.layer_norm(native, (d,))).float()
        gate = self.history(F.layer_norm(previous, (d,))).float().tanh()[:, :, None]
        mean = projected.mean(2, keepdim=True)
        count = valid.sum(1, keepdim=True).clamp_min(1)
        # The first term sums to zero over space. The second sums to zero over
        # real times and is independent of pixel position within a tubelet.
        shape = (projected - mean) * valid
        motion = (mean - (mean * valid).sum(1, keepdim=True) / count) * valid
        energy = motion.square().mean(-1, keepdim=True).sum(1, keepdim=True) / count
        motion = motion * (energy + 1e-4).rsqrt()
        ds = self.shape_out((gate * shape).to(native.dtype)).to(native.dtype)
        de = self.motion_out((gate * motion).to(native.dtype)).to(native.dtype)
        if self.observe is not None:
            self.observe(ds, de, native, gate)
        return native + ds, native + de


def make_contrast(backbone):
    if (backbone.forward_variant != 'mid_read' or backbone.memory_slots != 1
            or backbone.frame_readout != 'repeat'):
        raise ValueError('Task contrast requires a single-state mid-read A-R')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        layer = TaskContrast(backbone.embed_dim)
    ref = next(backbone.parameters())
    return layer.to(device=ref.device, dtype=ref.dtype)
