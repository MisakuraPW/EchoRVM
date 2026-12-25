"""B7: cross-clip motion energy in the existing four-clip EF FIFO."""
import torch
from torch import nn
from .ef_readout import TemporalEFReadout, flat_sinusoid

LAGS = (2, 4, 8, 12)


def energy(z):
    """Native tubelets only. No centering/normalizing within individual clips."""
    if z.ndim != 3 or z.size(1) not in (8, 16, 24, 32):
        raise ValueError('Expected one to four complete native clips')
    z = z.float()
    values = [(z[:, k:] - z[:, :-k]).square().mean(1) if k < z.size(1)
              else torch.zeros_like(z[:, 0]) for k in LAGS]
    return torch.stack(values, 1)


class LagReadout(TemporalEFReadout):
    @classmethod
    def upgrade(cls, head):
        with torch.random.fork_rng(devices=[]):
            new = cls(384)
            new.load_state_dict(head.state_dict(), strict=True)
            new.lag = nn.Linear(64 * len(LAGS), 64, bias=False)
            nn.init.zeros_(new.lag.weight)
        new.history_type.requires_grad_(head.history_type.requires_grad)
        return new.to(head.project.weight).train(head.training)

    def regress_moments(self, h, native):
        delta = self.lag(energy(native).flatten(1))
        return self.regress(h + delta).squeeze(-1).float() * 100

    def forward(self, descriptors, history_slots=0):
        if history_slots or descriptors.shape[1:] != (64, 384):
            raise ValueError('B7 requires four full L16 clips')
        z = self.project(descriptors)
        x = self.norm(z + flat_sinusoid(64, 64).to(z))
        h = (x * self.score(x).softmax(1)).sum(1)
        return self.regress_moments(h, z[:, ::2]) / 100
