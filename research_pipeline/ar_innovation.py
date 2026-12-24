"""A5: correct the recent-context prediction using older information, TRAIN only."""
import torch
from torch import nn
from torch.nn import functional as F

from . import ar_roll_ssl as roll
from .ar_ec import SOURCE


@torch.no_grad()
def maps(video, patch=8):
    """One mean per real tubelet/patch. Use no proxy EF or annotated frames."""
    b, t, c, h, w = video.shape
    if t != 128 or c not in (1, 3) or h != w or h % patch:
        raise ValueError('Expected real W128 grayscale windows')
    z = video[:, :, 0].float().reshape(b*t, 1, h, w)
    return F.avg_pool2d(z, patch).reshape(b, t//2, 2, -1).mean(2)


def retrieve(query, history, visible, recent=32):
    """Analog retrieval. Temperature is determined exclusively from recent visible sites."""
    b, t, d = query.shape
    if (history.shape[0] != b or history.shape[2] != d or not 0 < recent < history.shape[1]
            or visible.ndim != 2 or visible.shape[0] != b or not 0 < visible.shape[1] < d):
        raise ValueError('One query and a strictly older bank required')
    def take(x):
        return x.gather(2, visible[:, None, :].expand(-1, x.shape[1], -1))
    with torch.autocast(device_type=query.device.type, enabled=False):
        a, b0 = take(query.float()), take(history.float())
        dist = (a[:, :, None] - b0[:, None]).square().mean(3)
        tau = dist[:, :, -recent:].mean(2, keepdim=True).clamp_min(1e-10) / 2
        scores = -dist / tau
        nearest = torch.bmm(scores[:, :, -recent:].softmax(2), history[:, -recent:].float())
        long = torch.bmm(scores.softmax(2), history.float())
        return nearest, long


@torch.no_grad()
def residual(pooled, visible, clip):
    if clip not in (5, 6, 7) or pooled.shape[1] != 64:
        raise ValueError('Compare 5, 6 or 7 complete prefix clips to four')
    q = pooled[:, clip*8:(clip+1)*8]
    history = pooled[:, :clip*8]
    recent, full = retrieve(q, history, visible)
    hidden = torch.ones_like(q[:, 0], dtype=torch.bool).scatter_(1, visible, False)
    return q, recent, full, hidden


def masked(x, hidden):
    return (x * hidden[:, None]).sum((1, 2)) / (hidden.sum(1) * x.shape[1])


@torch.no_grad()
def panel(dataset, n, *, first=0, device='cpu'):
    """Compare forecasting power on a deterministic, disjoint slice of TRAIN."""
    ids = [i for i, c in enumerate(dataset.records) if c['frames'] >= 128 and c['split'] == 'train']
    subset = ids[first:first+n]
    if not subset:
        raise ValueError('No real W128 cases')
    scores = {i: [] for i in (5, 6, 7)}
    for j in range(0, len(subset), 16):
        batch = [dataset[i] for i in subset[j:j+16]]
        x = torch.stack([s['video'] for s in batch]).to(device)
        z = maps(x)
        vis = roll.tube_orders(batch, 443227, 196, device)[:, 1, :19]
        for i, groups in scores.items():
            y, short, full, hidden = residual(z, vis, i)
            past = z[:, :i*8]
            errors = [masked((y - v).square(), hidden) for v in (
                short, full, past[:, -32:].mean(1, keepdim=True), past.mean(1, keepdim=True))]
            change = full - short
            errors.extend([masked(change.square(), hidden), masked((y - short) * change, hidden)])
            groups.append(torch.stack(errors, 1).double().cpu())
    out = {}
    for i, parts in scores.items():
        x = torch.cat(parts)
        if not torch.isfinite(x).all():
            raise ValueError('Non-finite retrieval')
        avg = x.mean(0)
        delta = (x[:, 1]-x[:, 0])
        out[str(i)] = dict(cases=len(x), recent=float(avg[0]), complete=float(avg[1]),
            reduction_pct=float(100*(1-avg[1]/avg[0])), improved=int((delta < 0).sum()),
            unweighted_reduction_pct=float(100*(1-avg[3]/avg[2])),
            complete_vs_mean_pct=float(100*(1-avg[1]/avg[3])),
            delta_rms=float(avg[4].sqrt()), projection=float(avg[5]/avg[4].clamp_min(1e-14)))
    return out


class Correction(nn.Module):
    """Same incoming S for all tubelets; current features select its patch correction."""
    def __init__(self, dim, sites, width=128):
        super().__init__()
        self.from_state = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.from_current = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.predict = nn.Linear(width, sites, bias=False)

    def forward(self, prior, encoded):
        current = encoded.reshape(len(encoded), 8, -1, encoded.shape[-1]).mean(2)
        state = self.from_state(prior)
        gates = self.from_current(current).tanh()
        return self.predict(state * gates).float()


class Observer:
    def __init__(self, head, calibration):
        self.head = head
        self.stats = calibration
        self.results = []
        self.incoming = []
        self.pooled = None

    def __call__(self, video, i, indices, state, encoded, ids):
        if i != len(self.results)+5 or state is None or indices.shape[1] % 8:
            raise ValueError('Expected real consecutive prefixes for correction')
        if self.pooled is None:
            self.pooled = maps(video)
        visible = indices[:, :indices.shape[1]//8]
        query, recent, full, hidden = residual(self.pooled, visible, i)
        cfg = self.stats[str(i)]
        target = (full-recent)/cfg['delta_rms']
        prediction = self.head(state, encoded)
        err = masked((prediction-target).square(), hidden)
        null = masked(target.square(), hidden)
        corrected = recent + prediction.detach() * (cfg['delta_rms'] * cfg['projection'])
        gain = masked((query-recent).square()-(query-corrected).square(), hidden)
        self.results.append(torch.stack((err, null, gain), 1))
        self.incoming.append(state)

    def means(self, pixel):
        if not self.results:
            return (pixel.new_zeros(()),)*3
        if len(self.results) != 3:
            raise ValueError('Partial correction sequence')
        # Short examples contribute only the original loss, with unchanged effective-batch weights.
        return (torch.stack(self.results).mean(0).sum(0)/len(pixel)).unbind()


class Innovation(roll.Rolling):
    def components(self, samples, trace=None):
        observer = Observer(self.model.innovation, self.calibration['panel'])
        seed = self.seed + int(self.train.dataset.epoch.value)*1000003
        pixel = roll.objective(self.model, samples, seed, True, trace, observer=observer)
        aux, null, gain = observer.means(pixel)
        return pixel.mean(), aux, null, gain, observer

    def loss(self, samples):
        pixel, loss, null, gain, _ = self.components(samples)
        self.last_metrics = dict(pixel=pixel.detach(), correction=loss.detach(),
                                 zero_correction=null.detach(), correction_gain=gain.detach())
        return pixel + self.calibration['weight']*loss

    def model_export(self):
        weights = {k: v for k, v in self.model.state_dict().items() if not k.startswith('innovation.')}
        return dict(model_state_dict=weights,
                    config=dict(model=self.native_config, pretraining_data_protocol=self.pretraining_protocol))


def build(cfg, stage, source, device):
    if stage['id'] != 'EInnov':
        raise ValueError('Only EInnov may add a TRAIN correction head')
    base = roll.build(cfg, dict(stage, id='RS'), source, device)
    m = base.model
    exp = Innovation(m, base.train, base.val, 'mae', base.metadata, True, False)
    exp.carry = True
    exp.native_config, exp.seed, exp.epoch_offset = base.native_config, base.seed, 400
    exp.calibration = cfg['model']['innovation']
    if (not exp.calibration['weight'] > 0 or exp.calibration['parent'] != SOURCE
            or any(not v['delta_rms'] > 0 for v in exp.calibration['panel'].values())):
        raise ValueError('Invalid correction calibration')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        m.innovation = Correction(m.embed_dim, m.token_grid[1]*m.token_grid[2]).to(device)
    exp.pretraining_protocol = dict(base.pretraining_protocol, innovation=exp.calibration)
    exp.metadata.update(continuation=exp.pretraining_protocol,
        loss='RS pixel objective plus S-conditioned analog correction, real clips 6 through 8 only')
    return exp
