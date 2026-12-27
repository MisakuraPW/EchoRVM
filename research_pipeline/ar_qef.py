"""Conditional EF evidence. One stream carries only log probabilities and its FIFO."""
import torch
from torch import nn
from models.video_mae import flat_sinusoid

VERSION = 'QEF.uniform100.v1'


def install(head):
    with torch.random.fork_rng(devices=[]):
        last = nn.Linear(64, 100)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    head.regress[-1] = last
    head.qef = True


def calibrate(exp):
    """The scalar head starts at zero: compare gradients after one head-only step."""
    import copy
    import statistics
    from . import ar_joint_stream as js
    from .ar_jalign import FullMass
    exp.train.set_epoch(0)
    model = exp.model.eval()
    ids = [i for i, (_, _, n, _) in enumerate(exp.train.records)
           if exp.train.labels[i] is not None and 128 <= n <= 160][:8]
    assert len(ids) == 8
    samples = [exp.train[i] for i in ids]
    with torch.no_grad():
        reader = FullMass(trace=True)
        # All first eight segments are real; recover original sample order.
        js.forward(model, samples, ef_reader=reader)
        last = reader.trace[-1]
        order = [reader.rows[i] for i in range(8)]
        native = torch.cat((reader.trace[0], last), 1)[order, ::2].clone()
    y = native.new_tensor([s['ef'] for s in samples])
    def measure(qef):
        head = copy.deepcopy(model.ef)
        if qef:
            install(head)
            head.to(native.device)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=.01)
        values = []
        for step in range(2):
            x = native.detach().requires_grad_()
            r = Reader() if qef else FullMass()
            seq = [r(head, x[:, j:j+32].repeat_interleave(2, 1), list(range(8)))
                   for j in range(0, 33, 8)]
            loss = r.loss(samples) if qef else (torch.stack(seq)-y).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            values.append(x.grad.square().mean((1, 2)).sqrt().tolist())
            if not step:
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                opt.step()
        return values
    p, q = measure(False), measure(True)
    assert max(p[0]+q[0]) == 0 and min(p[1]+q[1]) > 0
    ratio = statistics.median(a/b for a, b in zip(p[1], q[1]))
    return dict(p3=p, qef=q, median=ratio, scale=min(32., max(1., ratio)), indices=ids)


def update(previous, window, overlap):
    scores = window if previous is None else previous + (window - overlap.detach())
    return scores.log_softmax(-1)


def median(logp):
    p = logp.exp()
    cdf = p.cumsum(-1)
    idx = (cdf < .5).sum(-1, keepdim=True).clamp_max(99)
    mass = p.gather(-1, idx)
    fraction = 1 + (.5-cdf.gather(-1, idx))/mass.clamp_min(1e-30)
    return (idx + fraction.clamp(0, 1)).squeeze(-1)


def crps(p, target):
    # Integrate the squared linear CDF on each side of the target separately.
    u = (target[..., None]-torch.arange(100, device=p.device)).clamp(0, 1)
    left = p.cumsum(-1)-p
    mid = left+p*u
    right = left+p
    def integral(a, b, length):
        return length*(a.square()+a*b+b.square())/3
    return (integral(left, mid, u)+integral(1-mid, 1-right, 1-u)).sum(-1)


def evidence(head, projected, pos, previous):
    x = head.norm(projected+pos)
    score = head.score(x)
    def pool(n):
        return (x[:, :n]*score[:, :n].softmax(1)).sum(1)
    window, overlap = head.regress(torch.cat([pool(64), pool(48)])).chunk(2)
    logp = update(previous, window, overlap)
    return logp, window, overlap


class Reader:
    """Training only. Stable sample indices survive shrinking active batches."""
    def __init__(self, trace=False):
        self.rows = {}
        self.trace = [] if trace else None

    def __call__(self, head, desc, ids):
        if self.trace is not None:
            self.trace.append(desc)
        prev = torch.stack([self.rows[i][-1][0] for i in ids]) if self.rows else None
        with torch.autocast(desc.device.type, enabled=False):
            z = head.project(desc[:, ::2].float()).repeat_interleave(2, 1)
            result = evidence(head, z, flat_sinusoid(64, 64).to(z), prev)
            for i, row in zip(ids, zip(*result), strict=True):
                self.rows.setdefault(i, []).append(row)
            return median(result[0])

    def loss(self, samples):
        if not self.rows:
            return None
        rows, labels, weights = [], [], []
        for i, seq in self.rows.items():
            label = samples[i]['ef']
            if not 0 <= label <= 100:
                raise ValueError('Expected EF percentage points')
            rows.extend(seq)
            labels.extend([label]*len(seq))
            weights.extend([1/len(seq)]*len(seq))
        logp, window, overlap = (torch.stack(v) for v in zip(*rows))
        with torch.autocast(logp.device.type, enabled=False):
            target = logp.new_tensor(labels)
            value = (.7*crps(logp.exp(), target)+.15*crps(window.softmax(-1), target)
                     +.15*crps(overlap.softmax(-1), target))
            return (value*value.new_tensor(weights)).sum()/len(self.rows)
