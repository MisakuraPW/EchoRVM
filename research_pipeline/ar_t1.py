"""T1: train-only paired views; deployment remains JR with a different C0 state dict."""
import torch
from torch.nn import functional as F

from . import ar_jc, ar_je, ar_jm
from utils.final_temporal_data import _rng

ARMS = ('EShift', 'EPair')


def offset(case):
    n = int(case['frames'])
    if n < 64:
        raise ValueError('No mature EF')
    slack = min(15, n - 16 * min(12, n // 16))
    return int(_rng(42, 'T1', case['patient']).integers(1, slack + 1)) if slack else 0


def paired_loss(head, views, lengths, target):
    """Pair by relative arrival, not physical frame; divide by each patient's own count."""
    if views.ndim != 5 or views.size(1) != 2 or len(views) != len(lengths):
        raise ValueError('Expected two views per patient')
    left, order = ar_je.packed(head, views[:, 0], lengths, 'all')
    right, _ = ar_je.packed(head, views[:, 1], lengths, 'all')
    y = target[order]
    counts = y.new_tensor([lengths[i] - 3 for i in order])
    total = y.new_zeros(())
    for a, b in zip(left, right, strict=True):
        label = y[:len(a)]
        task = ((a - label).abs() + (b - label).abs()) / 2
        agreement = F.smooth_l1_loss(a, b, reduction='none', beta=1.)
        total = total + ((task + .10 * agreement) / counts[:len(a)]).sum()
    return total / len(order)


def objective(head, cache, ids, phase, arm):
    lengths = [cache['lengths'][i] for i in ids.tolist()]
    target = cache['target'][ids]
    x = cache['tokens']
    if arm == 'EShift':
        view = x[ids, phase[ids], :max(lengths)].to(target.device)
        return ar_je.patient_loss(head, view, lengths, target, 'all')
    if arm == 'EPair':
        return paired_loss(head, x[ids, :, :max(lengths)].to(target.device), lengths, target)
    raise ValueError(arm)


def decide(full, groups, arms=ARMS):
    result = {}
    for arm in arms:
        def delta(group, key):
            metric = groups[group][key]
            return metric[arm] - metric['JR']
        base = full[arm]['all']
        changes = {k: base[arm][k]['mae'] - base['JR'][k]['mae']
                   for k in ('instant', 'last_real', 'first', 'mean_all')}
        changes.update(M=delta('all', 'M'), low=delta('under50', 'M'), high=delta('50plus', 'M'))
        primary = [changes[k] for k in ('M', 'instant', 'last_real')]
        ok = (min(primary) <= -.03 and max(primary) <= .01 and changes['first'] <= .05
              and changes['low'] <= .10 and changes['high'] <= .05)
        result[arm] = dict(delta=changes, candidate=bool(ok))
    eligible = [k for k in arms if result[k]['candidate']]
    return dict(split='val', arms=result, selected=min(
        eligible, key=lambda k: result[k]['delta']['instant'], default=None))


@torch.no_grad()
def shared_batch(net, heads, samples, *, encode_heads=None):
    """One JR encoder and one JF mask for all heads, matching ar_jm.packed row order."""
    live = ar_jm.Live(net)
    if live.reader.balanced:
        raise ValueError('Expected JR, not JM')
    readers = {'JR': live.reader}
    for name, head in heads.items():
        if not head.full_mass:
            raise ValueError('T1 requires full retired mass')
        readers[name] = ar_jc.Stream(head, 'projected', ar_jc.positions(head), balanced=False)
    reads = {k: [[] for _ in samples] for k in readers}
    order = sorted(range(len(samples)), key=lambda i: -len(samples[i]['video']))
    device = next(net.parameters()).device
    previous, masks = None, {}
    for start in range(0, len(samples[order[0]]['video']), 16):
        active = [i for i in order if len(samples[i]['video']) > start]
        if live.state is not None:
            live.state = live.state[:len(active)]
        x = torch.stack([samples[i]['video'][start:start + 16] for i in active]).to(device)
        if encode_heads is None:
            hard, desc = live.encode(x)
            inputs = dict.fromkeys(readers, desc)
        else:
            hard, inputs = encode_heads(live, x, heads)
        real = [i for i in active if samples[i]['nframes'] >= start + 16]
        if real:
            current = [active.index(i) for i in real]
            for name, reader in readers.items():
                if previous is not None and previous != real:
                    # A padded tail and a complete L16 can have the same padded length.
                    ix = [previous.index(i) for i in real]
                    reader.d = type(reader.d)((v[ix] for v in reader.d), maxlen=3)
                    if reader.h is not None:
                        reader.h = ar_jc.Summary(reader.h.mean[ix], reader.h.mass[ix])
                y = reader.push(inputs[name][current])
                if y is not None:
                    for i, v in zip(real, y, strict=True):
                        reads[name][i].append(v)
            previous = real
        for row, i in enumerate(active):
            for f in samples[i]['targets']:
                if start <= f < start + 16:
                    if f >= samples[i]['nframes']:
                        raise ValueError('Padded supervision')
                    masks[i, f] = hard[row, f - start].clone()
    selected = [masks[i, t] for i, s in enumerate(samples) for t in s['targets']]
    logits = None
    if selected:
        hard = torch.stack(selected).float()
        logits = torch.stack((1 - hard, hard), 1)
    return {k: [torch.stack(r) if r else None for r in seq] for k, seq in reads.items()}, logits
