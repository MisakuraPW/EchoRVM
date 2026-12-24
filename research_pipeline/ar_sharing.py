"""TRAIN-only representation and update-transfer diagnostics for the shared CR encoder."""
from collections import defaultdict
import math
import numpy as np
import torch
from torch.nn import functional as F

from . import ar_jc, ar_joint_stream as js


DEPTHS = ('L3', 'L6', 'Read', 'L9', 'L12', 'S')


def ridge(x, y, count):
    """One deterministic ridge solution; feature normalization learned on the fit patients."""
    if not 1 <= count < len(x) or len(x) != len(y):
        raise ValueError('Need separate fitting and checking slices')
    x, y = x.double(), y.double()
    mean, scale = x[:count].mean(0), x[:count].std(0, unbiased=False).clamp_min(1e-5)
    x = (x - mean)/scale
    train = x[:count]
    target = y[:count].mean()
    gram = train.T @ train
    lam = (.1*gram.trace()/len(gram)).clamp_min(1e-6)
    w = torch.linalg.solve(gram + lam*torch.eye(len(gram), dtype=x.dtype, device=x.device),
                           train.T @ (y[:count]-target))
    pred = x[count:] @ w + target
    truth = y[count:]
    error = pred-truth
    loss = error.square().sum()
    total = (truth-truth.mean()).square().sum().clamp_min(1e-12)
    return dict(r2=float(1-loss/total), mae=float(error.abs().mean()), n=len(truth)), w/scale, pred


def cka(a, b):
    x = a.double()-a.double().mean(0)
    y = b.double()-b.double().mean(0)
    return float((x.T@y).square().sum()/((x.T@x).norm()*(y.T@y).norm()).clamp_min(1e-10))


def effective_rank(x):
    y = x.double()-x.double().mean(0)
    eig = torch.linalg.eigvalsh(y.T@y).clamp_min(0)
    p = eig/eig.sum().clamp_min(1e-15)
    return float((-(p*p.clamp_min(1e-15).log()).sum()).exp())


def entry_points(net):
    return dict(L3=net.blocks[2], L6=net.blocks[5], Read=net.feature_fusion, L9=net.blocks[8], L12=net.norm)


def capture(net, video, targets, sites, reader=None):
    """No target labels passed to the model. Store only a sparse spatial readout for two times."""
    if video.shape[1] != 128 or targets.shape != (len(video), 2) or not (0 <= targets.min() and targets.max() < 128):
        raise ValueError('Expected two genuine frames inside the prefix')
    point, means, sparse = {}, defaultdict(list), {}
    handles = []
    def tap(name):
        def save(_, inputs, output):
            point[name] = output
        return save
    for name, module in entry_points(net).items():
        handles.append(module.register_forward_hook(tap(name)))
        sparse[name] = torch.zeros(len(video), 2, sites.shape[-1], 384, device=video.device)
    try:
        state = None
        for j, clip in enumerate(video.split(16, 1)):
            point.clear()
            out = net.stream_clip(clip, state)
            state = out['final_state']
            if not j:
                point['Read'] = point['L6']
            if set(point) != set(sparse):
                raise ValueError('Missing shared feature tap')
            means['S'].append(state[:, :1])
            ii, jj = torch.where(targets//16 == j)
            for name, x in point.items():
                z = x.reshape(len(video), 8, 196, 384)
                means[name].append(z.mean(2))
                sparse[name][ii, jj] = z[ii[:, None], ((targets[ii, jj]%16)//2)[:, None], sites[ii,jj]]
            if reader is not None:
                if j == 7:
                    # Read retired statistics BEFORE processing clip 8; H covers clips 1..4.
                    if reader.count != 4:
                        raise ValueError('Wrong retirement horizon')
                    history = reader.history()
                    h = torch.cat((history.mean.reshape(len(video), -1), history.mass.reshape(len(video), 1)), 1)
                reader.push(out['frame_outputs'][:, ::2].mean(2))
    finally:
        for handle in handles:
            handle.remove()
    vecs = {name: torch.cat(series, 1) for name, series in means.items()}
    if reader is not None:
        vecs['H'] = h
    return vecs, sparse


def describe(z):
    return torch.cat((z.mean(1), z.std(1, unbiased=False)), 1)


@torch.no_grad()
def study(net, batches, nfit, device, ef_head=None):
    summaries, patches = defaultdict(list), defaultdict(list)
    ef, masks, clips = [], [], []
    gen = torch.Generator().manual_seed(5503)
    for idx, samples in enumerate(batches):
        video = torch.stack([s['video'] for s in samples]).to(device)
        labels = torch.tensor([s['targets'] for s in samples], device=device)
        sites = torch.rand(len(video), 2, 196, generator=gen).argsort(-1)[..., :32].to(device)
        ref = torch.stack([s['mask'] for s in samples]).float().to(device)
        occ = F.avg_pool2d(ref, 8).flatten(2).gather(2, sites)
        masks.append(occ.cpu())
        ef.extend(s['ef'] for s in samples)
        reader = None if ef_head is None else ar_jc.Stream(ef_head, 'projected', ar_jc.positions(ef_head), balanced=False)
        pooled, token = capture(net, video, labels, sites, reader)
        for k in DEPTHS:
            summaries[k].append(describe(pooled[k]).cpu())
        for k, val in token.items():
            patches[k].append(val.cpu())
        if ef_head is not None:
            clips.append((pooled['L12'][:, -32:].cpu(), pooled['H'].cpu(),
                          pooled['S'][:, 3].cpu(), pooled['S'][:, 7].cpu()))
        if not idx % 32:
            print('C1 TRAIN', len(ef), flush=True)

    y = torch.tensor(ef, device=device)
    target = torch.cat(masks).to(device).flatten()
    vectors = {k:torch.cat(v).to(device) for k, v in summaries.items()}
    out = {}
    for k in DEPTHS:
        z = vectors[k]
        metrics, wf, _ = ridge(z, y, nfit)
        row = dict(ef=metrics, effective_rank=effective_rank(z[nfit:]),
                   cka_to_exit=cka(z[nfit:], vectors['L12'][nfit:]))
        if k in patches:
            x = torch.cat(patches[k]).reshape(-1,384).to(device)
            seg, ws, _ = ridge(x, target, nfit*2*32)
            row.update(patch_occupancy=seg, channel_overlap=[
                float(F.cosine_similarity(w, ws, dim=0).abs()) for w in wf.chunk(2)])
        out[k] = row
    if clips:
        from tools.ar_rolling_stats import paired
        c, h, incoming, current = [torch.cat(v).to(device) for v in zip(*clips)]
        c = describe(ef_head.project(c))
        report, preds = {}, {}
        for name, extra in [('C', []), ('CH', [h]), ('CS4', [incoming]), ('CHS4', [h, incoming]),
                            ('CHS8', [h, current])]:
            report[name], _, pred = ridge(torch.cat([c]+extra, 1), y, nfit)
            preds[name] = (pred-y[nfit:]).abs().cpu().numpy()
        for a, b in [('CH','C'), ('CS4','C'), ('CHS4','CH'), ('CHS8','CH')]:
            report[a+'-'+b] = paired(preds[a], preds[b])[0].tolist()
        out['readout'] = report
    return out


def groups_for(backbone):
    return {k: [p for p in m.parameters() if p.requires_grad] for k,m in {
        'L1_3': backbone.blocks[:3], 'L4_6': backbone.blocks[3:6], 'Read': backbone.feature_fusion,
        'Write': backbone.memory, 'L7_9': backbone.blocks[6:9], 'L10_12': backbone.blocks[9:12]}.items()}


def losses(net, samples):
    if any(s['ef'] is None or len(s['targets'])!=2 or len(s['video'])!=128 for s in samples):
        raise ValueError('Both tasks on identical real W128 required')
    return torch.stack(js.parts(samples, *js.forward(net, samples)))


def direction(net, groups, samples):
    """Two task gradients at the same point, over identical TRAIN patients."""
    params = [p for sub in groups.values() for p in sub]
    if len(params)!=len({id(p) for p in params}) or not all(groups.values()):
        raise ValueError('Layer inventory error')
    result = {k:[torch.zeros_like(p) for p in params] for k in ('ef','seg')}
    for i in range(0,len(samples),2):
        pair = samples[i:i+2]
        e, s = losses(net, pair).unbind()
        for name, value in [('ef',e),('seg',s)]:
            raw = torch.autograd.grad(value, params, retain_graph=name=='ef')
            for buf,g in zip(result[name],raw,strict=True):
                buf.add_(g.detach(), alpha=len(pair)/len(samples))
    out = {}
    offset = 0
    for name, values in groups.items():
        out[name] = {task:g[offset:offset+len(values)] for task,g in result.items()}
        offset += len(values)
    return out


def dot(x, y):
    return torch.stack([(a*b).sum() for a,b in zip(x,y,strict=True)]).sum()


@torch.no_grad()
def trial(params, grad, score, rms=1e-5):
    """Apply an equal-RMS first-order step and restore the exact starting tensors."""
    norm = float(dot(grad,grad).sqrt())
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError('Invalid group gradient')
    factor = -rms*math.sqrt(sum(p.numel() for p in params))/norm
    original = [p.detach().clone() for p in params]
    try:
        for p,g in zip(params,grad,strict=True):
            p.add_(g, alpha=factor)
        return score().detach().clone()
    finally:
        for p,val in zip(params,original,strict=True):
            p.copy_(val)


def transfer(net, batches, name):
    """Out-of-batch finite steps, not in-sample gradient cosine alone."""
    if net.training:
        raise ValueError('Deterministic evaluation mode required')
    groups = groups_for(net.backbone)
    out = []
    for i, (train, verify) in enumerate(batches):
        if {s['patient'] for s in train} & {s['patient'] for s in verify}:
            raise ValueError('Update and verification patients must be disjoint')
        grads = direction(net, groups, train)
        @torch.no_grad()
        def score():
            parts = [losses(net, verify[j:j+4])*len(verify[j:j+4]) for j in range(0,len(verify),4)]
            return torch.stack(parts).sum(0)/len(verify)
        initial = score()
        if not torch.all(initial > 0):
            raise ValueError('Degenerate out-of-batch loss')
        for part, ps in groups.items():
            g = grads[part]
            ef = dot(g['ef'], g['ef']).sqrt()
            seg = dot(g['seg'], g['seg']).sqrt()
            row = dict(source=name, block=part, batch=i, cosine=float(dot(g['ef'],g['seg'])/(ef*seg)),
                ef_norm=float(ef/4.), seg_norm=float(seg/.08), before_ef=float(initial[0]),
                before_seg=float(initial[1]))
            for task, grad in g.items():
                delta = 100*(trial(ps,grad,score)-initial)/initial
                row.update({task+'_to_'+other:float(delta[j]) for j,other in enumerate(('ef','seg'))})
            out.append(row)
        torch.testing.assert_close(score(), initial, rtol=0, atol=0)
        if not i%4:
            print('C2 TRAIN',name,i+1,flush=True)
    return out


def transfer_stats(data):
    result = defaultdict(dict)
    for source, block in sorted({(r['source'], r['block']) for r in data}):
        rows = [r for r in data if r['source']==source and r['block']==block]
        stats = dict(pairs=len(rows))
        for k in ('cosine','ef_norm','seg_norm','ef_to_ef','ef_to_seg','seg_to_ef','seg_to_seg'):
            x = np.array([r[k] for r in rows])
            if not np.isfinite(x).all():
                raise ValueError('Non-finite transfer')
            rng = np.random.default_rng(553)
            dist = x[rng.integers(0,len(x),(5000,len(x)))].mean(1)
            stats[k] = dict(mean=float(x.mean()), median=float(np.median(x)),
                            negative_fraction=float((x<0).mean()), ci=np.percentile(dist,[2.5,97.5]).tolist())
        result[source][block] = stats
    return dict(result)
