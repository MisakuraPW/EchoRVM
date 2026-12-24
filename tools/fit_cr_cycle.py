"""Orient the B2 phase coordinate from the two annotated frames of TRAIN patients."""
from copy import copy
import torch
from research_pipeline import ar_jo, ar_t6
from research_pipeline.artifacts import digest


def fit(z, area):
    """Paired contrasts remove constant patient size and image-specific offsets."""
    if z.ndim != 3 or z.shape[1] != 2 or area.shape != z.shape[:2] or (area <= 0).any():
        raise ValueError('Need paired TRAIN areas')
    x = (z[:, 1]-z[:, 0]).double()
    y = (area[:, 1].double().log()-area[:, 0].double().log())
    gram = x.T @ x
    ridge = .1*gram.trace()/gram.shape[1]
    if not ridge > 0 or not torch.isfinite(gram).all():
        raise ValueError('No paired shape variation')
    weight = torch.linalg.solve(gram+ridge*torch.eye(len(gram), dtype=gram.dtype), x.T @ y)
    scale = (y.abs().median()/2).clamp_min(.08)
    u = (weight/scale).float()
    return dict(weight=u.tolist(), bias=float(-z.float().mean((0, 1)) @ u),
                log_area_unit=float(scale), ridge=float(ridge), pairs=len(x))


def score(axis, z, area):
    q = z.float() @ torch.tensor(axis['weight']) + axis['bias']
    change = area[:, 1].double().log()-area[:, 0].double().log()
    pred = (q[:, 1]-q[:, 0])*axis['log_area_unit']
    if not torch.isfinite(q).all() or not torch.isfinite(change).all():
        raise ValueError('Invalid paired orientation')
    return dict(pairs=len(area), order=float((change*pred > 0).float().mean()),
                log_contrast_mae=float((change-pred).abs().mean()),
                constant_mae=float(change.abs().mean()), clip_fraction=float((q.abs()>5).float().mean()))


@torch.no_grad()
def collect(net, ds, count, skip=0):
    if not ds.train:
        raise ValueError('Only TRAIN annotations may fit or audit the phase axis')
    ids = [i for i, (_, labels, _, _) in enumerate(ds.records)
           if len(labels)==2 and labels[0]//2 != labels[1]//2][skip:skip+count]
    if len(ids) != count:
        raise ValueError('Insufficient phase pairs')
    bank = []
    areas = []
    for j in range(0, len(ids), 12):
        batch = [ar_jo.sample(ds, i, 0, True, ds.records[i][1], None) for i in ids[j:j+12]]
        order = sorted(range(len(batch)), key=lambda i: -len(batch[i]['video']))
        state = None
        values = {}
        for start in range(0, len(batch[order[0]]['video']), 16):
            active = [r for r in order if len(batch[r]['video'])>start]
            x = torch.stack([batch[r]['video'][start:start+16] for r in active]).to(next(net.parameters()).device)
            out = net.backbone.stream_clip(x, None if state is None else state[:len(active)])
            state = out['final_state']
            for k, i in enumerate(active):
                for a, f in enumerate(batch[i]['targets']):
                    if start <= f < start+16:
                        values[i,a] = out['features'][k, (f-start)//2].mean(0)
        bank.append(torch.stack([values[i,a] for i in range(len(batch)) for a in range(2)]).cpu())
        areas.extend(row['mask'].sum((-2,-1)) for row in batch)
    return torch.cat(bank).reshape(count, 2, 384), torch.stack(areas), digest([ds.records[i][0] for i in ids])


def cohorts(smoke):
    return (8, 4) if smoke else (768, 192)


def reference(cfg, smoke):
    stage = cfg['stages'][0]
    exp = ar_t6.build(cfg, stage, stage['source'], 'cuda')
    exp.model.eval()
    train = exp.train.base
    train.aug = None
    n, m = cohorts(smoke)
    # The smoke training set has four cases; extend TRAIN only for this calibration.
    if len(train) < n+m:
        js = ar_jo.js
        em = js._load_manifest(cfg['data']['ef_recipe']['data']['manifest'])
        sm = js._load_manifest(cfg['data']['seg_recipe']['data']['coverage_manifest'])
        train = js.Union(sm, em, 'train', 42, limit=32)
    z, a, panel = collect(exp.model, train, n)
    axis = fit(z, a)
    z, a, check = collect(exp.model, train, m, n)
    return dict(axis=axis, fit_hash=panel, eval_hash=check, before=score(axis, z, a),
                cohort='Separate TRAIN slices for axis fit and orientation check, both used by JO. '
                       'Not independent test cases; not a dense ground-truth phase estimate.')


def check(exp, smoke, cal):
    ds = copy(exp.train.base)
    ds.aug = None
    n, m = cohorts(smoke)
    if smoke and len(ds) < n+m:
        return dict(smoke=True)
    z, a, key = collect(exp.model, ds, m, n)
    if key != cal['eval_hash']:
        raise ValueError('Phase panel drift')
    writer = exp.model.backbone.motion_writer
    if (not torch.equal(writer.axis.cpu(), torch.tensor(cal['axis']['weight']))
            or float(writer.bias) != cal['axis']['bias']):
        raise ValueError('Unexpected phase coordinate change')
    return score(cal['axis'], z, a)
