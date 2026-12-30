"""Independent EchoNSTE-MI LP-FT arm. Only the linear initialization changes."""
import argparse
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.unified_cr import bind, core, data, digest, load, read, source

NAME = 'EchoNSTE-MI'
TASK = 'NSTEMI'


def fit_affine(features, y):
    x = np.asarray(features, dtype=np.float64)
    assert x.shape == (len(y), 384) and set(y) == {0, 1} and np.isfinite(x).all()
    center = x.mean(axis=0)
    scale = np.sqrt(np.mean(np.sum((x - center)**2, axis=1)))
    assert np.isfinite(scale) and scale > 0
    z = (x - center) / scale
    solver = LogisticRegression(C=1., fit_intercept=True, solver='lbfgs',
                                class_weight=None, max_iter=1000, tol=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        solver.fit(z, y)
    w = solver.coef_[0] / scale
    b = solver.intercept_[0] - center @ w
    expected = solver.decision_function(z)
    np.testing.assert_allclose(x @ w + b, expected, atol=1e-9)
    return w, b, expected, float(scale)


@torch.no_grad()
def initialize(model, cases):
    start = time.monotonic()
    model.eval()
    descriptors, labels = [], []
    for i, case in enumerate(cases):
        values = {r['cls'][TASK] for r in case}
        assert len(values) == 1 and len({r['case'] for r in case}) == 1
        labels.append(values.pop())
        descriptors.append(torch.cat([core.trajectory(model, r, 0)[0] for r in case]))
        if (i+1) % 100 == 0:
            print('TRAIN descriptors', i+1, flush=True)
    x = torch.stack([v.mean(0) for v in descriptors])
    w, b, ref, scale = fit_affine(x.cpu().numpy(), labels)
    head = model[TASK]
    head.weight.copy_(torch.as_tensor(w).view(1, -1))
    head.bias.fill_(float(b))
    actual = torch.stack([head(v).mean() for v in descriptors])
    np.testing.assert_allclose(actual.cpu().numpy(), ref, atol=1e-4, rtol=1e-5)
    # Check gradients on detached per-view descriptors with training precision.
    with torch.enable_grad():
        v = torch.cat(descriptors).detach().requires_grad_()
        with torch.autocast(v.device.type, dtype=torch.bfloat16):
            logits = torch.nn.functional.linear(v, head.weight.detach(), head.bias.detach()).float().flatten().split([len(t) for t in descriptors])
            pred = torch.stack([t.mean() for t in logits])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(pred, pred.new_tensor(labels))
        grad, = torch.autograd.grad(loss, v)
        assert torch.isfinite(grad).all() and grad.norm() > 0
    return dict(cases=len(cases), views=sum(map(len, descriptors)), scale=scale,
                equivalence_max=float(np.abs(actual.cpu().numpy()-ref).max()),
                grad_norm=float(grad.norm()), train_bce_bf16=float(loss.detach()),
                seconds=time.monotonic()-start)


def metrics(stats):
    c = stats[TASK]
    assert c['n'] == stats['joint_loss']['n']
    return dict(n=c['n'], auc=c['auc'], acc=c['accuracy'], bce=.693*stats['joint_loss']['mean'])


def qualifies(new, old):
    a = new['auc'] - old['auc']
    b = new['bce'] - old['bce']
    return (a >= .020-1e-12 and b <= .01+1e-12) or (b <= -.03+1e-12 and a >= 0)


def baseline(u, stamp, summary):
    d = u/'base'/NAME/'result'
    plan, lock = read(d/'plan.json'), read(d/'VAL_LOCK.json')
    assert not plan['smoke'] and plan['name'] == NAME and plan['split'] == summary
    assert plan['unified'] == lock['pretraining'] == stamp and digest(plan) == lock['identity']
    choice = lock['finetuning']
    report = read(d/('ft_%04d.json' % choice['epoch']))
    assert report['val']['joint_loss']['mean'] == choice['score']
    return metrics(report['val']), core.file_hash(d/'VAL_LOCK.json')


def run(u, dest, smoke, *, anchor_cls=None):
    assert __debug__ and not dest.resolve().is_relative_to(u.resolve())
    stamp = source(u)
    assert core.file_hash(core.ZERO) == core.SHA
    splits = data.cohorts(NAME)
    summary = data.summary(splits)
    assert digest([r['key'] for r in splits['train']]) == read(u/'ssl/result/plan.json')['split'][NAME]
    assert [summary[s]['cases'] for s in data.SPLITS] == [579, 68, 74]
    prior, ref = (None, None) if smoke else baseline(u, stamp, summary)
    root = dest/('smoke' if smoke else 'formal')
    d, c = root/'result', root/'ckpt'
    for folder in (d, c):
        folder.mkdir(parents=True, exist_ok=True)
    plan = dict(name=NAME, arm='MI-LPFT', unified=stamp, split=summary, smoke=smoke,
                seed=42, train_only='case mean, center, RMS row norm, L2 C=1, intercept',
                selection='min VAL joint_loss, earliest', baseline_lock=ref,
                code=[core.file_hash(p) for p in (__file__, core.__file__, data.__file__)])
    if anchor_cls is not None:
        plan.update(arm='MI-Anchor', train_only=anchor_cls.protocol())
        plan['code'].append(core.file_hash(sys.modules[anchor_cls.__module__].__file__))
    bind(d/'plan.json', plan)
    identity = digest(plan)
    if (d/'DONE.json').exists():
        assert read(d/'DONE.json')['identity'] == identity
        return

    def groups(split):
        assert not smoke or split == 'train'
        if split == 'test':
            assert read(d/'VAL_LOCK.json')['identity'] == identity
        cases = core.cases(NAME, splits[split])
        assert len(cases) == summary[split]['cases']
        if smoke:
            cases = [g for y in (0, 1) for g in [t for t in cases if t[0]['cls'][TASK] == y][:4]]
        for case in cases:
            for r in case:
                r['pixels'] = data.video(r)
        return cases

    core.cv2.setNumThreads(1)
    net, _, _ = core.load_final_model(core.ZERO, {}, 42)
    net.load_state_dict(load(u/'ssl/ckpt/epoch_0400.pt', stamp['sha'], stamp['identity'], 400))
    torch.manual_seed(42)
    model = core.heads(net, NAME)
    train = groups('train')
    # Always capture the public weights before core.train restores a resume.
    anchor = anchor_cls(model['backbone'],len(train)) if anchor_cls is not None else None
    if anchor is None and not (c/'ft_resume.pt').exists():
        report = initialize(model, train)
        core.save(d/'initialization.json', report)
        print('initialization', report, flush=True)
    val = train if smoke else groups('val')
    best = core.train(model, train, val, root, smoke, identity, **({} if anchor is None else dict(anchor=anchor)))
    evidence = dict(identity=identity, pretraining=stamp, finetuning=best)
    if not smoke:
        rows = [read(path) for path in sorted(d.glob('ft_*.json'))]
        selected = min(rows, key=lambda row: row['val']['joint_loss']['mean'])
        assert selected['epoch'] == best['epoch']
        fresh = metrics(selected['val'])
        assert fresh['n'] == prior['n'] == 68
        evidence.update(val=fresh, baseline_val=prior, candidate=qualifies(fresh, prior))
        if anchor is not None:
            evidence['candidate'] = anchor.qualifies(fresh,prior)
        bind(d/'VAL_LOCK.json', evidence)
        model.load_state_dict(load(c/'ft_selected.pt', best['sha'], identity, best['epoch']))
        evidence['TEST'] = metrics(core.evaluate(model, groups('test')))
        assert evidence['TEST']['n'] == 74
    core.save(d/'DONE.json', evidence)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('unified', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('mode', choices=('smoke', 'run'))
    args = parser.parse_args()
    run(args.unified, args.dest, args.mode == 'smoke')
