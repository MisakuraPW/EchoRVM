"""C-Equal: change only the TRAIN coefficient of PAH, then run SpatialExit."""
import argparse
from collections import Counter, defaultdict
from math import fsum
import os
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cohort_detail as detail
from tools.unified_cr import bind, core, data, digest, load, read, source

NAME = 'CardiacNet'


def audit(train):
    weights, labels = [], []
    counts = Counter()
    for case in train:
        tasks = {k for r in case for k in r['cls']}
        if any(m.any() for r in case for m in r['masks'].values()):
            tasks.add('seg')
        counts['+'.join(sorted(tasks))] += 1
        if 'PAH' in tasks:
            values = {r['cls']['PAH'] for r in case if 'PAH' in r['cls']}
            assert len(values) == 1
            labels.append(values.pop())
            weights.append(1 / len(tasks))
    total = fsum(weights)
    return dict(tasks=dict(counts), n=len(labels), coefficient=total/len(weights),
                total=total, positive=float(np.mean(labels)),
                old_weighted_positive=float(np.average(labels, weights=weights)))


def binary(pairs):
    if not pairs:
        return dict(n=0)
    y, z = np.array(pairs).T
    return dict(n=len(y), positive=int(y.sum()), acc=float(((z >= 0) == y).mean()),
                bce=float(np.mean(np.logaddexp(0, z)-y*z)),
                auc=float(roc_auc_score(y, z)) if len(set(y)) == 2 else None)


@torch.no_grad()
def evaluate(model, cases, common=False):
    stats = defaultdict(list)
    subset = defaultdict(list)
    model.eval()
    for group in cases:
        local = defaultdict(list)
        loss = core.example(model, group, 0, local)
        assert loss is not None and len(group) == 1
        stats['joint_loss'].append(loss.item())
        for k, values in local.items():
            stats[k].extend(values)
        if common:
            r = group[0]
            if r['records'][r['key']]['thw'][1:] == [600, 800]:
                for k in core.DIAG[NAME]:
                    subset[k].extend(local[k])
    out = {k: binary(v) if k in core.DIAG[NAME] else dict(n=len(v), mean=float(np.mean(v)))
           for k, v in stats.items() if v}
    if common:
        out['common600x800'] = {k: binary(subset[k]) for k in core.DIAG[NAME]}
    return out


def gate(now, old, dice, ref):
    return (now['PAH']['auc'] - old['PAH']['auc'] >= .020-1e-12
            and now['PAH']['bce'] - old['PAH']['bce'] <= .02+1e-12
            and now['ASD']['auc'] - old['ASD']['auc'] >= -.025-1e-12
            and dice-ref >= -.003-1e-12)


def spatial_val(root, parent):
    result = root/'detail'/NAME/'result'
    lock = read(result/'VAL_LOCK.json')
    plan = read(result/'plan.json')
    assert plan['source'] == parent and 'semantic' in plan
    assert not plan['smoke'] and lock['identity'] == digest(plan)
    assert lock['val'] == core.file_hash(result/'val.json')
    return read(result/'val.json')['complete224']['detail']['dice']


def fit(u, root, smoke, deploy=None):
    ssl = source(u)
    assert core.file_hash(core.ZERO) == core.SHA
    splits = data.cohorts(NAME)
    summary = data.summary(splits)
    assert digest([r['key'] for r in splits['train']]) == read(u/'ssl/result/plan.json')['split'][NAME]
    assert [summary[s]['cases'] for s in data.SPLITS] == [376, 47, 47]
    path = root/'base'/NAME
    d, c = path/'result', path/'ckpt'
    for folder in (d, c):
        folder.mkdir(parents=True, exist_ok=True)
    prior = u/'base'/NAME
    reference = None
    if not smoke:
        reference = read(prior/'result/VAL_LOCK.json')
        original = read(prior/'result/plan.json')
        assert original['cardiac_ce'] and original['split'] == summary and not original['smoke']
        assert reference['identity'] == digest(original) and reference['pretraining'] == ssl
        spatial_val(u, reference)

    def groups(split):
        assert not smoke or split == 'train'
        if split == 'test':
            assert read(d/'VAL_LOCK.json')['identity'] == identity
        cases = core.cases(NAME, splits[split])
        assert len(cases) == summary[split]['cases']
        for group in cases:
            for r in group:
                r['pixels'] = data.video(r)
        return cases

    train = groups('train')
    report = audit(train)
    assert report['tasks'] == {'ASD+PAH+seg': 103, 'ASD+PAH': 78, 'PAH+seg': 126, 'PAH': 69}
    plan = dict(arm='C-Equal', name=NAME, smoke=smoke, seed=42, split=summary, unified=ssl,
                reference=reference, cardiac_ce=True, train_audit=report, select='min VAL joint_loss',
                code=[core.file_hash(p) for p in (__file__, core.__file__, data.__file__, detail.__file__)])
    if deploy is not None:
        assert not smoke
        plan['deploy'] = deploy.protocol()
    bind(d/'plan.json', plan)
    identity = digest(plan)
    if (d/'DONE.json').exists():
        assert read(d/'DONE.json')['identity'] == identity
        return
    net, _, _ = core.load_final_model(core.ZERO, {}, 42)
    net.load_state_dict(load(u/'ssl/ckpt/epoch_0400.pt', ssl['sha'], ssl['identity'], 400))
    torch.manual_seed(42)
    model = core.heads(net, NAME)
    if smoke:
        train = train[:8]
    val = train if smoke else groups('val')
    print('TRAIN coefficients', report, flush=True)
    selected = core.train(model, train, val, path, smoke, identity, cardiac_ce=True,
                          pah_weight=report['coefficient'],
                          on_val=deploy.observe if deploy is not None else None)
    lock = dict(identity=identity, pretraining=ssl, finetuning=selected)
    if smoke:
        bind(d/'TRAIN_CHECK.json', lock)
        return
    history = [read(f) for f in sorted(d.glob('ft_*.json'))]
    assert min(history, key=lambda r: r['val']['joint_loss']['mean'])['epoch'] == selected['epoch']
    bind(d/'VAL_LOCK.json', lock)
    if deploy is not None:
        deploy.freeze(root, plan, lock, history)
    evidence = dict(lock)
    for key, base, info in [('reference_val', prior, reference), ('val', path, lock)]:
        best = info['finetuning']
        model.load_state_dict(load(base/'ckpt/ft_selected.pt', best['sha'], info['identity'], best['epoch']))
        scores = evaluate(model, val, common=True)
        assert abs(scores['joint_loss']['mean']-best['score']) < 1e-5
        evidence[key] = scores
    evidence['TEST'] = evaluate(model, groups('test'))
    assert evidence['TEST']['joint_loss']['n'] == 47
    core.save(d/'DONE.json', evidence)


def spatial(u, root, smoke):
    detail.run(argparse.Namespace(name=NAME, source=root/'base', dest=root/'detail',
                                  mode='smoke' if smoke else 'run', unified=None, equal_source=u,
                                  stable=None, semantic=True, temporal=None, field=False))
    if smoke:
        return
    base = root/'base'/NAME/'result'
    result = root/'detail'/NAME/'result'
    for k, sha in read(result/'DONE.json').items():
        assert core.file_hash(result/(k+'.json')) == sha
    assert read(result/'test.json')['counts']['cases'] == 47
    return spatial_val(root, read(base/'VAL_LOCK.json'))


def run(u, dest, smoke, deploy=None):
    assert __debug__ and not dest.resolve().is_relative_to(u.resolve())
    core.cv2.setNumThreads(1)
    root = dest/('smoke' if smoke else 'formal')
    fit(u, root, smoke, deploy)
    new = spatial(u, root, smoke)
    if smoke:
        return
    base = root/'base'/NAME/'result'
    result = root/'detail'/NAME/'result'
    old = spatial_val(u, read(base/'plan.json')['reference'])
    scores = read(base/'DONE.json')
    decision = dict(candidate=gate(scores['val'], scores['reference_val'], new, old),
                    val_complete224=new, reference_complete224=old,
                    base=core.file_hash(base/'DONE.json'), detail=core.file_hash(result/'DONE.json'))
    bind(root/'DONE.json', decision)
    print(decision, flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('unified', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('mode', choices=['smoke', 'run'])
    args = parser.parse_args()
    run(args.unified, args.dest, args.mode == 'smoke')
