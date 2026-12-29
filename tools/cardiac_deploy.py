"""Optional second selection on one C-Equal trajectory; never refit the backbone."""
import argparse
from math import fsum, isfinite
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cardiac_equal as equal
from tools.unified_cr import bind, core, data, digest, load, read, source

NAME = equal.NAME
TASKS = ('ASD', 'PAH')


def protocol():
    return dict(code=core.file_hash(__file__), width=3, min_gain=.015,
                select='earliest max trailing mean of ASD and PAH AUC; last epoch only')


def auc(metrics):
    values = {k: metrics[k]['auc'] for k in TASKS}
    assert all(isfinite(v) and 0 <= v <= 1 for v in values.values())
    return values


def improves(new, old):
    changes = [new[k]-old[k] for k in TASKS]
    return min(changes) >= 0 and fsum(changes)/2 >= .015-1e-12


def window(rows):
    assert len(rows) == 3
    return fsum(x for row in rows for x in auc(row['val']).values())/6


def observe(path, state, report):
    e = report['epoch']
    if e < 3:
        return
    rows = [read(path/'result'/f'ft_{i:04d}.json') for i in (e-2, e-1)]
    last = rows[-1].get('deploy')
    assert (last is None) == (e == 3)
    score = window(rows+[report])
    if last is None or score > last['score']+1e-12:
        # Never overwrite the file pointed to by the last resumable epoch.
        slot = 0 if last is None else 1-last['slot']
        out = path/'ckpt'/f'window_{slot}.pt'
        core.save(out, dict(model=state['model'], epoch=e, identity=state['identity']))
        last = dict(slot=slot, score=score, epoch=e, sha=core.file_hash(out))
    report['deploy'] = last


def selection(history, main):
    assert [r['epoch'] for r in history] == list(range(1,len(history)+1))
    ranked = [(window(history[i-3:i]), i) for i in range(3,len(history)+1)]
    peak = max(v for v, _ in ranked)
    score, epoch = next(pair for pair in ranked if pair[0] >= peak-1e-12)
    chosen = history[-1]['deploy']
    assert (chosen['score'], chosen['epoch']) == (score, epoch)
    a, b = auc(history[epoch-1]['val']), auc(history[main-1]['val'])
    return dict(enabled=epoch != main and improves(a,b), main_epoch=main,
                window=chosen, candidate_auc=a, main_auc=b)


def freeze(root, plan, lock, history):
    assert lock['identity'] == digest(plan) and plan['deploy'] == protocol()
    choice = selection(history, lock['finetuning']['epoch'])
    choice['parent'] = lock['identity']
    bind(root/'DEPLOY_SELECTION.json', choice)
    if not choice['enabled']:
        return
    win = choice['window']
    i = win['epoch']
    ckpt = root/'base'/NAME/'ckpt'/('window_%d.pt' % win['slot'])
    model = load(ckpt, win['sha'], lock['identity'], i)
    branch = root/'deploy/base'/NAME
    d, c = branch/'result', branch/'ckpt'
    for folder in (d, c):
        folder.mkdir(parents=True, exist_ok=True)
    new = dict(plan, arm='C-Deploy', select=protocol()['select'], selection=choice)
    bind(d/'plan.json', new)
    identity = digest(new)
    out = c/'ft_selected.pt'
    if not out.exists():
        core.save(out, dict(model=model, epoch=i, identity=identity))
    sha = core.file_hash(out)
    other = load(out, sha, identity, i)
    assert model.keys() == other.keys() and all(torch.equal(model[k], other[k]) for k in model)
    bind(d/'VAL_LOCK.json', dict(identity=identity, pretraining=lock['pretraining'],
         finetuning=dict(epoch=i, sha=sha, score=win['score'])))


def compare(u, root):
    choice = read(root/'DEPLOY_SELECTION.json')
    parent = root/'base'/NAME/'result'
    assert choice['parent'] == read(parent/'VAL_LOCK.json')['identity']
    if not choice['enabled']:
        return dict(enabled=False)
    branch = root/'deploy'
    path = branch/'base'/NAME
    d = path/'result'
    plan, lock = read(d/'plan.json'), read(d/'VAL_LOCK.json')
    assert plan['selection'] == choice and digest(plan) == lock['identity']
    assert source(u) == lock['pretraining'] == plan['unified']
    win = lock['finetuning']
    assert win['epoch'] == choice['window']['epoch']
    if not (d/'DONE.json').exists():
        splits = data.cohorts(NAME)
        assert plan['split'] == data.summary(splits)
        net, _, _ = core.load_final_model(core.ZERO, {}, 42)
        model = core.heads(net, NAME)
        model.load_state_dict(load(path/'ckpt/ft_selected.pt', win['sha'], lock['identity'], win['epoch']))
        evidence = dict(lock)
        for split in ('val','test'):
            rows = splits[split]
            for row in rows:
                row['pixels'] = data.video(row)
            result = equal.evaluate(model, core.cases(NAME, rows), common=split=='val')
            assert result['joint_loss']['n'] == 47
            if split == 'val':
                assert auc(result) == choice['candidate_auc']
            evidence[split if split == 'val' else 'TEST'] = result
        core.save(d/'DONE.json', evidence)
        del net, model
    current = read(d/'DONE.json')
    assert current['identity'] == lock['identity'] and auc(current['val']) == choice['candidate_auc']
    dice = equal.spatial(u, branch, False)
    main = read(parent/'DONE.json')
    prior = read(root/'DONE.json')
    assert auc(main['val']) == choice['main_auc']
    def gate(ref, ref_dice):
        return improves(auc(current['val']), auc(ref)) and dice >= ref_dice-.003-1e-12
    vs_main = gate(main['val'], prior['val_complete224'])
    vs_v1 = gate(main['reference_val'], prior['reference_complete224'])
    return dict(enabled=True, val_complete224=dice, vs_equal=vs_main, vs_v1=vs_v1,
                replace=vs_main and vs_v1, base=core.file_hash(d/'DONE.json'),
                detail=core.file_hash(branch/'detail'/NAME/'result/DONE.json'))


def run(u, dest, mode):
    smoke = mode == 'smoke'
    equal.run(u, dest, smoke, None if smoke else sys.modules[__name__])
    if not smoke:
        root = dest/'formal'
        outcome = compare(u, root)
        bind(root/'DEPLOY_DONE.json', outcome)
        print(outcome, flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('unified', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('mode', choices=('smoke','run'))
    args = parser.parse_args()
    run(args.unified, args.dest, args.mode)
