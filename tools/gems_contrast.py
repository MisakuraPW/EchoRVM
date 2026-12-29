"""G-Contrast: TRAIN-only supervision of the two-view EF half-difference."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cohort_detail, gems_biplane as bi, gems_stable as stable
from tools.unified_cr import bind, core, data, digest, private_cache, read, source

NAME = stable.NAME
VIEWS = ('A2CH', 'A4CH')


def proxy(y, r2, r4):
    return (100-y)*(r4*r4-r2*r2)/(r4*r4+r2*r2)


def targets(train, index, cycles, ef, masks):
    groups = {r['key']: r['group'] for r in train}
    pairs = {}
    for record in cycles:
        views = record['views']
        if set(views) != set(VIEWS):
            continue
        keys = [views[v]['cine'] for v in VIEWS]
        if not any(k in groups for k in keys):
            continue
        assert all(k in groups for k in keys) and groups[keys[0]] == groups[keys[1]]
        if not record['has_consistent_ef'] or not record['mask_check_all']:
            continue
        y = float(ef[record['source_row0']])
        if not 0 <= y <= 100:
            continue
        ratios = []
        for view, k in zip(VIEWS, keys):
            assert index[k]['view'] == view
            fit = index[k]['outputs']['224']['fit_yxhw']
            ed, es = [bi.shape(masks[views[view][t]['target_row0']] > 0, fit)[0]
                      for t in ('ED', 'ES')]
            if min(ed, es) > 0:
                ratios.append(es/ed)
        if len(ratios) == 2:
            assert record['key'] not in pairs
            pairs[record['key']] = (*keys, float(proxy(y, *ratios)))
    return pairs


class Contrast:
    def __init__(self, pairs):
        self.pairs = pairs
        self.protocol = dict(arm='G-Contrast', count=len(pairs), weight=.25, beta_pp=2.,
                             target_sha=digest(list(pairs.items())),
                             code=[core.file_hash(p) for p in (__file__, bi.__file__)])

    def __call__(self, error, cycle, predictions):
        if cycle not in self.pairs:
            return error
        a, b, d = self.pairs[cycle]
        assert predictions.keys() == {a, b}
        half = (predictions[a].float()-predictions[b].float())*.5
        # The caller divides the cycle mean by four before combining tasks.
        return error + .25*F.smooth_l1_loss(half, half.new_tensor(d), beta=2.)

    @torch.no_grad()
    def panel(self, model, train):
        rows = {r['key']: r for r in train}
        entries = list(self.pairs.values())
        subset = np.random.default_rng(42).permutation(len(entries))[:24]
        estimates, references = [], []
        for i in subset:
            a, b, d = entries[i]
            preds = []
            for k in (a, b):
                # Only image data, no annotation-dependent frame selection.
                r = dict(pixels=core.video(rows[k]), masks={})
                preds.append(core.trajectory(model, r, 0)[1].item())
            estimates.append((preds[0]-preds[1])/2)
            references.append(d)
        x, y = map(np.asarray, (estimates, references))
        return dict(n=len(x), seed=42, abs_p=float(abs(x).mean()), mae=float(abs(x-y).mean()),
                    zero_mae=float(abs(y).mean()), corr=float(np.corrcoef(x,y)[0,1])
                    if x.std() and y.std() else None,
                    percentiles=[5,25,50,75,95],
                    p=np.percentile(x,[5,25,50,75,95]).tolist(),
                    d=np.percentile(y,[5,25,50,75,95]).tolist())


def gate(new, old):
    direct = old['direct']-new['direct']
    fusion = old['fusion']-new['fusion']
    return (new['native'] >= old['native']-.0015-1e-12 and
            ((fusion >= .20-1e-12 and direct >= -.10-1e-12) or
             (direct >= .30-1e-12 and fusion >= -.05-1e-12)))


def val_summary(root, parent, contrast):
    def locked(d):
        lock = read(d/'VAL_LOCK.json')
        plan = read(d/'plan.json')
        assert digest(plan) == lock['identity'] and not plan.get('smoke')
        assert core.file_hash(d/'val.json') == lock['val']
        return plan, lock, read(d/'val.json')

    sp, sl, _ = locked(root/'stable/result')
    assert sp['parent'] == parent and ('contrast' in sp) == contrast
    dp, dl, seg = locked(root/'detail'/NAME/'result')
    bp, _, ef = locked(root/'bi')
    assert dp['source'] == bp['source'] and dp['source']['finetuning'] == sl
    assert bp['exit_lock'] == dl and ef['n'] == 20
    branch = 'detail' if bp['detail'] else 'parent'
    return dict(native=seg['native'][branch]['dice'], branch=branch,
                direct=ef['direct']['mae'], fusion=ef['fusion']['mae'])


def verify(d):
    files = read(d/'DONE.json')
    assert {'VAL_LOCK','val','test','plan'} <= files.keys()
    for name, sha in files.items():
        assert core.file_hash(d/(name+'.json')) == sha
    return core.file_hash(d/'DONE.json')


def run(u, private, dest, mode):
    assert __debug__ and not dest.resolve().is_relative_to(u.resolve())
    smoke = mode == 'smoke'
    private_cache(private)
    core.cv2.setNumThreads(1)
    stamp = source(u)
    base = u/'base'
    parent = read(base/NAME/'result/VAL_LOCK.json')
    assert parent['pretraining'] == stamp
    prior = None if smoke else val_summary(u, parent, False)
    train = data.cohorts(NAME)['train']
    keys = {r['key'] for r in train}
    index = {r['key']: r for r in data.lines(data.PRIVATE/'index.jsonl') if r['key'] in keys}
    t = data.PRIVATE/'targets'
    pairs = targets(train, index, data.lines(t/'cycles.jsonl'),
                    np.load(t/'ef_pct.npy', mmap_mode='r'), np.load(t/'masks224.npy', mmap_mode='r'))
    assert len(pairs) == 161
    aux = Contrast(pairs)
    root = dest/('preflight' if smoke else 'formal')
    root.mkdir(parents=True, exist_ok=True)
    bind(root/'protocol.json', dict(parent=parent, mode=mode, reference=prior, aux=aux.protocol,
         code=[core.file_hash(p) for p in (core.__file__, data.__file__, stable.__file__, cohort_detail.__file__)]))
    args = dict(mode=mode, unified=u, private=private, source=base)
    stable.run(argparse.Namespace(**args, dest=root/'stable', contrast=aux))
    sd = root/'stable/result'
    if not smoke:
        verify(sd)
    extra = dict(**args, stable=root/'stable/smoke' if smoke else root/'stable', contrast_check=smoke)
    cohort_detail.run(argparse.Namespace(**extra, dest=root/'detail', name=NAME, field=False,
                                         semantic=False, temporal=None))
    dd = root/'detail'/NAME/'result'
    if not smoke:
        verify(dd)
    bd = root/'bi'
    if not (bd/'DONE.json').exists():
        bi.run(argparse.Namespace(**extra, detail=root/'detail', dest=bd))
    if not smoke:
        seals = [verify(d) for d in (sd, dd, bd)]
        assert read(sd/'test.json')['joint_loss']['n'] == 21
        assert read(dd/'test.json')['counts']['cases'] == read(bd/'test.json')['n'] == 21
        new = val_summary(root, parent, True)
        decision = dict(val=new, reference_val=prior, candidate=gate(new, prior), seals=seals)
        bind(root/'DONE.json', decision)
        print(decision)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('unified', 'private', 'dest'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('mode', choices=('smoke','run'))
    args = parser.parse_args()
    run(args.unified, args.private, args.dest, args.mode)
