"""T1: EShift and EPair train only JOD C0, against locked JR. No SSL or segmentation training."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_t1 as t1, ar_jm, ar_je, ar_jc, ar_joint_stream as js
from research_pipeline.artifacts import file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_je as je, run_ar_jm as jm, run_ar_jn as jn
from tools.run_patch8_stage_a import read, lock_selection
from tools.report_ar_ec import rows
from utils.checkpoint import atomic_torch_save

ROOT = je.parent.FS / 'outputs_ar_t1'
JOD = '2f7952557b596ae23cf0ea724ae022c77772f0f16698e9d08fd4369439f42c7e'
SYSTEMS = ('JR', *t1.ARMS)


class Shifted(je.Prefix):
    def __init__(self, cases, cap, aug=None, *, fixed=None):
        super().__init__(cases, cap, aug)
        self.starts = [t1.offset(c) if fixed is None else fixed for c in cases]
        if any(s < 0 or s + 16 * n > c['frames']
               for s, n, c in zip(self.starts, self.lengths, cases, strict=True)):
            raise ValueError('Offset would change exposure')

    def __getitem__(self, i):
        c = self.cases[i]
        if Path(c['path']).stat().st_mtime_ns != c['source_mtime_ns']:
            raise ValueError('Source changed')
        seed = int(je._rng(42, 'JE', c['patient']).integers(2**32))
        return je.frames(c, self.starts[i], 16 * self.lengths[i], self.aug, seed)

    def audit(self):
        h = hashlib.sha256()
        for c, s, n in zip(self.cases, self.starts, self.lengths, strict=True):
            h.update(json.dumps([c['patient'], s, n]).encode())
        return dict(sha256=h.hexdigest(), shifted=sum(s > 0 for s in self.starts),
                    histogram=np.bincount(self.starts, minlength=16).tolist(),
                    clips=sum(self.lengths), reads=sum(n - 3 for n in self.lengths))


def plan(tag, smoke):
    cfg, p, path, bundle = jn.plan(tag, smoke)
    if p['sha256'] != JOD or p['source'] != 'JOD':
        raise ValueError('T1 is pinned to pre-JA JOD')
    del p['rho_lr']
    p['code'].extend(file_hash(f) for f in (__file__, t1.__file__, jn.__file__, js.__file__))
    p.update(training='Frozen JOD; full retired JA mass; AdamW C0 1e-5 wd .01 clip1 FP32 seed42 batch32',
             views='0 clean and deterministic uniform 1..min(15,n-K) or 0 when no slack, JA A4 seed; K=16*min(12,n//16)',
             EShift='JA alternating phases; each case mean L1 pp on observed mature reads',
             EPair='both views per patient: mean L1 pp + .10 SmoothL1 between views at equal relative times, beta=1 pp',
             gate='vs JR: M128/instant/last_real at least one <=-.03 and all <=+.01; all first <=+.05; '
                  'under50/50plus M <=+.10/+.05. Eligible tie-break: lower instant then EShift.',
             stability='VAL only: n>=135, first 5 reports at s=0 and s=7; never selects weights')
    return cfg, p, path, bundle


def load_head(net, arm, ckpt, lock):
    path = ckpt / (arm + '.pt')
    if file_hash(path) != lock['sha256']:
        raise ValueError('Changed checkpoint')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if (saved['arm'], saved['source'], saved['epoch']) != (arm, JOD, lock['epoch']):
        raise ValueError('Incorrect head provenance')
    head = copy.deepcopy(net.ef).eval().requires_grad_(False)
    head.load_state_dict(saved['head'], strict=True)
    head.full_mass = True
    return head


def fit(net, tr, val, arm, dest, ckpt, protocol):
    head = copy.deepcopy(net.ef).requires_grad_(True)
    head.history_type.requires_grad_(False)
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=.01)
    history, best, bad = [], None, 0
    last = ckpt / (arm + '_last.pt')
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=False)
        if saved['protocol'] != protocol or saved['arm'] != arm:
            raise ValueError('Wrong T1 resume')
        head.load_state_dict(saved['head'])
        opt.load_state_dict(saved['opt'])
        history, best, bad = saved['history'], saved['best'], saved['bad']
    n = len(tr['lengths'])
    device = tr['target'].device
    for epoch in range(len(history) + 1, 2 if protocol['smoke'] else 17):
        if bad >= 5:
            break
        order, phase = je.epoch_order(n, epoch)
        start = time.perf_counter()
        total = 0.
        head.train()
        for step, ids in enumerate(order.split(32), 1):
            opt.zero_grad(set_to_none=True)
            loss = t1.objective(head, tr, ids, phase, arm)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            if step == 1 and (not norm > 0 or any(p.grad is None for p in params)):
                raise ValueError('Disconnected C0')
            opt.step()
            value = loss.detach().item()
            total += value * len(ids)
            if step == 1 or step % 80 == 0:
                print(arm, epoch, step, value, float(norm), flush=True)
        train_time = time.perf_counter() - start
        pred = je.predictions(head.eval(), val, 'all', device)
        row = je.metrics(pred, val['target'].cpu().numpy())
        if not np.isfinite(list(row.values())).all():
            raise ValueError('Invalid selection cohort')
        multiple = 2 if arm == 'EPair' else 1
        history.append(dict(epoch=epoch, loss=total/n, updates=step, patients=n, head_views=n*multiple,
                            reads=multiple*sum(k-3 for k in tr['lengths']),
                            augmented=n if multiple == 2 else int(phase.sum()),
                            order_sha=hashlib.sha256(order.numpy().tobytes()).hexdigest(),
                            train_seconds=train_time, seconds=time.perf_counter()-start, **row))
        print(arm, history[-1], flush=True)
        if best is None or row['M'] < best['M']:
            best = dict(epoch=epoch, M=row['M'], head=copy.deepcopy(head.state_dict()))
            bad = 0
        else:
            bad += 1
        atomic_torch_save(dict(protocol=protocol, arm=arm, head=head.state_dict(), opt=opt.state_dict(),
                               history=history, best=best, bad=bad), last)
        csv_rows(dest/(arm+'.csv'), history)
    csv_rows(dest/(arm+'.csv'), history)
    path = ckpt/(arm+'.pt')
    if not path.exists():
        atomic_torch_save(dict(source=JOD, epoch=best['epoch'], arm=arm, head=best['head']), path)
    lock = dict(epoch=best['epoch'], M=best['M'], epochs=len(history), sha256=file_hash(path))
    restored = load_head(net, arm, ckpt, lock)
    if any(not torch.equal(v, best['head'][key].to(device)) for key, v in restored.state_dict().items()):
        raise ValueError('Not the VAL best')
    if je.signature(restored) == je.signature(net.ef):
        raise ValueError('C0 did not change')
    return lock


def train(net, tr, va, aug, p, dest, ckpt):
    views = [je.Prefix(tr, 192), Shifted(tr, 192, aug)]
    runtime = je.tune(net, views[0])
    print('tune', runtime, flush=True)
    write_json(dest/'runtime.json', runtime)
    val = je.extract(net, [je.Prefix(va, 128)], runtime, 'val')
    cache = je.extract(net, views, runtime, 'train')
    reference = read(jn.jr.JA/'baseline.json')['train']
    if not p['smoke'] and any(cache['info'][k] != reference[k]
                              for k in ('n', 'real_clips', 'reads', 'views', 'bytes')):
        raise ValueError('Different exposure from JA')
    write_json(dest/'baseline.json', dict(val=val['info'], train=cache['info'], offsets=views[1].audit()))
    return {k: fit(net, cache, val, k, dest, ckpt, p) for k in t1.ARMS}


@torch.no_grad()
def mirror(net, heads, x):
    reference = ar_jm.Live(net)
    online = {k: ar_je.Online(h, 'all') for k, h in heads.items()}
    streams = {}
    for name, h in heads.items():
        model = copy.deepcopy(net)
        model.ef = h
        streams[name] = ar_jm.Live(model)
    worst = {}
    for clip in x.split(16, 1):
        masks, native = reference.encode(clip)
        for k, s in streams.items():
            seg, y = s.push(clip)
            pred = online[k].push(native.repeat_interleave(2, 1))
            if not torch.equal(masks, seg) or (pred is None) != (y is None):
                raise ValueError('Mask drift or premature read')
            if pred is not None:
                torch.testing.assert_close(pred, y, atol=1e-4, rtol=0)
                worst[k] = max(worst.get(k, 0.), float((pred-y).abs().max()))
    if len(worst) != len(heads) or any(s.storage() != 7940 for s in streams.values()):
        raise ValueError('Missing mature reads or unbounded state')
    return dict(max_abs_pp=worst, frames=x.size(1), mask_disagreements=0, live_bytes=7940)


def assemble(records, keep_rows, arms=t1.ARMS, compare_heads=False):
    systems = ('JR', *arms)
    lengths = np.array([n for _, n, _, _ in records])
    target = np.array([label for _, _, label, _ in records])
    y = {k: np.full((len(records), max(13, lengths.max()//16-3)), np.nan) for k in systems}
    table = []
    if len({r[0] for r in records}) != len(records):
        raise ValueError('Duplicate case')
    for i, (case, n, label, seq) in enumerate(records):
        count = n//16-3
        for k in systems:
            if len(seq[k]) != count:
                raise ValueError('Missing or padded read')
            y[k][i, :count] = seq[k]
        if keep_rows:
            table.extend(dict(case=case, nframes=n, target=label, end=64+16*t,
                              **{k: seq[k][t] for k in systems}) for t in range(count))
    full = {k: ar_jc.full_video(y, target, lengths, je.paired, ('JR', k)) for k in arms}
    contrasts = [(k, 'JR') for k in arms]
    if compare_heads:
        base, new = arms
        full[new+'-'+base] = ar_jc.full_video(y, target, lengths, je.paired, arms)
        contrasts.append((new, base))
    groups = {str(t): je.groups(dict(y, parent=y['JR']), target, t, contrasts)
              for t in (128, 192, 256)}
    return full, groups, table


@torch.no_grad()
def evaluate(net, heads, data, anchor, dest, split, locks, smoke, *, compare_heads=False,
             encode_heads=None, decide=t1.decide):
    if split not in ('val', 'test') or (split == 'test' and (smoke or
            not (dest/'decision.json').is_file() or read(dest/'TEST_LOCK.json')['heads'] != locks)):
        raise ValueError('Formal locks required')
    rows0, records = [], []
    start = time.perf_counter()
    for i in range(0, len(data), 8):
        batch = [data[j] for j in range(i, min(i+8, len(data)))]
        out, masks = t1.shared_batch(net, heads, batch, encode_heads=encode_heads)
        rows0.extend(js.rows_for(batch, out['JR'], masks))
        for j, sample in enumerate(batch):
            if sample['ef'] is not None:
                seq = {k: out[k][j].tolist() for k in ('JR', *heads)}
                records.append((jm.opaque(sample['patient']), sample['nframes'], sample['ef'], seq))
        if i % 128 == 0 or i+8 >= len(data):
            print(split, i+len(batch), len(data), round(time.perf_counter()-start, 1), flush=True)
    stats = js.reduce(rows0, anchor)[0]
    count = data.stats()
    sizes = (len(records), stats['ef128'], stats['patients'], stats['source_frames'])
    expected = (1279, 1131, 1288, 2576) if split == 'val' else (1267, 1104, 1276, 2552)
    if sizes != tuple(count[k] for k in ('ef', 'ef128', 'seg', 'targets')) or (not smoke and sizes != expected):
        raise ValueError('Coverage mismatch')
    full, groups, table = assemble(records, split == 'val', tuple(heads), compare_heads)
    report = dict(full_video=full, prefix_cohorts=groups, coverage=count, seconds=time.perf_counter()-start,
                  shared_seg={k: v for k, v in stats.items() if k.startswith('dice') or k in ('patients','source_frames')})
    if split == 'val':
        report['replay'] = jn.replay(table, [r for r in rows0 if r['view'] == 'seg'], smoke)
        if not smoke:
            for k in heads:
                if abs(groups['128']['all']['M'][k] - locks[k]['M']) > 1e-4:
                    raise ValueError('Locked M128 does not replay')
            csv_rows(dest/'val_ef.csv', table)
            lock_selection(dest/'decision.json', decide(full, groups['128'], tuple(heads)))
    write_json(dest/(split+'.json'), report)


def stability(net, heads, va, dest):
    """Auxiliary +7 shift, matched relative arrival times only. Not a second prediction input."""
    cases = [c for c in va if c['frames'] >= 135]
    cache = je.extract(net, [Shifted(cases, 128, fixed=7)], read(dest/'runtime.json'), 'val+7')
    original = {(r['case'], int(r['end'])): r for r in jm.table(dest/'val_ef.csv')}
    report = dict(n=len(cases), excluded=len(va)-len(cases))
    y = cache['target'].cpu().numpy()
    for k, h in dict(JR=net.ef, **heads).items():
        pred = je.predictions(h, cache, 'all')
        ref = np.array([[float(original[jm.opaque(c['patient']), end][k])
                         for end in range(64, 129, 16)] for c in cases])
        report[k] = dict(origin=je.metrics(ref, y), shifted=je.metrics(pred, y),
                         mean_abs_change=float(abs(pred-ref).mean()))
    write_json(dest/'val_shift7.json', report)


def plot(dest, locks, *, arms=t1.ARMS):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
    for arm, color in zip(arms, ['#006b70', '#bb5020']):
        data = rows(dest/(arm+'.csv'))
        if int(min(data, key=lambda r: float(r['M']))['epoch']) != locks[arm]['epoch']:
            raise ValueError('Wrong selection')
        for ax, key, title in zip(axes, ['loss','M','first'],
                                  ['TRAIN objective (different losses)', 'VAL M128 (pp)', 'VAL first, n>=128 (pp)']):
            ax.plot([int(v['epoch']) for v in data], [float(v[key]) for v in data], 'o-', color=color, label=arm)
            ax.axvline(locks[arm]['epoch'], color=color, ls=':', alpha=.6)
            ax.set(title=title, xlabel='Epoch')
    axes[0].legend()
    fig.savefig(dest/'training.png', dpi=150)
    plt.close(fig)


COMMON = ['protocol.json','runtime.json','baseline.json','mirror.json','val.json','EShift.csv','EPair.csv']
FORMAL = COMMON + ['val_ef.csv','val_shift7.json','decision.json','TEST_LOCK.json','test.json','training.png']


def archive(dest, files=FORMAL):
    if not verify_done(dest) or set(read(dest/'DONE.json')) != set(files):
        raise ValueError('Expected sealed formal results only')
    target = dest.parent/(dest.name+'_pure.tgz')
    if not target.exists():
        tmp = target.with_suffix('.tmp')
        with tarfile.open(tmp, 'w:gz') as tar:
            for name in [*files, 'DONE.json']:
                if (dest/name).is_symlink():
                    raise ValueError('Unexpected link')
                tar.add(dest/name, arcname=name, recursive=False)
        tmp.replace(target)
    with tarfile.open(target, 'r:gz') as tar:
        if sorted(tar.getnames()) != sorted([*files, 'DONE.json']):
            raise ValueError('Unexpected payload')
        for member in tar:
            if not member.isfile() or hashlib.sha256(tar.extractfile(member).read()).hexdigest() != file_hash(dest/member.name):
                raise ValueError('Archive mismatch')
    print(file_hash(target), target, flush=True)


def formal_test(cfg, exp, net, heads, anchor, dest, locks, ckpt, *, arms=t1.ARMS, compare_heads=False,
                encode_heads=None):
    sealed = read(dest/'TEST_LOCK.json')
    if (set(locks) != set(arms) or read(dest/'protocol.json')['smoke']
            or sealed != dict(JR=read(dest/'protocol.json')['JR']['JR'], heads=locks)
            or not (dest/'decision.json').exists() or not (dest/'val.json').exists()
            or any(file_hash(ckpt/(k+'.pt')) != locks[k]['sha256'] for k in arms)):
        raise ValueError('Holdout blocked')
    if not (dest/'test.json').exists():
        evaluate(net, heads, jm.heldout(cfg, exp), anchor, dest, 'test', locks, False,
                 compare_heads=compare_heads, encode_heads=encode_heads)


def run(tag, cfg, p, path, bundle, dest, ckpt):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    smoke = p['smoke']
    exp = jm.experiment(cfg)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net = exp.model.cuda().eval().requires_grad_(False)
    je.jod.jo.load_net(net, path)
    mp = cfg['data']['ef_recipe']['data']['manifest']
    manifest = je._load_manifest(mp)
    tr, va = [manifest[k][:32 if smoke else None] for k in ('train', 'val')]
    if ('test' in manifest or len({c['patient'] for c in tr+va}) != len(tr)+len(va)
            or (not smoke and (len(tr), len(va)) != (7427, 1279))):
        raise ValueError('Wrong development population')
    aug, per_frame, preset = je.build_echo_augment_config(cfg['data']['seg_recipe']['data']['augmentation'], 112)
    p.update(tag=tag, frozen=je.signature(net), manifest=file_hash(mp), augmentation=preset,
             offsets=Shifted(tr, 192, aug).audit())
    prior = read(jn.jr.JA/'protocol.json')
    if per_frame or any(p[k] != prior[k] for k in ('frozen','manifest','augmentation')):
        raise ValueError('Not JA training inputs')
    lock_selection(dest/'protocol.json', p)
    lock = dest/'TEST_LOCK.json'
    if smoke and lock.exists():
        raise ValueError('Smoke cannot reuse formal tag')
    locks = read(lock)['heads'] if lock.exists() else train(net, tr, va, aug, p, dest, ckpt)
    heads = {k: load_head(net, k, ckpt, locks[k]) for k in t1.ARMS}
    if je.signature(net) != p['frozen'] or any(v.grad is not None for v in net.parameters()):
        raise ValueError('JOD changed')
    net.cpu()
    stream = ar_jm.load(bundle, 'cuda')
    frozen = je.signature(stream)
    x = jm.frames(next(c for c in manifest['train'] if c['frames'] >= 192), 0, 192)[None].cuda()
    write_json(dest/'mirror.json', mirror(stream, heads, x))
    anchor = cfg['stages'][0]['anchor']
    if not smoke:
        lock_selection(lock, dict(JR=p['JR']['JR'], heads=locks))
        plot(dest, locks)
    if not (dest/'val.json').exists():
        evaluate(stream, heads, exp.val, anchor, dest, 'val', locks, smoke)
    if not smoke:
        if not (dest/'val_shift7.json').exists():
            stability(stream, heads, va, dest)
        formal_test(cfg, exp, stream, heads, anchor, dest, locks, ckpt)
    if je.signature(stream) != frozen:
        raise ValueError('JR changed')
    mark_done(dest, COMMON if smoke else FORMAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'smoke', 'run'])
    parser.add_argument('--tag', type=safe_name, required=True)
    args = parser.parse_args()
    smoke = args.action == 'smoke'
    cfg, p, path, bundle = plan(args.tag, smoke)
    if args.action == 'plan':
        print(p)
        return
    tag = args.tag + ('_smoke' if smoke else '')
    dest, ckpt = ROOT/'result'/tag, ROOT/'ckpt'/tag
    with run_lock(dest):
        if not verify_done(dest):
            run(tag, cfg, p, path, bundle, dest, ckpt)
        elif read(dest/'protocol.json')['smoke'] != smoke:
            raise ValueError('Smoke/formal collision')
        if not smoke:
            archive(dest)


if __name__ == '__main__':
    main()
