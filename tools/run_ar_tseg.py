"""TSeg: separate local contrast and wide-boundary replacements for JR's JF."""
import argparse
import copy
import gc
import hashlib
from pathlib import Path
import sys
import tarfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_tseg as ts, ar_jm, ar_joint_stream as js, ar_jp
from research_pipeline.artifacts import file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_jf as jf, run_ar_jm as jm, run_ar_jn as jn
from tools.run_patch8_stage_a import read, lock_selection

ROOT = jf.je.parent.FS/'outputs_ar_tseg'
SYSTEMS = ('JR', *ts.ARMS)
COMMON = ['protocol.json', 'cache.json', 'mirror.json', 'val.json'] + [
    arm+'/'+name for arm in ts.ARMS for name in ['metrics.csv','runtime.json']]
FORMAL = COMMON + ['TEST_LOCK.json', 'timing.json', 'decision.json', 'test.json', 'training.png',
                   'SContrast/val_seg.csv', 'SWide/val_seg.csv']


def plan(tag, smoke):
    cfg, _, p, _, path = jf.plan(tag, smoke)
    bundle = jn.jr.ROOT/'ckpt'/jn.JR.name/'JR.pt'
    lock = read(jn.JR/'TEST_LOCK.json')
    if (not verify_done(jn.JR) or not verify_done(jm.JF)
            or lock['JR'] != '93551b07546033b328f90ce8c53e6cc976124d1b0cca20a96b356a1c605c5112'
            or file_hash(bundle) != lock['JR'] or p['sha256'] != lock['JM']['JOD']
            or lock['JM']['JF'] != read(jm.JF/'TEST_LOCK.json')['JF']['sha256']
            or read(jm.JF/'cache.json')['small_threshold'] != 647):
        raise ValueError('JR/JOD/JF source mismatch')
    p['code'].extend(file_hash(f) for f in (__file__, ts.__file__, ar_jm.__file__, ar_jp.__file__,
                                           jm.__file__, jn.__file__))
    p.update(tag=tag, parent=lock, seal=file_hash(jn.JR/'DONE.json'),
             update='Replace only JF. SContrast: fourth local contrast channel (889). SWide: 9x9 edge (817).',
             selection='Earliest maximum VAL patient Dice per arm. Gain >=.03 pp vs JR; global/ED/ES >=-.02 pp; '
                       'same EF and whole 128 latency <=1.15x. Among eligible select best patient Dice.',
             phases='Larger/smaller tracing as ED/ES; ties unknown. Area shortening is not clinical EF.')
    return cfg, p, path, bundle


def train(net, heads, data, p, dest, ckpt):
    manifest = jf._load_manifest(data['coverage_manifest'])
    if 'test' in manifest:
        raise ValueError('Development only')
    limit = 64 if p['smoke'] else None
    sets = [jf.jd.TrainViews(manifest, data['augmentation'], v, limit) for v in range(3)]
    va = jf.NaturalVideos(manifest, 'val', 42, limit=limit)
    val, vi = jf.extract(net, [va], 'VAL')
    initial = {k: jf.jf.validate(h, val, check=True) for k, h in heads.items()}
    train_cache, ti = jf.extract(net, sets, 'TRAIN')
    old = read(jm.JF/'cache.json')
    if not p['smoke'] and (ti['views'] != old['train']['views'] or vi['views'] != old['val']['views']
                          or any(abs(s['dice']-old['initial']['dice']) > 1e-6 for s in initial.values())):
        raise ValueError('JF coverage or initial replay drift')
    write_json(dest/'cache.json', dict(initial=initial, train=ti, val=vi,
                                        gray=[float(train_cache[0].amin()), float(train_cache[0].amax())]))
    return {k: jf.fit(h, train_cache, val, dict(p, arm=k), dest/k, ckpt/k) for k, h in heads.items()}


def restore(heads, ckpt, locks, source):
    for k, h in heads.items():
        path = ckpt/k/'best.pt'
        if file_hash(path) != locks[k]['sha256']:
            raise ValueError('Changed selection')
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if (saved['source'], saved['epoch']) != (source, locks[k]['epoch']):
            raise ValueError('Wrong training origin')
        h.load_state_dict(saved['model'], strict=True)
        h.eval().requires_grad_(False)


@torch.no_grad()
def check_and_time(net, heads, x, smoke):
    streams = {'JR': net}
    for k in ts.ARMS:
        streams[k] = copy.deepcopy(net)
        streams[k].refiner = heads[k]
    batch = [dict(video=x[0], targets=tuple(range(x.size(1))), nframes=x.size(1))]
    ef, masks = ts.packed(net, heads, batch)
    for name, model in streams.items():
        live = ar_jm.Live(model)
        sequence = []
        for i, clip in enumerate(x.split(16, 1)):
            dense, pred = live.push(clip)
            if not torch.equal(dense[0], masks[name][16*i:16*i+16].argmax(1).bool()):
                raise ValueError('Dense deployment drift')
            if pred is not None:
                sequence.append(pred)
        if not torch.equal(torch.cat(sequence), ef[0]) or live.storage() != 7940:
            raise ValueError('JR EF or memory changed')
    mirror = dict(reads=len(ef[0]), frames=x.size(1), ef_bitwise=True, dense_match=True, live_bytes=7940)
    if smoke:
        return mirror, None
    traces = {k: [] for k in SYSTEMS}
    peaks = {k: [] for k in SYSTEMS}
    for i in range(23):
        j = i % 3
        for k in SYSTEMS[j:]+SYSTEMS[:j]:
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            times, memory = jm.measure([streams[k]], x, k)
            if i >= 3:
                traces[k].append(times)
                peaks[k].append(torch.cuda.max_memory_allocated()-baseline)
    timing = {k: dict(jf.je.summarize_times(traces[k], memory), peak_increment_bytes=max(peaks[k]),
                      refiner_parameters=sum(v.numel() for v in streams[k].refiner.parameters())) for k in SYSTEMS}
    return mirror, timing


def geometry(frames, name):
    # Reuse JP's signed, GT-ordered relative area calculation without substituting predicted order.
    source = [{k.replace('S0_', 'base_').replace('S1_', 'JP_'): v for k, v in r.items()} for r in frames]
    stats = ar_jp.summary(ar_jp.patients(source), jf.je.paired)
    for row in [stats['empty_predictions'], *stats['metrics'].values()]:
        row['JR'], row[name] = row.pop('base'), row.pop('JP')
    return stats


def analyze(ref, candidate, name):
    def seg(items):
        return [r for r in items if r['view'] == 'seg']
    frames, stats = jf.paired(seg(ref), seg(candidate))
    small = [r for r in frames if r['phase'] == 'ES' and r['t'] <= 647]
    if small:
        stats['small_ES'] = jf.pair_stats(small)
    for r in frames:
        for key in ('S0', 'S1'):
            a, b = ts.decompose(r[key+'_p'], r['t'], r[key+'_tp'])
            if abs(a+b+r[key+'_dice']-1) > 1e-10:
                raise ValueError('Dice decomposition mismatch')
            r[key+'_area_loss_pp'], r[key+'_location_loss_pp'] = 100*a, 100*b
    for phase in ('all', 'ED', 'ES', 'small_ES'):
        if phase not in stats:
            continue
        sample = frames if phase == 'all' else small if phase == 'small_ES' else [r for r in frames if r['phase']==phase]
        for model in ('S0', 'S1'):
            for part in ('area_loss_pp','location_loss_pp'):
                key = model+'_'+part
                stats[phase][key] = float(np.mean([r[key] for r in sample]))
    def renamed(row):
        return {k.replace('S0','JR').replace('S1',name): v for k,v in row.items()}
    return [renamed(r) for r in frames], {k: renamed(v) for k,v in stats.items()}, geometry(frames, name)


@torch.no_grad()
def evaluate(net, heads, data, anchor, dest, split, locks, timing, smoke):
    if split not in ('val','test') or (split == 'test' and (smoke or not (dest/'decision.json').exists()
            or read(dest/'TEST_LOCK.json')['arms'] != locks)):
        raise ValueError('Formal lock missing')
    start = time.perf_counter()
    results = {k: [] for k in SYSTEMS}
    table = []
    for i in range(0, len(data), 8):
        batch = [data[j] for j in range(i, min(i+8, len(data)))]
        ef, logits = ts.packed(net, heads, batch)
        for k in SYSTEMS:
            results[k].extend(js.rows_for(batch, ef, logits[k]))
        if split == 'val':
            for sample, y in zip(batch, ef, strict=True):
                if sample['ef'] is not None:
                    table.extend(dict(case=jm.opaque(sample['patient']), end=64+16*t, nframes=sample['nframes'],
                                      target=sample['ef'], JR=v) for t,v in enumerate(y.tolist()))
        if i % 128 == 0 or i+8 >= len(data):
            print(split, i+len(batch), len(data), round(time.perf_counter()-start, 1), flush=True)
    reference = results['JR']
    stats = js.reduce(reference, anchor)[0]
    actual = (sum(r['view']=='ef' for r in reference),stats['ef128'],stats['patients'],stats['source_frames'])
    expected = (1279,1131,1288,2576) if split == 'val' else (1267,1104,1276,2552)
    if not smoke and actual != expected:
        raise ValueError('Incomplete population')
    arms = {}
    for k in ts.ARMS:
        ef = jf.je.jod.identical(results[k], reference)
        frames, seg, areas = analyze(reference, results[k], k)
        metrics = js.reduce(results[k], anchor)[0]
        arms[k] = dict(metrics=metrics, seg=seg, geometry=areas, ef_identical=ef['bitwise_equal'], ef_check=ef)
        if split == 'val' and not smoke:
            if abs(metrics['dice_mean']-locks[k]['dice']) > 1e-5:
                raise ValueError('Cached vs dense VAL mismatch')
            csv_rows(dest/k/'val_seg.csv', frames)
    report = dict(JR=stats, arms=arms, coverage=data.stats(), seconds=time.perf_counter()-start)
    if split == 'val':
        report['replay'] = jn.replay(table, [r for r in reference if r['view']=='seg'], smoke)
        if not smoke:
            lock_selection(dest/'decision.json', ts.decision(arms, timing))
    write_json(dest/(split+'.json'), report)


def plot(dest, locks):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout='constrained')
    for k, col in zip(ts.ARMS, ['#006b70', '#bb5020']):
        rows = jm.table(dest/k/'metrics.csv')
        if int(max(rows, key=lambda r: float(r['dice']))['epoch']) != locks[k]['epoch']:
            raise ValueError('Selection mismatch')
        for ax, metric, title in zip(axes, ['train_loss','dice','global_dice'],
                                     ['TRAIN edge BCE','VAL patient Dice (%)','VAL global Dice (%)']):
            scale = 1 if metric == 'train_loss' else 100
            ax.plot([int(v['epoch']) for v in rows], [scale*float(v[metric]) for v in rows],
                    color=col, marker='.', label=k)
            ax.set(xlabel='Epoch', title=title)
            ax.axvline(locks[k]['epoch'], ls=':', color=col)
    axes[0].legend()
    fig.savefig(dest/'training.png', dpi=150)
    plt.close(fig)


def archive(dest):
    if not verify_done(dest) or set(read(dest/'DONE.json')) != set(FORMAL):
        raise ValueError('Unexpected archive')
    target = dest.parent/(dest.name+'_pure.tgz')
    names = [*FORMAL, 'DONE.json']
    if not target.exists():
        tmp = target.with_suffix('.tmp')
        with tarfile.open(tmp, 'w:gz') as tar:
            for name in names:
                if (dest/name).is_symlink():
                    raise ValueError('Unexpected link')
                tar.add(dest/name, arcname=name, recursive=False)
        tmp.replace(target)
    with tarfile.open(target, 'r:gz') as tar:
        if sorted(tar.getnames()) != sorted(names):
            raise ValueError('Unexpected payload')
        for member in tar:
            if not member.isfile() or hashlib.sha256(tar.extractfile(member).read()).hexdigest() != file_hash(dest/member.name):
                raise ValueError('Archive mismatch')
    print(file_hash(target), target, flush=True)


def run(cfg, p, path, bundle, dest, ckpt):
    smoke = p['smoke']
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    exp = jf.experiment(cfg)
    jf.je.jod.jo.load_net(exp.model, path)
    exp.model.requires_grad_(False)
    # Same RNG position as JF. The two independent heads share only their initialization.
    initial = jf.jf.Refiner()
    heads = {k: ts.Refiner(k, initial).cuda() for k in ts.ARMS}
    exp.model.cpu()
    net = ar_jm.load(bundle, 'cuda')
    data = cfg['data']['seg_recipe']['data']
    p.update(frozen=jf.je.signature(net), manifest=file_hash(data['coverage_manifest']),
             initial=jf.je.signature(initial))
    original = read(jm.JF/'protocol.json')
    if p['manifest'] != original['manifest'] or jf.je.signature(exp.model) != original['frozen']:
        raise ValueError('JF data or initialization source changed')
    lock_selection(dest/'protocol.json', p)
    lock = dest/'TEST_LOCK.json'
    if lock.exists():
        if smoke or read(lock)['parent'] != p['parent']:
            raise ValueError('Incompatible lock')
        locks = read(lock)['arms']
    else:
        locks = train(net, heads, data, p, dest, ckpt)
        gc.collect()
    restore(heads, ckpt, locks, p['sha256'])
    x = jm.frames(next(c for c in exp.train.cases if c['frames'] >= 128), 0, 128)[None].cuda()
    mirror, timing = check_and_time(net, heads, x, smoke or (dest/'timing.json').exists())
    write_json(dest/'mirror.json', mirror)
    if not smoke:
        if timing is not None:
            write_json(dest/'timing.json', timing)
        timing = read(dest/'timing.json')
        plot(dest, locks)
        lock_selection(lock, dict(parent=p['parent'], arms=locks, selection='earliest maximum VAL patient Dice'))
    anchor = cfg['stages'][0]['anchor']
    if not (dest/'val.json').exists():
        evaluate(net, heads, exp.val, anchor, dest, 'val', locks, timing, smoke)
    if not smoke and not (dest/'test.json').exists():
        if read(lock)['arms'] != locks or not (dest/'decision.json').is_file():
            raise ValueError('No locked VAL decision')
        evaluate(net, heads, jm.heldout(cfg, exp), anchor, dest, 'test', locks, timing, False)
    if jf.je.signature(net) != p['frozen'] or any(v.grad is not None for v in net.parameters()):
        raise ValueError('JR drift')
    mark_done(dest, COMMON if smoke else FORMAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan','smoke','run'])
    parser.add_argument('--tag', type=safe_name, required=True)
    args = parser.parse_args()
    smoke = args.action == 'smoke'
    tag = args.tag + ('_smoke' if smoke else '')
    cfg, p, path, bundle = plan(tag, smoke)
    if args.action == 'plan':
        print(p)
        return
    dest, ckpt = ROOT/'result'/tag, ROOT/'ckpt'/tag
    with run_lock(dest):
        if not verify_done(dest):
            run(cfg, p, path, bundle, dest, ckpt)
        elif read(dest/'protocol.json')['smoke'] != smoke:
            raise ValueError('Smoke/formal collision')
        if not smoke:
            archive(dest)


if __name__ == '__main__':
    main()
