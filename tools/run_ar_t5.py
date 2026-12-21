"""T5: optimize the delivered JR contour, with and without TRAIN distance fields."""
import argparse
import copy
import gc
import hashlib
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_t5 as t5, ar_jm, ar_jd as jd, ar_joint_stream as js, metrics
from research_pipeline.ar_natural_seg import ordered_targets
from research_pipeline.artifacts import file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_jf as jf, run_ar_jm as jm, run_ar_jn as jn, run_ar_tseg as seg
from tools.run_ar_t1 import archive
from tools.run_patch8_stage_a import read, lock_selection
from utils.checkpoint import atomic_torch_save

ROOT = jf.je.parent.FS/'outputs_ar_t5'
SYSTEMS = ('JR', *t5.ARMS)
COMMON = ['protocol.json', 'cache.json', 'mirror.json', 'val.json'] + [
    arm+'/'+name for arm in t5.ARMS for name in ['metrics.csv', 'runtime.json']]
FORMAL = COMMON + ['TEST_LOCK.json', 'timing.json', 'decision.json', 'test.json', 'training.png',
                   'SFinal/val_seg.csv', 'SDist/val_seg.csv']


def plan(tag, smoke):
    cfg, p, path, bundle = seg.plan(tag, smoke)
    _, _, source, mean = jf.je.jod.plan(tag, smoke)
    if source['source'] != 'JO2' or p['source'] != 'JOD' or file_hash(mean) != source['parents']['JO2']:
        raise ValueError('Expected JO2 -> JOD -> JR')
    p['code'].extend(file_hash(f) for f in (__file__, t5.__file__, metrics.__file__, t5.ar_t1.__file__))
    p.update(jo2=source['parents']['JO2'], initial_dice=source['options']['JO2']['D'],
             rule='JOD three-view schedule, FP32 AdamW decoder 3e-5, refiner .001, wd .01; norm1; '
                  '32 patients, seed42, 18 epochs max, patience5',
             update='JO2 decoder + fresh JF. SFinal=.5 native Dice loss + .5 FG Dice loss(sigmoid(3*r)). '
                    'SDist adds .15 target-area-normalized truncated signed distance; inference r>0.',
             boundary='TRAIN only: EDT outside minus inside after augmentation, clipped +/-4 divided by 4. '
                      'Empty/full field +1/-1. Adapted from https://proceedings.mlr.press/v102/kervadec19a.html',
             distances='112x112 pixels; concatenate both directed 4-connected surface distances for HD95 and '
                       'ASSD. Paired valid frames averaged within patient. Either empty excluded and counted.',
             selection='Earliest maximum VAL patient Dice. Gain >=.03 pp vs JR; global/ED/ES >=-.02 pp; exact EF.')
    return cfg, p, (path, mean), bundle


def room():
    info = {k: int(v.split()[0])*1024 for k, v in
            (row.split(':') for row in Path('/proc/meminfo').read_text().splitlines())}
    free = info['MemAvailable']
    base = Path('/sys/fs/cgroup')
    if (base/'memory.max').exists() and (base/'memory.max').read_text().strip() != 'max':
        free = min(free, int((base/'memory.max').read_text())-int((base/'memory.current').read_text()))
    return free


@torch.no_grad()
def extract(net, datasets, train):
    n, v = len(datasets[0]), len(datasets)
    shape = (n, v, 2)
    # The three full-precision views stay in CPU memory, never in the results tree.
    entries = [(196*384, 4), (112*112, 4), (112*112, 1)] + ([(112*112, 4)] if train else [])
    required = n*v*2*sum(a*b for a,b in entries)
    free = room()
    if free < required+6*2**30:
        raise MemoryError(f'Cache needs {required} bytes plus 6 GiB reserve, available {free}')
    cache = [torch.empty(*shape, 196, 384), torch.empty(*shape, 112, 112),
             torch.empty(*shape, 112, 112, dtype=torch.uint8)]
    if train:
        cache.append(torch.empty_like(cache[1]))
    reader = jd.TokenReader(net.backbone)
    coverage = []
    start = time.perf_counter()
    for j, ds in enumerate(datasets):
        if ds.records != datasets[0].records:
            raise ValueError('Different patients in views')
        loader = torch.utils.data.DataLoader(ds, batch_size=12, num_workers=2, prefetch_factor=1,
                    collate_fn=t5.training_batch if train else jf.prior.identity)
        offset = clips = pad = shifted = 0
        for batch in loader:
            stop = offset+len(batch)
            cache[0][offset:stop,j].copy_(reader(batch))
            cache[1][offset:stop,j].copy_(jf.jf.targets(batch, 'cpu').view(len(batch),2,112,112))
            cache[2][offset:stop,j].copy_(torch.stack([s['mask'] for s in batch]))
            if train:
                cache[3][offset:stop,j].copy_(torch.stack([s['phi'] for s in batch]))
            clips += sum(len(r['video'])//16 for r in batch)
            pad += sum(r['pad'] for r in batch)
            shifted += sum(r.get('source_start',0)>0 for r in batch)
            offset = stop
            if stop % 480 == 0 or stop == n:
                t = time.perf_counter()-start
                print('TRAIN' if train else 'VAL', j, stop, n, round(t,1), 's ETA',
                      round(t*(n*v/(n*j+stop)-1)), flush=True)
        if offset != n:
            raise ValueError('Incomplete view')
        coverage.append(dict(patients=n, targets=n*2, clips=clips, pad=pad, shifted=shifted))
    if not (cache[1].amin()>=0 and cache[1].amax()<=1 and cache[2].amax()<=1):
        raise ValueError('Image or mask range')
    return cache, dict(views=coverage, bytes=required, available_before=free, seconds=time.perf_counter()-start)


def tune(model, cache, arm):
    ids = jd.schedule(len(cache[0]), 3, 1)[:32]
    gradients = t5.check_grad(model, jd.fetch(cache[:3], ids[:4], 'cuda'))
    trials = []
    for micro in (8, 16, 32):
        replica = copy.deepcopy(model)
        opt = t5.optimizer(replica)
        torch.cuda.reset_peak_memory_stats()
        t5.update(replica, opt, cache, ids, micro, arm)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(5):
            t5.update(replica, opt, cache, ids, micro, arm)
        torch.cuda.synchronize()
        trials.append(dict(micro=micro, patients_s=160/(time.perf_counter()-start),
                           peak=torch.cuda.max_memory_allocated()))
        if any(p.grad is None or not p.grad.norm()>0 for p in replica.parameters()):
            raise ValueError('Disconnected trainable parameter')
    return dict(micro=max(trials,key=lambda r:r['patients_s'])['micro'], trials=trials,
                final_only_gradients=gradients)


def fit(model, train, val, p, dest, ckpt):
    arm = p['arm']
    opt = t5.optimizer(model)
    last = ckpt/'last.pt'
    hist, best, bad = [], None, 0
    if last.exists():
        s = torch.load(last, map_location='cpu', weights_only=False)
        if s['protocol'] != p:
            raise ValueError('Resume protocol mismatch')
        model.load_state_dict(s['model'])
        opt.load_state_dict(s['opt'])
        hist, best, bad, runtime = s['history'], s['best'], s['bad'], s['runtime']
    else:
        runtime = tune(model, train, arm)
    write_json(dest/'runtime.json', runtime)
    print(arm, runtime, flush=True)
    n = len(train[0])
    for epoch in range(len(hist)+1, (1 if p['smoke'] else 18)+1):
        if bad>=5:
            break
        start = time.perf_counter()
        total = torch.zeros(4, device='cuda')
        order = jd.schedule(n, 3, epoch)
        for step, ids in enumerate(order.split(32), 1):
            loss, norm = t5.update(model, opt, train, ids, runtime['micro'], arm)
            total += loss*len(ids)
            if step==1:
                print(arm, epoch, 'update', step, loss.tolist(), float(norm), flush=True)
                if not norm>0:
                    raise ValueError('Zero first gradient')
        stats, _ = t5.validate(model, val)
        parts = dict(zip(('train_loss','native','final','distance'), (total/n).tolist(), strict=True))
        hist.append(dict(epoch=epoch, seconds=time.perf_counter()-start, updates=step,
                         order_sha=hashlib.sha256(order.numpy().tobytes()).hexdigest(), **parts, **stats))
        print(arm, hist[-1], flush=True)
        if not best or stats['dice']>best['dice']:
            best = dict(epoch=epoch, dice=stats['dice'], model=copy.deepcopy(model.state_dict()))
            bad = 0
        else:
            bad += 1
        atomic_torch_save(dict(protocol=p, history=hist, best=best, bad=bad, runtime=runtime,
                               model=model.state_dict(), opt=opt.state_dict()), last)
        csv_rows(dest/'metrics.csv', hist)
    csv_rows(dest/'metrics.csv', hist)
    model.load_state_dict(best['model'])
    model.eval().requires_grad_(False)
    path = ckpt/'best.pt'
    if not path.exists():
        atomic_torch_save(dict(source=p['jo2'], epoch=best['epoch'], model=model.state_dict()), path)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if (saved['source'] != p['jo2'] or saved['epoch'] != best['epoch'] or
            any(not torch.equal(saved['model'][k],v.cpu()) for k,v in model.state_dict().items())):
        raise ValueError('Export mismatch')
    return dict(epoch=best['epoch'], dice=best['dice'], epochs=len(hist), sha256=file_hash(path))


def train(net, heads, data, p, dest, ckpt, resume):
    manifest = jf._load_manifest(data['coverage_manifest'])
    if 'test' in manifest:
        raise ValueError('Development only')
    limit = 64 if p['smoke'] else None
    va = jf.NaturalVideos(manifest, 'val', 42, limit=limit)
    val, vi = extract(net, [va], False)
    initial, _ = t5.validate(heads['SFinal'], val)
    if resume:
        locks = read(dest/'TEST_LOCK.json')['arms']
    else:
        old = read(jm.JF/'cache.json')
        if not p['smoke'] and (vi['views'] != old['val']['views'] or abs(initial['dice']-p['initial_dice'])>1e-5):
            raise ValueError('JO2 replay mismatch')
        sets = [jd.TrainViews(manifest, data['augmentation'], j, limit) for j in range(3)]
        tr, ti = extract(net, sets, True)
        if not p['smoke'] and ti['views'] != old['train']['views']:
            raise ValueError('JOD views changed')
        write_json(dest/'cache.json', dict(initial=initial, train=ti, val=vi))
        locks = {k: fit(h, tr, val, dict(p, arm=k), dest/k, ckpt/k) for k,h in heads.items()}
    seg.restore(heads, ckpt, locks, p['jo2'])
    keys = [(pid, f) for pid, targets, _, _ in va.records for f in targets]
    cached = {}
    for k, h in heads.items():
        stats, margins = t5.validate(h, val, keep=True)
        if stats['dice'] != locks[k]['dice']:
            raise ValueError('Locked cache replay mismatch')
        cached[k] = dict(zip(keys, margins, strict=True))
    return locks, cached


@torch.no_grad()
def check_and_time(net, heads, x, smoke):
    streams = {'JR': net}
    for k in t5.ARMS:
        streams[k] = copy.deepcopy(net)
        streams[k].seg = heads[k].seg
        streams[k].refiner = heads[k].refiner
    batch = [dict(video=x[0], targets=tuple(range(x.size(1))), nframes=x.size(1))]
    ef, masks = t5.packed(net, heads, batch)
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
        last, _ = live.flush(x[:, :7])
        if last.shape[1] != 7 or not live.closed:
            raise ValueError('Tail not flushed')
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


def surface_rows(batch, logits, key, dist, cached):
    if logits is None:
        return
    for pred, (i,j,f) in zip(logits.argmax(1).cpu(), ordered_targets(batch), strict=True):
        s = batch[i]
        ref = metrics.segmentation_row(pred.numpy(), s['mask'][j].numpy(),
                                      patient=s['patient'], source_frame=f, boundaries=True)
        ix = (s['patient'], f)
        if ix in dist:
            raise ValueError('Duplicate target')
        mismatch, peak = None, 0.
        if cached is not None:
            margin = cached[key][ix]
            changed = pred != (margin>0)
            mismatch = int(changed.sum())
            if mismatch:
                peak = float(margin[changed].abs().max())
        dist[ix] = dict(hd95=ref['hd95'], assd=ref['assd'], empty=ref['empty_prediction'],
                        empty_gt=ref['empty_target'], different_pixels=mismatch, max_changed_margin=peak)


def surface_stats(rows, dist, key):
    from tools.crmae_figure_atlas import opaque
    ref, alt = dist['JR'], dist[key]
    if ref.keys()!=alt.keys() or len(ref)!=len(rows):
        raise ValueError('Unmatched distance frames')
    index = {(opaque(patient), f): (patient, f) for patient, f in ref}
    values = {}
    for r in rows:
        ix = index[r['case'], r['f']]
        for name in ('JR',key):
            for metric in ('hd95','assd'):
                r[name+'_'+metric] = dist[name][ix][metric]
        if ref[ix]['hd95'] is not None and alt[ix]['hd95'] is not None:
            values.setdefault(ix[0], []).append([dist[name][ix][metric] for name in (key, 'JR')
                                                for metric in ('hd95','assd')])
    out = dict(patients=len(values), frames=sum(map(len,values.values())), excluded=len(rows)-sum(map(len,values.values())),
               empty_JR=sum(x['empty'] for x in ref.values()), empty_candidate=sum(x['empty'] for x in alt.values()),
               empty_truth=sum(x['empty_gt'] for x in alt.values()))
    if values:
        a = np.array([np.mean(v,axis=0) for v in values.values()])
        for name, interval in zip(('hd95','assd'), jf.je.paired(a[:,:2], a[:,2:]), strict=True):
            out[name] = dict(zip(('candidate','JR','delta','lo','hi'), interval.tolist(), strict=True))
    return out


@torch.no_grad()
def evaluate(net, heads, data, anchor, dest, split, locks, cached, smoke):
    if split not in ('val','test') or (split == 'test' and (smoke or not (dest/'decision.json').exists()
            or read(dest/'TEST_LOCK.json')['arms'] != locks)):
        raise ValueError('Formal lock missing')
    start = time.perf_counter()
    results = {k: [] for k in SYSTEMS}
    table = []
    distances = {k: {} for k in SYSTEMS}
    for i in range(0, len(data), 8):
        batch = [data[j] for j in range(i, min(i+8, len(data)))]
        ef, logits = t5.packed(net, heads, batch)
        for k in SYSTEMS:
            surface_rows(batch, logits[k], k, distances[k], cached if k!='JR' and not smoke else None)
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
    for k in t5.ARMS:
        ef = jf.je.jod.identical(results[k], reference)
        frames, parts, areas = seg.analyze(reference, results[k], k)
        metrics = js.reduce(results[k], anchor)[0]
        arms[k] = dict(metrics=metrics, seg=parts, geometry=areas, ef_identical=ef['bitwise_equal'], ef_check=ef)
        arms[k]['distances_px'] = surface_stats(frames, distances, k)
        if split == 'val' and not smoke:
            mismatch = [r['different_pixels'] for r in distances[k].values()]
            peak = max(r['max_changed_margin'] for r in distances[k].values())
            arms[k]['cache_replay'] = dict(max_changed_margin=peak, different_pixels=sum(mismatch),
                                           affected_frames=sum(x>0 for x in mismatch),
                                           targets=len(mismatch), exact=not any(mismatch))
            print(k, 'cached vs full flow', arms[k]['cache_replay'], flush=True)
            if len(cached[k])!=len(mismatch) or max(mismatch)>1 or not peak<=1e-4:
                raise ValueError('Investigate cached vs dense pixel drift')
            if abs(metrics['dice_mean']-locks[k]['dice']) > 1e-5:
                raise ValueError('Cached vs dense VAL mismatch')
            csv_rows(dest/k/'val_seg.csv', frames)
    report = dict(JR=stats, arms=arms, coverage=data.stats(), seconds=time.perf_counter()-start)
    if split == 'val':
        report['replay'] = jn.replay(table, [r for r in reference if r['view']=='seg'], smoke)
        if not smoke:
            lock_selection(dest/'decision.json', t5.decision(arms))
    write_json(dest/(split+'.json'), report)


def plot(dest, locks):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout='constrained')
    for k, col in zip(t5.ARMS, ['#006b70', '#bb5020']):
        rows = jm.table(dest/k/'metrics.csv')
        if int(max(rows, key=lambda r: float(r['dice']))['epoch']) != locks[k]['epoch']:
            raise ValueError('Selection mismatch')
        for ax, metric, title in zip(axes, ['train_loss','dice','global_dice'],
                                     ['TRAIN combined loss','VAL patient Dice (%)','VAL global Dice (%)']):
            scale = 1 if metric == 'train_loss' else 100
            ax.plot([int(v['epoch']) for v in rows], [scale*float(v[metric]) for v in rows],
                    color=col, marker='.', label=k)
            ax.set(xlabel='Epoch', title=title)
            ax.axvline(locks[k]['epoch'], ls=':', color=col)
    axes[0].legend()
    fig.savefig(dest/'training.png', dpi=150)
    plt.close(fig)


def run(cfg, p, paths, bundle, dest, ckpt):
    smoke = p['smoke']
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    exp = jf.experiment(cfg)
    jf.je.jod.jo.load_net(exp.model, paths[0])
    initial = jf.jf.Refiner()
    exp.model.cpu().requires_grad_(False)
    original = read(jm.JF/'protocol.json')
    data = cfg['data']['seg_recipe']['data']
    if (jf.je.signature(exp.model)!=original['frozen']
            or file_hash(data['coverage_manifest'])!=original['manifest']):
        raise ValueError('Wrong JOD or JF data')
    jf.je.jod.jo.load_net(exp.model, paths[1])
    net = ar_jm.load(bundle, 'cuda')
    state = exp.model.backbone.state_dict()
    if any(not torch.equal(x.cpu(),state[key]) for key,x in net.backbone.state_dict().items()):
        raise ValueError('JO2 backbone differs from JR')
    heads = {k: t5.Output(exp.model.seg, initial).cuda() for k in t5.ARMS}
    p.update(frozen=jf.je.signature(net), manifest=original['manifest'], initial=jf.je.signature(heads['SFinal']))
    if p['initial']!=jf.je.signature(heads['SDist']) or not net.ef.full_mass:
        raise ValueError('Different initializations or wrong EF path')
    lock_selection(dest/'protocol.json', p)
    lock = dest/'TEST_LOCK.json'
    if lock.exists() and (smoke or read(lock)['parent']!=p['parent'] or read(lock)['jo2']!=p['jo2']):
        raise ValueError('Incompatible lock')
    if lock.exists() and (dest/'val.json').exists():
        locks, cached = read(lock)['arms'], None
        seg.restore(heads, ckpt, locks, p['jo2'])
    else:
        locks, cached = train(net, heads, data, p, dest, ckpt, lock.exists())
        gc.collect()
    x = jm.frames(next(c for c in exp.train.cases if c['frames']>=128), 0, 128)[None].cuda()
    mirror, timing = check_and_time(net, heads, x, smoke or (dest/'timing.json').exists())
    write_json(dest/'mirror.json', mirror)
    if not smoke:
        if timing is not None:
            write_json(dest/'timing.json', timing)
        plot(dest, locks)
        lock_selection(lock, dict(parent=p['parent'], jo2=p['jo2'], arms=locks,
                                  selection='earliest maximum final patient VAL Dice'))
    anchor = cfg['stages'][0]['anchor']
    if not (dest/'val.json').exists():
        evaluate(net, heads, exp.val, anchor, dest, 'val', locks, cached, smoke)
    if not smoke and not (dest/'test.json').exists():
        if read(lock)['arms']!=locks or not (dest/'decision.json').is_file():
            raise ValueError('No locked VAL decision')
        evaluate(net, heads, jm.heldout(cfg, exp), anchor, dest, 'test', locks, None, False)
    if jf.je.signature(net)!=p['frozen'] or any(v.grad is not None for v in net.parameters()):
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
            archive(dest, FORMAL)


if __name__ == '__main__':
    main()
