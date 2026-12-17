"""JD: fit only JS1's segmentation decoder. No training unless the VAL gate opens."""
import argparse
import copy
import gc
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from research_pipeline import ar_jd as jd
from research_pipeline.ar_natural_seg import NaturalVideos
from research_pipeline.artifacts import file_hash, write_json, run_lock, mark_done, verify_done
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_joint_stream as parent
from tools.run_ar_natural_seg import paired
from tools.run_ar_t2 import JS
from tools.run_patch8_stage_a import read, lock_selection
from utils.checkpoint import atomic_torch_save
from utils.final_temporal_data import _load_manifest

ROOT = parent.FS/'outputs_ar_jd'
SOURCE = parent.OUTPUT/'result'/JS/'joint_stream'
GIB = 1024**3


def plan(tag, smoke):
    cfg, templates = parent.plan(tag, smoke)
    anchor = cfg['stages'][0]['anchor']
    stamps = read(SOURCE/'DONE.json')
    for name in ('timing.json', 'decision.json', 'val.json', 'TEST_LOCK.json'):
        if file_hash(SOURCE/name) != stamps[name]:
            raise ValueError('Unsealed JS1')
    lock = read(SOURCE/'TEST_LOCK.json')
    decision = read(SOURCE/'decision.json')
    metrics = read(SOURCE/'val.json')['metrics']
    timing = read(SOURCE/'timing.json')
    _, summary, path, _ = parent.locked_checkpoint(parent.OUTPUT, JS, 'JS1')
    if (lock['JS1'] != file_hash(path) or anchor != lock['anchor']
            or summary['selected_epoch'] != lock['epoch'] or decision['epoch'] != lock['epoch']
            or abs(decision['J']-decision['epoch_J']) > .02
            or abs(parent.js.score(metrics['instant'], metrics['dice_mean'], anchor)-decision['J']) > 1e-6):
        raise ValueError('JS1 replay or source mismatch')
    protocol = dict(source=lock, code=[file_hash(__file__), file_hash(jd.__file__)],
                    eligible=jd.eligible(metrics, anchor, timing), smoke=smoke,
                    gate='JS1 VAL M<=B1+.05, D<S0-.10pp, faster shared median',
                    update='seg including positions only; AdamW 3e-5 wd .01 norm1 seed42 FP32 32 patients',
                    views='original, A4, odd prefix crop+A4; fixed cyclic phases',
                    val='earliest highest patient Dice, cached target tokens; 18 epochs patience5',
                    endpoint='dense replay J<=1, faster p50, unchanged EF')
    return cfg, templates, protocol, path


def identity(batch):
    return batch


@torch.no_grad()
def extract(net, datasets, device, name):
    n, v = len(datasets[0]), len(datasets)
    tokens = torch.empty((n, v, 2, 196, 384), device=device)
    masks = torch.empty((n, v, 2, 112, 112), device=device, dtype=torch.uint8)
    reader = jd.TokenReader(net.backbone)
    start = time.perf_counter()
    stats = []
    for j, data in enumerate(datasets):
        if data.records != datasets[0].records:
            raise ValueError('Different patient order')
        loader = torch.utils.data.DataLoader(data, batch_size=12, num_workers=2, prefetch_factor=1,
                                             collate_fn=identity, shuffle=False)
        offset, changes, clips, pad = 0, 0, 0, 0
        for batch in loader:
            stop = offset+len(batch)
            z = reader(batch)
            labels = torch.stack([s['mask'] for s in batch])
            if not torch.isfinite(z).all() or labels.min()<0 or labels.max()>1:
                raise ValueError('Invalid cache')
            tokens[offset:stop, j].copy_(z)
            masks[offset:stop, j].copy_(labels)
            changes += sum(s.get('source_start', 0)>0 for s in batch)
            clips += sum(len(s['video'])//16 for s in batch)
            pad += sum(s['pad'] for s in batch)
            offset = stop
            if stop % 480 == 0 or stop == n:
                t = time.perf_counter()-start
                print(name, j, stop, n, 'seconds', round(t, 2), 'ETA',
                      round(t*((v*n)/(j*n+stop)-1)), flush=True)
        if offset != n:
            raise ValueError('Incomplete cache')
        stats.append(dict(patients=n, targets=2*n, shifted=changes, clips=clips, pad=pad))
    return (tokens, masks), dict(views=stats, seconds=time.perf_counter()-start,
                                 bytes=tokens.numel()*4+masks.numel(), device=device)


def opt_for(head):
    return torch.optim.AdamW(head.parameters(), lr=3e-5, weight_decay=.01)


def tune(head, cache):
    report = []
    ix = jd.schedule(len(cache[0]), cache[0].size(1), 1)[:32]
    for micro in (8, 16, 32):
        trial = copy.deepcopy(head)
        opt = opt_for(trial)
        torch.cuda.reset_peak_memory_stats()
        jd.update(trial, opt, cache, ix, micro)
        if not all(p.grad is not None for p in trial.parameters()) or trial.pos_embed.grad.norm() == 0:
            raise ValueError('Disconnected decoder')
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(5):
            jd.update(trial, opt, cache, ix, micro)
        torch.cuda.synchronize()
        report.append(dict(micro=micro, cases_s=5*len(ix)/(time.perf_counter()-start),
                           peak=torch.cuda.max_memory_allocated()))
        del trial, opt
    return dict(micro=max(report, key=lambda x:x['cases_s'])['micro'], probes=report)


def fit(net, train, val, dest, ckpt, protocol, *, parent_hash=None,
        objective=jd.dice_loss, fixed_micro=None):
    if parent_hash is None:
        parent_hash = protocol['source']['JS1']
    dec = net.seg.requires_grad_(True)
    if not isinstance(dec.pos_embed, torch.nn.Parameter) or len(dec.blocks) != 4:
        raise ValueError('Expected original JS1 head')
    last = ckpt/'last.pt'
    saved = torch.load(last, map_location='cpu', weights_only=False) if last.exists() else None
    if saved and saved['protocol'] != protocol:
        raise ValueError('Resume requires same protocol')
    runtime = saved['runtime'] if saved else (
        dict(micro=fixed_micro, matched=True) if fixed_micro is not None else tune(dec, train))
    if fixed_micro is not None and runtime['micro'] != fixed_micro:
        raise ValueError('Micro-batch changed')
    opt = opt_for(dec)
    history, best, bad = [], None, 0
    if saved:
        history, best, bad = saved['history'], saved['best'], saved['bad']
        dec.load_state_dict(saved['model'])
        opt.load_state_dict(saved['opt'])
    write_json(dest/'runtime.json', runtime)
    print('tune', runtime, flush=True)
    n, v = train[0].shape[:2]
    for epoch in range(len(history)+1, (1 if protocol['smoke'] else 18)+1):
        if bad >= 5:
            break
        start = time.perf_counter()
        total = torch.zeros((), device='cuda')
        order = jd.schedule(n, v, epoch)
        for step, ix in enumerate(order.split(32), 1):
            loss, grad = jd.update(dec, opt, train, ix, runtime['micro'], objective=objective)
            total += len(ix)*loss
            if step == 1 or step % 80 == 0:
                print(protocol.get('arm','JD'), epoch, step, float(loss), float(grad), flush=True)
        if not torch.isfinite(total):
            raise ValueError('Nonfinite loss')
        stat = jd.validate(dec, val)
        elapsed = time.perf_counter()-start
        history.append(dict(epoch=epoch, train_loss=float(total)/n, seconds=elapsed,
                            cases_s=n/elapsed, updates=step, **stat))
        print(history[-1], flush=True)
        if best is None or stat['dice'] > best['dice']:
            best = dict(epoch=epoch, dice=stat['dice'], model=copy.deepcopy(dec.state_dict()))
            bad = 0
        else:
            bad += 1
        atomic_torch_save(dict(protocol=protocol, runtime=runtime, model=dec.state_dict(), opt=opt.state_dict(),
                               history=history, best=best, bad=bad), last)
        csv_rows(dest/'metrics.csv', history)
    dec.load_state_dict(best['model'])
    csv_rows(dest/'metrics.csv', history)
    if abs(jd.validate(dec, val)['dice']-best['dice']) > 1e-9:
        raise ValueError('Selection replay mismatch')
    result = ckpt/'best.pt'
    if not result.exists():
        atomic_torch_save(dict(source=parent_hash, epoch=best['epoch'], model=net.state_dict()), result)
    payload = torch.load(result, map_location='cpu', weights_only=False)
    if (payload['epoch'] != best['epoch'] or payload['source'] != parent_hash
            or any(not torch.equal(t.cpu(), payload['model'][k]) for k, t in net.state_dict().items())):
        raise ValueError('Export drift')
    return dict(epoch=best['epoch'], dice=best['dice'], trained_epochs=len(history), sha256=file_hash(result))


@torch.no_grad()
def endpoints(net, path, cfg, exp, templates, dest, x, before, best, smoke):
    net.eval().requires_grad_(False)
    if not torch.equal(before, parent.timed_stream([net], x, True)[0]):
        raise ValueError('EF changed after decoder updates')
    timing = parent.benchmark(net, templates, x)
    timing['identical_ef_reads'] = len(before)
    write_json(dest/'timing.json', timing)
    if smoke:
        return
    lock_selection(dest/'TEST_LOCK.json', dict(parent=file_hash(path), JD=best, selection='VAL patient Dice'))
    anchor = cfg['stages'][0]['anchor']
    old_dec = torch.load(path, map_location='cpu', weights_only=False)['model']
    for split in ('val', 'test'):
        data = exp.val if split == 'val' else parent.heldout(cfg, exp)
        new = parent.eval_rows(net, data, split+'/JD')
        updated = copy.deepcopy(net.seg).cpu()
        net.seg.load_state_dict({k[4:]:t for k,t in old_dec.items() if k.startswith('seg.')})
        old = parent.eval_rows(net, data, split+'/JS1')
        net.seg.load_state_dict(updated.state_dict())
        predictions = lambda rows:[r for r in rows if r['view']=='ef']
        if predictions(new) != predictions(old):
            raise ValueError('EF replay disagrees')
        masks = lambda rows:[r for r in rows if r['view']=='seg']
        frames, stats = paired(masks(old), masks(new))
        def rename(d):
            return {k.replace('S1','JD').replace('S0','JS1'):v for k,v in d.items()}
        ref = read(SOURCE/(split+'.json'))['metrics']
        metrics = parent.js.reduce(new, anchor)[0]
        if (abs(stats['all']['S0']-ref['dice_mean'])>1e-6 or
                abs(metrics['instant']-ref['instant'])>1e-6 or
                abs(stats['all']['S1']-metrics['dice_mean'])>1e-9):
            raise ValueError('Reference or pairing mismatch')
        ef_rows, ef = parent.ef_report(new, split)
        if split == 'val':
            csv_rows(dest/'val_seg.csv', [rename(r) for r in frames])
            csv_rows(dest/'val_ef.csv', [{k.replace('JS1','JD'):v for k,v in r.items()} for r in ef_rows])
            faster = timing['shared']['all_ms'][0] < timing['two']['all_ms'][0]
            delta = metrics['dice_mean']-best['dice']
            if abs(delta) > 1e-5:
                raise ValueError('Dense replay drift')
            lock_selection(dest/'decision.json', dict(J=metrics['joint_score'], split='val',
                dense_minus_cached=delta, faster=faster, identical_ef=True,
                candidate=metrics['joint_score']<=1 and faster))
        else:
            metrics.pop('joint_score')
        print('JD', split, metrics, flush=True)
        write_json(dest/(split+'.json'), dict(metrics=metrics, ef_identical_to_JS1=True,
            ef={g:{k:({('JD' if j=='JS1' else j):a for j,a in v.items()} if isinstance(v,dict) else v)
                   for k,v in d.items()} for g,d in ef.items()},
            seg={k:rename(v) for k,v in stats.items()}, coverage=data.stats()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan','smoke','run'])
    parser.add_argument('--tag', type=safe_name, required=True)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    tag = args.tag+('_smoke' if smoke else '')
    cfg, templates, protocol, path = plan(args.tag, smoke)
    print(protocol, flush=True)
    if args.action=='plan':
        return
    if not protocol['eligible']:
        raise ValueError('JD not authorized by the JS1 VAL gate')
    dest, ckpt = ROOT/'result'/tag, ROOT/'ckpt'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        ckpt.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(ROOT).free < GIB:
            raise OSError('Insufficient disk')
        torch.manual_seed(42)
        torch.set_num_threads(2)
        exp = parent.experiment(cfg)
        net = exp.model.eval().requires_grad_(False)
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['model'], strict=True)
        data = cfg['data']['seg_recipe']['data']
        manifest = _load_manifest(data['coverage_manifest'])
        if 'test' in manifest:
            raise ValueError('Not a development manifest')
        limit = 32 if smoke else None
        tr = [jd.TrainViews(manifest, data['augmentation'], v, limit) for v in range(3)]
        val = NaturalVideos(manifest, 'val', 42, limit=limit)
        if not smoke and (len(tr[0]),len(val)) != (7460,1288):
            raise ValueError('Incorrect cohort')
        if {r[0] for r in val.records} & {r[0] for r in tr[0].records}:
            raise ValueError('Split overlap')
        protocol.update(frozen=jd.signature(net), manifest=file_hash(data['coverage_manifest']))
        lock_selection(dest/'protocol.json', protocol)
        i = next(i for i,c in enumerate(val.cases) if c['frames']>=128)
        x = val[i]['video'][None,:128].cuda()
        with torch.no_grad():
            before = parent.timed_stream([net], x, True)[0]
        device = 'cuda' if torch.cuda.mem_get_info()[0] > 20*GIB else 'cpu'
        if device=='cpu' and not smoke:
            import psutil
            if psutil.virtual_memory().available < 19*GIB:
                raise MemoryError('Insufficient RAM for JD cache')
        dev, val_info = extract(net, [val], device, 'VAL')
        initial = jd.validate(net.seg, dev)
        if not smoke and abs(initial['dice']-read(SOURCE/'val.json')['metrics']['dice_mean']) > 1e-5:
            raise ValueError('JS1 cache failed replay')
        train, train_info = extract(net, tr, device, 'TRAIN')
        write_json(dest/'cache.json', dict(train=train_info, val=val_info, initial=initial))
        best = fit(net, train, dev, dest, ckpt, protocol)
        del train, dev
        gc.collect()
        if (jd.signature(net)!=protocol['frozen'] or any(p.grad is not None for k,p in net.named_parameters()
                                                        if not k.startswith('seg.'))):
            raise ValueError('Frozen weights or gradients changed')
        net.zero_grad(set_to_none=True)
        endpoints(net, path, cfg, exp, templates, dest, x, before, best, smoke)
        names = ['protocol.json','runtime.json','timing.json','cache.json','metrics.csv']
        if not smoke:
            names += ['TEST_LOCK.json','decision.json','val.json','test.json','val_seg.csv','val_ef.csv']
        mark_done(dest, names)


if __name__ == '__main__':
    main()
