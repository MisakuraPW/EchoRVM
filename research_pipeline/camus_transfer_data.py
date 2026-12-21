"""Official CAMUS half-cines. The standalone preparation command is development-only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import time

import cv2
import numpy as np


DATA = Path('/root/autodl-fs/datasets/CAMUS')
CACHE = Path('/root/autodl-tmp/outputs_cr_camus/cache/v1')
VIEWS = ('2CH', '4CH')
CLASSES = ('LV', 'MYO', 'LA')


def patients(root):
    ids = {}
    for name, expected in [('training', 400), ('validation', 50), ('testing', 50)]:
        file = root / 'database_split' / f'subgroup_{name}.txt'
        group = file.read_text(encoding='utf-8-sig').split()
        if len(group) != expected or not all(re.fullmatch('patient[0-9]{4}', i) for i in group):
            raise ValueError(f'Unexpected official split: {name}')
        ids[name] = sorted(group)
    if len({i for g in ids.values() for i in g}) != 500:
        raise ValueError('Repeated or overlapping CAMUS patients')
    return ids


def fit_box(h, w, side=112):
    r = side / max(h, w)
    hh, ww = round(h * r), round(w * r)
    return (side-hh)//2, (side-ww)//2, hh, ww


def resize(images, mask=False, side=112, scale=1):
    y, x, h, w = fit_box(*images.shape[-2:], side)
    y, x, h, w, side = (n*scale for n in (y,x,h,w,side))
    out = np.zeros((len(images), side, side), np.uint8 if mask else np.float32)
    for dest, src in zip(out, images):
        dest[y:y+h, x:x+w] = cv2.resize(src, (w, h), interpolation=(
            cv2.INTER_NEAREST_EXACT if mask else cv2.INTER_AREA))
    return out


def endpoint_order(seq, ends, declared):
    """Match target files to the two stored ends. Never reverse the input using labels."""
    if len(seq) < 2 or ends.shape != (2, *seq.shape[1:]):
        raise ValueError('Invalid half-cine and endpoint dimensions')
    last = len(seq)-1
    if sorted(declared) != [0, last]:
        raise ValueError('Both ED/ES must be actual endpoint frames')
    def matches(order):
        return all(np.allclose(seq[i], ends[j], rtol=0, atol=1e-4) for j,i in enumerate(order))
    if matches(declared):
        return declared
    if matches(declared[::-1]):
        return declared[::-1]
    raise ValueError('ED/ES images do not match the two ends of the recorded cine')


def convert(root, folder, patient, view, side=112, detail=False):
    import SimpleITK as sitk
    case = root / 'database_nifti' / patient
    stem = f'{patient}_{view}'
    dst = folder / (stem + '.npz')
    config = case / f'Info_{view}.cfg'
    files = [case / f'{stem}_{suffix}.nii.gz' for suffix in (
        'half_sequence','ED','ES','ED_gt','ES_gt')]
    stamp = hashlib.sha256(json.dumps([(str(f), f.stat().st_size, f.stat().st_mtime_ns)
                                       for f in [config, *files]]).encode()).hexdigest()
    if dst.is_file():
        with np.load(dst, allow_pickle=False) as data:
            if (str(data['stamp']) == stamp and int(data.get('side', 112)) == side
                    and ('end_images' in data.files) == detail):
                return int(data['length'])
    info = dict(tuple(v.strip() for v in line.split(':', 1))
                for line in config.read_text(encoding='utf-8-sig').splitlines() if ':' in line)
    ef = float(info['EF'])
    images = [sitk.ReadImage(str(f)) for f in files]
    spacing = images[0].GetSpacing()[:2]
    if not 0 < ef < 100 or min(spacing) <= 0 or not all(
            np.allclose(im.GetSpacing()[:2], spacing, atol=1e-5) for im in images):
        raise ValueError('Bad EF or in-plane spacing')
    seq, ed, es, med, mes = [sitk.GetArrayFromImage(im).squeeze() for im in images]
    if (seq.ndim != 3 or len(seq) != int(info['NbFrame']) or not np.isfinite(seq).all()
            or seq.min() < -1e-4 or seq.max() > 255.001 or seq.max() <= 1):
        raise ValueError('Unexpected sequence shape or pixel scale')
    declared = [int(info[phase])-1 for phase in ('ED','ES')]
    order = endpoint_order(seq, np.stack((ed, es)), declared)
    gt = np.stack((med, mes))
    if gt.shape[1:] != seq.shape[1:] or not np.isin(gt, [0,1,2,3]).all():
        raise ValueError('Unexpected original masks')
    gt = gt.astype(np.uint8)
    # Network output order is always the first and last image, even for ES-first cines.
    gt = gt[np.argsort(order)]
    extra = {}
    if detail:
        # Use stored frames in acquisition order, not a phase-specific file as input.
        frames = seq[[0,-1]].astype(np.float32)
        extra = dict(end_images=(resize(frames, side=side, scale=2)/255).astype(np.float16),
                     end_targets=resize(gt, True, side=side, scale=2))
    tmp = dst.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, length=len(seq), ef=ef, view=view, quality=info['ImageQuality'],
                 video=(resize(seq.astype(np.float32), side=side) / 255).astype(np.float16),
                 masks=resize(gt, True, side=side), native=gt, spacing=np.array(spacing)[::-1], side=side,
                 ed_first=(order[0] == 0), cfg_corrected=(order != declared), stamp=stamp, **extra)
    os.replace(tmp, dst)
    return len(seq)


def prepare(root, cache, split, *, lock=None, limit=None, side=112, detail=False):
    if split == 'testing':
        if limit is not None or not lock or not Path(lock).is_file():
            raise ValueError('No TEST preparation without a formal VAL lock')
        record = json.loads(Path(lock).read_text(encoding='utf-8'))
        if (record.get('smoke') is not False or record.get('split') != 'validation'
                or not re.fullmatch('[0-9a-f]{64}', record.get('sha256',''))):
            raise ValueError('Invalid VAL lock')
    if side not in (112, 160) or (detail and side != 112):
        raise ValueError('Unsupported image size')
    import SimpleITK as sitk
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    cv2.setNumThreads(1)
    ids = patients(root)[split][:limit]
    folder = ((cache/'detail224') if detail else (cache if side == 112 else cache/f'side{side}')) / split
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(i, v) for i in ids for v in VIEWS]
    def one(job):
        try:
            return convert(root, folder, *job, side=side, detail=detail)
        except Exception as exc:
            raise RuntimeError(f'{job}: {exc}') from exc
    start = time.monotonic()
    lengths = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,n in enumerate(pool.map(one, jobs), 1):
            lengths.append(n)
            if i == 1 or i % 50 == 0 or i == len(jobs):
                print(f'CAMUS {split} {i}/{len(jobs)} views; {time.monotonic()-start:.1f}s', flush=True)
    print(f'{split}: native frames {min(lengths)}..{max(lengths)}', flush=True)
    return [folder / f'{p}_{v}.npz' for p,v in jobs]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DATA)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--side', type=int, choices=(112, 160), default=112)
    parser.add_argument('--detail', action='store_true')
    args = parser.parse_args()
    for name in ('training','validation'):
        prepare(args.root, args.cache, name, side=args.side, detail=args.detail)
