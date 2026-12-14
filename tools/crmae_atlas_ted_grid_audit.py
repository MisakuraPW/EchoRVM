"""Offline TED 1-25 image-only audit against physically verified CAMUS endpoints."""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_pipeline.artifacts import write_json
from tools.crmae_figure_atlas import DEFAULT, opaque
from tools.prepare_ted_atlas import match_endpoints, normalize, read_cfg, resize


MIN_SCORE = .995
MIN_MARGIN = .005


def grid(image):
    """Spatial size, spacing, origin and 2D direction, excluding the time axis."""
    dim = image.GetDimension()
    direction = np.asarray(image.GetDirection()).reshape(dim, dim)
    if dim not in (2, 3) or np.any(np.abs(direction[2:, :2]) > 1e-6):
        raise ValueError('Not an in-plane image')
    return (image.GetSize()[:2], tuple(np.round(image.GetSpacing()[:2], 6)),
            tuple(np.round(image.GetOrigin()[:2], 6)), tuple(np.round(direction[:2, :2].ravel(), 6)))


def square_projection(array, source_grid):
    """If dy=dx/2, sample the fixed physical points y=0,2dy,... without registration."""
    (width, height), (dx, dy), origin, direction = source_grid
    if array.shape != (height, width) or dx <= 0 or abs(dx - 2*dy) > 1e-6:
        raise ValueError('Expected the native 2:1 spacing grid')
    return array[::2], ((width, (height+1)//2), (dx, dx), origin, direction)


def pixels(array):
    uint8 = array.astype(np.uint8)
    if not np.array_equal(array, uint8):
        raise ValueError('Pixels are not exactly representable as native uint8')
    return hashlib.sha256(uint8.tobytes()).hexdigest()


def packed(array, spatial):
    return spatial, pixels(array)


def projected_score_pass(score, margin):
    return score >= MIN_SCORE and margin >= MIN_MARGIN


def audit(ted_root, camus_root):
    import SimpleITK as sitk

    def images(folder, name, extension):
        for phase in ('ED', 'ES'):
            img = sitk.ReadImage(str(folder/f'{name}_4CH_{phase}.{extension}'))
            yield sitk.GetArrayFromImage(img).squeeze(), grid(img)

    def split(name):
        return set((camus_root/'database_split'/f'subgroup_{name}.txt').read_text().split())

    train, val, test = (split(s) for s in ('training', 'validation', 'testing'))
    if not train or not val or train & val or (train | val) & test:
        raise ValueError('CAMUS development split not disjoint')
    names = sorted(train | val)
    if not all(re.fullmatch(r'patient\d+', name) for name in names):
        raise ValueError('Invalid CAMUS development ID')

    native = defaultdict(list)
    counts = Counter()
    for name in names:
        folder = camus_root/'training'/name
        if not all((folder/f'{name}_4CH_{p}.mhd').is_file() for p in ('ED', 'ES')):
            continue
        counts['native_training_with_development_id'] += 1
        pairs = list(images(folder, name, 'mhd'))
        try:
            key = tuple(packed(*square_projection(a, g)) for a, g in pairs)
        except ValueError:
            counts['native_unsupported_grid'] += 1
            continue
        native[key].append(name)

    full_refs, keys = [], {}
    for name in names:
        pairs = list(images(camus_root/'database_nifti'/name, name, 'nii.gz'))
        full_refs.append(np.stack([normalize(resize(a)) for a, _ in pairs]))
        try:
            key = tuple(packed(a, g) for a, g in pairs)
        except ValueError:
            counts['nifti_not_native_uint8'] += 1
            continue
        keys.setdefault(key, []).append(name)
    verified = {v[0]: native[k][0] for k, v in keys.items() if len(v) == len(native.get(k, ())) == 1}
    counts['verified_unique_mhd_to_dev_nifti'] = len(verified)
    counts['different_folder_id'] = sum(n != m for n, m in verified.items())
    refs = np.stack(full_refs)

    attempts = []
    for number in range(1, 26):
        row = dict(ted_index=number)
        attempts.append(row)
        folder = f'patient{number:03d}'
        prefix = ted_root/folder/f'{folder}_4CH_'
        try:
            meta = read_cfg(Path(str(prefix)+'info.cfg'))
            image = sitk.ReadImage(str(prefix)+'sequence.mhd')
            cine = sitk.GetArrayViewFromImage(image)
            ed, es, n = int(meta['ED'])-1, int(meta['ES'])-1, int(meta['NbFrame'])
            if cine.ndim != 3 or ed != 0 or not 0 < es < n-2 or n != len(cine):
                raise ValueError('Unexpected TED phase or shape')
            endpoints = cine[ed], cine[es]
            ted_grid = grid(image)
            projected = [square_projection(a, ted_grid)[0] for a in endpoints]
            i, score, margin = match_endpoints(*projected, refs)
            name = names[i]
            row.update(isotropic_score=score, isotropic_margin=margin, candidate=opaque(name),
                       candidate_split='TRAIN' if name in train else 'VAL')
            if name not in verified:
                row['status'] = 'unverified_original_mapping'
                continue
            raw = verified[name]
            native_pair = list(images(camus_root/'training'/raw, raw, 'mhd'))
            if any(g != ted_grid for _, g in native_pair):
                row['status'] = 'different_native_grid'
                continue
            scores = [float(normalize(a) @ normalize(b)) for (a, _), b in zip(native_pair, endpoints)]
            exact = all(np.array_equal(a, b) for (a, _), b in zip(native_pair, endpoints))
            row.update(native_ed_score=scores[0], native_es_score=scores[1], exact_native_both=exact,
                       original_id_matches_nifti=raw == name)
            if not projected_score_pass(score, margin):
                row['status'] = 'below_original_dual_endpoint_gate'
            elif min(scores) < MIN_SCORE:
                row['status'] = 'native_dual_endpoint_below_gate'
            else:
                row['status'] = 'image_verified'
        except (RuntimeError, ValueError, FileNotFoundError, KeyError) as exc:
            row.update(status='unreadable_or_unsupported', error_type=type(exc).__name__)
    return dict(attempts=attempts, counts=dict(counts), status_counts=dict(Counter(r['status'] for r in attempts)),
                candidate_range=[1, 25], full_dev_references=len(names), min_score=MIN_SCORE, min_margin=MIN_MARGIN,
                labels_read=False, scope='Image-only audit; no TED or CAMUS masks opened',
                mapping='Unique byte-exact ED and ES after fixed physical y=0,2dy,... projection of original CAMUS images',
                acceptance='Same original 48x48 ED/ES match on common physical sampling across full development cohort; '
                           'plus verified native mapping, both native grids equal and both native similarities >= min_score')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ted-root', type=Path, default=Path('G:/SRTP/dataset/TED/_direct_batch/database'))
    p.add_argument('--camus-root', type=Path, default=Path('G:/SRTP/dataset/CAMUS'))
    p.add_argument('--output', type=Path, default=DEFAULT)
    args = p.parse_args()
    result = audit(args.ted_root, args.camus_root)
    path = args.output/'probe_ted_native_grid.json'
    write_json(path, result)
    print(f'{path}: {result["counts"]}; {result["status_counts"]}', flush=True)


if __name__ == '__main__':
    main()
