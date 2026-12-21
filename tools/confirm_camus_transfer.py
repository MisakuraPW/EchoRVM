"""Confirm one locked CAMUS candidate using three paired training seeds."""
import argparse
import json
from pathlib import Path
from statistics import fmean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_pipeline.artifacts import digest, file_hash
from tools.report_camus_transfer import checked, decision, read, row, select, table


def assess(pairs):
    """The practical effect and a majority must concern the same metric."""
    if len(pairs) != 3:
        raise ValueError('Expected three paired seeds')
    keys = ('EF_MAE', 'mDice', 'MYO', 'A4C_MAE')
    means = [{key: fmean(p[i][key] for p in pairs) for key in keys} for i in (0, 1)]
    pooled = decision(*means, balanced=True)
    changes = [decision(*p, balanced=True) for p in pairs]
    wins = {k: sum(d[k] > 0 for d in changes) for k in pooled if k != 'eligible'}
    supported = [k for k, cutoff in [('ef_gain', .15), ('dice_gain', .20), ('four_gain', .40)]
                 if pooled[k] >= cutoff - 1e-10 and wins[k] >= 2]
    return dict(means=means, deltas=changes, mean_change=pooled, wins=wins, supported=supported,
                promote=bool(pooled['eligible'] and wins['score_gain'] >= 2 and supported))


def confirm(screen, folders):
    initial = read(screen)
    names = initial['baseline'], initial['selected']
    if not initial.get('balanced') or names[0] == names[1]:
        raise ValueError('A candidate must qualify on the balanced development screen first')
    rows, runs, recipes = [], [], {}
    for left, right in folders:
        pair = dict(zip(names, (left, right)))
        selection = select(pair, balanced=True)['arms']
        for name, path in pair.items():
            protocol = checked(path, 'protocol.json')
            seed = protocol['seed']
            # Later optional switches change file hashes even for an unchanged recipe.
            recipe = digest({k: v for k, v in protocol.items() if k not in ('seed', 'code')})
            if recipes.setdefault(name, recipe) != recipe:
                raise ValueError(f'Protocol changed between seeds: {name}')
            if not runs and selection[name] != initial['arms'][name]:
                raise ValueError('First pair must match both original screen checkpoints')
        if any(r['seed'] == seed for r in runs):
            raise ValueError('A seed was reused')
        rows.append([selection[k]['val'] for k in names])
        runs.append(dict(seed=seed, models=selection))
    stats = assess(rows)
    selected = names[int(stats['promote'])]
    return dict(screen=file_hash(screen), split='validation', reference=names[0], candidate=names[1],
                recipes=recipes, runs=runs, **stats, selected=selected,
                checkpoint=initial['arms'][selected]['model'])


def summarize(path, lock, folders):
    keys = ('EF_MAE', 'EF_RMSE', 'EF_bias', 'EF_r', 'EF_R2', 'A4C_MAE',
            'mDice', 'mIoU', 'LV', 'MYO', 'LA', 'HD95_mm', 'ASSD_mm')
    records = []
    for split, file in [('VAL', 'validation.json'), ('TEST', 'testing.json')]:
        for i, name in enumerate([lock['reference'], lock['candidate']]):
            values = []
            for run, pair in zip(lock['runs'], folders):
                metrics = row(name, split, checked(pair[i], file))
                entry = {k: metrics[k] for k in keys}
                records.append(dict(method=name, split=split, seed=run['seed'], **entry))
                values.append(entry)
            for label, fn in [('mean', fmean), ('sd', stdev)]:
                records.append(dict(method=name, split=split, seed=label,
                                    **{k: fn(r[k] for r in values) for k in keys}))
    table(path, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen', type=Path, required=True)
    parser.add_argument('--pair', action='append', nargs=2, type=Path, required=True,
                        metavar=('REFERENCE', 'CANDIDATE'), help='First pair must be the original screen runs')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--report', action='store_true', help='Summarize sealed TEST aggregates after confirmation')
    args = parser.parse_args()
    lock = confirm(args.screen, args.pair)
    path = args.out/'confirmation.json'
    if args.report:
        if not path.exists() or read(path) != lock:
            raise ValueError('Missing or changed three-seed confirmation')
        summarize(args.out/'three_seeds.csv', lock, args.pair)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as f:
            json.dump(lock, f, indent=2, allow_nan=False)
    print(lock['selected'], lock['checkpoint'], lock['mean_change'], lock['wins'])


if __name__ == '__main__':
    main()
