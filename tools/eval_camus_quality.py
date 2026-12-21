"""Supplement sealed CAMUS runs with quality-stratified results, without re-fitting."""
import argparse
import csv
import math
from pathlib import Path
import re
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_pipeline.artifacts import (digest, export_results, file_hash, mark_done,
                                         run_lock, verify_done, write_json)
from research_pipeline.camus_biplane import fit_train
from research_pipeline.camus_single import choose_view, isolated
from research_pipeline.camus_transfer import Cines, from_protocol
from research_pipeline.camus_transfer_data import DATA, patients, prepare
from research_pipeline.camus_transfer_metrics import LockedTestPairs, evaluate
from tools.report_camus_transfer import checked, row, select
from tools.run_camus_transfer import OUT, SOURCE, T6_HASH, read, restore


def close(actual, expected, metric):
    if not math.isclose(actual, expected, abs_tol=1.e-4):
        raise ValueError(f'Quality replay mismatch on {metric}: {actual} vs {expected}')


def validate(rows, scores):
    """Both the complete panel and its weighted subgroups must recover the archived results."""
    if len(rows) != 20:
        raise ValueError('Expected four scopes with five quality rows each')
    for scope in ('2CH','4CH','paired_worst','views_pooled'):
        group = {r['quality']:r for r in rows if r['scope']==scope}
        if set(group) != {'All','Good','Medium','Poor','Good+Medium'}:
            raise ValueError('Unexpected quality labels')
        total = group['All']
        view = scope in ('2CH','4CH')
        if (total['patients'] != scores['patients'] or
                total['frames'] != scores['patients']*(2 if view else 4)):
            raise ValueError('Incomplete CAMUS coverage')
        metrics = ['mDice', 'mIoU', 'LV', 'MYO', 'LA', 'ED', 'ES']
        ref = scores['native'][scope if view else 'all']
        close(total['mDice'],ref['macro']['dice_pct'],scope)
        close(total['mIoU'],ref['macro']['iou_pct'],scope)
        for c in ('LV','MYO','LA'):
            close(total[c],ref[c]['dice_pct'],c)
        if scope != 'views_pooled':
            metrics += ['EF_MAE', 'EF_bias']
            main = scores['ef_pp'][scope if view else scores.get('primary','mean_views')]
            close(total['EF_MAE'],main['mae'],scope)
            close(total['EF_bias'],main['bias'],scope)
        for target, parts in [('All',('Good','Medium','Poor')),('Good+Medium',('Good','Medium'))]:
            for key in ('views','frames') + (() if scope=='views_pooled' else ('patients',)):
                if sum(group[p][key] for p in parts) != group[target][key]:
                    raise ValueError('Quality groups lost or duplicated observations')
            n = group[target]['frames']
            if n:
                for field in metrics:
                    pooled = sum(group[p]['frames']*group[p][field] for p in parts if group[p]['frames'])/n
                    close(pooled, group[target][field], field)
        if scope == 'paired_worst':
            for name,key in [('Good+Medium','both_good_or_medium'),('Poor','any_poor')]:
                if group[name]['patients']:
                    close(group[name]['EF_MAE'], scores['ef_pp'][key]['mae'], key)


def resolve(output, selection, pairs):
    if pairs['split'] != 'validation':
        raise ValueError('Only a validation comparison may supply the candidate list')
    arms = {pairs['baseline']:pairs, **pairs['arms']}
    by_sha = {a['sha256']:tag for tag,a in arms.items()}
    if len(arms) != len(by_sha) or len(by_sha) != len(selection['arms']) or any(
            not re.fullmatch('[a-zA-Z0-9_-]+', tag) for tag in arms):
        raise ValueError('Unexpected run names or duplicate weights')
    runs = {label:output/'result'/by_sha[record['model']] for label,record in selection['arms'].items()}
    if select(runs, balanced=selection.get('balanced',False)) != selection:
        raise ValueError('Local VAL choice does not match the sealed training runs')
    for folder in runs.values():
        validate(arms[folder.name]['quality'], checked(folder,'validation.json'))
    return runs, arms


def replay_test(args, folder, comparison=None):
    protocol = checked(folder,'protocol.json')
    if (protocol['smoke'] or protocol['source_sha256'] != T6_HASH or
            digest(patients(args.data_root)) != protocol['split']):
        raise ValueError('Invalid split or source')
    side, detail = protocol.get('side',112), protocol.get('detail',False)
    net = from_protocol(args.source, 'cuda', protocol)
    restore(net, args.output/'ckpt'/folder.name, folder, protocol)
    paths = prepare(args.data_root, args.output/'cache/v1', 'testing', side=side, detail=detail,
                    lock=folder/'VAL_LOCK.json')
    data = Cines(paths,'cuda',protocol.get('sampling','native'))
    return evaluate(net,data,checked(folder,'runtime.json')['micro'],native=True,quality=True,
                    test_pairs=comparison)


def independent_readouts(args, folder, dest):
    protocol = checked(folder, 'protocol.json')
    if (protocol['smoke'] or protocol['source_sha256'] != T6_HASH or
            digest(patients(args.data_root)) != protocol['split']):
        raise ValueError('Invalid transfer protocol')
    net = from_protocol(args.source, 'cuda', protocol)
    model_lock = restore(net, args.output/'ckpt'/folder.name, folder, protocol)

    def panel(split, lock=None):
        paths = prepare(args.data_root, args.output/'cache/v1', split, lock=lock,
                        side=protocol.get('side',112), detail=protocol.get('detail',False))
        if len(paths) != (800 if split == 'training' else 100):
            raise ValueError('Incomplete single-view replay')
        return Cines(paths, 'cuda', protocol.get('sampling','native'))

    train = panel('training')
    dev_stamps = list(train.stamps)
    fit = [list(fit_train(train, view=i)) for i in range(2)]
    del train
    if 'mono_fit' in protocol and protocol['mono_fit'] != fit:
        raise ValueError('Changed training-only view calibration')
    validation = panel('validation')
    if digest(dev_stamps + validation.stamps) != protocol['dev']:
        raise ValueError('Development data changed after model selection')
    val = isolated(net, validation, torch.tensor(fit,device='cuda'))
    del validation
    lock = dict(split='validation', smoke=False, sha256=model_lock['sha256'], epoch=model_lock['epoch'],
                name=folder.name, train_fit=fit, validation=val, selected=choose_view(val),
                rule='One view at a time; use half direct + half single shape only for VAL MAE gain >= 0.20 pp')
    path = dest/'single_val_lock.json'
    if path.exists() and read(path) != lock:
        raise ValueError('Changed single-view selection')
    write_json(path,lock)
    print('Single views locked on VAL',lock['selected'],flush=True)
    test = isolated(net, panel('testing',path), torch.tensor(fit,device='cuda'))
    write_json(dest/'single_test.json',dict(lock=file_hash(path), testing=test))


def run(args, dest):
    selection, pairs = read(args.selection), read(args.paired)
    runs, arms = resolve(args.output, selection, pairs)
    manifest = dict(selection=file_hash(args.selection), paired=file_hash(args.paired),
                    selected=selection['selected'], source=T6_HASH,
                    scope='Per-view quality for each view and pooled masks; worse view for paired results. '
                          'Pooled view patient counts may overlap. Good+Medium includes both strata.',
                    code={p.name:file_hash(p) for p in [Path(__file__),
                          Path(__file__).resolve().parents[1]/'research_pipeline/camus_transfer_metrics.py']})
    comparison = LockedTestPairs() if selection.get('balanced') else None
    if comparison is not None:
        manifest.update(test_pairs='After VAL selection; 5000 paired patient draws, seed 20261221, '
                                   'percentile 95% intervals. Differences are candidate minus baseline.')
    if args.isolated:
        manifest['isolated'] = 'Supplement only; single cine per call for the VAL-selected model'
        for name in ('camus_single.py','camus_biplane.py','camus_transfer.py','camus_detail.py'):
            manifest['code'][name] = file_hash(Path(__file__).resolve().parents[1]/'research_pipeline'/name)
    if (dest/'protocol.json').exists() and read(dest/'protocol.json') != manifest:
        raise ValueError('Changed selection or protocol: use a separate tag')
    if verify_done(dest):
        return
    if file_hash(args.source) != T6_HASH:
        raise ValueError('Unexpected EchoNet checkpoint')
    write_json(dest/'protocol.json',manifest)
    records, names = [], ['protocol.json']
    if args.isolated:
        independent_readouts(args,runs[selection['selected']],dest)
        names.extend(['single_val_lock.json','single_test.json'])
    paired_results = {}
    baseline = selection['baseline']
    for i,(name, folder) in enumerate(runs.items(),1):
        print(f'Quality {i}/{len(runs)}: {folder.name}',flush=True)
        path = dest/(folder.name+'.json')
        scores = checked(folder,'testing.json')
        if path.exists() and comparison is None:
            rows = read(path)
        else:
            metrics = replay_test(args,folder,comparison)
            rows = metrics['quality']
        validate(rows, scores)
        if comparison is not None:
            current = row(name, 'TEST', scores)
            if i == 1:
                if name != baseline or metrics['test_pairs']:
                    raise ValueError('Expected VAL baseline first')
                reference = current
            else:
                for k, values in metrics['test_pairs'].items():
                    close(values['baseline'],reference[k],k)
                    close(values['candidate'],current[k],k)
                paired_results[name] = metrics['test_pairs']
        write_json(path,rows)
        names.append(path.name)
        for split, panel in [('VAL',arms[folder.name]['quality']),('TEST',rows)]:
            records.extend(dict(method=name, selected=name==selection['selected'], split=split,
                                **row) for row in panel)
        print('All totals and subgroups matched',flush=True)
    fields = list(dict.fromkeys(k for r in records for k in r))
    with (dest/'quality.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    if comparison is not None:
        write_json(dest/'test_paired.json', dict(baseline=baseline, selected=selection['selected'],
                                                  comparisons=paired_results))
        names.append('test_paired.json')
    mark_done(dest,names+['quality.csv'])
    verify_done(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paired',type=Path,required=True)
    parser.add_argument('--selection',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--data-root',type=Path,default=DATA)
    parser.add_argument('--tag',required=True)
    parser.add_argument('--isolated',action='store_true',help='Also score the selected model one view at a time')
    args = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+',args.tag):
        parser.error('Bad tag')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    dest = args.output/'quality'/args.tag
    with run_lock(dest):
        run(args,dest)
        print(export_results(dest,args.output/'exports'/(args.tag+'.zip')),flush=True)


if __name__ == '__main__':
    main()
