"""Small matched VAL controls. No TEST access or path selection by labels."""

import json
import time
from functools import partial
from pathlib import Path

import torch

from models.variable_clip import fixed_partition, permute_paths
from .artifacts import digest, file_hash, mark_done, verify_done, write_json
from .cli import configure
from .engine import amp_context, build_experiment
from .metrics import paired_bootstrap, summarize
from .variable_clip import path_stats
from tools.evaluate_patch8_test import locked_checkpoint


def collect(exp, cfg, indices, *, mode, explicit=None, sample_paths=False):
    device = torch.device(cfg['runtime']['device'])
    rows, sampled, times, peak = [], [], [], []
    exp.model.eval()
    with torch.no_grad(), amp_context(cfg, device):
        for index in indices:
            samples = [exp.val[index]]
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            _, batch = exp.evaluate_paths(samples, mode=mode, explicit=explicit)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            times.append(time.perf_counter()-start)
            peak.append(torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0)
            rows.extend(batch)
            if sample_paths:
                paths, gens = exp._paths(samples, 'sample', 0)
                _, trace, _ = exp.model(samples,paths,generators=gens)
                sampled.extend([r['lengths'] for r in trace])
    metrics, patients = summarize(rows, exp.task)
    paths = [r['partition_lengths'] for r in rows]
    sizes = [len(r['source_frame_ids']) for r in rows]
    report = dict(metrics=metrics, patients=patients, observations=rows, paths=path_stats(paths,sizes),
                  seconds_per_observation=sum(times)/len(times), peak_allocated_bytes=max(peak), windows=len(rows))
    if sampled:
        report['sampled_paths'] = sampled
        report['sampled_stats'] = path_stats(sampled,sizes)
        report['sample_vs_argmax_change_rate'] = sum(a!=b for a,b in zip(sampled,paths))/len(rows)
    return report


def frame_coverage(rows):
    return [(r['sample_id'], r['patient'], r['source_frame_ids'], r.get('source_frame')) for r in rows]


def matched_summary(config, output):
    """Publish split-specific paired differences without choosing arms on TEST."""
    from .artifacts import layout
    from .engine import csv_rows

    root = layout(config)['result']
    cohorts, table, result = {}, [], {}
    for split, parent in [('val',root), ('test',root.with_name(root.name+'_test'))]:
        result[split] = {}
        primary_patients, five_patients = {}, {}
        for spec in config['stages']:
            task, arm = spec['kind'], spec['id']
            if task=='mae':
                continue
            directory = parent/arm
            if not verify_done(directory):
                raise ValueError(f'Unsealed {split} result: {arm}')
            read = lambda name: json.loads((directory/name).read_text(encoding='utf-8'))
            summary, rows, patients = read('summary.json'), read('observations.json'), read('patients.json')
            coverage = frame_coverage(rows)
            key = (task,split)
            field = 'absolute_error' if task=='ef' else 'dice'
            if key not in cohorts:
                cohorts[key] = (coverage, patients)
            if cohorts[key][0] != coverage:
                raise ValueError(f'Unmatched {split} frames in {arm}')
            base = dict(metrics=summary['metrics'], selected_epoch=summary['selected_epoch'],
                        paired_vs_F=paired_bootstrap(cohorts[key][1],patients,field),
                        grouping=spec['eval_partition'], wall_seconds=summary['wall_seconds'])
            primary_patients[arm] = patients
            table.append(dict(arm=arm, split=split, windows='primary', **base['metrics']))
            if 'multiwindow_metrics' in summary:
                extra = read('multiwindow.json')
                key = (task,split,'five')
                coverage = frame_coverage(extra['observations'])
                if key not in cohorts:
                    cohorts[key] = (coverage,extra['patients'])
                if cohorts[key][0] != coverage:
                    raise ValueError(f'Unmatched five-window source frames in {arm}')
                base['five'] = dict(metrics=extra['metrics'],
                    paired_vs_F=paired_bootstrap(cohorts[key][1],extra['patients'],field))
                five_patients[arm] = extra['patients']
                table.append(dict(arm=arm,split=split,windows='five_distinct',**extra['metrics']))
            result[split][arm] = base
        result[split]['matched_contrasts'] = {}
        for task,field in (('ef','absolute_error'),('seg','dice')):
            for a,b in (('F','M'), ('Fplus','Mplus'), ('Mplus','J'), ('Fplus','J')):
                first, second = f'{a}_{task}', f'{b}_{task}'
                contrast = dict(primary=paired_bootstrap(primary_patients[first],primary_patients[second],field))
                if first in five_patients:
                    contrast['five'] = paired_bootstrap(five_patients[first],five_patients[second],field)
                result[split]['matched_contrasts'][f'{second}_minus_{first}'] = contrast
    write_json(output/'comparison.json',result)
    csv_rows(output/'comparison.csv',table)


def audits(config, output):
    root, tag = Path(config['run']['root']), config['run']['tag']
    for task in ('ef','seg'):
        for stage in (f'M_{task}', f'A_{task}', f'J_{task}'):
            directory = output/stage
            _, summary, path, request = locked_checkpoint(root,tag,stage)
            binding = dict(weights=file_hash(path), selection_epoch=summary['selected_epoch'], split='val',
                           seed=420013, conditional_on_same_weights=True)
            if verify_done(directory):
                if json.loads((directory/'protocol.json').read_text()) != binding:
                    raise ValueError('Audit weights differ from the locked result')
                continue
            cfg = request['config']
            configure(cfg)
            exp = build_experiment(cfg,request['source'],torch.device(cfg['runtime']['device']))
            exp.model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'],strict=True)
            exp.model.requires_grad_(False)
            groups = {}
            for index, record in enumerate(exp.val.dataset.records):
                groups.setdefault(record['patient'], []).append(index)
            ids = sorted(groups,key=lambda patient:digest([binding['seed'],patient]))
            n_dev = min(48,max(1,len(ids)//3))
            dev = [i for p in ids[:n_dev] for i in groups[p]]
            panel_ids = ids[n_dev:n_dev+128]
            if not panel_ids and not config.get('smoke'):
                raise ValueError('Separate development and audit patients are required')
            panel = [i for p in (panel_ids or ids[:n_dev]) for i in groups[p]]
            evaluate = partial(collect,exp,cfg)
            field = 'mae_pp' if task=='ef' else 'dice_mean'
            candidates = [n for n in (8,16,32,64) if n<=cfg['stage']['length_cap']]
            dev_scores = {n:evaluate(dev,mode=n)['metrics'][field] for n in candidates}
            fixed = min(candidates,key=lambda n: (dev_scores[n] if task=='ef' else -dev_scores[n],n))
            policy = exp.model.policy is not None
            native = evaluate(panel,mode='argmax' if policy else 'random',sample_paths=policy)
            rows = native['observations']
            donor_map, donors = permute_paths([r['sample_id'] for r in rows],
                             [len(r['source_frame_ids']) for r in rows], [r['partition_lengths'] for r in rows], binding['seed'])
            permuted = evaluate(panel,mode=16,explicit=donor_map)
            best_fixed = evaluate(panel,mode=fixed)
            fixed16 = best_fixed if fixed==16 else evaluate(panel,mode=16)
            comparison = {}
            for name, arm in [('permuted',permuted),('best_development_fixed',best_fixed),('fixed16',fixed16)]:
                if frame_coverage(arm['observations'])!=frame_coverage(rows):
                    raise ValueError('VAL audit cohort/source frames changed across arms')
                comparison[name] = paired_bootstrap(arm['patients'],native['patients'],
                                                     'absolute_error' if task=='ef' else 'dice')
            paths = [r['partition_lengths'] for r in rows]
            changed = sum(tuple(p)!=fixed_partition(len(r['source_frame_ids']),16) for p,r in zip(paths,rows))/len(rows)
            write_json(directory/'protocol.json',binding)
            write_json(directory/'audit.json',dict(policy=policy, best_fixed_length=fixed, dev_scores=dev_scores,
                       development_ids=ids[:n_dev], panel_ids=panel_ids or ids[:n_dev], permutation_donors=donors,
                       permutation_paths=donor_map, native_vs_fixed16_change_rate=changed, native=native,
                       permuted=permuted, best_fixed=best_fixed, fixed16=fixed16, paired_native_minus_control=comparison))
            mark_done(directory,['protocol.json','audit.json'])
            print(f'{stage}: matched VAL inference audit complete ({len(rows)} windows)',flush=True)
