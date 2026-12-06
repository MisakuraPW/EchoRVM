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


def historical_result(split, task, weights, ef_root, ar_root, ar_tag):
    """Read existing locked A-R observations, never rebuild the old models."""
    if task=='ef':
        from tools.run_ar_ef_geometry import windows

        old = ef_root/f'e0_{split}'
        if not verify_done(old):
            return None
        summary = json.loads((old/'summary.json').read_text(encoding='utf-8'))
        if summary['checkpoint_sha256'] != weights:
            raise ValueError('Historical EF evidence does not use the archived VAL-selected A-R weight')
        return {name:dict(metrics=summary['metrics'][name], evidence=str(old),
                    keys=sorted((r['patient'],r['start'],r['target']) for r in windows(old,name)))
                for name in ('single','five')}
    sfx = 'val_full' if split=='val' else 'test'
    old = ar_root/'result'/f'{ar_tag}_{sfx}'/'seg_full_coverage_ft'
    if not verify_done(old):
        return None
    summary = json.loads((old/'summary.json').read_text(encoding='utf-8'))
    if summary['checkpoint_sha256'] != weights:
        raise ValueError('Historical segmentation evidence does not use the archived VAL-selected A-R weight')
    rows = json.loads((old/'observations.json').read_text(encoding='utf-8'))
    return {'single':dict(metrics=summary['metrics'],evidence=str(old),keys=historical_keys(rows,task))}


def historical_keys(rows, task):
    if task=='ef':
        return sorted((r['patient'],r['source_frame_ids'][0],r['target']) for r in rows)
    return sorted((r['patient'],int(r['source_frame']),int(r['target_position']),int(r['target_pixels']),
                   r.get('coverage_kind',''),int(r.get('left_padding_frames',0))) for r in rows)


def matched_summary(config, output, baseline, ef_root, ar_root, ar_tag):
    """Contrast the two M readouts on exactly the same windows and cite A-R descriptively."""
    from .artifacts import layout
    from .engine import csv_rows

    root = layout(config)['result']
    table = []
    result = dict(baseline=baseline, selection='M checkpoint selected on full VAL under fixed L16',
                  interpretation='A-R vs M is historical and descriptive: additional SSL and FT, early stopping, '
                  'segmentation selection coverage, and real-only boundary encoding can differ. '
                  'Only fixed vs random at the same M checkpoint isolates the inference partition.')
    lock = json.loads((output/'inference_lock.json').read_text(encoding='utf-8'))
    for split, sfx in [('val','val_full'), ('test','test')]:
        parent = root.with_name(root.name+'_'+sfx)
        result[split] = {}
        for spec in config['stages']:
            task, arm = spec['kind'], spec['id']
            if task=='mae':
                continue
            history = historical_result(split,task,baseline[task]['checkpoint_sha256'],ef_root,ar_root,ar_tag)
            modes = {}
            for mode,directory in (('fixed16',parent/arm),('variable_q',parent/'partition_random'/arm)):
                if not verify_done(directory):
                    raise ValueError(f'Unsealed {split} result: {directory}')
                read = lambda name: json.loads((directory/name).read_text(encoding='utf-8'))
                summary = read('summary.json')
                expected = lock['checkpoints'][arm]
                if summary['checkpoint_sha256']!=expected['sha256'] or summary['selected_epoch']!=expected['epoch']:
                    raise ValueError('Inference arm used a different checkpoint from the VAL selection lock')
                modes[mode] = dict(single=dict(metrics=summary['metrics'], patients=read('patients.json'),
                                               observations=read('observations.json')))
                if task=='ef':
                    modes[mode]['five'] = read('multiwindow.json')
            fit = json.loads((root/arm/'summary.json').read_text(encoding='utf-8'))
            result[split][arm] = scores = dict(actual_m_ft_epochs=fit['epoch'], m_ssl_extra_epochs=40,
                                             selected_epoch=lock['checkpoints'][arm]['epoch'], endpoints={})
            for window,m_fixed in modes['fixed16'].items():
                m_var = modes['variable_q'][window]
                a, b = m_fixed['observations'], m_var['observations']
                if frame_coverage(a) != frame_coverage(b):
                    raise ValueError(f'Unmatched {split}/{window} windows in {arm}')
                endpoint = scores['endpoints'][window] = dict(
                    fixed16=m_fixed['metrics'],variable_q=m_var['metrics'],
                    variable_path_change_rate=sum(x['partition_lengths']!=y['partition_lengths']
                                                  for x,y in zip(a,b))/len(a),
                    paired_variable_minus_fixed=paired_bootstrap(m_fixed['patients'],m_var['patients'],
                                                                 'absolute_error' if task=='ef' else 'dice'))
                for label, data in (('M_fixed16',m_fixed),('M_variable_q',m_var)):
                    table.append(dict(arm=label,task=task,split=split,window_mode=window,**data['metrics']))
                if history is None:
                    endpoint['AR400'] = dict(status='archived observation files unavailable')
                    continue
                old = history[window]
                matched = historical_keys(a,task)==old['keys']
                endpoint['AR400'] = dict(metrics=old['metrics'], evidence=old['evidence'], matched_population=matched)
                table.append(dict(arm='AR400_historical',task=task,split=split,window_mode=window,
                                  matched_population=matched,**old['metrics']))
                if matched:
                    fields = ('mae_pp','rmse_pp','bias_pp') if task=='ef' else ('dice_mean','dice_global_mean')
                    endpoint['descriptive_minus_AR400'] = {
                        label:{k: metrics[k]-old['metrics'][k] for k in fields}
                        for label,metrics in (('fixed16',m_fixed['metrics']),('variable_q',m_var['metrics']))}
    write_json(output/'comparison.json',result)
    csv_rows(output/'comparison.csv',table)


def audits(config, output):
    root, tag = Path(config['run']['root']), config['run']['tag']
    for spec in config['stages']:
        if spec['kind'] in {'ef','seg'}:
            task, stage = spec['kind'], spec['id']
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
