"""Train one task-agnostic length router with frozen EF and segmentation scorers."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from models.final_temporal_mae import load_final_model
from research_pipeline.artifacts import code_identity, digest, export_results, file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.cli import configure, source_path
from research_pipeline.config import safe_name
from research_pipeline.engine import Heartbeat, amp_context, build_experiment, csv_rows, update_step, make_scaler
from research_pipeline.metrics import paired_bootstrap, summarize
from research_pipeline.mt_observe import (ARMS, FIXED, TASKS, Observer, action_index, build_bank, cuts, describe,
                                          donors_for, expected_cost, score_windows, target_eligible, task_scales)
from research_pipeline.runtime import choose, loader
from tools.evaluate_patch8_test import locked_checkpoint
from tools.run_variable_clip import read
from tools.watch_pipeline_progress import StageDisplay
from utils.checkpoint import atomic_torch_save
from utils.final_temporal_data import build_manifest
from utils.seed import seed_everything


PARENT = 'variable_clip_m_20261204_probe_fix'
SSL = '0504907f7f6c1772a7c03b2cae53bb2f0e685dc76bcff0fa0a58526f9fb9dacd'
LOCKS = {'ef': (19,'04f0fecb03fc9dbcebc2c75aa1f40906a0485cc2204f08d275c34a61c7dd0248'),
         'seg': (30,'7cfc1be1ac1a856f0448a5f3b05c87e0183a9f73940dd902bd40d6ab1ec8c373')}
SHARD = 128
RESERVE = 5
VIEWS = {'ef_single':'ef','ef_five':'ef','seg':'seg'}


def sources(args):
    parent = args.root/'result'/PARENT
    p = read(parent/'plan.json')
    source = source_path(p,dict(source='@M_ssl/final'))
    if file_hash(source) != SSL:
        raise ValueError('Shared SSL prefix weight does not match the pinned parent')
    checkpoints, requests, manifests = {}, {}, {}
    for task in TASKS:
        _, sealed, ckpt, req = locked_checkpoint(args.root,PARENT,'M_'+task)
        if sealed.get('smoke') or sealed.get('synthetic') or (sealed['selected_epoch'],file_hash(ckpt)) != LOCKS[task]:
            raise ValueError(f'Wrong VAL-selected M {task} weight')
        requests[task], checkpoints[task] = req, str(ckpt)
        data = req['config']['data']
        path = data['manifest' if task=='ef' else 'coverage_manifest']
        manifests[task] = read(path)
        if 'test' in manifests[task] or Path(manifests[task]['root']).resolve() != args.data_root.resolve():
            raise ValueError('Use original TRAIN/VAL manifests with no TEST labels')
    return source, checkpoints, requests, manifests


class Frozen:
    def __init__(self, source, weights, requests, device):
        self.device = device
        self.cfg = requests['ef']['config']
        configure(self.cfg)
        self.shared, config, _ = load_final_model(source)
        self.shared.variable_flat_position = config['model'].get('position_embedding') == 'flat_sinusoid'
        self.shared.to(device).eval().requires_grad_(False)
        self.task = {}
        for task in TASKS:
            req = requests[task]
            exp = build_experiment(req['config'],req['source'],device)
            exp.model.load_state_dict(torch.load(weights[task],map_location='cpu',weights_only=False)['model'],strict=True)
            exp.model.eval().requires_grad_(False)
            self.task[task] = exp

    @torch.inference_mode()
    def descriptors(self, batch):
        # CUDA DataLoader pinning converts ordinary tuples to lists.
        output = {tuple(s['key']):None for s in batch}
        active = [s for s in batch if s['key'][2]>=48]
        if active:
            with amp_context(self.cfg,self.device):
                packed = torch.stack([s['video'][:24] for s in active]).to(self.device, non_blocking=True)
                state,motion = describe(self.shared,packed)
                for i,s in enumerate(active):
                    output[tuple(s['key'])] = (state[i].float().cpu(), motion[i].cpu().half())
        return output

    @torch.inference_mode()
    def score(self, batch, routes=None, descriptors=True):
        # Cache one row per task/target/action, reusing identical single/five observations.
        output = {tuple(s['key']):dict(key=tuple(s['key']),rows=[]) for s in batch}
        if descriptors:
            for key,value in self.descriptors(batch).items():
                output[key]['features'] = value
        pending = defaultdict(list)
        for s in batch:
            key, n = tuple(s['key']),s['key'][2]
            groups = defaultdict(list)
            for label in s['labels']:
                groups[(VIEWS[label['view']],label.get('target_index'))].append(label)
            for (task,target), labels in groups.items():
                if not target_eligible(n,target):
                    actions = [FIXED]
                elif routes is None:
                    actions = [0,1,2]
                else:
                    actions = sorted({a[key] for a in routes.values()})
                for action in actions:
                    item = dict(labels[0],key=key,video=s['video'],patient=key[0],fps=s['fps'],prefix_frames=0)
                    # The tensor itself is already stripped of artificial left padding.
                    item['left_padding_frames'] = 0
                    pending[(task,action)].append((item,labels))
        with amp_context(self.cfg,self.device):
            for (task,action), entries in pending.items():
                exp = self.task[task]
                for start in range(0,len(entries),len(batch)):
                    chunk = entries[start:start+len(batch)]
                    samples, refs = zip(*chunk)
                    rows = score_windows(exp.model,exp,samples,[action]*len(samples),task,False)
                    for s,labels,row in zip(samples,refs,rows,strict=True):
                        for label in labels:
                            thin = dict(row,view=label['view'],sample_id=label['sample_id'],action=action)
                            if task=='seg':
                                thin.update(left_padding_frames=label['left_padding_frames'],
                                            coverage_kind=label['coverage_kind'],target_position=label['target_position'])
                            output[s['key']]['rows'].append(thin)
        return list(output.values())


def run_loader(frozen, dataset, batch, workers):
    stream = loader(dataset,dict(runtime=frozen.cfg['runtime'],training=dict(seed=42,effective_batch=batch)),
                    dict(micro_batch=batch,num_workers=workers),training=False)
    for samples in stream:
        for sample in samples:
            sample['key'] = tuple(sample['key'])
        yield samples


def pilot(frozen, bank, beat, smoke):
    picked = [i for i,k in enumerate(bank.keys) if k[2]==64]
    if not picked:
        raise ValueError('No full W64 in the TRAIN pilot')
    # A fixed workload, not the accidentally easiest random batch for each trial.
    rng = np.random.default_rng(1042)
    subset = torch.utils.data.Subset(bank,rng.permutation(picked)[:64].tolist() if not smoke else picked[:4])
    trials = []
    device = frozen.device
    pool = [(2,0)] if smoke else [(b,w) for b in (4,8,16,32) for w in (0,2)]
    hard_limit = torch.cuda.mem_get_info(device)[0] if device.type=='cuda' else 0
    for batch,workers in pool:
        beat(force=True,phase='autotune',micro_batch=batch,workers=workers)
        selected = dict(micro_batch=batch,num_workers=workers)
        stream = None
        try:
            if device.type=='cuda':
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            read_batches = run_loader(frozen,subset,batch,workers)
            stream = iter(read_batches)
            frozen.score(next(stream))
            if device.type=='cuda':
                torch.cuda.synchronize(device)
            start,count = time.perf_counter(),0
            for samples in stream:
                frozen.score(samples)
                count += len(samples)
            if device.type=='cuda':
                torch.cuda.synchronize(device)
            seconds = time.perf_counter()-start
            peak = torch.cuda.max_memory_reserved(device) if device.type=='cuda' else 0
            total = torch.cuda.get_device_properties(device).total_memory if device.type=='cuda' else 0
            fit = not total or peak <= min(total*.91,hard_limit*.98)
            trials.append(dict(status='ok' if fit else 'headroom',selection=selected,samples_per_second=count/max(seconds,.001),
                               peak_reserved_bytes=peak, peak_allocated_bytes=peak,seconds=seconds,completed=count))
        except torch.cuda.OutOfMemoryError:
            trials.append(dict(status='oom',selection=selected))
        finally:
            del stream
        if trials[-1]['status']=='oom' and workers==0:
            break
    found = [r for r in trials if r['status']=='ok' and r['completed']]
    if not found:
        if smoke and trials[0]['status']=='ok':
            return dict(selected=trials[0]['selection'], trials=trials, windows_per_second=0.)
        raise RuntimeError('No measured candidate fit the evaluation runtime budget')
    winner = choose(found)
    bench = next(iter(run_loader(frozen,subset,winner['selection']['micro_batch'],0)))
    def timed(fn):
        times = []
        for i in range(3):
            if device.type=='cuda':
                torch.cuda.synchronize(device)
            t = time.perf_counter()
            fn()
            if device.type=='cuda':
                torch.cuda.synchronize(device)
            if i:
                times.append(time.perf_counter()-t)
        return float(np.median(times))
    costs = dict(windows=len(bench), shared_prefix_and_motion_seconds=timed(lambda:frozen.descriptors(bench)))
    for action in (0,1,2):
        one = {'measured':{r['key']:action for r in bench}}
        costs[f'only_action_{action}_score_seconds'] = timed(lambda:frozen.score(bench,one,descriptors=False))
    return dict(selected=winner['selection'],trials=trials,windows_per_second=winner['samples_per_second'],
                selected_path_benchmark=costs)


def train_cost(row):
    arr = []
    for task in TASKS:
        by = [[r['cost'] for r in row['rows'] if VIEWS[r['view']]==task and r['action']==a and r['possible']]
              for a in (0,1,2)]
        if not any(by):
            arr.append(None)
        elif not all(by) or len(set(map(len,by)))!=1:
            raise ValueError('Candidate training costs do not cover the same observations')
        else:
            arr.append([float(np.mean(v)) for v in by])
    return dict(key=row['key'],features=row['features'],costs=arr)


@torch.inference_mode()
def replay(frozen, bank):
    checked = {}
    for task,view in (('ef','ef_single'),('seg','seg')):
        i = next(i for i,k in enumerate(bank.keys) if any(r['view']==view for r in bank.windows[k]))
        sample = bank[i]
        label = next(r for r in sample['labels'] if r['view']==view)
        index = int(label['sample_id'].split(':')[1])
        exp = frozen.task[task]
        original = exp.val[index]
        drop = original.get('left_padding_frames',0)
        torch.testing.assert_close(sample['video'],original['video'][drop:],rtol=0,atol=0)
        fields = ('prediction','target') if task=='ef' else ('intersection','predicted_pixels','target_pixels')
        target = 'target' if task=='ef' else 'mask'
        torch.testing.assert_close(label[target],original[target],rtol=0,atol=0)
        with amp_context(frozen.cfg,frozen.device):
            _, old = exp.evaluate_paths([original],mode=16)
        key = sample['key']
        got = frozen.score([sample],{'fixed16':{key:FIXED}},descriptors=False)[0]['rows']
        match, = [r for r in got if r['sample_id']==label['sample_id']]
        if any(old[0][k]!=match[k] for k in fields):
            raise ValueError(f'{task} fixed16 replay disagrees with the parent')
        checked[task] = 'same real video, target, and fixed16 output'
    key = next(k for k in bank.keys if k[2]>=48)
    sample = bank[bank.keys.index(key)]
    first = frozen.descriptors([sample])[key]
    future = sample['video'].clone()
    future[24:] = 0
    altered = dict(sample,video=future,labels=[])
    second = frozen.descriptors([altered])[key]
    for a,b in zip(first,second,strict=True):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    return dict(fixed16_replay=checked, future_and_label_invariance=True)


def shards(frozen, bank, directory, stage, tune, beat, *, routes=None):
    directory.mkdir(parents=True,exist_ok=True)
    result, pending = [],[]
    while len(result)<len(bank):
        path = directory/f'{len(result):07d}.pt'
        if not path.exists():
            break
        saved = torch.load(path,map_location='cpu',weights_only=True)
        count = min(SHARD,len(bank)-len(result))
        if [r['key'] for r in saved]!=bank.keys[len(result):len(result)+count]:
            raise ValueError(f'Unexpected cache keys in {path}')
        result.extend(saved)
    if len(result)==len(bank):
        return result
    beat(force=True,phase=stage,completed=len(result),total=len(bank))
    dataset = torch.utils.data.Subset(bank,range(len(result),len(bank)))
    start, initial = time.perf_counter(),len(result)
    for samples in run_loader(frozen,dataset,tune['micro_batch'],tune['num_workers']):
        if stage=='test_descriptors':
            rows = [dict(key=k,features=v) for k,v in frozen.descriptors(samples).items()]
        else:
            rows = frozen.score(samples,routes,descriptors=routes is None)
            if stage=='train_candidates':
                rows = [train_cost(r) for r in rows]
        pending.extend(rows)
        while len(pending)>=min(SHARD,len(bank)-len(result)) and pending:
            count = min(SHARD,len(bank)-len(result))
            path = directory/f'{len(result):07d}.pt'
            atomic_torch_save(pending[:count],path,min_free_gb=RESERVE)
            result.extend(pending[:count]); del pending[:count]
        completed = len(result)+len(pending)
        beat(phase=stage,completed=completed,total=len(bank),samples_per_second=(completed-initial)/max(time.perf_counter()-start,.001))
    if pending or len(result)!=len(bank):
        raise ValueError('Incomplete candidate extraction')
    return result


@torch.inference_mode()
def route_predictions(model, rows, device, donors=None):
    active = [r for r in rows if r.get('features') is not None]
    lookup = {r['key']:r['features'] for r in active}
    value = {r['key']:FIXED for r in rows}
    for i in range(0,len(active),512):
        chunk = active[i:i+512]
        states = [lookup[donors[r['key']]][0] if donors is not None else r['features'][0] for r in chunk]
        state = torch.stack(states).to(device)
        motion = torch.stack([r['features'][1] for r in chunk]).to(device,dtype=torch.float32)
        action = action_index(model(state,motion)).tolist()
        value.update((r['key'],a) for r,a in zip(chunk,action,strict=True))
    return value


def controls(model, rows, device):
    native = route_predictions(model,rows,device)
    donors = donors_for(native,420013)
    out = dict(native=native,fixed16={k:FIXED for k in native},
               permuted={k:native[d] for k,d in donors.items()},history_swap=route_predictions(model,rows,device,donors))
    for n in set(k[2] for k in native):
        if Counter(v for k,v in native.items() if k[2]==n)!=Counter(v for k,v in out['permuted'].items() if k[2]==n):
            raise ValueError('Shuffled control changed length distribution')
    return out,donors


def observations(rows, route):
    selected = defaultdict(list)
    for row in rows:
        key = row['key']
        chosen = [r for r in row['rows'] if r['action']==(route[key] if r['possible'] else FIXED)]
        if len(chosen)!=len({r['sample_id'] for r in row['rows']}):
            raise ValueError('Each observation must get exactly one prediction')
        for r in chosen:
            selected[r['view']].append(r)
    return selected


def val_score(rows, route, reference, scales):
    obs = observations(rows,route)
    ef = summarize(obs['ef_single'],'ef')[0]['mae_pp']
    seg = summarize(obs['seg'],'seg')[0]['dice_mean']
    return dict(ef_mae_pp=ef,seg_patient_dice=seg,
                score=.5*((reference['ef']-ef)/scales['ef']+(seg-reference['seg'])/scales['seg']))


def fit(train, val, paths, frozen, beat, epochs, seed):
    directory, ckpt = paths['result'],paths['ckpt']
    device = frozen.device
    seed_everything(seed)
    model = Observer(frozen.shared.embed_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    fp32 = {'runtime':{'precision':'fp32'}}
    scaler = make_scaler(fp32,device)
    scales = task_scales(train)
    train_rows = []
    for i,task in enumerate(TASKS):
        items = [r for r in train if r['costs'][i] is not None]
        tensors = [torch.stack([r['features'][j] for r in items]).to(device,dtype=torch.float32) for j in (0,1)]
        train_rows.append((*tensors,torch.tensor([r['costs'][i] for r in items],device=device)))
    fixed = {r['key']:FIXED for r in val}
    ref = observations(val,fixed)
    reference = dict(ef=summarize(ref['ef_single'],'ef')[0]['mae_pp'],seg=summarize(ref['seg'],'seg')[0]['dice_mean'])
    write_json(directory/'TRAIN_scale.json',dict(values=scales,counts={k:len(v[0]) for k,v in zip(TASKS,train_rows)},
                                                 weights={'ef':.5,'seg':.5},fixed16_val=reference))
    last = ckpt/'last.pt'
    progress = dict(epoch=0, best=None, selected_epoch=0, updates=0, history=[])
    if last.exists():
        saved = torch.load(last,map_location=device,weights_only=True)
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer']); progress = saved['progress']
    def save_progress():
        atomic_torch_save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),progress=progress),last,RESERVE)
    steps = max(1,max((len(y[0])+63)//64 for y in train_rows))
    for epoch in range(progress['epoch']+1,epochs+1):
        model.train()
        rng = torch.Generator(device=device).manual_seed(seed+epoch)
        losses = []
        orders = [torch.randperm(len(y[0]),generator=rng,device=device) for y in train_rows]
        for k in range(steps):
            optimizer.zero_grad(set_to_none=True)
            values = []
            for i,task in enumerate(TASKS):
                state,motion,cost = train_rows[i]
                ix = orders[i][torch.arange(k*64,(k+1)*64,device=device)%len(state)]
                values.append(expected_cost(model(state[ix],motion[ix]),cost[ix],scales[task]))
            loss = (values[0]+values[1])*.5
            loss.backward()
            if not update_step(model,optimizer,scaler,1.):
                raise FloatingPointError('Skipped observer update')
            losses.append(float(loss.detach()))
            progress['updates'] += 1
            beat(force=(k==0 and epoch==1),phase='router_training',epoch=epoch,epochs=epochs,completed=k+1,total=steps,
                 successful_updates=progress['updates'],loss=losses[-1])
        model.eval()
        route = route_predictions(model,val,device)
        metrics = val_score(val,route,reference,scales)
        changed = sum(a!=FIXED for a in route.values())/len(route)
        progress['epoch'] = epoch
        line = dict(epoch=epoch,train_loss=float(np.mean(losses)),change_rate=changed,updates=progress['updates'],**metrics)
        if progress['best'] is None or metrics['score']>progress['best']:
            progress.update(best=metrics['score'], selected_epoch=epoch)
            best = ckpt/f'best_{epoch:03d}.pt'
            atomic_torch_save(dict(model=model.state_dict(),epoch=epoch),best,RESERVE)
        progress['history'].append(line)
        save_progress()
        for p in ckpt.glob('best_*.pt'):
            if p.name!=f"best_{progress['selected_epoch']:03d}.pt":
                p.unlink()
        csv_rows(directory/'router_metrics.csv',progress['history'])
        print(json.dumps(line),flush=True)
    best = ckpt/f"best_{progress['selected_epoch']:03d}.pt"
    model.load_state_dict(torch.load(best,map_location=device,weights_only=True)['model'])
    lock = dict(epoch=progress['selected_epoch'],checkpoint=str(best),sha256=file_hash(best),score=progress['best'],
                val_only=True, rule='max equal-scaled full VAL EF MAE and patient Dice gain vs fixed; earliest tie')
    save_identity(directory/'inference_lock.json',lock)
    return model.eval(),lock


def save_identity(path, value):
    if path.is_file() and read(path)!=value:
        raise ValueError(f'Artifact identity changed: {path}; use a new tag')
    if not path.is_file():
        write_json(path,value)


def oracle(rows):
    task_regret, conflicts, joint, paired = defaultdict(list),0,[],0
    costs = [train_cost(r)['costs'] for r in rows]
    for pair in costs:
        for task,c in zip(TASKS,pair):
            if c is not None:
                task_regret[task].append(c[FIXED]-min(c))
        if all(x is not None for x in pair):
            paired += 1
            e,s = (np.asarray(x) for x in pair)
            conflicts += not bool(set(np.flatnonzero(np.isclose(e,e.min(),atol=1e-6,rtol=0))) &
                                  set(np.flatnonzero(np.isclose(s,s.min(),atol=1e-6,rtol=0))))
            joint.append(any(e[a]<e[FIXED] and s[a]<s[FIXED] for a in (0,2)))
    return dict(development_only=True, label_oracle_not_deployment=True,
                candidate_gain={k:dict(count=len(v),mean=float(np.mean(v))) for k,v in task_regret.items()},
                paired_windows=paired, conflict_rate=conflicts/paired if paired else None,
                joint_strict_gain_rate=float(np.mean(joint)) if joint else None)


def report_split(rows, routes, donors, directory):
    directory.mkdir(parents=True,exist_ok=True)
    patient_rows, report = {},{}
    for arm, route in routes.items():
        groups = observations(rows,route)
        report[arm], patient_rows[arm] = {},{}
        for view,kind in VIEWS.items():
            values = groups[view]
            metrics, patients = summarize(values,kind)
            patient_rows[arm][view] = patients
            eligible = [r for r in values if r['possible']]
            changed = [r for r in eligible if r['action']!=FIXED]
            stats = dict(metrics=metrics, possible=len(eligible), changed=len(changed), observations=len(values),
                         eligible_change_rate=len(changed)/len(eligible) if eligible else None,
                         mean_segments=float(np.mean([len(r['lengths']) for r in values])),
                         attention_temporal_groups_sq=float(np.mean([sum(((k+1)//2)**2 for k in r['lengths']) for r in values])),
                         strata={})
            for label,pop in [('eligible',eligible),('short_fallback',[r for r in values if r['real_frames']<48]),
                              ('target_before_cut',[r for r in values if not r['possible'] and r['real_frames']>=48])]:
                if pop:
                    stats['strata'][label] = summarize(pop,kind)[0]
            if kind=='ef':
                for label,pop in [('EF_lt40',[p for p in patients if p['target']<40]),
                                  ('EF_40_to_lt50',[p for p in patients if 40<=p['target']<50]),
                                  ('EF_ge50',[p for p in patients if p['target']>=50])]:
                    if pop:
                        stats['strata'][label] = summarize(pop,kind)[0]
            report[arm][view] = stats
            write_json(directory/f'{arm}_{view}_patients.json',patients)
        report[arm]['actions'] = {str(a):n for a,n in Counter(route.values()).items()}
        active = [k for k in route if k[2]>=48]
        changed = sum(route[k]!=routes['native'][k] for k in active)
        report[arm]['decision_windows'] = dict(eligible=len(active),short_fallback=len(route)-len(active),
                            different_from_native=changed, donor_windows=sum(k!=donors[k] for k in active))
    for arm in ARMS:
        if arm=='native':
            continue
        for view,kind in VIEWS.items():
            report[arm][view]['native_minus_control'] = paired_bootstrap(patient_rows[arm][view],patient_rows['native'][view],
                                                                        'absolute_error' if kind=='ef' else 'dice')
    donor_rows = [dict(window=list(k),donor=list(d),actions={a:r[k] for a,r in routes.items()}) for k,d in donors.items()]
    write_json(directory/'routes.json',donor_rows)
    write_json(directory/'metrics.json',report)
    mark_done(directory,[p.name for p in directory.glob('*.json') if p.name not in ('DONE.json','status.json')])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('plan','smoke','run'))
    parser.add_argument('--tag',required=True)
    parser.add_argument('--root',type=Path,default=Path('/root/autodl-fs/outputs_variable_clip'))
    parser.add_argument('--data-root',type=Path,default=Path('/root/autodl-tmp/datasets/EchoNet-Dynamic'))
    parser.add_argument('--train-patients',type=int,default=1200)
    args = parser.parse_args()
    if not 64<=args.train_patients<=1200:
        parser.error('TRAIN panel bound must be in [64,1200]')
    smoke = args.action=='smoke'
    tag = safe_name(args.tag+('_smoke' if smoke else ''))
    source, checkpoints, requests, manifests = sources(args)
    identity = dict(tag=tag,smoke=smoke,ssl=SSL,heads=LOCKS,source=source,weights=checkpoints,
                    manifests={k:v['manifest_sha256'] for k,v in manifests.items()},epochs=2 if smoke else 24,
                    train_patients=8 if smoke else args.train_patients, seed=42,
                    code=digest(code_identity([__file__])))
    if args.action=='plan':
        print(json.dumps(identity,indent=2)); return
    paths = {key:args.root/key/tag for key in ('result','ckpt','cache')}
    for p in paths.values():
        p.mkdir(parents=True,exist_ok=True)
    output = paths['result']
    beat = Heartbeat(output,15)
    try:
        with run_lock(output), StageDisplay(output,tag):
            if shutil.disk_usage(paths['cache']).free < (RESERVE+1)*1024**3:
                raise OSError('Insufficient disk headroom for compact caches')
            save_identity(output/'protocol.json',json.loads(json.dumps(identity)))
            if not smoke and verify_done(output):
                archive = args.root/'exports'/f'{tag}.zip'
                if not archive.is_file() or not archive.with_suffix('.sha256.json').is_file() or (
                        read(archive.with_suffix('.sha256.json'))['sha256']!=file_hash(archive)):
                    print(export_results(output,archive),flush=True)
                beat(force=True,phase='done')
                return
            beat(force=True,phase='initializing')
            frozen = Frozen(source,checkpoints,requests,torch.device('cuda'))
            t0 = time.monotonic()
            train = build_bank(manifests['ef'],manifests['seg'],'train',42,identity['train_patients'],include_five=False)
            val = build_bank(manifests['ef'],manifests['seg'],'val',42,16 if smoke else None)
            if set(train.cases)&set(val.cases):
                raise ValueError('Supervised TRAIN/VAL patient overlap')
            if not (output/'replay.json').exists():
                write_json(output/'replay.json',replay(frozen,val))
            runtime_path = output/'runtime.json'
            if runtime_path.is_file():
                runtime = read(runtime_path)
            else:
                runtime = pilot(frozen,train,beat,smoke)
                # Candidate budget only, chosen from throughput and before any training scores.
                rate = runtime['windows_per_second']
                capped = max(64,min(identity['train_patients'],int(rate*1200/3))) if not smoke else identity['train_patients']
                runtime['train_patients_per_pool'] = capped
                write_json(runtime_path,runtime)
            tune = runtime['selected']
            if runtime['train_patients_per_pool']!=identity['train_patients']:
                train = build_bank(manifests['ef'],manifests['seg'],'train',42,runtime['train_patients_per_pool'],include_five=False)
            print(json.dumps(dict(runtime=tune,train_windows=len(train),val_windows=len(val))),flush=True)
            tr = shards(frozen,train,paths['cache']/'train','train_candidates',tune,beat)
            va = shards(frozen,val,paths['cache']/'val','val_candidates',tune,beat)
            router,lock = fit(tr,va,paths,frozen,beat,identity['epochs'],42)
            vr,vd = controls(router,va,frozen.device)
            report_split(va,vr,vd,output/'val_full')
            write_json(output/'val_oracle.json',oracle(va))
            if smoke:
                beat(force=True,phase='done',smoke=True)
                print('Smoke complete: TRAIN and VAL only; TEST unopened.',flush=True)
                return
            if file_hash(lock['checkpoint'])!=lock['sha256']:
                raise ValueError('VAL lock hash changed before TEST')
            test = build_manifest(args.data_root,seed=42,recent_frames=64,local_frames=16,max_prefix=0,
                                  splits=('test',),minimum_frames=1)
            save_identity(output/'test_manifest_identity.json',dict(sha256=test['manifest_sha256'],checkpoint=lock['sha256']))
            te = build_bank(test,test,'test',42)
            if set(te.cases)&(set(train.cases)|set(val.cases)):
                raise ValueError('TEST overlaps supervised development')
            descriptors = shards(frozen,te,paths['cache']/'test_desc','test_descriptors',tune,beat)
            choices,donors = controls(router,descriptors,frozen.device)
            rows = shards(frozen,te,paths['cache']/'test','test_scoring',tune,beat,routes=choices)
            report_split(rows,choices,donors,output/'test')
            write_json(output/'summary.json',dict(lock=lock,train_windows=len(train),val_windows=len(val),test_windows=len(te),
                       wall_seconds=time.monotonic()-t0, method='one route; two frozen scorers; separate shared SSL prefix',
                       inference_cost='one shared 16-frame prefix plus lightweight observer; only chosen path per task',
                       attention_cost_note='sum of squared temporal groups is a proxy, not a hardware timing',
                       parameters=sum(p.numel() for p in router.parameters()),
                       cache_bytes=sum(p.stat().st_size for p in paths['cache'].rglob('*.pt'))))
            mark_done(output,['protocol.json','inference_lock.json','summary.json','val_oracle.json','replay.json',
                              'val_full/DONE.json','test/DONE.json','router_metrics.csv'])
            print(export_results(output,args.root/'exports'/f'{tag}.zip'),flush=True)
            beat(force=True,phase='done')
    except BaseException as e:
        beat(force=True,phase='failed',error=repr(e))
        raise


if __name__=='__main__':
    main()
