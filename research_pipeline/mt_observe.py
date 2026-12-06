"""Shared causal observation, frozen task scoring, and matched window identities."""

from collections import defaultdict
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.variable_clip import fixed_partition, segment
from research_pipeline.coverage_repair import CoverageDataset
from utils.echo_input import read_echo_input
from utils.final_temporal_data import WindowDataset, _close, _file_provenance, _prepare_video, _trace_mask


FIXED = 1
TASKS = ('ef', 'seg')
ARMS = ('native', 'fixed16', 'permuted', 'history_swap')
PATHS = ((16, 8, 24), (16, 16, 16), (16, 24, 8))


def cuts(length, action):
    if not 1 <= length <= 64 or not 0 <= action < len(PATHS):
        raise ValueError('Invalid real window length or action')
    if length < 48:
        return fixed_partition(length, 16)
    return PATHS[action] + ((length-48,) if length > 48 else ())


def target_eligible(length, position):
    return length >= 48 and (position is None or 16 <= position < length)


def action_index(logits):
    # Exact ties use fixed16 before the two alternatives.
    return torch.tensor([1, 0, 2], device=logits.device)[logits[..., [1, 0, 2]].argmax(-1)]


class Observer(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.motion = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.GELU(),
                                    nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.GELU(),
                                    nn.AdaptiveAvgPool2d((3,3)), nn.Flatten(), nn.Linear(216,48), nn.GELU())
        self.history = nn.Sequential(nn.LayerNorm(state_dim), nn.Linear(state_dim,48), nn.GELU())
        self.choice = nn.Sequential(nn.Linear(96,64), nn.GELU(), nn.Linear(64,3))

    def forward(self, state, last_eight):
        return self.choice(torch.cat((self.motion(last_eight), self.history(state)), dim=-1))


def describe(backbone, videos):
    if videos.shape[1] != 24:
        raise ValueError('Observer receives exactly the first 24 arrived frames')
    _, state, _ = segment(backbone, videos[:, :16], None)
    b = len(videos)
    motion = F.avg_pool2d(videos[:, 16:24, 0].float().reshape(b*8,1,112,112), 7).reshape(b,8,16,16)
    return state.reshape(b,-1), motion


def score_windows(model, exp, samples, actions, task, boundaries):
    if task == 'ef' and any(len(s['video']) != 64 for s in samples):
        raise ValueError('EF supervision requires an original dense W64')
    paths = [cuts(len(s['video']),a) for s,a in zip(samples,actions,strict=True)]
    prediction, _, _ = model(samples, paths)
    if task == 'ef':
        truth = torch.stack([s['target'] for s in samples]).to(prediction.device)
        cost = (prediction.float().reshape_as(truth)*100-truth).abs()
    else:
        truth = torch.stack([s['mask'] for s in samples]).to(prediction.device)
        truth = F.one_hot(truth,2).permute(0,3,1,2).float()
        prob = prediction.float().softmax(1)
        cross = (prob*truth).sum((2,3))
        cost = (1-(2*cross+1e-5)/(prob.sum((2,3))+truth.sum((2,3))+1e-5)).mean(1)
    rows = exp._rows(prediction, samples, boundaries)
    for s,r,path,c in zip(samples,rows,paths,cost.tolist(),strict=True):
        start, length = s['key'][1:]
        r.update(window_key=list(s['key']), source_start=start, real_frames=length, lengths=list(path),
                 possible=target_eligible(length,s.get('target_index')), cost=c)
    return rows


def donors_for(keys, seed):
    """Equal lengths and different patients, preserving each action multiplicity exactly."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(lambda: defaultdict(list))
    keys = sorted(set(keys))
    for key in keys:
        if key[2] >= 48:
            groups[key[2]][key[0]].append(key)
    out = {k:k for k in keys}
    for n in sorted(groups):
        chunks = [groups[n][p] for p in sorted(groups[n])]
        if len(chunks) < 2:
            continue
        for group in chunks:
            rng.shuffle(group)
        rng.shuffle(chunks)
        largest = max(chunks,key=len)
        others = sum(map(len,chunks))-len(largest)
        del largest[others:]
        shift = max(map(len,chunks))
        order = [k for chunk in chunks for k in chunk]
        for i,k in enumerate(order):
            donor = order[(i+shift)%len(order)]
            if k[0] == donor[0]:
                raise AssertionError('Permutation used the same patient')
            out[k] = donor
    return out


def task_scales(rows):
    values = {}
    for i,task in enumerate(TASKS):
        delta = [abs(float(row['costs'][i][a])-float(row['costs'][i][FIXED]))
                 for row in rows if row['costs'][i] is not None for a in (0,2)]
        if not delta:
            raise ValueError(f'No effective TRAIN supervision for {task}')
        values[task] = max(float(np.mean(delta)), .1 if task == 'ef' else .002)
    return values


def expected_cost(logits, costs, scale):
    return (logits.softmax(-1)*(costs-costs[:, FIXED:FIXED+1])/scale).sum(-1).mean()


def build_bank(ef_manifest, seg_manifest, split, seed, cap=None, include_five=True, epoch=0):
    from tools.run_ar_ef_pairing import uniform_starts

    train = split == 'train'
    ef = WindowDataset(ef_manifest,split,task='ef',recent_frames=64,local_frames=16,
                       max_prefix=0,training=train,seed=seed,allow_test=split=='test')
    seg = CoverageDataset(seg_manifest,split,training=train,seed=seed,allow_test=split=='test',
                          positions='balanced' if train else 'all')
    if train:
        ef.set_epoch(epoch)
        seg.set_epoch(epoch)
    def panel(patients):
        patients = sorted(set(patients))
        if cap is None:
            return set(patients)
        rng = np.random.default_rng(seed)
        return set(rng.permutation(patients)[:cap])

    ef_ids = panel(r['patient'] for r in ef.records)
    seg_ids = panel(r['patient'] for r in seg.records)
    cases, windows = {}, {}

    def register(case, key, record):
        source = {k:case[k] for k in ('patient','path','frames','source_bytes','source_mtime_ns','ef','traces','fps')}
        old = cases.setdefault(case['patient'], source)
        if old != source:
            raise ValueError('Two task manifests disagree on the source video or labels')
        windows.setdefault(key,[]).append(record)

    for i,r in enumerate(ef.records):
        patient = r['patient']
        if patient not in ef_ids:
            continue
        case = ef.cases[patient]
        start = ef.get_record(i)['recent_start']
        key = (patient,start,64)
        register(case,key,dict(view='ef_single',sample_id=f'ef_single:{i}'))
        if train:
            # An independently sampled EF window may also contain original trace labels.
            for trace in case['traces']:
                position = int(trace['frame']) - start
                if 0 <= position < 64:
                    register(case,key,dict(view='seg',sample_id=f'paired:{i}:{position}',
                                           target_index=position,target_position=position,
                                           coverage_kind='paired_on_independent_ef_window',left_padding_frames=0))
        elif include_five:
            for z in uniform_starts(case['frames']):
                register(case,(patient,z,64),dict(view='ef_five',sample_id=f'ef_five:{i}:{z}'))
    for i,r in enumerate(seg.records):
        patient = r['patient']
        if patient not in seg_ids:
            continue
        case = seg.cases[patient]
        frame = int(r['target_frame'])
        if 'legacy_index' in r:
            record = seg.legacy.get_record(r['legacy_index'])
            position = int(record['target_position'])
            start, length, drop = frame-position, 64, 0
            kind = 'legacy_complete_context'
        else:
            padded = min(64,max(16,math.ceil((frame+1)/16)*16))
            drop = max(0,padded-frame-1)
            start, length = max(0,frame+1-padded), padded-drop
            position = padded-1
            kind = 'short_causal_context'
        register(case,(patient,start,length),dict(view='seg',sample_id=f'seg:{i}',target_index=position-drop,
                        target_position=position,coverage_kind=kind,left_padding_frames=drop))
    if train:
        for key, items in windows.items():
            # Do not count an identical mask twice if a sampled window naturally matches.
            seen, unique = set(), []
            for r in reversed(items):
                if r['view'] == 'seg':
                    if r['target_index'] in seen:
                        continue
                    seen.add(r['target_index'])
                unique.append(r)
            windows[key] = unique
    return Bank(cases,windows,order_by_length=train)


class Bank(torch.utils.data.Dataset):
    def __init__(self, cases, windows, order_by_length=False):
        self.cases, self.windows = cases, windows
        self.keys = sorted(windows,key=(lambda k:(k[2],k)) if order_by_length else None)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        key = self.keys[index]
        patient,start,n = key
        case = self.cases[patient]
        path = Path(case['path'])
        before = _file_provenance(path)
        if any(before[k]!=case[k] for k in ('source_bytes','source_mtime_ns')):
            raise ValueError('Video changed after manifest sealing')
        raw = read_echo_input(path,'gray_repeat3')
        try:
            if len(raw)!=case['frames'] or tuple(raw.shape[1:3])!=(112,112):
                raise ValueError('Unexpected native video shape')
            video,_ = _prepare_video(np.asarray(raw[start:start+n]).copy(),None,None,0)
        finally:
            _close(raw)
        if _file_provenance(path)!=before or len(video)!=n:
            raise ValueError('Video changed during read or window incomplete')
        masks = {}
        labels = []
        for r in self.windows[key]:
            if r['view'] == 'seg':
                t = r['target_index']
                if t not in masks:
                    trace = next(x for x in case['traces'] if x['frame']==start+t)
                    masks[t] = torch.from_numpy(_trace_mask(trace)).long()
                labels.append(dict(r,target_frame=start+t,mask=masks[t]))
            else:
                labels.append(dict(r,target=torch.tensor(case['ef'],dtype=torch.float32)))
        return dict(key=key,video=video,labels=labels,patient=patient,fps=case['fps'])
