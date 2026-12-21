"""Spatial origin augmentation at the first supervised stage, followed by T6-style JO."""
from pathlib import Path
import torch

from . import ar_joint as joint, ar_joint_stream as js, ar_t6 as grid
from .artifacts import file_hash,verify_done
from utils.final_temporal_data import _rng,_trace_mask

SSL = 'b2a06c2f7f8f61b58089053906aebecb4525c1f71309969c2fe3ce85cacfcecb'
SCALES = dict(ef=8.649749994277954,seg=0.5948553811758757)


def offset(seed,patient,epoch):
    rng = _rng(seed,'T12-C',patient,epoch)
    xy,signs = rng.integers(8,size=2),rng.integers(2,size=2)
    return tuple(grid.residue(int(i),bool(s)) for i,s in zip(xy,signs))


def augment(raw,traces,aug,seed,epoch):
    # Protect every in-window trace, including ones absent from this draw. Never supervise extras.
    sample = joint.original_padding(raw)
    patient,start,n = sample['key']
    labels = list(sample['labels'])
    known = {int(r['target_index']) for r in labels if 'mask' in r}
    for trace in traces:
        i = int(trace['frame'])-start
        if 0<=i<n and i not in known:
            labels.append(dict(mask=torch.from_numpy(_trace_mask(trace)).long(),target_index=i))
            known.add(i)
    prepared = joint.augment_window(dict(sample,labels=labels),aug,seed,epoch)
    masks = [r['mask'] for r in prepared['labels'] if 'mask' in r]
    shifted = grid.augment(dict(video=prepared['video'],mask=torch.stack(masks) if masks else None),
                           offset(seed,patient,epoch))
    moved = iter(shifted['mask'] if masks else ())
    actual = [dict(r,mask=next(moved)) if 'mask' in r else r
              for r in prepared['labels'][:len(sample['labels'])]]
    return dict(sample,video=shifted['video'],labels=actual,spatial=shifted['spatial'],
                fallback=shifted['fallback'],protected=len(known))


class ShiftPairs(joint.PairDataset):
    def _sample(self,entry):
        raw = self.bank[entry[1]]
        return augment(raw,self.bank.cases[raw['patient']]['traces'],self.aug,self.seed,self.epoch.value)


class C(joint.JointExperiment):
    counts = None

    def before_epoch(self,epoch,cfg,selection,beat):
        self.counts = {}
        self.windows = {}
        self.patients = set()
        self.ef_ids = set()
        self.seg_ids = set()
        self.pairs = self.targets = 0
        return self.counts

    def loss(self,samples):
        if self.counts is not None:
            for sample in samples:
                self.pairs += 1
                self.ef_ids.add(sample['ef_id'])
                self.seg_ids.add(sample['seg_id'])
                self.targets += len(sample['seg_targets'])
                for w in sample['windows']:
                    self.patients.add(w['patient'])
                    item = (tuple(w['spatial']),bool(w['fallback']),int(w['protected']))
                    if self.windows.setdefault(joint.canonical_key(w),item)!=item:
                        raise ValueError('Different translations on repeated window')
            if self.pairs==len(self.train):
                hist = [0]*64
                for (dy,dx),_,_ in self.windows.values():
                    hist[8*(dy%8)+dx%8] += 1
                self.counts.update(c_windows=len(self.windows),c_patients=len(self.patients),
                    c_unique_ef=len(self.ef_ids),c_unique_seg=len(self.seg_ids),c_targets=self.targets,
                    c_protected=sum(p for _,_,p in self.windows.values()),
                    c_applied=len(self.windows)-hist[0],c_fallback=sum(f for _,f,_ in self.windows.values()),
                    c_hist=','.join(map(str,hist)))
        return super().loss(samples)


def build_c(cfg,stage,source,device):
    if file_hash(source)!=SSL or stage['loss_scales']!=SCALES:
        raise ValueError('Original A-R400 or C task scales changed')
    base = joint.build(cfg,stage,source,device)
    t = base.train
    if not cfg['smoke'] and t.aug is None:
        raise ValueError('Missing original augmentation')
    train = ShiftPairs(t.ef,t.seg,t.seed,t.draws,t.aug,t.cap)
    exp = C(base.model,train,base.val,base.task,base.metadata,True,False)
    exp.native_config,exp.scales = base.native_config,base.scales
    exp.donors,exp.clean_states,exp.collect_states = None,{},False
    exp.metadata['spatial'] = 'TRAIN only, T12-C post-A4 integer shift, whole canonical window foreground guard'
    return exp


def build_jo(cfg,stage,source,device):
    # Validate the new, independently VAL-selected C instead of weakening the archived parent check.
    src = Path(source)
    folder = Path(stage['parent_result'])
    if (not verify_done(folder) or file_hash(folder/'summary.json')!=stage['summary_sha']
            or file_hash(src)!=stage['c_sha'] or stage['ssl_sha']!=SSL):
        raise ValueError('Invalid T12 C seal')
    import json
    summary = json.loads((folder/'summary.json').read_text())
    if (summary['selected_epoch']!=stage['c_epoch'] or summary['best_file']!=src.name
            or summary['checkpoints'][src.name]['sha256']!=stage['c_sha']
            or summary['protocol_sha256']!=stage['c_identity'] or summary['smoke']!=cfg['smoke']):
        raise ValueError('Different T12 C selection')
    payload = torch.load(src,map_location='cpu',weights_only=False)
    if payload['identity']!=stage['c_identity'] or payload['epoch']!=stage['c_epoch']:
        raise ValueError('Wrong C epoch or protocol')
    base = js.build(cfg,stage,stage['original_c'],device)
    base.model.load_state_dict(payload['model'],strict=True)
    exp = grid.ShiftStream(base.model,grid.Shifted(base.train),base.val,base.task,base.metadata,True,False)
    exp.native_config = base.native_config
    exp.metadata.update(initialization=stage['c_sha'],origin='T6 JO, T12 C selected by original VAL criterion')
    return exp


def unique_draws(epoch,n,size,task):
    original = joint.PairDataset(None,None,42,n,None)
    original.orders = {}
    pool = range(size)
    return len({original._at(pool,epoch*n+i,task) for i in range(n)})


def verify_c(rows,reference):
    if not 8<=len(rows)<=16 or len(reference)!=16 or len(rows)%2:
        raise ValueError('Invalid C duration')
    for r,b in zip(rows,reference[:len(rows)],strict=True):
        if any(r[k]!=b[k] for k in ('epoch','visited_windows','successful_updates','window_sequence_sha256')):
            raise ValueError('C order or sample count changed')
        n = int(r['visited_windows'])
        epoch = int(r['epoch'])-1
        # A draw schedule can straddle permutations. Do not assume all draws are unique.
        if (n!=8108 or int(r['successful_updates'])!=507*(epoch+1)
                or int(r['c_unique_ef'])!=unique_draws(epoch,n,7427,0)
                or int(r['c_unique_seg'])!=unique_draws(epoch,n,14920,1)
                or int(r['c_targets'])!=round(n*float(b['train_seg_targets_per_pair']))
                or abs(float(r['train_frames_per_pair'])-float(b['train_frames_per_pair']))>1e-4):
            raise ValueError('C target exposure changed')
        hist = list(map(int,r['c_hist'].split(',')))
        if (len(hist)!=64 or min(hist)<1 or sum(hist)!=int(r['c_windows']) or
                int(r['c_applied'])!=sum(hist[1:]) or not 0<=int(r['c_fallback'])<=hist[0]):
            raise ValueError('C translation accounting changed')
