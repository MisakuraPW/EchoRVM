"""S1: one continuous A-R trajectory per cine, one loss per true trace."""
from pathlib import Path
from collections import Counter
import multiprocessing

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F

from . import stage_a
from .artifacts import digest
from .readout_calibration import CalibratedExperiment
from .metrics import summarize,segmentation_row
from utils.final_temporal_data import (_load_manifest,_rng,_trace_mask,_prepare_video,
                                      read_echo_input,_close)
from utils.augmentation import build_echo_augment_config


def extent(n,targets,train):
    if n<=0 or not targets or min(targets)<0 or max(targets)>=n:
        raise ValueError('Out-of-bounds trace or empty patient')
    end = max(targets)+1 if train else n
    padded = (end+15)//16*16
    return min(n,padded),max(0,padded-n)


def pad_tail(x,count):
    if not 0<=count<16 or (len(x)+count)%16:
        raise ValueError('Only the last incomplete clip can be right-padded')
    return torch.cat([x,x[-1:].expand(count,-1,-1,-1)]) if count else x


class NaturalVideos(torch.utils.data.Dataset):
    def __init__(self,manifest,split,seed,augmentation=None,limit=None,allow_test=False):
        if split not in ('train','val') and not (split=='test' and allow_test):
            raise ValueError('No held-out access before lock')
        self.train,self.seed = split=='train',seed
        self.epoch = multiprocessing.Value('q',0)
        self.aug = None
        if self.train:
            self.aug,per_frame,_ = build_echo_augment_config(augmentation,112)
            if per_frame or self.aug.img_size!=112:
                raise ValueError('Need coherent native A4')
        self.cases = [c for c in manifest[split] if c['traces']][:limit]
        self.records = []
        for c in self.cases:
            targets = tuple(sorted(t['frame'] for t in c['traces']))
            if len(set(targets))!=len(targets):
                raise ValueError('Duplicate annotation frame')
            real,pad = extent(c['frames'],targets,self.train)
            self.records.append((c['patient'],targets,real,pad))

    def __len__(self):
        return len(self.records)

    def set_epoch(self,epoch):
        self.epoch.value = epoch

    def stats(self):
        return dict(cases=len(self),targets=sum(len(t) for _,t,_,_ in self.records),
                    real=sum(n for _,_,n,_ in self.records),padding=sum(p for _,_,_,p in self.records),
                    clips=sum((n+p)//16 for _,_,n,p in self.records),
                    padded_cines=sum(p>0 for _,_,_,p in self.records),
                    targets_in_tail=sum(p>0 and f>=n+p-16 for _,t,n,p in self.records for f in t),
                    bins=dict(Counter(bin_name(f) for _,t,_,_ in self.records for f in t)))

    def __getitem__(self,i):
        c = self.cases[i]
        patient,targets,real,pad = self.records[i]
        path = Path(c['path'])
        if path.stat().st_size!=c['source_bytes'] or path.stat().st_mtime_ns!=c['source_mtime_ns']:
            raise ValueError('Source changed')
        raw = read_echo_input(path,'gray_repeat3')
        try:
            if len(raw)!=c['frames'] or raw.shape[1:3]!=(112,112):
                raise ValueError('Expected native gray')
            x = np.array(raw[:real],copy=True)
        finally:
            _close(raw)
        masks = np.stack([_trace_mask(t) for t in sorted(c['traces'],key=lambda t:t['frame'])],-1) if targets else None
        seed = int(_rng(self.seed,'natural',i,self.epoch.value).integers(2**32))
        # The existing nearest-neighbour zoom transforms both mask channels at once.
        video,mask = _prepare_video(x,masks,self.aug,seed)
        if targets:
            mask = mask.reshape(112,112,len(targets)).permute(2,0,1).contiguous()
        return dict(video=pad_tail(video,pad),patient=patient,targets=targets,mask=mask,
                    fps=c['fps'],nframes=c['frames'],pad=pad,prefix_frames=0,sample_id=str(i),
                    frame_indices=torch.arange(real+pad).clamp_max(real-1))


def bin_name(f):
    return '0_15' if f<16 else '16_63' if f<64 else '64_127' if f<128 else '128plus'


def ordered_targets(samples):
    return [(i,j,f) for i,s in enumerate(samples) for j,f in enumerate(s['targets'])]


def decode(net,samples,*,dense=False,recompute=False):
    # Shrink only at completed cine boundaries. Survivor order never changes.
    order = sorted(range(len(samples)),key=lambda i:-len(samples[i]['video']))
    lengths = [len(samples[i]['video']) for i in order]
    if not lengths or any(n%16 or not n for n in lengths):
        raise ValueError('Expected complete clips')
    device = next(net.parameters()).device
    state,found = None,{}
    for start in range(0,lengths[0],16):
        k = sum(n>start for n in lengths)
        clip = torch.stack([samples[i]['video'][start:start+16] for i in order[:k]]).to(device,non_blocking=True)
        indices = [(r,i,j,(f-start)//2) for r,i in enumerate(order[:k])
                   for j,f in enumerate(samples[i]['targets']) if start<=f<start+16]
        def step(x,previous,indices=indices):
            outputs = net.backbone.stream_clip(x,previous)
            z = outputs['features']
            if dense:
                maps = z.flatten(0,1)
            else:
                maps = torch.stack([z[r,a] for r,_,_,a in indices]) if indices else None
            return outputs['final_state'],maps
        prev = state[:k] if state is not None else None
        if recompute and torch.is_grad_enabled():
            state,maps = checkpoint(step,clip,prev,use_reentrant=False)
        else:
            state,maps = step(clip,prev)
        if dense:
            pred = net.head(maps,14)
            for r,i,j,a in indices:
                found[i,j] = pred[r*8+a].clone()
        elif indices:
            for row,(_,i,j,_) in enumerate(indices):
                found[i,j] = maps[row]
    stacked = torch.stack([found[i,j] for i,j,_ in ordered_targets(samples)])
    return stacked if dense else net.head(stacked,14)


def objective(pred,samples):
    refs = ordered_targets(samples)
    truth = torch.stack([samples[i]['mask'][j] for i,j,_ in refs]).to(pred.device)
    labels = F.one_hot(truth.long(),2).permute(0,3,1,2).float()
    prob = pred.float().softmax(1)
    dice = (2*(prob*labels).sum((2,3))+1e-5)/(prob.sum((2,3))+labels.sum((2,3))+1e-5)
    loss = (1-dice).mean(1)
    weights = loss.new_tensor([1/len(samples[i]['targets']) for i,_,_ in refs])
    return (loss*weights).sum()/len(samples)


def observations(logits,samples):
    preds = logits.argmax(1).cpu().numpy()
    output = []
    for pred,(i,j,f) in zip(preds,ordered_targets(samples)):
        s = samples[i]
        areas = s['mask'].flatten(1).sum(1).tolist()
        phase = 'unknown'
        if len(areas)==2 and areas[0]!=areas[1]:
            phase = 'ED' if areas[j]==max(areas) else 'ES'
        output.append(segmentation_row(pred==1,s['mask'][j].numpy()==1,patient=s['patient'],
            source_frame=f,nframes=s['nframes'],fps=s['fps'],bin=bin_name(f),phase=phase,
            tail=bool(s['pad'] and f>=len(s['video'])-16),pad=s['pad'],sample_id=f"{s['sample_id']}:{f}"))
    return output


class NaturalSeg(CalibratedExperiment):
    def calibration_samples(self,batch_size):
        longest = max(range(len(self.train)),key=lambda i:self.train.records[i][2])
        return [self.train[longest]]*batch_size

    def set_checkpointing(self,enabled):
        # Whole clip replay stores just the inputs, previous state and selected outputs.
        self.force_recompute = enabled

    def loss(self,samples):
        count = sum(len(s['video'])//16 for s in samples)
        replay = self.force_recompute or count>40
        logits = decode(self.model,samples,recompute=replay)
        loss = objective(logits,samples)
        self.last_metrics = dict(recomputed=loss.new_tensor(float(replay)),
                                 targets=loss.new_tensor(len(logits)/len(samples)))
        return loss

    def evaluate_batch(self,samples,boundaries=False):
        logits = decode(self.model,samples)
        return objective(logits,samples),observations(logits,samples)

    def reduce_evaluation(self,rows):
        if len(rows)!=self.val.stats()['targets']:
            raise ValueError('Missing validation target')
        metrics,patients = summarize(rows,'seg')
        if metrics['source_frames']!=len(rows) or len(patients)!=len(self.val):
            raise ValueError('Duplicate or missing patients')
        for key,test in [('first64',lambda f:f<64),('later',lambda f:f>=64),('late128',lambda f:f>=128)]:
            group = [r for r in rows if test(int(r['source_frame']))]
            if group:
                metrics['dice_'+key] = summarize(group,'seg')[0]['dice_mean']
        return 1-metrics['dice_mean'],metrics,patients

    def preview(self,samples,directory):
        return None


def build(cfg,stage,source,device):
    ref = stage_a.build(cfg,stage,source,device)
    if (ref.task,ref.model.mode,ref.backbone.read_after_block,ref.metadata['initialization']['source_epoch'],
        type(ref.model.head).__name__)!=('seg','finetune',6,400,'ViTPatchSegDecoder'):
        raise ValueError('Wrong S1 adapter or architecture')
    data = cfg['data']
    m = _load_manifest(data['coverage_manifest'])
    if 'test' in m or m['minimum_frames']!=1:
        raise ValueError('Need isolated full supervision TRAIN/VAL')
    train = NaturalVideos(m,'train',data['seed'],data['augmentation'],data.get('limit_train'))
    val = NaturalVideos(m,'val',data['seed'],limit=data.get('limit_val'))
    a,b = train.stats(),val.stats()
    if not cfg.get('smoke'):
        if (a['cases'],a['targets'],b['cases'],b['targets'],b['targets_in_tail'],
            b['bins']['0_15'],b['bins']['128plus'])!=(7460,14920,1288,2576,9,117,311):
            raise ValueError(f'Unexpected natural-stream coverage {a}, {b}')
    exp = NaturalSeg(ref.model,train,val,'seg',ref.metadata,microbatch_safe=True)
    exp.seed,exp.native_config,exp.pretraining_protocol = ref.seed,ref.native_config,ref.pretraining_protocol
    exp.force_recompute = False
    exp.metadata.update(coverage=dict(train=a,val=b,training='from 0 through last target clip',
                        validation='entire cine from 0; right repeat only at true end; one score per real trace',
                        train_unlabelled=len(m['train'])-sum(bool(c['traces']) for c in m['train'])),
                        train_ids=sorted(r[0] for r in train.records),val_ids=sorted(r[0] for r in val.records),
                        train_records_sha256=digest(train.records),val_records_sha256=digest(val.records),
                        recomputation='full clip when total clips >40 or runtime forces replay')
    exp.metadata.pop('development_recipe',None)
    return exp
