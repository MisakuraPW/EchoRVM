"""One fixed-L16 encoder, recurrent trajectory, and two supervised exits."""

import multiprocessing
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from echo_aug_validation.augment_recipes import _zoom_pair
from utils.final_temporal_data import _prepare_video

from .artifacts import digest
from .contracts import Experiment
from .coverage_repair import build as build_coverage
from .metrics import segmentation_row, stratify, summarize
from .mt_observe import build_bank
from .spatial_baseline import build as build_spatial


VAL_REFERENCE = {'ef': 3.9135, 'seg_error': 1.-.926575}
VIEWS = {'ef_single':'ef','ef_five':'ef','seg':'seg'}


def canonical_key(sample):
    return (*tuple(sample['key']),int(sample.get('pad',0)))


def original_padding(sample):
    pads = {int(r.get('left_padding_frames',0)) for r in sample['labels']}
    if len(pads)!=1:
        raise ValueError('Same real window has incompatible original padding or no labels')
    pad, = pads
    if pad>=16 or (len(sample['video'])+pad)%16:
        raise ValueError('Original coverage requires complete L16 clips')
    return dict(sample,pad=pad)


def augment_window(sample, cfg, seed, epoch):
    if cfg is None:
        return sample
    key = canonical_key(sample)
    draw = int(digest([seed,epoch,key,'joint_augmentation'])[:8],16)
    raw = sample['video'].permute(0,2,3,1).numpy()
    video, _ = _prepare_video(raw,None,cfg,draw)
    rng = np.random.default_rng(draw)
    zoom = (float(rng.uniform(cfg.zoom_min,cfg.zoom_max))
            if cfg.zoom_prob>0 and rng.random()<cfg.zoom_prob else None)
    labels = []
    for label in sample['labels']:
        if 'mask' in label and zoom is not None:
            _, m = _zoom_pair(raw[0],label['mask'].numpy().astype(np.uint8),zoom)
            label = dict(label,mask=torch.from_numpy(m.astype(np.int64)))
        labels.append(label)
    return dict(sample,video=video,labels=labels)


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, ef, seg, seed, draws, aug, cap=None):
        self.ef,self.seg,self.seed,self.draws,self.aug,self.cap = ef,seg,seed,draws,aug,cap
        self.epoch = multiprocessing.Value('q',0)
        self._epoch = None

    def __len__(self):
        return self.draws

    def set_epoch(self,epoch):
        self.epoch.value = epoch

    def _prepare(self):
        epoch = self.epoch.value
        if self._epoch == epoch:
            return
        self.bank = build_bank(self.ef,self.seg,'train',self.seed,self.cap,False,epoch)
        ef,seg = [],[]
        for idx,key in enumerate(self.bank.keys):
            for r in self.bank.windows[key]:
                if r['view']=='ef_single':
                    ef.append((int(r['sample_id'].split(':')[1]),idx,r['sample_id']))
                elif r['sample_id'].startswith('seg:'):
                    seg.append((int(r['sample_id'].split(':')[1]),idx,r['sample_id']))
        self.ef_pool,self.seg_pool = sorted(ef),sorted(seg)
        if not self.ef_pool or not self.seg_pool:
            raise ValueError('Need nonempty independent EF and all-annotated-frame segmentation pools')
        self.orders = {}
        self._epoch = epoch

    def _at(self,pool,offset,task):
        cycle, position = divmod(offset,len(pool))
        key = (task,cycle)
        if key not in self.orders:
            self.orders[key] = np.random.default_rng(self.seed+cycle*1000003+task*1201).permutation(len(pool))
        return pool[self.orders[key][position]]

    def _sample(self,entry):
        _,index,_ = entry
        return augment_window(original_padding(self.bank[index]),self.aug,self.seed,self.epoch.value)

    def _pair(self,a,b):
        x = self._sample(a)
        y = self._sample(b) if a[1]!=b[1] else x
        y = dict(y,labels=[r for r in y['labels'] if r['sample_id']==b[2]])
        if len(y['labels'])!=1:
            raise ValueError('Selected segmentation target missing')
        return dict(windows=[x,y],ef_id=a[2],seg_id=b[2],patient=[x['patient'],y['patient']],
                    frame_indices=torch.tensor([*canonical_key(x)[1:],*canonical_key(y)[1:],y['labels'][0]['target_index']]),
                    seg_targets=tuple(sorted({(canonical_key(w),int(r['target_index']))
                                        for w in (x,y) for r in w['labels'] if r['view']=='seg'})))

    def __getitem__(self,index):
        if not 0<=index<len(self):
            raise IndexError(index)
        self._prepare()
        offset = self.epoch.value*self.draws+index
        return self._pair(self._at(self.ef_pool,offset,0),self._at(self.seg_pool,offset,1))

    def stress(self):
        self._prepare()
        a = self.ef_pool[0]
        b = next((b for b in self.seg_pool if b[1]!=a[1] and self.bank.keys[b[1]][2]==64),None)
        if b is None:
            b = max(self.seg_pool,key=lambda row:self.bank.keys[row[1]][2])
        return self._pair(a,b)


class FixedEval(torch.utils.data.Dataset):
    def __init__(self,bank):
        self.bank = bank

    def __len__(self):
        return len(self.bank)

    def __getitem__(self,index):
        return original_padding(self.bank[index])


class Joint(nn.Module):
    def __init__(self, backbone, ef, seg):
        super().__init__()
        self.backbone,self.ef,self.seg = backbone,ef,seg
        slots = 2 if getattr(backbone, 'dynamics', None) else 1
        if (backbone.local_frames,backbone.tubelet_size,backbone.patch_size,backbone.memory_slots,
            backbone.forward_variant,backbone.read_after_block,backbone.frame_readout,
            backbone.memory_read_location) != (16,2,8,slots,'mid_read',6,'repeat','tokens'):
            raise ValueError('Expected the original fixed-L16 A-R architecture')

    def encode(self, video, *, read_states=None, pooling=True, targets=(), collect=True):
        model = self.backbone
        if video.shape[1] not in (16,32,48,64):
            raise ValueError('Fixed L16 accepts at most four complete clips')
        state, trajectory, descriptors, grids = None,[],[],{}
        if read_states is not None and len(read_states)!=video.shape[1]//16-1:
            raise ValueError('Read override has the wrong number of previously arrived clips')
        by_clip = defaultdict(list)
        for row,pos in targets:
            if not 0<=row<len(video) or not 0<=pos<video.shape[1]:
                raise ValueError('Target outside observed real grid')
            by_clip[pos//16].append((row,pos))
        for i, clip in enumerate(video.split(16,1)):
            previous = state
            read = previous
            if read_states is not None and i:
                incoming, mask = read_states[i-1]
                read = torch.where(mask,incoming.to(previous),previous)
            if getattr(model,'dynamics',None) in ('assoc','regional'):
                if read_states is not None:
                    raise ValueError('BAssoc requires the natural stream')
                out = model.stream_clip(clip,previous)
                state = out['final_state']
                if pooling:
                    descriptors.append(out['frame_outputs'].mean(2))
                for row,pos in by_clip[i]:
                    grids[row,pos] = out['features'][row,(pos-i*16)//2]
                if collect:
                    trajectory.append(state)
                continue
            encoded,raw = model.encode_current(clip,None,read)
            shaped = encoded.reshape(len(clip),8,-1,model.embed_dim)
            reader = getattr(model, 'task_contrast', None)
            spatial, temporal = (shaped, shaped) if reader is None else reader(shaped, read)
            if pooling:
                descriptors.append(temporal.mean(2).repeat_interleave(2,1))
            for row,pos in by_clip[i]:
                grids[row,pos] = spatial[row,(pos-i*16)//2]
            # The final writer has no consumer in training; skip only that write.
            if collect or i+1<video.shape[1]//16:
                valid = torch.ones(encoded.shape[:2],device=video.device,dtype=torch.bool)
                pooled = model.write_summary(raw if model.memory_write_source=='local' else encoded,
                                             None,valid,previous)
                _,state = model._call(model.memory,pooled,previous)
                if collect:
                    trajectory.append(state)
        return (torch.cat(descriptors,1) if pooling else None),grids,trajectory

    def forward(self, windows, *, donors=None, clean_states=None, collect=False):
        devices = next(self.parameters()).device
        groups = defaultdict(list)
        for s in windows.values():
            n,pad = len(s['video']),int(s.get('pad',0))
            groups[(n,pad)].append(s)
        ef_all,seg_all,stored,intervened = [],[],{},{}
        for (n,pad), samples in groups.items():
            video = torch.stack([s['video'] for s in samples]).to(devices,non_blocking=True)
            if self.backbone.in_chans==1:
                video = video[:,:,:1]
            if pad:
                # Exact original boundary protocol: repeats fill the local clip, never label a copied frame.
                video = torch.cat((video[:,:1].expand(-1,pad,-1,-1,-1),video),1)
            keys = [canonical_key(s) for s in samples]
            ef = [(i,label) for i,s in enumerate(samples) for label in s['labels'] if label['view']!='seg']
            seg = [(i,pad+int(label['target_index']),label) for i,s in enumerate(samples)
                   for label in s['labels'] if label['view']=='seg']
            targets = sorted({(i,p) for i,p,_ in seg})
            displaced = [False]*len(keys)
            if donors is not None and video.shape[1]>16:
                replacements=[]
                displaced = [donors[k]!=k for k in keys]
                if any(displaced):
                    mask = torch.tensor(displaced,device=video.device).view(-1,1,1)
                    for i in range(len(video[0])//16-1):
                        incoming = torch.stack([clean_states[donors[k]][i] for k in keys]).to(video.device)
                        replacements.append((incoming,mask))
                override = replacements or None
            else:
                override = None
            desc,grids,trajectory = self.encode(video,read_states=override,pooling=bool(ef),targets=targets,collect=collect)
            if collect:
                records = torch.stack(trajectory,1).detach().cpu()
                stored.update((key,row) for key,row in zip(keys,records,strict=True))
            intervened.update(zip(keys,displaced,strict=True))
            if ef:
                if n!=64 or pad:
                    raise ValueError('EF needs the complete real W64')
                ix = sorted({i for i,_ in ef})
                values = self.ef(desc[ix],0)
                lookup = dict(zip(ix,values,strict=True))
                ef_all.extend((keys[i],label,lookup[i]) for i,label in ef)
            if seg:
                maps = torch.stack([grids[k] for k in targets])
                logits = self.seg(maps,self.backbone.token_grid[1])
                lookup = dict(zip(targets,logits,strict=True))
                seg_all.extend((keys[i],label,lookup[i,p]) for i,p,label in seg)
        return ef_all,seg_all,stored,intervened


def merge_windows(windows):
    result = {}
    for s in windows:
        k = canonical_key(s)
        if k not in result:
            result[k] = dict(s,labels=[])
        current = {r['sample_id'] for r in result[k]['labels']}
        result[k]['labels'].extend(r for r in s['labels'] if r['sample_id'] not in current)
    return result


def raw_losses(ef,seg):
    ef_map = {r['sample_id']:(v.float().reshape(())*100-r['target'].to(v.device)).abs() for _,r,v in ef}
    if not seg:
        return ef_map,{}
    masks = torch.stack([r['mask'] for _,r,_ in seg]).to(seg[0][2].device,non_blocking=True)
    truth = F.one_hot(masks,2).permute(0,3,1,2).float()
    prob = torch.stack([v for _,_,v in seg]).float().softmax(1)
    soft = (1-(2*(prob*truth).sum((2,3))+1e-5)/(prob.sum((2,3))+truth.sum((2,3))+1e-5)).mean(1)
    return ef_map,{(key,int(r['target_index'])):v for (key,r,_),v in zip(seg,soft,strict=True)}


class JointExperiment(Experiment):
    def set_checkpointing(self,enabled):
        self.model.backbone.gradient_checkpointing = bool(enabled)

    def calibration_samples(self,batch_size):
        stresses = self.train.stress()
        # Different identities force runtime probes to measure the full two-window microbatch.
        samples = []
        for i in range(batch_size):
            windows = []
            for w in stresses['windows']:
                key = tuple(w['key'])
                windows.append(dict(w,key=(f'{key[0]}:probe:{i}',*key[1:]),labels=[dict(r,sample_id=f"{r['sample_id']}:{i}")
                                      for r in w['labels']]))
            samples.append(dict(windows=windows,ef_id=f"{stresses['ef_id']}:{i}",seg_id=f"{stresses['seg_id']}:{i}",
                                seg_targets=tuple((canonical_key(w),r['target_index']) for w in windows
                                                  for r in w['labels'] if r['view']=='seg')))
        return samples

    def loss_parts(self,samples):
        ef,seg,_,_ = self.model(merge_windows(w for p in samples for w in p['windows']))
        e,s = raw_losses(ef,seg)
        total_ef = torch.stack([e[p['ef_id']] for p in samples]).mean()
        total_seg = torch.stack([torch.stack([s[tuple(k),int(t)] for k,t in p['seg_targets']]).mean() for p in samples]).mean()
        return total_ef,total_seg

    def loss(self,samples):
        e,s = self.loss_parts(samples)
        self.last_metrics = dict(ef_l1_pp=e.detach(),soft_dice_loss=s.detach(),
                                 seg_targets_per_pair=e.new_tensor(sum(len(p['seg_targets']) for p in samples)/len(samples)),
                                 frames_per_pair=e.new_tensor(sum(len(w['video']) for p in samples for w in p['windows'])/len(samples)))
        return .5*(e/self.scales['ef']+s/self.scales['seg'])

    def evaluate_batch(self,samples,boundaries=False):
        groups = merge_windows(samples)
        found = self.donors
        rows = []
        ef,seg,states,intervened = self.model(groups,donors=found,clean_states=self.clean_states,
                                            collect=self.collect_states)
        if self.collect_states:
            self.clean_states.update(states)
        for key,label,pred in ef:
            rows.append(dict(view=label['view'],sample_id=label['sample_id'],patient=key[0],
                             prediction=float(pred)*100,target=float(label['target']),key=key,
                             history_intervened=intervened[key]))
        for key,label,pred in seg:
            pos = int(label['target_index'])+key[3]
            rows.append(segmentation_row(pred.argmax(0).cpu(),label['mask']==1,patient=key[0],
                        source_frame=label['target_frame'],sample_id=label['sample_id'],view='seg',boundaries=boundaries,
                        key=key,target_position=label['target_position'],coverage_kind=label['coverage_kind'],
                        left_padding_frames=key[3],history_intervened=intervened[key] and pos>=16))
        return next(self.model.parameters()).new_zeros(()), rows

    def reduce_evaluation(self,rows):
        metrics,patients = reduced(rows)
        return metrics['joint_score'], metrics, patients

    def stratify_evaluation(self,rows):
        return {name:stratify(view,VIEWS[name],fields=('coverage_kind','left_padding_frames','history_intervened'))
                for name,view in by_view(rows).items()}

    def model_export(self):
        return dict(source_ssl_model=dict(self.native_config),ssl_data_exposure=self.metadata['ssl_data_exposure'])


def by_view(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['view']].append(row)
    return grouped


def reduced(rows):
    parts = {k:summarize(v,VIEWS[k]) for k,v in by_view(rows).items()}
    ef,seg = (parts[k][0] for k in ('ef_single','seg'))
    score = .5*(ef['mae_pp']/VAL_REFERENCE['ef']+(1.-seg['dice_mean'])/VAL_REFERENCE['seg_error'])
    metrics = dict(joint_score=score,mae_pp=ef['mae_pp'],dice_mean=seg['dice_mean'],
                   dice_global_mean=seg['dice_global_mean'],by_view={k:v[0] for k,v in parts.items()})
    return metrics,[dict(z,view=k) for k,v in parts.items() for z in v[1]]


def build(cfg,stage,source,device):
    data = cfg['data']
    ef_cfg,seg_cfg = (data[f'{t}_recipe'] for t in ('ef','seg'))
    ef = build_spatial(ef_cfg,ef_cfg['stage'],source,device)
    seg = build_coverage(seg_cfg,seg_cfg['stage'],source,device)
    model = Joint(ef.backbone,ef.model.head,seg.model.head).to(device)
    for name,p in model.backbone.named_parameters():
        if name.startswith(('decoder','mask_token','memory_fusion','memory_to_decoder')):
            p.requires_grad_(False)
    ef_manifest,seg_manifest = ef_cfg['data']['manifest'], seg_cfg['data']['coverage_manifest']
    aug = ef.train.dataset.aug_cfg if not cfg.get('smoke') else None
    cap = data.get('patient_cap')
    train = PairDataset(ef_manifest,seg_manifest,data['seed'],data['pair_draws'],aug,cap)
    val = FixedEval(build_bank(ef_manifest,seg_manifest,'val',data['seed'],cap,False))
    if set(ef.metadata['train_ids']) & set(seg.metadata['val_ids']) or set(seg.metadata['train_ids']) & set(ef.metadata['val_ids']):
        raise ValueError('Cross-task supervised splits overlap')
    metadata = dict(checkpointing=True,ssl_data_exposure=ef.metadata['ssl_data_exposure'],
                    train_ef_patients=len(ef.metadata['train_ids']),train_seg_patients=len(seg.metadata['train_ids']),
                    val_unique_windows=len(val),seg_train_targets=seg.metadata['coverage']['unique_source_frames'],
                    segmentation_supervision='balanced original ED/ES windows plus real masks included in EF draws',
                    ef_head_init=ef.metadata['head_transfer'],seg_head_init=seg.metadata['head_transfer'],
                    scales=stage['loss_scales'],reference_selection=VAL_REFERENCE,
                    padding='Original repeated first-frame boundary fill; no copied frame is a label',
                    data_files={**ef.metadata['data_files'],**seg.metadata['data_files']})
    exp = JointExperiment(model,train,val,'joint',metadata,True,False)
    exp.scales,exp.native_config = stage['loss_scales'],ef.native_config
    exp.donors,exp.clean_states,exp.collect_states = None,{},False
    return exp
