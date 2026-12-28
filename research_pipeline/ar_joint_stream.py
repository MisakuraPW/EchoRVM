"""JS1: joint natural-stream adaptation, one state update per arriving L16."""
from collections import deque

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .ar_joint import Joint,build_spatial,build_coverage
from .ar_natural_seg import NaturalVideos,objective,observations,ordered_targets
from .artifacts import file_hash,digest
from .contracts import Experiment
from .metrics import summarize
from .runtime import UpdateBatchSampler
from utils.final_temporal_data import _load_manifest

OLD = 'd95e2e52e7550862b1de938a22109552b0f2e53a90e5fac299d09effc9ac97f3'


def extent(n,targets,ef,train,*,max_clips=8):
    if n<1 or (not targets and not ef) or (ef and n<64) or any(t<0 or t>=n for t in targets):
        raise ValueError('Invalid joint coverage')
    end = max(max(targets,default=-1)+1,min(n//16,max_clips)*16 if ef else 0) if train else n
    padded = (end+15)//16*16
    return min(n,padded),max(0,padded-n)


class Union(NaturalVideos):
    def __init__(self,seg,ef,split,seed,augmentation=None,limit=None,allow_test=False):
        super().__init__(seg,split,seed,augmentation,allow_test=allow_test)
        lookup = {c['patient']:c for c in ef[split]}
        self.cases = [c for c in seg[split] if c['traces'] or c['patient'] in lookup]
        ids = {c['patient'] for c in self.cases}
        if len(ids)!=len(self.cases) or not set(lookup)<=ids or len(lookup)!=len(ef[split]):
            raise ValueError('Unpaired manifest')
        self.cases = self.cases[:limit]
        self.records,self.labels = [],[]
        for c in self.cases:
            key = c['patient']
            other = lookup.get(key)
            if other is not None and any(c[k]!=other[k] for k in ('path','frames','ef','fps','source_fingerprint')):
                raise ValueError('Different EF and segmentation source')
            targets = tuple(sorted(t['frame'] for t in c['traces']))
            n,p = extent(c['frames'],targets,other is not None,self.train)
            self.records.append((key,targets,n,p))
            self.labels.append(float(other['ef']) if other is not None else None)

    def __getitem__(self,i):
        return dict(super().__getitem__(i),ef=self.labels[i])

    def stats(self):
        return dict(super().stats(),ef=sum(y is not None for y in self.labels),
                    ef128=sum(y is not None and c['frames']>=128 for y,c in zip(self.labels,self.cases)),
                    seg=sum(bool(r[1]) for r in self.records))


def forward(net,samples,*,dense=False,recompute=False,frame_refiner=None,ef_reader=None,max_clips=8,state_observer=None,coverage=None,ranks=None,motion=None,polarity=None):
    """Pack by length. Retirement only drops completed cines at the end of the active batch."""
    if frame_refiner is not None and not dense:
        raise ValueError('Frame correction must process every arrival')
    order = sorted(range(len(samples)),key=lambda i:-len(samples[i]['video']))
    lengths = [len(samples[i]['video']) for i in order]
    if not lengths or any(n%16 or not n for n in lengths):
        raise ValueError('Unaligned video tensor')
    state,fifo = None,deque(maxlen=4)
    device = next(net.parameters()).device
    pred = [[] for _ in samples]
    maps, fields, corrections = {}, {}, {}
    detail = getattr(net,'pair_detail',None)
    field = getattr(net.ef,'field',None)
    anchor = None
    stride = 1 if getattr(net.backbone,'paired_stem',False) else 2
    if detail is not None and (frame_refiner is not None or coverage is not None):
        raise ValueError('Use Live for dense pair-detail inference')
    for start in range(0,lengths[0],16):
        k = sum(n>start for n in lengths)
        live = order[:k]
        x = torch.stack([samples[i]['video'][start:start+16] for i in live]).to(device,non_blocking=True)
        needed = [(r,i,j,(t-start)//stride) for r,i in enumerate(live)
                  for j,t in enumerate(samples[i]['targets']) if start<=t<start+16]

        opts = {}
        if hasattr(net.backbone,'orbit'):
            opts['orbit_context'] = (start//16,[samples[i]['nframes']-start for i in live],None)
        if getattr(net.backbone,'dynamics',None)=='twin':
            opts['remaining'] = [samples[i]['nframes']-start for i in live]
        if getattr(net.backbone,'dynamics',None) in ('assoc','regional','weighted'):
            from models.local_association import tail_options
            opts = tail_options(net.backbone,[samples[i]['nframes']-start for i in live],device)

        remaining = [samples[i]['nframes']-start for i in live] if detail is not None else None
        def step(x,prev,reference,needed=needed,opts=opts,remaining=remaining):
            out = net.backbone.stream_clip(x,prev,**opts)
            z = out['features']
            planes = z.flatten(0,1) if dense else (
                torch.stack([z[r,a] for r,_,_,a in needed]) if needed else None)
            q = None
            if ranks is not None and needed:
                q = torch.stack([out['rank_logits'][r,a] for r,_,_,a in needed])
            if coverage is not None and needed:
                q = torch.stack([out['occupancy'][r,a] for r,_,_,a in needed])
            if field is not None:
                native,reference,keys = field(z,reference)
                if needed:
                    q = torch.stack([keys[r,a] for r,_,_,a in needed])
                return out['final_state'],native.repeat_interleave(2,1),planes,q,reference
            desc = out['frame_outputs'].mean(2)
            if detail is not None:
                desc,h = detail(x,z,desc,remaining)
                if needed:
                    q = detail.adjustment(torch.stack([h[r,a] for r,_,_,a in needed]))
            return out['final_state'],desc,planes,q,None

        prev = state[:k] if state is not None else None
        reference = anchor[:k] if anchor is not None else None
        if recompute and torch.is_grad_enabled():
            state,desc,planes,q,anchor = checkpoint(step,x,prev,reference,use_reentrant=False)
        else:
            state,desc,planes,q,anchor = step(x,prev,reference)
        if motion is not None and start==0:
            motion['anchor'] = anchor
        if q is not None:
            for l,(_,i,j,_) in enumerate(needed):
                if field is not None:
                    if motion is not None:
                        motion[i,j] = q[l]
                elif detail is not None:
                    corrections[i,j] = q[l] if samples[i]['targets'][j]%2 else -q[l]
                else:
                    fields[i,j] = q[l]
                    if ranks is not None:
                        ranks[i,j] = q[l]
        if state_observer is not None:
            state_observer(state,start,live)
        fifo.append(desc)
        if dense:
            decoded = net.seg(planes,14)
            if frame_refiner is not None:
                # Predict all slots independently of labels; retain only real scoring positions.
                margins = frame_refiner.dense(x,decoded)
            for r,i,j,a in needed:
                original = decoded[r*(16//stride)+a]
                if frame_refiner is None:
                    maps[i,j] = original.clone()
                else:
                    t = samples[i]['targets'][j]-start
                    maps[i,j] = torch.cat((original,margins[r*16+t][None]),0)
        elif needed:
            for l,(_,i,j,_) in enumerate(needed):
                maps[i,j] = planes[l]
                if polarity is not None:
                    polarity[i,j] = planes[l].mean(0)
        if len(fifo)==4:
            # A partial final clip has a valid segmentation prefix but is not a real EF read.
            valid = [(r,i) for r,i in enumerate(live) if start+16<=samples[i]['nframes']
                     and samples[i]['ef'] is not None and (dense or start<16*max_clips)]
            if valid:
                cache = torch.cat([z[:k] for z in fifo],1)
                desc = cache[[r for r,_ in valid]]
                if hasattr(net.ef,'rquery') or hasattr(net.ef,'chord'):
                    ef = ef_reader(net.ef,desc,[i for _,i in valid],state=state[[r for r,_ in valid]])
                else:
                    ef = (net.ef(desc,0).float()*100 if ef_reader is None else
                          ef_reader(net.ef,desc,[i for _,i in valid]))
                for l,(_,i) in enumerate(valid):
                    pred[i].append(ef[l])
    logits = None
    if maps:
        z = torch.stack([maps[i,j] for i,j,_ in ordered_targets(samples)])
        logits = z if dense else net.seg(z,14)
        if detail is not None:
            delta = torch.stack([corrections[i,j] for i,j,_ in ordered_targets(samples)])
            logits = torch.stack([logits[:,0],logits[:,1]+delta],1)
        if coverage is not None:
            coverage.extend(fields[i,j] for i,j,_ in ordered_targets(samples))
    return [torch.stack(v) if v else None for v in pred],logits


def parts(samples,pred,logits,*,max_clips=8):
    errors = []
    seg = [s for s in samples if s['targets']]
    for s,y in zip(samples,pred,strict=True):
        if s['ef'] is not None:
            if y is None or len(y)!=min(s['nframes']//16,max_clips)-3:
                raise ValueError('Invalid training read count')
            errors.append((y-s['ef']).abs().mean())
    return (torch.stack(errors).mean() if errors else None,objective(logits,seg) if seg else None)


def scaled(samples,pieces,counts):
    # The engine later multiplies by micro / effective. Undo that for each labelled subset.
    n,e,s = counts
    ne = sum(x['ef'] is not None for x in samples)
    ns = sum(bool(x['targets']) for x in samples)
    return .5*n/len(samples)*sum(v*subset/total/scale for v,subset,total,scale in
        zip(pieces,(ne,ns),(e,s),(4.,.08)) if v is not None)


def rows_for(samples,pred,logits):
    rows = [dict(r,view='seg') for r in observations(logits,samples)] if logits is not None else []
    for s,y in zip(samples,pred,strict=True):
        if s['ef'] is not None:
            if y is None or len(y)!=s['nframes']//16-3:
                raise ValueError('Missing mature output')
            rows.append(dict(view='ef',patient=s['patient'],target=s['ef'],readings=y.tolist(),fps=s['fps']))
    return rows


def score(m,d,anchor):
    return max((m-anchor['instant'])/.05,(anchor['dice']-d)*100/.10)


def reduce(rows,anchor):
    seg = [r for r in rows if r['view']=='seg']
    ef = [r for r in rows if r['view']=='ef' and len(r['readings'])>=5]
    stats,patients = summarize(seg,'seg')
    err = np.asarray([r['readings'][:5] for r in ef])-np.array([r['target'] for r in ef])[:,None]
    m = float(abs(err[:,1:]).mean())
    stats.update(instant=m,mae_pp=float(abs(err.mean(1)).mean()),ef128=len(ef),
                 joint_score=score(m,stats['dice_mean'],anchor))
    for t,e in enumerate(err.T):
        stats['mae_'+str(64+16*t)] = float(abs(e).mean())
    return stats,patients


class JointStream(Experiment):
    recompute = False
    denominators = None
    training_reader = None

    def optimizer_groups(self):
        groups = [[],[]]
        for name,p in self.model.named_parameters():
            if p.requires_grad:
                groups[int(name.startswith('seg.'))].append(p)
        if not all(groups):
            raise ValueError('Missing trainable parameters')
        return [dict(params=g,lr=lr) for g,lr in zip(groups,[1e-5,3e-5])]

    def set_checkpointing(self,enabled):
        self.recompute = enabled

    def calibration_samples(self,batch_size):
        i = max(range(len(self.train)),key=lambda i:self.train.records[i][2])
        return [self.train[i]]*batch_size

    def before_epoch(self,epoch,cfg,selection,beat):
        t = cfg['training']
        b = t['effective_batch']
        self.denominators = {}
        for group in UpdateBatchSampler(len(self.train),b,b,t['seed'],epoch):
            den = (len(group),sum(self.train.labels[i] is not None for i in group),
                   sum(bool(self.train.records[i][1]) for i in group))
            self.denominators.update({i:den for i in group})
        return dict(seg_lr=3e-5,ef_lr=1e-5)

    def loss(self,samples):
        replay = self.recompute or sum(len(s['video']) for s in samples)>40*16
        reader = self.training_reader() if self.training_reader is not None else None
        coverage = [] if getattr(self.model.backbone,'anatomy',None) is not None else None
        outputs = forward(self.model,samples,recompute=replay,ef_reader=reader,coverage=coverage)
        e,s = parts(samples,*outputs)
        if hasattr(self,'grid_weights'):
            a,b = self.penalties(samples,outputs)
            if a is not None:
                e = e+self.grid_weights[0]*a
            if b is not None:
                s = s+self.grid_weights[1]*b
        if coverage:
            from models.anatomy_reader import coverage_loss
            truth = torch.stack([samples[i]['mask'][j] for i,j,_ in ordered_targets(samples)])
            s = s + .02 * coverage_loss(torch.stack(coverage), truth.to(s.device))
        if self.denominators is not None:
            den, = {self.denominators[int(r['sample_id'])] for r in samples}
        else:
            den = len(samples),sum(r['ef'] is not None for r in samples),sum(bool(r['targets']) for r in samples)
        val = scaled(samples,(e,s),den)
        self.last_metrics = dict(ef_component=e.detach() if e is not None else val.new_zeros(()),
                                 seg_component=s.detach() if s is not None else val.new_zeros(()))
        return val

    def evaluate_batch(self,samples,boundaries=False):
        device = next(self.model.parameters()).device
        with torch.autocast(device.type,enabled=False):
            rows = rows_for(samples,*forward(self.model,samples,dense=True))
        return next(self.model.parameters()).new_zeros(()),rows

    def reduce_evaluation(self,rows):
        stats,patients = reduce(rows,self.metadata['anchor'])
        counts = self.val.stats()
        if (stats['source_frames'],stats['patients'],stats['ef128'])!=(counts['targets'],counts['seg'],counts['ef128']):
            raise ValueError('Lost validation rows')
        return stats['joint_score'],stats,patients

    def stratify_evaluation(self,rows):
        return dict(counts=self.val.stats())

    def model_export(self):
        return dict(source_ssl_model=self.native_config,ssl_data_exposure=self.metadata['ssl_data_exposure'])


def build(cfg,stage,source,device):
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    data = cfg['data']
    if file_hash(source)!=OLD or file_hash(stage['template'])!=stage['ssl_sha']:
        raise ValueError('Wrong shared parent')
    ef,seg = data['ef_recipe'],data['seg_recipe']
    a = build_spatial(ef,ef['stage'],stage['template'],device)
    b = build_coverage(seg,seg['stage'],stage['template'],device)
    net = Joint(a.backbone,a.model.head,b.model.head)
    payload = torch.load(source,map_location='cpu',weights_only=False)
    if payload['epoch']!=12:
        raise ValueError('Expected epoch 12')
    net.load_state_dict(payload['model'],strict=True)
    for name,p in net.backbone.named_parameters():
        if name.startswith(('decoder','mask_token','memory_fusion','memory_to_decoder')):
            p.requires_grad_(False)
    sm = _load_manifest(seg['data']['coverage_manifest'])
    em = _load_manifest(ef['data']['manifest'])
    if 'test' in sm or 'test' in em:
        raise ValueError('Development only')
    train = Union(sm,em,'train',data['seed'],seg['data']['augmentation'],data.get('patient_cap'))
    val = Union(sm,em,'val',data['seed'],limit=data.get('patient_cap'))
    if set(r[0] for r in train.records)&set(r[0] for r in val.records):
        raise ValueError('Patient overlap')
    x,y = train.stats(),val.stats()
    if not cfg.get('smoke') and ((x['ef'],x['seg'],x['targets'])!=(7427,7460,14920) or
            (y['ef'],y['ef128'],y['seg'],y['targets'])!=(1279,1131,1288,2576)):
        raise ValueError((x,y))
    metadata = dict(coverage=dict(train=x,val=y),anchor=stage['anchor'],checkpointing=True,
        data_files={**a.metadata['data_files'],**b.metadata['data_files']},
        ssl_data_exposure=a.metadata['ssl_data_exposure'],train_hash=digest(train.records),
        val_hash=digest(val.records),initialization=OLD,loss='equal task weights, per effective patient subset')
    exp = JointStream(net.to(device),train,val,'joint',metadata,True,False)
    exp.native_config = a.native_config
    return exp
