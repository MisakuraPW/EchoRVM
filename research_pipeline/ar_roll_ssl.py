"""Matched two-window reconstruction. Only genuine 128-frame pairs may carry state."""
from collections import defaultdict
import torch
from . import echo
from .artifacts import digest,file_hash
from .ar_ec import SOURCE
from .mae_execution import local_objective,supported
from .ssl_data import SSLWindowDataset
from utils.final_temporal_data import _rng


def draw(case,epoch,seed=42):
    n = case['frames']
    if n<16:
        raise ValueError('No complete clip')
    rng = _rng(seed,'roll_ssl',case['patient'],epoch)
    if n>=128:
        start = int(rng.integers(n-128+1))
        return 64,start,start+64,True
    length = min(n//16,4)*16
    first,second = rng.integers(n-length+1,size=2)
    return length,int(first),int(second),False


class Pairs(SSLWindowDataset):
    def __getitem__(self,i):
        size,a,b,continuous = draw(self.records[i],self.epoch.value if self.training else 0,self.seed)
        sample = self._sample(i,a,128 if continuous else size,0)
        if not continuous:
            other = self._sample(i,b,size,0)
            for key in ('video','frame_indices'):
                sample[key] = torch.cat([sample[key],other[key]])
        sample.update(continuous=continuous,starts=(a,b),recent_frames=size*2)
        return sample

    def calibration_samples(self,batch_size):
        i = next(i for i,c in enumerate(self.records) if c['frames']>=128)
        return [self[i]]*batch_size


def tube_orders(samples,seed,sites,device):
    orders = []
    for s in samples:
        key = seed+1009*int(s['record_index'])
        gen = torch.Generator(device=device).manual_seed(key)
        orders.append(torch.rand(2,sites,generator=gen,device=device).argsort(-1))
    return torch.stack(orders)


def objective(model,samples,seed,carry,trace=None,*,observer=None):
    """Group equal lengths and boundary types so no zero state substitutes for a reset."""
    device = next(model.parameters()).device
    gt,h,w = model.token_grid
    groups = defaultdict(list)
    for i,s in enumerate(samples):
        size = len(s['video'])//2
        if size not in (16,32,48,64) or 2*size!=len(s['video']):
            raise ValueError('Need two equal complete halves')
        if s['continuous'] and (size!=64 or s['starts'][1]!=s['starts'][0]+64):
            raise ValueError('Not adjacent W64')
        groups[size,carry and s['continuous']].append(i)
    result = [None]*len(samples)
    for (size,through),ids in groups.items():
        x = torch.stack([samples[i]['video'].to(device,non_blocking=True) for i in ids])
        if x.shape[2]==1:
            x = x.expand(-1,-1,3,-1,-1)
        orders = tube_orders([samples[i] for i in ids],seed,h*w,device)
        state = None
        errors,counts = [],[]
        for half in (0,1):
            if half and not through:
                state = None
            mask = model.reconstruction_mask(len(ids),device,0,orders[:,half])
            keep = gt*model.visible_spatial_tokens(0)
            indices = mask.to(torch.int8).argsort(dim=1,stable=True)[:,:keep]
            for t in range(half*size,(half+1)*size,16):
                if observer is not None and through and t >= 80:
                    err,n,new,encoded = local_objective(model,x[:,t:t+16],mask,indices,state,
                                                       return_encoded=True)
                    observer(x, t//16, indices, state, encoded, ids)
                    state = new
                else:
                    err,n,state = local_objective(model,x[:,t:t+16],mask,indices,state)
                if trace is not None:
                    trace.append((err,state,mask))
                errors.append(err)
                counts.append(n)
        values = torch.stack(errors).sum(0)/torch.stack(counts).sum(0)
        for i,v in zip(ids,values.unbind(),strict=True):
            result[i] = v
    return torch.stack(result)


class Rolling(echo.EchoExperiment):
    def values(self,samples):
        seed = self.seed+(int(self.train.dataset.epoch.value)*1000003 if self.model.training else 9173)
        return objective(self.model,samples,seed,self.carry)

    def loss(self,samples):
        return self.values(samples).mean()

    def evaluate_batch(self,samples,boundaries=False):
        v = self.values(samples)
        return v.mean(),[dict(patient=s['patient'],loss=float(a)) for a,s in zip(v,samples,strict=True)]

    def preview(self,samples,directory):
        # The single-window reconstruction renderer cannot represent two independent origins.
        return None


def build(cfg,stage,source,device):
    if (file_hash(source)!=SOURCE or stage['id'] not in ('RR','RS') or
            not cfg['data']['ssl_train_only'] or cfg['data']['augmentation']['enabled']):
        raise ValueError('Wrong rolling source')
    ref = echo.build(cfg,stage,source,device)
    m = ref.model
    if (not supported(m) or m.forward_variant!='mid_read' or m.read_after_block!=6 or
            m.research_mask!='tube' or m.local_frames!=16 or m.frame_readout!='repeat' or
            getattr(m,'zero_decoder_history',False)):
        raise ValueError('Expected ordinary A-R tube reconstruction')
    def paired_data(dataset,train):
        ds = Pairs(dataset.dataset.manifest,train,ref.seed,diagnostic_cases=len(dataset),limit=len(dataset))
        if ds.records!=dataset.dataset.records or any(s['split']!='train' for s in ds.records):
            raise ValueError('Mismatched patient order')
        return echo.IdentifiedDataset(ds,'train' if train else 'val')
    exp = Rolling(m,paired_data(ref.train,True),paired_data(ref.val,False),'mae',ref.metadata,True,False)
    exp.native_config,exp.seed,exp.epoch_offset = ref.native_config,ref.seed,400
    exp.carry = stage['id']=='RS'
    cases = exp.train.dataset.records
    if not cfg['smoke'] and len(cases)!=7465:
        raise ValueError('Incomplete TRAIN')
    info = dict(source=SOURCE,through=exp.carry,eligible128=sum(c['frames']>=128 for c in cases),
                frames_per_epoch=sum(min(4,c['frames']//16)*32 for c in cases),
                sampling='adjacent real W128 if possible, otherwise two reset real <=64 windows',
                window_hash=digest([draw(c,400,exp.seed) for c in cases]),mask='two independent spatial orders per pair')
    exp.pretraining_protocol = dict(ref.pretraining_protocol,**info)
    exp.metadata.update(pair_protocol=info,mask_policy=info['mask'])
    return exp
