"""JO shifts the TRAIN stream origin without changing JS1's real supervision."""
from pathlib import Path

import numpy as np
import torch

from . import ar_joint_stream as js
from .ar_natural_seg import pad_tail
from .artifacts import digest
from utils.final_temporal_data import _rng, _close, _trace_mask, _prepare_video, read_echo_input


def count(n, ef, max_clips=8):
    return max(0,min(max_clips,n//16)-3) if ef else 0


def shifted(patient,n,targets,ef,epoch,max_clips=8):
    keep = min(max_clips,n//16)*16 if ef else 0
    u = min(15,min(targets,default=15),n-keep)
    phase = int(digest([42,'origin-phase',patient])[:8],16)%2
    if u<1 or (epoch+phase)%2==0:
        return 0
    return int(_rng(42,'origin-uniform',patient,epoch).integers(1,u+1))


def span(n,targets,ef,s,train,max_clips=8):
    adjusted = tuple(t-s for t in targets)
    real,pad = js.extent(n-s,adjusted,ef,train,max_clips=max_clips)
    if (s<0 or (pad and s+real!=n) or count(real,ef,max_clips)!=count(n,ef,max_clips)
            or any(t>=real for t in adjusted)):
        raise ValueError('Lost an EF report, a trace or EOS')
    return adjusted,real,pad


def sample(base,i,s,train,targets,ef,max_clips=8):
    c = base.cases[i]
    times,real,pad = span(c['frames'],targets,ef is not None,s,train,max_clips)
    path = Path(c['path'])
    if path.stat().st_size!=c['source_bytes'] or path.stat().st_mtime_ns!=c['source_mtime_ns']:
        raise ValueError('Changed source')
    raw = read_echo_input(path,'gray_repeat3')
    try:
        if len(raw)!=c['frames'] or raw.shape[1:3]!=(112,112):
            raise ValueError('Source dimensions changed')
        x = np.array(raw[s:s+real],copy=True)
    finally:
        _close(raw)
    masks = None
    if targets:
        traces = sorted(c['traces'],key=lambda t:t['frame'])
        if tuple(t['frame'] for t in traces)!=targets:
            raise ValueError('Trace identity changed')
        masks = np.stack([_trace_mask(t) for t in traces],-1)
    seed = int(_rng(base.seed,'natural',i,base.epoch.value).integers(2**32))
    video,mask = _prepare_video(x,masks,base.aug if train else None,seed)
    if targets:
        mask = mask.reshape(112,112,len(targets)).permute(2,0,1).contiguous()
    indices = s+torch.arange(real+pad).clamp_max(real-1)
    if tuple(int(indices[t]) for t in times)!=targets:
        raise ValueError('Wrong source frame')
    return dict(patient=c['patient'],video=pad_tail(video,pad),targets=times,ef=ef,mask=mask,
                fps=c['fps'],nframes=c['frames']-s,pad=pad,prefix_frames=0,sample_id=str(i),
                frame_indices=indices)


class Origins(torch.utils.data.Dataset):
    def __init__(self, base,max_clips=8):
        if not base.train:
            raise ValueError('Alternating origins apply to TRAIN only')
        self.base = base
        self.max_clips = max_clips
        self.records,self.labels,self.cases = base.records,base.labels,base.cases
        if max_clips!=8:
            self.records = [(key,targets,*js.extent(self.cases[i]['frames'],targets,self.labels[i] is not None,
                                                    True,max_clips=max_clips))
                            for i,(key,targets,_,_) in enumerate(base.records)]

    def __len__(self):
        return len(self.base)

    def set_epoch(self,epoch):
        self.base.set_epoch(epoch)

    def start(self,i,epoch):
        case,targets,_,_ = self.records[i]
        return shifted(case,self.cases[i]['frames'],targets,self.labels[i] is not None,epoch,self.max_clips)

    def __getitem__(self,i):
        s = self.start(i,self.base.epoch.value)
        if not s and self.max_clips==8:
            return self.base[i]
        return sample(self.base,i,s,True,self.records[i][1],self.labels[i],self.max_clips)

    def audit(self,epoch):
        starts = []
        reads,traces = 0,0
        for i,(_,targets,_,_) in enumerate(self.records):
            n,ef = self.cases[i]['frames'],self.labels[i] is not None
            s = self.start(i,epoch)
            times,real,_ = span(n,targets,ef,s,True,self.max_clips)
            starts.append(s)
            reads += count(real,ef,self.max_clips)
            traces += len(times)
        if traces!=self.base.stats()['targets']:
            raise ValueError('Coverage changed')
        return dict(shifted=sum(s>0 for s in starts),odd=sum(s%2 for s in starts),
                    ef_reports=reads,traces=traces,origin_sha256=digest(starts),
                    origin_hist=','.join(str(starts.count(i)) for i in range(16)))


class OffsetSeven(torch.utils.data.Dataset):
    """Locked sensitivity only: exact source frame 7, never moved to rescue a trace."""
    def __init__(self, base):
        if base.train:
            raise ValueError('Not a training sample')
        self.base = base
        self.index = []
        for i,(_,targets,n,_) in enumerate(base.records):
            ef = base.labels[i] if n>=135 else None
            ts = targets if len(targets)==2 and min(targets)>=7 else ()
            if ts or ef is not None:
                self.index.append((i,ts,ef))

    def __len__(self):
        return len(self.index)

    def __getitem__(self,k):
        i,ts,ef = self.index[k]
        return sample(self.base,i,7,False,ts,ef)


class StartStream(js.JointStream):
    def before_epoch(self,epoch,cfg,selection,beat):
        info = super().before_epoch(epoch,cfg,selection,beat)
        b = cfg['training']['effective_batch']
        order = list(js.UpdateBatchSampler(len(self.train),b,b,cfg['training']['seed'],epoch))
        return dict(info,order_sha256=digest([int(i) for b in order for i in b]),**self.train.audit(epoch))


def build(cfg,stage,source,device):
    base = js.build(cfg,stage,source,device)
    exp = StartStream(base.model,Origins(base.train),base.val,base.task,base.metadata,True,False)
    exp.native_config = base.native_config
    exp.metadata['origin'] = 'JO v1 seed42 alternating starts preserving EF and both traces'
    return exp
