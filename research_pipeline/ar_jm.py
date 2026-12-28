"""JM: one causal encoder for JF contours and the projected, balanced JE readout."""
import torch
from torch import nn

from models.forward_temporal_mae import ForwardTemporalMAE
from models.downstream import ViTPatchSegDecoder
from models.ef_readout import TemporalEFReadout
from .ar_joint import Joint
from .ar_jc import Stream,positions
from .ar_jf import Refiner


VERSION = 'JM.JOD-JE-JF.projected.v1'
FULL_MASS_VERSION = 'JR.JOD-JA-JF.projected.v1'
DETAIL_VERSION = 'U3.T6.JOD-JA-JF.individual.v1'
REVISION_VERSION = 'JRev.JR.projected.v1'


def prune(backbone):
    # Never invoked by the downstream streaming path.
    for key in list(backbone._modules)+list(backbone._parameters)+list(backbone._buffers):
        if key.startswith(('decoder','memory_fusion','memory_to_decoder','mask_token')):
            setattr(backbone,key,None)


def load(path,device='cpu'):
    saved = torch.load(path,map_location='cpu',weights_only=True)
    if saved['version'] not in (VERSION,FULL_MASS_VERSION,REVISION_VERSION,DETAIL_VERSION):
        raise ValueError('Unknown stream bundle')
    backbone = ForwardTemporalMAE(**saved['config'])
    prune(backbone)
    seg = ViTPatchSegDecoder(384,2,14,8,192,4,3)
    for layer in seg.modules():
        if isinstance(layer,nn.LayerNorm):
            layer.eps = saved['seg_eps']
    pos = seg.pos_embed
    del seg.pos_embed
    seg.pos_embed = nn.Parameter(pos)
    net = Joint(backbone,TemporalEFReadout(384),seg)
    if saved['version']==DETAIL_VERSION:
        from .ar_p3 import attach
        attach(net)
    net.refiner = Refiner()
    if 'ef.lag.weight' in saved['model']:
        from models.lag_readout import LagReadout
        net.ef = LagReadout.upgrade(net.ef)
    if saved['version']==REVISION_VERSION:
        net.ef.revision = nn.Parameter(torch.zeros(3))
    net.load_state_dict(saved['model'],strict=True)
    net.ef.full_mass = saved['version']!=VERSION
    return net.eval().requires_grad_(False).to(device)


def expected_live_bytes(model):
    """Single FP32 stream: three projected clips, retired mean/mass, and state."""
    slots = 2 if getattr(model.backbone, 'dynamics', None) else 1
    length = 16 if getattr(model.ef,'individual_frames',False) else 8
    history = 100 if getattr(model.ef,'qef',False) else 65
    if hasattr(model.ef,'balance'):
        history = 194
    if hasattr(model.ef,'rquery'):
        history = 260
    return 4 * (3 * length * 64 + history + slots * 384 + (196*16 if hasattr(model.ef,'field') else 0))


class Live:
    """One batch of concurrent videos. Use reset at the start of each new batch."""
    def __init__(self,model):
        if any(m.training for m in model.modules()):
            raise ValueError('Frozen evaluation model required')
        self.model = model
        self.reader = Stream(model.ef,'projected',positions(model.ef),
                             balanced=not getattr(model.ef,'full_mass',False))
        self.reset()

    def reset(self):
        self.reader.reset()
        self.state = None
        self.closed = False
        self.steps = 0
        self.anchor = None

    def storage(self):
        extra = self.anchor.untyped_storage().nbytes() if self.anchor is not None else 0
        return self.reader.storage(self.state)+extra if self.state is not None else 0

    @torch.no_grad()
    def encode(self,x,extra=None,*,remaining=None):
        if self.closed or x.ndim!=5 or x.shape[1:]!=(16,3,112,112) or x.dtype!=torch.float32:
            raise ValueError('Expect open stream with FP32 [B,16,3,112,112]')
        if self.state is not None and len(x)!=len(self.state):
            raise ValueError('Batch membership changed; reset first')
        opts = {}
        if hasattr(self.model.backbone,'orbit'):
            opts['orbit_context'] = (self.steps,remaining,None)
        if remaining is not None:
            from models.local_association import tail_options
            opts.update(tail_options(self.model.backbone,remaining,x.device))
            if getattr(self.model.backbone,'dynamics',None)=='twin':
                opts['remaining'] = remaining
        out = self.model.backbone.stream_clip(x,self.state,**opts)
        self.state = out['final_state']
        self.steps += 1
        logits = self.model.seg(out['features'].flatten(0,1),14)
        if getattr(self.model.backbone,'paired_stem',False):
            if extra is not None or not self.reader.head.individual_frames:
                raise ValueError('Expected U5 per-frame exit')
            m = self.model.refiner(x[:,:,0].flatten(0,1),logits[:,1]-logits[:,0])[0]
            return m.reshape(len(x),16,112,112)>0,out['frame_outputs'].mean(2)
        if hasattr(self.model,'pair_detail'):
            if extra is not None or not self.reader.head.individual_frames:
                raise ValueError('Pair detail requires a dedicated 16-row stream')
            module = self.model.pair_detail
            desc,h = module(x,out['features'],out['frame_outputs'].mean(2),
                            [16]*len(x) if remaining is None else remaining)
            m = module.dense(x,h,logits,self.model.refiner)
            return m.reshape(len(x),16,112,112)>0,desc
        masks = self.model.refiner.dense(x,logits).reshape(len(x),16,112,112)>0
        if hasattr(self.model.ef,'field'):
            desc,self.anchor,_ = self.model.ef.field(out['features'],self.anchor)
            return masks,desc
        if extra is not None:
            exits = extra if isinstance(extra,tuple) else (extra,)
            masks = torch.stack([masks]+[m.dense(x,logits).reshape_as(masks)>0 for m in exits],2)
        return masks,out['frame_outputs'][:,::2].mean(2)

    @torch.no_grad()
    def push(self,x):
        masks,desc = self.encode(x)
        return masks,self.reader.push(desc,state=self.state)

    @torch.no_grad()
    def flush(self,tail):
        n = tail.shape[1]
        if not 0<n<16:
            raise ValueError('Only final partial L16 is accepted')
        x = torch.cat([tail,tail[:,-1:].expand(-1,16-n,-1,-1,-1)],1)
        masks,_ = self.encode(x,remaining=[n]*len(x))
        self.closed = True
        return masks[:,:n].clone(),None


@torch.no_grad()
def packed(model,samples,extra=None,*,alt_head=None,regional128=None):
    """Match JF batching exactly; EF cohort can shrink independently of segmentation."""
    stream = Live(model)
    order = sorted(range(len(samples)),key=lambda i:-len(samples[i]['video']))
    desc_ids = None
    reads = [[] for _ in samples]
    readers = [(stream.reader,reads)]
    if alt_head is not None:
        alt = [[] for _ in samples]
        readers.append((Stream(alt_head,'projected',positions(alt_head),
                               balanced=not getattr(alt_head,'full_mass',False)),alt))
    maps = {}
    device = next(model.parameters()).device
    for start in range(0,len(samples[order[0]]['video']),16):
        live = [i for i in order if len(samples[i]['video'])>start]
        if stream.state is not None:
            stream.state = stream.state[:len(live)]
            if stream.anchor is not None:
                stream.anchor = stream.anchor[:len(live)]
        x = torch.stack([samples[i]['video'][start:start+16] for i in live]).to(device)
        masks,desc = stream.encode(x,extra,remaining=[samples[i]['nframes']-start for i in live])
        # Only complete arrivals enter the EF FIFO; nothing relies on clinical labels.
        complete = [i for i in live if samples[i]['nframes']>=start+16]
        if complete:
            subset = desc[[live.index(i) for i in complete]]
            for r,results in readers:
                if desc_ids is not None and complete!=desc_ids:
                    ix = [desc_ids.index(i) for i in complete]
                    r.d = type(r.d)((v[ix] for v in r.d),maxlen=3)
                    if isinstance(r.h,torch.Tensor):
                        r.h = r.h[ix]
                    elif r.h is not None:
                        r.h = type(r.h)(r.h.mean[ix],r.h.mass[ix])
                current = hasattr(r.head,'rquery') or hasattr(r.head,'chord')
                state = stream.state[[live.index(i) for i in complete]] if current else None
                if start==112 and regional128 is not None and r is stream.reader:
                    collected = []
                    value = r.push(subset,state=state,regional=collected)
                    md, = collected
                    for i,v in zip(complete,md,strict=True):
                        regional128[samples[i]['patient']] = v.numpy()
                else:
                    value = r.push(subset,state=state)
                if value is not None:
                    for i,pred in zip(complete,value,strict=True):
                        results[i].append(pred)
            desc_ids = complete
        for row,i in enumerate(live):
            for t in samples[i]['targets']:
                if start<=t<start+16:
                    if t>=samples[i]['nframes']:
                        raise ValueError('Not a true frame')
                    maps[i,t] = masks[row,t-start].clone()
    hard = [maps[i,t] for i,s in enumerate(samples) for t in s['targets']]
    logits = None
    if hard:
        hard = torch.stack(hard).float()
        logits = torch.stack((1-hard,hard),1 if extra is None else 2)
    def stack(seq):
        return [torch.stack(v) if v else None for v in seq]
    if alt_head is not None:
        return stack(reads),logits,stack(alt)
    return stack(reads),logits
