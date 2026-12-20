"""EP: TRAIN-only prediction of the signed, time-reversal-odd next-clip moment."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from . import ar_ec,echo
from .mae_execution import local_objective,supported
from .runtime import UpdateBatchSampler


def add_head(model):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        head = nn.Linear(model.embed_dim,model.embed_dim)
    model.ep_head = head.to(next(model.parameters()).device)


@torch.no_grad()
def target(teacher,clip,mask,idx):
    if teacher.training or teacher.local_frames!=16:
        raise ValueError('Expected local frozen L16 teacher')
    # Reverse real frames before tubelet encoding, retaining the same spatial tubes.
    weights = torch.arange(8,device=clip.device,dtype=torch.float32)-3.5
    def moment(x):
        tokens,_ = teacher.encode_current(x.contiguous(),mask,None,visible_indices=idx)
        pooled = tokens.float().reshape(len(x),8,-1,teacher.embed_dim).mean(2)
        return (pooled*weights[None,:,None]).sum(1)
    # Identical batch lanes in both calls keep a static clip exactly zero.
    return (moment(clip)-moment(clip.flip(1)))/32


def trajectory(model,teacher,samples,seed,trace=None):
    # Keep the original per-case pixel normalization. Only active, real pairs
    # contribute to the separate next-step objective.
    device = next(model.parameters()).device
    videos = [s['video'].to(device,non_blocking=True) for s in samples]
    lengths = [len(v) for v in videos]
    if any(t not in (16,32,48,64) for t in lengths):
        raise ValueError('Only full L16 clips are admissible')
    gt,h,w = model.token_grid
    orders = []
    for s in samples:
        g = torch.Generator(device=device).manual_seed(seed+int(s['record_index'])*1009)
        orders.append(torch.rand(1,h*w,device=device,generator=g).argsort(-1))
    mask = model.reconstruction_mask(len(videos),device,0,torch.cat(orders))
    idx = mask.to(torch.int8).argsort(dim=1,stable=True)[:,:gt*model.visible_spatial_tokens(0)]
    state = None
    prev = list(range(len(samples)))
    numerator = torch.zeros(len(samples),device=device)
    denominator = torch.zeros_like(numerator)
    logits,labels = [],[]
    for start in range(0,max(lengths),16):
        active = [i for i,n in enumerate(lengths) if start<n]
        ids = torch.tensor(active,device=device)
        if active!=prev:
            state = state.index_select(0,torch.tensor([prev.index(i) for i in active],device=device))
        x = torch.stack([videos[i][start:start+16] for i in active])
        if x.shape[2]!=model.in_chans:
            x = x[:,:,:1].expand(-1,-1,model.in_chans,-1,-1)
        m,k = mask.index_select(0,ids),idx.index_select(0,ids)
        if state is not None:
            with torch.autocast(device.type,enabled=False):
                logits.append(model.ep_head(F.layer_norm(state[:,0].float(),(model.embed_dim,))))
            labels.append(target(teacher,x,m,k))
        err,count,state = local_objective(model,x,m,k,state)
        numerator = numerator.index_add(0,ids,err)
        denominator = denominator.index_add(0,ids,count)
        if trace is not None:
            trace.append((state,active))
        prev = active
    empty = numerator.new_empty((0,model.embed_dim))
    return (numerator/denominator).mean(),torch.cat(logits) if logits else empty,torch.cat(labels) if labels else empty


def pair_weights(records,effective,seed,epoch):
    table = {}
    for group in UpdateBatchSampler(len(records),effective,effective,seed,epoch):
        count = sum(min(records[i]['frames']//16,4)-1 for i in group)
        for i in group:
            table[i] = (group[0],len(group)/max(count,1))
    return table


def clean(model):
    return {k:v for k,v in model.state_dict().items() if not k.startswith('ep_head.')}


class Predictive(echo.EchoExperiment):
    pair_table = None

    def before_epoch(self,epoch,cfg,selection,beat):
        self.pair_table = pair_weights(self.train.dataset.records,cfg['training']['effective_batch'],
                                       self.seed,epoch+self.epoch_offset)
        return dict(aux_weight=self.calibration['weight'],target_rms=self.calibration['rms'])

    def loss(self,samples):
        if next(self.teacher.parameters()).device!=next(self.model.parameters()).device:
            self.teacher.to(next(self.model.parameters()).device)
        seed = self.seed+int(self.train.dataset.epoch.value)*1000003
        primary,p,y = trajectory(self.model,self.teacher,samples,seed)
        unit = y/self.calibration['rms']
        # Engine accumulates micro losses multiplied by micro / effective.
        factor = 1/max(1,len(y))
        if self.pair_table is not None:
            groups = {self.pair_table[int(s['record_index'])] for s in samples}
            if len(groups)!=1:
                raise ValueError('Sampler and effective pair groups disagree')
            factor = groups.pop()[1]/len(samples)
        aux = (p-unit).square().mean(1).sum()*factor
        null = unit.square().mean(1).sum()*factor
        if not hasattr(self,'constant'):
            self.constant = unit.new_tensor(self.calibration.get('target_constant',0.))
        prior = (unit-self.constant).square().mean(1).sum()*factor
        self.last_metrics = dict(pixel=primary.detach(),motion=aux.detach(),zero_motion=null.detach(),
                                 fixed_motion=prior.detach(),
                                 pairs_per_case=primary.new_tensor(len(y)/len(samples)))
        return primary+self.calibration['weight']*aux

    def model_export(self):
        return dict(model_state_dict=clean(self.model),
                    config=dict(model=self.native_config,pretraining_data_protocol=self.pretraining_protocol))

    def verify_frozen(self):
        from tools.run_ar_jg import signature
        key = signature(self.teacher)
        if (self.teacher.training or key!=self.calibration['teacher_signature']
                or any(p.requires_grad or p.grad is not None for p in self.teacher.parameters())):
            raise ValueError('Teacher no longer frozen A-R400')
        return dict(teacher_signature=key,source=ar_ec.SOURCE)


def build(cfg,stage,source,device):
    if stage['id']!='EP':
        raise ValueError('Only EP may attach a motion head')
    ref = ar_ec.build(cfg,dict(stage,id='E0'),source,device)
    m = ref.model
    if not supported(m) or m.memory_slots!=1 or m.embed_dim!=384 or m.zero_decoder_history:
        raise ValueError('Expected ordinary A-R400')
    exp = Predictive(m,ref.train,ref.val,'mae',ref.metadata,True,False)
    exp.native_config,exp.seed,exp.epoch_offset = ref.native_config,ref.seed,400
    exp.teacher = copy.deepcopy(m).cpu().eval().requires_grad_(False)
    add_head(m)
    exp.calibration = cfg['model']['ep_calibration']
    if exp.calibration['source']!=ar_ec.SOURCE or not exp.calibration['weight']>0 or not exp.calibration['rms']>0:
        raise ValueError('Invalid EP calibration')
    exp.pretraining_protocol = dict(ref.pretraining_protocol,ep=exp.calibration)
    exp.metadata.update(ep=exp.calibration,loss='E0 reconstruction + calibrated next-clip odd moment MSE',
                        continuation=exp.pretraining_protocol)
    return exp
