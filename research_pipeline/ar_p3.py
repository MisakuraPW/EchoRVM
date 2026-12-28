"""Single training stage from A-R400. No downstream warm start."""
import torch
from torch import nn
from . import ar_joint_stream as js, ar_jm as live, ar_t6, ar_jf
from .ar_jalign import FullMass
from . import ar_qef, ar_rquery, ar_rchord
from models import dense_motion,phase_balance
from .artifacts import digest, file_hash

SSL = 'b2a06c2f7f8f61b58089053906aebecb4525c1f71309969c2fe3ce85cacfcecb'
VERSION = 'P3.fullmass.rawmargin.v1'
TWIN_VERSION = 'R4.fullmass.twin.v1'
PAIR_VERSION = 'U5.fullmass.paired_stem.v1'
ORBIT_VERSION = 'AOrbit.single_state.v1'
DETAIL_VERSION = 'U3.fullmass.signed.v1'


def attach(net):
    from models.pair_detail import PairDetail
    with torch.random.fork_rng(devices=[]):
        net.pair_detail = PairDetail()
    net.ef.individual_frames = True


class Refiner(ar_jf.Refiner):
    def forward(self,image,margin):
        corrected,u = super().forward(image,margin)
        # Remove the old clipped base, not its trainable edge contribution.
        return margin+(corrected-margin.clamp(-2,2)),u


def final_loss(net,samples,z):
    labelled = [s for s in samples if s['targets']]
    with torch.autocast(z.device.type,enabled=False):
        image = ar_jf.targets(labelled,z.device)
        m = z.float()[:,1]-z.float()[:,0]
        out,_ = net.refiner(image,m)
        return js.objective(torch.stack([torch.zeros_like(out),out],1),labelled)


class Once(ar_t6.jo.StartStream):
    def optimizer_groups(self):
        groups = [dict(params=[p for p in module.parameters() if p.requires_grad],lr=lr)
                for module,lr in [(self.model.backbone,3e-5),(self.model.seg,3e-5),
                                  (self.model.ef,1e-4),(self.model.refiner,3e-4)]]
        if hasattr(self.model,'pair_detail'):
            groups.append(dict(params=list(self.model.pair_detail.parameters()),lr=1e-4))
        return groups

    def before_epoch(self,epoch,cfg,selection,beat):
        info = super().before_epoch(epoch,cfg,selection,beat)
        info.update(ef_lr=1e-4,seg_lr=3e-5,refiner_lr=3e-4)
        return info

    def loss(self,samples):
        ranks = {} if getattr(self.model.backbone,'dynamics',None)=='twin' else None
        reader = ar_qef.Reader() if getattr(self.model.ef,'qef',False) else FullMass()
        motion = {} if hasattr(self.model.ef,'field') else None
        polarity = {} if hasattr(self.model.ef,'balance') else None
        pred,z = js.forward(self.model,samples,ef_reader=reader,ranks=ranks,motion=motion,polarity=polarity,
            recompute=self.recompute or sum(len(s['video']) for s in samples)>640)
        e,s = js.parts(samples,pred,z)
        if e is not None and isinstance(reader,ar_qef.Reader):
            e = self.qef_scale*reader.loss(samples)
        f = final_loss(self.model,samples,z) if s is not None else None
        if self.denominators is None:
            den = len(samples),sum(r['ef'] is not None for r in samples),sum(bool(r['targets']) for r in samples)
        else:
            den, = {self.denominators[int(r['sample_id'])] for r in samples}
        loss = js.scaled(samples,(e,None if s is None else (s+f)/2),den)
        self.last_metrics = {k:v.detach() if v is not None else loss.new_zeros(()) for k,v in
                             zip(('ef_component','base_dice_loss','final_dice_loss'),(e,s,f))}
        if ranks:
            from models.twin_state import order_loss
            loss = loss+.05*order_loss(samples,ranks)
        if motion is not None:
            transfer = self.model.ef.field.transfer(samples,motion)
            # Zero contribution for unpaired cases; engine weights micros by patient count.
            count = sum(len(t)==2 and t[0]//2!=t[1]//2 for t in (s['targets'] for s in samples))
            aux = loss.new_zeros(()) if transfer is None else transfer*count/len(samples)
            self.last_metrics['transfer'] = aux.detach()
            loss = loss+.2*aux
        if polarity is not None:
            aux = phase_balance.training(self.model.ef,samples,polarity)
            if aux is not None:
                loss = loss+.04*aux
        if hasattr(self.model.ef,'chord'):
            aux = ar_rchord.auxiliary(self.model.ef,reader,samples,self.chord_pairs)
            if aux is not None:
                loss = loss+.03*aux
        return loss

    def evaluate_batch(self,samples,boundaries=False):
        device = next(self.model.parameters()).device
        with torch.autocast(device.type,enabled=False):
            rows = js.rows_for(samples,*live.packed(self.model,samples))
        return next(self.model.parameters()).new_zeros(()),rows


def build(cfg,stage,source,device):
    parent = file_hash(source)
    if stage['id'] in ('U5','AOrbit'):
        if parent!=stage['continuation_sha'] or stage['parent']!=SSL:
            raise ValueError('Unexpected continuation source')
    elif stage['id'] not in ('P3','U3','R4','QEF','DMove','CBalance','RQuery','Reach','RChord') or parent!=SSL:
        raise ValueError('Only A-R epoch 400 accepted')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    data = cfg['data']
    ef,seg = data['ef_recipe'],data['seg_recipe']
    a = js.build_spatial(ef,ef['stage'],source,device)
    b = js.build_coverage(seg,seg['stage'],source,device)
    net = js.Joint(a.backbone,a.model.head,b.model.head)
    live.prune(net.backbone)
    net.refiner = Refiner()
    if stage['id']=='AOrbit':
        assert hasattr(net.backbone,'orbit') and a.native_config['orbit']
    if stage['id']=='U3':
        attach(net)
    if stage['id']=='R4':
        from models.twin_state import Twin
        net.backbone = Twin(net.backbone)
    if stage['id']=='U5':
        if not getattr(net.backbone,'paired_stem',False) or not a.native_config['paired_stem']:
            raise ValueError('Paired encoder missing at FT')
        net.ef.individual_frames = True
    net.requires_grad_(True)
    net.ef.history_type.requires_grad_(False)
    net.ef.full_mass = True
    assert not net.ef.regress[-1].weight.count_nonzero()
    if stage['id']=='QEF':
        ar_qef.install(net.ef)
    if stage['id']=='DMove':
        dense_motion.install(net.ef)
    if stage['id']=='CBalance':
        phase_balance.install(net.ef)
    if stage['id']=='RQuery':
        ar_rquery.install(net.ef)
    sm = js._load_manifest(seg['data']['coverage_manifest'])
    em = js._load_manifest(ef['data']['manifest'])
    if 'test' in sm or 'test' in em:
        raise ValueError('Unexpected heldout manifest')
    wrapper = ar_t6.Shifted
    if stage['id']=='Reach':
        from .ar_reach import Reach
        wrapper = Reach
    train = wrapper(js.Union(sm,em,'train',42,seg['data']['augmentation'],limit=data.get('patient_cap')))
    val = js.Union(sm,em,'val',42,limit=data.get('patient_cap'))
    assert not {r[0] for r in train.records}&{r[0] for r in val.records}
    if not cfg['smoke']:
        assert (len(train),sum(y is not None for y in train.labels),sum(len(r[1]) for r in train.records),
                val.stats()['seg'],val.stats()['ef128'])==(7465,7427,14920,1288,1131)
    meta = dict(anchor=stage['anchor'],data_files={**a.metadata['data_files'],**b.metadata['data_files']},
                train_hash=digest(train.records),val_hash=digest(val.records),initialization=parent,
                ef_init=a.metadata['head_transfer'],seg_init=b.metadata['head_transfer'],
                ssl_data_exposure=a.metadata['ssl_data_exposure'],checkpointing=True,
                loss='0.5*(EF/4+(raw+final)/.16); T6 origins; 8 EF clips; later masks retained')
    if stage['id']=='R4':
        meta['loss'] += '; .05 TRAIN pair rank, two 384 states, rank/contrast LR 3e-5'
    if stage['id']=='DMove':
        meta['loss'] += '; .2 bidirectional mask transfer per patient, missing pairs zero; 48+16 EF'
    if stage['id']=='CBalance':
        meta['loss'] += '; .04 polarity BCE, .9/.1 larger/smaller, tied or same tubelet zero'
    if stage['id']=='RChord':
        pairs,stats = ar_rchord.calibrate(sm,em)
        ar_rchord.install(net.ef,stats)
        meta.update(chord_stats=stats.tolist(),valid_pairs=len(pairs))
        meta['loss'] += '; .03 standardized regional smooth L1 after both traces, TRAIN only'
    exp = Once(net.to(device),train,val,'joint',meta,True,False)
    if stage['id']=='RChord':
        exp.chord_pairs = pairs
    if stage['id']=='Reach':
        meta['origin'] = 'TRAIN Reach v1; JO-to-Reach first pair matrix row-major none/64/80/96/112/128'
    if stage['id']=='QEF':
        exp.qef_scale = stage['calibration']['scale']
        meta['loss'] += '; EF=TRAIN scaled CRPS .70 posterior + .15 W + .15 O'
    exp.native_config = a.native_config
    return exp


def load(path,device):
    obj = torch.load(path,map_location='cpu',weights_only=True)
    if obj['version']==ORBIT_VERSION:
        if not obj['config']['orbit'] or obj['parent']!=SSL or len(obj['source'])!=64:
            raise ValueError('Invalid Orbit deployment provenance')
    elif obj['version']==PAIR_VERSION:
        if not obj['config']['paired_stem'] or obj['parent']!=SSL or len(obj['source'])!=64:
            raise ValueError('Invalid U5 deployment provenance')
    elif obj['version'] not in (VERSION,DETAIL_VERSION,TWIN_VERSION,ar_qef.VERSION,dense_motion.VERSION,phase_balance.VERSION,ar_rquery.VERSION,ar_rchord.VERSION) or obj['source']!=SSL:
        raise ValueError('Not P3')
    backbone = live.ForwardTemporalMAE(**obj['config'])
    live.prune(backbone)
    head = live.ViTPatchSegDecoder(384,2,14)
    for layer in head.modules():
        if isinstance(layer,nn.LayerNorm):
            layer.eps = obj['eps']
    pos = head.pos_embed
    del head.pos_embed
    head.pos_embed = nn.Parameter(pos)
    model = js.Joint(backbone,live.TemporalEFReadout(384),head)
    model.ef.full_mass = True
    model.refiner = Refiner()
    if obj['version']==ar_qef.VERSION:
        ar_qef.install(model.ef)
    if obj['version']==dense_motion.VERSION:
        dense_motion.install(model.ef)
    if obj['version']==phase_balance.VERSION:
        phase_balance.install(model.ef)
    if obj['version']==ar_rquery.VERSION:
        ar_rquery.install(model.ef)
    if obj['version']==ar_rchord.VERSION:
        ar_rchord.install(model.ef)
    if obj['version']==PAIR_VERSION:
        model.ef.individual_frames = True
    if obj['version']==DETAIL_VERSION:
        attach(model)
    if obj['version']==TWIN_VERSION:
        from models.twin_state import Twin
        model.backbone = Twin(model.backbone)
    model.load_state_dict(obj['model'],strict=True)
    return model.eval().requires_grad_(False).to(device)
