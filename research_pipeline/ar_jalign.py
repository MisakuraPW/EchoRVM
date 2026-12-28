"""Single-pass joint alignment of the locked JR deployment bundle."""
import torch

from . import ar_jm as live,ar_jo as jo,ar_joint_stream as js,ar_jf as jf,ar_je as je
from .artifacts import digest,file_hash
from . import ar_night as night

SOURCE = '93551b07546033b328f90ce8c53e6cc976124d1b0cca20a96b356a1c605c5112'
CAP = 12


class FullMass:
    def __init__(self,trace=False):
        self.rows = {}
        self.history = None
        self.trace = [] if trace else None
        self.regions = []

    def __call__(self,head,desc,ids,*,state=None):
        old = self.history
        if old is not None:
            index = [self.rows[i] for i in ids]
            if hasattr(head,'rquery') or hasattr(head,'chord'):
                old = type(old)(old.mean[index],old.mass[index])
            else:
                old = je.History(old.mean[index],old.log_z[index],old.count)
        with torch.autocast(desc.device.type,enabled=False):
            if hasattr(head,'chord'):
                pos = je.flat_sinusoid(64,64).to(desc.device)
                y,self.history,md = head.chord.read(head,head.project(desc.float()),pos,state,old)
                self.regions.append((64+16*len(self.regions),ids,md))
            elif hasattr(head,'rquery'):
                pos = je.flat_sinusoid(64,64).to(desc.device)
                y,self.history = head.rquery.read(head,head.project(desc.float()),pos,state,old)
            else:
                y,self.history = je.read(head,desc.float(),old,'all')
        self.rows = {case:i for i,case in enumerate(ids)}
        if self.trace is not None:
            self.trace.append(desc)
        return y


def stream(net,samples,reader=None,recompute=False,observer=None):
    return js.forward(net,samples,ef_reader=reader or FullMass(),max_clips=CAP,recompute=recompute,
                      state_observer=observer)


def pieces(net,samples,pred,logits):
    e,s = js.parts(samples,pred,logits,max_clips=CAP)
    labelled = [r for r in samples if r['targets']]
    edge = None
    if labelled:
        with torch.autocast(logits.device.type,enabled=False):
            image = jf.targets(labelled,logits.device)
            y = torch.stack([r['mask'][i] for r in labelled for i in (0,1)]).to(logits.device)
            margin = logits.detach().float()
            edge = jf.objective(net.refiner,image,margin[:,1]-margin[:,0],y)
    return e,s,edge


def combine(samples,losses,den):
    e,s,edge = losses
    val = js.scaled(samples,(e,s),den)
    if edge is not None:
        val = val+edge*den[0]*sum(bool(r['targets']) for r in samples)/(len(samples)*den[2])
    return val


def accept(full,dm,low,dice,global_dice):
    ef = [dm,full['instant'],full['last_real']]
    a = min(ef)<=-.03 and max(ef)<=.01 and min(dice,global_dice)>=-.03
    b = dice>=.08 and global_dice>=-.03 and max(ef)<=.02
    safe = full['first']<=.05 and low<=.10
    return dict(ef_gain=bool(a),seg_gain=bool(b),safe=bool(safe),candidate=bool(safe and (a or b)))


class Align(jo.StartStream):
    arm = 'JAlign'
    def optimizer_groups(self):
        groups = [dict(params=[p for p in module.parameters() if p.requires_grad
                              and p is not getattr(self.model.ef,'revision',None)],lr=lr)
                for module,lr in [(self.model.backbone,1e-6),(self.model.ef,3e-6),
                                  (self.model.seg,3e-6),(self.model.refiner,1e-5)]]
        if hasattr(self.model.ef,'revision'):
            groups.append(dict(params=[self.model.ef.revision],lr=.003,weight_decay=0.))
        if hasattr(self.model,'carry'):
            groups.append(dict(params=list(self.model.carry.parameters()),lr=1e-4))
        return groups

    def before_epoch(self,epoch,cfg,selection,beat):
        details = super().before_epoch(epoch,cfg,selection,beat)
        details.update(seg_lr=3e-6,ef_lr=3e-6,refiner_lr=1e-5)
        return details

    def loss(self,samples):
        recompute = self.recompute or sum(len(s['video']) for s in samples)>640
        observer = night.Carry(self.model.carry) if hasattr(self.model,'carry') else None
        pred,z = stream(self.model,samples,recompute=recompute,observer=observer)
        terms = pieces(self.model,samples,pred,z)
        if self.denominators is not None:
            den, = {self.denominators[int(r['sample_id'])] for r in samples}
        else:
            den = len(samples),sum(r['ef'] is not None for r in samples),sum(bool(r['targets']) for r in samples)
        loss = combine(samples,terms,den)
        self.last_metrics = {k:v.detach() if v is not None else loss.new_zeros(())
                             for k,v in zip(('ef','seg','edge'),terms)}
        aux,count = night.auxiliary(self.arm,observer,samples,pred,z,den)
        self.last_metrics.update(aux=aux.detach() if aux is not None else loss.new_zeros(()),
            valid_fraction=loss.new_tensor(count/len(samples)),
            blurred_fraction=loss.new_tensor(sum(r.get('blurred',-1)>=0 for r in samples)/len(samples)))
        if aux is not None:
            loss = loss+aux
        return loss

    def evaluate_batch(self,samples,boundaries=False):
        with torch.autocast(next(self.model.parameters()).device.type,enabled=False):
            rows = js.rows_for(samples,*live.packed(self.model,samples))
        return next(self.model.parameters()).new_zeros(()),rows


def build(cfg,stage,source,device):
    if file_hash(source)!=SOURCE or stage['id']!='JAlign':
        raise ValueError('Expected locked JR')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model = live.load(source,device)
    if not model.ef.full_mass:
        raise ValueError('JR must use unscaled retirement')
    model.requires_grad_(True)
    arm = stage.get('variant','JAlign')
    night.attach(model,arm)
    model.ef.history_type.requires_grad_(False)  # Unused by the full-mass head.
    data = cfg['data']
    sm = js._load_manifest(data['seg_recipe']['data']['coverage_manifest'])
    em = js._load_manifest(data['ef_recipe']['data']['manifest'])
    if 'test' in em or 'test' in sm:
        raise ValueError('Unexpected TEST records')
    data_type = night.Recover if arm=='JRecover' else jo.Origins
    train = data_type(js.Union(sm,em,'train',42,data['seg_recipe']['data']['augmentation'],
                               limit=data.get('patient_cap')),CAP)
    val = js.Union(sm,em,'val',42,limit=data.get('patient_cap'))
    if {r[0] for r in train.records}&{r[0] for r in val.records}:
        raise ValueError('Split overlap')
    if not cfg['smoke'] and (len(train),sum(y is not None for y in train.labels),
            sum(len(r[1]) for r in train.records),val.stats()['seg'],val.stats()['ef128'])!=(7465,7427,14920,1288,1131):
        raise ValueError('Incomplete union')
    metadata = dict(anchor=stage['anchor'],data_files={k:file_hash(k) for k in
                    (data['seg_recipe']['data']['coverage_manifest'],data['ef_recipe']['data']['manifest'])},
                    initialization=SOURCE,train_hash=digest(train.records),val_hash=digest(val.records),
                    ssl_data_exposure='transductive A-R400',checkpointing=True,
                    loss='.5*(EF L1 pp/4 + raw Dice loss/.08) + independent detached JF edge BCE',
                    origin='alternating JO capped at 12 full EF clips, preserve all later targets')
    exp = Align(model,train,val,'joint',metadata,True,False)
    exp.arm = arm
    exp.metadata['variant'] = arm
    exp.native_config = torch.load(source,map_location='cpu',weights_only=True)['config']
    return exp
