"""TRAIN-only AOrbit calibration and relation objective. No target in the network."""
import torch
import torch.nn.functional as F
from models.orbit import Orbit
from .echo import EchoExperiment
from .mae_execution import active_clip_loss


@torch.no_grad()
def target(video):
    # The inputs are real grayscale cine frames; channels in the pipeline are repeats.
    b,t = video.shape[:2]
    if t not in (32,48,64):
        raise ValueError('Need one to three full previous segments')
    x = video.detach()[:,:,0].float().reshape(b,t//2,2,112,112).mean(2)
    x = F.avg_pool2d(x,4).flatten(2)
    past,now = x[:,:-8],x[:,-8:]
    with torch.autocast(video.device.type,enabled=False):
        return (now-now.mean(1,True)) @ (past-past.mean(1,True)).transpose(1,2)/784


def pairs(samples,relations):
    for ids,b,d,base in relations:
        end = 16+2*b.size(2)
        x = torch.stack([samples[i]['video'][:end] for i in ids]).to(b.device)
        yield ids,b,target(x),d,base


def auxiliary(samples,relations,stats):
    loss,baseline,ratios = [],[],[]
    for ids,b,g,d,base in pairs(samples,relations):
        entry = stats[str(b.size(2))]
        y = (g-g.new_tensor(entry['template']))/entry['rms']
        count = b.new_tensor([len(samples[i]['video'])//16-1 for i in ids])
        def weighted(error):
            return (error.mean((1,2))/count).sum()/len(samples)
        loss.append(weighted(F.smooth_l1_loss(b,y,reduction='none')))
        baseline.append(weighted(F.smooth_l1_loss(torch.zeros_like(y),y,reduction='none')))
        ratios.append((d.square().mean()/base.clamp_min(1e-12)).sqrt())
    return sum(loss),sum(baseline),torch.stack(ratios).mean()


class OrbitExperiment(EchoExperiment):
    def loss(self,samples):
        relations = []
        seed = self.seed+(int(self.train.dataset.epoch.value)*1000003 if self.model.training else 9173)
        pixel = active_clip_loss(self.model,samples,seed,relations=relations)
        aux,zero,ratio = auxiliary(samples,relations,self.calibration) if relations else (pixel.new_zeros(()),)*3
        self.last_metrics = dict(pixel=pixel.detach(),relation=aux.detach(),template_loss=zero,read_ratio=ratio)
        return pixel+self.calibration['weight']*aux


def attach(exp,stage,device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        exp.model.orbit = Orbit().to(device)
    exp.native_config = dict(exp.native_config,orbit=True)
    exp.metadata['native_config'] = exp.native_config
    exp.calibration = stage.get('calibration')
    exp.pretraining_protocol.update(orbit=True,calibration=exp.calibration)
    exp.__class__ = OrbitExperiment


def calibrate(exp):
    exp.train.set_epoch(400)
    exp.train_mode()
    samples = []
    for i in range(min(len(exp.train),128)):
        sample = exp.train[i]
        if len(sample['video'])==64:
            samples.append(sample)
        if len(samples)==64:
            break
    if len(samples)!=64:
        raise ValueError('Insufficient complete TRAIN calibration set')
    stats = {}
    for m in (8,16,24):
        y = target(torch.stack([s['video'][:16+2*m] for s in samples]))
        mu = y.mean(0)
        scale = (y-mu).square().mean().sqrt().item()
        if not scale>1e-9:
            raise ValueError('Degenerate target scale')
        stats[str(m)] = dict(template=mu.tolist(),rms=scale)
    relations = []
    batch = samples[:8]
    pixel = active_clip_loss(exp.model,batch,42+400*1000003,relations=relations)
    aux,base,ratio = auxiliary(batch,relations,stats)
    def norm(loss,module):
        grads = torch.autograd.grad(loss,list(module.parameters()),allow_unused=True,retain_graph=True)
        v = sum(g.square().sum() for g in grads if g is not None).sqrt()
        if not torch.isfinite(v) or v<=0:
            raise ValueError('Invalid Orbit gradient')
        return v.item()
    m = exp.model
    grads = dict(pixel_writer=norm(pixel,m.memory),aux_writer=norm(aux,m.memory),
                 aux_keys=norm(aux,m.orbit.keys),aux_query=norm(aux,m.orbit.query),
                 pixel_out=norm(pixel,m.orbit.out))
    stats.update(grads=grads,weight=min(1.,.25*grads['pixel_writer']/grads['aux_writer']),
                 template_loss=base.item(),aux=aux.item(),read_ratio=ratio.item(),
                 records=[int(s['record_index']) for s in samples])
    print('TRAIN Orbit calibration',grads,stats['weight'],flush=True)
    return stats
