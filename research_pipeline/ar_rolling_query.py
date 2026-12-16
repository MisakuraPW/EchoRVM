"""B2Q: use the just-updated global state to re-score the four recent clips."""
import torch
from torch import nn
from torch.nn import functional as F

from models.video_mae import flat_sinusoid
from .ar_rolling import build as original
from .echo import TemporalTask


class QueryTask(TemporalTask):
    def __init__(self,base):
        nn.Module.__init__(self)
        if base.append_boundary or hasattr(base.head,'relation') or base.exit_name!='final':
            raise ValueError('Only registered C0')
        self.backbone,self.head = base.backbone,base.head
        self.mode,self.task = base.mode,'ef'
        self.append_boundary,self.recent,self.exit_name,self.linear = False,64,'final',False
        with torch.random.fork_rng(devices=[]):
            self.query = nn.Linear(384,64,bias=False)
        nn.init.zeros_(self.query.weight)
        self.query.to(self.head.project.weight)
        self.audit = None

    def read_fifo(self,cache,state,*,projected=False,record_end=None):
        if state.shape!=(len(cache),1,384):
            raise ValueError('Expected updated global S_t')
        z = cache.repeat_interleave(2,1) if projected else self.head.project(cache)
        if z.shape[1] not in (32,48,64) or z.shape[2]!=64:
            raise ValueError('Expected two to four L16 C0 segments')
        key = F.layer_norm(z.reshape(len(z),-1,16,64).mean(2),(64,))
        q = self.query(F.layer_norm(state[:,0],(384,)))
        delta = (q[:,None,:]*key).sum(-1)/8.
        x = self.head.norm(z+flat_sinusoid(64,z.shape[1]).to(z))
        score = self.head.score(x)+delta.repeat_interleave(16,1).unsqueeze(-1)
        weights = score.softmax(1)
        if self.audit is not None and record_end is not None and record_end>=64:
            mass = weights.detach().reshape(len(z),4,16).float().sum(-1)
            self.audit.setdefault(record_end,[]).append(torch.cat([mass,delta.detach().float()],1).cpu())
        return self.head.regress((x*weights).sum(1)).squeeze(-1)

    def take_audit(self):
        out = {}
        for end,batches in self.audit.items():
            mass,delta = torch.cat(batches,0).split(4,1)
            torch.testing.assert_close(mass.sum(1),torch.ones(len(mass)),atol=1e-5,rtol=0)
            sd = delta.std(1,unbiased=False)
            out[str(end)] = dict(n=len(mass),segment_mass_mean=mass.mean(0).tolist(),
                segment_mass_sd=mass.std(0,unbiased=False).tolist(),
                delta_mean=delta.mean(0).tolist(),delta_sd_across_four_mean=sd.mean().item(),
                delta_sd_across_four_p50_p95=torch.quantile(sd,torch.tensor([.5,.95])).tolist(),
                delta_sd_within_one_segment=0.,order='oldest to newest')
        self.audit = None
        return out

    def forward(self,samples):
        from tools.run_ar_rolling import trajectory
        if any(s['prefix_frames'] or len(s['video'])!=64 for s in samples):
            raise ValueError('Standard scoring requires fresh, real W64')
        x = torch.stack([s['video'] for s in samples]).to(self.query.weight.device)
        return trajectory(self,x)[:,0]/100.


def build(cfg,stage,source,device):
    exp = original(cfg,stage,source,device)
    exp.model = QueryTask(exp.model)
    exp.metadata.update(head='C0 plus zero-initialized S_t query at all readouts',query_parameters=24576)
    return exp
