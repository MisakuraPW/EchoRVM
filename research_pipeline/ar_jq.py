"""JQ: within-FIFO dispersion before temporal positions, with fixed TRAIN calibration."""
import torch
from torch import nn
from torch.nn import functional as F

from models.ef_readout import TemporalEFReadout


def spread(v):
    if v.shape[-2:]!=(32,64):
        raise ValueError('Need exactly 32 native projected times')
    u = F.layer_norm(v,(64,))
    var = (u-u.mean(-2,keepdim=True)).square().mean(-2)
    return (var+1e-6).sqrt()-.001


class Readout(TemporalEFReadout):
    def __init__(self):
        super().__init__(384)
        self.register_buffer('mu',torch.zeros(64))
        self.register_buffer('scale',torch.ones(64))
        self.detail = nn.Parameter(torch.zeros(64,64))

    @classmethod
    def from_parent(cls,head):
        with torch.random.fork_rng(devices=[]):
            model = cls()
        model.load_state_dict(dict(head.state_dict(),mu=model.mu,scale=model.scale,detail=model.detail))
        return model.to(head.project.weight.device)

    def regress_moments(self,h,v):
        z = (spread(v)-self.mu)/self.scale
        y = self.regress[0](h)+F.linear(z,self.detail)
        return self.regress[2](self.regress[1](y)).squeeze(-1)*100

    def forward(self,*args,**kwargs):
        raise ValueError('Use balanced JE retirement or projected deployment, never bare C0')


@torch.no_grad()
def calibrate(head,cache):
    """Per-patient first and second raw moments. Only valid natural windows enter."""
    sums = head.mu.new_zeros(2,64,dtype=torch.float64)
    lengths = cache['lengths']
    for n in sorted(set(lengths)):
        if not 4<=n<=12:
            raise ValueError('Incorrect TRAIN horizon')
        ids = [i for i,length in enumerate(lengths) if n==length]
        for start in range(0,len(ids),64):
            x = cache['tokens'][ids[start:start+64],0,:n].to(head.mu)
            if not torch.equal(x[:,:,::2],x[:,:,1::2]):
                raise ValueError('Not a repeat exit')
            v = head.project(x[:,:,::2].flatten(1,2))
            r = spread(v.unfold(1,32,8).transpose(-1,-2)).double()
            sums += torch.stack((r,r.square())).mean(2).sum(1)
    mean,second = sums/len(lengths)
    if not torch.isfinite(sums).all():
        raise ValueError('Invalid calibration')
    head.mu.copy_(mean)
    head.scale.copy_((second-mean.square()).clamp_min(1e-6).sqrt())


def decision(report,times):
    group = report['prefix_cohorts']['128']
    d = lambda row:row['JQ']-row['JM']
    m = d(group['all']['M'])
    full = report['full_video']['all']
    avg = full['JQ']['mean_all']['mae']-full['JM']['mean_all']['mae']
    latency = {k:v['all_ms'][0] for k,v in times.items()}
    checks = dict(improvement=min(m,avg)<=-.03 and max(m,avg)<=.01,
                  first=d(group['all']['mae64'])<=.05,high=d(group['50plus']['M'])<=.05,
                  low=d(group['under50']['M'])<=.1,unchanged=report['same_masks'],
                  latency=latency['JQ']<=latency['JM']*1.05 and latency['JQ']<latency['dual'])
    return dict(candidate=all(checks.values()),checks=checks,delta_M=m,delta_mean_all=avg)
