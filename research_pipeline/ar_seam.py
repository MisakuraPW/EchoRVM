"""A8: directional local change over the join of two true clips, TRAIN only."""
import torch

from .ar_bridge import nested_view
from .ar_rellag import RelLag, local_view


@torch.no_grad()
def seam_target(teacher,u,v,wide,positions):
    def change(a,b):
        x = local_view(teacher,torch.cat((a,b),1),wide,unit=False)
        return x[:,4:] - x[:,:4]
    delta = (change(u,v)-change(v,u))*.5
    # positions uses flattened time-major indices in the wider view.
    sites = positions.reshape(len(u),8,19)[:,:4] % 38
    return delta.gather(2,sites[...,None].expand(-1,-1,-1,delta.size(-1)))


class Seams:
    def __init__(self,teacher,head,batch):
        self.teacher,self.head,self.batch = teacher,head,batch
        self.previous = None
        self.rows = []

    def __call__(self,clip,encoded,order,indices,ids,active):
        if self.previous is not None:
            u,group = self.previous
            if group!=active:
                u = u.index_select(0,ids.new_tensor([group.index(i) for i in active]))
            _,wide,positions = nested_view(order,indices,8,38)
            y = seam_target(self.teacher,u,clip[:,:8],wide,positions)
            prediction = self.head(encoded[:,:4*19]).float().reshape_as(y)
            self.rows.append((ids,prediction,y))
        self.previous = clip[:,8:],active

    def loss(self,rms):
        totals = next(self.head.parameters()).new_zeros(self.batch,2)
        for ids,pred,target in self.rows:
            mse = (pred-target/rms).square().mean((1,2,3))
            totals = totals.index_add(0,ids,torch.stack((mse,torch.ones_like(mse)),1))
        return (totals[:,0]/totals[:,1].clamp_min(1)).mean()


class Seam(RelLag):
    observer_cls = Seams

    def loss(self,samples):
        pixel,observer = self.observe(samples)
        aux = observer.loss(self.calibration['rms'])
        self.last_metrics = dict(pixel=pixel.detach(),seam=aux.detach(),
            pairs=pixel.new_tensor(sum(len(ids) for ids,*_ in observer.rows)))
        return pixel+self.calibration['weight']*aux


@torch.no_grad()
def calibration(teacher,observer,samples):
    if sum(len(ids) for ids,_,_ in observer.rows)!=3*len(samples):
        raise ValueError('Expected three real boundaries per calibration window')
    rms = float(torch.stack([y.square().mean() for _,_,y in observer.rows]).mean().sqrt())
    if not 1e-6 < rms < 100:
        raise ValueError('Degenerate seam targets')
    x = samples[0]['video'][:16].unsqueeze(0).to(next(teacher.parameters()).device)
    x = x.expand(-1,-1,teacher.in_chans,-1,-1)
    order = torch.arange(196,device=x.device)[None]
    idx = (order[:,:19,None]+196*torch.arange(8,device=x.device)).transpose(1,2).flatten(1)
    _,wide,pos = nested_view(order,idx,8,38)
    u,v = x.split(8,1)
    y = seam_target(teacher,u,v,wide,pos)
    same = seam_target(teacher,u,u,wide,pos)
    odd = y+seam_target(teacher,v,u,wide,pos)
    if same.count_nonzero() or odd.count_nonzero():
        raise ValueError('Teacher target identity failed')
    return dict(rms=rms,teacher_block=9,boundaries=3*len(samples),same_max=0.,odd_error=0.)
