"""JF: real-frame local correction, applied only after the frozen segmentation decoder."""
import torch
from torch import nn
from torch.nn import functional as F


def edge(p):
    return F.max_pool2d(p,5,1,2)+F.max_pool2d(-p,5,1,2)


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3,8,3,padding=1),nn.SiLU(),
                                    nn.Conv2d(8,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,1,1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self,image,margin):
        if image.shape!=margin.shape or image.ndim!=3:
            raise ValueError('Expected matched grayscale frames and margins')
        x = image[:,None]
        p = margin.sigmoid()[:,None]
        u = edge(p)
        local = x-F.avg_pool2d(x,7,1,3,count_include_pad=False)
        residual = self.layers(torch.cat([x,local,p],1))
        return margin.clamp(-2,2)+(u*residual)[:,0],u[:,0]

    def dense(self,x,logits):
        if x.shape[1:]!=(16,3,112,112) or logits.shape!=(len(x)*8,2,112,112):
            raise ValueError('Expected complete L16 and eight native planes')
        margin = (logits[:,1]-logits[:,0]).repeat_interleave(2,0)
        refined,_ = self(x[:,:,0].flatten(0,1),margin)
        return refined


def objective(model,x,m,y):
    pred,u = model(x,m)
    if hasattr(model,'loss'):
        return model.loss(pred,u,y)
    loss = F.binary_cross_entropy_with_logits(pred,y.float(),reduction='none')
    return ((u*loss).sum((1,2))/u.sum((1,2)).clamp_min(1)).mean()


def targets(batch,device):
    image = []
    for row in batch:
        if len(set(row['targets']))!=2 or len(row['targets'])!=2:
            raise ValueError('Missing real pair')
        for t in row['targets']:
            if not 0<=t<min(row['nframes'],len(row['video'])-row['pad']):
                raise ValueError('Target is not a real frame')
            image.append(row['video'][t,0])
    return torch.stack(image).to(device)


def update(model,opt,cache,order,micro):
    opt.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    total = torch.zeros((),device=device)
    for ids in order.split(micro):
        i,j = ids.to(cache[0].device).T
        loss = objective(model,*(v[i,j].flatten(0,1).to(device) for v in cache))*len(ids)/len(order)
        loss.backward()
        total += loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return total,norm


@torch.no_grad()
def validate(model,cache,check=False):
    rows = []
    for x,m,y in zip(*(v.split(64) for v in cache),strict=True):
        x,m,y = (t.flatten(0,2) for t in (x,m,y))
        hard = model(x,m)[0]>0
        if check and not torch.equal(hard,m>0):
            raise ValueError('Initial masks differ')
        den = hard.sum((1,2))+y.sum((1,2))
        rows.append(torch.stack(((hard & y.bool()).sum((1,2)),den)))
    tp,den = torch.cat(rows,1).double()
    return dict(dice=float(torch.where(den>0,2*tp/den,1.).mean()),global_dice=float(2*tp.sum()/den.sum()))


def gate(delta,global_delta,ed,es,ms,base,two):
    return bool(delta>=.03 and min(global_delta,ed,es)>=-.02 and ms<=base*1.15 and ms<two)
