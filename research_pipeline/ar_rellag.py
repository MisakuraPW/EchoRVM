"""A7: predict fixed-lag differences from the current recurrent student only."""
from collections import deque

import torch
from torch import nn
from torch.nn import functional as F

from .ar_bridge import Bridge, nested_view
from .mae_execution import active_clip_loss


@torch.no_grad()
def local_view(teacher, clip, wide, *, unit=True):
    if teacher.training:
        raise ValueError('Frozen local teacher required')
    x = teacher.patch_embed(teacher._normalize_input(clip))
    x = x + teacher.pos_embed.to(x)
    x = x.gather(1, wide[..., None].expand(-1, -1, x.size(-1)))
    x = teacher.run_blocks(x, teacher.blocks[:9]).float()
    x = F.layer_norm(x, (x.size(-1),))
    x = x.reshape(len(clip),8,38,-1)
    return F.normalize(x,dim=-1) if unit else x


def distance(x, old):
    return (1 - (x * old).sum(-1)).mean(-1)


class Targets:
    def __init__(self, teacher, head, batch):
        self.teacher, self.head, self.batch = teacher, head, batch
        self.past = deque(maxlen=2)
        self.rows = []

    def __call__(self, clip, encoded, order, indices, ids, active):
        _, wide, _ = nested_view(order, indices, 8, 38)
        current = local_view(self.teacher, clip, wide)
        if self.past:
            pooled = encoded.reshape(len(clip),8,19,-1).mean(2)
            prediction = self.head(pooled).float()
            for slot,(prev, group) in enumerate(reversed(self.past)):
                if group != active:
                    take = ids.new_tensor([group.index(i) for i in active])
                    prev = prev.index_select(0,take)
                self.rows.append((ids,slot,prediction[:,:,slot],distance(current,prev)))
        self.past.append((current, active))

    def losses(self, center, scale):
        # Average all valid (clip,lag,time) pairs inside each patient. A single
        # clip contributes pixel loss only, without inflating the remaining cases.
        totals = next(self.head.parameters()).new_zeros(self.batch,3)
        for ids,slot,pred,target in self.rows:
            mse = (pred-(target-center[slot])/scale[slot]).square().mean(1)
            count = torch.ones_like(mse)
            totals = totals.index_add(0,ids,torch.stack((mse*(1-slot),mse*slot,count),1))
        return (totals[:,:2]/totals[:,2:].clamp_min(1)).mean(0).unbind()


class RelLag(Bridge):
    observer_cls = Targets

    def observe(self, samples):
        self.teacher.to(next(self.model.parameters()).device)
        observer = self.observer_cls(self.teacher,self.model.lag_predictor,len(samples))
        seed = self.seed + int(self.train.dataset.epoch.value)*1000003
        pixel = active_clip_loss(self.model,samples,seed,observer=observer)
        return pixel, observer

    def loss(self,samples):
        pixel,observer = self.observe(samples)
        a,b = observer.losses(self.calibration['center'],self.calibration['scale'])
        self.last_metrics = dict(pixel=pixel.detach(),lag16=a.detach(),lag32=b.detach(),
            pairs=pixel.new_tensor(sum(len(ids) for ids,*_ in observer.rows)))
        return pixel + self.calibration['weight']*(a+b)

    def model_export(self):
        out = super().model_export()
        out['model_state_dict'] = {k:v for k,v in out['model_state_dict'].items()
                                   if not k.startswith('lag_predictor.')}
        return out


def attach(model, *, seam=False):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        head = nn.Sequential(nn.LayerNorm(model.embed_dim),
                             nn.Linear(model.embed_dim,model.embed_dim if seam else 2))
    model.lag_predictor = head.to(next(model.parameters()))
