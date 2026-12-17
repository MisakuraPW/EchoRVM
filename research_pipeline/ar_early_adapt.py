"""E-age: align the newest descriptor with slot 63. E2: warm in early supervision."""
from functools import partial

import torch

from models.video_mae import flat_sinusoid
from .ar_early import Early, build as base_build
from .ar_rolling import streaming_loss
from .artifacts import file_hash

B1_SHA = '35d796d330e124fe142c3827ced540211b81d9efe215f199c96d82b6e0b69eb2'
E1_SHA = '1d2fe445ff9c11d19f3f5671e96fb5d9f90b522bcbb61b2251fa6f24368647ae'


def age_read(head, cache, state=None, *, record_end=None):
    if cache.size(1) not in (32,48,64) or hasattr(head,'relation'):
        raise ValueError('C0 with two to four real segments required')
    z = head.project(cache)
    x = head.norm(z + flat_sinusoid(64,64)[:,64-z.size(1):].to(z))
    return head.regress((x*head.score(x).softmax(1)).sum(1)).squeeze(-1)


def bind(net, age):
    if hasattr(net,'read_fifo') or net.append_boundary:
        raise ValueError('Expected plain C0')
    if age:
        net.read_fifo = partial(age_read,net.head)
    return net


def ramp(epoch):
    if not 0 <= epoch < 8:
        raise ValueError('Expected zero-based E2 epoch')
    return min(.25,.05*(epoch+1))


class Adapt(Early):
    epoch_offset = 13
    weight = .05

    def before_epoch(self,epoch,cfg,selection,beat):
        self.weight = ramp(epoch)
        return dict(early_weight=self.weight,data_epoch_one_based=epoch+1+self.epoch_offset)

    def loss(self,samples):
        loss = streaming_loss(self.model,samples,early=True,early_weight=self.weight)
        self.last_metrics = dict(weighted_l1_pp=loss.detach())
        return loss


def build(cfg,stage,source,device):
    if (stage['early_parent']!='B1' or file_hash(source)!=B1_SHA or
            file_hash(stage['template'])!=stage['ssl_sha']):
        raise ValueError('Expected sealed B1')
    base = base_build(cfg,stage,stage['template'],device)
    state = torch.load(source,map_location='cpu',weights_only=False)
    if state['epoch']!=13:
        raise ValueError('Expected B1 epoch 13')
    base.model.load_state_dict(state['model'],strict=True)
    net = bind(base.model,stage['age'])
    exp = Adapt(net,base.train,base.val,'ef',base.metadata,microbatch_safe=True)
    exp.seed,exp.native_config,exp.pretraining_protocol = base.seed,base.native_config,base.pretraining_protocol
    exp.metadata.update(initialization=dict(source_epoch=13,weights=B1_SHA,optimizer='new AdamW',
                                           template_ssl=stage['template'],age=stage['age']),
                        loss='min(.25,.05*epoch) early mean L1, remainder mature mean L1; patient mean',
                        data_offset=13)
    return exp
