"""B2: balance cold-start and update exposure without changing inference."""
import torch

from .ar_rolling import Rolling, Sequences, build as original, span
from utils.final_temporal_data import _rng


def probability(m):
    if m not in range(1,6):
        raise ValueError('Expected 1-5 reads')
    return 0. if m==1 else (m-2)/(2*(m-1))


def short_draw(seed,patient,epoch,length):
    p = probability(span(length)//16-3)
    return p>0 and _rng(seed,'balance_coin',patient,epoch).random()<p


class Balanced(Sequences):
    def __getitem__(self,index):
        from tools.run_ar_rolling import frames
        d,c = self.dataset,self.cases[index]
        epoch = d.epoch.value
        if not d.training or not short_draw(d.seed,c['patient'],epoch,c['frames']):
            return super().__getitem__(index)
        start = int(_rng(d.seed,'balance_start',c['patient'],epoch).integers(c['frames']-63))
        aug = int(_rng(d.seed,'augmentation',index,epoch).integers(2**32))
        return dict(video=frames(c,start,64,d.aug_cfg,aug),patient=c['patient'],sample_id=str(index),
                    frame_indices=torch.arange(start,start+64),prefix_frames=0,recent_start=start,
                    target=torch.tensor(c['ef'],dtype=torch.float32))


class BalanceExperiment(Rolling):
    def calibration_samples(self,batch_size):
        # A short random draw must never determine the stress context.
        i = max(range(len(self.train)),key=lambda j:self.train.cases[j]['frames'])
        return [Sequences.__getitem__(self.train,i)]*batch_size

    def loss(self,samples):
        loss = super().loss(samples)
        reads = [len(s['video'])//16-3 for s in samples]
        self.last_metrics.update(cold_weight=loss.new_tensor(sum(1/m for m in reads)/len(reads)),
                                 single_read_fraction=loss.new_tensor(reads.count(1)/len(reads)))
        return loss


def build(cfg,stage,source,device):
    base = original(cfg,stage,source,device)
    exp = BalanceExperiment(base.model,Balanced(base.train),base.val,'ef',base.metadata,microbatch_safe=True)
    exp.seed,exp.native_config,exp.pretraining_protocol = base.seed,base.native_config,base.pretraining_protocol
    if exp.val.dataset.training or len(exp.train)!=len(base.train):
        raise ValueError('Invalid B2 split')
    counts = exp.metadata.pop('train_real_frames')
    exp.metadata.update(eligible_max_frames=counts,
        balance_w64={str(m):probability(m) for m in range(1,6)},
        balance_seed='seed, balance_coin, patient, epoch; separate balance_start for W64',
        balance_scope='TRAIN only; both temporal exposure and distribution of first positions change')
    return exp
