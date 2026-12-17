"""Streaming EF supervision. The original A-R/C0 state dict is unchanged."""
from collections import Counter, deque

import torch

from . import stage_a
from .metrics import summarize
from .readout_calibration import CalibratedExperiment
from utils.final_temporal_data import _rng


def span(n):
    if n < 64:
        raise ValueError('No real W64')
    return min(n // 16 * 16, 128)


class Sequences(torch.utils.data.Dataset):
    def __init__(self, base):
        self.dataset = base.dataset
        d = self.dataset
        self.cases = [d.cases[r['patient']] for r in d.records
                      if d.training or d.cases[r['patient']]['frames'] >= 128]
        if not self.cases or len(set(c['patient'] for c in self.cases)) != len(self.cases):
            raise ValueError('Expected one sequence per eligible patient')

    def __len__(self):
        return len(self.cases)

    def set_epoch(self, epoch):
        self.dataset.set_epoch(epoch)

    def __getitem__(self, index):
        from tools.run_ar_rolling import frames
        d, c = self.dataset, self.cases[index]
        n, epoch = span(c['frames']), d.epoch.value
        start = int(_rng(d.seed,'rolling',index,epoch).integers(c['frames']-n+1)) if d.training else 0
        aug = int(_rng(d.seed,'augmentation',index,epoch).integers(2**32))
        return dict(video=frames(c,start,n,d.aug_cfg,aug), patient=c['patient'], sample_id=str(index),
                    frame_indices=torch.arange(start,start+n), prefix_frames=0, recent_start=start,
                    target=torch.tensor(c['ef'],dtype=torch.float32))


def streaming_loss(net, samples, *, early=False, early_weight=.25):
    # Longest first. Each step shrinks to the still-live prefix of the batch;
    # no fake frames, no reset of surviving rows, no detach across the FIFO.
    ordered = sorted(samples,key=lambda s:len(s['video']),reverse=True)
    lengths = [len(s['video']) for s in ordered]
    if any(span(n)!=n for n in lengths):
        raise ValueError('Illegal trajectory length')
    device = next(net.head.parameters()).device
    y = torch.stack([s['target'] for s in ordered]).to(device,non_blocking=True)
    nr = y.new_tensor([n//16-3 for n in lengths])
    state, fifo, total = None, deque(maxlen=4), y.new_zeros(())
    for end in range(16,lengths[0]+1,16):
        k = sum(n>=end for n in lengths)
        clip = torch.stack([s['video'][end-16:end] for s in ordered[:k]]).to(device,non_blocking=True)
        step = net.backbone.stream_clip(clip,None if state is None else state[:k])
        state = step['final_state']
        fifo.append(step['frame_outputs'].mean(2))
        if len(fifo)==4 or (early and len(fifo)>=2):
            desc = torch.cat([v[:k] for v in fifo],1)
            output = net.read_fifo(desc,state) if hasattr(net,'read_fifo') else net.head(desc,0)
            pred = output.float()*100
            err = (pred-y[:k]).abs()
            if end<64:
                total = total+(.5*early_weight)*err.sum()
            else:
                total = total+((1.-early_weight) if early else 1.)*(err/nr[:k]).sum()
    return total/len(samples)


class Rolling(CalibratedExperiment):
    def calibration_samples(self,batch_size):
        i = max(range(len(self.train)),key=lambda i:self.train.cases[i]['frames'])
        return [self.train[i]]*batch_size

    def loss(self,samples):
        loss = streaming_loss(self.model,samples)
        self.last_metrics = dict(batch_mae_pp=loss.detach())
        return loss

    def evaluate_batch(self,samples,boundaries=False):
        from tools.run_ar_rolling import trajectory
        x = torch.stack([s['video'] for s in samples]).to(next(self.model.parameters()).device)
        pred = trajectory(self.model,x)
        rows = self._rows(pred.mean(1)/100,samples)
        for row,values in zip(rows,pred.tolist()):
            row.update({f'read{64+i*16}':v for i,v in enumerate(values)})
        return (pred.mean(1)-pred.new_tensor([r['target'] for r in rows])).abs().mean(),rows

    def reduce_evaluation(self,rows):
        metrics, patients = summarize(rows,'ef')
        for end in range(64,129,16):
            errors = [r[f'read{end}']-r['target'] for r in rows]
            metrics[f'mae_{end}'] = sum(map(abs,errors))/len(rows)
            metrics[f'bias_{end}'] = sum(errors)/len(rows)
        return metrics['mae_pp'],metrics,patients

    def preview(self,samples,directory):
        return None


def build(cfg,stage,source,device):
    ref = stage_a.build(cfg,stage,source,device)
    if (stage['kind'],stage['mode'],ref.backbone.read_after_block,ref.model.append_boundary,
        ref.metadata['initialization']['source_epoch'])!=('ef','finetune',6,False,400):
        raise ValueError('Expected A-R400 EF FT C0')
    exp = Rolling(ref.model,Sequences(ref.train),Sequences(ref.val),'ef',ref.metadata,microbatch_safe=True)
    exp.seed,exp.native_config,exp.pretraining_protocol = ref.seed,ref.native_config,ref.pretraining_protocol
    exp.metadata.update(loss='mean per-case mean per-read absolute error (pp)',
        val_policy='first real 128, mean five outputs then MAE',val_rolling_n=len(exp.val),
        train_real_frames=dict(Counter(str(span(c['frames'])) for c in exp.train.cases)))
    if len(exp.train)!=len(ref.train) or (not cfg.get('smoke') and len(exp.val)!=1131):
        raise ValueError('Unexpected rolling population')
    return exp
