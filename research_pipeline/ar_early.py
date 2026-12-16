"""E1: two causal reads during FIFO warmup, no additional parameters."""
import torch

from .ar_rolling import Rolling, streaming_loss, build as build_c0
from .ar_rolling_query import build as build_query


class Early(Rolling):
    def loss(self,samples):
        loss = streaming_loss(self.model,samples,early=True)
        self.last_metrics = dict(weighted_l1_pp=loss.detach())
        return loss

    def evaluate_batch(self,samples,boundaries=False):
        from tools.run_ar_rolling import trajectory
        x = torch.stack([s['video'] for s in samples]).to(next(self.model.parameters()).device)
        if x.shape[1]!=128:
            raise ValueError('Selection needs all seven reads')
        pred = trajectory(self.model,x,early=True)
        mature = pred[:,2:].mean(1)
        rows = self._rows(mature/100,samples)
        for row,values in zip(rows,pred.tolist()):
            row.update({f'read{32+i*16}':v for i,v in enumerate(values)})
        return (mature-pred.new_tensor([r['target'] for r in rows])).abs().mean(),rows

    def reduce_evaluation(self,rows):
        mature,metrics,patients = super().reduce_evaluation(rows)
        for t in (32,48):
            err = [r[f'read{t}']-r['target'] for r in rows]
            metrics[f'mae_{t}'] = sum(map(abs,err))/len(rows)
            metrics[f'bias_{t}'] = sum(err)/len(rows)
        score = .125*(metrics['mae_32']+metrics['mae_48'])+.75*mature
        metrics['selection_score'] = score
        metrics['instant_2_5'] = sum(metrics[f'mae_{t}'] for t in (80,96,112,128))/4
        return score,metrics,patients


def build(cfg,stage,source,device):
    if stage['early_parent'] not in ('B1','B2Q') or cfg['training']['monitor']!='val_loss':
        raise ValueError('E1 must select on the weighted VAL score')
    factory = build_query if stage['early_parent']=='B2Q' else build_c0
    base = factory(cfg,stage,source,device)
    exp = Early(base.model,base.train,base.val,'ef',base.metadata,microbatch_safe=True)
    exp.seed,exp.native_config,exp.pretraining_protocol = base.seed,base.native_config,base.pretraining_protocol
    exp.metadata.update(loss='0.125 L1 each at 32/48 + 0.75 mean mature read L1 pp per patient',
                        val_policy='0.125 MAE each at 32/48 + 0.75 MAE of mean prediction at 64:16:128',
                        architecture=stage['early_parent'],first_read=32)
    if not cfg.get('smoke') and len(exp.train)!=7427:
        raise ValueError('E1 must retain B1 population')
    return exp
