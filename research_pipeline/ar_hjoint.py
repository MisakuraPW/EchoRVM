"""Match the deployed JA read during JO training only; never persist state across batches."""
import torch

from . import ar_jalign, ar_t6


class Reader(ar_jalign.FullMass):
    def __call__(self,head,desc,ids):
        first = self.history is None
        y = super().__call__(head,desc,ids)
        # Preserve C0's autocast first read exactly. H for the next read is always FP32.
        if first and torch.is_autocast_enabled(desc.device.type):
            return head(desc,0).float()*100
        return y


class Training(ar_t6.ShiftStream):
    training_reader = Reader


def build(cfg,stage,source,device):
    base = ar_t6.build(cfg,stage,source,device)
    exp = Training(base.model,base.train,base.val,base.task,base.metadata,True,False)
    exp.native_config = base.native_config
    exp.metadata['ef_training'] = 'Four recent clips + all retired mass once. Unchanged C0 JO validation.'
    return exp
