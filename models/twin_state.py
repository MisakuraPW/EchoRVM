"""R4: two independent recurrent updates, jointly addressed by the original reader."""
import torch
from torch import nn
from torch.nn import functional as F


class Twin(nn.Module):
    dynamics = 'twin'

    def __init__(self,base):
        super().__init__()
        if base.read_after_block!=6 or base.memory_slots!=1 or base.frame_readout!='repeat':
            raise ValueError('Expected original A-R400')
        self.base = base
        with torch.random.fork_rng(devices=[]):
            self.rank = nn.Sequential(nn.LayerNorm(384),nn.Linear(384,1))
            nn.init.zeros_(self.rank[-1].weight)
            nn.init.zeros_(self.rank[-1].bias)
        self.scale = nn.Parameter(torch.full((384,),.1))
        self.observe = None

    @property
    def memory(self):
        return self.base.memory

    def update(self,z,logits,previous,remaining):
        b = len(z)
        with torch.autocast(z.device.type,enabled=False):
            counts = torch.as_tensor(remaining,device=z.device).reshape(b,1)
            mass = (counts-2*torch.arange(8,device=z.device)).clamp(0,2).float()
            p = logits.float().sigmoid()
            weights = torch.stack((p,1-p),1)*mass[:,None]
            sizes = weights.sum(-1,keepdim=True)
            pooled = weights @ z.float().mean(2) / sizes.clamp_min(1e-6)
            strength = (2*sizes/mass.sum(1)[:,None,None].clamp_min(1)).clamp_max(1)
        # RVMCore sees two independent batch rows, never a two-slot self-attention.
        _,next_state = self.memory(pooled.reshape(-1,1,384),
            None if previous is None else previous.reshape(-1,1,384))
        new = next_state.reshape(b,2,384).float()
        old = torch.zeros_like(new) if previous is None else previous
        return old+strength*(new-old)

    @torch.no_grad()
    def weights(self,x,prev):
        block = self.base.feature_fusion
        cross = block.cross
        q = cross.q(block.norm_q(x)).reshape(len(x),-1,cross.num_heads,cross.head_dim)
        k = cross.kv(block.norm_ctx(prev)).chunk(2,-1)[0].reshape(len(x),2,cross.num_heads,cross.head_dim)
        return ((q*(k[:,:1]-k[:,1:])).sum(-1)*cross.scale).sigmoid()

    def stream_clip(self,x,previous=None,*,remaining=None):
        if x.shape[1]!=16 or (previous is not None and previous.shape!=(len(x),2,384)):
            raise ValueError('Invalid twin clip or state')
        enc = self.base
        t = enc.patch_embed(enc._normalize_input(x))
        t = enc.run_blocks(t+enc.pos_embed.to(t),enc.blocks[:6])
        logits = self.rank(t.reshape(len(x),8,196,384).mean(2)).squeeze(-1)
        if previous is not None:
            if self.observe is not None:
                self.observe(self.weights(t,previous),previous,logits)
            t = enc._call(enc.feature_fusion,t,previous.to(t))
        z = enc.norm(enc.run_blocks(t,enc.blocks[6:])).reshape(len(x),8,196,384)
        state = self.update(z,logits,previous,[16]*len(x) if remaining is None else remaining)
        delta = self.scale*(state[:,0]-state[:,1])
        # Segmenter sees only original features, EF consumes updated state before projection.
        desc = z.mean(2)+delta[:,None]
        return dict(features=z,final_state=state,rank_logits=logits,
                    frame_outputs=desc.repeat_interleave(2,1)[:,:,None])


def order_loss(samples,scores):
    loss = []
    for i,s in enumerate(samples):
        if len(s['targets'])!=2:
            continue
        a,b = s['targets']
        if a//2==b//2:
            continue
        sizes = s['mask'].flatten(1).sum(1)
        sign = (sizes[0].float()-sizes[1].float()).sign().to(scores[i,0])
        diff = scores[i,0].float()-scores[i,1].float()
        loss.append(sign.abs()*F.softplus(-diff*sign))
    return torch.stack(loss).sum()/len(samples) if loss else 0.
