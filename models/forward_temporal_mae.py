"""Two single-change forward candidates; no combined variant or layer search."""

import torch
from torch import nn

from .final_temporal_mae import FinalTemporalMAE
from .video_mae import flat_sinusoid


class TemporalWriter(nn.Module):
    """Process ordered time groups before compressing to the original single S."""

    def __init__(self, dim, time, width=96):
        super().__init__()
        self.time = time
        self.project = nn.Linear(dim, width)
        self.norm = nn.LayerNorm(width)
        self.relation = nn.MultiheadAttention(width, 4, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width),
                                 nn.GELU(), nn.Linear(2*width, width))
        self.out = nn.Linear(width, dim, bias=False)
        nn.init.zeros_(self.out.weight)
        self.register_buffer('position', flat_sinusoid(width, time), persistent=False)

    def forward(self, encoded, mask, valid, group_order=None):
        b, n, d = encoded.shape
        if mask is not None:
            # Encoder emits visible indices in native flattened order. Tube
            # masking guarantees equal spatial counts for all time groups.
            valid = valid[~mask].reshape(b, n)
        groups = encoded.reshape(b, self.time, -1, d)
        if valid is None:
            base = encoded.mean(1, keepdim=True)
            group_mean = groups.float().mean(2)
            counts = torch.full((b,self.time),groups.shape[2],device=encoded.device)
        else:
            valid = valid.reshape(b, self.time, -1)
            safe = groups.masked_fill(~valid[..., None], 0)
            counts = valid.sum(-1)
            group_mean = safe.float().sum(2)/counts.clamp_min(1)[..., None]
            base = safe.reshape(b,n,d).float().sum(1,keepdim=True)/counts.sum(1).clamp_min(1)[:,None,None]
        total = counts.sum(1, keepdim=True).clamp_min(1)
        if group_order is not None:
            group_mean, counts = group_mean[:, group_order], counts[:, group_order]
        # Allow one zero key for all-invalid rows to avoid an all-masked softmax.
        missing = counts == 0
        missing = torch.cat((missing[:, :1] & ~missing.all(1, keepdim=True), missing[:, 1:]), 1)
        x = self.project(group_mean.to(encoded))
        z = self.norm(x + self.position.to(x))
        x = x + self.relation(z, z, z, key_padding_mask=missing, need_weights=False)[0]
        x = x + self.ffn(x)
        delta = (x.float()*counts[..., None]).sum(1, keepdim=True)/total[..., None]
        return base.to(encoded) + self.out(delta.to(encoded)).to(encoded)


class ContentWriter(nn.Module):
    def __init__(self, dim, width=64):
        super().__init__()
        self.feature_norm = nn.LayerNorm(dim)
        self.state_norm = nn.LayerNorm(dim)
        self.feature = nn.Linear(dim, width)
        self.state = nn.Linear(dim, width, bias=False)
        self.score = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, features, previous=None, visible=None):
        if visible is None:
            visible = torch.ones(features.shape[:2], device=features.device, dtype=torch.bool)
        if not bool(visible.any(1).all()):
            raise ValueError('Writer requires at least one valid visible token per sample')
        # Mask BEFORE projection as well: invalid values cannot affect statistics or gradients.
        safe = features.masked_fill(~visible[..., None], 0)
        state = safe.new_zeros(len(safe), 1, safe.shape[-1]) if previous is None else previous
        hidden = self.feature(self.feature_norm(safe)) + self.state(self.state_norm(state))
        logits = self.score(hidden.tanh()).squeeze(-1).float().masked_fill(~visible, -torch.inf)
        alpha = logits.softmax(1).to(safe)
        return (safe*alpha[..., None]).sum(1, keepdim=True)


class ForwardTemporalMAE(FinalTemporalMAE):
    def __init__(self, **config):
        super().__init__(**config)
        self.forward_variant = config['forward_variant']
        self.paired_stem = bool(config.get('paired_stem',False))
        if config.get('orbit',False):
            from .orbit import Orbit
            self.orbit = Orbit()
        if self.paired_stem and (self.forward_variant!='mid_read' or len(self.blocks)!=12 or
                self.token_grid!=(8,14,14) or config.get('read_after_block',6)!=6):
            raise ValueError('U5 requires A-R400 geometry')
        self.read_after_block = int(config.get('read_after_block', 6))
        if self.forward_variant not in {'mid_read', 'content_write', 'mid_temporal_write'}:
            raise ValueError('Unknown fixed-length recurrence variant')
        if (self.memory_mode != 'global' or self.frame_readout != 'repeat' or
                self.memory_read_location != 'tokens' or self.memory_write_source != 'fused' or
                self.memory_compression != 'mean' or config.get('candidate_rank', 0)):
            raise ValueError('Forward candidates require the clean single-global-state baseline')
        if self.forward_variant != 'content_write' and not 0 < self.read_after_block < len(self.blocks):
            raise ValueError('Read insertion must precede at least one remaining encoder block')
        if self.forward_variant == 'content_write':
            with torch.random.fork_rng(devices=[]):
                self.content_writer = ContentWriter(self.embed_dim, int(config.get('writer_width', 64)))
        if self.forward_variant == 'mid_temporal_write':
            if self.research_mask != 'tube':
                raise ValueError('Temporal writer requires equal per-time tube masking')
            with torch.random.fork_rng(devices=[]):
                self.temporal_writer = TemporalWriter(self.embed_dim, self.token_grid[0],
                                                      int(config.get('temporal_writer_width', 96)))
        self.asymmetric_mask = bool(config.get('asymmetric_mask', False))
        self.anchor_tube = bool(config.get('anchor_tube', False))
        self.trend_slot = bool(config.get('trend_slot', False))
        if self.anchor_tube or self.trend_slot:
            if (self.anchor_tube and self.trend_slot or self.asymmetric_mask or
                    self.forward_variant!='mid_read' or self.research_mask!='tube' or self.token_grid[0]!=8):
                raise ValueError('EM and ES2 are independent fixed eight-tubelet A-R experiments')
            if self.anchor_tube and (self.token_grid[1:]!=(14,14) or self.visible_spatial_tokens(0)!=19):
                raise ValueError('EM requires 19 visible positions on a 14x14 grid')
        if self.asymmetric_mask:
            keep = super().visible_spatial_tokens(0)
            delta = keep//2
            if (self.forward_variant != 'mid_read' or self.research_mask != 'tube' or
                    delta < 1 or keep+delta >= self.token_grid[1]*self.token_grid[2]):
                raise ValueError('Asymmetric masking requires an A-R tube mask with two valid budgets')
        self.dynamics = None
        self.task_contrast = None
        self.anatomy = None
        if config.get('dynamics'):
            self.enable_dynamics(config['dynamics'])
        if config.get('task_contrast'):
            self.enable_task_contrast()
        if config.get('anatomy'):
            from .anatomy_reader import attach
            attach(self)

    def enable_task_contrast(self):
        from .task_contrast import make_contrast
        if self.task_contrast is not None:
            raise ValueError('Cannot attach two task readers')
        self.task_contrast = make_contrast(self)

    def enable_dynamics(self, mode):
        """Attach a second, bounded motion statistic to an existing global A-R."""
        from .recurrent_delta import make_dynamics
        if self.forward_variant != 'mid_read' or self.trend_slot or self.dynamics or self.task_contrast is not None:
            raise ValueError('Dynamics requires a clean single global A-R')
        if mode == 'weighted':
            from .regional_write import make
            self.motion_writer = make(self.embed_dim, next(self.parameters()).device)
        elif mode == 'regional':
            from .regional_motion import make
            self.motion_writer = make(self.embed_dim, next(self.parameters()).device)
        elif mode == 'assoc':
            from .local_association import make
            self.motion_writer = make(self.embed_dim, next(self.parameters()).device)
        else:
            self.motion_writer, self.memory, self.feature_fusion = make_dynamics(
                self.embed_dim, self.memory, self.feature_fusion, mode)
        self.dynamics = mode

    def association_step(self, clip, previous, valid, complete):
        x = self.patch_embed(self._normalize_input(clip))
        x = self.run_blocks(x + self.pos_embed.to(x), self.blocks[:self.read_after_block])
        x, keys, matrix = self.motion_writer.read(self.feature_fusion,x,previous,complete)
        encoded = self.norm(self.run_blocks(x,self.blocks[self.read_after_block:]))
        pooled = super().write_summary(encoded,None,valid,previous)
        _, global_state = self._call(self.memory,pooled,None if previous is None else previous[:,:1])
        field = self.motion_writer.write(encoded,keys,matrix,complete)
        return encoded, torch.cat((global_state,field),1)

    @property
    def memory_slots(self):
        return 2 if getattr(self,'trend_slot',False) or getattr(self,'dynamics',None) else super().memory_slots

    def _decode(self, encoded, mask, previous, visible_indices=None):
        # The motion statistic conditions the encoder, not the reconstruction decoder.
        if self.dynamics and previous is not None:
            previous = previous[:, :1]
        return super()._decode(encoded, mask, previous, visible_indices=visible_indices)

    def reconstruction_mask(self,batch,device,clip_index,order,*,asymmetric=True):
        if hasattr(self, 'efov_blank'):
            # TRAIN-only template. Partition the permutation, never the token grid.
            if order is None:
                order = torch.rand(batch, 196, device=device).argsort(-1)
            rank = self.efov_blank[order].to(torch.int8).argsort(dim=1, stable=True)
            order = order.gather(1, rank)
        if not self.anchor_tube:
            return super().reconstruction_mask(batch,device,clip_index,order,asymmetric=asymmetric)
        if not 0<=clip_index<4:
            raise ValueError('EM supports up to four L16 segments')
        start = 9+10*clip_index
        visible = torch.cat([order[:,:9],order[:,start:start+10]],1)
        mask = torch.ones_like(order,dtype=torch.bool).scatter_(1,visible,False)
        return mask[:,None].expand(-1,8,-1).flatten(1)

    def visible_spatial_tokens(self, clip_index, *, asymmetric=True):
        keep = super().visible_spatial_tokens(clip_index)
        if asymmetric and self.asymmetric_mask:
            return keep + (keep//2 if clip_index % 2 == 0 else -(keep//2))
        return keep

    def encode_current(self, clip, mask, previous, visible_indices=None, *, orbit_context=None):
        if self.forward_variant == 'content_write':
            return super().encode_current(clip, mask, previous, visible_indices=visible_indices)
        tokens = self.patch_embed(self._normalize_input(clip))
        tokens = tokens+self.pos_embed.to(tokens)
        if visible_indices is not None:
            tokens = tokens.gather(1, visible_indices[..., None].expand(-1, -1, self.embed_dim))
        elif mask is not None:
            tokens = tokens[~mask].reshape(len(clip), -1, self.embed_dim)
        tokens = self.run_blocks(tokens, self.blocks[:self.read_after_block])
        if previous is not None:
            fused = self._call(self.feature_fusion, tokens, previous.to(tokens))
            if hasattr(self,'orbit'):
                if orbit_context is None:
                    raise ValueError('Missing explicit history length')
                step,remaining,trace = orbit_context
                delta,b = self.orbit(tokens,previous,step,remaining)
                if trace is not None:
                    trace.append((b,delta.detach(),(fused.detach()-tokens.detach()).float().square().mean()))
                fused = (fused.reshape(len(tokens),8,-1,384)+delta.to(fused)[:,:,None]).reshape_as(fused)
            tokens = fused
        tokens = self.norm(self.run_blocks(tokens, self.blocks[self.read_after_block:]))
        # There is no history-free layer-12 H here. Metadata explicitly identifies this exit.
        return tokens, tokens

    def write_summary(self, encoded, mask, valid, previous):
        if self.dynamics:
            mean = super().write_summary(encoded, mask, valid, previous)
            motion = self.motion_writer(encoded, self.token_grid[0], mask, valid, previous)
            return torch.cat((mean, motion.to(mean)), 1)
        if self.trend_slot:
            # Tube masking and unmasked streaming both preserve time-major order.
            h = encoded.reshape(len(encoded),8,-1,self.embed_dim).mean(2)
            odd = torch.arange(1,16,2,device=h.device,dtype=h.dtype)
            q = (h*odd[None,:,None]).sum(1)/64
            return torch.stack((h.mean(1),q),1)
        if self.forward_variant == 'mid_temporal_write':
            return self._call(self.temporal_writer, encoded, mask, valid)
        if self.forward_variant != 'content_write':
            return super().write_summary(encoded, mask, valid, previous)
        visible = valid if mask is None else valid[~mask].reshape(len(encoded), -1)
        return self._call(self.content_writer, encoded, previous, visible)
