"""J6: one fused-block-6 tap for the segmentation decoder, without changing the recurrent path."""
import torch
from torch import nn
from torch.nn import functional as F

from .ar_natural_seg import decode


class Tap(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        if backbone.read_after_block != 6 or backbone.forward_variant != 'mid_read':
            raise ValueError('J6 requires mid_read6')
        self.source = backbone

    def stream_clip(self, x, state=None):
        # Capture exactly what enters block seven, including history fusion on later segments.
        seen = []
        def capture(block, args):
            seen.append(args[0])
        handle = self.source.blocks[6].register_forward_pre_hook(capture)
        try:
            result = self.source.stream_clip(x, state)
        finally:
            handle.remove()
        final = result['features']
        if len(seen)!=1 or seen[0].shape!=(len(x),8*196,384) or final.shape!=(len(x),8,196,384):
            raise ValueError('Unexpected single-pass feature layout')
        middle = F.layer_norm(seen[0], (384,)).reshape_as(final)
        result['features'] = torch.cat((final,middle), -1)
        return result


class Exit(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder
        self.alpha = nn.Parameter(decoder.pos_embed.new_zeros(()))

    def forward(self, z, grid):
        final, mid = z.split(384, -1)
        return self.decoder(final+self.alpha*mid, grid)


class Reader(nn.Module):
    def __init__(self, tap):
        super().__init__()
        self.backbone = tap

    def head(self, z, grid):
        if grid!=14 or z.shape[1:]!=(196,768):
            raise ValueError('Unexpected target grid')
        return z

    @torch.no_grad()
    def forward(self, batch):
        return decode(self, batch).reshape(len(batch),2,196,768)


def optimizer(exit):
    return torch.optim.AdamW([dict(params=exit.decoder.parameters(),lr=3e-5,weight_decay=.01),
                              dict(params=[exit.alpha],lr=.001,weight_decay=0.)])


def eligible(metrics, anchor, decision, timing):
    return (metrics['instant'] <= anchor['instant']+.05 and
            metrics['dice_mean'] < anchor['dice']-.001 and
            timing['shared']['all_ms'][0]<timing['two']['all_ms'][0] and
            decision['faster'] and decision['identical_ef'] and not decision['candidate'])
