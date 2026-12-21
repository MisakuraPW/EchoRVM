"""A small image residual at requested output frames, not a second video encoder."""
import torch
from torch import nn
from torch.nn import functional as F


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                         nn.GroupNorm(4, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                         nn.GroupNorm(4, cout), nn.SiLU())


class ContourDetail(nn.Module):
    """Lift the CR prediction to the original frame's 2x canvas and learn its residual."""
    def __init__(self, view_detail=False, deep=False):
        super().__init__()
        self.fine = block(6, 12)
        self.mid = block(12, 20, 2)
        self.context = block(20, 32, 2)
        self.merge = block(52, 20)
        self.view_detail = view_detail
        self.exit = nn.Sequential(block(32, 12), nn.Conv2d(12, 8 if view_detail else 4, 1))
        nn.init.zeros_(self.exit[-1].weight)
        nn.init.zeros_(self.exit[-1].bias)
        if deep:
            # Reach the whole ventricular outline at 14x14 before returning to the 56x56 skip.
            self.reduce_context = block(32, 48, 2)
            self.whole = block(48, 64, 2)
            self.restore_half = block(112, 48)
            self.restore_context = block(80, 32)

    def forward(self, image, coarse, views=None):
        if image.shape != (len(coarse), 2*coarse.shape[-2], 2*coarse.shape[-1]):
            raise ValueError('Expected a 2x frame per segmentation request')
        def up(x):
            return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        base = up(coarse.float())
        image = image.float()[:,None]
        local = image - F.avg_pool2d(image, 9, 1, 4, count_include_pad=False)
        fine = self.fine(torch.cat((image, local, base.softmax(1)), 1))
        mid = self.mid(fine)
        context = self.context(mid)
        if hasattr(self, 'whole'):
            half = self.reduce_context(context)
            whole = self.whole(half)
            half = self.restore_half(torch.cat((half, up(whole)), 1))
            context = self.restore_context(torch.cat((context, up(half)), 1))
        merged = self.merge(torch.cat((mid, up(context)), 1))
        residual = self.exit(torch.cat((fine, up(merged)), 1))
        if self.view_detail:
            if views is None or views.shape != (len(image),) or views.dtype != torch.long:
                raise ValueError('Expected a 2CH/4CH index per requested frame')
            # Only the last 1x1 projection depends on the acquisition plane.
            planes = residual.view(len(image), 2, 4, *residual.shape[-2:])
            residual = planes.gather(1, views[:,None,None,None,None].expand_as(planes[:, :1]))[:,0]
        return base + residual.float()
