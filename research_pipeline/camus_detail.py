"""A small image residual at requested output frames, not a second video encoder."""
import torch
from torch import nn
from torch.nn import functional as F


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                         nn.GroupNorm(4, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                         nn.GroupNorm(4, cout), nn.SiLU())


def local_motion(video, lengths):
    """Target-minus-mean and temporal spread in the two observed endpoint clips."""
    if (video.ndim != 4 or len(lengths) != len(video) or not lengths or
            min(lengths) < 2 or max(lengths) > video.shape[1]):
        raise ValueError('Invalid endpoint clip lengths')
    n = torch.as_tensor(lengths, device=video.device)
    t = torch.arange(16, device=video.device)
    start = torch.stack((torch.zeros_like(n), (n-16).clamp_min(0)), 1)
    indices = start[..., None] + t
    row = torch.arange(len(n), device=video.device)
    valid = (indices < n[:, None, None])[..., None, None]
    frames = video[row[:, None, None], indices.clamp_max(video.shape[1]-1)].float()
    count = n.clamp_max(16)[:, None, None, None]
    mean = frames.masked_fill(~valid, 0.).sum(2)/count
    variance = (frames - mean[:, :, None]).masked_fill(~valid, 0.).square().sum(2)/count
    target = torch.stack((video[:, 0], video[row, n-1]), 1)
    return torch.stack((target-mean, variance.sqrt()), 2).flatten(0, 1)


class ContourDetail(nn.Module):
    """Lift the CR prediction to the original frame's 2x canvas and learn its residual."""
    def __init__(self, view_detail=False, deep=False, motion=False, token_dim=None, plane_context=False):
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
        if plane_context:
            if not (deep and view_detail):
                raise ValueError('Plane conditioning requires deep view refinement')
            self.plane_affine = nn.Parameter(torch.zeros(2, 64, 1, 1))
        if motion:
            self.motion = nn.Sequential(nn.Conv2d(2, 12, 3, padding=1, bias=False),
                                        nn.GroupNorm(4, 12), nn.SiLU(),
                                        nn.Conv2d(12, 20, 1, bias=False))
            nn.init.zeros_(self.motion[-1].weight)
        if token_dim is not None:
            if not deep:
                raise ValueError('Endpoint tokens require the patch-aligned deep grid')
            self.lateral = nn.Sequential(nn.LayerNorm(token_dim, elementwise_affine=False),
                                         nn.Linear(token_dim, 64, bias=False))
            nn.init.zeros_(self.lateral[-1].weight)

    def forward(self, image, coarse, views=None, motion=None, tokens=None):
        if image.shape != (len(coarse), 2*coarse.shape[-2], 2*coarse.shape[-1]):
            raise ValueError('Expected a 2x frame per segmentation request')
        if self.view_detail and (views is None or views.shape != (len(image),) or views.dtype != torch.long):
            raise ValueError('Expected a 2CH/4CH index per requested frame')
        def up(x):
            return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        base = up(coarse.float())
        image = image.float()[:,None]
        local = image - F.avg_pool2d(image, 9, 1, 4, count_include_pad=False)
        fine = self.fine(torch.cat((image, local, base.softmax(1)), 1))
        mid = self.mid(fine)
        if hasattr(self, 'motion'):
            if motion is None or motion.shape != (len(mid), 2, *mid.shape[-2:]):
                raise ValueError('Missing aligned motion maps')
            mid = mid + self.motion(motion)
        context = self.context(mid)
        if hasattr(self, 'whole'):
            half = self.reduce_context(context)
            whole = self.whole(half)
            if hasattr(self, 'plane_affine'):
                sign = (2*views-1).to(whole)[:, None, None, None]
                scale, bias = self.plane_affine.to(whole).unbind(0)
                whole = whole + sign*(whole*scale + bias)
            if hasattr(self, 'lateral'):
                n, c, h, w = whole.shape
                if tokens is None or tokens.shape != (n, h*w, self.lateral[-1].in_features):
                    raise ValueError('Endpoint tokens must match the image grid and batch')
                whole = whole + self.lateral(tokens).transpose(1, 2).reshape(n, c, h, w)
            half = self.restore_half(torch.cat((half, up(whole)), 1))
            context = self.restore_context(torch.cat((context, up(half)), 1))
        merged = self.merge(torch.cat((mid, up(context)), 1))
        residual = self.exit(torch.cat((fine, up(merged)), 1))
        if self.view_detail:
            # Select the matching residual projection after the shared decoder.
            planes = residual.view(len(image), 2, 4, *residual.shape[-2:])
            residual = planes.gather(1, views[:,None,None,None,None].expand_as(planes[:, :1]))[:,0]
        return base + residual.float()
