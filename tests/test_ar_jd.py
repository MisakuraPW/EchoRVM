import copy
import unittest

import torch
from torch import nn

from research_pipeline import ar_jd as jd
from research_pipeline.ar_natural_seg import objective


class Simple(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)

    def forward(self, x, grid):
        return self.linear(x).permute(0, 3, 1, 2)


class TinyStream(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_parameter('w', nn.Parameter(torch.ones(())))

    def stream_clip(self, clip, state):
        first = clip[:, :1]*self.w
        if state is not None:
            first = first+state
        return dict(features=(first+torch.arange(8)[None])[:, :, None, None].expand(-1,-1,196,384),
                    final_state=first)


class TestJD(unittest.TestCase):
    def test_gate(self):
        anchor = dict(instant=3.777, dice=.92623)
        timing = dict(shared=dict(all_ms=[70]), two=dict(all_ms=[99]))
        metrics = dict(instant=3.76, dice_mean=.92419)
        self.assertTrue(jd.eligible(metrics, anchor, timing))
        for bad in [dict(instant=3.84), dict(dice_mean=.926)]:
            self.assertFalse(jd.eligible({**metrics, **bad}, anchor, timing))
        self.assertFalse(jd.eligible(metrics, anchor, dict(shared=timing['two'], two=timing['two'])))

    def test_crops(self):
        for n, targets in [(3,(0,2)), (20,(1,5)), (48,(15,46)), (42,(13,41))]:
            for view in range(3):
                s, times, real, pad = jd.crop(n, targets, 42, 7, view)
                self.assertEqual(s%2, int(view==2 and min(targets)>0))
                self.assertEqual(tuple(t+s for t in times), targets)
                self.assertEqual((real+pad)%16, 0)
                self.assertLess(max(times), real)
                if pad:
                    self.assertEqual(real+s, n)
            self.assertEqual(jd.crop(n, targets, 42, 7, 2), (s, times, real, pad))

    def test_cycle(self):
        each = [jd.schedule(79,3,k) for k in range(5,8)]
        self.assertTrue(torch.equal(each[1], jd.schedule(79,3,6)))
        self.assertEqual(len({tuple(item) for seq in each for item in seq.tolist()}), 79*3)

    def test_token_gather(self):
        data = [dict(video=torch.arange(16.)+3, targets=(4,5)),
                dict(video=torch.arange(32.)+1, targets=(1,31))]
        x = jd.TokenReader(TinyStream())(data)
        self.assertFalse(x.requires_grad)
        self.assertEqual(x[:,:,0,0].tolist(), [[5,5],[1,25]])

    def test_batch(self):
        torch.manual_seed(1)
        dec = Simple()
        other = copy.deepcopy(dec)
        cache = (torch.randn(5,3,2,4,4,2), torch.randint(2,(5,3,2,4,4)))
        ix = jd.schedule(5,3,2)
        x, y = jd.fetch(cache, ix, 'cpu')
        pred = dec(x,14)
        samples = [dict(mask=m,targets=(1,2)) for m in y.split(2)]
        torch.testing.assert_close(jd.dice_loss(pred,y), objective(pred,samples))
        for net, micro in [(dec,2),(other,5)]:
            jd.update(net,torch.optim.SGD(net.parameters(),lr=.01),cache,ix,micro)
        for a,b in zip(dec.parameters(),other.parameters()):
            torch.testing.assert_close(a,b)
        res = jd.validate(dec,[x[:,:1] for x in cache])
        self.assertTrue(0 < res['dice'] < 1)
