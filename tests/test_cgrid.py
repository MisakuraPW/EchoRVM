import unittest
from unittest.mock import patch
import torch
from research_pipeline import ar_cgrid as g


class TestGrid(unittest.TestCase):
    def test_borders(self):
        source = torch.rand(2,16,16)
        for dy,dx in [(0,0),(1,-4),(-2,3),(-4,-1),(3,3)]:
            p = g.t6.translate(source,dy,dx)
            a,b = g.aligned(p,source,(dy,dx))
            self.assertEqual(a.shape[-2:],(16-abs(dy),16-abs(dx)))
            self.assertFalse(g.discrepancy(a,b).any())

    def test_pairing(self):
        net = torch.nn.Sequential(torch.nn.Dropout(),torch.nn.Linear(1,1)).train()
        net[0].eval()
        a,b = torch.tensor([1.,3.],requires_grad=True),torch.tensor([1.])
        orig = torch.randn(2,2,8,8)
        moved = g.t6.translate(orig,1,-2).requires_grad_()
        rows = [dict(ef=1.,targets=[],spatial=(0,0)),dict(ef=2.,targets=[0,1],
                spatial=(1,-2),before_shift=torch.ones(1))]
        def teacher(model,records):
            self.assertFalse(torch.is_grad_enabled() or model.training)
            self.assertEqual(len(records),1)
            torch.rand(5)
            return [torch.tensor([1.,1.])],orig
        rng = torch.random.get_rng_state()
        with patch.object(g.js,'forward',teacher):
            e,s = g.consistency(net,rows,([b,a],moved))
            self.assertTrue(torch.equal(torch.random.get_rng_state(),rng))
            self.assertTrue(net.training and not net[0].training)
            self.assertLess(float(s.detach()),1e-13)  # softmax reduction roundoff
            self.assertEqual(float(e.detach()),.375)
            e.backward()
            torch.testing.assert_close(a.grad,torch.tensor([0.,.25]))
            solo = g.consistency(net,rows[1:],([a],moved))
            self.assertEqual(float(solo[0].detach()),.75)
            self.assertEqual(g.consistency(net,rows[:1],([b],None)),(None,None))
