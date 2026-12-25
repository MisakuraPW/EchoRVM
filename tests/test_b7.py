import unittest
import torch
from models.lag_readout import LagReadout, TemporalEFReadout, energy, LAGS
from research_pipeline import ar_je, ar_jc


class TestLag(unittest.TestCase):
    def test_pairs(self):
        z = torch.arange(4.).repeat_interleave(8).view(1, 32, 1)
        for n in (8, 16, 24, 32):
            for i, k in enumerate(LAGS):
                pairs = [(z[0,t,0]-z[0,t-k,0])**2 for t in range(k,n)]
                self.assertAlmostEqual(float(energy(z[:,:n])[0,i]), float(sum(pairs)/max(1,len(pairs))), places=6)
        self.assertFalse(energy(torch.ones_like(z)).any())
        with self.assertRaises(ValueError):
            energy(z[:,:31])

    def test_stream(self):
        base = TemporalEFReadout(384).eval()
        head = LagReadout.upgrade(base)
        x = torch.randn(2, 9, 8, 384, requires_grad=True)
        tokens = x.repeat_interleave(2, 2)
        first = tokens[:,:4].flatten(1,2)
        torch.testing.assert_close(base(first),head(first))
        head(first).sum().backward(retain_graph=True)
        self.assertGreater(head.lag.weight.grad.norm(), 0)
        with torch.no_grad():
            head.lag.weight.normal_(0,.01)
        grad, = torch.autograd.grad(energy(head.project(x[0:1,:4].flatten(1,2))).sum(), x)
        self.assertTrue((grad[0,:4].flatten(1).norm(dim=1)>0).all())
        self.assertFalse(grad[1].any() or grad[0,4:].any())
        with torch.no_grad():
            reads, order = ar_je.packed(head,tokens,[5,9],'all')
            stream = ar_jc.Stream(head,'projected',ar_jc.positions(head),balanced=False)
            for row, length in enumerate((5,9)):
                stream.reset()
                for t in range(length):
                    value = stream.push(x[row:row+1,t])
                    if t<3:
                        self.assertIsNone(value)
                    else:
                        torch.testing.assert_close(value[0],reads[t-3][order.index(row)],atol=1e-4,rtol=0)
