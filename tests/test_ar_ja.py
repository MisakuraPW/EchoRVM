import copy
import unittest
import torch

from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_je as je
from tools import run_ar_ja as run


def explicit(head,x):
    history,values = [],[]
    for stop in range(4,len(x)+1):
        v,a = je.scores(head,x[stop-4:stop].reshape(1,64,384))
        parts = history+[(v,a)]
        tokens,weights = [torch.cat(items,1) for items in zip(*parts)]
        values.append(head.regress((tokens*weights.softmax(1)).sum(1)).squeeze()*100)
        history.append((v[:,:16],a[:,:16]))
    return torch.stack(values)


class JATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.head = TemporalEFReadout(384).double()
        with torch.no_grad():
            self.head.regress[-1].weight.normal_(0,.03)

    def test_values_gradients_mixed(self):
        other = copy.deepcopy(self.head)
        lengths = [5,11,4,8]
        x = torch.randn(4,11,16,384,dtype=torch.double,requires_grad=True)
        y = x.detach().clone().requires_grad_(True)
        target = torch.randn(4,dtype=torch.double)
        actual = je.patient_loss(self.head,x,lengths,target,run.base.retention('JA'))
        expected = torch.stack([(explicit(other,row[:n])-t).abs().mean()
                                for row,n,t in zip(y,lengths,target)]).mean()
        torch.testing.assert_close(actual,expected,atol=1e-10,rtol=1e-10)
        actual.backward()
        expected.backward()
        torch.testing.assert_close(x.grad,y.grad)
        for p,q in zip(self.head.parameters(),other.parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad,q.grad)

    @torch.no_grad()
    def test_online(self):
        x = torch.randn(23,16,384)
        head = self.head.float()
        for constant in (False,True):
            if constant:
                head.score.weight.zero_()
                head.score.bias.fill_(10)
            stream,ref = je.Online(head,'all'),je.Online(head,True)
            full = explicit(head,x)
            for i,row in enumerate(x):
                a,b = stream.push(row[None].clone()),ref.push(row[None].clone())
                if i<3:
                    continue
                if i<=4:
                    self.assertTrue(torch.equal(a,b))
                self.assertLessEqual(len(stream.fifo),4)
                self.assertEqual(sum(v.untyped_storage().nbytes() for v in stream.history[:2]),260)
                torch.testing.assert_close(a[0],full[i-3],atol=.0002,rtol=0)
            if constant:
                slices = [je.scores(head,x[j:j+4].reshape(1,64,384))[0][:,:16] for j in range(len(x)-4)]
                slices.append(je.scores(head,x[-4:].reshape(1,64,384))[0])
                expected = head.regress(torch.cat(slices,1).mean(1)).flatten()*100
                torch.testing.assert_close(a,expected,atol=.0002,rtol=0)

    def test_extreme(self):
        old = je.History(torch.tensor([[7.]]),torch.tensor([[1000.]]),20)
        h,mass = je.merge(torch.ones(1,16,1),torch.full((1,16,1),-2000.),old)
        self.assertTrue(torch.isfinite(mass).all())
        self.assertEqual(h.item(),7.)

    def test_constant_mass_before_retiring(self):
        with torch.no_grad():
            self.head.score.weight.zero_()
            for retain in (True,'all'):
                stream = je.Online(self.head,retain)
                values = []
                for _ in range(16):
                    stream.push(torch.randn(2,16,384,dtype=torch.double),shares=values)
                self.assertEqual(len(values),13)
                for n,v in enumerate(values):
                    expected = n/(n+4) if retain=='all' else (.2 if n else 0.)
                    torch.testing.assert_close(v,torch.full_like(v,expected))
