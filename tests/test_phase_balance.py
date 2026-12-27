import unittest
import torch
from models import phase_balance as cb
from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_jc, ar_je, camus_transfer


class BalanceTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        self.h = TemporalEFReadout(384).eval()
        cb.install(self.h)
        self.h.eval()
        self.pos = ar_jc.positions(self.h)

    def test_constant(self):
        for bias in (0.,100.,-100.):
            with torch.no_grad():
                self.h.balance.polarity.bias.fill_(bias)
            z = torch.randn(2,64,64)
            x,a = self.h.balance.moments(self.h,z,self.pos)
            _,d = self.h.balance.terms(self.h,(x*a.softmax(1)).sum(1))
            self.assertLess(d.abs().max().item(),1e-6)
        with torch.no_grad():
            self.h.balance.polarity.weight.normal_()
            self.h.balance.polarity.bias.zero_()
        x,a = self.h.balance.moments(self.h,z[:,:1].expand_as(z),self.pos)
        _,d = self.h.balance.terms(self.h,(x*a.softmax(1)).sum(1))
        self.assertLess(d.abs().max().item(),1e-5)

    def test_ledger(self):
        h = self.h
        with torch.no_grad():
            h.balance.polarity.weight.normal_(std=.1)
        stream = ar_jc.Stream(h,'projected',self.pos,balanced=False)
        x = torch.randn(2,10,8,384,requires_grad=True)
        history,old = None,[]
        for i in range(10):
            y = stream.push(x[:,i])
            if i<3:
                self.assertIsNone(y)
                continue
            desc = x[:,i-3:i+1].flatten(1,2).repeat_interleave(2,1)
            pred,history = ar_je.read(h,desc,history,'all')
            z,a = h.balance.moments(h,h.project(desc),self.pos)
            f,w = (torch.cat(group,1) for group in zip(*old,(z,a)))
            ref = h.balance.predict(h,(f*w.softmax(1)).sum(1))
            old.append((z[:,:16],a[:,:16]))
            torch.testing.assert_close(pred,ref,atol=1e-4,rtol=0)
            torch.testing.assert_close(pred,y,atol=1e-4,rtol=0)
        self.assertEqual(stream.storage(torch.zeros(2,1,384)),2*8456)
        params = [x,h.balance.polarity.weight,h.balance.delta.weight]
        g = torch.autograd.grad(pred.sum(),params)
        other = torch.autograd.grad(ref.sum(),params)
        for a,b in zip(g,other):
            self.assertGreater(a.norm(),0)
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
        self.assertGreater(g[0][:,0].norm(),0)

    def test_anchors(self):
        area = torch.tensor([[2,8],[8,2],[3,3],[2,9]])
        logits = torch.zeros(4,2,requires_grad=True)
        loss = cb.anchor(logits,area,torch.tensor([True,True,True,False]))
        loss.mean().backward()
        self.assertTrue(torch.equal(logits.grad.sign(),torch.tensor([[1,-1],[-1,1],[0,0],[0,0]])))
        samples = [dict(targets=(0,1)),dict(targets=(9,145),mask=torch.stack([torch.ones(4,4),torch.eye(4)]))]
        anchors = {(1,j):torch.randn(384) for j in (0,1)}
        cb.training(self.h,samples,anchors).backward()
        self.assertGreater(self.h.balance.polarity.weight.grad.norm(),0)

    def test_camus(self):
        h = self.h
        x = torch.randn(3,80,384,requires_grad=True)
        n = torch.tensor([73,27,3])
        y = camus_transfer.read_ef(h,x,n)
        for i in range(3):
            p = camus_transfer.read_ef(h,x[i:i+1,:n[i]],n[i:i+1])
            torch.testing.assert_close(y[i:i+1],p,atol=1e-4,rtol=0)
        y.sum().backward()
        self.assertFalse(x.grad[0,:9].any())
        self.assertFalse(x.grad[1,27:].any())
        self.assertGreater(h.balance.polarity.weight.grad.norm(),0)
