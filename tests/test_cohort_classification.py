import unittest
import torch
from torch import nn
from tools.cohort_classification import regional,Motion,view_index,region_loss


class Fake(nn.Module):
    in_chans=1

    def stream_clip(self,x,state):
        z = x.reshape(1,8,-1).mean(-1)[:,:,None,None]*torch.arange(384.)
        z = z.expand(-1,-1,196,-1)
        return {'features':z,'final_state':z.mean((1,2))}


class TestHeads(unittest.TestCase):
    def test_mi_eval(self):
        from unittest.mock import patch
        from tools.cohort_classification import mi_eval
        torch.set_num_threads(1)
        net = Motion(Fake())
        cases = [[dict(cls=dict(NSTEMI=i),id=j) for j in (2,0)] for i in (0,1)]
        with patch('tools.cohort_classification.core.frames',return_value=torch.randn(16,1,3,3)):
            out = mi_eval(net,cases)
        self.assertEqual(set(out),{'all','2CH','PLAX'})
        self.assertEqual(out['all']['n'],2)

    def test_audit_only_after_prediction(self):
        from tools.cohort_classification import acquisition_audit,Region
        base = {k:nn.Linear(384,1) for k in ('PAH','ASD')}
        x = [torch.randn(3,d) for d in (384,32,16)]
        x[1] = torch.randn(3,4,384)
        y = torch.tensor([[0,1],[1,0],[1,0]])
        rows = [dict(key=0,records={0:dict(thw=(10,600,800))},cls=dict(PAH=int(t)),
                     masks={0:torch.tensor(i)}) for i,t in enumerate(y[:,0])]
        head = Region(base)
        a = acquisition_audit(base,head,(x,y),rows)
        self.assertEqual(a['600x800:empty']['n'],1)
        self.assertEqual(a['600x800:all']['positive'],2)
        rows[0]['masks'][0] = torch.tensor(1)
        b = acquisition_audit(base,head,(x,y),rows)
        self.assertEqual(a['600x800:all'],b['600x800:all'])

    def test_views(self):
        torch.set_num_threads(1)
        net = Motion(Fake()).eval()
        xs = [torch.randn(n,1,3,3) for n in (1,19,32)]
        y,v = net(xs,[2,0,1])
        torch.testing.assert_close(y,v.mean())
        torch.testing.assert_close(y,net(xs[::-1],[1,0,2])[0])
        self.assertTrue(net(xs[:1],[0])[0].isfinite())
        with self.assertRaises(ValueError):
            view_index('NSTEMI')
        net.train()
        net(xs,[2,0,1])[0].backward()
        self.assertTrue(net.output.weight.grad.isfinite().all())

    def test_no_labels(self):
        x = torch.randn(3,2,requires_grad=True)
        region_loss(x,torch.tensor([[0,1],[1,-1],[1,0]])).backward()
        self.assertEqual(float(x.grad[1,1]),0)
        _,l,a = regional(torch.ones(8,196,384),torch.zeros(8,5,112,112),(14,0,84,112))
        self.assertEqual(float(l.abs().max()),0)
        torch.testing.assert_close(a,torch.full_like(a,.2))
