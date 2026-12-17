import copy
import math
import unittest

import torch

from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_je as je


def explicit(head,clips):
    retired,values = [],[]
    for end in range(4,len(clips)+1):
        x,a = je.scores(head,clips[end-4:end].reshape(1,64,384))
        xx = torch.cat([x]+[u for u,_ in retired],1)
        aa = torch.cat([a]+[b-math.log(len(retired)) for _,b in retired],1)
        values.append(head.regress((xx*aa.softmax(1)).sum(1)).reshape(())*100)
        retired.append((x[:,:16],a[:,:16]))
    return torch.stack(values)


class JETests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.head = TemporalEFReadout(384)
        with torch.no_grad():
            self.head.regress[-1].weight.normal_(0,.04)

    def test_explicit_and_gradient(self):
        clips = torch.randn(8,16,384,dtype=torch.float64,requires_grad=True)
        head = self.head.double()
        other = copy.deepcopy(head)
        x = clips.detach().clone().requires_grad_(True)
        expected = explicit(other,x)
        stream = je.Online(head,True)
        y = [stream.push(c[None]) for c in clips]
        self.assertEqual(y[:3],[None]*3)
        actual = torch.cat(y[3:])
        torch.testing.assert_close(actual,expected,atol=1e-10,rtol=1e-10)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(clips.grad,x.grad)
        for a,b in zip(head.parameters(),other.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad,b.grad)

    def test_causal_bounded(self):
        x = torch.randn(32,16,384)
        for retain in (True,False):
            stream = je.Online(self.head,retain)
            with torch.no_grad():
                for i,c in enumerate(x):
                    y = stream.push(c.clone()[None])
                    if i>=3:
                        if i==3 or not retain:
                            torch.testing.assert_close(y,self.head(x[i-3:i+1].reshape(1,64,384))*100)
                        self.assertEqual(len(stream.fifo),4)
                        if retain:
                            h = stream.history
                            self.assertEqual(h.count,i-2)
                            self.assertEqual(h.mean.untyped_storage().nbytes()+h.log_z.untyped_storage().nbytes(),260)
            if retain:
                torch.testing.assert_close(y,explicit(self.head,x)[-1:],atol=1e-4,rtol=0)

    def test_patient_mean(self):
        x = torch.randn(4,12,16,384)
        lengths = [4,12,6,5]
        y = torch.randn(4)
        for i,k in enumerate(lengths):
            x[i,k:] = float('nan')
        loss = je.patient_loss(self.head,x,lengths,y,True)
        expected = torch.stack([(explicit(self.head,x[i,:n])-y[i]).abs().mean()
                                for i,n in enumerate(lengths)]).mean()
        torch.testing.assert_close(loss,expected)

    def test_stable(self):
        state = None
        for shift in (1000.,-1000.,1100.,900.):
            h,m = je.merge(torch.ones(1,16,64),torch.full((1,16,1),shift),state)
            self.assertTrue(torch.isfinite(m).all())
            torch.testing.assert_close(h,torch.ones_like(h))
            state = je.History(h,m,1)

    def test_selection_and_views(self):
        from tools import run_ar_je as run
        jd = dict(J=1.23)
        row = dict(same=True,M=3.8,J=1.15,shared=71,two=138)
        anchor = dict(instant=3.78)
        self.assertEqual(run.choose(jd,row,anchor),'JOD')
        for key,value in [('same',False),('M',3.84),('J',1.23),('shared',139)]:
            self.assertEqual(run.choose(jd,{**row,key:value},anchor),'JD')
        order,views = run.epoch_order(7427,2)
        self.assertTrue(torch.equal(order.sort().values,torch.arange(7427)))
        self.assertTrue(torch.equal(views,1-run.epoch_order(7427,1)[1]))

    def test_metrics_and_replay(self):
        import numpy as np
        from tools import run_ar_je as run
        tokens = torch.randn(4,1,8,16,384)
        cache = dict(tokens=tokens,lengths=[4,7,8,8])
        for retain in (False,True):
            pred = run.predictions(self.head,cache,retain,'cpu')
            self.assertEqual(np.isfinite(pred).sum(1).tolist(),[1,4,5,5])
            for i in (2,3):
                expected = (explicit(self.head,tokens[i,0]) if retain else
                            torch.stack([self.head(tokens[i,0,j:j+4].reshape(1,64,384))[0]*100 for j in range(5)]))
                np.testing.assert_allclose(pred[i],expected.detach().numpy(),atol=.0001,rtol=0)
        y = np.array([[40,41,39,41,39],[58,60,60,60,60]])
        stats = run.groups({k:y for k in run.SYSTEMS},np.array([40,60]),128)
        self.assertEqual(stats['all']['M']['JT'],.5)
        self.assertAlmostEqual(stats['all']['mean5']['JT'],.2)
        self.assertFalse(je.useful(stats,'JE',True))
        self.assertEqual(stats['under50']['n'],1)
        self.assertEqual(stats['all']['paired_delta_lo_hi']['JE-JT']['M'],[0.,0.,0.])

    def test_timing_by_arrival(self):
        from tools.run_ar_je import summarize_times
        for n in (8,16):
            x = [list(range(1,n+1))]*20
            s = summarize_times(x,[100]*n)
            self.assertEqual(s['ends'][-1],16*n)
            self.assertEqual(s['step_ms_p50_p95'][-1],[n,n])
            self.assertEqual(s['all_ms'][0],n*(n+1)//2)
            with self.assertRaises(ValueError):
                summarize_times(x[1:],[100]*n)
