import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from research_pipeline import ar_t9 as t
from tools import run_ar_t9 as run


class PairTests(unittest.TestCase):
    def test_end_exclusive_and_shift(self):
        self.assertEqual(t.weights((0,63),128),(2,1,1,1,1))
        self.assertEqual(t.weights((0,64),128),(1,1,1,1,1))
        self.assertEqual(t.weights((79,16),128),(1,2,1,1,1))
        adjusted,real,pad = t.jo.span(142,(13,76),True,13,True)
        self.assertEqual((adjusted,real,pad),((0,63),128,0))
        self.assertEqual(t.weights(adjusted,129),(2,1,1,1,1))
        self.assertEqual(t.weights((63,66),67),(1,))
        self.assertEqual(t.weights((1,30),52),())
        with self.assertRaises(ValueError):
            t.weights((-1,63),72)

    def test_gradient(self):
        for targets,expected in [((0,63),[2,1,1]),((60,30),[2,2,1]),((80,95),[1,1,2])]:
            pred = torch.tensor([1.,3.,5.],requires_grad=True)
            t.weighted_mae(pred,0.,t.weights(targets,96)).backward()
            torch.testing.assert_close(pred.grad,torch.tensor(expected)/sum(expected))
            self.assertAlmostEqual(pred.grad.sum().item(),1.)

    def test_neutral(self):
        for targets,n in [((),120),((1,1),128),((5,56),65),((0,160),161),((49,55),96)]:
            w = t.weights(targets,n)
            x = torch.randn(len(w),requires_grad=True)
            y = t.weighted_mae(x,1.,w)
            self.assertTrue(torch.equal(y,(x-1.).abs().mean()))
            with self.assertRaises(ValueError):
                t.weighted_mae(x[:-1],1.,w)

    def test_patient_balance(self):
        records = [dict(ef=0.,nframes=n,targets=ts,video=[],sample_id=str(i))
                   for i,(n,ts) in enumerate([(96,(5,50)),(64,())])]
        records.append(dict(ef=None,nframes=40,targets=(0,31),video=[],sample_id='2'))
        obj = SimpleNamespace(model=None,recompute=False,denominators=None,record=lambda *_:None)
        x = torch.tensor([1.,2.,3.],requires_grad=True)
        y = torch.tensor([5.],requires_grad=True)
        with patch.object(t.js,'forward',return_value=([x,y,None],None)), \
             patch.object(t.js,'objective',return_value=torch.tensor(.08)) as seg:
            loss = t.PairStream.loss(obj,records)
            loss.backward()
            self.assertAlmostEqual(loss.item(),.5*((1.75+5)/8+1))
            self.assertEqual(len(seg.call_args.args[1]),2)
        self.assertAlmostEqual(x.grad.sum().item(),y.grad.sum().item())
        self.assertIs(t.PairStream.evaluate_batch,t.js.JointStream.evaluate_batch)

    def test_validation_partition(self):
        ef = [dict(case=case,end=end,target=50,JR=51,T9=52) for case in 'ab' for end in (64,80,96)]
        seg = [dict(case='a',f=f,model='JR') for f in (16,63)]
        out = t.diagnostics(ef,seg)
        self.assertEqual(out['covered']['reads'],2)
        self.assertEqual(out['not_covered']['reads'],4)
        self.assertEqual(out['other']['reads'],5)
        self.assertEqual(out['other']['delta_pp'],1.)
        self.assertNotIn('JO2.json',run.FORMAL)
        self.assertIn('val_windows.json',run.FORMAL)
