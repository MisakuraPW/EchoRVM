import unittest
import numpy as np
import torch
from research_pipeline.native_field import sample,restore,jitter,projected_fit
from tools.cardiac_shape import measure,summarize,report


class NativeTest(unittest.TestCase):
    def test_inverse(self):
        torch.set_num_threads(1)
        fit = (28,0,168,224)
        raw = np.zeros((600,800),np.uint8)
        raw[120:280,300:450] = 2
        mask = sample(raw,fit,True)
        z = torch.nn.functional.one_hot(torch.tensor(mask,dtype=torch.long),5).permute(2,0,1)[None].float()
        out = restore(z,fit,raw.shape).argmax(1)[0].numpy()
        self.assertLess((out!=raw).sum(),650)
        self.assertEqual(restore(z).shape,(1,5,224,224))
        self.assertAlmostEqual(projected_fit(fit)[1],-44*224/144)
        x = torch.tensor(mask)[None].float()
        a,b,c = jitter(x,z,x,1.,0.,0.)
        torch.testing.assert_close(a,x,atol=.0001,rtol=.0001)
        self.assertTrue(torch.equal(c,x))

    def test_statistics(self):
        p = torch.rand(7,4,30,40)
        vals = measure(p)
        self.assertEqual(summarize(vals).numel(),24)
        torch.testing.assert_close(summarize(vals),summarize(vals.flip(0)))
        self.assertTrue(torch.isfinite(summarize(measure(p*0))).all())

    def test_fusion(self):
        z = np.array([-2.,2.])
        batch = (np.zeros((2,24)),z,z,np.array([[0,0],[1,1]]),np.ones(2,bool),0.)
        result = report(batch,dict(center=[0]*24,scale=[1]*24,weight=[0]*24,bias=0.))
        self.assertEqual(result['ASD'],result['all']['parent'])
        self.assertGreater(result['all']['fusion']['bce'],result['all']['parent']['bce'])
