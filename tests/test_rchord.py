import unittest
from types import SimpleNamespace
from tests.test_ar_jm import Backbone,Segment
from unittest.mock import patch
import numpy as np
import torch
from research_pipeline import ar_rchord as rc, ar_p3 as p3, ar_jc, ar_je


class ChordTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.h = p3.live.TemporalEFReadout(384)
        self.stats = np.array([[[.1,.2,.3,.4],[0]*4],[[.03]*4,[.08]*4]])
        rc.install(self.h,self.stats)
        self.h.eval()

    @patch.object(rc,'_trace_mask',side_effect=lambda t: np.array([t['size']]))
    def test_target(self,_):
        def trace(i,size,lines):
            return dict(frame=i,size=size,points=[[0,0,1,0]]+
                        [[0,j,a,j] for a in lines for j in range(5)])
        a,b = trace(7,100,[1,2,3,4]),trace(30,50,[2,1,1,1])
        m,d = rc.target([b,a])
        np.testing.assert_allclose(m,np.array([1,4,9,16])/30)
        self.assertLess(d[0],0)
        self.assertAlmostEqual(d.sum(),0)
        self.assertAlmostEqual((m*d).sum()+np.mean([-3,.75,8/9,15/16]),1-7/30)
        b['points'] *= 2
        self.assertIsNone(rc.target([a,b]))

    def test_coverage(self):
        pred = torch.zeros(2,2,4,requires_grad=True)
        reader = p3.FullMass()
        reader.regions = [(64,[1,0],pred),(80,[1],pred[:1])]
        samples = [dict(patient='x',targets=(4,63)),dict(patient='y',targets=(63,64)),dict(patient='z')]
        pairs = {k:self.stats[1] for k in 'xy'}
        loss = rc.auxiliary(self.h,reader,samples,pairs)
        self.assertAlmostEqual(loss.item(),2/3)
        loss.backward()
        torch.testing.assert_close(pred.grad[0],pred.grad[1])
        samples[1]['targets'] = (20,80)
        self.assertAlmostEqual(rc.auxiliary(self.h,reader,samples,pairs).item(),1/3)

    def test_replay(self):
        h = self.h
        vids = torch.randn(2,9,8,384)
        states = torch.randn(2,9,1,384,requires_grad=True)
        for init in (True,False):
            if not init:
                for p in h.chord.parameters():
                    torch.nn.init.normal_(p,std=.01)
            reader,old = p3.FullMass(),None
            stream = ar_jc.Stream(h,'projected',ar_jc.positions(h),balanced=False)
            for i in range(9):
                online = stream.push(vids[:,i],state=states[:,i])
                if i<3:
                    continue
                x = vids[:,i-3:i+1].flatten(1,2).repeat_interleave(2,1)
                k = 2 if i<6 else 1
                y = reader(h,x[:k],list(range(k)),state=states[:k,i])
                torch.testing.assert_close(y,online[:k],rtol=0,atol=1e-4)
                if init:
                    ref,old = ar_je.read(h,x,old,'all')
                    torch.testing.assert_close(y,ref[:k],rtol=0,atol=1e-4)
            self.assertEqual(stream.storage(torch.zeros(2,1,384)),2*7940)
        y.sum().backward()
        self.assertGreater(h.chord.delta.weight.grad.norm(),0)
        self.assertGreater(states.grad[0,-1].norm(),0)
        self.assertEqual(states.grad[1].norm(),0)

    def test_postlock_alignment(self):
        net = torch.nn.Module()
        net.backbone,net.seg,net.ef,net.refiner = Backbone(),Segment(),self.h,p3.Refiner()
        self.h.full_mass = True
        torch.nn.init.normal_(self.h.chord.delta.weight,std=.01)
        net.eval()
        samples = [dict(video=torch.rand((n+15)//16*16,3,112,112),nframes=n,
                        targets=(),patient=i) for i,n in enumerate([129,127,153,128])]
        collected = {}
        p3.live.packed(net,samples,regional128=collected)
        self.assertEqual(set(collected),{0,2,3})
        for i in collected:
            single = {}
            p3.live.packed(net,[samples[i]],regional128=single)
            np.testing.assert_allclose(single[i],collected[i],atol=1e-6)
        cases = [dict(patient=i,frames=r['nframes'],traces=[dict(frame=0),dict(frame=t)])
                 for i,(r,t) in enumerate(zip(samples,[127,15,128,92]))]
        data = SimpleNamespace(cases=cases,labels=[60.]*4)
        with patch.object(rc,'target',side_effect=[collected[0],collected[3]]):
            receipt = rc.validation_receipt(collected,data,self.h.chord.stats)
        self.assertEqual((receipt['ef128'],receipt['valid']),(3,2))
        self.assertEqual(receipt['term_pp']['mae'],0)
