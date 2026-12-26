import unittest
import torch
from models.pair_detail import PairDetail
from research_pipeline import ar_je,ar_jm,ar_jc
from research_pipeline.ar_p3 import Refiner
from research_pipeline import ar_p3
from tests.test_ar_jm import Backbone,Segment


class DetailTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        self.branch = PairDetail()
        self.inputs = torch.rand(2,16,3,112,112)
        self.z = torch.randn(2,8,196,384)
        self.base = self.z.mean(2).repeat_interleave(2,1)

    def test_sign_tail_and_gradients(self):
        branch = self.branch
        d,h = branch(self.inputs,self.z,self.base,[16,13])
        self.assertTrue(torch.equal(d,self.base))
        self.assertEqual(branch.adjustment(h).count_nonzero(),0)
        self.assertEqual(h[1,6:].count_nonzero(),0)
        (d[:,::2].sum()+branch.adjustment(h).mean()).backward()
        for p in (branch.ef.weight,branch.mask.weight):
            self.assertGreater(float(p.grad.norm()),0)
        with torch.no_grad():
            branch.ef.weight.normal_(std=.1)
            branch.mask.weight.normal_(std=.1)
        d,h = branch(self.inputs,self.z,self.base,[16,13])
        reverse = torch.arange(16)^1
        dd,hh = branch(self.inputs[:,reverse],self.z,self.base,[16,13])
        torch.testing.assert_close(h,-hh)
        torch.testing.assert_close(d[:,reverse],dd)
        torch.testing.assert_close(d[1,12:],self.base[1,12:])
        logits = torch.randn(16,2,112,112)
        ref = Refiner()
        dense = branch.dense(self.inputs,h,logits,ref)
        flip = branch.dense(self.inputs[:,reverse],hh,logits,ref)
        torch.testing.assert_close(dense.reshape(2,16,112,112)[:,reverse],flip.reshape(2,16,112,112))
        (d[:,1::2].sum()+dense[::2].mean()).backward()
        self.assertGreater(float(branch.patch.weight.grad.norm()),0)

    def test_decoder_refit(self):
        from research_pipeline.ar_jd import decode_cached
        torch.nn.init.normal_(self.branch.mask.weight,std=.1)
        _,h = self.branch(self.inputs,self.z,self.base,[16,13])
        dec = Segment()
        for t in (0,1,12):
            u = self.z[:,t//2]
            hidden = h[:,t//2]
            sign = 1 if t%2 else -1
            cached = torch.cat((u,sign*self.branch.mask(hidden)),-1)
            logits = decode_cached(dec,cached)
            torch.testing.assert_close(logits[:,1],dec(u,14)[:,1]+sign*self.branch.adjustment(hidden))
            torch.testing.assert_close(logits[:,0],dec(u,14)[:,0])

    def test_nonzero_fifo(self):
        head = ar_jm.TemporalEFReadout(384).eval()
        head.individual_frames = True
        reader = ar_jc.Stream(head,'projected',ar_jc.positions(head),balanced=False)
        ref = ar_je.Online(head,'all')
        torch.nn.init.normal_(self.branch.ef.weight,std=.2)
        different = ar_je.Online(head,'all')
        gaps = []
        with torch.no_grad():
            for t in range(8):
                d,_ = self.branch(self.inputs,self.z+t*.05,self.base+t*.05,[16,16])
                actual,expected = reader.push(d),ref.push(d)
                alternate = different.push(d[:,torch.arange(16)^1])
                if expected is not None:
                    torch.testing.assert_close(actual,expected,rtol=0,atol=1e-4)
                    gaps.append(float((actual-alternate).abs().max()))
        self.assertEqual(len(gaps),5)
        self.assertGreater(max(gaps),1e-5)
        self.assertEqual(reader.storage(torch.zeros(2,1,384)),2*14084)

    def test_packed_sparse_and_live(self):
        class Grid(Backbone):
            def stream_clip(self,x,state):
                out = super().stream_clip(x,state)
                out['features'] = out['features'].expand(-1,-1,196,-1)
                return out
        net = torch.nn.Module()
        net.backbone,net.ef,net.seg = Grid(),ar_jm.TemporalEFReadout(384),Segment()
        net.refiner = Refiner()
        net.ef.full_mass = True
        ar_p3.attach(net)
        net.eval()
        for layer in (net.pair_detail.ef,net.pair_detail.mask):
            torch.nn.init.normal_(layer.weight,std=.2)
        rows = []
        for n in [17,128,79]:
            x = torch.rand(n,3,112,112)
            rows.append(dict(video=torch.cat([x,x[-1:].expand((-n)%16,-1,-1,-1)]),
                             targets=[3,n-1],nframes=n,pad=(-n)%16,ef=50 if n>=64 else None))
        sparse,z = ar_p3.js.forward(net,rows,ef_reader=ar_p3.FullMass(),recompute=True)
        with torch.no_grad():
            dense,dense_logits = ar_p3.js.forward(net,rows,dense=True,ef_reader=ar_p3.FullMass())
            torch.testing.assert_close(dense_logits,z)
            torch.testing.assert_close(dense,sparse)
        deployed,y = ar_jm.packed(net,rows)
        for a,b in zip(sparse,deployed):
            torch.testing.assert_close(a,b,rtol=0,atol=1e-4)
        m = net.refiner(ar_p3.ar_jf.targets(rows,'cpu'),z[:,1]-z[:,0])[0]
        self.assertTrue(torch.equal(m>0,y[:,1].bool()))
        (m.square().mean()+sparse[1][-1]).backward()
        for layer in [net.pair_detail.ef,net.pair_detail.mask,net.pair_detail.patch]:
            self.assertGreater(layer.weight.grad.norm(),0)
