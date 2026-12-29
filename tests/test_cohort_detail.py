import collections
import unittest
import numpy as np
import torch
from tools.cohort_detail import Detail,align,loss,unique,score,complete


class DetailTest(unittest.TestCase):
    def test_cross_clip_temporal_input(self):
        from research_pipeline.spatial_exit import SpatialExit,appearance,gather
        torch.set_num_threads(1)
        frames = torch.rand(19,224,224)
        batch = gather(frames,[0,1,15,16,18])
        torch.testing.assert_close(gather(frames[13:],[3,5]),batch[-2:])
        a = appearance(batch)
        self.assertEqual(a[0,2:].abs().max(),0)
        torch.testing.assert_close(a[3,2],frames[16]-frames[13:16].mean(0))
        torch.testing.assert_close(a[1,3],frames[:2].std(0,unbiased=False))
        torch.manual_seed(42)
        base = SpatialExit(5)
        torch.manual_seed(42)
        head = SpatialExit(5,True)
        features = torch.randn(5,384,14,14)
        z = head(batch,features)
        torch.testing.assert_close(z,base(batch[:,0],features),atol=1e-5,rtol=1e-4)
        z.square().mean().backward()
        self.assertGreater(head.down[0][1][0].weight.grad[:,8:].norm().item(),0)
        with torch.no_grad():
            head.down[0][1][0].weight[:,8:].normal_(std=.01)
            torch.testing.assert_close(head(gather(frames[13:],[3,5]),features[-2:]),
                                       head(batch,features)[-2:],atol=1e-5,rtol=1e-4)

    def test_semantic_schedule(self):
        from tools.cohort_detail import spatial_rate
        rates = [spatial_rate(i) for i in range(1,61)]
        self.assertEqual(max(rates),.001)
        self.assertAlmostEqual(rates[-1],.00001)
        self.assertTrue(all(a>b for a,b in zip(rates[2:],rates[3:])))

    def test_train_smoke_keeps_native_masks(self):
        from tools.cohort_detail import native_for_scoring
        args = ({7:'a',12:'b'},[7,12],[1])
        self.assertEqual(native_for_scoring(*args,'train',True),['b'])
        self.assertIsNone(native_for_scoring(*args,'train',False))
        self.assertEqual(native_for_scoring(*args,'val',False),['b'])

    def test_spatial_exit(self):
        from research_pipeline.spatial_exit import registered, SpatialExit
        torch.set_num_threads(1)
        tokens = torch.randn(2,196,384,requires_grad=True)
        features = registered(tokens,(10,0,92,112),(20,0,184,224))
        torch.testing.assert_close(features.flatten(2).transpose(1,2),tokens,atol=1e-5,rtol=1e-5)
        net = SpatialExit(5)
        x = torch.rand(2,224,224,requires_grad=True)
        y = torch.randint(5,x.shape)
        coarse = torch.full((2,5,224,224),float('nan'))
        batch = [[(x,coarse,y,(0,0,224,224),None,features)]]
        loss(net,batch).backward()
        for t in (tokens,x,net.project[0].weight):
            self.assertTrue(torch.isfinite(t.grad).all())
            self.assertGreater(t.grad.norm().item(),0)
        self.assertEqual(score(net,batch)['frames'],2)

    def test_total_area(self):
        y = np.ones(1000,dtype=np.uint8)
        y[500:] = 4
        self.assertTrue(complete(y))
        self.assertFalse(complete(y[:-1]))

    def test_native_counts_tiny_target(self):
        y = torch.zeros(2,224,224,dtype=torch.uint8)
        y[0,100,100] = 1
        cases = [[(y.float(),torch.zeros(2,2,224,224),y,(0,0,224,224),[np.eye(4,dtype=np.uint8)]*2)]]
        self.assertEqual(score(None,cases)['frames'],1)
        self.assertEqual(score(None,cases,True)['frames'],2)

    def test_fit(self):
        x = torch.arange(112.).reshape(1,1,112,1).expand(1,1,112,112)
        z = align(x,(13,0,86,112),(25,0,173,224))
        self.assertAlmostEqual(float(z[0,0,111,10]),55.5,places=4)

    def test_targets(self):
        a = np.eye(2)
        counts = collections.Counter()
        out = unique([(1,a),(1,a),(2,a),(2,2*a),(3,0*a)],counts)
        self.assertEqual(list(out),[1])
        self.assertEqual(counts,dict(duplicates=1,conflicts=1))

    def test_identity(self):
        torch.set_num_threads(1)
        for classes in (2,5):
            net = Detail(classes)
            x,z = torch.rand(2,32,32),torch.randn(2,classes,32,32)
            self.assertTrue(torch.equal(net(x,z),z))
            loss(net,[[(x,z,torch.randint(classes,x.shape))]]).backward()
            self.assertGreater(float(net.finish[1].weight.grad.norm()),0)
