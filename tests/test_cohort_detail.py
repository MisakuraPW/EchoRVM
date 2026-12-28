import collections
import unittest
import numpy as np
import torch
from tools.cohort_detail import Detail,align,loss,unique,score,complete


class DetailTest(unittest.TestCase):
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
