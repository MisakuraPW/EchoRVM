import unittest
from unittest.mock import patch
import torch
from torch import nn

from tools import run_ar_jo2 as jo2


class JO2Tests(unittest.TestCase):
    def test_pair(self):
        self.assertEqual(jo2.neighbors(1,2),(1,2))
        self.assertEqual(jo2.neighbors(4,15),(3,4))
        self.assertEqual(jo2.neighbors(5,6),(5,6))
        self.assertEqual(jo2.neighbors(5,5),(4,5))
        self.assertIsNone(jo2.neighbors(1,1))
        with self.assertRaises(ValueError):
            jo2.neighbors(3,2)

    def test_parameters_only(self):
        net = nn.Linear(3,2)
        net.bias.requires_grad_(False)
        net.register_buffer('b',torch.ones(2))
        a = {k:v.clone() for k,v in net.state_dict().items()}
        b = {k:v.clone() for k,v in a.items()}
        a['weight'].fill_(1.)
        b['weight'].fill_(3.)
        out,n = jo2.combine(net,a,b)
        self.assertEqual(n,6)
        self.assertTrue(out['weight'].eq(2).all())
        self.assertTrue(a['weight'].eq(1).all())
        for k in ('b','bias'):
            with self.assertRaises(ValueError):
                jo2.combine(net,a,{**b,k:b[k]+1})
        b['weight'][1,1] = float('inf')
        with self.assertRaises(ValueError):
            jo2.combine(net,a,b)

    def test_preflight(self):
        with patch.object(jo2,'sources',side_effect=AssertionError('plan accessed outcomes')), \
                patch('sys.argv',['run_ar_jo2','plan','--tag','ar_test']):
            jo2.main()
        self.assertEqual(jo2.labels({'JO':1,'JS1':2,'JO_s7_minus_s0':3}),
                         {'JO2':1,'JO':2,'JO2_s7_minus_s0':3})
