import unittest

from tools.run_ar_jod import accept, choose, identical, relabel


class JODTests(unittest.TestCase):
    def test_cache_device(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        import torch
        from tools.run_ar_jod import cache_views
        class Data(list):
            records = ['case']
        net = torch.nn.Module()
        net.backbone = torch.nn.Linear(1,1)
        sample = dict(video=torch.zeros(16,1),mask=torch.zeros(2,112,112),pad=0)
        with patch('torch.utils.data.DataLoader',return_value=[[sample]]), patch(
                'research_pipeline.ar_jd.TokenReader.forward',return_value=torch.zeros(1,2,196,384)):
            (tokens,_),info = cache_views(net,[Data([sample])],'VAL')
        self.assertEqual(tokens.shape,(1,1,2,196,384))
        self.assertEqual(info['device'],'cpu')

    def test_val_only_gate(self):
        anchor = dict(instant=3.77)
        js1 = dict(instant=3.76,joint_score=2.04)
        def pick(a,b):
            return choose(dict(JO=a,JO2=b),anchor,js1)
        first = dict(M=3.8,J=1.7,shared_ms=73,two_ms=135)
        self.assertEqual(pick(first,first),'JO')
        self.assertEqual(pick(first,dict(first,J=1.5)),'JO2')
        self.assertEqual(pick(first,dict(first,J=1.5,M=3.83)),'JO')
        self.assertEqual(pick(first,dict(first,J=1.5,shared_ms=135)),'JO')
        self.assertIsNone(pick(dict(first,J=2.05),dict(first,M=4.)))
        self.assertIsNone(pick(dict(first,M=4.),dict(first,shared_ms=160)))
        self.assertEqual(pick(dict(first,J=2.05,M=3.74),dict(first,M=4.)),'JO')

    def test_full_trajectory(self):
        a = dict(patient='case',view='ef',target=54.,readings=[51.,52.,54.,55.,54.,57.])
        b = dict(patient='other',view='ef',target=43.,readings=[44.])
        self.assertEqual(identical([a,b],[b,a])['readings'],7)
        with self.assertRaises(ValueError):
            identical([a,b],[dict(a,readings=a['readings'][:-1]+[56.]),b])
        with self.assertRaises(ValueError):
            identical([a,b],[a])

    def test_promote(self):
        times = dict(shared=dict(all_ms=[75]),two=dict(all_ms=[125]))
        self.assertTrue(accept(1.,.926,.925,times))
        self.assertFalse(accept(1.01,.926,.925,times))
        self.assertFalse(accept(.9,.925,.925,times))
        self.assertFalse(accept(.9,.926,.925,dict(shared=times['two'],two=times['two'])))
        result = relabel({'JO_s7_minus_s0':{'JO':1,'JS1':0}},'JOD','parent')
        self.assertEqual(result,{'JOD_s7_minus_s0':{'JOD':1,'parent':0}})
