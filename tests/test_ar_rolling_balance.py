import unittest
from types import SimpleNamespace
from unittest.mock import patch

from research_pipeline.ar_rolling import Sequences
from research_pipeline.ar_rolling_balance import Balanced, probability, short_draw
from tools.run_ar_balance import gate


class BalanceTests(unittest.TestCase):
    def test_expected_weight_and_budget(self):
        counts = (59,111,291,533,6433)
        total,clips = 0,0
        for m,n in enumerate(counts,1):
            p = probability(m)
            w = p+(1-p)/m
            self.assertAlmostEqual(w,1 if m==1 else .5)
            total += w*n
            clips += (p*4+(1-p)*(m+3))*n
        self.assertAlmostEqual(total/sum(counts),.503972,places=5)
        self.assertEqual(round(clips),47404)

    @patch('tools.run_ar_rolling.frames',side_effect=lambda case,s,n,aug,seed:(s,n,seed))
    def test_replay(self,_):
        c = dict(patient='abc',frames=162,ef=44.)
        d = SimpleNamespace(cases={'abc':c},records=[c],epoch=SimpleNamespace(value=0),
                            aug_cfg=None,training=True,seed=42)
        wrapper = SimpleNamespace(dataset=d)
        base,new = Sequences(wrapper),Balanced(wrapper)
        seen = set()
        for epoch in range(32):
            d.epoch.value = epoch
            old = base[0]['video']
            s,n,aug = new[0]['video']
            seen.add(n)
            self.assertEqual((s,n,aug),new[0]['video'])
            self.assertEqual(aug,old[2])
            self.assertLessEqual(s+n,162)
            if not short_draw(42,'abc',epoch,162):
                self.assertEqual((s,n,aug),old)
        self.assertEqual(seen,{64,128})
        d.training = False
        for epoch in range(32):
            d.epoch.value = epoch
            self.assertEqual(new[0]['video'][:2],(0,128))

    def test_predeclared_gate(self):
        def branch(cold,w64,updates):
            def arm(first,value):
                return {'128':{'continuous':dict(mae_by_read=[first],mae_instant_2_5=value)}}
            return gate(dict(AR=arm(3.91,4.055),B1=arm(cold,updates),
                             standard={'single':{'B1':{'mae_pp':w64}}}))['choice']
        self.assertEqual(branch(4.,3.90,4.0),'B2')
        self.assertEqual(branch(3.9,4.,4.0),'B2')
        self.assertEqual(branch(3.93,3.94,4.0),'B2Q')
        self.assertIsNone(branch(4.,4.,4.06))


if __name__=='__main__':
    unittest.main()
