import copy
from pathlib import Path
import unittest

import torch

from tests.test_ar_jm import Backbone,Segment
from tools import run_ar_t10 as run


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_view_local(self):
        mask = torch.zeros(2,112,112)
        mask[:,55,60] = 1
        x = mask[0].expand(16,3,112,112)
        src = dict(mask=mask,video=x,patient='dummy',targets=(0,12),pad=3)
        with self.assertRaises(ValueError):
            run.translate(src,0)
        seen = set()
        for i in range(12):
            row = dict(src,patient=str(i))
            a,b = [run.translate(row,j) for j in (1,2)]
            seen.add((a['spatial'],b['spatial']))
            self.assertEqual(a['spatial'],run.translate(row,1)['spatial'])
            for v in (a,b):
                self.assertTrue(torch.equal(v['video'],v['mask'][0].expand_as(x)))
                self.assertEqual(v['targets'],row['targets'])
                self.assertFalse(v['fallback'])
        self.assertTrue(any(a!=b for a,b in seen))

    def test_packed_reads_match_separate_including_tail(self):
        torch.manual_seed(42)
        live = run.refit.live
        base = torch.nn.Module()
        base.backbone = Backbone()
        base.seg = Segment()
        base.ef = live.TemporalEFReadout(384)
        base.ef.full_mass = True
        base.refiner = live.Refiner()
        base.eval().requires_grad_(False)
        alt = copy.deepcopy(base)
        batch = []
        for n in (81,80,51):
            pad = -n%16
            x = torch.rand(n,3,112,112)
            mask = torch.zeros(2,112,112)
            mask[0,:20,:20] = 1
            mask[1,:30,:30] = 1
            batch.append(dict(patient=str(n),nframes=n,ef=51. if n>=64 else None,
                              targets=(2,n-1),video=torch.cat((x,x[-1:].expand(pad,-1,-1,-1))),
                              mask=mask,fps=50,pad=pad,sample_id=str(n)))
        a,b = run.paired(base,alt,batch)
        self.assertEqual(a,b)
        self.assertEqual(a,run.js.rows_for(batch,*live.packed(base,batch)))
        self.assertEqual(sum(len(r['readings']) for r in a if r['view']=='ef'),4)
        self.assertEqual(sum(r['view']=='seg' for r in a),6)
        alt.ef.regress[-1].bias.add_(1)
        with self.assertRaisesRegex(ValueError,'EF read'):
            run.paired(base,alt,batch)

    def test_gate_and_lock(self):
        stats = dict(all=dict(delta_pp=.03,global_delta_pp=-.02),ED=dict(delta_pp=.1),ES=dict(delta_pp=-.02))
        self.assertTrue(run.decision(stats,True)['candidate'])
        self.assertFalse(run.decision(stats,False)['candidate'])
        stats['ES']['delta_pp']=-.021
        self.assertFalse(run.decision(stats,True)['candidate'])
        self.assertEqual(run.names(dict(JR=1,JAlign=2)),dict(T6=1,T10=2))
        with self.assertRaisesRegex(ValueError,'lock'):
            run.evaluate(None,None,None,None,Path('unused'),'test',True,None)
