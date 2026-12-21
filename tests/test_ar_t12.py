from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch

from research_pipeline import ar_t12 as t
from tools import run_ar_t12 as run


class FirstStageTest(unittest.TestCase):
    def setUp(self):
        mask = torch.zeros(16,16,dtype=torch.long)
        mask[7,7] = 1
        self.sample = dict(patient='anon',key=('anon',1,11),video=mask.repeat(11,3,1,1).float(),
                           labels=[dict(target_index=10,mask=mask,left_padding_frames=5,view='seg')])

    def test_seed_local_reproducible(self):
        before = np.random.get_state()
        first = [t.offset(42,'c',i) for i in range(2048)]
        self.assertEqual(first,[t.offset(42,'c',i) for i in range(2048)])
        self.assertNotEqual(first,[t.grid.offset(42,'c',i) for i in range(2048)])
        self.assertEqual(len({(y%8,x%8) for y,x in first}),64)
        np.testing.assert_equal(before,np.random.get_state())

    def test_window(self):
        traces = [dict(frame=f) for f in (0,11,12)]
        raw = self.sample['video'].clone()
        with patch.object(t,'offset',return_value=(2,-3)),patch.object(t,'_trace_mask') as raster:
            a,b = (t.augment(self.sample,traces,None,42,2) for _ in range(2))
        raster.assert_not_called()
        self.assertEqual(t.joint.canonical_key(a),('anon',1,11,5))
        self.assertTrue(torch.equal(a['video'],b['video']))
        self.assertTrue(torch.equal(self.sample['video'],raw))
        self.assertEqual(a['labels'][0]['target_index'],10)
        self.assertTrue(torch.equal(a['labels'][0]['mask'],a['video'][0,0]))
        self.assertEqual(a['video'][:,:,9,4].sum(),33)

    def test_guard_before_filter(self):
        extra = np.zeros((16,16),np.uint8)
        extra[-1,-1] = 1
        with patch.object(t,'offset',return_value=(1,1)),patch.object(t,'_trace_mask',return_value=extra):
            out = t.augment(self.sample,[dict(frame=2)],None,42,1)
        self.assertTrue(out['fallback'])
        self.assertEqual(out['protected'],2)
        self.assertEqual(len(out['labels']),1)
        self.assertTrue(torch.equal(out['video'],self.sample['video']))
        self.assertEqual(out['labels'][0]['mask'][7,7],1)

    def test_guard_no_seg_draw(self):
        extra = np.ones((16,16),np.uint8)
        row = dict(self.sample,labels=[dict(view='ef_single',target=41.)],
                   key=('anon',0,16),video=torch.ones(16,3,16,16))
        with patch.object(t,'offset',return_value=(-1,0)),patch.object(t,'_trace_mask',return_value=extra):
            out = t.augment(row,[dict(frame=3)],None,42,1)
        self.assertTrue(out['fallback'])
        self.assertEqual(out['labels'],row['labels'])

    def test_draws_and_selection(self):
        self.assertEqual(t.unique_draws(0,8108,7427,0),7427)
        self.assertEqual(t.unique_draws(0,8108,14920,1),8108)
        self.assertLess(t.unique_draws(1,8108,14920,1),8108)
        with self.assertRaisesRegex(ValueError,'order'):
            t.verify_c([dict(epoch='1')]*8,[dict(epoch='2')]*16)
        with patch.object(t,'verify_done',return_value=False),self.assertRaisesRegex(ValueError,'seal'):
            t.build_jo({},dict(parent_result='missing'),'missing','cpu')

    def test_isolation(self):
        self.assertEqual(run.ref.names(dict(JR=1,JAlign=2),'T12'),dict(T6=1,T12=2))
        self.assertTrue({'C.csv','C.json','ShiftJO.json','C.png','test.json'}<=set(run.FORMAL))
        self.assertNotIn('test.json',run.COMMON)
        with self.assertRaisesRegex(ValueError,'lock'):
            run.ref.evaluate({},None,None,Path('unused'),'test',False,arm='T12')
