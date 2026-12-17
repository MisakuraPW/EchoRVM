import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from research_pipeline import ar_jo as jo
from tools.run_ar_jo import perturbation
from tools import run_ar_jo as runner


class TestJO(unittest.TestCase):
    def test_persistence_only(self):
        import copy
        original = dict(training=dict(epochs=16, save_epochs=[], patience=5),
                        runtime={}, data={}, run={}, stages=[dict(id='JS1')])
        with patch.object(runner.parent,'plan',side_effect=lambda *a:(copy.deepcopy(original),())), \
             patch.object(runner,'read',return_value={'config':original}), \
             patch.object(runner,'validate',side_effect=lambda cfg:cfg):
            formal,_ = runner.plan('jo',False)
            smoke,_ = runner.plan('jo',True)
            self.assertEqual(formal['training'],dict(original['training'],save_epochs=list(range(1,17))))
            self.assertEqual(smoke['training'],original['training'])
            changed = copy.deepcopy(original)
            changed['training']['patience'] = 4
            with patch.object(runner,'read',return_value={'config':changed}):
                with self.assertRaises(ValueError):
                    runner.plan('jo',False)

    def test_bounds_and_counts(self):
        for n,ts,ef in [(128,(26,127),True),(78,(),True),(85,(7,84),True),
                        (191,(23,184),True),(11,(5,9),False),(32,(0,26),False)]:
            a = [jo.shifted('person',n,ts,ef,e) for e in range(6)]
            self.assertEqual(a,[jo.shifted('person',n,ts,ef,e) for e in range(6)])
            self.assertEqual(sum(s>0 for s in a),0 if n in (128,32) else 3)
            for s in a:
                self.assertLessEqual(s,15)
                t,real,pad = jo.span(n,ts,ef,s,True)
                self.assertEqual(tuple(i+s for i in t),ts)
                self.assertEqual(jo.count(n,ef),jo.count(real,ef))
                self.assertEqual((real+pad)%16,0)
                self.assertTrue(not pad or real+s==n)
        with self.assertRaises(ValueError):
            jo.span(128,(),True,1,True)

    def test_true_source(self):
        path = Path(__file__)
        c = dict(path=str(path),source_bytes=path.stat().st_size,source_mtime_ns=path.stat().st_mtime_ns,
                 patient='sample',frames=139,fps=50,traces=[dict(frame=138),dict(frame=41)])
        data = SimpleNamespace(cases=[c],epoch=SimpleNamespace(value=9),seed=42,aug=None)
        raw = np.broadcast_to(np.arange(139)[:,None,None,None],(139,112,112,3))
        def prepare(video,masks,aug,seed):
            return torch.from_numpy(video),torch.from_numpy(masks)
        with patch.object(jo,'read_echo_input',return_value=raw),patch.object(jo,'_prepare_video',prepare),\
             patch.object(jo,'_trace_mask',side_effect=lambda t:np.full((112,112),t['frame'])):
            x = jo.sample(data,0,7,True,(41,138),50.)
            self.assertEqual(x['targets'],(34,131))
            self.assertEqual(x['video'][127,0,0,0],134)
            self.assertEqual(x['video'][-1,0,0,0],138)
            self.assertEqual(x['mask'][:,0,0].tolist(),[41,138])
            self.assertEqual(x['pad'],12)
            self.assertEqual(x['frame_indices'].tolist(),list(range(7,139))+[138]*12)

    def test_common_cohorts(self):
        data = SimpleNamespace(train=False,labels=[55,35,60,None],
                records=[('a',(9,71),135,9),('b',(0,52),136,8),('c',(7,51),134,10),('d',(0,6),12,4)])
        self.assertEqual(jo.OffsetSeven(data).index,[(0,(9,71),55),(1,(),35),(2,(7,51),None)])
        def rows(s):
            return [dict(view='ef',patient='a',readings=[55+s]*5,target=55)]+[
                dict(view='seg',patient='a',source_frame=t-s,target_pixels=50,predicted_pixels=52+s,
                     dice=.90+.01*s) for t in (9,71)]
        _,e,d = perturbation(rows(0),rows(7))
        self.assertEqual(float(e['output_change'][0]),7)
        self.assertAlmostEqual(float(d['abs_dice_change'][0]),.07)
        self.assertAlmostEqual(float(d['area_error_change'][0]),7)
