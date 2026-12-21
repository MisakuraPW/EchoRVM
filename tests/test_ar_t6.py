import copy
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from research_pipeline import ar_t6 as t
from tools import run_ar_t6 as run
from tests.test_ar_jm import Backbone


class SpatialTests(unittest.TestCase):
    def test_local_repeatable_rng(self):
        self.assertEqual([t.residue(i,False) for i in range(8)], [0,1,2,3,-4,-3,-2,-1])
        a = np.random.get_state()
        offsets = [t.offset(42,'case',i) for i in range(2048)]
        self.assertEqual(offsets,[t.offset(42,'case',i) for i in range(2048)])
        self.assertEqual(len({(y%8,x%8) for y,x in offsets}),64)
        self.assertEqual(set(y for y,x in offsets),set(range(-4,5)))
        self.assertNotEqual(offsets,[t.offset(42,'another',i) for i in range(2048)])
        np.testing.assert_equal(np.random.get_state(),a)

    def test_pair_and_all_frames(self):
        mask = torch.zeros(2,16,16,dtype=torch.long)
        mask[0,5,9] = 1
        mask[1,11,8] = 1
        row = dict(mask=mask,video=mask[:,None].repeat(8,3,1,1).float(),targets=(2,13),ef=42.)
        for dy,dx in ((0,0),(3,-4),(-4,1),(0,-2),(1,4)):
            res = t.augment(row,(dy,dx))
            self.assertFalse(res['fallback'])
            self.assertEqual(res['targets'],row['targets'])
            self.assertEqual(res['ef'],42.)
            for j in range(16):
                self.assertTrue(torch.equal(res['video'][j,2],res['mask'][j%2]))
            self.assertEqual(res['mask'][0,5+dy,9+dx],1)
            self.assertEqual(res['mask'][1,11+dy,8+dx],1)
        mask[0,0,0]=1
        changed = t.augment(row,(-1,0))
        self.assertTrue(changed['fallback'])
        self.assertIs(changed['video'],row['video'])
        self.assertIs(changed['mask'],mask)
        raw = torch.ones(16,3,16,16)
        no_seg = t.augment(dict(row,mask=None,video=raw),(2,-3))
        self.assertFalse(no_seg['video'][...,:2,:].any())
        self.assertFalse(no_seg['video'][...,-3:].any())
        self.assertEqual(no_seg['video'].sum(),16*3*14*13)

    def test_exposure_guard(self):
        item = dict.fromkeys(('epoch','order_sha256','origin_sha256','window_sequence_sha256','traces',
                            'ef_reports','visited_windows','observed_frames','successful_updates'),'a')
        row = dict(item, spatial_hist_yx=','.join(map(str,[94]+[117]*63)), spatial_fallback='2',
                   spatial_applied=str(7465-94))
        t.verify_exposure([row]*8,[item]*8)
        with self.assertRaises(ValueError):
            t.verify_exposure([dict(row,order_sha256='bad')]*8,[item]*8)

    def test_selection_and_isolation(self):
        group = dict(M=dict(JR=3.65,JAlign=3.61))
        score = dict(first=dict(mae=3.7),last_real=dict(mae=3.6),instant=dict(mae=3.66))
        dice = dict(dice_mean=.925,dice_global_mean=.93)
        ref = dict(full_video=dict(all=dict(JR=score,JAlign=score)),
                   prefix_cohorts={'128':dict.fromkeys(('all','under50','50plus'),group)},
                   metrics=dict(JR=dice,JAlign=dice),phase_pp=dict.fromkeys(('ED','ES'),dict(JR=92.,JAlign=92.)))
        out = run.rename(ref)
        self.assertTrue(t.decision(out)['candidate'])
        out['prefix_cohorts']['128']['under50']['M']['T6']=3.8
        self.assertFalse(t.decision(out)['candidate'])
        out = run.rename(copy.deepcopy(ref))
        out['prefix_cohorts']['128']['all']['M']['T6']=3.65
        out['metrics']['T6']['dice_mean']=.926
        self.assertTrue(t.decision(out)['seg'])
        self.assertFalse(t.decision(out)['ef'])
        with tempfile.TemporaryDirectory() as tmp, patch.object(run.report,'evaluate') as evaluate:
            for smoke in (False,True):
                with self.assertRaises(ValueError):
                    run.evaluate(None,None,None,Path(tmp),'test',smoke)
            evaluate.assert_not_called()

    def test_train_only(self):
        with self.assertRaises(ValueError):
            t.Shifted(type('Val',(),{'train':False})())

    def test_cache_aligns_with_original_paths(self):
        class Videos(list):
            records = ()

        class Grid(Backbone):
            def stream_clip(self, x, state):
                out = super().stream_clip(x,state)
                out['features'] = out['features'].expand(-1,-1,196,-1)
                return out

        model = SimpleNamespace(backbone=Grid())
        ds = Videos()
        for n in (65,17,97):
            video = torch.rand(n,3,112,112)
            pad = -n%16
            ds.append(dict(patient=str(n),mask=torch.ones(2,112,112,dtype=torch.long),
                           video=torch.cat((video,video[-1:].expand(pad,-1,-1,-1))),
                           targets=(0,n-1),pad=pad,nframes=n))
        ef = [dict(patient=str(n),frames=n,ef=45.) for n in (97,65,80)]
        extra = torch.rand(80,3,112,112)
        with patch.object(run.je,'Prefix',return_value=[extra]):
            (tokens,_),gray,cache,info = run.collect(model,[ds],ef,128,'VAL',device='cpu',workers=0)
        self.assertEqual(info['ef_only'],1)
        self.assertEqual(cache['lengths'],[6,4,5])
        for i,x in enumerate((ds[2]['video'][:96],ds[0]['video'][:64],extra)):
            ref = run.je.encode(model,x[None])[0]
            torch.testing.assert_close(cache['tokens'][i,0,:len(ref)],ref)
        for i,s in enumerate(ds):
            torch.testing.assert_close(gray[i,0],s['video'][list(s['targets']),0])
            z = run.je.encode(model,s['video'][None])[0].flatten(0,1)
            torch.testing.assert_close(tokens[i,0,:,0],z[list(s['targets'])])
