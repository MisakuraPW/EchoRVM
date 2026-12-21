import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from models.forward_temporal_mae import ForwardTemporalMAE
from research_pipeline import ar_efov as fov
from research_pipeline.artifacts import digest
from research_pipeline.mae_execution import active_clip_loss
from utils.final_temporal_training import deterministic_masks


class FieldTests(unittest.TestCase):
    def test_only_train_and_disjoint_audit(self):
        records = [dict(patient=str(i), path='train/'+str(i),split='TRAIN') for i in range(704)]
        records += [dict(split='test'), dict(split='val')]
        cine = np.full((8,112,112),5,dtype=np.uint8)
        cine[:,:16] = 0
        cine[:,16:24,:96] = 0
        with patch.object(fov.np,'load',return_value=cine) as load:
            p,info = fov.template(records)
        self.assertEqual(len({call.args[0] for call in load.call_args_list}),704)
        self.assertEqual(p['blank'],list(range(40)))
        self.assertEqual(info['windows']['n'],192)
        self.assertAlmostEqual(info['segments']['E0'],40*19/196)
        self.assertEqual(info['segments']['EFOV'],0)

    def test_mapping(self):
        frame = np.zeros((1,112,112,3),dtype=np.uint8)
        frame[0,17,44,0] = 1
        self.assertEqual(np.flatnonzero(fov.tile(frame).max((0,2))).tolist(),[33])

    def test_same_permutation_and_loss(self):
        before = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,before)
        torch.set_num_threads(2)
        torch.manual_seed(42)
        m = ForwardTemporalMAE(img_size=112,patch_size=8,local_frames=16,clip_count=4,
                embed_dim=24,depth=2,num_heads=4,decoder_embed_dim=24,decoder_depth=1,decoder_num_heads=4,
                in_chans=3,tubelet_size=2,mask_ratio=.9,core_depth=1,memory_mode='global',
                frame_readout='repeat',reconstruction_recent_frames=64,norm_pix_loss=True,
                research_mask='tube',forward_variant='mid_read',read_after_block=1)
        normal = copy.deepcopy(m)
        p = dict(blank=list(range(0,160,4)))
        with self.assertRaises(ValueError):
            fov.attach(m,dict(p,sha256='broken'))
        fov.attach(m,dict(p,sha256=digest(p)))
        normal.load_state_dict(m.state_dict(),strict=True)
        self.assertFalse(hasattr(normal,'efov_blank'))
        video = torch.rand(2,32,3,112,112)
        batch = dict(video=video,record_index=torch.tensor([9,11]))
        mask = deterministic_masks(m,batch,42).view(2,2,8,196)
        for i,record in enumerate([9,11]):
            gen = torch.Generator().manual_seed(42+record*1009)
            original = torch.rand(196,generator=gen).argsort()
            sites = [int(j) for j in original if int(j) not in p['blank']][:19]
            expected = torch.ones(196,dtype=torch.bool)
            expected[sites] = False
            self.assertTrue(torch.equal(mask[i],expected.expand(2,8,-1)))
        default = deterministic_masks(normal,batch,42)
        self.assertFalse(torch.equal(default,mask.flatten(2)))
        full = m(video[:1],masks=mask[:1].flatten(2))
        stationary = normal(video[:1],masks=default[:1])
        self.assertTrue(torch.equal(full['target'],stationary['target']))
        short = m(video[1:,:16],masks=mask[1:,:1].flatten(2))
        fast = active_clip_loss(m,[dict(video=video[0],record_index=9),
                                   dict(video=video[1,:16],record_index=11)],42)
        torch.testing.assert_close(fast,(full['loss']+short['loss'])/2)
        fast.backward()
        self.assertGreater(m.feature_fusion.cross.proj.weight.grad.norm(),0)
        m.eval()
        normal.eval()
        with torch.no_grad():
            a,b = [net.stream_clip(video[:1,:16]) for net in (m,normal)]
            self.assertTrue(torch.equal(a['features'],b['features']))
            self.assertTrue(torch.equal(a['final_state'],b['final_state']))
