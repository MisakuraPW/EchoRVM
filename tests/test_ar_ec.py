import copy
import functools
import unittest

import torch
from models.forward_temporal_mae import ForwardTemporalMAE
from research_pipeline.mae_execution import active_clip_loss,local_objective
from research_pipeline.ssl_data import train_subset
from utils.final_temporal_training import deterministic_masks


class DecoderAccess(unittest.TestCase):
    def test_inventory(self):
        subset = train_subset(dict(videos=[dict(split=s) for s in ('test','train','val')],
                                   counts={'eligible_by_official_split':{'train':1}},manifest_sha256='original'))
        self.assertEqual(subset['videos'],[dict(split='train')])

    def test_normal_indexed_compiled(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = ForwardTemporalMAE(img_size=16,patch_size=8,local_frames=4,clip_count=4,
                    embed_dim=24,depth=2,num_heads=4,decoder_embed_dim=24,decoder_depth=1,
                    decoder_num_heads=4,in_chans=3,tubelet_size=2,mask_ratio=.5,core_depth=1,
                    memory_mode='global',frame_readout='repeat',reconstruction_recent_frames=16,
                    norm_pix_loss=True,research_mask='tube',forward_variant='mid_read',read_after_block=1)
        video = torch.rand(1,16,3,16,16)
        samples = [dict(video=video[0],record_index=4)]
        masks = deterministic_masks(model,dict(video=video,record_index=torch.tensor([4])),42)
        original = model(video,masks=masks)['loss']
        for ec in (False,True):
            m = copy.deepcopy(model)
            m.zero_decoder_history = ec
            seen = []
            hook = m.memory_fusion.register_forward_pre_hook(lambda _,args:seen.append(args[1].detach()))
            normal = m(video,masks=masks)['loss']
            hook.remove()
            self.assertEqual(len(seen),3)
            self.assertEqual(all(not v.any() for v in seen),ec)
            if not ec:
                torch.testing.assert_close(normal,original,rtol=0,atol=0)
            fast = active_clip_loss(m,samples,42)
            torch.testing.assert_close(fast,normal)
            fast.backward()
            for layer in (m.memory,m.feature_fusion,m.memory_fusion,m.memory_to_decoder):
                grads = [p.grad for p in layer.parameters() if p.grad is not None]
                self.assertTrue(grads and all(g.isfinite().all() for g in grads))
                self.assertEqual(any(g.any() for g in grads),layer is not m.memory_to_decoder or not ec)
            if hasattr(torch,'compile'):
                m._pipeline_compiled_clip = torch.compile(functools.partial(local_objective,m),
                                                         fullgraph=True,backend='eager')
                torch.testing.assert_close(active_clip_loss(m,samples,42),normal)
