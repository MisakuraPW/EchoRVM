import unittest
from copy import deepcopy
import torch
from models.forward_temporal_mae import ForwardTemporalMAE
from research_pipeline import ar_a01 as a
from research_pipeline.ar_rellag import attach


class TestFuture(unittest.TestCase):
    def test_prefix_and_gradient(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        net = ForwardTemporalMAE(img_size=112,patch_size=8,local_frames=16,clip_count=4,
            embed_dim=24,depth=9,num_heads=4,decoder_embed_dim=24,decoder_depth=1,
            decoder_num_heads=4,in_chans=3,tubelet_size=2,mask_ratio=.9,core_depth=1,
            memory_mode='global',frame_readout='repeat',reconstruction_recent_frames=64,
            norm_pix_loss=True,research_mask='tube',forward_variant='mid_read',read_after_block=6)
        teacher = deepcopy(net).eval().requires_grad_(False)
        attach(net,seam=True)
        data = [dict(video=torch.rand(n,1,112,112),record_index=i) for i,n in enumerate([64,32,64])]
        pixel,res = a.components(net,teacher,data,42,0)
        torch.testing.assert_close(pixel,a.active_clip_loss(net,data,42))
        self.assertEqual(len(res[0]),1)
        self.assertIsNone(a.components(net,teacher,data[1:],42,0)[1])
        x = data[0]['video'][None].expand(-1,-1,3,-1,-1)
        order = torch.rand(1,196,generator=torch.Generator().manual_seed(42)).argsort(1)
        for i,path in enumerate(a.PATHS):
            self.assertEqual(sum(path),32)
            masked = a.predict(net,x[:,:32],x[:,32:48],order,path,padding=99.)
            torch.testing.assert_close(masked,res[i],rtol=0,atol=0)
        changed = deepcopy(data)
        changed[0]['video'][48:] = 0
        _,again = a.components(net,teacher,changed,42,0)
        torch.testing.assert_close(res[:2],again[:2])
        self.assertGreater((res[2]-again[2]).norm(),0.)
        loss,_ = a.errors(res,.2,[0.]*24)
        loss.backward()
        for layer in (net.memory,net.feature_fusion,net.lag_predictor):
            self.assertTrue(any(p.grad is not None and p.grad.norm()>0 for p in layer.parameters()))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
