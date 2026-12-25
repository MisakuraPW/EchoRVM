import unittest
import torch
from torch import nn
from models.anatomy_reader import geometry, attach, coverage_loss
from models.forward_temporal_mae import ForwardTemporalMAE
from models.ef_readout import TemporalEFReadout
from research_pipeline.ar_joint import Joint
from research_pipeline import ar_joint_stream as js


class Decoder(nn.Linear):
    def forward(self, z, grid):
        return super().forward(z).reshape(-1,2,2,2).permute(0,3,1,2).repeat_interleave(
            8,2).repeat_interleave(8,3)


class TestAnatomy(unittest.TestCase):
    def test_coordinates(self):
        q = torch.zeros(2,8,14,14)
        q[:,:,3:7,2:5] = 1
        torch.testing.assert_close(geometry(q),geometry(q.roll(2,-1)))
        self.assertTrue(torch.isfinite(geometry(q*0)).all())
        self.assertFalse(torch.allclose(geometry(q),geometry(q.transpose(-2,-1))))
        self.assertTrue(torch.equal(geometry(q)[:,:2],geometry(q[:,:2])))

    def test_shared(self):
        torch.set_num_threads(1)
        opts = dict(img_size=16, patch_size=8, local_frames=16, clip_count=4,
            embed_dim=64, depth=7, num_heads=4, decoder_embed_dim=24, decoder_depth=1,
            decoder_num_heads=4, in_chans=3, tubelet_size=2, mask_ratio=.5, core_depth=1,
            memory_mode='global', frame_readout='repeat', reconstruction_recent_frames=64,
            norm_pix_loss=True, research_mask='tube', forward_variant='mid_read', read_after_block=6)
        base = ForwardTemporalMAE(**opts).eval()
        x = torch.randn(1,80,3,16,16)
        before = base._unroll(x,return_local=True)
        attach(base)
        after = base._unroll(x,return_local=True)
        for k in ('states','features','frame_outputs'):
            torch.testing.assert_close(after[k],before[k],atol=0,rtol=0)
        for layer in (base.anatomy.spatial,base.anatomy.temporal):
            nn.init.normal_(layer.weight,std=.1)
        net = Joint(ForwardTemporalMAE(**opts,anatomy=True),TemporalEFReadout(64),Decoder(64,2)).eval()
        net.backbone.load_state_dict(base.state_dict(),strict=True)
        samples = [dict(video=x[0,:64],ef=55.,targets=[],nframes=64),
                   dict(video=x[0],ef=52.,targets=[3,75],nframes=76,mask=torch.rand(2,16,16)>.5)]
        fields = []
        out = js.forward(net,samples,recompute=True,coverage=fields)
        self.assertEqual([len(a) for a in out[0]],[1,1])
        torch.testing.assert_close(out[0][0],out[0][1])
        full = base._unroll(x,return_local=True)
        torch.testing.assert_close(torch.stack(fields),full['occupancy'][0,[1,37]])
        for loss in (*js.parts(samples,*out),coverage_loss(torch.stack(fields),samples[1]['mask'])):
            g, = torch.autograd.grad(loss,net.backbone.anatomy.local.weight,retain_graph=True)
            self.assertTrue(torch.isfinite(g).all() and g.norm()>0)
