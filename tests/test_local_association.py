import unittest
from copy import deepcopy
import torch
from models.local_association import center, update, tail_options
from models.forward_temporal_mae import ForwardTemporalMAE
from research_pipeline.ar_joint_stream import forward
from research_pipeline.ar_joint import Joint
from models.ef_readout import TemporalEFReadout
from tests.test_c5 import Decoder


class TestAssociation(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.opts = dict(img_size=16, patch_size=8, local_frames=16, clip_count=4,
            embed_dim=64, depth=7, num_heads=4, decoder_embed_dim=24, decoder_depth=1,
            decoder_num_heads=4, in_chans=3, tubelet_size=2, mask_ratio=.5, core_depth=1,
            memory_mode='global', frame_readout='repeat', reconstruction_recent_frames=64,
            norm_pix_loss=True, research_mask='tube', forward_variant='mid_read', read_after_block=6)

    def test_delta(self):
        valid = torch.arange(13)[None,:]<torch.tensor([[13],[7],[0]])
        k,v = [center(torch.randn(3,6,13,8),valid) for _ in range(2)]
        m = torch.randn(3,6,8,8)
        perm = torch.randperm(13)
        y = update(m,k,v,valid)
        torch.testing.assert_close(update(m,k[:,:,perm],v[:,:,perm],valid[:,perm]),y)
        torch.testing.assert_close(y[2],m[2])
        torch.testing.assert_close(y[1],.95*m[1]+k[1,:,:7].transpose(-1,-2)@(
            v[1,:,:7]-k[1,:,:7]@m[1])/7)
        const = center(torch.ones_like(k),valid)
        torch.testing.assert_close(update(m*0,const,v,valid),m*0)

    def test_stream(self):
        base = ForwardTemporalMAE(**self.opts).eval()
        net = deepcopy(base)
        net.enable_dynamics('assoc')
        video = torch.rand(2,64,3,16,16,requires_grad=True)
        x = base._unroll(video,return_local=True)
        z = net._unroll(video,return_local=True)
        torch.testing.assert_close(x['features'],z['features'],atol=0,rtol=0)
        z['features'][:,-1].sum().backward()
        self.assertIsNotNone(net.motion_writer.output.weight.grad)
        torch.nn.init.normal_(net.motion_writer.output.weight,std=.1)
        new = ForwardTemporalMAE(**self.opts,dynamics='assoc').eval()
        new.load_state_dict(net.state_dict(),strict=True)
        full = new._unroll(video,return_local=True)
        state = None
        for i,clip in enumerate(video.split(16,1)):
            out = new.stream_clip(clip,state)
            state = out['final_state']
            torch.testing.assert_close(out['features'],full['features'][:,i*8:i*8+8])
        self.assertEqual(state.shape,(2,2,64))
        y = out['features'][0,0,0,0]
        grads = torch.autograd.grad(y,[video,*new.motion_writer.parameters()])
        self.assertTrue(all(torch.isfinite(g).all() and g.norm()>0 for g in grads))
        self.assertGreater(grads[0][0,:16].norm(),0)
        self.assertFalse(grads[0][1].any())

    def test_mixed_tails(self):
        net = ForwardTemporalMAE(**self.opts,dynamics='assoc').eval()
        torch.nn.init.normal_(net.motion_writer.output.weight,std=.1)
        model = Joint(net,TemporalEFReadout(64),Decoder(64,2))
        samples = [dict(video=torch.randn(n,3,16,16),targets=[0,n-15],nframes=n-15,ef=ef)
                   for n,ef in [(32,None),(80,45.)]]
        pred, masks = forward(model,samples,recompute=True)
        self.assertIsNone(pred[0])
        self.assertEqual(len(pred[1]),1)
        separate = [forward(model,[s])[1] for s in samples]
        torch.testing.assert_close(torch.cat(separate),masks,atol=1e-5,rtol=1e-5)
        pred[1].sum().backward()
        self.assertGreater(net.motion_writer.value.weight.grad.norm(),0)
        x = samples[0]['video'][None]
        state = net.stream_clip(x[:,:16])['final_state']
        tail = net.stream_clip(x[:,16:],state,**tail_options(net,[1],'cpu'))
        torch.testing.assert_close(tail['final_state'][:,1],state[:,1])
