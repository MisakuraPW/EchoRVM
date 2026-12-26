import unittest
import torch
from torch.utils.checkpoint import checkpoint

from models.regional_write import Weighted,Regional
from models.forward_temporal_mae import ForwardTemporalMAE
from models.local_association import tail_options


class WriteTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_stats(self):
        writer = Weighted()
        phi,z = writer.features(torch.randn(3,1568,384))
        mask = (torch.arange(8)[None]<torch.tensor([8,3,0])[:,None])
        valid = mask.repeat_interleave(196,1)
        field = torch.zeros(3,4,96)
        state = writer.write(None,(phi,z),field,valid)
        torch.testing.assert_close(state,Regional().write(None,(phi,z),field,valid))
        torch.nn.init.normal_(writer.gate[-1].weight)
        w = writer.weights(writer.inputs(field,phi,z),mask[:,None])
        self.assertTrue((w>=0).all())
        self.assertEqual(w[1,:,3:].count_nonzero(),0)
        after = writer.write(None,(phi,z),field,valid).reshape_as(field)
        for i,n in enumerate([8,3,0]):
            for j in range(4):
                a = phi[i,:n]
                k = a.T*w[i,j,:n]
                torch.testing.assert_close(after[i,j,:6],(k@a).flatten()[writer.triangle])
                torch.testing.assert_close(after[i,j,6:],(k@z[i,j,:n]).flatten())
                self.assertAlmostEqual(float(after[i,j,0].detach()),n,places=5)

    def test_auxiliary_only_gate(self):
        m = Weighted()
        source = torch.randn(2,1568,384,requires_grad=True)
        future = torch.randn_like(source,requires_grad=True)
        valid = torch.ones(2,1568,dtype=torch.bool)
        def step(x,state,valid):
            return m.write(None,m.features(x),state,valid).reshape(-1,4,96)
        with m.capture() as rows:
            h = checkpoint(step,source,source.new_zeros(2,4,96),valid,use_reentrant=False)
            saved = h.detach().clone()
            k = checkpoint(step,future[:1],h[:1],valid[:1],use_reentrant=False)
        vals,c = m.scores(rows)
        torch.testing.assert_close(vals[:,1],vals[:,2])
        self.assertEqual(c.tolist(),[1,0])
        vals[:,0].mean().backward()
        self.assertGreater(m.gate[-1].weight.grad.norm(),0)
        for p in (m.value.weight,m.coord.weight,source,future):
            self.assertIsNone(p.grad)
        k.square().mean().backward()
        self.assertEqual(len(rows),2)
        self.assertGreater(source.grad.norm(),0)
        self.assertEqual(source.grad[1].count_nonzero(),0)
        torch.testing.assert_close(h,saved)

    def test_stream(self):
        net = ForwardTemporalMAE(forward_variant='mid_read',patch_size=8,in_chans=3,depth=7).eval()
        net.enable_dynamics('weighted')
        m = net.motion_writer
        net.requires_grad_(False)
        m.gate.requires_grad_(True)
        torch.nn.init.normal_(m.gate[-1].weight)
        torch.nn.init.normal_(m.output.weight,std=.1)
        a,b = torch.rand(2,2,16,3,112,112)
        h = net.stream_clip(a)['final_state']
        out = net.stream_clip(b,h,**tail_options(net,[1,7],'cpu'))
        torch.testing.assert_close(out['final_state'][:,1,0],torch.tensor([8.,11.]))
        self.assertEqual(out['final_state'].shape,(2,2,384))
        g, = torch.autograd.grad(out['features'][0,0,0,0],m.gate[-1].weight)
        self.assertGreater(g.norm(),0)
        self.assertTrue(torch.isfinite(g).all())
        single = net.stream_clip(b[:1],h[:1],**tail_options(net,[1],'cpu'))
        torch.testing.assert_close(single['features'],out['features'][:1],rtol=1e-4,atol=1e-4)
