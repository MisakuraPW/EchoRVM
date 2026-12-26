import unittest
import torch

from models.regional_motion import Regional,quadrants,broadcast
from models.local_association import tail_options
from models.forward_temporal_mae import ForwardTemporalMAE


class RegionalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_statistics(self):
        writer = Regional()
        values = torch.randn(2,8,4,384)
        torch.testing.assert_close(quadrants(broadcast(values)),values)
        phi,z = writer.features(broadcast(values))
        ok = torch.arange(8)[None,:]<torch.tensor([8,3])[:,None]
        valid = ok[:,:,None].expand(-1,-1,196).flatten(1)
        state = torch.zeros(2,4,96)
        zero,_ = writer.query(state,phi,z)
        self.assertEqual(zero.count_nonzero(),0)
        state = writer.write(None,(phi,z),state,valid).reshape(2,4,96)
        self.assertEqual(state[:,0,0].tolist(),[8,3])
        delta,h = writer.query(state,phi,z)
        for i,n in enumerate([8,3]):
            p = phi[i,:n].double()
            inv = torch.linalg.inv(p.T@p+.1*torch.eye(3,dtype=torch.double))
            fitted = phi[i].double()@inv@p.T@z[i,:,:n].double()
            lev = ((phi[i].double()@inv)*phi[i].double()).sum(1)[:,None]
            torch.testing.assert_close(delta[i],((fitted-z[i])/(1+lev)).float(),atol=2e-5,rtol=1e-4)
        self.assertTrue((h>=0).all())
        self.assertEqual(state[0].numel()*state.element_size(),1536)

    def test_read_then_write(self):
        net = ForwardTemporalMAE(forward_variant='mid_read',patch_size=8,in_chans=3,depth=7).eval()
        x = torch.rand(2,16,3,112,112)
        y = torch.rand_like(x)
        with torch.no_grad():
            ref = net.stream_clip(x)
            expected = net.stream_clip(y,ref['final_state'])
            net.enable_dynamics('regional')
            cold = net.stream_clip(x)
            torch.testing.assert_close(cold['features'],ref['features'],rtol=0,atol=0)
            step = net.stream_clip(y,cold['final_state'])
            torch.testing.assert_close(step['features'],expected['features'],rtol=0,atol=0)
            torch.nn.init.normal_(net.motion_writer.output.weight,std=.1)
            mixed = net.stream_clip(y,cold['final_state'],**tail_options(net,[1,7],'cpu'))
            self.assertEqual(mixed['final_state'][:,1,0].tolist(),[8,11])
            single = net.stream_clip(y[1:],cold['final_state'][1:],**tail_options(net,[7],'cpu'))
            torch.testing.assert_close(single['features'],mixed['features'][1:],rtol=1e-4,atol=1e-4)
        x.requires_grad_()
        past = net.stream_clip(x)['final_state']
        # Isolate the statistics path from the separate recurrent global reader.
        state = torch.cat((past[:,:1].detach(),past[:,1:]),1)
        out = net.stream_clip(y,state)['features'][0,0,0,0]
        grads = torch.autograd.grad(out,[x,*net.motion_writer.parameters()])
        self.assertTrue(all(torch.isfinite(g).all() and g.norm()>0 for g in grads))
        self.assertEqual(grads[0][1].count_nonzero(),0)
