import copy
import unittest

import torch
from research_pipeline.ar_roll_ssl import draw,objective
from models.forward_temporal_mae import ForwardTemporalMAE


class RollingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(1)
        self.model = ForwardTemporalMAE(img_size=16,patch_size=8,local_frames=16,clip_count=4,
                    embed_dim=24,depth=2,num_heads=4,decoder_embed_dim=24,decoder_depth=1,
                    decoder_num_heads=4,in_chans=3,tubelet_size=2,mask_ratio=.5,core_depth=1,
                    memory_mode='global',frame_readout='repeat',reconstruction_recent_frames=64,
                    norm_pix_loss=True,research_mask='tube',forward_variant='mid_read',read_after_block=1)

    def sample(self,n):
        case = dict(frames=n,patient=str(n))
        size,a,b,real = draw(case,400)
        self.assertTrue(0<=a<=n-size and 0<=b<=n-size)
        self.assertEqual(real,n>=128)
        self.assertEqual((size,a,b,real),draw(case,400))
        return dict(record_index=n,starts=(a,b),continuous=real,video=torch.rand(2*size,3,16,16))

    def test_boundary_and_patient_weights(self):
        samples = [self.sample(n) for n in (16,32,63,96,127,128,195)]
        results = [objective(self.model,samples,42,k) for k in (False,True)]
        torch.testing.assert_close(results[0][:5],results[1][:5],rtol=1.e-5,atol=1.e-6)
        for k in (False,True):
            separate = torch.cat([objective(self.model,[s],42,k) for s in samples])
            torch.testing.assert_close(results[k],separate,rtol=1.e-5,atol=1.e-6)
        for n in (127,128):
            sample = self.sample(n)
            traces = []
            for carry in (False,True):
                trace = []
                objective(self.model,[sample],42,carry,trace)
                self.assertEqual(len(trace),8)
                errors,states,masks = zip(*trace)
                self.assertTrue(all(torch.equal(masks[i],masks[4*(i//4)]) for i in range(8)))
                g = torch.autograd.grad(sum(errors[4:]),states[3],allow_unused=True)[0]
                if carry and n==128:
                    self.assertTrue(g.isfinite().all() and g.norm()>0)
                else:
                    self.assertIsNone(g)
                traces.append(trace)
            for i in range(8):
                self.assertTrue(torch.equal(traces[0][i][2],traces[1][i][2]))
                if i<4 or n==127:
                    self.assertTrue(torch.equal(traces[0][i][0],traces[1][i][0]))
            if n==128:
                bad = dict(sample,starts=(0,63))
                with self.assertRaises(ValueError):
                    objective(self.model,[bad],42,True)

    def test_resume(self):
        model = self.model
        optimizer = torch.optim.AdamW(model.parameters(),lr=2e-5)
        sample = self.sample(128)
        def update(m,opt,seed):
            opt.zero_grad()
            objective(m,[sample],seed,True).mean().backward()
            opt.step()
        update(model,optimizer,42)
        resumed = copy.deepcopy(model)
        opt = torch.optim.AdamW(resumed.parameters())
        opt.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        update(model,optimizer,43)
        update(resumed,opt,43)
        for k,v in model.state_dict().items():
            self.assertTrue(torch.equal(v,resumed.state_dict()[k]))
