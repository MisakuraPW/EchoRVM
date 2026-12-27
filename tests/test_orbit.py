import unittest
import torch
from models.forward_temporal_mae import ForwardTemporalMAE
from research_pipeline.ar_orbit import target, auxiliary
from research_pipeline.mae_execution import active_clip_loss
from utils.final_temporal_training import deterministic_masks


class OrbitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        cls.net = ForwardTemporalMAE(forward_variant='mid_read',patch_size=8,frames=64,
                local_frames=16,in_chans=3,depth=12,orbit=True,decoder_depth=1,
                allow_variable_context=True,reconstruction_recent_frames=64).eval()
        cls.video = torch.rand(1,64,3,112,112)

    def test_target(self):
        x = self.video.clone().requires_grad_()
        y = target(x)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            torch.testing.assert_close(target(x),y,rtol=0,atol=0)
        self.assertEqual(y.shape,(1,8,24))
        self.assertFalse(y.requires_grad)
        self.assertLess(y.sum(-1).abs().max(),1e-6)
        self.assertLess(y.sum(-2).abs().max(),1e-6)
        self.assertLess(target(x[:,:1].expand_as(x)).abs().max(),1e-9)

    def test_short(self):
        x,s = torch.randn(3,8*19,384),torch.randn(3,1,384)
        u,b = self.net.orbit(x,s,4,[1,5,16])
        self.assertEqual(float(u[0].detach().abs().max()),0)
        self.assertEqual(float(u[1,3:].detach().abs().max()),0)
        self.assertLess(b.sum(1).detach().abs().max(),1e-5)
        x[1,57:] = 100
        torch.testing.assert_close(u[1:2],self.net.orbit(x[1:2],s[1:2],4,[5])[0])

    @torch.no_grad()
    def test_mask(self):
        mask = (torch.arange(196)>=19).repeat(1,8)
        x = self.video[:,:16]
        noisy = x.clone()
        noisy[...,32:,:] += 10
        state = torch.randn(1,1,384)
        def run(v):
            trace = []
            y,_ = self.net.encode_current(v,mask,state,orbit_context=(1,None,trace))
            return y,trace[0][0]
        torch.testing.assert_close(run(x),run(noisy))

    def test_active(self):
        batch = [dict(record_index=i,video=self.video[0,:n]) for i,n in enumerate([16,64,32])]
        trace = []
        loss = active_clip_loss(self.net,batch,42,relations=trace)
        self.assertEqual([t[0] for t in trace],[[1,2],[1],[1]])
        self.assertEqual([t[1].size(2) for t in trace],[8,16,24])
        stats = {str(n):dict(template=torch.zeros(8,n).tolist(),rms=.01) for n in (8,16,24)}
        aux,_,_ = auxiliary(batch,trace,stats)
        grads = torch.autograd.grad(aux,list(self.net.memory.parameters()),allow_unused=True)
        self.assertGreater(sum(g.norm() for g in grads if g is not None),0)
        with torch.no_grad():
            values = []
            for item in batch:
                v = item['video'][None]
                mask = deterministic_masks(self.net,dict(video=v,record_index=torch.tensor([item['record_index']])),42)
                values.append(self.net(v,masks=mask)['loss'])
            torch.testing.assert_close(loss,torch.stack(values).mean(),atol=2e-5,rtol=2e-5)
            prefix = []
            active_clip_loss(self.net,[dict(batch[1],video=self.video[0,:32])],42,relations=prefix)
            torch.testing.assert_close(prefix[0][1][0],trace[0][1][0],atol=1e-5,rtol=1e-5)

    @torch.no_grad()
    def test_packed_short_tail(self):
        from research_pipeline import ar_jm as jm
        from tests.test_ar_jm import Segment
        net = jm.Joint(self.net,jm.TemporalEFReadout(384),Segment())
        net.refiner = jm.Refiner()
        net.eval()
        samples = []
        for n in (17,64,37):
            x = self.video[0,:n].clone()
            x = torch.cat([x,x[-1:].expand((-n)%16,-1,-1,-1)])
            samples.append(dict(video=x,nframes=n,targets=(n-1,)))
        reads,masks = jm.packed(net,samples)
        for i,sample in enumerate(samples):
            live = jm.Live(net)
            for chunk in sample['video'][:sample['nframes']].split(16):
                mask,y = live.push(chunk[None]) if len(chunk)==16 else live.flush(chunk[None])
            if y is not None:
                torch.testing.assert_close(reads[i],y,rtol=0,atol=.0001)
            else:
                self.assertIsNone(reads[i])
            torch.testing.assert_close(masks[i,1].bool(),mask[0,-1])

    @torch.no_grad()
    def test_single_stream(self):
        model = self.net
        state = None
        chunks = []
        for i,x in enumerate(self.video.split(16,1)):
            out = model.stream_clip(x,state,orbit_context=(i,[16],None))
            state = out['final_state']
            chunks.append(out['features'])
        full = model._unroll(self.video,return_local=True)
        torch.testing.assert_close(torch.cat(chunks,1),full['features'])
        self.assertEqual(state.shape,(1,1,384))
        torch.testing.assert_close(state[:,0],full['states'][:,-1])
