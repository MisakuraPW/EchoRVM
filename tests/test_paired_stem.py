import unittest

import torch
from models import paired_stem as ps
from models.forward_temporal_mae import ForwardTemporalMAE
from research_pipeline.mae_execution import local_objective


class StemTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        cls.net = ForwardTemporalMAE(forward_variant='mid_read',patch_size=8,frames=16,
                    local_frames=16,in_chans=3,depth=12,paired_stem=True,decoder_depth=1).eval()
        cls.clip = torch.rand(1,16,3,112,112)
        cls.mask = (torch.arange(196)>=19).repeat(1,8)
        cls.ids = torch.where(~cls.mask)[1][None]

    @torch.no_grad()
    def test_repeat_and_hidden(self):
        x = self.clip[:,::2].repeat_interleave(2,1)
        y = ps.encode(self.net,x,self.mask,None,self.ids)
        ref,_ = self.net.encode_current(x,self.mask,None,self.ids)
        torch.testing.assert_close(y[:,0],ref,rtol=1e-4,atol=1e-4)
        torch.testing.assert_close(y[:,0],y[:,1])
        corrupted = self.clip.clone()
        corrupted[...,32:,:] += 8
        actual = ps.encode(self.net,self.clip,self.mask,None)
        hidden = ps.encode(self.net,corrupted,self.mask,None,self.ids)
        torch.testing.assert_close(actual,hidden)
        self.assertGreater((actual[:,0]-actual[:,1]).abs().mean(),0)
        output = self.net.stream_clip(self.clip)
        self.assertEqual(output['features'].shape,(1,16,196,384))
        self.assertGreater((output['features'][:,0]-output['features'][:,1]).abs().mean(),0)

    def test_loss_and_grad(self):
        state = torch.randn(1,1,384,requires_grad=True)
        error,count,_ = local_objective(self.net,self.clip,self.mask,self.ids,state)
        (error/count).sum().backward()
        self.assertGreater(state.grad.norm(),0)
        for b in (0,5,11):
            self.assertGreater(self.net.blocks[b].attn.qkv.weight.grad.norm(),0)
        with torch.no_grad():
            full = self.net(self.clip,masks=self.mask[:,None])['loss']
            a,b,_ = local_objective(self.net,self.clip,self.mask,self.ids,None)
            torch.testing.assert_close(full,(a/b).mean())

    @torch.no_grad()
    def test_true_frame_exits(self):
        from research_pipeline import ar_p3 as p
        from tests.test_ar_jm import Segment
        class Distinct(torch.nn.Module):
            paired_stem = True
            local_frames,tubelet_size,patch_size,memory_slots = 16,2,8,1
            forward_variant,read_after_block,frame_readout,memory_read_location = 'mid_read',6,'repeat','tokens'
            def stream_clip(self,x,state):
                planes = x[:,:,0,:16,:24].reshape(len(x),16,1,384)
                return dict(features=planes,frame_outputs=planes,final_state=planes.mean(1))
        net = p.js.Joint(Distinct(),p.live.TemporalEFReadout(384),Segment())
        net.refiner = p.Refiner()
        net.ef.individual_frames = net.ef.full_mass = True
        net.eval()
        rows = []
        for n in (15,128,65):
            x = torch.rand(n,3,112,112)
            rows.append(dict(video=torch.cat([x,x[-1:].expand((-n)%16,-1,-1,-1)]),
                             targets=[1,n-1],nframes=n,pad=(-n)%16,ef=40 if n>=64 else None))
        ef,z = p.js.forward(net,rows,ef_reader=p.FullMass())
        dense,d = p.js.forward(net,rows,dense=True,ef_reader=p.FullMass())
        live,y = p.live.packed(net,rows)
        torch.testing.assert_close(ef,dense)
        torch.testing.assert_close(ef,live,rtol=0,atol=1e-4)
        torch.testing.assert_close(z,d)
        self.assertTrue(torch.equal(z.argmax(1),y.argmax(1)))
        for i,s in enumerate(rows):
            for j,t in enumerate(s['targets']):
                self.assertEqual(z[2*i+j,1,0,0],s['video'][t,0,0,0]-.5)

    def test_interleave(self):
        class Dummy:
            def _decode(self,paths,*args,**kwargs):
                return torch.tensor([[[1,2,3,4]],[[5,6,7,8]]])
        out = ps.decode(Dummy(),torch.empty(1,2,1,1),None,None)
        self.assertEqual(out.tolist(),[[[1,2,7,8]]])
        inp = torch.arange(16).reshape(1,2,8,1,1).expand(1,2,8,196,384)
        self.assertEqual(ps.frames(inp)[0,:,0,0].tolist(),[j for i in range(8) for j in (i,i+8)])
