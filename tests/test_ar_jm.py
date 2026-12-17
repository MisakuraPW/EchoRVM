import io
import unittest

import torch
from torch import nn

from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_jm as jm
from research_pipeline.ar_jq import Readout


class Backbone(nn.Module):
    def stream_clip(self,x,state):
        y = x[:,:,0,:16,:24].reshape(len(x),8,2,384).mean(2)
        if state is not None:
            y = y+state
        z = y[:,:,None]
        return dict(features=z,frame_outputs=z.repeat_interleave(2,1),final_state=y.mean(1,keepdim=True))


class Segment(nn.Module):
    def forward(self,x,grid):
        m = x[:,0,:16].reshape(-1,4,4).repeat_interleave(28,1).repeat_interleave(28,2)
        return torch.stack((torch.zeros_like(m),m-.5),1)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)
        net = nn.Module()
        net.backbone = Backbone()
        net.seg = Segment()
        net.refiner = jm.Refiner()
        net.ef = TemporalEFReadout(384)
        self.net = net.eval()
        self.x = torch.rand(1,96,3,112,112)

    def test_reset_and_tail(self):
        s = jm.Live(self.net)
        for _ in range(2):
            s.reset()
            self.assertEqual(s.storage(),0)
            for i,chunk in enumerate(self.x.split(16,1)):
                m,y = s.push(chunk)
                self.assertEqual(y is None,i<3)
                self.assertEqual(m.shape,(1,16,112,112))
                if i>=3:
                    self.assertEqual(s.storage(),7940)
            last,p = s.flush(self.x[:,:1])
            self.assertIsNone(p)
            self.assertEqual(last.shape,(1,1,112,112))
            with self.assertRaises(ValueError):
                s.push(self.x[:,:16])

    def test_bundle_no_training_source(self):
        config = dict(forward_variant='mid_read',patch_size=8,in_chans=3,depth=7)
        net = jm.Joint(jm.ForwardTemporalMAE(**config),TemporalEFReadout(384),
                       jm.ViTPatchSegDecoder(384,2,14))
        pos = net.seg.pos_embed
        del net.seg.pos_embed
        net.seg.pos_embed = nn.Parameter(pos)
        net.refiner = jm.Refiner()
        net.eval()
        expected,_ = jm.Live(net).push(self.x[:,:16])
        jm.prune(net.backbone)
        f = io.BytesIO()
        torch.save(dict(version=jm.VERSION,config=config,model=net.state_dict(),seg_eps=net.seg.norm.eps),f)
        f.seek(0)
        actual,_ = jm.Live(jm.load(f)).push(self.x[:,:16])
        self.assertTrue(torch.equal(expected,actual))

    def test_packed_and_single(self):
        batch = []
        for n in (79,96,31,80):
            x = self.x[0,:n].clone()
            video = torch.cat([x,x[-1:].expand((-n)%16,-1,-1,-1)])
            batch.append(dict(video=video,nframes=n,targets=(0,n-1)))
        y,z = jm.packed(self.net,batch)
        q,masks,alt = jm.packed(self.net,batch,alt_head=Readout.from_parent(self.net.ef).eval())
        self.assertTrue(torch.equal(masks,z))
        for a,b,c in zip(y,q,alt,strict=True):
            if a is not None:
                self.assertTrue(torch.equal(a,b) and torch.equal(a,c))
            else:
                self.assertIsNone(c)
        for i,row in enumerate(batch):
            s = jm.Live(self.net)
            masks,pred = [],[]
            for chunk in row['video'][:row['nframes']].split(16,0):
                m,v = (s.push if len(chunk)==16 else s.flush)(chunk[None])
                masks.append(m[0])
                if v is not None:
                    pred.append(v)
            if pred:
                torch.testing.assert_close(y[i],torch.cat(pred),atol=3e-5,rtol=1e-5)
            else:
                self.assertIsNone(y[i])
            self.assertTrue(torch.equal(z[2*i:2*i+2].argmax(1).bool(),torch.cat(masks)[[0,-1]]))
