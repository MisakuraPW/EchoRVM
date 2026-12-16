import unittest
from dataclasses import replace
import numpy as np
import torch
from torch import nn
from research_pipeline.ar_natural_seg import (decode,objective,pad_tail,extent,observations,
                                              NaturalVideos)
from tools.run_ar_natural_seg import paired,audit_indices
from utils.final_temporal_data import _prepare_video
from utils.augmentation import build_echo_augment_config


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(.4))

    def stream_clip(self,x,state):
        z = x.reshape(len(x),8,2,1,4).mean(2)
        if state is not None:
            z = z+self.p*state[:,None]
        return dict(features=z,final_state=z.mean(1))


class Decoder(nn.Module):
    def forward(self,z,g):
        x = z.reshape(len(z),2,2)
        return torch.stack([-x,x],dim=1)


def example(i,n,targets):
    real,pad = extent(n,targets,False)
    x = pad_tail(torch.randn(real,1,2,2),pad)
    return dict(patient=str(i),sample_id=str(i),nframes=n,pad=pad,fps=50,targets=targets,video=x,
                mask=torch.randint(0,2,(len(targets),2,2)))


class NaturalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)
        self.net = nn.Module()
        self.net.backbone,self.net.head = Encoder(),Decoder()
        self.samples = [example(0,17,(0,16)),example(1,85,(68,69)),example(2,32,(0,19))]

    def test_boundaries(self):
        records = [('a',(10,30),128,0),('b',(0,2),34,14)]
        self.assertEqual(audit_indices(records),[0,1])
        self.assertEqual(audit_indices(records[:1]),[0])
        self.assertEqual(audit_indices(records+[('c',(0,15),16,0)]),[0,1])
        self.assertEqual(extent(77,(0,32),True),(48,0))
        self.assertEqual(extent(77,(0,32),False),(77,3))
        self.assertEqual(extent(65,(58,64),True),(65,15))
        self.assertEqual(extent(17,(0,15),True),(16,0))
        self.assertEqual(extent(9,(1,7),True),(9,7))
        x = self.samples[0]['video']
        self.assertTrue(torch.equal(x[16:17].expand_as(x[16:]),x[16:]))
        with self.assertRaises(ValueError):
            extent(16,(0,16),True)
        with self.assertRaises(ValueError):
            NaturalVideos({},'test',42)

    def test_packing(self):
        out = decode(self.net,self.samples)
        single = torch.cat([decode(self.net,[s]) for s in self.samples])
        torch.testing.assert_close(single,out)
        torch.testing.assert_close(out,decode(self.net,self.samples,dense=True))
        torch.testing.assert_close(out[2],out[3])
        before = out[0].clone()
        self.samples[0]['video'][16:] = 0
        torch.testing.assert_close(before,decode(self.net,self.samples)[0])

    def test_gradients(self):
        self.samples[1]['video'].requires_grad_()
        full = objective(decode(self.net,self.samples),self.samples)
        replay = objective(decode(self.net,self.samples,recompute=True),self.samples)
        separate = torch.stack([objective(decode(self.net,[s]),[s]) for s in self.samples]).mean()
        grads = [torch.autograd.grad(loss,[self.net.backbone.p,self.samples[1]['video']])
                 for loss in (full,replay,separate)]
        self.assertGreater(grads[0][1][:16].norm().item(),0)
        for grad in grads[1:]:
            torch.testing.assert_close(grad,grads[0])
        torch.testing.assert_close(full,separate)

    def test_masks(self):
        aug = replace(build_echo_augment_config({'preset':'A4_tgc_zoom_speckle'},112)[0],zoom_prob=1.)
        masks = np.zeros((112,112,2),np.uint8)
        masks[10:30,20:70,0] = masks[60:95,50:100,1] = 1
        x = np.ones((4,112,112),np.uint8)*120
        for seed in (4,7):
            video,both = _prepare_video(x,masks,aug,seed)
            for i in (0,1):
                original,one = _prepare_video(x,masks[:,:,i],aug,seed)
                torch.testing.assert_close(video,original)
                torch.testing.assert_close(both[:,:,i],one)

    def test_counts(self):
        pred = decode(self.net,self.samples)
        rows = observations(pred,self.samples)
        frames,stats = paired(rows,rows[::-1])
        self.assertEqual(stats['all']['targets'],6)
        self.assertEqual(stats['all']['patients'],3)
        self.assertEqual(stats['all']['ci_pp'],[0.,0.])
        self.assertEqual(stats['tail']['targets'],1)
        self.assertEqual(len(frames),6)
        with self.assertRaises(ValueError):
            paired(rows,rows[:-1])
        with self.assertRaises(ValueError):
            paired(rows,rows+rows)


if __name__=='__main__':
    unittest.main()
