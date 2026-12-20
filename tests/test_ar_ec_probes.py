import unittest
import torch
from tools import run_ar_ec_probes as p


class Examples(torch.utils.data.Dataset):
    def stats(self):
        return dict(ef=2,seg=2)

    def __len__(self):
        return 3

    def __getitem__(self,i):
        n = (64,9,129)[i]
        length = (n+15)//16*16
        return dict(video=torch.arange(length).clamp_max(n-1).float(),nframes=n,patient=str(i),
                    ef=None if i==1 else 50.,targets=[0,n-1] if i else [],
                    mask=torch.ones(2,112,112))


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.x = torch.nn.Parameter(torch.ones(()))

    def stream_clip(self,x,state):
        v = x[:,::2] + (state if state is not None else 0)
        f = v[:,:,None,None].expand(-1,-1,196,384)
        return dict(final_state=x[:,:1]+16,features=f,frame_outputs=f.repeat_interleave(2,1))


class ProbeTests(unittest.TestCase):
    def test_real_targets_and_eligible_prefixes(self):
        torch.set_num_threads(1)
        cache = p.extract(Encoder(),Examples(),'cpu',workers=0)
        self.assertEqual(cache['ef']['n'].tolist(),[1,5])
        self.assertEqual(cache['seg']['x'][:,1,0,0].tolist(),[8,256])
        self.assertEqual(cache['ef']['x'][1,-1,0].item(),238)
        for task,c in cache.items():
            head = p.init(task,'cpu')
            self.assertEqual(p.signature(head),p.signature(p.init(task,'cpu')))
            y = p.loss(head,c,task,torch.arange(2))
            self.assertTrue(y.isfinite())
            y.backward()
            self.assertEqual(p.evaluate(head,c,task)[0]['n'],2)

    def test_decision(self):
        self.assertTrue(p.passes(dict(ef=[0,0,-.05],seg=[0,0,-.10])))
        self.assertFalse(p.passes(dict(ef=[0,0,.06],seg=[0,0,.15])))
