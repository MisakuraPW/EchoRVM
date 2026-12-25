import unittest
from pathlib import Path

import torch
from torch import nn
from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_hjoint as hj,ar_joint_stream as js,ar_je
from tools import run_ar_hjoint as run
from tests.test_ar_jalign import sample,Encoder,Head


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)
        torch.set_num_threads(1)
        self.net = nn.Module()
        self.net.backbone = Encoder()
        self.net.seg = Head(384,32)
        self.net.ef = TemporalEFReadout(384)

    def test_independent_clips(self):
        x = torch.randn(1,128,384)
        self.assertGreater(run.verify_reader(self.net.ef,x)['retired_grad'],0.)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            y = hj.Reader()(self.net.ef,x[:,:64],[0])
            self.assertTrue(torch.equal(y,self.net.ef(x[:,:64],0).float()*100))

    def test_mixed(self):
        batch = [sample(79,(),54.),sample(29,(2,28)),sample(193,(1,192),43.),sample(128,(22,54),38.)]
        h = hj.Training.training_reader()
        y,z = js.forward(self.net,batch,ef_reader=h,recompute=True)
        old,old_z = js.forward(self.net,batch)
        self.assertTrue(torch.equal(z,old_z))
        self.assertIsNone(js.JointStream.training_reader)
        self.assertEqual([len(r) if r is not None else 0 for r in y],[1,0,5,5])
        for i in (0,2,3):
            self.assertEqual(float(y[i][0].detach()),float(old[i][0].detach()))
            reader = ar_je.Online(self.net.ef,'all')
            state,ref = None,[]
            for clip in batch[i]['video'][:min(batch[i]['nframes']//16,8)*16].split(16):
                out = self.net.backbone.stream_clip(clip[None],state)
                state = out['final_state']
                ef = reader.push(out['frame_outputs'].mean(2))
                if ef is not None:
                    ref.append(ef[0])
            torch.testing.assert_close(y[i],torch.stack(ref),atol=1e-4,rtol=1e-5)
        self.assertTrue((old[2][1:]-y[2][1:]).abs().max()>0)
        y[2][-1].backward()
        self.assertGreater(self.net.backbone.conv.weight.grad.norm(),0)
        self.assertIsNone(hj.Training.training_reader().history)

    def test_test_guard(self):
        with self.assertRaisesRegex(ValueError,'lock'):
            run.ref.evaluate({},None,None,Path('unused'),'test',True,arm='HJoint')
