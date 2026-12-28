import tempfile
from pathlib import Path
import unittest
import torch
from tools.run_cardiac_ce import bind,core


class CardiacCE(unittest.TestCase):
    def test_pixel_gradient_and_unannotated(self):
        y = torch.tensor([[[1,0]],[[0,0]]])
        z = torch.zeros(2,5,1,2,requires_grad=True)
        valid = torch.tensor([[True,False,False,False],[False]*4])
        dice = torch.full((2,4),.75)
        self.assertEqual(core.supervised_seg_loss(z,y,dice,valid).item(),.25)
        core.supervised_seg_loss(z,y,dice,valid,True).backward()
        self.assertGreater(z.grad[0,2,0,1].item(),0)
        self.assertLess(z.grad[0,0,0,1].item(),0)
        self.assertEqual(z.grad[1].abs().sum().item(),0)
        self.assertIsNone(core.supervised_seg_loss(z,y,dice,valid & False,True))

    def test_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'plan.json'
            bind(path,dict(ce=True))
            bind(path,dict(ce=True))
            with self.assertRaises(ValueError):
                bind(path,dict(ce=False))
