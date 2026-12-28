import unittest
import torch
from tools.cardiac_focus import canvas,crop,weighted,rank


class FocusTest(unittest.TestCase):
    def test_box(self):
        torch.set_num_threads(1)
        x = torch.zeros(1,5,112,112)
        x[:,2] = 7
        image = canvas(x)
        self.assertEqual(crop(image).shape[-2:],(144,144))
        hard = image.argmax(1)
        self.assertEqual((hard==2).sum(),144*144)
        self.assertTrue((hard[:,36:180,44:188]==2).all())
        self.assertTrue((hard[:,:36]==0).all())

    def test_patient_weights(self):
        den = dict(seg=1,PAH=2,ASD=1)
        pa = torch.ones(2,requires_grad=True)
        total = weighted(dict(seg=1,PAH=pa[0],ASD=1),den)+weighted(dict(PAH=pa[1]),den)
        total.backward()
        self.assertEqual(total.item(),2.5)
        torch.testing.assert_close(pa.grad,torch.tensor([.5,.5]))
        self.assertEqual(weighted(dict(PAH=1),dict(PAH=1,seg=0)),1)

    def test_selection(self):
        val = dict(grid224=dict(dice=.8),PAH=dict(auc=.9),ASD=dict(auc=.75))
        self.assertAlmostEqual(rank(val),.82)
