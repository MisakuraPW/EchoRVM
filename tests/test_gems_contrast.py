import unittest
from unittest.mock import patch

import numpy as np
import torch

from tools import gems_contrast as gc


class GContrastTest(unittest.TestCase):
    def test_direction_and_validity(self):
        masks = np.zeros((4, 10, 10), np.uint8)
        for m, size in zip(masks, (10, 4, 10, 8)):
            m[:size] = 1
        train = [dict(key=k, group='g') for k in ('two', 'four')]
        index = {r['key']: dict(view=view, outputs={'224': dict(fit_yxhw=(0,0,10,10))})
                 for r,view in zip(train,gc.VIEWS)}
        def view(k,i):
            return dict(cine=k, ED=dict(target_row0=i), ES=dict(target_row0=i+1))
        views = dict(A4CH=view('four',2), A2CH=view('two',0))
        record = dict(key='pair', views=views, source_row0=0, mask_check_all=True, has_consistent_ef=True)
        rows = [record, dict(record,key='missing',views={'A4CH':views['A4CH']}),
                dict(record,key='conflict',has_consistent_ef=False),
                dict(record,key='bad',mask_check_all=False),
                dict(record,key='other',views=dict(A4CH=view('u',10), A2CH=view('v',20)),source_row0=999)]
        valid = gc.targets(train,index,rows,[50.],masks)
        self.assertEqual(list(valid), ['pair'])
        self.assertEqual(valid['pair'][:2], ('two','four'))
        self.assertAlmostEqual(valid['pair'][2], 30.)
        self.assertAlmostEqual(gc.proxy(50.,.8,.4), -30.)
        masks[1] = 0
        self.assertFalse(gc.targets(train,index,rows,[50.],masks))

    def test_loss_gradient_and_one_pass(self):
        two = torch.tensor(50., requires_grad=True)
        four = torch.tensor(50., requires_grad=True)
        aux = gc.Contrast({'paired': ('two','four',30.)})
        items = [dict(key=k,ef=[('paired',50.),('unpaired',50.)],cls={}) for k in ('four','two')]
        logits = torch.randn(1,2,2,2,requires_grad=True)
        def step(model,r,epoch):
            self.assertEqual(set(r), {'key','ef','cls'})
            return None, {'two':two,'four':four}[r['key']], logits, torch.ones(1,2,2,dtype=torch.long)
        with patch.object(gc.core,'trajectory',side_effect=step) as call:
            base = gc.core.example({},items,51,None)
            same = gc.core.example({},items,51,None,ef_aux=gc.Contrast({}))
            self.assertTrue(torch.equal(base,same))
            for case in (items,items[::-1]):
                call.reset_mock()
                value = gc.core.example({},case,51,None,ef_aux=aux)
                self.assertEqual(call.call_count,2)
                # Smooth L1(30,beta=2)=29; two cycles, EF/4, two tasks.
                self.assertAlmostEqual((value-base).item(),.25*29/2/4/2,places=5)
                a,b,g = torch.autograd.grad(value-base,(two,four,logits),retain_graph=True)
                self.assertAlmostEqual(a.item(), -.25*.5/2/4/2)
                self.assertEqual((a+b).item(),0.)
                self.assertEqual(g.abs().max().item(),0.)
                self.assertLess(a.item(),0.)
            with self.assertRaises(AssertionError):
                gc.core.example({},items,0,None,ef_aux=aux)

    def test_val_gate(self):
        ref = dict(native=.90,direct=5.,fusion=4.)
        self.assertTrue(gc.gate(dict(native=.8985,direct=5.10,fusion=3.8),ref))
        self.assertTrue(gc.gate(dict(native=.90,direct=4.70,fusion=4.05),ref))
        self.assertFalse(gc.gate(dict(native=.898,direct=4.,fusion=3.),ref))
        self.assertFalse(gc.gate(dict(native=.90,direct=4.70,fusion=4.06),ref))
        self.assertFalse(gc.gate(ref,ref))
