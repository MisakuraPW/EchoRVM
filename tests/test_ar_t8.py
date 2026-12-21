import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from tools import run_ar_t8 as run


class MeanTests(unittest.TestCase):
    def setUp(self):
        self.net = torch.nn.Linear(2,1)
        self.net.bias.requires_grad_(False)
        self.net.register_buffer('count',torch.tensor(5))
        self.rows = [(e, {k:v.clone() for k,v in self.net.state_dict().items()}) for e in run.EPOCHS]
        for (e,state),value in zip(self.rows,[1e8,1.,-1e8,1.,2.,2.],strict=True):
            state['weight'][0] = torch.tensor([value,e])

    def test_exact_high_precision_average(self):
        result = run.mean6(self.net,iter(self.rows))
        torch.testing.assert_close(result['weight'],torch.tensor([[1.,5.5]]),rtol=0,atol=0)
        self.assertTrue(torch.equal(result['bias'],self.net.bias))
        self.assertEqual(result['count'].item(),5)
        self.assertEqual(run.signature(result),run.signature(dict(reversed(list(result.items())))))
        self.assertEqual(self.rows[0][1]['weight'][0,0].item(),1e8)

    def test_schedule_is_fixed(self):
        for rows in (self.rows[1:],self.rows[:-1]+self.rows[:1],self.rows[::-1]):
            with self.assertRaises(ValueError):
                run.mean6(self.net,rows)

    def test_corruption(self):
        for change in (dict(count=torch.tensor(7)),dict(weight=torch.ones(1,3)),
                       dict(weight=torch.ones(1,2,dtype=torch.float64)),dict(bias=self.net.bias+1),
                       dict(weight=torch.full((1,2),float('nan'))),dict(extra=torch.tensor(0))):
            with self.assertRaises(ValueError):
                run.mean6(self.net,self.rows[:-1]+[(8,dict(self.rows[-1][1],**change))])

    def test_not_other_trajectory(self):
        summary = dict(epoch=8,protocol_sha256='other')
        with patch.object(run.cycle,'sources',return_value=(summary,None,(3,4))), \
                patch.object(run,'verify_done',return_value=True), patch.object(run,'read',return_value={}):
            with self.assertRaisesRegex(ValueError,'original JO'):
                run.origin(self.net)

    def test_names_and_no_test_before_lock(self):
        self.assertNotIn('JO2.json',run.FORMAL)
        self.assertIn('Mean6.json',run.FORMAL)
        orig = {'JAlign':[{'JAlign_JR':'JAlign'}]}
        self.assertEqual(run.shared.rename(orig,'T8'),{'T8':[{'T8_JR':'T8'}]})
        self.assertEqual(run.shared.rename(orig),{'T6':[{'T6_JR':'T6'}]})
        with tempfile.TemporaryDirectory() as tmp, patch.object(run.shared.report,'evaluate') as fn:
            for smoke in (True,False):
                with self.assertRaises(ValueError):
                    run.shared.evaluate(None,None,None,Path(tmp),'test',smoke,arm='T8')
            fn.assert_not_called()
