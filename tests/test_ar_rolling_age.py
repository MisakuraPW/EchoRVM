import unittest
import torch
from torch import nn

from models.ef_readout import TemporalEFReadout
from models.video_mae import flat_sinusoid
from research_pipeline.ar_early_adapt import bind,Adapt,age_read,ramp
from tools.run_ar_rolling import trajectory
from tools.run_ar_age import age_decision,safety_check,read_both,contrast
from test_ar_rolling import Small


def sample_summary(overall,low,high):
    def row(x):
        return {k:dict(delta=x) for k in ('mae32','mae48','mean')}
    return {'all':row(overall),'under50':row(low),'50plus':row(high)}


class AgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.net = nn.Module()
        self.net.append_boundary = False
        self.net.head = TemporalEFReadout(384)
        self.net.backbone = Small()
        self.x = torch.randn(2,128,384)

    def test_age(self):
        h = self.net.head
        z = self.x[:,:32]
        proj = h.norm(h.project(z)+flat_sinusoid(64,64)[:,32:])
        expected = h.regress((proj*h.score(proj).softmax(1)).sum(1)).squeeze(-1)
        torch.testing.assert_close(expected,age_read(h,z))
        pair = read_both(self.net,self.x[:,:64])
        self.assertTrue(torch.equal(pair[64][:,0],pair[64][:,1]))
        before = trajectory(self.net,self.x,early=True)
        keys = set(self.net.state_dict())
        bind(self.net,True)
        after = trajectory(self.net,self.x,early=True)
        self.assertEqual(keys,set(self.net.state_dict()))
        self.assertTrue(torch.equal(before[:,2:],after[:,2:]))
        for j,t in enumerate((32,48,64)):
            torch.testing.assert_close(pair[t],torch.stack([before[:,j],after[:,j]],1))
            torch.testing.assert_close(after[:,:j+1],trajectory(self.net,self.x[:,:t],early=True))
        self.assertFalse(torch.equal(before[:,0],after[:,0]))

    def test_curriculum(self):
        exp = Adapt(bind(self.net,True),None,None,'ef',{})
        self.assertEqual(exp.epoch_offset,13)
        rows = [dict(video=self.x[i,:n],target=torch.tensor(38.)) for i,n in enumerate([64,128])]
        for i in [0,2,5,7]:
            info = exp.before_epoch(i,None,None,None)
            self.assertEqual(info['data_epoch_one_based'],14+i)
            w = min(.25,.05*(i+1))
            errors = [(trajectory(self.net,r['video'][None],early=True)-38.).abs()[0] for r in rows]
            want = torch.stack([w*e[:2].mean()+(1-w)*e[2:].mean() for e in errors]).mean()
            torch.testing.assert_close(want,exp.loss(rows))
        with self.assertRaises(ValueError):
            ramp(8)
        x = self.x.requires_grad_()
        trajectory(self.net,x,early=True)[:,0].sum().backward()
        self.assertGreater(x.grad[:,:16].abs().sum(),0)
        self.assertEqual(x.grad[:,32:].count_nonzero(),0)

    def test_safety(self):
        good = sample_summary(-.12,-.01,-.16)
        unsafe = sample_summary(-.12,.21,-.3)
        gap = sample_summary(.08,.1,.05)
        self.assertTrue(age_decision(good,gap)['skip_e2'])
        self.assertFalse(age_decision(unsafe,gap)['age'])
        good['all']['mae32']['delta'] = .031
        self.assertFalse(age_decision(good,gap)['age'])
        records = [dict(horizon=128,group='all',metric=k,delta=.05)
                   for k in ('instant_2_5_mae','mean5_mae')]
        self.assertFalse(safety_check(unsafe,gap,records)['candidate'])
        self.assertTrue(safety_check(good,gap,records)['candidate'])
        records[0]['delta'] = .051
        self.assertFalse(safety_check(good,gap,records)['candidate'])

    def test_paired(self):
        rows = [dict(target=t,B1_64=t+2,E2_32=t-4,E2_48=t+3) for t in (35.,49.,50.)]
        out = contrast(rows,'E2','B1',True)
        self.assertEqual(out['under50']['n'],2)
        self.assertEqual(out['50plus']['n'],1)
        self.assertEqual(out['all']['mean']['delta'],1.5)
        self.assertEqual(out['40to50']['bias32']['delta'],-6.)


if __name__=='__main__':
    unittest.main()
