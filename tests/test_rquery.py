import unittest
import torch
from torch import nn
from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_p3 as p3, ar_jc, ar_je, ar_rquery
from tests.test_ar_jm import Backbone, Segment


class QueryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(15)
        torch.set_num_threads(2)
        self.head = TemporalEFReadout(384)
        ar_rquery.install(self.head)
        self.head.full_mass = True
        self.head.eval()

    def test_ledger(self):
        head = self.head
        pos = ar_jc.positions(head)
        for uniform in (True,False):
            if not uniform:
                nn.init.normal_(head.rquery.query.weight,std=.1)
            stream = ar_jc.Stream(head,'projected',pos,balanced=False)
            reader = p3.FullMass()
            x = torch.randn(2,12,8,384,requires_grad=True)
            s = torch.randn(2,12,1,384,requires_grad=True)
            history,old = None,[]
            for i in range(12):
                y = stream.push(x[:,i],state=s[:,i])
                if i<3:
                    self.assertIsNone(y)
                    continue
                desc = x[:,i-3:i+1].flatten(1,2).repeat_interleave(2,1)
                pred = reader(head,desc,[1,2],state=s[:,i])
                torch.testing.assert_close(pred,y,atol=1e-4,rtol=0)
                if uniform:
                    ref,history = ar_je.read(head,desc,history,'all')
                else:
                    values,a = head.rquery.scores(head,head.project(desc),pos)
                    f,w = (torch.cat(group,1) for group in zip(*old,(values,a)))
                    old.append((values[:,:16],a[:,:16]))
                    logits = (w+head.rquery.log_query(s[:,i])[:,None]).logsumexp(2)
                    ref = head.regress((f*logits.softmax(1).unsqueeze(-1)).sum(1)).flatten()*100
                torch.testing.assert_close(pred,ref,atol=1e-4,rtol=0)
            self.assertEqual(stream.storage(torch.zeros(2,1,384)),2*8720)
        args = [x,s,head.rquery.key.weight,head.rquery.query.weight]
        g = torch.autograd.grad(pred.sum(),args)
        expected = torch.autograd.grad(ref.sum(),args)
        for a,b in zip(g,expected):
            self.assertGreater(a.norm(),0)
            torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-5)
        self.assertGreater(g[0][:,0].norm(),0)
        self.assertEqual(g[1][:,:-1].norm(),0)

    def test_packed(self):
        nn.init.normal_(self.head.rquery.query.weight,std=.1)
        net = nn.Module()
        net.backbone,net.seg,net.ef,net.refiner = Backbone(),Segment(),self.head,p3.Refiner()
        net.eval()
        samples = []
        for n in (79,96,31,81):
            x = torch.rand(n,3,112,112)
            video = torch.cat([x,x[-1:].expand((-n)%16,-1,-1,-1)])
            samples.append(dict(video=video,nframes=n,targets=(0,n-1)))
        pred,_ = p3.live.packed(net,samples)
        stream = p3.live.Live(net)
        for sample,actual in zip(samples,pred):
            stream.reset()
            self.assertEqual(stream.storage(),0)
            expected = []
            for chunk in sample['video'][:sample['nframes']].split(16):
                _,y = (stream.push if len(chunk)==16 else stream.flush)(chunk[None])
                if y is not None:
                    expected.append(y[0])
            torch.testing.assert_close(actual,torch.stack(expected) if expected else None,atol=1e-4,rtol=0)
        self.assertGreater(ar_rquery.diagnostic(net,samples[1]['video'][None])['mean_tv'],0)
