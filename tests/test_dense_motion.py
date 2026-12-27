import unittest
import torch
from models import dense_motion as dm
from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_p3 as p3


class MotionTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(14)
        self.head = TemporalEFReadout(384)
        dm.install(self.head)
        self.head.eval()
        self.field = self.head.field

    def test_orientation(self):
        keys = torch.randn(1,2,196,16)
        a = torch.randn(1,196,16)
        xy = self.field.xy
        offset = xy[None]-xy[:,None]
        p = (10*keys@a[:,None].transpose(-1,-2)-offset.square().sum(-1)/(2*1.75**2)).softmax(-1)
        delta = torch.einsum('btij,ijd->btid',p,offset)
        delta -= delta.mean(2,keepdim=True)
        expected = torch.nn.functional.avg_pool2d(delta.reshape(2,14,14,2).permute(0,3,1,2),2)
        torch.testing.assert_close(self.field.displacement(keys,a),expected.permute(0,2,3,1).reshape(1,2,98),
                                   rtol=1e-4,atol=1e-5)

    def test_anchor_and_stream(self):
        x = torch.randn(2,8,196,384,requires_grad=True)
        first,a,_ = self.field(x,None)
        b,anchor,_ = self.field(torch.randn_like(x),a)
        self.assertIs(anchor,a)
        self.assertEqual(a.untyped_storage().nbytes(),2*12544)
        torch.testing.assert_close(first[:1],self.field(x[:1],None)[0])
        from research_pipeline.ar_jc import Stream,positions
        reader = Stream(self.head,'projected',positions(self.head),balanced=False)
        train = p3.FullMass()
        seq = [first]+[b]*6
        for i,desc in enumerate(seq):
            out = reader.push(desc)
            if i<3:
                self.assertIsNone(out)
            else:
                cache = torch.cat(seq[i-3:i+1],1).repeat_interleave(2,1)
                torch.testing.assert_close(train(self.head,cache,[0,1]),out,atol=.0001,rtol=0)
        self.head.project(b)[0,:,48:].sum().backward()
        self.assertGreater(x.grad[0].norm(),0)
        self.assertEqual(x.grad[1].norm(),0)

    def test_pairs(self):
        z = torch.randn(1,8,196,384,requires_grad=True)
        keys = self.field(z,None)[2]
        k = {(0,0):keys[0,0],(0,1):keys[0,3]}
        s = dict(targets=(0,7),mask=(torch.rand(2,112,112)>.7).long())
        loss = self.field.transfer([s],k)
        rev = self.field.transfer([dict(s,mask=s['mask'].flip(0))],{(0,0):k[0,1],(0,1):k[0,0]})
        torch.testing.assert_close(loss,rev)
        self.assertIsNone(self.field.transfer([dict(s,targets=(0,1))],{}))
        loss.backward()
        self.assertGreater(self.field.key.weight.grad.norm(),0)
        self.assertGreater(z.grad[0,3].norm(),0)
        self.assertEqual(z.grad[0,1].norm(),0)

    def test_recompute_and_shrinking_batch(self):
        class Tiny(torch.nn.Module):
            def stream_clip(self,x,state):
                z = x[:,::2].expand(-1,-1,-1,384)
                if state is not None:
                    z = z+state[:,None]*.1
                return dict(features=z,final_state=z.mean(1))
        net = torch.nn.Module()
        net.ef,net.backbone = self.head,Tiny()
        samples = [dict(video=torch.rand((n+15)//16*16,196,1,requires_grad=True),
                        nframes=n,ef=50.,targets=()) for n in (65,96,80)]
        def run(batch,ck):
            pred,_ = p3.js.forward(net,batch,recompute=ck,ef_reader=p3.FullMass())
            g, = torch.autograd.grad(sum(y.sum() for y in pred),self.field.key.weight)
            return pred,g
        preds,grad = run(samples,True)
        self.assertEqual(list(map(len,preds)),[1,3,2])
        total = torch.zeros_like(grad)
        for s,y in zip(samples,preds):
            single,g = run([s],False)
            torch.testing.assert_close(y,single[0],atol=1e-4,rtol=0)
            total += g
        torch.testing.assert_close(grad,total,atol=1e-4,rtol=1e-4)
