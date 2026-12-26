import unittest
import torch
from research_pipeline.camus_transfer_xview import condition,paired


class XView(unittest.TestCase):
    def test_ragged_pairs_and_source_gradient(self):
        def forward(net,x,ll,return_planes,terminals=None,context=None):
            if terminals is not None:
                for t in range(0,ll[0],16):
                    terminals.append(x[[j for j,n in enumerate(ll) if t<n<=t+16]])
            y = (x if context is None else x+context).flatten()
            return y,y.repeat_interleave(2)[:,None],y.repeat_interleave(2)[:,None]
        x = torch.arange(6.).requires_grad_()
        y,z,_ = paired(None,x,[38,33,30,19,18,14],[4,1,5,3,0,2],forward)
        torch.testing.assert_close(y,torch.tensor([2.,1.,2.,3.,5.,8.]))
        torch.testing.assert_close(z.flatten(),y.repeat_interleave(2))
        y[0].backward()
        torch.testing.assert_close(x.grad,torch.tensor([1.,0.,1.,0.,0.,0.]))
        with self.assertRaises(ValueError):
            paired(None,x,[38,33,30,19,18,14],[4,1,7,3,0,2],forward)

    def test_condition(self):
        head = condition()
        state = torch.randn(2,1,384,requires_grad=True)
        y = head(state)
        self.assertEqual(y.count_nonzero(),0)
        y.sum().backward()
        self.assertGreater(head[-1].weight.grad.norm(),0.)
        torch.optim.SGD(head.parameters(),lr=.001).step()
        head(state).sum().backward()
        self.assertGreater(state.grad.norm(),0.)
