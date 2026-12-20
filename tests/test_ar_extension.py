import copy
import unittest
import torch
from models.forward_temporal_mae import ForwardTemporalMAE
from models.final_temporal_mae import load_final_model
from research_pipeline.mae_execution import active_clip_loss
from utils.final_temporal_training import deterministic_masks


def tiny(**changes):
    cfg = dict(img_size=112,patch_size=8,local_frames=16,clip_count=4,
               embed_dim=24,depth=2,num_heads=4,decoder_embed_dim=24,decoder_depth=1,
               decoder_num_heads=4,in_chans=3,tubelet_size=2,mask_ratio=.9,core_depth=1,
               memory_mode='global',frame_readout='repeat',reconstruction_recent_frames=64,
               norm_pix_loss=True,research_mask='tube',forward_variant='mid_read',read_after_block=1)
    cfg.update(changes)
    return ForwardTemporalMAE(**cfg),cfg


class Extensions(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)

    def test_anchors(self):
        base,_ = tiny()
        net,_ = tiny(anchor_tube=True)
        order = torch.rand(2,196).argsort(-1)
        seen = torch.zeros_like(order,dtype=torch.bool)
        for t in range(4):
            mask = net.reconstruction_mask(2,'cpu',t,order)
            if not t:
                self.assertTrue(torch.equal(mask,base.reconstruction_mask(2,'cpu',0,order)))
            hidden = mask.reshape(2,8,196)
            self.assertTrue(torch.equal(hidden,hidden[:,:1].expand_as(hidden)))
            visible = ~hidden[:,0]
            self.assertTrue(visible.gather(1,order[:,:9]).all())
            self.assertTrue((visible.sum(1)==19).all())
            self.assertTrue(((seen & ~visible).sum(1)==10*t).all())
            seen |= visible
        self.assertTrue((seen.sum(1)==49).all())

    def test_diagnostics(self):
        from tools.run_ar_extension import mask_report,slot_report
        data = [dict(video=torch.rand(n,3,112,112),record_index=i) for i,n in enumerate((16,64))]
        em = tiny(anchor_tube=True)[0].eval()
        base = tiny()[0].eval()
        base.load_state_dict(em.state_dict())
        report = mask_report(em,base,data)
        bins = {(r['arm'],r['clip'],r['group']):r for r in report['bins']}
        for t in range(4):
            for label in ('seen_hidden','always_hidden'):
                self.assertEqual(bins['EM',t,label]['mse'],bins['E0',t,label]['mse'])
            self.assertEqual(bins['EM',t,'seen_hidden']['tokens'],8*10*t)
        es = tiny(trend_slot=True)[0].eval()
        audit = slot_report(es,data)
        self.assertEqual(len(audit['readers']),3)
        self.assertTrue(all(r['value_rms_difference']>0 for r in audit['readers']))
        self.assertTrue(min(audit['query_key_norms'][0])>0)
        with self.assertRaises(ValueError):
            tiny(trend_slot=True,anchor_tube=True)

    def test_direction(self):
        net,_ = tiny(trend_slot=True)
        for n in (19,196):
            x = torch.randn(2,8,n,24)
            def pool(v):
                return net.write_summary(v.flatten(1,2),None,None,None)
            m,q = pool(x).unbind(1)
            a,b = pool(x.flip(1)).unbind(1)
            torch.testing.assert_close(m,a)
            torch.testing.assert_close(2*m-q,b)
            self.assertFalse(torch.allclose(q,b))
            one,two = pool(x[:,:1].expand_as(x)).unbind(1)
            torch.testing.assert_close(one,two)

    def test_state_and_reload(self):
        import tempfile
        from pathlib import Path
        for kwargs in [dict(trend_slot=True),dict(anchor_tube=True)]:
            m,cfg = tiny(img_size=16,mask_ratio=.5,**kwargs) if 'trend_slot' in kwargs else tiny(**kwargs)
            m.eval()
            with tempfile.TemporaryDirectory() as d:
                p = Path(d)/'sample.pt'
                torch.save(dict(config=dict(model=cfg),model=m.state_dict()),p)
                n,_,_ = load_final_model(p)
                self.assertEqual((m.trend_slot,m.anchor_tube),(n.trend_slot,n.anchor_tube))
            video = torch.rand(1,32,3,m.img_size,m.img_size)
            mask = deterministic_masks(m,dict(video=video,record_index=torch.tensor([7])),42)
            normal = m(video,masks=mask)['loss']
            fast = active_clip_loss(m,[dict(video=video[0],record_index=7)],42)
            torch.testing.assert_close(normal,fast)
            if m.trend_slot:
                for param in (m.feature_fusion.cross.q.weight,m.feature_fusion.cross.kv.weight):
                    g,h = [torch.autograd.grad(v,param,retain_graph=True)[0] for v in (normal,fast)]
                    torch.testing.assert_close(g,h,atol=3e-6,rtol=1e-4)
                    self.assertGreater(g[:24].norm(),0)
                with torch.no_grad():
                    full = m.forward_features(video)
                    first = m.stream_clip(video[:,:16])
                    self.assertEqual(first['final_state'].shape,(1,2,24))
                    second = m.stream_clip(video[:,16:],first['final_state'])
                    torch.testing.assert_close(full,torch.cat([first['features'],second['features']],1))
                    single = tiny(img_size=16,mask_ratio=.5)[0].eval()
                    single.load_state_dict(copy.deepcopy(m.state_dict()))
                    same = video[:,:2].repeat(1,8,1,1,1)
                    # Check duplicated constant writes, independent of temporal position embeddings.
                    tokens = torch.randn(1,1,24)
                    a = m.memory(tokens.expand(-1,2,-1))[1]
                    b = single.memory(tokens)[1]
                    torch.testing.assert_close(a,b.expand_as(a))
                    torch.testing.assert_close(m.stream_clip(same,a)['features'],single.stream_clip(same,b)['features'])
