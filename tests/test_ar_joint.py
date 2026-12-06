import pytest
import torch

from models.forward_temporal_mae import ForwardTemporalMAE
from research_pipeline import ar_joint as joint
from research_pipeline.artifacts import layout, verify_done, write_json
from research_pipeline.cli import work
from research_pipeline.config import stage_config
from tests.test_final_temporal_data import fixture
from tests.test_variable_clip import config, native
from tools.run_ar_joint import STAGE, donor_map, formal_eval, make_plan, replay
from utils.final_temporal_data import build_manifest


def test_donors_match_history_padding_and_do_not_donate_same_patient():
    keys = [('a',0,48,0),('a',1,48,0),('b',0,48,0),('a',0,30,2),('b',0,30,2),('b',0,31,1),('a',0,8,8)]
    donors = donor_map(keys)
    assert set(donors.values())==set(keys)
    assert all(k[2:]==v[2:] and (k==v or k[0]!=v[0]) for k,v in donors.items())
    assert donors['a',0,30,2]==('b',0,30,2)
    assert donors['a',0,8,8]==('a',0,8,8)


def test_writer_previous_is_not_the_donor_and_first_clip_is_unchanged():
    torch.set_num_threads(1)
    model = joint.Joint(ForwardTemporalMAE(**native()),torch.nn.Linear(24,1),torch.nn.Linear(24,1)).eval()
    clip = torch.rand(1,32,3,16,16)
    _,_,states = model.encode(clip,targets=[(0,16)])
    passed = []
    hook = model.backbone.memory.register_forward_pre_hook(lambda module,args:passed.append(args[1]))
    donor = torch.randn_like(states[0])
    try:
        d,_,s = model.encode(clip,read_states=[(donor,torch.ones(1,1,1,dtype=torch.bool))])
    finally:
        hook.remove()
    ref,_,_ = model.encode(clip)
    torch.testing.assert_close(passed[1],states[0])
    assert not torch.equal(passed[1],donor)
    torch.testing.assert_close(d[:,:16],ref[:,:16],rtol=0,atol=0)
    assert not torch.allclose(d[:,16:],ref[:,16:])
    _,_,seg_only = model.encode(clip,pooling=False,targets=[(0,20)])
    torch.testing.assert_close(seg_only[-1],states[-1],rtol=0,atol=0)


def test_joint_smoke_training_and_shared_task_gradients(tmp_path,monkeypatch):
    fixture(tmp_path)
    m = tmp_path/'train_val.json'; c = tmp_path/'coverage.json'
    write_json(m,build_manifest(tmp_path,max_prefix=0))
    write_json(c,build_manifest(tmp_path,max_prefix=0,minimum_frames=1))
    source = tmp_path/'native.pt'
    model_cfg = native(img_size=112,decoder_embed_dim=192,decoder_depth=4,decoder_num_heads=3,
                       decoder_embed_bias=False,separate_qv_bias=True)
    torch.save(dict(model_state_dict=ForwardTemporalMAE(**model_cfg).state_dict(),config=dict(model=model_cfg)),source)
    data = dict(manifest=str(m),coverage_manifest=str(c))
    recipes = {t:config(t,data) for t in ('ef','seg')}
    cfg = make_plan(config('mae'),recipes,source,root=tmp_path/'result_root',tag='fit',smoke=True,cpu=True)
    cfg['runtime'].update(min_free_gb=0,threads=1)
    cfg['data']['pair_draws']=2
    sc = stage_config(cfg,cfg['stages'][0])
    from tools import run_ar_joint
    with pytest.raises(ValueError,match='cannot open TEST'):
        formal_eval(cfg,None,None,{})
    source_test = run_ar_joint.build_manifest
    def guarded(*a,**kw):
        assert kw.get('splits')!=('test',)
        return source_test(*a,**kw)
    monkeypatch.setattr(run_ar_joint,'build_manifest',guarded)
    exp = joint.build(sc,sc['stage'],str(source),torch.device('cpu'))
    idx = next(i for i,k in enumerate(exp.val.bank.keys) if k[2]==64)
    assert replay(exp,[exp.val[idx]])['shared_trajectory_and_first_clip_invariant']
    stress = exp.calibration_samples(1)
    optim = torch.optim.AdamW(exp.model.parameters(),lr=3e-5)
    exp.loss(stress).backward()
    optim.step(); optim.zero_grad(set_to_none=True)
    for i in (0,1):
        e,s=exp.loss_parts(stress)
        for module in (exp.model.backbone.feature_fusion,exp.model.backbone.memory):
            grad = torch.autograd.grad((e,s)[i],list(module.parameters()),retain_graph=True,allow_unused=True)
            assert any(g is not None and torch.isfinite(g).all() and g.abs().sum()>0 for g in grad)
    work(dict(config=sc,source=str(source)))
    run = layout(sc,STAGE)
    assert verify_done(run['result'])
    last = torch.load(run['ckpt']/'last.pt',weights_only=False)
    assert last['progress']['global_step']==1 and last['progress']['best_epoch']==1
    assert not (layout(sc)['result']/'joint_control'/'test').exists()


def test_shared_windows_do_not_duplicate_encoder_inputs():
    window = dict(key=['patient',7,64],video=torch.zeros(64,3,2,2),pad=0,
                  labels=[dict(view='ef_single',sample_id='ef:0')])
    seg = dict(window,labels=[dict(view='seg',sample_id='seg:5',target_index=49)])
    merged = joint.merge_windows([window,seg,window])
    assert len(merged)==1
    assert [r['sample_id'] for r in next(iter(merged.values()))['labels']]==['ef:0','seg:5']
