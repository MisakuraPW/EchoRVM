import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.forward_temporal_mae import ForwardTemporalMAE
from models.variable_clip import (LengthPolicy, credit_loss, fixed_partition, fold_tail, frame_targets,
                                  permute_paths, random_partition, rollout, segment)
from research_pipeline.artifacts import layout, verify_done, write_json
from research_pipeline.cli import execute, work
from research_pipeline.config import DEFAULTS
from research_pipeline.ssl_data import build_ssl_manifest
from research_pipeline.variable_clip import VariableTask, real_window
from tools.run_variable_clip import build_plan, read
from utils.final_temporal_data import build_manifest
from utils.final_temporal_execution import encode_window


def native(**kw):
    result = dict(img_size=16,patch_size=8,local_frames=16,clip_count=4,embed_dim=24,depth=7,num_heads=3,
                  decoder_embed_dim=24,decoder_depth=1,decoder_num_heads=3,tubelet_size=2,in_chans=3,
                  memory_mode='global',memory_compression='mean',frame_readout='repeat',mask_ratio=.5,
                  norm_pix_loss=True,reconstruction_recent_frames=64,forward_variant='mid_read',read_after_block=6,
                  position_embedding='flat_sinusoid')
    result.update(kw)
    return result


@pytest.fixture
def model():
    torch.set_num_threads(1)
    torch.manual_seed(717)
    result = ForwardTemporalMAE(**native()).eval()
    result.variable_flat_position = True
    return result


def test_fixed_replay_features_state_task_output_and_reconstruction(model):
    video = torch.rand(2,64,3,16,16)
    visible = torch.tensor([[0,3],[1,2]])
    mask = torch.ones(2,4,dtype=torch.bool).scatter(1,visible,False)
    masks = mask[:,None,None].expand(-1,4,8,-1).reshape(2,4,32)
    with torch.no_grad():
        old = encode_window(model,video,0,64,[7,39]); old_ssl = model(video,masks=masks)
        new = rollout(model,list(video),[(16,)*4]*2)
        seg = rollout(model,list(video),[(16,)*4]*2,task='seg',targets=[(7,),(39,)])
        ssl = rollout(model,list(video),[(16,)*4]*2,visibility=visible)
        sequence = torch.stack([r['features'] for r in new])
        kwargs = dict(rtol=1e-5,atol=2e-6)
        torch.testing.assert_close(sequence,old['sequences']['final'],**kwargs)
        torch.testing.assert_close(torch.cat([r['state'] for r in new]),old['final_state'],**kwargs)
        assert all(r['reads']==3 for r in new)
        torch.testing.assert_close(torch.stack([r['target_maps'][t] for r,t in zip(seg,(7,39))]),old['maps']['final'],**kwargs)
        torch.testing.assert_close(torch.stack([r['loss'] for r in ssl]).mean(),old_ssl['loss'],**kwargs)
        from models.ef_readout import TemporalEFReadout
        head = TemporalEFReadout(model.embed_dim).eval()
        torch.testing.assert_close(head(sequence,0),head(old['sequences']['final'],0),**kwargs)


def test_odd_mapping_window_target_weight_and_state(model):
    x = torch.rand(1,64,3,16,16)
    path = (3,4,20,7,8,16,6)
    v = torch.tensor([[0,2]])
    with torch.no_grad():
        short = rollout(model,[x[0,:9]],[(3,5,1)],task='seg',targets=[(2,7,8)])[0]
        assert short['target_actions']=={2:0,7:1,8:2}
        record = rollout(model,list(x),[path])[0]
        assert record['features'].shape==(64,24) and record['reads']==6
        target = frame_targets(model,x)
        start, state, errors = 0,None,[]
        for n in path:
            _,state,pred = segment(model,x[:,start:start+n],state,v)
            errors.append((pred-target[:,start:start+n]).square()[:,:, [1,3],:].flatten())
            start += n
        result = rollout(model,list(x),[path],visibility=v)[0]
        torch.testing.assert_close(result['loss'],torch.cat(errors).mean())
        assert frame_targets(model,x[:,:1]).shape[1]==1
        state_calls = []
        hook = model.memory.register_forward_pre_hook(lambda _,args: state_calls.append(args[0]))
        tokens,_,_ = segment(model,x[:,:3],None)
        hook.remove()
        expected = (2*tokens[:,0].mean(1)+tokens[:,1].mean(1))/3
        torch.testing.assert_close(expected,state_calls[0][:,0])


def test_bucket_gradient_and_window_reset(model):
    path = [(5,1,4),(3,3,4)]
    source = torch.rand(2,10,3,16,16)
    outputs = []
    for bucket in (True,False):
        video = source.clone().requires_grad_()
        records = rollout(model,list(video),path,bucket=bucket)
        tail = torch.stack([r['features'][-1] for r in records])
        grad = torch.autograd.grad(tail[:,0].sum(),(video,model.memory.update_x.weight))
        assert torch.all(grad[0][:,:3].abs().sum((1,2,3,4))>0)
        outputs.append((tail.detach(),*grad))
    for a,b in zip(*outputs):
        torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-6)
    alone = rollout(model,[source[1]],path[1:])[0]
    batched = rollout(model,list(source),path)[1]
    torch.testing.assert_close(alone['state'],batched['state'])


def test_policy_prefix_causality_tail_and_credit(model):
    p = LengthPolicy(24,64)
    video = torch.rand(1,33,3,16,16)
    assert rollout(model,list(video),['argmax'],policy=p)[0]['lengths']==[16,16,1]
    with torch.no_grad():
        p.out.weight.normal_(std=.15)
    arguments = dict(policy=p,policy_grad=True,generators=[torch.Generator().manual_seed(111)])
    a = rollout(model,list(video),['sample'],**arguments)[0]
    changed = video.clone(); changed[:,a['lengths'][0]:] += 1
    arguments['generators'][0].manual_seed(111)
    b = rollout(model,list(changed),['sample'],**arguments)[0]
    assert a['lengths'][0]==b['lengths'][0]
    torch.testing.assert_close(a['logs'][0],b['logs'][0])
    logits = torch.tensor([.3,.1,.8,.5],requires_grad=True)
    folded = fold_tail(logits,2)
    torch.testing.assert_close(folded.exp(),torch.stack((logits.softmax(0)[0],logits.softmax(0)[1:].sum())))
    assert fold_tail(logits,1).item()==0
    original = logits.softmax(0)[0].item()
    term,_ = credit_loss(torch.tensor(0.),torch.tensor(1.),[logits.log_softmax(0)[0]], [0],1.)
    updated = logits.detach()-.1*torch.autograd.grad(term,logits)[0]
    assert updated.softmax(0)[0].item()>original
    logs = [torch.tensor(0.,requires_grad=True) for _ in range(4)]
    term,_ = credit_loss(torch.tensor([1.,2.]),torch.zeros(2),logs,[0,2],1.,weights=[1,3])
    gradients = torch.autograd.grad(term,logs)
    torch.testing.assert_close(torch.stack(gradients),torch.tensor([1.75,1.5,1.5,0.]))


def test_permutation_and_boundary_coverage():
    paths = [(1,3),(2,2),(7,)]
    shuffled,donor = permute_paths(['b','a','c'],[4,4,7],paths,42)
    assert shuffled=={'a':(1,3),'b':(2,2),'c':(7,)}
    assert donor=={'a':'b','b':'a','c':'c'}
    rng = np.random.default_rng(42)
    draws = [random_partition(64,32,rng) for _ in range(50)]
    assert all(sum(x)==64 and max(x)<=32 and min(x)>0 for x in draws)
    assert any(x%2 for path in draws for x in path)
    assert len({len(path) for path in draws})>4
    window,target = real_window(dict(video=torch.zeros(16,1,16,16),left_padding_frames=15,target_index=15),
                                'cpu',3)
    assert (len(window),target)==(1,0)


def test_target_identity_and_labels_do_not_feed_the_actor(model):
    from research_pipeline.echo import TemporalTask
    head = TemporalTask(model,'seg','finetune',64,'final',False,hidden=24,heads=3)
    task = VariableTask(head,64,True).eval()
    first = dict(video=torch.rand(33,3,16,16),target_index=2,mask=torch.zeros(16,16),fps=50)
    second = dict(first,target_index=30,mask=torch.ones(16,16))
    torch.nn.init.normal_(task.policy.out.weight,std=.1)
    with torch.no_grad():
        _,a,_ = task([first],['argmax'])
        _,b,_ = task([second],['argmax'])
    assert a[0]['lengths']==b[0]['lengths']
    torch.testing.assert_close(torch.stack(a[0]['logs']),torch.stack(b[0]['logs']))


def config(kind, data=None):
    return dict(copy.deepcopy(DEFAULTS),stage=dict(id=kind,kind=kind,mode='finetune'),
                data=dict(seed=42,recent_frames=64,local_frames=16,max_prefix=0,prefix=0,**(data or {})),
                model=dict(overrides={}))


def test_plan_fixed_matched_budget_and_isolated_validation():
    cfg = build_plan(config('mae'),{k:config(k) for k in ('ef','seg')},'/native.pt',root='/out',tag='test')
    stages = {s['id']:s for s in cfg['stages']}
    assert len(stages)==14
    assert stages['F_ssl']['training']==stages['M_ssl']['training']
    assert stages['M_ssl']['training']['epochs']==40
    assert stages['A_ef']['source']=='@M_ef/final'
    assert stages['J_ef']['source']=='@A_ef/final'
    assert stages['J_ef']['learner_parent']==stages['Mplus_ef']['learner_parent']=='M_ef'
    assert stages['J_ef']['epoch_offset']==stages['Fplus_ef']['epoch_offset']==100
    assert all(stages[f'{a}_ef']['training']['epochs']==20 for a in ('J','Fplus','Mplus'))


def test_synthetic_file_smoke_exercises_pipeline_without_test_labels(tmp_path, monkeypatch):
    # The repository's synthetic video fixture includes an intentionally inaccessible TEST case.
    from tests.test_final_temporal_data import fixture
    fixture(tmp_path)
    np.save(tmp_path/'npy'/'sealed.npy',np.zeros((200,112,112),np.uint8))
    common = build_manifest(tmp_path,max_prefix=0)
    full = build_manifest(tmp_path,max_prefix=0,minimum_frames=1)
    for name,value in [('common',common),('full',full),('ssl',build_ssl_manifest(tmp_path,local_frames=16,recent_frames=64,max_prefix=0))]:
        write_json(tmp_path/f'{name}.json',value)
    data = dict(manifest=str(tmp_path/'common.json'),ssl_manifest=str(tmp_path/'ssl.json'))
    cfg_model = native(img_size=112,decoder_embed_dim=192,decoder_depth=4,decoder_num_heads=3,
                       decoder_embed_bias=False,separate_qv_bias=True)
    source = tmp_path/'ssl400.pt'
    torch.save(dict(model_state_dict=ForwardTemporalMAE(**cfg_model).state_dict(),
                    config=dict(model=cfg_model),epoch=400),source)
    tasks = {k:config(k,data) for k in ('ef','seg')}
    tasks['seg']['data']['coverage_manifest'] = str(tmp_path/'full.json')
    cfg = build_plan(config('mae',data),tasks,str(source),root=tmp_path/'out',tag='fixture',cap=16,smoke=True,cpu=True)
    for stage in cfg['stages']:
        stage['runtime'].update(min_free_gb=0,threads=1)
        stage['data'].update(limit_train=1,limit_val=1)
    def worker(command,**kwargs):
        work(read(command[-1]))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr('research_pipeline.cli.subprocess.run',worker)
    execute(cfg)
    out = layout(cfg)['result']
    assert all(verify_done(out/stage['id']) for stage in cfg['stages'])
    assert not out.with_name(out.name+'_test').exists()
    assert read(out/'J_seg'/'summary.json')['selected_epoch']==1
    actor = torch.load(layout(cfg,'A_ef')['ckpt']/'last.pt',weights_only=False)
    final = torch.load(layout(cfg,'J_ef')['ckpt']/'last.pt',weights_only=False)
    assert actor['progress']['global_step']==1
    assert final['adapter_state']['actor_steps']==2
    assert final['adapter_state']['prior_learner_steps']==1
    learner = torch.load(layout(cfg,'M_ef')['ckpt']/'final.pt',weights_only=False)['model']
    for key,value in learner.items():
        torch.testing.assert_close(value,actor['model'][key],atol=0,rtol=0)
    from research_pipeline.variable_clip_eval import audits
    audits(cfg,out/'variable_clip_control')
    assert verify_done(out/'variable_clip_control'/'J_seg')
    from tools import evaluate_patch8_test
    monkeypatch.setattr('sys.argv',['evaluate_patch8_test','--root',str(tmp_path/'out'),
                                   '--tag','fixture_smoke','--stages','J_ef'])
    def no_test(*args,**kwargs):
        pytest.fail('A smoke checkpoint attempted to open TEST')
    monkeypatch.setattr('utils.final_temporal_data.build_manifest',no_test)
    with pytest.raises(ValueError,match='cannot open formal TEST'):
        evaluate_patch8_test.main()
