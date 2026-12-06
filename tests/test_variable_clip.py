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
from research_pipeline.echo import IdentifiedDataset
from research_pipeline.variable_clip import VariableExperiment, VariableTask, real_window
from tools.run_variable_clip import AR_SSL400, build_plan, build_policy_plan, read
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


def test_default_plan_is_m_only_and_keeps_ft_patience():
    cfg = build_plan(config('mae'),{k:config(k) for k in ('ef','seg')},'/native.pt',root='/out',tag='test')
    stages = {s['id']:s for s in cfg['stages']}
    assert list(stages)==['M_ssl','M_ef','M_seg']
    assert stages['M_ssl']['training']['epochs']==40
    assert stages['M_ssl']['training']['patience'] is None
    for task in ('ef','seg'):
        spec = stages[f'M_{task}']
        assert spec['source']=='@M_ssl/final'
        assert (spec['partition'],spec['eval_partition'],spec['compare_variable'])==('random',16,True)
        assert spec['training']['patience']==10
    assert AR_SSL400=='b2a06c2f7f8f61b58089053906aebecb4525c1f71309969c2fe3ce85cacfcecb'


def test_autotune_stress_accepts_raw_calibration_windows(model):
    sample = dict(video=torch.rand(17,3,16,16),record_index=0,target_index=-1,prefix_frames=0)
    raw = SimpleNamespace(epoch=SimpleNamespace(value=0),calibration_samples=lambda batch:[sample]*batch)
    labeled = IdentifiedDataset(raw,'train')
    exp = VariableExperiment(model,labeled,labeled,'mae',{},True,False)
    exp.phase, exp.mode, exp.cap, exp.seed = 'learner','random',32,42
    batch = exp.calibration_samples(2)
    assert [s['sample_id'] for s in batch]==['calibration:0','calibration:1']
    assert 'sample_id' not in sample
    exp.train_mode()
    loss = exp.stress_loss(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.patch_embed.proj.weight.grad.abs().sum() > 0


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
    assert not (out/'A_ef').exists()
    assert not out.with_name(out.name+'_test').exists()
    # Opt-in policy can continue from a durable, early-stopped M state.
    m_last = layout(cfg,'M_ef')['ckpt']/'last.pt'
    stopped = torch.load(m_last,weights_only=False)
    stopped['progress']['stopped'] = True
    torch.save(stopped,m_last)
    policy = build_policy_plan(cfg)
    assert [s['id'] for s in policy['stages']]==['A_ef','J_ef','A_seg','J_seg']
    execute(policy)
    policy_out = layout(policy)['result']
    assert read(policy_out/'J_seg'/'summary.json')['selected_epoch']==1
    actor = torch.load(layout(policy,'A_ef')['ckpt']/'last.pt',weights_only=False)
    final = torch.load(layout(policy,'J_ef')['ckpt']/'last.pt',weights_only=False)
    assert actor['progress']['global_step']==1
    assert final['adapter_state']['actor_steps']==2
    assert final['adapter_state']['prior_learner_steps']==1
    learner = torch.load(layout(cfg,'M_ef')['ckpt']/'final.pt',weights_only=False)['model']
    for key,value in learner.items():
        torch.testing.assert_close(value,actor['model'][key],atol=0,rtol=0)
    from tools import evaluate_patch8_test
    args = ['evaluate_patch8_test','--root',str(tmp_path/'out'),'--data-root',str(tmp_path),
            '--tag','fixture_smoke','--stages','M_ef','M_seg']
    monkeypatch.setattr('sys.argv',args+['--split','val_full'])
    evaluate_patch8_test.main()
    monkeypatch.setattr('sys.argv',args+['--split','val_full','--partition-variant','random'])
    evaluate_patch8_test.main()
    val_dir = out.with_name(out.name+'_val_full')
    from research_pipeline.variable_clip_eval import frame_coverage
    for arm in ('M_ef','M_seg'):
        a, b = val_dir/arm, val_dir/'partition_random'/arm
        assert verify_done(a) and verify_done(b)
        assert read(a/'summary.json')['checkpoint_sha256']==read(b/'summary.json')['checkpoint_sha256']
        assert frame_coverage(read(a/'observations.json'))==frame_coverage(read(b/'observations.json'))
    assert (val_dir/'partition_random'/'M_ef'/'multiwindow.json').exists()
    from tools.run_variable_clip_ef_policy import build_plan as ef_policy_plan, replay
    parent = read(out/'M_ef'/'summary.json')
    endpoint = layout(cfg,'M_ef')['ckpt']/parent['best_file']
    je = ef_policy_plan(cfg,endpoint,parent,tag='ef_only',smoke=True)
    assert [s['id'] for s in je['stages']]==['A_ef','J_ef']
    assert je['stages'][1]['fresh_learner_optimizer'] and 'learner_state' not in je['stages'][1]
    assert replay(read(out/'M_ef'/'request.json'),je,endpoint)['max_replay_error_pp']=={'train':0.,'val':0.}
    execute(je)
    jroot = layout(je)['result']
    warm = torch.load(layout(je,'A_ef')['ckpt']/'last.pt',weights_only=False)
    joint = torch.load(layout(je,'J_ef')['ckpt']/'last.pt',weights_only=False)
    assert warm['progress']['global_step']==2 and joint['progress']['global_step']==2
    assert joint['adapter_state']['prior_learner_steps']==0
    assert joint['adapter_state']['actor_steps']==4
    assert any(not torch.equal(v,joint['model'][k]) for k,v in warm['model'].items() if k.startswith('backbone.'))
    assert any(not torch.equal(v,joint['model'][k]) for k,v in warm['model'].items() if k.startswith('policy.'))
    jargs = ['evaluate_patch8_test','--root',str(tmp_path/'out'),'--data-root',str(tmp_path),
             '--tag','ef_only_smoke','--stages','J_ef','--split','val_full']
    for variant in ([],['--partition-variant','fixed16'],['--partition-variant','permuted']):
        monkeypatch.setattr('sys.argv',jargs+variant)
        evaluate_patch8_test.main()
    jval = jroot.with_name(jroot.name+'_val_full')
    assert verify_done(jval/'partition_permuted'/'J_ef')
    assert (jval/'J_ef'/'multiwindow.json').is_file()
    assert not (jval/'partition_fixed16'/'J_ef'/'multiwindow.json').exists()
    monkeypatch.setattr('sys.argv',args+['--partition-variant','random'])
    def no_test(*args,**kwargs):
        pytest.fail('A smoke checkpoint attempted to open TEST')
    monkeypatch.setattr('utils.final_temporal_data.build_manifest',no_test)
    with pytest.raises(ValueError,match='cannot open formal TEST'):
        evaluate_patch8_test.main()


def test_ef_only_policy_plan_locks_joint_schedule():
    from tools.run_variable_clip_ef_policy import build_plan as ef_policy_plan
    parent = build_plan(config('mae'),{k:config(k) for k in ('ef','seg')},'/native.pt',root='/out',tag='M')
    selected = dict(epoch=29,selected_epoch=19,best_file='best.pt',checkpoints={'best.pt':{'sha256':'lock'}})
    for budget, passes in ((8,[0,4]),(12,[0,4,8])):
        cfg = ef_policy_plan(parent,Path('/best.pt'),selected,tag='J',joint_epochs=budget)
        a,j = cfg['stages']
        assert a['epoch_offset']==29 and j['epoch_offset']==31
        assert j['training']['epochs']==budget and j['joint_actor_epochs']==passes
        assert j['training']['min_delta']==0 and j['training']['select_from_epoch']==1
        assert j['eval_partition']=='argmax' and j['training']['effective_batch']==32
    with pytest.raises(ValueError,match='Lock either'):
        ef_policy_plan(parent,Path('/best.pt'),selected,tag='J',joint_epochs=9)


def test_m_report_reuses_baseline_without_f_or_old_task_weights(tmp_path, monkeypatch):
    import csv

    from research_pipeline import variable_clip_eval as evaluation
    from research_pipeline.artifacts import mark_done

    cfg = build_plan(config('mae'),{k:config(k) for k in ('ef','seg')},'/native.pt',root=tmp_path,tag='M')
    root = layout(cfg)['result']
    control = root/'variable_clip_control'
    lock = dict(checkpoints={f'M_{k}':dict(epoch=3,sha256=k) for k in ('ef','seg')})
    write_json(control/'inference_lock.json',lock)
    for task in ('ef','seg'):
        rows = [dict(sample_id='one',patient='p',source_frame_ids=[8,9],target=25.,source_frame='9',
                     target_position=1,target_pixels=100)]
        patients = [dict(patient='p',absolute_error=1.,dice=.9)]
        metrics = dict(mae_pp=1.,rmse_pp=1.,bias_pp=1.,dice_mean=.9,dice_global_mean=.9,windows=1)
        write_json(root/f'M_{task}'/'summary.json',dict(epoch=13))
        for split in ('val_full','test'):
            parent = root.with_name(root.name+'_'+split)
            for mode, path in ((parent,[2]),(parent/'partition_random',[1,1])):
                d = mode/f'M_{task}'
                r = [dict(rows[0],partition_lengths=path)]
                write_json(d/'summary.json',dict(selected_epoch=3,checkpoint_sha256=task,metrics=metrics))
                write_json(d/'patients.json',patients)
                write_json(d/'observations.json',r)
                files = ['summary.json','patients.json','observations.json']
                if task=='ef':
                    write_json(d/'multiwindow.json',dict(metrics=metrics,patients=patients,observations=r))
                    files += ['multiwindow.json']
                mark_done(d,files)
    def archive(split,task,*unused):
        if task=='seg':
            return None
        old = dict(metrics=dict(mae_pp=2.,rmse_pp=2.,bias_pp=2.,windows=1),evidence='archive',keys=[('p',8,25.)])
        return dict(single=old,five=old)
    monkeypatch.setattr(evaluation,'historical_result',archive)
    evaluation.matched_summary(cfg,control,{k:dict(checkpoint_sha256=k) for k in ('ef','seg')},tmp_path,tmp_path,'AR')
    result = read(control/'comparison.json')['test']
    ef = result['M_ef']['endpoints']['five']
    assert ef['AR400']['matched_population'] and ef['variable_path_change_rate']==1
    assert ef['descriptive_minus_AR400']['variable_q']['mae_pp']==-1
    assert result['M_seg']['endpoints']['single']['AR400']['status']=='archived observation files unavailable'
    with (control/'comparison.csv').open(encoding='utf-8-sig', newline='') as fp:
        rows = list(csv.DictReader(fp))
    assert {r['window_mode'] for r in rows} == {'single', 'five'}
    assert {r['windows'] for r in rows} == {'1'}
