from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from research_pipeline.mt_observe import (FIXED, Observer, action_index, build_bank, cuts, describe,
                                          donors_for, expected_cost, target_eligible, task_scales)
from tools.run_mt_observe import controls, fit, observations, train_cost
from utils.final_temporal_data import build_manifest


def test_real_frame_budget_and_unaffected_targets():
    assert [cuts(64,a) for a in range(3)]==[(16,8,24,16),(16,16,16,16),(16,24,8,16)]
    for n in range(1,65):
        paths = [cuts(n,a) for a in range(3)]
        assert all(sum(x)==n and min(x)>0 for x in paths)
        if n<48:
            assert paths[0]==paths[1]==paths[2]
            assert not target_eligible(n,n-1)
        else:
            assert all(x[0]==16 for x in paths)
            assert not target_eligible(n,15)
            assert target_eligible(n,16) and target_eligible(n,n-1)
    assert action_index(torch.zeros(1,3)).item()==FIXED


def test_derangement_preserves_lengths_and_disallows_same_patient():
    keys = [('a',j,64) for j in range(7)]+[('b',2,64),('c',1,64),('d',0,53),('e',0,53),('d',1,40)]
    swap = donors_for(keys,42)
    assert Counter(swap.values())==Counter(keys)
    assert all(k[2]==v[2] and (k==v or k[0]!=v[0]) for k,v in swap.items())
    assert swap['d',1,40]==('d',1,40)
    assert swap['d',0,53]==('e',0,53)
    assert swap==donors_for(reversed(keys),42)


def test_prefix_and_motion_never_include_future_or_annotations(monkeypatch):
    import research_pipeline.mt_observe as module
    def encode(_model, clip, past):
        assert len(clip[0])==16 and past is None
        return None, clip.mean((1,2,3,4))[:,None,None].expand(-1,1,8), None
    monkeypatch.setattr(module,'segment',encode)
    x = torch.rand(1,64,3,112,112)
    model = Observer(8).eval()
    s,m = describe(None,x[:,:24])
    y = x.clone()
    y[:,24:] = 0
    t,n = describe(None,y[:,:24])
    torch.testing.assert_close(s,t,rtol=0,atol=0)
    torch.testing.assert_close(model(s,m),model(t,n),rtol=0,atol=0)
    with pytest.raises(ValueError,match='first 24'):
        describe(None,x)


def test_cuda_collation_list_keys_survive_descriptors_and_scoring(monkeypatch):
    from tools import run_mt_observe as mt
    frozen = object.__new__(mt.Frozen)
    frozen.device = torch.device('cpu')
    frozen.cfg = {'runtime':{'precision':'fp32'}}
    frozen.shared = None
    frozen.task = {'ef':SimpleNamespace(model=None)}
    key = ('p',7,64)
    sample = dict(key=list(key),video=torch.zeros(64,3,112,112),fps=50,
                  labels=[dict(view='ef_single',sample_id='ef_single:0',target=torch.tensor(50.))])
    monkeypatch.setattr(mt,'describe',lambda model,x:(torch.ones(len(x),8),torch.ones(len(x),8,16,16)))
    def fake_cost(model,exp,samples,actions,task,boundaries):
        assert samples[0]['key']==key and task=='ef' and actions==[1]
        return [dict(cost=2.,possible=True)]
    monkeypatch.setattr(mt,'score_windows',fake_cost)
    got, = frozen.score([sample],{'fixed16':{key:FIXED}})
    assert got['key']==key and got['rows'][0]['action']==FIXED
    assert got['features'][1].dtype==torch.float16


def test_pilot_timed_branch_normalizes_dataloader_keys(monkeypatch):
    from tools import run_mt_observe as mt
    keys = [('p',i,64) for i in range(4)]
    bank = SimpleNamespace(keys=keys)
    frozen = SimpleNamespace(device=torch.device('cpu'),cfg={'runtime':{}})
    def fake_loader(dataset,cfg,selection,training):
        return [[dict(key=list(k)) for k in keys[:2]],[dict(key=list(k)) for k in keys[2:]]]
    calls = []
    def score(batch,routes=None,descriptors=True):
        if routes:
            calls.extend(routes['measured'][r['key']] for r in batch)
    frozen.score = score
    frozen.descriptors = lambda batch: None
    monkeypatch.setattr(mt,'loader',fake_loader)
    selected = mt.pilot(frozen,bank,lambda **kw: None,smoke=True)
    assert selected['selected']==dict(micro_batch=2,num_workers=0)
    assert set(calls)=={0,1,2}


def test_bank_real_input_and_target_identity_match_coverage(tmp_path):
    from tests.test_final_temporal_data import fixture
    from research_pipeline.coverage_repair import CoverageDataset
    fixture(tmp_path)
    common = build_manifest(tmp_path,max_prefix=0)
    full = build_manifest(tmp_path,max_prefix=0,minimum_frames=1)
    bank = build_bank(common,full,'val',42)
    parent = CoverageDataset(full,'val')
    seen = set()
    for sample in bank:
        for item in sample['labels']:
            if item['view']!='seg':
                continue
            index = int(item['sample_id'].split(':')[1]); seen.add(index)
            old = parent[index]
            drop = old.get('left_padding_frames',0)
            assert old['target_index']-drop==item['target_index']
            assert old['target_frame']==item['target_frame']
            torch.testing.assert_close(sample['video'],old['video'][drop:])
            torch.testing.assert_close(item['mask'],old['mask'])
    assert seen==set(range(len(parent)))


def make_row(patient,start=0):
    key = patient,start,64
    rows = []
    for a in range(3):
        ef = ('ef_single','ef_five')
        for view in ef:
            rows.append(dict(view=view,sample_id=patient+view,action=a,possible=True,patient=patient,target=50.,
                             prediction=50.+a,cost=float(a),real_frames=64,lengths=cuts(64,a)))
        rows.append(dict(view='seg',sample_id=patient+'seg',action=a,possible=True,patient=patient,
                         class_id=1,source_frame='50',intersection=8+a,target_pixels=10,predicted_pixels=10,
                         dice=(8+a)/10,cost=(2-a)/10,empty_prediction=False,boundary_failure=False,
                         assd=None,real_frames=64,lengths=cuts(64,a)))
    return dict(key=key, features=(torch.arange(8).float(),torch.rand(8,16,16).half()),rows=rows)


def test_shared_optimizer_ignores_missing_tasks_and_locks_best(tmp_path):
    torch.set_num_threads(1)
    rows = [make_row(str(i)) for i in range(3)]
    train = [train_cost(r) for r in rows]
    train[0]['costs'][0] = None
    train[1]['costs'][1] = None
    assert task_scales(train)==pytest.approx({'ef':1.,'seg':.1})
    logits = torch.zeros(1,3,requires_grad=True)
    loss = expected_cost(logits,torch.tensor([[0.,1.,2.]]),1.)
    grad, = torch.autograd.grad(loss,logits)
    assert grad[0,0]<0 and grad[0,2]>0
    fake = SimpleNamespace(device=torch.device('cpu'),shared=SimpleNamespace(embed_dim=8))
    paths = {k:tmp_path/k for k in ('result','ckpt')}
    steps = []
    def beat(**state):
        steps.append(state)
    # The unit fixture is small; CPU disk reserve is not part of the test.
    import tools.run_mt_observe as mt
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mt,'RESERVE',0)
        model,lock = fit(train,rows,paths,fake,beat,2,42)
        _,again = fit(train,rows,paths,fake,beat,2,42)
    assert lock==again and lock['val_only'] and len(steps)==2
    routes,donors = controls(model,rows,'cpu')
    assert len(donors)==3
    assert Counter(routes['permuted'].values())==Counter(routes['native'].values())
    assert len(observations(rows,routes['native'])['seg'])==3
