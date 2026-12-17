import copy
import numpy as np
import torch
from torch import nn
from scargs.background_completion import merge_static_background, frozen_static_mask
from scargs.gaussians import GaussianBank
from scargs.paper_joints import PaperDQJoints
from scargs.geometry import make_dq


def fixture():
    cloud = dict(xyz=np.array([[0,0,1],[1,0,1],[0,1,1],[1,1,1]], np.float32),
                 rgb=np.full((4,3), .3, np.float32), features=np.zeros((4,2), np.float32),
                 source_ids=np.arange(4))
    model = nn.Module()
    model.banks = nn.ModuleList([GaussianBank(cloud), GaussianBank(cloud)])
    model.register_buffer('background_completed', torch.tensor(False))
    with torch.no_grad():
        model.banks[0].parts[:] = torch.tensor([-1,0,0,-1])
        model.banks[1].parts[:] = torch.tensor([-1,0,1,2])
        model.banks[1].params['mobility'][:] = torch.logit(torch.tensor([.9,.02,.1001,.9]))
        model.banks[1].params['means'] += 2
        model.banks[1].params['sh_rest'] += .1
    return model


def test_union_copies_all_attributes_and_excludes_dynamic_points():
    model = fixture()
    old = copy.deepcopy(model.state_dict())
    result = merge_static_background(model)
    assert result['source_indices'] == [0,1]
    assert result['canonical_count_after'] == 6
    assert model.banks[0].parts.tolist() == [-1,0,0,-1,-1,-1]
    for k,v in model.banks[0].params.items():
        assert torch.equal(v[:4], old['banks.0.params.'+k])
        assert torch.equal(v[4:], old['banks.1.params.'+k][[0,1]])
    for k,v in model.banks[1].state_dict().items():
        assert torch.equal(v, old['banks.1.'+k])
    assert torch.equal(model.banks[0].source_ids[4:], model.banks[1].source_ids[[0,1]])


def test_checkpoint_reload_prevents_duplicate_union(tmp_path):
    model = fixture()
    merge_static_background(model)
    path = tmp_path/'model.pt'
    torch.save(model.state_dict(), path)
    restored = fixture()
    restored.load_state_dict(torch.load(path, weights_only=True))
    before = copy.deepcopy(restored.state_dict())
    record = merge_static_background(restored)
    assert record['already_completed'] and record['added_gaussians'] == 0
    for k,v in restored.state_dict().items():
        assert torch.equal(v, before[k])


def test_merged_background_never_moves_with_joints():
    model = fixture()
    merge_static_background(model)
    joints = PaperDQJoints(3)
    with torch.no_grad():
        joints.active[:] = True
        for j in range(3):
            joints.real[j], joints.dual[j] = make_dq(torch.tensor([1.,0,0,0]),torch.tensor([3.,2.,1.]))
    attrs = model.banks[0].render_attributes(joints, 1., .1)
    assert torch.equal(attrs['means'][4:], model.banks[0].xyz[4:])
    assert frozen_static_mask(model.banks[0], 4).tolist() == [True,False,False,True,False,False]
    assert frozen_static_mask(model.banks[0], 4, False).tolist() == [True,False,False,True,True,True]


def test_union_preserves_adam_moments_and_training_mask():
    model = fixture()
    bank = model.banks[0]
    opt = torch.optim.Adam(bank.parameters(),lr=.01)
    sum(p.square().sum() for p in bank.parameters()).backward()
    opt.step()
    old = {k:copy.deepcopy(opt.state[p]) for k,p in bank.params.items()}
    merge_static_background(model, optimizers=[opt])
    for k,p in bank.params.items():
        assert any(p is q for group in opt.param_groups for q in group['params'])
        assert torch.equal(opt.state[p]['exp_avg'][:4],old[k]['exp_avg'])
        assert torch.count_nonzero(opt.state[p]['exp_avg'][4:]) == 0
    # Final refinement uses a fresh optimizer. Original static points stay fixed.
    opt = torch.optim.Adam(bank.parameters(),lr=.01)
    before = bank.xyz.detach().clone()
    opt.zero_grad()
    bank.xyz.square().sum().backward()
    frozen = frozen_static_mask(bank,4)
    bank.xyz.grad[frozen] = 0
    opt.step()
    assert torch.equal(bank.xyz[frozen],before[frozen])
    assert not torch.equal(bank.xyz[4:],before[4:])


def test_no_static_reference_is_a_safe_idempotent_noop():
    model = fixture()
    with torch.no_grad():
        model.banks[1].parts[:] = 0
        model.banks[1].params['mobility'][:] = 20
    before = [id(p) for p in model.banks[0].parameters()]
    result = merge_static_background(model)
    assert result['added_gaussians'] == 0 and bool(model.background_completed)
    assert before == [id(p) for p in model.banks[0].parameters()]
