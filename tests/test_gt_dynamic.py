from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from scargs.gt_dynamic import GTConfig, GTSystem, read_labeled_cloud


def make_gt(path):
    (path/'gt/part_masks').mkdir(parents=True)
    rng=np.random.default_rng(8)
    points=rng.random((12,3)).astype(np.float32)
    np.save(path/'gt/points.npy',points)
    np.save(path/'gt/colors.npy',rng.random((12,3)))
    np.save(path/'gt/part_masks/door_belong.npy',np.array([True]*8+[False]*4))
    np.save(path/'gt/part_masks/door_dynamic.npy',np.array([True]*4+[False]*8))
    return points


def test_gt_config_is_explicit_and_skips_segmentation():
    cfg=GTConfig(gt_objects=('door',)).validate()
    assert list(cfg.stages)==['appearance0','appearance1','joint_refine']
    with pytest.raises(ValueError):
        GTConfig(gt_objects=('door',),use_vlm=True).validate()
    with pytest.raises(ValueError):
        GTConfig(gt_objects=('door',),mode='paper').validate()


def test_exact_gt_points_and_dynamic_only_samples_without_joint_truth(tmp_path,monkeypatch):
    points=make_gt(tmp_path)
    original=np.load
    def load(path,*a,**kw):
        assert Path(path).name!='hinges.json'
        return original(path,*a,**kw)
    monkeypatch.setattr(np,'load',load)
    cfg=GTConfig(gt_objects=('door',),device='cpu').validate()
    model=GTSystem.from_gt(cfg,SimpleNamespace(state_dirs=[tmp_path,tmp_path],data_fingerprint='gt-test'))
    assert torch.equal(model.banks[0].xyz,torch.tensor(points))
    x0,w0,x1,w1=model.dynamic_samples(0)
    assert torch.equal(x0,torch.tensor(points[:4])) and torch.equal(x1,x0)
    assert torch.equal(w0,torch.ones(4)) and torch.equal(w1,w0)


def test_gt_masks_must_be_valid_subsets(tmp_path):
    make_gt(tmp_path)
    np.save(tmp_path/'gt/part_masks/door_dynamic.npy',np.ones(12,bool))
    with pytest.raises(ValueError,match='subset'):
        read_labeled_cloud(tmp_path,('door',),6)


def test_dynamic_only_adam_step_keeps_static_attributes_exact(tmp_path):
    make_gt(tmp_path)
    cfg=GTConfig(gt_objects=('door',),device='cpu').validate()
    model=GTSystem.from_gt(cfg,SimpleNamespace(state_dirs=[tmp_path,tmp_path],data_fingerprint='gt-test'))
    # Fresh Adam state, as established at the actual warmup/refinement boundary.
    opts=model.make_optimizers()
    bank=model.banks[0]
    old=bank.xyz.detach().clone()
    bank.xyz.square().sum().backward()
    model.mask_static_gradients()
    opts['gaussians'].step()
    assert torch.equal(bank.xyz[4:],old[4:])
    assert not torch.equal(bank.xyz[:4],old[:4])
