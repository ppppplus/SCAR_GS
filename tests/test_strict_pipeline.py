from types import SimpleNamespace
import numpy as np
import pytest
import torch
from scargs.config import SCARConfig
from scargs.system import SCARSystem
from scargs.paper_joints import PaperDQJoints
from scargs.paper_literal import weighted_chamfer_sum
from scargs.geometry import make_dq, axis_quaternion, dq_translation


def config(**kwargs):
    return SCARConfig(
        implementation="paper_strict",
        candidate_mode="object_semantic",
        mode="diagnostic",
        device="cpu",
        static_threshold=0.1,
        mobility_threshold=0.1,
        stages={"reconstruct": 2, "reference": 2, "mobility": 2, "joint_refine": 2},
        **kwargs,
    ).validate()


def model(cfg):
    rng = np.random.default_rng(4)

    def cloud():
        return {
            "xyz": rng.random((40, 3)).astype(np.float32),
            "rgb": rng.random((40, 3)).astype(np.float32),
            "features": rng.random((40, 6)).astype(np.float32),
            "source_ids": np.full(40, -1),
        }

    core = SCARSystem(cfg, SimpleNamespace(data_fingerprint="strict"), [cloud(), cloud()])
    for bank in core.banks:
        bank.parts.fill_(0)
    core.candidates = [{"id": 0}]
    core.candidates_ready.fill_(True)
    core.reference_matched.fill_(True)
    return core


def test_strict_configuration_rejects_extra_stage_and_wrong_threshold():
    cfg = config()
    assert cfg.stage_at(2) == ("reference", 0)
    cfg.mobility_threshold = 0.5
    with pytest.raises(ValueError, match="thresholds"):
        cfg.validate()
    cfg = config()
    cfg.stages = {"reconstruct": 2, "mobility": 2, "mobility_render": 2, "joint_refine": 2}
    with pytest.raises(ValueError, match="Stages"):
        cfg.validate()


def test_strict_motion_uses_full_points_and_only_probability_gradients(tmp_path, monkeypatch):
    cfg = config(geometry_points=4)
    monkeypatch.setattr(cfg, "output_path", lambda: tmp_path)
    core = model(cfg)
    assert len(core.samples(0)[0]) == 40
    _, losses, info = core.training_loss(4, None, core.make_optimizers())
    assert set(losses) == {"static_geometry", "mobility_reg"} and info["frame"] is None
    sum(losses.values()).backward()
    for bank in core.banks:
        assert bank.params["mobility"].grad is not None
        assert all(p.grad is None for k, p in bank.params.items() if k != "mobility")


def test_strict_reference_freezes_canonical_and_final_supervises_only_state_one(tmp_path, monkeypatch):
    import scargs.paper_system as stages

    cfg = config()
    monkeypatch.setattr(cfg, "output_path", lambda: tmp_path)
    core = model(cfg)
    opts = core.make_optimizers()
    core.prepare_stage(2, None, opts)
    assert not core.banks[0].xyz.requires_grad and core.banks[1].xyz.requires_grad
    core.background_completed.fill_(True)
    core.joints_ready.fill_(True)
    frame = SimpleNamespace(key="end", state=1)

    def select(state):
        assert state == 1
        return [frame]

    pair = SimpleNamespace(selected=select, tensor_batch=lambda *a: {})

    def fake_render(attributes, frame, **kwargs):
        assert not kwargs["semantic"]
        return {"info": {}}

    monkeypatch.setattr(stages, "render", fake_render)
    monkeypatch.setattr(
        stages,
        "photometric_loss",
        lambda pred, batch, cfg, features, mask: {
            "rgb": core.banks[0].xyz.sum(),
            "depth": core.banks[0].xyz.sum() * 0,
        },
    )
    _, losses, _ = core.training_loss(6, pair, opts)
    assert set(losses) == {"rgb", "depth"}
    assert core.banks[0].xyz.requires_grad and not core.banks[1].xyz.requires_grad


def test_unit_dq_keeps_rotation_and_axial_translation_even_with_type_annotation():
    joints = PaperDQJoints(1)
    q = axis_quaternion(torch.tensor([0.0, 0.0, 1.0]), torch.tensor(0.6))
    q, d = make_dq(q, torch.tensor([0.1, 0.2, 0.3]))
    with torch.no_grad():
        joints.real[0].copy_(q)
        joints.dual[0].copy_(d)
        joints.types[0] = 0
    actual_q, actual_d = joints.transform(0)
    assert torch.allclose(actual_q, q) and torch.allclose(
        dq_translation(actual_q, actual_d), torch.tensor([0.1, 0.2, 0.3])
    )
    q0, d0 = joints.transform(0, 0.0)
    assert torch.allclose(q0, torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert torch.allclose(dq_translation(q0, d0), torch.zeros(3), atol=1e-6)


def test_exact_kdtree_chamfer_gradients_equal_dense_distance_definition():
    torch.manual_seed(6)
    x = torch.randn(8, 3, dtype=torch.float64, requires_grad=True)
    y = torch.randn(11, 3, dtype=torch.float64, requires_grad=True)
    wx = torch.rand(8, dtype=torch.float64, requires_grad=True)
    wy = torch.rand(11, dtype=torch.float64, requires_grad=True)
    dense = (x[:, None] - y[None]).square().sum(-1)
    expected = (dense.min(1).values * wx).sum() + (dense.min(0).values * wy).sum()
    actual = weighted_chamfer_sum(x, wx, y, wy)
    assert torch.allclose(actual, expected)
    a = torch.autograd.grad(actual, (x, y, wx, wy), retain_graph=True)
    b = torch.autograd.grad(expected, (x, y, wx, wy))
    assert all(torch.allclose(u, v) for u, v in zip(a, b))


@pytest.mark.parametrize("rotating", [False, True])
def test_strict_three_hypotheses_recover_known_rigid_motion(rotating):
    from scargs.paper_joints import fit_paper_joint
    from scargs.geometry import dq_apply

    torch.manual_seed(12)
    torch.set_num_threads(2)
    x = torch.rand(40, 3) * torch.tensor([0.7, 0.4, 0.1])
    q = axis_quaternion(torch.tensor([0.0, 0.0, 1.0]), torch.tensor(1.221730476 if rotating else 0.0))
    q, d = make_dq(q, torch.zeros(3) if rotating else torch.tensor([0.0, 0.35, 0.0]))
    y = dq_apply(q, d, x)
    cfg = config(axis_steps=500, joint_lr=0.015)
    best, rows = fit_paper_joint(x, torch.ones(40), y, torch.ones(40), cfg)
    assert len(rows) == 3 and all(not r["pure_joint_projection"] for r in rows)
    assert (dq_apply(best[2], best[3], x) - y).norm(dim=-1).mean() < 0.02
