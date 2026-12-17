import math
import torch
from scargs.geometry import (
    axis_quaternion,
    make_dq,
    dq_apply,
    normalize_dq,
    qapply,
    DQJoints,
    weighted_chamfer,
    cross_static,
    fit_joint,
)
from scargs.config import SCARConfig

torch.set_num_threads(2)


def test_dq_inverse_and_study_condition():
    q = axis_quaternion(torch.tensor([0.0, 0.0, 1.0]), torch.tensor(math.pi / 2))
    q, d = make_dq(q, torch.tensor([1.0, 2.0, 3.0]))
    p = torch.tensor([[1.0, 0.0, 0.0], [3.0, -2.0, 5.0]])
    moved = dq_apply(q, d, p)
    assert torch.allclose(moved[0], torch.tensor([1.0, 3.0, 3.0]), atol=1e-5)
    assert torch.allclose(dq_apply(q, d, moved, inverse=True), p, atol=1e-5)
    qr, qd = normalize_dq(q * 3, d * 3 + q * 2)
    assert abs(qr.dot(qd)) < 1e-6
    assert torch.allclose(dq_apply(qr, qd, p), moved, atol=1e-5)


def test_dq_joint_rotation_interpolation_follows_arc():
    joints = DQJoints(2)
    pivot = torch.tensor([2.0, 0.0, 0.0])
    q = axis_quaternion(torch.tensor([0.0, 0.0, 1.0]), torch.tensor(math.pi / 2))
    qr, qd = make_dq(q, pivot - qapply(q, pivot))
    with torch.no_grad():
        joints.real[0].copy_(qr)
        joints.dual[0].copy_(qd)
        joints.types[0] = 1
        joints.active[0] = True
    p = torch.tensor([3.0, 0.0, 0.0])
    qh, dh = joints.transform(0, 0.5)
    halfway = dq_apply(qh, dh, p)
    assert torch.allclose(halfway, torch.tensor([2 + 2**-0.5, 2**-0.5, 0.0]), atol=1e-5)
    qi, di = joints.transform(0, 0.0)
    assert torch.allclose(dq_apply(qi, di, p), p, atol=1e-5)


def test_weighted_chamfer_chunk_matches_dense_and_gradients():
    torch.manual_seed(1)
    x = torch.randn(9, 3, requires_grad=True)
    y = torch.randn(11, 3, requires_grad=True)
    wx, wy = torch.rand(9) + 0.2, torch.rand(11) + 0.2
    actual = weighted_chamfer(x, wx, y, wy, chunk=3)
    dist = ((x[:, None] - y[None]) ** 2).sum(-1)
    expected = (dist.min(1).values * wx).sum() / wx.sum() + (dist.min(0).values * wy).sum() / wy.sum()
    assert torch.allclose(actual, expected)
    actual.backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()


def test_cross_static_identifies_changed_geometry():
    static = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0]])
    x0 = torch.cat((static, torch.tensor([[2.0, 0.0, 0.0], [2.0, 1.0, 0.0]])))
    x1 = torch.cat((static, torch.tensor([[4.0, 0.0, 0.0], [4.0, 1.0, 0.0]])))
    l0 = torch.nn.Parameter(torch.zeros(5))
    l1 = torch.nn.Parameter(torch.zeros(5))
    opt = torch.optim.Adam([l0, l1], lr=0.2)
    for _ in range(120):
        m0, m1 = l0.sigmoid(), l1.sigmoid()
        loss = cross_static(x0, torch.ones(5), m0, x1, torch.ones(5), m1, chunk=8) + 0.02 * (
            m0.mean() + m1.mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert l0.sigmoid()[:3].max() < 0.1
    assert l0.sigmoid()[3:].min() > 0.9


def test_pca_hypotheses_recover_translation_without_type_prior():
    torch.manual_seed(12)
    x0 = torch.rand(24, 3) * torch.tensor([0.7, 0.4, 0.1])
    x1 = x0 + torch.tensor([0.0, 0.35, 0.0])
    cfg = SCARConfig(axis_steps=80, joint_lr=0.015, chamfer_chunk=64)
    ones = torch.ones(len(x0))
    best, scores = fit_joint(x0, ones, ones, x1, ones, ones, cfg)
    moved = dq_apply(best[2], best[3], x0)
    assert best[1] == 0
    assert (moved - x1).norm(dim=-1).mean() < 0.015


def test_pca_hypotheses_recover_rotation_without_type_prior():
    torch.manual_seed(12)
    x = torch.rand(32, 3) * torch.tensor([0.7, 0.4, 0.1])
    q = axis_quaternion(torch.tensor([0.0, 0.0, 1.0]), torch.tensor(math.radians(70)))
    q, d = make_dq(q, torch.zeros(3))
    y = dq_apply(q, d, x)
    a = torch.ones(len(x))
    best, _ = fit_joint(x, a, a, y, a, a, SCARConfig(axis_steps=150, joint_lr=0.015, chamfer_chunk=64))
    assert best[1] == 1
    assert (dq_apply(best[2], best[3], x) - y).norm(dim=-1).mean() < 0.005
