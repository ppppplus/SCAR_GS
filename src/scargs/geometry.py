"""Differentiable rigid transforms and bounded-memory geometric losses (wxyz quaternions)."""

import math
import torch
from torch import nn
from torch.nn import functional as F


def qmul(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    av, bv = torch.broadcast_tensors(av, bv)
    return torch.cat(
        (aw * bw - (av * bv).sum(-1, keepdim=True), aw * bv + bw * av + torch.cross(av, bv, dim=-1)), -1
    )


def qconj(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def qapply(q, p):
    q = F.normalize(q, dim=-1)
    v, p = torch.broadcast_tensors(q[..., 1:], p)
    t = 2 * torch.cross(v, p, dim=-1)
    return p + q[..., :1] * t + torch.cross(v, t, dim=-1)


def axis_quaternion(axis, angle):
    axis = F.normalize(axis, dim=-1)
    return torch.cat((torch.cos(angle[..., None] / 2), axis * torch.sin(angle[..., None] / 2)), -1)


def rotation_matrix(q):
    eye = torch.eye(3, dtype=q.dtype, device=q.device)
    return qapply(q[..., None, :], eye).transpose(-1, -2)


def normalize_dq(real, dual):
    norm = real.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    real, dual = real / norm, dual / norm
    dual = dual - real * (real * dual).sum(-1, keepdim=True)
    return real, dual


def make_dq(q, t):
    q = F.normalize(q, dim=-1)
    return q, 0.5 * qmul(torch.cat((torch.zeros_like(t[..., :1]), t), -1), q)


def dq_translation(q, d):
    q, d = normalize_dq(q, d)
    return 2 * qmul(d, qconj(q))[..., 1:]


def dq_apply(q, d, p, inverse=False):
    q, d = normalize_dq(q, d)
    t = dq_translation(q, d)
    return qapply(qconj(q), p - t) if inverse else qapply(q, p) + t


def nearest_sq(x, y, chunk=512):
    if not len(x) or not len(y):
        raise ValueError("Chamfer needs two nonempty clouds")
    # Fixed-memory exact nearest-neighbor distances, differentiable in both clouds.
    chunks = []
    for a in x.split(chunk):
        best = None
        for b in y.split(chunk):
            d = ((a[:, None] - b[None]) ** 2).sum(-1).min(-1).values
            best = d if best is None else torch.minimum(best, d)
        chunks.append(best)
    return torch.cat(chunks)


def weighted_chamfer(x, wx, y, wy, chunk=512, threshold=0.01):
    wx, wy = wx.reshape(-1), wy.reshape(-1)
    mx, my = wx.detach() > threshold, wy.detach() > threshold
    if not mx.any() or not my.any():
        # Empty support is a failed proposal; no misleading zero-loss optimum.
        return (wx.sum() + wy.sum() + x.sum() + y.sum()) * 0 + 1.0
    dx = nearest_sq(x, y[my], chunk)
    dy = nearest_sq(y, x[mx], chunk)
    return (dx * wx).sum() / wx.sum().clamp_min(1e-8) + (dy * wy).sum() / wy.sum().clamp_min(1e-8)


def cross_static(x0, a0, m0, x1, a1, m1, chunk=512, cross=True):
    if not cross:
        return weighted_chamfer(x0, a0 * (1 - m0), x1, a1 * (1 - m1), chunk)
    return weighted_chamfer(
        x0, a0, torch.cat((x0, x1)), torch.cat((a0, a1 * (1 - m1))), chunk
    ) + weighted_chamfer(x1, a1, torch.cat((x1, x0)), torch.cat((a1, a0 * (1 - m0))), chunk)


def cross_mobile(x0, a0, m0, x1, a1, m1, q, d, chunk=512, cross=True):
    y01, y10 = dq_apply(q, d, x0), dq_apply(q, d, x1, inverse=True)
    if not cross:
        return weighted_chamfer(y01, a0 * m0, x1, a1 * m1, chunk)
    y0 = torch.cat((x0, x1, y10))
    y1 = torch.cat((x1, x0, y01))
    w0 = torch.cat((a0, a1 * (1 - m1), a1 * m1))
    w1 = torch.cat((a1, a0 * (1 - m0), a0 * m0))
    return weighted_chamfer(x0, a0, y0, w0, chunk) + weighted_chamfer(x1, a1, y1, w1, chunk)


def pca_axes(points, weights):
    weights = weights / weights.sum().clamp_min(1e-8)
    center = (points * weights[:, None]).sum(0)
    centered = points - center
    covariance = (centered * weights[:, None]).T @ centered
    _, vectors = torch.linalg.eigh(covariance)
    return center, vectors.T.flip(0)


class DQJoints(nn.Module):
    """Unit-DQ transforms; joint types are learned upstream, never supplied by GT."""

    def __init__(self, capacity):
        super().__init__()
        real = torch.zeros(capacity, 4)
        real[:, 0] = 1
        self.real = nn.Parameter(real)
        self.dual = nn.Parameter(torch.zeros(capacity, 4))
        self.register_buffer("active", torch.zeros(capacity, dtype=torch.bool))
        self.register_buffer(
            "types", torch.full((capacity,), -1, dtype=torch.long)
        )  # 0 prismatic, 1 revolute

    def transform(self, j, progress=1.0):
        q, d = normalize_dq(self.real[j], self.dual[j])
        sign = torch.where(q[..., :1] < 0, -1.0, 1.0)
        q, d = q * sign, d * sign
        t = dq_translation(q, d)
        if self.types[j] == 0:
            ident = torch.cat((torch.ones_like(q[:1]), torch.zeros_like(q[1:])))
            return make_dq(ident, t * progress)
        # Pure revolute projection removes axial translation (screw pitch).
        vnorm = q[1:].norm().clamp_min(1e-8)
        axis = q[1:] / vnorm
        t = t - axis * (axis * t).sum()
        if isinstance(progress, (float, int)) and progress == 1.0:
            return make_dq(q, t)
        angle = 2 * torch.atan2(vnorm, q[0])
        R = rotation_matrix(q)
        # A + aa^T is invertible away from zero angle and fixes the axis-point gauge.
        A = torch.eye(3, device=q.device) - R + axis[:, None] * axis[None, :]
        pivot = torch.linalg.solve(A + torch.eye(3, device=q.device) * 1e-7, t)
        qp = axis_quaternion(axis, angle * progress)
        return make_dq(qp, pivot - qapply(qp, pivot))

    def export(self):
        result = []
        for j in torch.where(self.active)[0].tolist():
            q, d = self.transform(j)
            t = dq_translation(q, d)
            angle = 2 * torch.atan2(q[1:].norm(), q[0])
            if self.types[j] == 0:
                axis = F.normalize(t, dim=0)
                item = {
                    "type": "prismatic",
                    "distance_m": t.norm().item(),
                    "axis": axis.tolist(),
                    "pivot": None,
                }
            else:
                axis = F.normalize(q[1:], dim=0)
                R = rotation_matrix(q)
                A = torch.eye(3, device=q.device) - R + torch.outer(axis, axis)
                pivot = torch.linalg.solve(A + torch.eye(3, device=q.device) * 1e-7, t)
                item = {
                    "type": "revolute",
                    "angle_rad": angle.item(),
                    "angle_deg": math.degrees(angle.item()),
                    "axis": axis.tolist(),
                    "pivot": pivot.tolist(),
                }
            result.append({"part_id": j, **item, "dq_real": q.tolist(), "dq_dual": d.tolist()})
        return result


def fit_joint(x0, a0, m0, x1, a1, m1, cfg):
    """Motion-weighted PCA hypotheses, both signs and both types. Lower loss wins.

    Type comparison is an explicit engineering choice where the paper does not prescribe a threshold.
    """
    center, axes = pca_axes(x0, m0 * a0)
    candidates = []
    for kind in (0, 1):
        for axis in axes:
            for angle_deg in cfg.axis_angles_deg if kind else (0.0,):
                direction = nn.Parameter(axis.clone())
                pivot = nn.Parameter(center.clone())
                amount = nn.Parameter(
                    x0.new_tensor(
                        math.radians(angle_deg)
                        if kind
                        else (
                            (x1 * m1[:, None]).sum(0) / m1.sum().clamp_min(1e-8)
                            - (x0 * m0[:, None]).sum(0) / m0.sum().clamp_min(1e-8)
                        )
                        .dot(axis)
                        .item()
                    )
                )
                optimizer = torch.optim.Adam([direction, pivot, amount], lr=cfg.joint_lr)
                for _ in range(cfg.axis_steps):
                    q = axis_quaternion(direction, amount if kind else amount * 0)
                    t = pivot - qapply(q, pivot) if kind else F.normalize(direction, dim=0) * amount
                    q, d = make_dq(q, t)
                    loss = cross_mobile(
                        x0, a0, m0, x1, a1, m1, q, d, cfg.chamfer_chunk, cfg.cross_augmentation
                    )
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                with torch.no_grad():
                    q = axis_quaternion(direction, amount if kind else amount * 0)
                    t = pivot - qapply(q, pivot) if kind else F.normalize(direction, dim=0) * amount
                    q, d = make_dq(q, t)
                    score = cross_mobile(
                        x0, a0, m0, x1, a1, m1, q, d, cfg.chamfer_chunk, cfg.cross_augmentation
                    ).item()
                    candidates.append((score, kind, q.detach(), d.detach()))
    best = min(candidates, key=lambda c: c[0])
    return best, [{"loss": c[0], "type": "revolute" if c[1] else "prismatic"} for c in candidates]
