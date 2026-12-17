"""Three motion-weighted PCA DQ hypotheses and unprojected unit-DQ rendering."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import (
    DQJoints,
    normalize_dq,
    dq_translation,
    make_dq,
    qapply,
    axis_quaternion,
    rotation_matrix,
    pca_axes,
)
from .paper_literal import motion_consistency


class PaperDQJoints(DQJoints):
    def __init__(self, capacity, annotation_threshold_deg=1.0):
        super().__init__(capacity)
        self.annotation_threshold_deg = annotation_threshold_deg

    def transform(self, j, progress=1.0):
        q, d = normalize_dq(self.real[j], self.dual[j])
        sign = torch.where(q[:1] < 0, -1.0, 1.0)
        q, d = q * sign, d * sign
        if isinstance(progress, (float, int)) and progress == 1.0:
            return q, d  # No prismatic/revolute projection or type constraint.
        t = dq_translation(q, d)
        norm = q[1:].norm()
        if float(norm.detach()) < 1e-7:
            return make_dq(q.new_tensor([1.0, 0.0, 0.0, 0.0]), t * progress)
        axis = q[1:] / norm
        angle = 2 * torch.atan2(norm, q[0])
        pitch_translation = axis.dot(t)
        A = torch.eye(3, device=q.device, dtype=q.dtype) - rotation_matrix(q) + torch.outer(axis, axis)
        pivot = torch.linalg.solve(
            A + torch.eye(3, device=q.device, dtype=q.dtype) * 1e-7, t - axis * pitch_translation
        )
        qp = axis_quaternion(axis, angle * progress)
        return make_dq(qp, pivot - qapply(qp, pivot) + axis * pitch_translation * progress)

    def export(self):
        rows = []
        for j in torch.where(self.active)[0].tolist():
            q, d = self.transform(j)
            t = dq_translation(q, d)
            angle = 2 * torch.atan2(q[1:].norm(), q[0])
            angle_deg = math.degrees(float(angle))
            kind = "prismatic" if angle_deg < self.annotation_threshold_deg else "revolute"
            row = {
                "part_id": j,
                "type": kind,
                "dq_real": q.tolist(),
                "dq_dual": d.tolist(),
                "translation_m": t.tolist(),
                "rotation_deg": angle_deg,
                "type_annotation_source": "repository rotation threshold; annotation only, no optimization constraint",
                "type_annotation_threshold_deg": self.annotation_threshold_deg,
            }
            if kind == "prismatic":
                row.update(axis=F.normalize(t, dim=0).tolist(), distance_m=float(t.norm()), pivot=None)
            else:
                axis = F.normalize(q[1:], dim=0)
                axial = axis.dot(t)
                A = (
                    torch.eye(3, device=q.device, dtype=q.dtype)
                    - rotation_matrix(q)
                    + torch.outer(axis, axis)
                )
                pivot = torch.linalg.solve(
                    A + torch.eye(3, device=q.device, dtype=q.dtype) * 1e-7, t - axis * axial
                )
                row.update(
                    axis=axis.tolist(),
                    pivot=pivot.tolist(),
                    angle_rad=float(angle),
                    angle_deg=angle_deg,
                    axial_translation_m=float(axial),
                )
            rows.append(row)
        return rows


def fit_paper_joint(x0, w0, x1, w1, cfg):
    _, axes = pca_axes(x0, w0)
    dynamic = w0 > cfg.mobility_threshold
    if not dynamic.any():
        raise ValueError("No dynamic Gaussian above the mobility threshold")
    anchor = x0[dynamic].mean(0)
    candidates, rows = [], []
    for index, axis in enumerate(axes):
        real = nn.Parameter(axis_quaternion(axis, x0.new_tensor(math.pi / 4)))
        shift = nn.Parameter(torch.zeros_like(anchor))
        optimizer = torch.optim.Adam([real, shift], lr=cfg.joint_lr)
        for step in range(cfg.axis_steps):
            q = F.normalize(real, dim=0)
            q, d = make_dq(q, anchor + shift - qapply(q, anchor))
            loss = motion_consistency(x0, w0, x1, w1, q, d, cfg.static_threshold, cfg.chamfer_chunk)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite manuscript DQ loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 200 == 0:
                print(
                    f"DQ hypothesis={index} step={step} sum_geometry={float(loss.detach()):.6f}", flush=True
                )
        with torch.no_grad():
            q = F.normalize(real, dim=0)
            q, d = make_dq(q, anchor + shift - qapply(q, anchor))
            score = float(motion_consistency(x0, w0, x1, w1, q, d, cfg.static_threshold, cfg.chamfer_chunk))
            angle = math.degrees(float(2 * torch.atan2(q[1:].norm(), q[0].abs())))
            kind = int(angle >= cfg.dq_rotation_threshold_deg)
            candidates.append((score, kind, q.detach().clone(), d.detach().clone()))
            rows.append(
                {
                    "hypothesis": index,
                    "sum_geometry": score,
                    "rotation_deg": angle,
                    "pca_weight": "motion probability only",
                    "points": [len(x0), len(x1)],
                    "type_used_for_optimization": False,
                    "pure_joint_projection": False,
                }
            )
    return min(candidates, key=lambda v: v[0]), rows
