"""Three general rigid DQ hypotheses, then motion-derived type discovery."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import pca_axes, axis_quaternion, qapply, make_dq, cross_mobile, dq_translation


def fit_dq_joint(x0, a0, m0, x1, a1, m1, cfg):
    center, axes = pca_axes(x0, m0 * a0)
    dynamic = m0 > cfg.mobility_threshold
    anchor = x0[dynamic].mean(0) if dynamic.any() else center
    candidates, rows = [], []
    for index, axis in enumerate(axes):
        # Free rotation and local translation parameterize a unit DQ without a type prior.
        real = nn.Parameter(axis_quaternion(axis, x0.new_tensor(math.pi / 4)))
        shift = nn.Parameter(torch.zeros_like(anchor))
        optimizer = torch.optim.Adam([real, shift], lr=cfg.joint_lr)
        for step in range(cfg.axis_steps):
            q = F.normalize(real, dim=0)
            t = anchor + shift - qapply(q, anchor)
            q, d = make_dq(q, t)
            loss = cross_mobile(x0, a0, m0, x1, a1, m1, q, d,
                                cfg.chamfer_chunk, cfg.cross_augmentation)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite DQ warm-up loss')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            for group in optimizer.param_groups:
                group['lr'] = cfg.joint_lr * (0.1 ** ((step + 1) / cfg.axis_steps))
        with torch.no_grad():
            q = F.normalize(real, dim=0)
            q, d = make_dq(q, anchor + shift - qapply(q, anchor))
            score = float(cross_mobile(x0, a0, m0, x1, a1, m1, q, d,
                                      cfg.chamfer_chunk, cfg.cross_augmentation))
            angle = math.degrees(float(2 * torch.atan2(q[1:].norm(), q[0].abs())))
            kind = int(angle >= cfg.dq_rotation_threshold_deg)
            candidates.append((score, kind, q.detach().clone(), d.detach().clone()))
            rows.append({'hypothesis':index, 'general_rigid_loss':score,
                         'rotation_deg':angle, 'discovered_type':'revolute' if kind else 'prismatic',
                         'vlm_type_used':False})
    best = min(candidates, key=lambda c:c[0])
    score, kind, q, d = best
    # Match the rendering model's pure-joint constraints only after general motion discovery.
    t = dq_translation(q, d)
    if not kind:
        q, d = make_dq(q.new_tensor([1., 0., 0., 0.]), t)
    else:
        axis = F.normalize(q[1:], dim=0)
        q, d = make_dq(q, t - axis * axis.dot(t))
    return (score, kind, q.detach(), d.detach()), rows
