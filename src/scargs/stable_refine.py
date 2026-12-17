"""Experimental centered pose refinement; intentionally separate from paper defaults.

No joint truth or correspondence targets are consumed by this module.
"""
import torch
from torch import nn
from .geometry import dq_apply, dq_translation, make_dq, qapply, qmul
from .rendering import render, photometric_loss


class CenteredPose(nn.Module):
    """Six free pose coordinates about the initially transformed part center.

Rotation uses a normalized [1, w/2] quaternion (w is locally in radians).
Translation is in meters at the part center, independent of world origin.
The represented transform remains a general rigid transform; no GT type constraint.
"""
    def __init__(self, joints, points):
        super().__init__()
        self.register_buffer('active', joints.active.detach().clone())
        qds = [joints.transform(i) for i in range(len(joints.active))]
        q = torch.stack([a.detach() for a, _ in qds])
        d = torch.stack([b.detach() for _, b in qds])
        self.register_buffer('base_q', q)
        self.register_buffer('base_t', dq_translation(q, d))
        centers = torch.zeros_like(self.base_t)
        for i, x in points.items():
            centers[i] = dq_apply(q[i], d[i], x.detach()).mean(0)
        self.register_buffer('centers', centers)
        self.rotation = nn.Parameter(torch.zeros_like(centers))
        self.translation = nn.Parameter(torch.zeros_like(centers))

    def transform(self, j, progress=1.0):
        if progress != 1.0:
            raise ValueError('CenteredPose is a refinement endpoint; bake to DQ for trajectories')
        inc = torch.cat((self.rotation.new_ones(1), .5*self.rotation[j]))
        inc = inc / inc.norm()
        q = qmul(inc, self.base_q[j])
        t = self.centers[j] + self.translation[j] + qapply(inc, self.base_t[j]-self.centers[j])
        return make_dq(q, t)

    @torch.no_grad()
    def bake(self, joints):
        for j in torch.where(self.active)[0].tolist():
            q, d = self.transform(j)
            joints.real[j].copy_(q)
            joints.dual[j].copy_(d)


def cauchy_depth(residual, scale=.05):
    """Cauchy penalty in meters; reduces the influence of large depth residuals."""
    if scale <= 0:
        raise ValueError('Depth scale must be positive')
    return .5*scale*torch.log1p((residual/scale).square())


def refinement_loss(model, pair, frame, joints, robust=False):
    attrs = model.banks[0].render_attributes(joints, 1.0, .1)
    pred = render(attrs, frame, semantic=False, sh_degree=3)
    batch = pair.tensor_batch(frame, model.device)
    losses = photometric_loss(pred, batch, model.cfg)
    if robust:
        valid = batch['valid'] & torch.isfinite(pred['depth'])
        residual = pred['depth'][valid]-batch['depth'][valid]
        losses['depth'] = (cauchy_depth(residual).mean() if len(residual) else pred['depth'].sum()*0)*model.cfg.depth_weight
    return losses, pred, batch


@torch.no_grad()
def limit_motion_step(joints, points, saved, max_step_m=.001):
    """Backtrack a proposed parameter update until every sampled part point moves <= 1 mm.

Uses fixed initial model points, not target GT points. Parameters are interpolated;
optimizer moments are retained. This is a per-update bound, not a bound to initialization.
"""
    params = list(joints.parameters())
    proposed = [p.detach().clone() for p in params]
    before = {}
    for p, value in zip(params, saved):
        p.copy_(value)
    for j, x in points.items():
        before[j] = dq_apply(*joints.transform(j), x)
    for attempt in range(21):
        factor = .5**attempt
        for p, old, new in zip(params, saved, proposed):
            p.copy_(old + factor*(new-old))
        largest = max(float((dq_apply(*joints.transform(j), x)-before[j]).norm(dim=-1).max()) for j, x in points.items())
        if largest <= max_step_m:
            return {'scale': factor, 'max_point_step_m': largest}
    for p, value in zip(params, saved):
        p.copy_(value)
    return {'scale': 0.0, 'max_point_step_m': 0.0}
