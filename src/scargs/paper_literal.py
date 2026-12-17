"""Geometric consistency with weighted symmetric Chamfer distance.

Sum the weighted squared nearest-neighbor distances in both directions.
Corresponding points inherit weights from their source state. The search
includes self-matches. Strict mode uses a static consistency threshold of
tau = 0.1.
"""

import torch
from .geometry import dq_apply
from scipy.spatial import cKDTree


def exact_nearest_sq(x, y):
    # Exact discrete NN search, then differentiate the selected Euclidean distances.
    # This avoids subsampling and quadratic GPU memory for full candidate clouds.
    ids = cKDTree(y.detach().cpu().numpy()).query(x.detach().cpu().numpy(), workers=1)[1]
    ids = torch.as_tensor(ids, device=x.device, dtype=torch.long)
    return (x-y[ids]).square().sum(-1)


def weighted_chamfer_sum(x, wx, y, wy, chunk=512):
    if len(x) != len(wx) or len(y) != len(wy):
        raise ValueError("A weight is required for every point")
    if not len(x) or not len(y):
        raise ValueError("The manuscript does not define empty-cloud Chamfer")
    return (exact_nearest_sq(x, y) * wx).sum() + (exact_nearest_sq(y, x) * wy).sum()


def augment_static(x, w, other_x, other_w, tau):
    """P_t union P_(1-t)[w < tau], with a hard membership test."""
    static = other_w.detach() < tau
    return torch.cat((x, other_x[static])), torch.cat((w, other_w[static]))


def static_consistency(x0, w0, x1, w1, tau, lambda_reg, chunk=512):
    a0, wa0 = augment_static(x0, w0, x1, w1, tau)
    a1, wa1 = augment_static(x1, w1, x0, w0, tau)
    geometry = weighted_chamfer_sum(a0, 1 - wa0, x0, 1 - w0, chunk)
    geometry = geometry + weighted_chamfer_sum(a1, 1 - wa1, x1, 1 - w1, chunk)
    regularizer = lambda_reg * (w0.abs().sum() + w1.abs().sum())
    return geometry, regularizer


def motion_consistency(x0, w0, x1, w1, real, dual, tau, chunk=512):
    a0, wa0 = augment_static(x0, w0, x1, w1, tau)
    a1, wa1 = augment_static(x1, w1, x0, w0, tau)
    return weighted_chamfer_sum(dq_apply(real, dual, a0), wa0, x1, w1, chunk) + weighted_chamfer_sum(
        dq_apply(real, dual, a1, inverse=True), wa1, x0, w0, chunk
    )


def vq_objective(x, reconstructed, encoded, code, beta):
    """Squared vector norms per sample, then average the sample objectives."""
    reconstruction = (x - reconstructed).square().sum(-1)
    codebook = (encoded.detach() - code).square().sum(-1)
    commitment = (encoded - code.detach()).square().sum(-1)
    return (reconstruction + codebook + beta * commitment).mean()
