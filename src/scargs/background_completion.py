"""Static state-1 Gaussian union for the automatic-motion refinement branch.

Unlike semantic candidates in the literal paper runner, this branch uses part -1
for static scene geometry. No visibility filter, deduplication, or GT is applied:
all state-1 Gaussians with effective motion probability < threshold are merged.
"""

import torch


@torch.no_grad()
def merge_static_background(model, threshold=0.1, optimizers=()):
    """Append once in world coordinates, preserving Gaussian attributes.

    Appended labels are -1, so background stays stationary even when a
    low-probability source had a candidate label. Returned source indices provide
    an auditable mapping into state 1. The completion flag survives checkpoints.
    """
    if not 0 < threshold < 1:
        raise ValueError("Static threshold must be between zero and one")
    base, reference = model.banks
    before = len(base.xyz)
    already_completed = bool(model.background_completed)
    selected = reference.mobile < threshold
    source_indices = torch.where(selected)[0]
    if already_completed:
        source_indices = source_indices[:0]
    elif len(source_indices):
        base.append(reference, selected, optimizers)
    model.background_completed.fill_(True)
    return {
        "method": "union of all low-mobility state-1 Gaussians; no deduplication",
        "static_threshold": threshold,
        "already_completed": already_completed,
        "canonical_count_before": before,
        "canonical_count_after": len(base.xyz),
        "reference_count": len(reference.xyz),
        "added_gaussians": len(source_indices),
        "source_indices": source_indices.cpu().tolist(),
        "GT_inputs": False,
    }


def frozen_static_mask(bank, canonical_count_before, train_completed=True):
    """Freeze existing static geometry, optionally train newly appended background."""
    frozen = bank.parts < 0
    if train_completed:
        frozen[canonical_count_before:] = False
    return frozen
