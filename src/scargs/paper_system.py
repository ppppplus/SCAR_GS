"""Training stages for strict dual-quaternion articulation."""

import json
import random
import torch
from torch.nn import functional as F
from .changes import detect_candidates, complete_background
from .paper_literal import static_consistency
from .paper_joints import fit_paper_joint
from .rendering import render, photometric_loss


@torch.no_grad()
def match_reference(core):
    bank = core.banks[1]
    bank.parts.fill_(-1)
    for c in core.candidates:
        ref = torch.as_tensor(c["query_features"], device=core.device)
        lo, hi = torch.as_tensor(c["query_bounds"], device=core.device)
        scores = torch.cat(
            [(F.normalize(f, dim=-1) @ ref.T).amax(-1) for f in bank.params["features"].split(4096)]
        )
        mask = (
            (scores >= core.cfg.semantic_similarity)
            & (bank.xyz >= lo).all(-1)
            & (bank.xyz <= hi).all(-1)
            & (bank.parts < 0)
        )
        if int(mask.sum()) < core.cfg.min_part_points:
            raise RuntimeError(f"Reference semantic matching failed for candidate {c['id']}; no GT fallback")
        bank.parts[mask] = c["id"]
        bank.params["mobility"][mask] = 0
        c["reference_points_after_reconstruction"] = int(mask.sum())
    core.reference_matched.fill_(True)


def prepare_stage(core, step, pair, optimizers):
    cfg = core.cfg
    stage, local = cfg.stage_at(step)
    out = cfg.output_path()
    out.mkdir(parents=True, exist_ok=True)
    if stage in {"reference", "mobility", "joint_refine"} and not core.candidates_ready:
        core.candidates = detect_candidates(core, pair, cfg)
        core.candidates_ready.fill_(True)
        (out / "candidates.json").write_text(json.dumps(core.candidates, indent=2))
        print(f"Strict object candidates: {len(core.candidates)}", flush=True)
    if stage in {"mobility", "joint_refine"} and not core.reference_matched:
        match_reference(core)
        (out / "candidates.json").write_text(json.dumps(core.candidates, indent=2))
    if stage == "joint_refine" and not core.background_completed:
        count = complete_background(core, cfg, list(optimizers.values()))
        core.background_completed.fill_(True)
        (out / "background_completion.json").write_text(
            json.dumps(
                {
                    "added_gaussians": count,
                    "before_joint_warmup": True,
                    "static_threshold": 0.1,
                    "distance_pruning": False,
                }
            )
        )
    if stage == "joint_refine" and not core.joints_ready:
        for c in core.candidates:
            x0, _, w0, x1, _, w1 = [v.detach() for v in core.samples(c["id"])]
            counts = [int((w0 > 0.1).sum()), int((w1 > 0.1).sum())]
            c["dynamic_counts"] = counts
            if min(counts) == 0:
                c["joint_status"] = "no dynamic support above 0.1"
                print(f"Candidate {c['id']} has no dynamic support; no joint instantiated", flush=True)
                continue
            best, rows = fit_paper_joint(x0, w0, x1, w1, cfg)
            j = c["id"]
            with torch.no_grad():
                core.joints.real[j].copy_(best[2])
                core.joints.dual[j].copy_(best[3])
                core.joints.types[j] = best[1]
                core.joints.active[j] = True
            (out / f"axis_candidates_{j}.json").write_text(json.dumps(rows, indent=2))
        core.joints_ready.fill_(True)
        (out / "candidates.json").write_text(json.dumps(core.candidates, indent=2))
    for name, parameters in core.param_groups().items():
        enabled = (
            (name == "gaussians" and stage in {"reconstruct", "reference", "joint_refine"})
            or (name == "mobility" and stage == "mobility")
            or (name == "joints" and stage == "joint_refine")
        )
        for p in parameters:
            p.requires_grad_(enabled)
    if stage in {"reconstruct", "reference", "joint_refine"}:
        frozen = core.banks[0] if stage == "reference" else core.banks[1]
        for p in frozen.parameters():
            p.requires_grad_(False)
    if stage == "joint_refine":
        core.banks[0].params["features"].requires_grad_(False)
    core.sh_degree = min(3, local // 1000) if stage in {"reconstruct", "reference"} else 3
    return stage


def training_loss(core, step, pair, optimizers):
    stage = prepare_stage(core, step, pair, optimizers)
    if stage == "complete":
        raise StopIteration("All manuscript stages completed")
    core.last_render = None
    if stage == "mobility":
        geometry, regularizers = [], []
        for c in core.candidates:
            x0, _, w0, x1, _, w1 = core.samples(c["id"])
            g, r = static_consistency(x0, w0, x1, w1, 0.1, core.cfg.mobility_reg, core.cfg.chamfer_chunk)
            geometry.append(g)
            regularizers.append(r)
        losses = {
            "static_geometry": torch.stack(geometry).sum(),
            "mobility_reg": torch.stack(regularizers).sum(),
        }
        return {}, losses, {"stage": stage, "frame": None, "gaussians": sum(len(b.xyz) for b in core.banks)}
    state = 0 if stage == "reconstruct" else 1
    frames = pair.selected(state=state)
    frame = frames[random.randrange(len(frames))]
    batch = pair.tensor_batch(frame, core.device)
    bank = core.banks[0] if stage in {"reconstruct", "joint_refine"} else core.banks[1]
    attrs = bank.render_attributes(core.joints if stage == "joint_refine" else None, float(state), 0.1)
    pred = render(attrs, frame, semantic=stage != "joint_refine", sh_degree=core.sh_degree)
    core.last_render = (bank, pred["info"])
    features, mask = core.target_features(frame) if stage != "joint_refine" else (None, None)
    losses = photometric_loss(pred, batch, core.cfg, features, mask)
    return (
        pred,
        losses,
        {"stage": stage, "frame": frame.key, "gaussians": sum(len(b.xyz) for b in core.banks)},
    )
