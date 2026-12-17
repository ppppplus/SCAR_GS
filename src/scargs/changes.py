import math
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F
from .data import backproject, depth_normals
from .rendering import render
from .semantics import SemanticEncoder, load_compressor
from .vlm import GeminiVerifier


@torch.no_grad()
def detect_candidates(system, pair, cfg):
    if cfg.mode == "diagnostic":
        if not cfg.diagnostic_ids:
            raise ValueError(
                "Diagnostic mode requires explicit diagnostic_ids. These are reported as GT-assisted."
            )
        candidates = []
        for object_id in cfg.diagnostic_ids:
            counts = [(b.source_ids == object_id).sum().item() for b in system.banks]
            if min(counts) < cfg.min_part_points:
                raise RuntimeError(f"Diagnostic object {object_id} has insufficient points: {counts}")
            candidates.append(
                {
                    "id": len(candidates),
                    "source_id": int(object_id),
                    "description": f"diagnostic object {object_id}",
                    "views": [],
                    "mode": "diagnostic",
                }
            )
        for c in candidates:
            for bank in system.banks:
                bank.parts[bank.source_ids == c["source_id"]] = c["id"]
                bank.params["mobility"][bank.parts == c["id"]] = 0
        return candidates
    if cfg.candidate_mode == "object_semantic":
        from .object_proposals import detect_object_proposals

        return detect_object_proposals(system, pair, cfg)
    if cfg.candidate_mode == "grounded":
        from .grounding import detect_grounded_candidates

        return detect_grounded_candidates(system, pair, cfg)
    encoder = SemanticEncoder(cfg, sam=False)
    compressor = load_compressor(cfg)
    verifier = GeminiVerifier(cfg.vlm_model, cfg.cache_path() / "vlm") if cfg.use_vlm else None
    output = cfg.output_path() / "changes"
    output.mkdir(parents=True, exist_ok=True)
    proposals = []
    for frame in pair.selected(state=1):
        pred = render(system.banks[0].render_attributes(), frame, sh_degree=system.sh_degree)
        before = pred["rgb"].clamp(0, 1).cpu().numpy()
        depth0 = pred["depth"].cpu().numpy()
        data = pair.read(frame.key)
        n0, v0 = depth_normals(depth0, frame.K)
        n1, v1 = depth_normals(data["depth"], frame.K)
        cosine = np.clip((n0 * n1).sum(-1), -1, 1)
        valid = v0 & v1 & (pred["alpha"].cpu().numpy() > 0.7)
        changed = valid & (cosine < math.cos(math.radians(cfg.normal_angle_deg)))
        raw = np.load(cfg.cache_path() / "raw" / f"{frame.key}.npz")
        ids, features = raw["mask_ids"], raw["raw_features"]
        choices = [
            i
            for i in range(len(features))
            if ((ids == i) & valid).sum() >= cfg.min_candidate_pixels
            and ((ids == i) & changed).sum() / max(1, ((ids == i) & valid).sum()) >= cfg.change_fraction
        ]
        Image.fromarray(np.uint8(changed) * 255).save(output / f"{frame.key}_normal_change.png")
        if not choices:
            continue
        description_features, descriptions = None, []
        if verifier:
            verification = verifier.verify(before, data["rgb"])
            descriptions = [c["description"] for c in verification["changes"] if c["confidence"] >= 0.5]
            if not descriptions:
                continue
            description_features = encoder.text_features(descriptions)
        xyz, depth_valid = backproject(data["depth"], frame.K, frame.cv_c2w)
        for i in choices:
            embedding = torch.as_tensor(features[i], device=cfg.device)
            description = "changed articulated part"
            if description_features is not None:
                scores = description_features @ embedding
                k = int(scores.argmax())
                if scores[k] < cfg.vlm_similarity:
                    continue
                description = descriptions[k]
            region = (ids == i) & depth_valid
            if region.sum() < cfg.min_candidate_pixels:
                continue
            points = xyz[region]
            proposals.append(
                {
                    "center": np.median(points, axis=0),
                    "lo": np.quantile(points, 0.05, axis=0),
                    "hi": np.quantile(points, 0.95, axis=0),
                    "embedding": features[i],
                    "views": [frame.key],
                    "description": description,
                }
            )
    # Fuse semantic proposals only when their 3D support agrees, preserving same-category instances.
    fused = []
    for p in proposals:
        match = next(
            (
                f
                for f in fused
                if np.dot(f["embedding"], p["embedding"]) > cfg.semantic_similarity
                and np.linalg.norm(f["center"] - p["center"]) < cfg.spatial_link
            ),
            None,
        )
        if match is None:
            fused.append(p)
        else:
            match["views"] = sorted(set(match["views"] + p["views"]))
            match["lo"] = np.minimum(match["lo"], p["lo"])
            match["hi"] = np.maximum(match["hi"], p["hi"])
    candidates = []
    for p in sorted(fused, key=lambda p: len(p["views"]), reverse=True):
        if len(p["views"]) < cfg.min_candidate_views:
            continue
        if len(candidates) >= cfg.max_joints:
            raise RuntimeError("Candidate count exceeds max_joints; increase the configured capacity")
        raw_embedding = torch.as_tensor(p["embedding"], device=cfg.device)[None]
        embedding = compressor.encode(raw_embedding)[0]
        masks = []
        for bank in system.banks:
            sim = F.cosine_similarity(bank.params["features"], embedding[None], dim=-1)
            center = torch.as_tensor(p["center"], device=cfg.device)
            radius = float(np.linalg.norm(p["hi"] - p["lo"])) + 0.8
            masks.append(
                (sim > cfg.semantic_similarity)
                & ((bank.xyz - center).norm(dim=-1) < radius)
                & (bank.parts < 0)
            )
        if min(m.sum().item() for m in masks) < cfg.min_part_points:
            continue
        j = len(candidates)
        for bank, mask in zip(system.banks, masks):
            bank.parts[mask] = j
            bank.params["mobility"][mask] = 0
        candidates.append(
            {
                "id": j,
                "description": p["description"],
                "views": p["views"],
                "center": p["center"].tolist(),
                "feature": embedding.cpu().tolist(),
                "mode": "paper",
            }
        )
    del encoder, compressor
    torch.cuda.empty_cache()
    if not candidates:
        raise RuntimeError(
            "No verified motion candidates. Inspect changes/ and reconstruction; no GT fallback was used."
        )
    return candidates


@torch.no_grad()
def complete_background(system, cfg, optimizers):
    base, end = system.banks
    candidate_static = (end.parts >= 0) & (end.mobile < cfg.static_threshold)
    if cfg.implementation == "paper_strict":
        count = int(candidate_static.sum())
        if count:
            base.append(end, candidate_static, optimizers)
            base.parts[-count:] = end.parts[candidate_static]
        return count
    # Complete genuinely new static surfaces, not duplicate already observed geometry.
    base_static = base.xyz[base.mobile < cfg.static_threshold].detach().cpu().numpy()
    if not len(base_static):
        return 0
    ids = torch.where(candidate_static)[0]
    if not len(ids):
        return 0
    distance = cKDTree(base_static).query(end.xyz[ids].detach().cpu().numpy())[0]
    selected = torch.zeros_like(candidate_static)
    selected[ids[torch.as_tensor(distance > cfg.voxel_size, device=ids.device)]] = True
    base.append(end, selected, optimizers)
    count = int(selected.sum())
    if count and cfg.implementation == "paper_v2":
        base.parts[-count:] = end.parts[selected]
    return count
