import json
import numpy as np
import torch
from .geometry import dq_apply
from .semantics import SemanticEncoder, load_compressor


@torch.no_grad()
def export_model(system, directory):
    directory.mkdir(parents=True, exist_ok=True)
    bank = system.banks[0]
    fields = {
        "x": bank.xyz[:, 0],
        "y": bank.xyz[:, 1],
        "z": bank.xyz[:, 2],
        "opacity": bank.params["opacities"],
        "mobility": bank.mobile,
        "part_id": bank.parts.float(),
    }
    for prefix, tensor in [
        ("scale", bank.params["scales"]),
        ("rot", bank.params["quats"]),
        ("color_logit", bank.params["colors"]),
        ("semantic", bank.params["features"]),
        ("sh_rest", bank.params["sh_rest"].flatten(1)),
    ]:
        for i in range(tensor.shape[1]):
            fields[f"{prefix}_{i}"] = tensor[:, i]
    matrix = torch.stack(list(fields.values()), -1).cpu().numpy().astype("<f4")
    with (directory / "scene.ply").open("wb") as f:
        header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(matrix)}\n"
        header += "".join(f"property float {name}\n" for name in fields) + "end_header\n"
        f.write(header.encode())
        f.write(matrix.tobytes())
    (directory / "joints.json").write_text(
        json.dumps(
            {
                "coordinate_frame": "original dataset world, meters",
                "mode": system.cfg.mode,
                "complete": bool(system.joints_ready),
                "joints": system.joints.export(),
                "candidates": system.candidates,
            },
            indent=2,
        )
    )
    (directory / "schema.json").write_text(
        json.dumps(
            {
                "format": "SCAR-GS custom PLY, not a stock RGB-only 3DGS PLY",
                "quaternion": "wxyz",
                "opacity": "logit",
                "scale": "log standard deviation in meters",
                "color_logit": "sigmoid base RGB",
                "semantic": "shared compressed embeddings",
                "part_id": "-1 static",
            },
            indent=2,
        )
    )


@torch.no_grad()
def query(system, text, top_k=5):
    if system.cfg.mode != "paper":
        raise RuntimeError("Open-vocabulary query requires semantic paper-mode training")
    encoder = SemanticEncoder(system.cfg, sam=False)
    compressor = load_compressor(system.cfg)
    text_feature = encoder.text_features([text])[0]
    if system.cfg.implementation == "paper_strict":
        text_feature = compressor.encode(text_feature[None])[0]
    bank = system.banks[0]
    features = bank.params["features"]
    # Decode externally; high-dimensional embeddings are not stored on each Gaussian.
    scores = []
    for chunk in features.split(4096):
        raw = chunk if system.cfg.compression == "none" or system.cfg.implementation == "paper_strict" else compressor.decoder(chunk)
        scores.append(torch.nn.functional.cosine_similarity(raw, text_feature[None], dim=-1))
    scores = torch.cat(scores)
    parts = []
    for c in system.candidates:
        mask = bank.parts == c["id"]
        parts.append(
            {
                "part_id": c["id"],
                "description": c["description"],
                "score": scores[mask].mean().item(),
                "center_world": bank.xyz[mask].mean(0).tolist(),
            }
        )
    count = min(1024, max(1, len(scores) // 100))
    selected_scores, ids = scores.topk(count)
    points = bank.xyz[ids]
    return {
        "query": text,
        "parts": sorted(parts, key=lambda p: p["score"], reverse=True)[:top_k],
        "scene_selection": {
            "top_gaussian_count": count,
            "mean_similarity": selected_scores.mean().item(),
            "center_world": points.mean(0).tolist(),
            "bbox_world": [points.amin(0).tolist(), points.amax(0).tolist()],
        },
    }


@torch.no_grad()
def contact_trajectory(system, part_id, point, frames=60):
    if not 0 <= part_id < len(system.joints.active) or not system.joints.active[part_id]:
        raise ValueError("Unknown or unestimated joint")
    point = torch.as_tensor(point, device=system.device, dtype=torch.float32)
    output = []
    for t in np.linspace(0, 1, frames):
        q, d = system.joints.transform(part_id, float(t))
        output.append(dq_apply(q, d, point).tolist())
    return {
        "part_id": part_id,
        "frame": "world",
        "units": "meters",
        "points": output,
        "scope": "kinematic contact-point path only; grasp planning and robot collision checking are downstream",
    }
