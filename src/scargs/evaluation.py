"""Ground-truth access is confined to this evaluation module and explicit diagnostic mode."""

import json
import math
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import torch
from .rendering import ssim


GT_MOTION_THRESHOLDS = {"RevoluteJoint": math.radians(0.5), "PrismaticJoint": 0.01}


def changed_joint_names(start, end):
    """Select actuated joints from the curated hinges, ignoring simulator drift."""
    return [name for name, joint in start.items()
            if name in end and abs(end[name]["position"] - joint["position"])
            > GT_MOTION_THRESHOLDS[joint["type"]]]


def match_joint_regions(ious, threshold=0.1):
    """Apply the paired protocol's Hungarian assignment followed by its IoU gate."""
    return {int(i): int(j) for i, j in zip(*linear_sum_assignment(-ious))
            if ious[i, j] >= threshold}


def chamfer_m(a, b, cap=10000):
    if len(a) == 0 or len(b) == 0:
        return None
    a, b = a[:: max(1, math.ceil(len(a) / cap))], b[:: max(1, math.ceil(len(b) / cap))]
    return float((cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()) / 2)


def joint_reference(start, end):
    """Two-state displacement in the dataset world frame, for evaluation only."""
    revolute = start["type"] == "RevoluteJoint"
    delta = end["position"] - start["position"]
    if revolute:
        delta = (delta + math.pi) % (2 * math.pi) - math.pi
    result = {
        "type": "revolute" if revolute else "prismatic",
        "axis": start["axis"],
        "pivot": start["pivot"] if revolute else None,
        "initial_position": start["position"],
        "target_position": end["position"],
        "position_unit": "rad" if revolute else "m",
    }
    result.update({"angle_rad": delta, "angle_deg": math.degrees(delta)} if revolute
                  else {"signed_distance_m": delta})
    return result


def joint_error(pred, start, end):
    gt_type = "revolute" if start["type"] == "RevoluteJoint" else "prismatic"
    result = {"type_correct": pred["type"] == gt_type}
    a, b = np.array(pred["axis"]), np.array(start["axis"])
    a, b = a / max(np.linalg.norm(a), 1e-12), b / max(np.linalg.norm(b), 1e-12)
    result["axis_angle_deg"] = math.degrees(math.acos(np.clip(abs(a @ b), 0, 1)))
    if pred["type"] != gt_type:
        return result
    delta = end["position"] - start["position"]
    if gt_type == "revolute":
        delta = (delta + math.pi) % (2 * math.pi) - math.pi
        signed_angle = pred["angle_rad"] * (1 if a @ b >= 0 else -1)
        result["motion_error_deg"] = math.degrees(
            abs((signed_angle - delta + math.pi) % (2 * math.pi) - math.pi)
        )
        offset = np.asarray(pred["pivot"]) - np.asarray(start["pivot"])
        cross = np.cross(a, b)
        result["axis_position_m"] = (
            float(abs(offset @ cross) / np.linalg.norm(cross))
            if np.linalg.norm(cross) > 1e-6
            else float(np.linalg.norm(np.cross(offset, b)))
        )
    else:
        result["motion_error_m"] = abs(pred["distance_m"] * (1 if a @ b >= 0 else -1) - delta)
    return result


@torch.no_grad()
def evaluate(system, pair, include_lpips=False):
    cfg = system.cfg
    start = json.loads((pair.state_dirs[0] / "gt/hinges.json").read_text())
    end = json.loads((pair.state_dirs[1] / "gt/hinges.json").read_text())
    changed = changed_joint_names(start, end)
    predicted = system.joints.export()
    report = {
        "mode": cfg.mode,
        "gt_assisted": cfg.mode == "diagnostic",
        "vlm_enabled": cfg.use_vlm,
        "compression": cfg.compression,
        "cross_augmentation": cfg.cross_augmentation,
        "changed_gt_objects": changed,
        "ground_truth_joints": {k: joint_reference(start[k], end[k]) for k in changed},
        "predicted_parts": len(predicted),
        "joints": [],
        "protocol": {
            "chamfer": "mean of bidirectional Euclidean nearest distances, meters; deterministic cap 10000",
            "matching": "Hungarian on initial dynamic-part Chamfer; reject costs >0.5 m",
            "image_split": "held-out views only; no held-out semantic features in training",
            "masked_ssim": "tight object-union crop; outside-mask pixels set to zero",
        },
    }
    gtpoints = [np.load(p / "gt/points.npy") for p in pair.state_dirs]
    gtparts = [
        [np.load(p / "gt/part_masks" / f"{k}_dynamic.npy").astype(bool) for k in changed]
        for p in pair.state_dirs
    ]
    bank = system.banks[0]
    xyz = bank.xyz.detach().cpu().numpy()
    masks = [
        ((bank.parts == p["part_id"]) & (bank.mobile > cfg.mobility_threshold)).cpu().numpy()
        for p in predicted
    ]
    cost = np.full((len(predicted), len(changed)), 1e6)
    for i, mask in enumerate(masks):
        for j in range(len(changed)):
            cd = chamfer_m(xyz[mask], gtpoints[0][gtparts[0][j]])
            if cd is not None:
                cost[i, j] = cd
    matched = set()
    if cost.size:
        rows, cols = linear_sum_assignment(cost)
        attrs = bank.render_attributes(system.joints, 1.0, cfg.mobility_threshold)
        end_xyz = attrs["means"].cpu().numpy()
        for i, j in zip(rows, cols):
            if cost[i, j] > 0.5:
                continue
            name = changed[j]
            entry = {
                "object": name,
                "part_id": predicted[i]["part_id"],
                "prediction": predicted[i],
                "ground_truth": joint_reference(start[name], end[name]),
                **joint_error(predicted[i], start[name], end[name]),
            }
            entry["moving_chamfer_m"] = chamfer_m(end_xyz[masks[i]], gtpoints[1][gtparts[1][j]])
            gt_static = np.load(pair.state_dirs[0] / "gt/part_masks" / f"{name}_static.npy").astype(bool)
            # Candidate region static points, not the entire scene background.
            static = (
                ((bank.parts == predicted[i]["part_id"]) & (bank.mobile < cfg.static_threshold)).cpu().numpy()
            )
            entry["static_chamfer_m"] = chamfer_m(xyz[static], gtpoints[0][gt_static])
            belong = np.load(pair.state_dirs[0] / "gt/part_masks" / f"{name}_belong.npy").astype(bool)
            gt_all = gtpoints[0][belong]
            if masks[i].any() and len(gt_all):
                nearest = cKDTree(xyz).query(gt_all)[1]
                pred_labels = masks[i][nearest]
                truth = gtparts[0][j][belong]
                entry["moving_iou"] = float((pred_labels & truth).sum() / max(1, (pred_labels | truth).sum()))
            report["joints"].append(entry)
            matched.add(j)
    report["missed_objects"] = [k for j, k in enumerate(changed) if j not in matched]
    report["false_positive_parts"] = len(predicted) - len(matched)
    report["recall"] = len(matched) / max(1, len(changed))
    report["precision"] = len(matched) / max(1, len(predicted))
    lpips = None
    if include_lpips:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(system.device)
    metrics = []
    for frame in pair.selected("eval", 1):
        pred = system.render_frame(frame)
        batch = pair.tensor_batch(frame, system.device)
        idmap = json.loads((pair.state_dirs[1] / "id2obj.json").read_text())
        target_ids = [int(k) for k, v in idmap.items() if v in changed]
        ids = np.load(pair.state_dirs[1] / "id_masks" / f"{frame.rgb_path.stem}.npy")
        ids = np.asarray(Image.fromarray(ids).resize((frame.width, frame.height), Image.Resampling.NEAREST))
        mask = torch.as_tensor(np.isin(ids, target_ids), device=system.device)
        if not mask.any():
            continue
        a, b = pred["rgb"].clamp(0, 1), batch["rgb"]
        mse = (a[mask] - b[mask]).square().mean().clamp_min(1e-10)
        ys, xs = torch.where(mask)
        crop = (slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1))
        am, bm = (a * mask[..., None])[crop], (b * mask[..., None])[crop]
        row = {
            "frame": frame.key,
            "masked_psnr": float(-10 * torch.log10(mse)),
            "masked_ssim": float(ssim(am, bm)),
        }
        if lpips is not None and min(am.shape[:2]) >= 32:
            row["masked_lpips"] = float(lpips(am.permute(2, 0, 1)[None], bm.permute(2, 0, 1)[None]))
            lpips.reset()
        metrics.append(row)
    report["render_frames"] = metrics
    report["render_mean"] = {
        k: float(np.mean([m[k] for m in metrics if k in m]))
        for k in ("masked_psnr", "masked_ssim", "masked_lpips")
        if any(k in m for m in metrics)
    }
    return report
