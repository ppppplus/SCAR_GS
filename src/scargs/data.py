"""RGB-D-only training data. Simulator truth is accessed only by explicit diagnostic/evaluation code."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import numpy as np
from PIL import Image
import torch


@dataclass
class Frame:
    state: int
    index: int
    rgb_path: Path
    depth_path: Path
    c2w: np.ndarray  # OpenGL, world coordinates in meters. Never independently normalized.
    K: np.ndarray
    width: int
    height: int
    split: str

    @property
    def key(self):
        return f"{self.state}_{self.rgb_path.stem}"

    @property
    def cv_c2w(self):
        m = self.c2w.copy()
        m[:3, 1:3] *= -1
        return m


class ScenePair:
    def __init__(self, cfg, *, training_only=False):
        self.cfg = cfg
        self.frames = []
        self.state_dirs = [cfg.path("dataset") / cfg.initial, cfg.path("dataset") / cfg.target]
        digest = hashlib.sha256()
        for state, directory in enumerate(self.state_dirs):
            path = directory / "transforms_train.json"
            digest.update(path.read_bytes())
            meta = json.loads(path.read_text())
            for i, raw in enumerate(sorted(meta["frames"], key=lambda f: f["file_path"])):
                split = "eval" if i % cfg.holdout_every == 0 else "train"
                if training_only and split != "train":
                    continue
                rgb_path = directory / raw["file_path"]
                depth_path = directory / "depth" / (rgb_path.stem + ".png")
                with Image.open(rgb_path) as image:
                    w0, h0 = image.size
                w, h = w0 // cfg.downscale, h0 // cfg.downscale
                fx = w0 / (2 * math.tan(meta["camera_angle_x"] / 2))
                fy = h0 / (2 * math.tan(meta["camera_angle_y"] / 2))
                K = np.array([[fx * w / w0, 0, w / 2], [0, fy * h / h0, h / 2], [0, 0, 1]], np.float32)
                c2w = np.asarray(raw["transform_matrix"], np.float32)
                if not np.allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=2e-4):
                    raise ValueError(f"Non-rigid camera pose: {rgb_path}")
                if not depth_path.exists():
                    raise FileNotFoundError(depth_path)
                for p in (rgb_path, depth_path):
                    stat = p.stat()
                    digest.update(f"{p.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
                self.frames.append(
                    Frame(
                        state,
                        i,
                        rgb_path,
                        depth_path,
                        c2w,
                        K,
                        w,
                        h,
                        split,
                    )
                )
        self.data_fingerprint = digest.hexdigest()

    def selected(self, split="train", state=None):
        return [
            f
            for f in self.frames
            if (split == "all" or f.split == split) and (state is None or f.state == state)
        ]

    @lru_cache(maxsize=12)
    def read(self, key):
        f = next(f for f in self.frames if f.key == key)
        rgb = (
            np.asarray(
                Image.open(f.rgb_path).convert("RGB").resize((f.width, f.height), Image.Resampling.LANCZOS),
                np.float32,
            )
            / 255
        )
        depth = (
            np.asarray(
                Image.open(f.depth_path).resize((f.width, f.height), Image.Resampling.NEAREST), np.float32
            )
            * self.cfg.depth_scale
        )
        if self.cfg.depth_kind == "range":
            v, u = np.mgrid[: f.height, : f.width]
            depth /= np.sqrt(1 + ((u - f.K[0, 2]) / f.K[0, 0]) ** 2 + ((v - f.K[1, 2]) / f.K[1, 1]) ** 2)
        valid = np.isfinite(depth) & (depth > self.cfg.near) & (depth < self.cfg.far)
        depth = np.where(valid, depth, 0).astype(np.float32)
        return {"rgb": rgb, "depth": depth, "valid": valid}

    def tensor_batch(self, frame, device):
        return {k: torch.as_tensor(v.copy(), device=device) for k, v in self.read(frame.key).items()}

    def initialize_cloud(self, state):
        points, colors, features, labels = [], [], [], []
        for f in self.selected(state=state):
            d = self.read(f.key)
            xyz, valid = backproject(d["depth"], f.K, f.cv_c2w)
            points.append(xyz[valid])
            colors.append(d["rgb"][valid])
            cache_file = self.cfg.cache_path() / "features" / f"{f.key}.npz"
            if cache_file.exists() and self.cfg.mode == "paper":
                cached = np.load(cache_file)
                feature = np.zeros((*valid.shape, self.cfg.feature_dim), np.float32)
                if len(cached["features"]):
                    labeled = cached["mask_ids"] >= 0
                    feature[labeled] = cached["features"][cached["mask_ids"][labeled]]
                features.append(feature[valid])
            elif self.cfg.mode == "paper":
                raise FileNotFoundError(f"Semantic cache missing: {cache_file}. Run scargs prepare first.")
            else:
                features.append(np.zeros((valid.sum(), self.cfg.feature_dim), np.float32))
            if self.cfg.mode == "diagnostic":
                ids = np.load(f.rgb_path.parent.parent / "id_masks" / (f.rgb_path.stem + ".npy"))
                ids = np.asarray(Image.fromarray(ids).resize((f.width, f.height), Image.Resampling.NEAREST))
                labels.append(ids[valid])
            else:
                labels.append(np.full(valid.sum(), -1, np.int32))
        xyz = np.concatenate(points).astype(np.float32)
        _, indices = np.unique(
            np.floor(xyz / self.cfg.voxel_size).astype(np.int64), axis=0, return_index=True
        )
        if len(indices) > self.cfg.max_points:
            rng = np.random.default_rng(self.cfg.seed + state)
            indices = rng.choice(indices, self.cfg.max_points, replace=False)
        return {
            "xyz": xyz[indices],
            "rgb": np.concatenate(colors)[indices],
            "features": np.concatenate(features)[indices],
            "source_ids": np.concatenate(labels)[indices],
        }


def backproject(depth, K, c2w):
    v, u = np.mgrid[: depth.shape[0], : depth.shape[1]]
    camera = np.stack(((u - K[0, 2]) * depth / K[0, 0], (v - K[1, 2]) * depth / K[1, 1], depth), -1)
    world = camera @ c2w[:3, :3].T + c2w[:3, 3]
    return world.astype(np.float32), depth > 0


def depth_normals(depth, K):
    xyz, valid = backproject(depth, K, np.eye(4))
    dx, dy = np.zeros_like(xyz), np.zeros_like(xyz)
    dx[:, 1:-1] = xyz[:, 2:] - xyz[:, :-2]
    dy[1:-1] = xyz[2:] - xyz[:-2]
    n = np.cross(dx, dy)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    valid = valid & (length[..., 0] > 1e-8)
    valid[1:-1, 1:-1] &= (
        (depth[:-2, 1:-1] > 0) & (depth[2:, 1:-1] > 0) & (depth[1:-1, :-2] > 0) & (depth[1:-1, 2:] > 0)
    )
    return n / np.maximum(length, 1e-8), valid


def audit(pair):
    report = {
        "data_fingerprint": pair.data_fingerprint,
        "states": [],
        "coordinate_convention": "OpenGL c2w, meters",
        "depth_scale": pair.cfg.depth_scale,
        "depth_kind": pair.cfg.depth_kind,
    }
    for state in (0, 1):
        frames = pair.selected("all", state)
        d = pair.read(frames[0].key)
        z = d["depth"][d["valid"]]
        report["states"].append(
            {
                "path": str(pair.state_dirs[state]),
                "frames": len(frames),
                "train": len(pair.selected("train", state)),
                "eval": len(pair.selected("eval", state)),
                "resolution": [frames[0].width, frames[0].height],
                "depth_percentiles_m": np.percentile(z, [5, 50, 95]).tolist(),
            }
        )
    # Actual cross-view reprojection consistency, using training RGB-D only.
    residuals = []
    fs = pair.selected("train", 0)
    for a, b in zip(fs[:8], fs[1:9]):
        da, db = pair.read(a.key), pair.read(b.key)
        xyz, valid = backproject(da["depth"], a.K, a.cv_c2w)
        xyz = xyz[valid][::8]
        cam = (xyz - b.cv_c2w[:3, 3]) @ b.cv_c2w[:3, :3]
        uv = cam @ b.K.T
        uv = np.rint(uv[:, :2] / np.maximum(uv[:, 2:], 1e-6)).astype(int)
        inside = (
            (cam[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < b.width) & (uv[:, 1] >= 0) & (uv[:, 1] < b.height)
        )
        uv, cam = uv[inside], cam[inside]
        target_z = db["depth"][uv[:, 1], uv[:, 0]]
        r = np.abs(cam[:, 2] - target_z)
        r = r[(target_z > 0) & (r < 0.2)]  # occlusion-trimmed; report this explicitly
        if len(r):
            residuals.extend(r.tolist())
    report["reprojection_trimmed_at_0.2m"] = {
        "count": len(residuals),
        "median_m": float(np.median(residuals)) if residuals else None,
    }
    return report
