"""Explicit GT geometry/segmentation ablation, isolated from the paper pipeline.

Uses unordered GT points, colors and part masks. No joint truth is read here.
GT geometry remains exact through appearance fitting and geometric warm-up.
Only dynamic Gaussians and DQ parameters update in the final RGB-D stage.
"""
from dataclasses import dataclass, field
import json
import random
import numpy as np
import torch
from .config import SCARConfig
from .system import SCARSystem
from .paper_joints import fit_paper_joint
from .rendering import render, photometric_loss
from .changes import complete_background


@dataclass
class GTConfig(SCARConfig):
    mode: str = "diagnostic"
    implementation: str = "paper_strict"  # Reuse literal DQ mathematics, not semantic stages.
    candidate_mode: str = "gt_dynamic"
    use_vlm: bool = False
    mobility_threshold: float = .1
    static_threshold: float = .1
    geometry_lr: float = .0005
    axis_steps: int = 1000
    densify_every: int = 0
    gt_objects: tuple = ()
    stages: dict = field(default_factory=lambda: {
        "appearance0": 1000, "appearance1": 1000, "joint_refine": 3000,
    })

    def validate(self):
        if self.mode != "diagnostic" or self.use_vlm or self.candidate_mode != "gt_dynamic":
            raise ValueError("GT ablation must be explicitly diagnostic with VLM disabled")
        if self.implementation != "paper_strict" or self.static_threshold != .1 or self.mobility_threshold != .1:
            raise ValueError("GT ablation requires strict DQ mode and thresholds of 0.1")
        if list(self.stages) != ["appearance0", "appearance1", "joint_refine"] or any(n < 1 for n in self.stages.values()):
            raise ValueError("GT ablation stages must be appearance0, appearance1, joint_refine")
        if not self.gt_objects or len(set(self.gt_objects)) != len(self.gt_objects) or len(self.gt_objects) > self.max_joints:
            raise ValueError("Specify unique GT object names, without motion parameters")
        if self.densify_every or self.refine_geometry_weight:
            raise ValueError("GT ablation preserves point labels; no densification or extra final loss")
        return self


def read_labeled_cloud(directory, names, feature_dim):
    directory = directory / "gt"
    points = np.asarray(np.load(directory / "points.npy"), dtype=np.float32)
    colors = np.asarray(np.load(directory / "colors.npy"), dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError("GT points/colors must have matching Nx3 shapes")
    if not np.isfinite(points).all() or not np.isfinite(colors).all():
        raise ValueError("Nonfinite GT point/color")
    parts = np.full(len(points), -1, np.int64)
    dynamic = np.zeros(len(points), bool)
    for index, name in enumerate(names):
        if '/' in name or '\\' in name or name in {'.', '..'}:
            raise ValueError("Object name must be a mask basename")
        belong = np.load(directory / "part_masks" / f"{name}_belong.npy").astype(bool)
        moving = np.load(directory / "part_masks" / f"{name}_dynamic.npy").astype(bool)
        if belong.shape != (len(points),) or moving.shape != belong.shape:
            raise ValueError("GT mask shape does not match points")
        if (moving & ~belong).any() or (belong & (parts >= 0)).any():
            raise ValueError("Invalid dynamic subset or overlapping object IDs")
        if moving.sum() < 4:
            raise ValueError(f"Insufficient GT dynamic points: {name}")
        parts[belong] = index
        dynamic |= moving
    return {
        "xyz": points, "rgb": colors, "features": np.zeros((len(points), feature_dim), np.float32),
        "source_ids": parts.copy(),
    }, parts, dynamic


class GTSystem(SCARSystem):
    @classmethod
    def from_gt(cls, cfg, pair):
        data = [read_labeled_cloud(d, cfg.gt_objects, cfg.feature_dim) for d in pair.state_dirs]
        model = cls(cfg, pair, [x[0] for x in data])
        with torch.no_grad():
            for bank, (_, parts, dynamic) in zip(model.banks, data):
                bank.parts.copy_(torch.as_tensor(parts, device=model.device))
                moving = torch.as_tensor(dynamic, device=model.device)
                bank.params['mobility'].fill_(-20)
                bank.params['mobility'][moving] = 20
            model.candidates = [
                {"id": i, "description": name, "gt_object": name, "mode": "diagnostic",
                 "proposal_level": "GT labeled dynamic cloud", "point_counts": [int(((b.parts == i) & (b.mobile > .1)).sum()) for b in model.banks]}
                for i, name in enumerate(cfg.gt_objects)
            ]
            model.candidates_ready.fill_(True)
            model.reference_matched.fill_(True)
        return model

    def dynamic_samples(self, part):
        values = []
        for bank in self.banks:
            mask = (bank.parts == part) & (bank.mobile > .1)
            x = bank.xyz[mask].detach()
            if len(x) < 4:
                raise ValueError("Missing dynamic support")
            values.extend([x, torch.ones(len(x), device=x.device)])
        return values

    def warmup(self, optimizers):
        out = self.cfg.output_path()
        count = complete_background(self, self.cfg, list(optimizers.values()))
        self.background_completed.fill_(True)
        (out / "background_completion.json").write_text(json.dumps({
            "added_gaussians": count, "source": "GT static subsets of selected objects",
            "before_joint_warmup": True,
        }, indent=2))
        for c in self.candidates:
            print(f"GT dynamic warm-up: {c['description']}, points={c['point_counts']}", flush=True)
            best, rows = fit_paper_joint(*self.dynamic_samples(c['id']), self.cfg)
            j = c['id']
            with torch.no_grad():
                self.joints.real[j].copy_(best[2])
                self.joints.dual[j].copy_(best[3])
                self.joints.types[j] = best[1]
                self.joints.active[j] = True
            (out / f"axis_candidates_{j}.json").write_text(json.dumps(rows, indent=2))
        self.joints_ready.fill_(True)

    def training_loss(self, step, pair, optimizers):
        stage, local = self.cfg.stage_at(step)
        final = stage == "joint_refine"
        state = 0 if stage == "appearance0" else 1
        bank = self.banks[0] if final else self.banks[state]
        for b in self.banks:
            for name, parameter in b.params.items():
                enabled = b is bank and name not in {"features", "mobility"} and (final or name != "means")
                parameter.requires_grad_(enabled)
        for p in self.joints.parameters():
            p.requires_grad_(final)
        self.sh_degree = 3 if final else min(3, local // max(1, self.cfg.stages[stage] // 4))
        frames = pair.selected(state=state)
        frame = frames[random.randrange(len(frames))]
        attrs = bank.render_attributes(self.joints if final else None, 1.0 if final else 0.0, .1)
        prediction = render(attrs, frame, semantic=False, sh_degree=self.sh_degree)
        losses = photometric_loss(prediction, pair.tensor_batch(frame, self.device), self.cfg)
        return prediction, losses, {"stage": stage, "frame": frame.key}

    def mask_static_gradients(self):
        # Runner creates fresh Adam state after warm-up, so zero static gradients imply no momentum drift.
        moving = self.banks[0].mobile > .1
        for parameter in self.banks[0].params.values():
            if parameter.grad is not None:
                parameter.grad[~moving] = 0


def load_gt_model(cfg, pair, path):
    state = torch.load(path, map_location='cpu', weights_only=False)['system']
    clouds = []
    for b in (0, 1):
        p = f'banks.{b}.'
        clouds.append({
            'xyz': state[p+'params.means'].numpy(), 'rgb': state[p+'params.colors'].sigmoid().numpy(),
            'features': state[p+'params.features'].numpy(), 'source_ids': state[p+'source_ids'].numpy(),
        })
    model = GTSystem(cfg, pair, clouds)
    model.load_state_dict(state)
    return model
