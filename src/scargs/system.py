"""Stage machine shared by the Nerfstudio plugin and the lightweight diagnostic runner."""

from dataclasses import asdict
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from .gaussians import GaussianBank, GaussianStrategy
from .geometry import DQJoints, cross_static, cross_mobile, fit_joint
from .rendering import render, photometric_loss
from .semantics import validate_cache
from .changes import detect_candidates, complete_background


class SCARSystem(nn.Module):
    def __init__(self, cfg, pair, clouds=None):
        super().__init__()
        self.cfg = cfg
        if cfg.mode == "paper":
            validate_cache(cfg, pair)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)
        if clouds is None:
            clouds = [pair.initialize_cloud(s) for s in (0, 1)]
        self.banks = nn.ModuleList([GaussianBank(c) for c in clouds])
        if cfg.implementation == "paper_strict":
            from .paper_joints import PaperDQJoints
            self.joints = PaperDQJoints(cfg.max_joints, cfg.dq_rotation_threshold_deg)
        else:
            self.joints = DQJoints(cfg.max_joints)
        self.register_buffer("completed_step", torch.tensor(-1, dtype=torch.long))
        self.register_buffer("candidates_ready", torch.tensor(False))
        if cfg.implementation == "paper_strict":
            self.register_buffer("reference_matched", torch.tensor(False))
        self.register_buffer("joints_ready", torch.tensor(False))
        self.register_buffer("background_completed", torch.tensor(False))
        self.candidates = []
        self.sh_degree = 0
        self.last_render = None
        self.pair_fingerprint = pair.data_fingerprint
        self.to(cfg.device)

    @property
    def device(self):
        return self.banks[0].xyz.device

    def get_extra_state(self):
        return {
            "candidates": self.candidates,
            "sh_degree": self.sh_degree,
            "pair_fingerprint": self.pair_fingerprint,
            "config_fingerprint": self.cfg.fingerprint(),
        }

    def set_extra_state(self, state):
        if state["pair_fingerprint"] != self.pair_fingerprint:
            raise ValueError("Checkpoint belongs to a different dataset pair")
        if state["config_fingerprint"] != self.cfg.fingerprint():
            raise ValueError("Checkpoint config differs; resume requires the same training configuration")
        self.candidates = state["candidates"]
        self.sh_degree = state["sh_degree"]

    def param_groups(self):
        geometry, mobility = [], []
        for bank in self.banks:
            for key, p in bank.params.items():
                (mobility if key == "mobility" else geometry).append(p)
        return {"gaussians": geometry, "mobility": mobility, "joints": list(self.joints.parameters())}

    def make_optimizers(self):
        return {
            name: torch.optim.Adam(params, lr=lr, eps=1e-15)
            for (name, params), lr in zip(
                self.param_groups().items(), (self.cfg.geometry_lr, self.cfg.mobility_lr, self.cfg.joint_lr)
            )
        }

    def samples(self, part, detach=True, stochastic=False):
        values = []
        for state, bank in enumerate(self.banks):
            idx = torch.where(bank.parts == part)[0]
            if len(idx) < self.cfg.min_part_points:
                raise RuntimeError(f"Part {part} has too few reference points")
            # Fixed index samples compare DQ hypotheses; random samples cover mobility variables.
            if len(idx) > self.cfg.geometry_points and self.cfg.implementation != "paper_strict":
                select = (torch.randperm(len(idx), device=idx.device)[:self.cfg.geometry_points]
                          if stochastic else torch.linspace(0, len(idx) - 1, self.cfg.geometry_points, device=idx.device).long())
                idx = idx[select]
            if stochastic:
                if not hasattr(self, "mobility_coverage"):
                    self.mobility_coverage = [torch.zeros(len(b.xyz), dtype=torch.bool, device=self.device) for b in self.banks]
                self.mobility_coverage[state][idx] = True
            xyz, alpha, mob = bank.xyz[idx], bank.params["opacities"][idx].sigmoid(), bank.mobile[idx]
            values.extend((xyz.detach() if detach or state == 1 else xyz, alpha.detach(), mob))
        return values

    def prepare_stage(self, step, pair, optimizers):
        if self.cfg.implementation == "paper_strict":
            from .paper_system import prepare_stage
            return prepare_stage(self, step, pair, optimizers)
        stage, _ = self.cfg.stage_at(step)
        output = self.cfg.output_path()
        output.mkdir(parents=True, exist_ok=True)
        if stage != "reconstruct" and not self.candidates_ready:
            self.candidates = detect_candidates(self, pair, self.cfg)
            self.candidates_ready.fill_(True)
            (output / "candidates.json").write_text(json.dumps(self.candidates, indent=2))
            print(f"Localized {len(self.candidates)} candidate parts ({self.cfg.mode})", flush=True)
        if stage == "joint_refine" and not self.background_completed and self.cfg.implementation == "paper_v2":
            if hasattr(self, "mobility_coverage"):
                coverage = [float(v[b.parts >= 0].float().mean()) for v,b in zip(self.mobility_coverage, self.banks)]
                (output / "mobility_coverage.json").write_text(json.dumps({"fraction":coverage}))
            count = complete_background(self, self.cfg, list(optimizers.values()))
            self.background_completed.fill_(True)
            (output / "background_completion.json").write_text(json.dumps({"added_gaussians":count, "before_joint_warmup":True}))
        if stage == "joint_refine" and not self.joints_ready:
            for c in self.candidates:
                j = c["id"]
                values = [v.detach() for v in self.samples(j)]
                if self.cfg.implementation == "paper_v2":
                    from .dq_warmup import fit_dq_joint
                    best, scores = fit_dq_joint(*values, self.cfg)
                else:
                    best, scores = fit_joint(*values, self.cfg)
                with torch.no_grad():
                    self.joints.real[j].copy_(best[2])
                    self.joints.dual[j].copy_(best[3])
                    self.joints.types[j] = best[1]
                    self.joints.active[j] = True
                (output / f"axis_candidates_{j}.json").write_text(json.dumps(scores, indent=2))
                print(
                    f"Part {j}: {'revolute' if best[1] else 'prismatic'}, geometric loss={best[0]:.6f}",
                    flush=True,
                )
            self.joints_ready.fill_(True)
        if stage == "joint_refine" and not self.background_completed:
            count = complete_background(self, self.cfg, list(optimizers.values()))
            self.background_completed.fill_(True)
            (output / "background_completion.json").write_text(json.dumps({"added_gaussians": count}))
        for name, parameters in self.param_groups().items():
            enabled = (
                (name == "gaussians" and stage in {"reconstruct", "joint_refine"})
                or (name == "mobility" and stage in {"mobility", "mobility_render"})
                or (name == "joints" and stage == "joint_refine")
            )
            for p in parameters:
                p.requires_grad_(enabled)
        if stage == "joint_refine":
            for p in self.banks[1].parameters():
                p.requires_grad_(False)
            self.banks[0].params["features"].requires_grad_(False)
            if self.cfg.implementation == "paper_v2":
                for group in optimizers["gaussians"].param_groups:
                    group["lr"] = self.cfg.geometry_lr * .1
        self.sh_degree = min(3, step // 1000)
        return stage

    def training_loss(self, step, pair, optimizers):
        if self.cfg.implementation == "paper_strict":
            from .paper_system import training_loss
            return training_loss(self, step, pair, optimizers)
        stage = self.prepare_stage(step, pair, optimizers)
        if stage == "complete":
            raise StopIteration("All configured SCAR-GS stages completed")
        # State-balanced deterministic sampling; no majority-state bias from 65 vs 13 views.
        state = step % 2
        frames = pair.selected(state=state)
        frame = frames[random.randrange(len(frames))]
        batch = pair.tensor_batch(frame, self.device)
        self.last_render = None
        losses, pred = {}, {}
        if stage in {"reconstruct", "joint_refine"}:
            bank = self.banks[state] if stage == "reconstruct" else self.banks[0]
            attributes = bank.render_attributes(
                self.joints if stage == "joint_refine" else None, float(state), self.cfg.mobility_threshold
            )
            pred = render(attributes, frame, semantic=self.cfg.mode == "paper", sh_degree=self.sh_degree)
            self.last_render = (bank, pred["info"])
            features, mask = self.target_features(frame) if stage == "reconstruct" else (None, None)
            losses = photometric_loss(pred, batch, self.cfg, features, mask)
            if stage == "joint_refine" and self.cfg.refine_geometry_weight > 0:
                geometry = []
                for c in self.candidates:
                    q, d = self.joints.transform(c["id"])
                    values = self.samples(c["id"], detach=False)
                    geometry.append(
                        cross_mobile(*values, q, d, self.cfg.chamfer_chunk, self.cfg.cross_augmentation)
                    )
                losses["geometry"] = torch.stack(geometry).mean() * self.cfg.refine_geometry_weight
        elif stage == "mobility":
            geometry, regularizers = [], []
            for c in self.candidates:
                values = self.samples(c["id"], stochastic=self.cfg.implementation == "paper_v2")
                geometry.append(cross_static(*values, self.cfg.chamfer_chunk, self.cfg.cross_augmentation))
                regularizers.append(values[2].mean() + values[5].mean())
            losses = {
                "static_geometry": torch.stack(geometry).mean() * self.cfg.geometry_weight,
                "mobility_reg": torch.stack(regularizers).mean() * self.cfg.mobility_reg,
            }
        elif stage == "mobility_render":
            cur, other = self.banks[state], self.banks[1 - state]
            attrs0, attrs1 = cur.render_attributes(), other.render_attributes()
            # Include only candidate static geometry from the other state, retaining full current-scene context.
            mask = other.parts >= 0
            attrs1 = {k: v[mask] for k, v in attrs1.items()}
            attrs1["opacities"] = attrs1["opacities"] * (1 - other.mobile[mask])
            attrs = {k: torch.cat((attrs0[k], attrs1[k])) for k in attrs0}
            pred = render(attrs, frame, semantic=self.cfg.mode == "paper", sh_degree=self.sh_degree)
            losses = photometric_loss(pred, batch, self.cfg)
            losses["mobility_reg"] = other.mobile[mask].mean() * self.cfg.mobility_reg
        return (
            pred,
            losses,
            {"stage": stage, "frame": frame.key, "gaussians": sum(len(b.xyz) for b in self.banks)},
        )

    def target_features(self, frame):
        if self.cfg.mode != "paper":
            return None, None
        path = self.cfg.cache_path() / "features" / f"{frame.key}.npz"
        if not path.exists():
            return None, None  # held-out images have no semantic training cache
        cached = np.load(path)
        ids = torch.as_tensor(cached["mask_ids"], device=self.device).long()
        features = torch.as_tensor(cached["features"], device=self.device)
        if not len(features):
            return None, None
        return features[ids.clamp_min(0)], ids >= 0

    @torch.no_grad()
    def after_step(self, step, optimizers):
        stage, local_step = self.cfg.stage_at(step)
        reconstructing = stage == "reconstruct" or (self.cfg.implementation == "paper_strict" and stage == "reference")
        if reconstructing and self.last_render is not None:
            bank, info = self.last_render
            GaussianStrategy.refine(bank, info, self.cfg, local_step, list(optimizers.values()))
        self.completed_step.fill_(step)
        self.last_render = None

    @torch.no_grad()
    def render_frame(self, frame, progress=None):
        if self.joints_ready:
            attributes = self.banks[0].render_attributes(
                self.joints, frame.state if progress is None else progress, self.cfg.mobility_threshold
            )
        else:
            attributes = self.banks[frame.state].render_attributes()
        return render(attributes, frame, semantic=self.cfg.mode == "paper", sh_degree=self.sh_degree)


def save_checkpoint(path, system, optimizers):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "system": system.state_dict(),
        "optimizers": {k: o.state_dict() for k, o in optimizers.items()},
        "config": asdict(system.cfg),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def normalize_checkpoint(ckpt):
    """Accept both portable .pt and native Nerfstudio .ckpt files."""
    if "system" in ckpt:
        return ckpt
    if "pipeline" not in ckpt:
        raise ValueError("Not a SCAR-GS checkpoint")
    pipeline = ckpt["pipeline"]
    prefix = "_model.core."
    if not any(k.startswith(prefix) for k in pipeline):
        raise ValueError("Nerfstudio checkpoint does not contain a SCAR-GS model")
    extra = pipeline["_extra_state"]
    np_state = extra["numpy_rng"]
    return {
        "system": {k[len(prefix) :]: v for k, v in pipeline.items() if k.startswith(prefix)},
        "optimizers": ckpt["optimizers"],
        "python_rng": extra["python_rng"],
        "numpy_rng": (np_state[0], np.asarray(np_state[1], dtype=np.uint32), *np_state[2:]),
        "torch_rng": extra["torch_rng"],
        "cuda_rng": extra["cuda_rng"],
    }


def restore_checkpoint(path, system):
    ckpt = normalize_checkpoint(torch.load(path, map_location=system.device, weights_only=False))
    system.load_state_dict(ckpt["system"])
    optimizers = system.make_optimizers()  # dynamic bank sizes are restored before constructing optimizers
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(ckpt["optimizers"][name])
    random.setstate(ckpt["python_rng"])
    np.random.set_state(ckpt["numpy_rng"])
    torch.set_rng_state(ckpt["torch_rng"].cpu())
    if ckpt["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng"]])
    return optimizers
