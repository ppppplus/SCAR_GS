from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import qmul


class GaussianBank(nn.Module):
    def __init__(self, cloud):
        super().__init__()
        xyz = torch.as_tensor(cloud["xyz"], dtype=torch.float32)
        n = len(xyz)
        if n < 4:
            raise ValueError("At least four initialized points required")
        distance = cKDTree(cloud["xyz"]).query(cloud["xyz"], k=4)[0][:, 1:].mean(1)
        scale = torch.as_tensor(distance, dtype=torch.float32).clamp(0.003, 0.1)
        q = torch.zeros(n, 4)
        q[:, 0] = 1
        rgb = torch.as_tensor(cloud["rgb"], dtype=torch.float32).clamp(1e-4, 1 - 1e-4)
        self.params = nn.ParameterDict(
            {
                "means": nn.Parameter(xyz),
                "quats": nn.Parameter(q),
                "scales": nn.Parameter(scale.log()[:, None].repeat(1, 3)),
                "opacities": nn.Parameter(torch.full((n,), 0.0)),
                "colors": nn.Parameter(torch.logit(rgb)),
                "sh_rest": nn.Parameter(torch.zeros(n, 15, 3)),
                "features": nn.Parameter(torch.as_tensor(cloud["features"], dtype=torch.float32)),
                "mobility": nn.Parameter(torch.full((n,), -2.0)),
            }
        )
        self.register_buffer("parts", torch.full((n,), -1, dtype=torch.long))
        self.register_buffer("source_ids", torch.as_tensor(cloud["source_ids"], dtype=torch.long))

    @property
    def xyz(self):
        return self.params["means"]

    @property
    def mobile(self):
        return self.params["mobility"].sigmoid() * (self.parts >= 0)

    def render_attributes(self, joints=None, progress=0.0, threshold=0.5):
        p = self.params
        xyz, quats = p["means"], F.normalize(p["quats"], dim=-1)
        local_rotations = torch.zeros_like(quats)
        local_rotations[:, 0] = 1
        if joints is not None:
            xyz, quats = xyz.clone(), quats.clone()
            for j in torch.where(joints.active)[0].tolist():
                mask = (self.parts == j) & (self.mobile.detach() > threshold)
                q, d = joints.transform(j, progress[j] if isinstance(progress, dict) else progress)
                from .geometry import dq_apply

                xyz[mask] = dq_apply(q, d, xyz[mask])
                quats[mask] = qmul(q, quats[mask])
                local_rotations[mask] = q
        return {
            "means": xyz,
            "quats": quats,
            "scales": p["scales"].exp().clamp(0.001, 0.3),
            "opacities": p["opacities"].sigmoid(),
            "colors": p["colors"].sigmoid(),
            "sh_rest": p["sh_rest"],
            "features": p["features"],
            "local_rotations": local_rotations,
        }

    @torch.no_grad()
    def reindex(self, indices, optimizers=(), offsets=None):
        """Atomically synchronize all attributes and Adam moments when pruning/splitting."""
        for key, old in list(self.params.items()):
            new = nn.Parameter(old[indices].clone(), requires_grad=old.requires_grad)
            if key == "means" and offsets is not None:
                new.add_(offsets)
            self.params[key] = new
            for opt in optimizers:
                for group in opt.param_groups:
                    group["params"] = [new if p is old else p for p in group["params"]]
                if old in opt.state:
                    state = opt.state.pop(old)
                    opt.state[new] = {
                        k: v[indices].clone() if torch.is_tensor(v) and v.shape == old.shape else v
                        for k, v in state.items()
                    }
        self.parts = self.parts[indices]
        self.source_ids = self.source_ids[indices]

    @torch.no_grad()
    def append(self, other, mask, optimizers=()):
        count = int(mask.sum())
        for key, old in list(self.params.items()):
            new = nn.Parameter(
                torch.cat((old, other.params[key][mask].detach())), requires_grad=old.requires_grad
            )
            self.params[key] = new
            for opt in optimizers:
                for group in opt.param_groups:
                    group["params"] = [new if p is old else p for p in group["params"]]
                if old in opt.state:
                    state = opt.state.pop(old)
                    opt.state[new] = {
                        k: torch.cat((v, torch.zeros_like(v[:1]).expand(count, *v.shape[1:])))
                        if torch.is_tensor(v) and v.shape == old.shape
                        else v
                        for k, v in state.items()
                    }
        self.parts = torch.cat((self.parts, torch.full_like(other.parts[mask], -1)))
        self.source_ids = torch.cat((self.source_ids, other.source_ids[mask]))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for key, old in list(self.params.items()):
            name = prefix + "params." + key
            if name in state_dict and old.shape != state_dict[name].shape:
                old.data = torch.empty_like(state_dict[name], device=old.device)
        for key in ("parts", "source_ids"):
            name = prefix + key
            if name in state_dict:
                setattr(self, key, torch.empty_like(state_dict[name], device=self.xyz.device))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class GaussianStrategy:
    """Projected-gradient splitting during reconstruction, with synchronized custom channels."""

    @staticmethod
    @torch.no_grad()
    def refine(bank, info, cfg, step, optimizers):
        if not cfg.densify_every or step == 0 or step % cfg.densify_every or step >= cfg.densify_until:
            return
        projected = info.get("means2d")
        if projected is None or projected.grad is None:
            return
        grad = projected.grad[0].norm(dim=-1)
        radii = info["radii"][0]
        if radii.ndim > 1:
            radii = radii.max(-1).values
        keep = torch.where(bank.params["opacities"].sigmoid() > 0.005)[0]
        if len(keep) < 4:
            return
        candidates = torch.where((grad > cfg.densify_grad) & (radii > 0))[0]
        cap = max(0, min(cfg.max_gaussians - len(keep), len(bank.xyz) // 10))
        candidates = candidates[torch.argsort(grad[candidates], descending=True)[:cap]]
        indices = torch.cat((keep, candidates))
        offsets = torch.zeros_like(bank.xyz[indices])
        offsets[len(keep) :] = (
            torch.randn_like(offsets[len(keep) :]) * bank.params["scales"][candidates].exp() * 0.3
        )
        bank.reindex(indices, optimizers, offsets)
