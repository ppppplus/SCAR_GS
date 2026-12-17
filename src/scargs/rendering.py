import torch
import fcntl
from .config import ROOT
from torch.nn import functional as F
from .geometry import qapply, qconj


_backend_ready = False


def ensure_backend():
    global _backend_ready
    if _backend_ready:
        return
    lock = ROOT / ".cache/gsplat_compile.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        # gsplat 1.4 removes its internal JIT lock; serialize initial imports outside that directory.
        from gsplat.cuda._backend import _C

        if _C is None:
            raise RuntimeError("gsplat CUDA backend unavailable; use scripts/run.sh with a CUDA toolkit")
        _backend_ready = True


def render(attributes, frame, semantic=True, sh_degree=0):
    ensure_backend()
    from gsplat import rasterization
    from gsplat.cuda._wrapper import spherical_harmonics

    device = attributes["means"].device
    if device.type != "cuda":
        raise RuntimeError("Gaussian rasterization requires CUDA; geometry and data tools support CPU.")
    view = torch.as_tensor(frame.cv_c2w, device=device, dtype=torch.float32).inverse()[None]
    K = torch.as_tensor(frame.K, device=device, dtype=torch.float32)[None]
    colors = attributes["colors"]
    if sh_degree:
        center = torch.as_tensor(frame.cv_c2w[:3, 3], device=device)
        directions = F.normalize(attributes["means"] - center, dim=-1)
        directions = qapply(qconj(attributes["local_rotations"]), directions)
        coeffs = torch.cat((torch.zeros_like(colors[:, None]), attributes["sh_rest"]), 1)
        colors = (colors + spherical_harmonics(sh_degree, directions, coeffs)).clamp_min(0)
    channels = torch.cat((colors, attributes["features"]), -1) if semantic else colors
    out, alpha, info = rasterization(
        attributes["means"],
        attributes["quats"],
        attributes["scales"],
        attributes["opacities"],
        channels,
        view,
        K,
        frame.width,
        frame.height,
        packed=False,
        render_mode="RGB+ED",
        near_plane=0.05,
        far_plane=100.0,
        rasterize_mode="classic",
    )
    if info["means2d"].requires_grad:
        info["means2d"].retain_grad()
    result = {"rgb": out[0, ..., :3], "depth": out[0, ..., -1], "alpha": alpha[0, ..., 0], "info": info}
    if semantic:
        result["features"] = out[0, ..., 3:-1]
    return result


def ssim(a, b):
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    coords = torch.arange(11, device=a.device, dtype=a.dtype) - 5
    kernel = torch.exp(-coords.square() / (2 * 1.5**2))
    kernel = kernel / kernel.sum()
    window = torch.outer(kernel, kernel)[None, None].expand(a.shape[1], 1, 11, 11)

    def avg(x):
        return F.conv2d(x, window, padding=5, groups=a.shape[1])

    ma, mb = avg(a), avg(b)
    va, vb, cov = avg(a * a) - ma * ma, avg(b * b) - mb * mb, avg(a * b) - ma * mb
    return (
        ((2 * ma * mb + 0.01**2) * (2 * cov + 0.03**2))
        / ((ma * ma + mb * mb + 0.01**2) * (va + vb + 0.03**2))
    ).mean()


def photometric_loss(pred, batch, cfg, features=None, feature_mask=None):
    rgb = (1 - cfg.ssim_weight) * F.l1_loss(pred["rgb"], batch["rgb"]) + cfg.ssim_weight * (
        1 - ssim(pred["rgb"], batch["rgb"])
    )
    valid = batch["valid"] & torch.isfinite(pred["depth"])
    depth = (
        (pred["depth"][valid] - batch["depth"][valid]).abs().mean()
        if valid.any()
        else pred["depth"].sum() * 0
    )
    loss = {"rgb": rgb * cfg.rgb_weight, "depth": depth * cfg.depth_weight}
    if features is not None and feature_mask.any():
        loss["semantic"] = (
            F.l1_loss(pred["features"][feature_mask], features[feature_mask]) * cfg.semantic_weight
        )
    return loss
