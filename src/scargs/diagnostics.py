"""Render learned motion and axis overlays without accessing ground truth."""

import numpy as np
from PIL import Image, ImageDraw
import torch
from .rendering import render


@torch.no_grad()
def motion_image(system, frame):
    bank = system.banks[0]
    attrs = bank.render_attributes(
        system.joints if system.joints_ready else None, float(frame.state), system.cfg.mobility_threshold
    )
    m = bank.mobile
    attrs["colors"] = torch.stack((m, torch.zeros_like(m), 1 - m), -1)
    return render(attrs, frame, semantic=False)["rgb"].clamp(0, 1).cpu().numpy()


def axis_overlay(image, joints, frame, centers=None):
    image = Image.fromarray(np.uint8(np.clip(image, 0, 1) * 255))
    draw = ImageDraw.Draw(image)
    w2c = np.linalg.inv(frame.cv_c2w)
    for joint in joints:
        center = joint["pivot"]
        if center is None:
            center = (centers or {}).get(joint["part_id"])
        if center is None:
            continue
        center, axis = np.asarray(center), np.asarray(joint["axis"])
        points = np.stack((center - 0.3 * axis, center + 0.3 * axis))
        camera = points @ w2c[:3, :3].T + w2c[:3, 3]
        if (camera[:, 2] <= 0).any():
            continue
        uv = camera @ frame.K.T
        uv = uv[:, :2] / uv[:, 2:]
        if not np.isfinite(uv).all():
            continue
        color = (255, 220, 0) if joint["type"] == "revolute" else (0, 255, 120)
        draw.line([tuple(p) for p in uv], fill=color, width=3)
        draw.text(tuple(uv[1]), f"{joint['part_id']} {joint['type']}", fill=color)
    return image
