"""Render all estimated joints together, using only saved motion and observed views."""
from dataclasses import replace
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import torch

from .rendering import render


def select_views(pair, parts, project):
    """Greedily cover joints with complementary views of their open and closed poses."""
    candidates = pair.selected('eval', 1) + pair.selected('eval', 0)
    coverage = []
    for frame in candidates:
        depth = pair.read(frame.key)['depth']
        fractions = []
        for endpoints in parts:
            visible = []
            for xyz in endpoints:
                uv, z = project(xyz, frame)
                pixels = np.rint(uv).astype(int)
                x, y = pixels.T
                inside = (z > .1) & (x >= 0) & (x < frame.width) & (y >= 0) & (y < frame.height)
                depths = depth[y[inside], x[inside]]
                visible.append(float(np.count_nonzero((depths > 0) & (z[inside] <= depths + .1))) / len(xyz))
            fractions.append(visible)
        coverage.append(fractions)
    scores = np.asarray(coverage)
    selected, best = [], np.zeros_like(scores[0])
    remaining = list(range(len(candidates)))
    while remaining and len(selected) < 3:
        i = max(remaining, key=lambda j: np.maximum(best, scores[j]).sum())
        updated = np.maximum(best, scores[i])
        if len(selected) >= 2 and (updated - best).max() < .12:
            break
        best = updated
        selected.append((candidates[i], scores[i].tolist()))
        remaining.remove(i)
    return selected


@torch.no_grad()
def generate(folder, pair, bank, joints, project):
    from .geometry import dq_apply

    part_ids = torch.where(joints.active)[0].tolist()
    parts = []
    for j in part_ids:
        points = bank.xyz[(bank.parts == j) & (bank.mobile > .1)]
        stride = max(1, (len(points) + 2047) // 2048)
        samples = points[::stride]
        parts.append((samples.cpu().numpy(), dq_apply(*joints.transform(j), samples).cpu().numpy()))
    views = select_views(pair, parts, project)
    # Render at twice the training image scale. Keep parallel tiles for parts on opposite walls.
    frames = [replace(frame, width=frame.width*2, height=frame.height*2,
                      K=frame.K*np.array([[2], [2], [1]], dtype=frame.K.dtype)) for frame, _ in views]
    tile_width, tile_height = max(f.width for f in frames), max(f.height for f in frames)
    columns = min(len(frames), 2)
    width, height = columns * tile_width, ((len(frames) + 1) // 2) * tile_height
    fps = 24
    opening = .5 - .5*np.cos(np.linspace(0, np.pi, 37))
    progress = np.r_[np.zeros(8), opening, np.ones(8), opening[-2::-1], np.zeros(7)]
    mp4, gif = folder/'combined_motion.mp4', folder/'combined_motion.gif'
    temp_mp4, temp_gif = folder/'combined_motion.tmp.mp4', folder/'combined_motion.tmp.gif'
    try:
        with subprocess.Popen([
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
            '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0',
            '-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'fast', '-crf', '17',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temp_mp4),
        ], stdin=subprocess.PIPE) as encoder:
            for amount in progress:
                attrs = bank.render_attributes(joints, float(amount), .1)
                canvas = Image.new('RGB', (width, height), (20, 24, 29))
                for i, frame in enumerate(frames):
                    rgb = render(attrs, frame, semantic=False, sh_degree=3)['rgb']
                    assert torch.isfinite(rgb).all()
                    image = Image.fromarray((rgb.clamp(0, 1)*255).byte().cpu().numpy())
                    canvas.paste(image, ((i % columns)*tile_width, (i // columns)*tile_height))
                if len(frames) == 3:
                    draw = ImageDraw.Draw(canvas)
                    draw.text((tile_width + 28, tile_height + 30),
                              f'{len(part_ids)} estimated joints · {amount:.0%} open', fill='white')
                encoder.stdin.write(canvas.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError('ffmpeg failed to encode combined motion MP4')
        subprocess.run([
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', str(temp_mp4),
            '-filter_complex_threads', '2', '-filter_complex',
            'fps=16,split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=bayer:bayer_scale=3',
            '-loop', '0', str(temp_gif),
        ], check=True)
        temp_mp4.replace(mp4)
        temp_gif.replace(gif)
    finally:
        temp_mp4.unlink(missing_ok=True)
        temp_gif.unlink(missing_ok=True)
    return {'part_ids':part_ids, 'views':[{'frame':frame.key, 'visible_fractions_closed_open':fractions}
                                        for frame,fractions in views],
            'mp4':str(mp4), 'gif':str(gif), 'size':[width,height], 'fps':fps,
            'frames':len(progress), 'duration_seconds':len(progress)/fps, 'GT_inputs':False}
