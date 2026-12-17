"""Occlusion-aware inspection of the final canonical semantic and articulated GS."""
from pathlib import Path
from colorsys import hsv_to_rgb
import numpy as np
import torch
from PIL import Image, ImageDraw

from .pipeline import sha256, write_json
from .rendering import render

PALETTE = [(150, 150, 150), (239, 83, 80), (66, 165, 245), (102, 187, 106),
           (255, 202, 40), (171, 71, 188), (255, 112, 67)]


def fit_projection(features):
    """One deterministic PCA basis and robust color range for the whole scene."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 3 or not np.isfinite(x).all():
        raise ValueError('Expected finite semantic features with at least three channels')
    mean = x.mean(0)
    centered = x - mean
    _, vectors = np.linalg.eigh(centered.T @ centered / max(len(x), 1))
    basis = vectors[:, -3:][:, ::-1].copy()
    for j in range(3):
        if basis[np.abs(basis[:, j]).argmax(), j] < 0:
            basis[:, j] *= -1
    projected = centered @ basis
    low, high = np.quantile(projected, [.02, .98], axis=0)
    return {k: v.tolist() for k, v in {'mean': mean, 'basis': basis, 'low': low, 'high': high}.items()}


def semantic_colors(features, alpha, projection):
    """Unpremultiply rendered latent features before applying the shared PCA."""
    x = features / np.maximum(alpha[..., None], 1e-6)
    p = (x - np.asarray(projection['mean'])) @ np.asarray(projection['basis'])
    low, high = np.asarray(projection['low']), np.asarray(projection['high'])
    rgb = np.clip((p - low) / np.maximum(high - low, 1e-6), 0, 1)
    rgb[alpha < .05] = 0
    return rgb


def motion_classes(parts, mobile, active, threshold=.1):
    """Class zero is stationary, including inactive and subthreshold parts."""
    ids = torch.where(active)[0].tolist()
    classes = torch.zeros_like(parts)
    for label, joint in enumerate(ids, 1):
        classes[(parts == joint) & (mobile > threshold)] = label
    return classes, ids


def tile(rgb, title):
    im = Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255)).resize((640, 360))
    out = Image.new('RGB', (640, 388))
    out.paste(im, (0, 28))
    ImageDraw.Draw(out).text((10, 8), title, fill='white')
    return out


@torch.no_grad()
def generate(root, cfg, pair, model):
    root = Path(root).resolve()
    folder = root / 'validate/semantic_parts'
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = root / 'physical/latest.pt'
    digest = sha256(checkpoint)
    bank = model.banks[0]
    classes, ids = motion_classes(bank.parts, bank.mobile, model.joints.active)
    projection = fit_projection(bank.params['features'].detach().cpu().numpy())
    palette = [tuple(c/255 for c in rgb) for rgb in PALETTE[:len(ids) + 1]]
    palette.extend(hsv_to_rgb((i * .61803398875) % 1, .7, .9)
                   for i in range(len(PALETTE), len(ids) + 1))
    palette = np.asarray(palette, dtype=np.float32)
    onehot = torch.nn.functional.one_hot(classes, len(ids) + 1).float()
    rows = []
    for state in (0, 1):
        attributes = bank.render_attributes(model.joints, float(state), .1)
        for frame in pair.selected('eval', state):
            prediction = render(attributes, frame, semantic=True, sh_degree=3)
            assert all(torch.isfinite(prediction[k]).all() for k in ['rgb', 'features', 'alpha'])
            alpha = prediction['alpha'].cpu().numpy()
            semantic = semantic_colors(prediction['features'].cpu().numpy(), alpha, projection)
            # Rasterize all classes together: foreground opacity occludes labels behind it.
            labels = render({**attributes, 'features': onehot}, frame, semantic=True, sh_degree=0)
            weights = labels['features'].cpu().numpy()
            assert np.isfinite(weights).all()
            winner = weights.argmax(-1)
            part_rgb = palette[winner].copy()
            part_rgb[alpha < .05] = 0
            separated = []
            for mask in (classes == 0, classes > 0):
                if bool(mask.any()):
                    subset = {k: v[mask] for k, v in attributes.items()}
                    result = render(subset, frame, semantic=False, sh_degree=3)['rgb']
                    assert torch.isfinite(result).all()
                    separated.append(result.cpu().numpy())
                else:
                    separated.append(np.zeros_like(semantic))
            panels = [pair.read(frame.key)['rgb'], prediction['rgb'].cpu().numpy(), semantic,
                      part_rgb, *separated]
            names = ['observed', 'rgb', 'semantic', 'parts', 'static', 'dynamic']
            titles = ['Observed RGB', 'Final articulated GS', 'Semantic latent PCA (not class IDs)',
                      'Visible static / dynamic labels', 'Static RGB (dynamic hidden)',
                      'Dynamic RGB (static hidden)']
            overview = Image.new('RGB', (1920, 814))
            paths = {}
            for i, (rgb, name, title) in enumerate(zip(panels, names, titles)):
                path = folder / f'{frame.key}_{name}.png'
                Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255)).save(path)
                paths[name] = str(path)
                overview.paste(tile(rgb, title), ((i % 3) * 640, (i // 3) * 388))
            draw = ImageDraw.Draw(overview)
            x = 10
            for label, joint in enumerate([None, *ids]):
                draw.rectangle((x, 786, x + 16, 802), fill=PALETTE[label])
                draw.text((x + 24, 790), 'Static' if joint is None else f'Dynamic part {joint}', fill='white')
                x += 200
            draw.text((x + 10, 790), f'State {state} | view {frame.key} | black: no coverage', fill='white')
            path = folder / f'{frame.key}_overview.jpg'
            overview.save(path, quality=94)
            rows.append({'frame': frame.key, 'state': state, 'overview': str(path), 'images': paths,
                         'visible_class_pixels': [int(((winner == i) & (alpha >= .05)).sum())
                                                  for i in range(len(ids) + 1)]})
    assert sha256(checkpoint) == digest, 'Visualization must not modify the trained model'
    files = {p.name: sha256(p) for p in folder.iterdir() if p.suffix in {'.png', '.jpg'}}
    report = {'checkpoint': str(checkpoint), 'checkpoint_sha256': digest, 'checkpoint_unchanged': True,
              'GT_used': False, 'canonical_bank': 0, 'motion_threshold': .1,
              'semantic_method': 'alpha-normalized rasterized latent features; scene-wide PCA; 2/98 percentiles',
              'semantic_colors_are_class_labels': False, 'projection': projection,
              'part_render_method': 'front-to-back alpha-composited one-hot classes, dominant class per pixel',
              'separate_rgb_note': 'Other group hidden, so previously occluded surfaces can appear',
              'palette': [{'class': i, 'part_id': j, 'rgb': PALETTE[i]} for i, j in enumerate([None, *ids])],
              'frames': rows, 'files_sha256': files}
    write_json(folder / 'manifest.json', report)
    return report
