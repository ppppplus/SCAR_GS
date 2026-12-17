"""Bind VLM decisions to SAM regions and visible 3D support; no simulator labels."""

from collections import Counter
import hashlib
import json
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch
from .rendering import render
from .semantics import SemanticEncoder
from .vlm import GeminiVerifier, image_bytes


def projected_membership(points, frame, depth, mask, tolerance=0.06):
    """Return selected/visible point indices, rejecting occluded and off-image points."""
    camera = (points - frame.cv_c2w[:3, 3]) @ frame.cv_c2w[:3, :3]
    uvw = camera @ frame.K.T
    uv = np.rint(uvw[:, :2] / np.maximum(uvw[:, 2:], 1e-6)).astype(np.int64)
    inside = ((camera[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < frame.width)
              & (uv[:, 1] >= 0) & (uv[:, 1] < frame.height))
    ids = np.flatnonzero(inside)
    x, y = uv[ids, 0], uv[ids, 1]
    z = depth[y, x]
    keep = (z > 0) & (np.abs(camera[ids, 2] - z) <= tolerance)
    ids, x, y = ids[keep], x[keep], y[keep]
    return ids[mask[y, x]], ids


def support_overlap(a, b):
    """Overlap coefficient tolerates partial views, but does not merge nearby instances."""
    if not len(a) or not len(b):
        return 0.0
    return len(np.intersect1d(a, b, assume_unique=True)) / min(len(a), len(b))


def fuse_regions(proposals, threshold=0.2):
    # Strongest shared support first; both articulated states must agree.
    groups = [[p] for p in proposals]
    while True:
        best, score = None, threshold
        for i in range(len(groups)):
            for j in range(i):
                # Two separately returned objects in one view cannot be one instance.
                if {p['view'] for p in groups[i]} & {p['view'] for p in groups[j]}:
                    continue
                overlaps = [min(support_overlap(a['selected'][s], b['selected'][s]) for s in (0, 1))
                            for a in groups[i] for b in groups[j]]
                value = max(overlaps, default=0)
                if value > score:
                    best, score = (i, j), value
        if best is None:
            return groups
        i, j = best
        groups[j].extend(groups.pop(i))


def consensus_mask(group, state, count, threshold=0.5, min_votes=2):
    positive, visible = np.zeros(count, np.int32), np.zeros(count, np.int32)
    for p in group:
        positive[p['selected'][state]] += 1
        visible[p['visible'][state]] += 1
    return (positive >= min_votes) & (positive / np.maximum(visible, 1) >= threshold)


def supported_component(points, mask, group, state, radius):
    """Keep the connected surface with strongest repeated support for this VLM instance."""
    ids = np.flatnonzero(mask)
    if not len(ids):
        return mask
    pairs = cKDTree(points[ids]).query_pairs(radius, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(ids), len(ids)))
    _, labels = connected_components(graph, directed=False)
    votes = np.zeros(len(points))
    for p in group:
        votes[p['selected'][state]] += 1
    scores = np.bincount(labels, weights=votes[ids])
    result = np.zeros_like(mask)
    result[ids[labels == scores.argmax()]] = True
    return result


@torch.no_grad()
def detect_grounded_candidates(system, pair, cfg):
    encoder = SemanticEncoder(cfg, sam=True)
    verifier = GeminiVerifier(cfg.vlm_model, cfg.cache_path() / 'vlm_grounded')
    cache = cfg.cache_path() / 'grounded_sam'
    cache.mkdir(parents=True, exist_ok=True)
    output = cfg.output_path() / 'grounding'
    output.mkdir(parents=True, exist_ok=True)
    points = [b.xyz.detach().cpu().numpy() for b in system.banks]
    proposals, decisions = [], []
    for frame in pair.selected(state=1):
        pred = render(system.banks[0].render_attributes(), frame, sh_degree=system.sh_degree)
        before = pred['rgb'].clamp(0, 1).cpu().numpy()
        depth0 = pred['depth'].cpu().numpy()
        data = pair.read(frame.key)
        signature = hashlib.sha256(image_bytes(before) + cfg.sam_config.encode()
                                   + str(cfg.sam_checkpoint).encode() + b'points24-area50-v1').hexdigest()
        path = cache / f'{signature}.npy'
        if path.exists():
            ids0 = np.load(path)
        else:
            masks = encoder.sam.generate(np.uint8(before * 255))
            masks = sorted((m for m in masks if m['area'] >= cfg.min_candidate_pixels),
                           key=lambda m: m['area'], reverse=True)
            ids0 = np.full(before.shape[:2], -1, np.int32)
            for i, mask in enumerate(masks):
                ids0[mask['segmentation']] = i
            np.save(path, ids0)
        with np.load(cfg.cache_path() / 'raw' / f'{frame.key}.npz') as raw:
            ids1 = raw['mask_ids'].copy()
        result = verifier.verify_regions(before, data['rgb'], ids0, ids1)
        decisions.append({'frame': frame.key, 'result': result})
        (output / 'decisions.json').write_text(json.dumps(decisions, indent=2))
        print(f"Grounded {frame.key}: {len(result['changes'])} moving instances", flush=True)
        for change in result['changes']:
            if change['confidence'] < 0.5:
                continue
            selected, visible = [], []
            for state, ids, depth in ((0, ids0, depth0), (1, ids1, data['depth'])):
                mask = np.isin(ids, change['before_ids' if state == 0 else 'after_ids'])
                Image.fromarray(np.uint8(mask) * 255).save(output / f'{frame.key}_{len(proposals)}_{state}.png')
                a, v = projected_membership(points[state], frame, depth, mask)
                selected.append(a)
                visible.append(v)
            if min(map(len, selected)) < cfg.min_part_points:
                continue
            proposals.append({'view': frame.key, 'selected': selected, 'visible': visible, **change})
    groups = fuse_regions(proposals)
    candidates = []
    for group in sorted(groups, key=len, reverse=True):
        if len(group) < cfg.min_candidate_views:
            continue
        masks = [consensus_mask(group, s, len(points[s]), cfg.grounding_vote_fraction,
                                cfg.min_candidate_views) for s in (0, 1)]
        if cfg.grounding_component_filter:
            masks = [supported_component(points[s], masks[s], group, s, cfg.voxel_size * 3)
                     for s in (0, 1)]
        masks = [torch.as_tensor(m, device=cfg.device) & (b.parts < 0)
                 for m, b in zip(masks, system.banks)]
        if min(m.sum().item() for m in masks) < cfg.min_part_points:
            continue
        if len(candidates) >= cfg.max_joints:
            raise RuntimeError('Grounded instance count exceeds max_joints')
        j = len(candidates)
        for bank, mask in zip(system.banks, masks):
            bank.parts[mask] = j
            bank.params['mobility'][mask] = 0
        description = Counter(p['description'] for p in group).most_common(1)[0][0]
        motions = Counter(p['motion'] for p in group)
        motion, votes = motions.most_common(1)[0]
        candidates.append({'id': j, 'description': description, 'mode': 'paper',
                           'views': sorted(p['view'] for p in group),
                           'motion_hint': motion if votes / len(group) >= 0.75 else 'uncertain',
                           'motion_votes': dict(motions),
                           'center': points[0][masks[0].cpu().numpy()].mean(0).tolist(),
                           'point_counts': [int(m.sum()) for m in masks],
                           'feature': system.banks[0].params['features'][masks[0]].mean(0).cpu().tolist()})
    (output / 'summary.json').write_text(json.dumps({'view_proposals': len(proposals),
        'fused_groups': len(groups), 'accepted_instances': len(candidates)}, indent=2))
    del encoder
    torch.cuda.empty_cache()
    if not candidates:
        raise RuntimeError('No spatially verified candidates; inspect grounding/ (no GT fallback).')
    return candidates
