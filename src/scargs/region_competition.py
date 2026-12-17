"""Resolve overlapping motion tracks only when observed surfaces identify one shared motion."""
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from .automatic_motion import _transform, moving_evidence
from .data import backproject


# Measurement units shared with observed_faces.registration and RGB-D track fitting.
RESIDUAL_CAP = .075
DEPTH_SUPPORT_RADIUS = .04
FIT_TOLERANCE = .02


def _voxel_mean(views):
    samples = np.concatenate(views)
    cells, inv, counts = np.unique(np.floor(samples[:, :3] / .008).astype(int),
                                   axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(cells), 6))
    np.add.at(sums, inv, samples)
    return sums / counts[:, None]


def _fold_surfaces(pair, state, patches, opposite, motions, keep_frames=None):
    """Sample source patches and a common target, including the static twin.

    The target contains all observed depth surfaces within range of a scored
    query. A point near a seed stays within the same radius after a rigid
    transform.
    """
    trees = [cKDTree(p) for p in patches]
    bounds = []
    for p in opposite:
        for row in motions:
            predicted = _transform(p, row, 1-state)
            margin = DEPTH_SUPPORT_RADIUS + RESIDUAL_CAP + .008*np.sqrt(3)
            bounds.append((predicted.min(0)-margin, predicted.max(0)+margin))
    for p in patches:
        bounds.append((p.min(0)-DEPTH_SUPPORT_RADIUS, p.max(0)+DEPTH_SUPPORT_RADIUS))

    pooled, groups = [[], []], [[[], []] for _ in patches]
    for index, frame in enumerate(pair.selected('train', state)):
        fold = index % 2
        if keep_frames is not None and frame.key not in keep_frames:
            continue
        obs = pair.read(frame.key)
        xyz, valid = backproject(obs['depth'], frame.K, frame.cv_c2w)
        xyz = xyz[valid]
        inside = np.zeros(len(xyz), bool)
        for lo, hi in bounds:
            inside |= ((xyz >= lo) & (xyz <= hi)).all(1)
        if not inside.any():
            continue
        hits = np.column_stack((xyz[inside], .1 * obs['rgb'][valid][inside]))
        pooled[fold].append(hits)
        for group, tree in zip(groups, trees):
            keep = np.isfinite(tree.query(hits[:, :3], distance_upper_bound=DEPTH_SUPPORT_RADIUS)[0])
            # Same minimum per camera and number of cameras as depth_support.
            if keep.sum() >= 12:
                group[fold].append(hits[keep])
    counts = [[len(v) for v in group] for group in groups]
    if min(min(v) for v in counts) < 2:
        return None, None, counts
    return ([_voxel_mean(v) for v in pooled],
            [[_voxel_mean(v) for v in group] for group in groups], counts)


def _score_motions(pair, patches, rows, keep_frames=None):
    motions = [*rows, {'R': np.eye(3), 't': np.zeros(3)}]
    sides = [_fold_surfaces(pair, s, patches[s], patches[1-s], motions, keep_frames) for s in (0, 1)]
    record = {'views_state_patch_fold': [side[2] for side in sides]}
    if any(side[0] is None for side in sides):
        return None, dict(record, reason='insufficient_views')

    # Axes are state, source patch, camera fold, and motion.
    # Patches and member motions follow discovery_ids, with identity last.
    costs = np.zeros((2, len(patches[0]), 2, len(motions)))
    medians = np.zeros_like(costs)
    for s, (_, groups, _) in enumerate(sides):
        for fold, target in enumerate(sides[1-s][0]):
            tree = cKDTree(target)
            for j, group in enumerate(groups):
                hits = group[fold]
                for k, row in enumerate(motions):
                    query = np.column_stack((_transform(hits[:, :3], row, s), hits[:, 3:]))
                    distance = tree.query(query, distance_upper_bound=RESIDUAL_CAP)[0]
                    capped = np.minimum(distance, RESIDUAL_CAP)
                    costs[s, j, fold, k] = capped.mean()
                    medians[s, j, fold, k] = np.median(capped)
    record.update(capped_mean_m=costs.tolist(), capped_median_m=medians.tolist())
    for k in range(len(motions) - 1):
        alternative = np.delete(costs, k, axis=-1).min(axis=-1)
        if ((medians[..., k] <= FIT_TOLERANCE).all() and
                (costs[..., k] + FIT_TOLERANCE < alternative).all()):
            return k, dict(record, reason='replicated_shared_motion')
    return None, dict(record, reason='no_single_dominant_motion')


def _score_pair(pair, patches, rows):
    return _score_motions(pair, patches, rows)


def competing_tracks(pair, clouds, evidence, labels, tracks, supports):
    """Resolve two-state seed competition one connected component at a time."""
    neighbors = [set() for _ in tracks]
    for a, b in combinations(range(len(tracks)), 2):
        if all(np.intersect1d(supports[a][s][0], supports[b][s][0], assume_unique=True).size
               for s in (0, 1)):
            neighbors[a].add(b)
            neighbors[b].add(a)

    seen, drop, records = set(), set(), []
    for start, adjacent in enumerate(neighbors):
        if not adjacent or start in seen:
            continue

        ids, pending = [], [start]
        seen.add(start)
        while pending:
            j = pending.pop()
            ids.append(j)
            new_members = neighbors[j] - seen
            seen.update(new_members)
            pending.extend(new_members)
        ids.sort()

        rows = [tracks[j] for j in ids]
        record = {'discovery_ids': [r['region_support']['discovery_ids'] for r in rows]}
        records.append(record)
        if len(ids) > 2:
            edges = [[a, b] for a, b in combinations(ids, 2) if b in neighbors[a]]
            record.update(component_size=len(ids), track_indices=ids,
                          overlap_edges=edges, released_discovery_ids=[])
            if len(edges) != len(ids) * (len(ids) - 1) // 2:
                record['reason'] = 'non_clique_component'
                continue

        masks = [[labels[s] == j for j in ids] for s in (0, 1)]
        free_fractions = []
        for s in (0, 1):
            votes = moving_evidence(*evidence[s])
            free_fractions.append([
                float(votes[mask].mean()) if mask.any() else 0.0
                for mask in masks[s]
            ])
        record['moving_vote_fractions'] = free_fractions
        if not (np.asarray(free_fractions) > .5).all():
            record['reason'] = 'insufficient_free_space_evidence'
            continue

        patches = [[clouds[s][mask] for mask in masks[s]] for s in (0, 1)]
        scorer = _score_pair if len(ids) == 2 else _score_motions
        winner, scores = scorer(pair, patches, rows)
        record.update(scores)
        if winner is None:
            continue

        record['winning_discovery_ids'] = record['discovery_ids'][winner]
        released = [k for k in range(len(ids)) if k != winner]
        drop.update(ids[k] for k in released)
        if len(ids) > 2:
            record['released_discovery_ids'] = [record['discovery_ids'][k] for k in released]

    return drop, records
