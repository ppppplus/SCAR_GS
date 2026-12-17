"""Train-view measurements for checking a frozen two-state joint."""
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .observed_faces import depth_support
from .planar_motion import _dominant_plane
from .geometry import dq_translation


def observe_part(pair, seeds):
    """Use the same pre-refinement membership for all motion hypotheses."""
    views = [[[], []], [[], []]]
    clouds = [depth_support(pair, state, seed, view_keys=views[state])
              for state, seed in enumerate(seeds)]
    coverage = [[spatial_widths(cloud).tolist() for cloud in side] for side in clouds]
    audit = {'view_keys': views, 'occupied_voxels': [[len(c) for c in side] for side in clouds],
             'principal_rms_widths_m': coverage}
    return list(zip(*clouds)), audit


def spatial_widths(cloud):
    xyz = cloud[:, :3]
    if len(xyz) < 3:
        return np.zeros(3)
    return np.linalg.svd(xyz - xyz.mean(0), compute_uv=False) / np.sqrt(len(xyz))


class SurfacePair:
    """Equal voxel weight, capped bidirectional distances, both sides reported in meters."""
    def __init__(self, clouds):
        self.xyz = tuple(c[:, :3] for c in clouds)
        self.trees = [cKDTree(c) for c in self.xyz]

    def score(self, rotation, translation):
        x, y = self.xyz
        if not len(x) or not len(y):
            return None
        moved = (x @ rotation.T + translation, (y - translation) @ rotation)
        return [float(np.minimum(tree.query(p, distance_upper_bound=.075)[0], .075).mean())
                for tree, p in zip(reversed(self.trees), moved)]


def pose_axis(rotation, translation):
    vec = Rotation.from_matrix(rotation).as_rotvec()
    if np.linalg.norm(vec) < np.deg2rad(1):
        vec = translation
    return vec / max(1.e-12, np.linalg.norm(vec))


def axis_difference(a, b):
    return float(np.rad2deg(np.arccos(np.clip(abs(a @ b), 0, 1))))


def _axis_pose(axis, incumbent, center, revolute):
    """Change direction only, preserving magnitude and the center action in its allowed plane."""
    r, t = incumbent
    original = pose_axis(r, t)
    axis = -axis if axis @ original < 0 else axis
    if not revolute:
        return np.eye(3), axis * np.linalg.norm(t)
    rotation = Rotation.from_rotvec(axis * Rotation.from_matrix(r).magnitude()).as_matrix()
    shift = r @ center + t - rotation @ center
    return rotation, shift - axis * (shift @ axis)


def _surface_axis(clouds, incumbent, revolute):
    if revolute:
        planes = [_dominant_plane(c[:, :3]) for c in clouds]
        if any(p is None for p in planes):
            return None
        axis = np.cross(planes[0][3], planes[1][3])
        if np.linalg.norm(axis) < .20:  # near-parallel planes do not identify a line
            return None
        return axis / np.linalg.norm(axis)
    # One symmetric translation update from nearby observed material. Color helps
    # avoid tangential slides on uniform or partially occluded surfaces.
    x, y = (c.copy() for c in clouds)
    x[:, 3:] *= .10
    y[:, 3:] *= .10
    x[:, :3] += incumbent[1]
    offsets = []
    for source, target, sign in ((x, y, 1), (y, x, -1)):
        distance, ids = cKDTree(target).query(source, distance_upper_bound=.04)
        valid = np.isfinite(distance)
        if valid.sum() < 30:
            return None
        offsets.append(np.median(sign * (target[ids[valid], :3] - source[valid, :3]), axis=0))
    vec = incumbent[1] + np.mean(offsets, axis=0)
    return vec / np.linalg.norm(vec) if np.linalg.norm(vec) > 1e-6 else None


def _has_overlap(cost, pose):
    r, t = pose
    x, y = cost.xyz
    for points, tree in zip((x @ r.T + t, (y-t) @ r), reversed(cost.trees)):
        close = np.isfinite(tree.query(points, distance_upper_bound=.04)[0])
        if close.sum() < 30 or spatial_widths(points[close])[1] < .016:
            return False
    return True


def select_axis(folds, incumbent, initial, center, revolute, tracks=None):
    """Compare physical, transported initialization axis and a split RGB-D axis.

    Fit on A and test on B, then reverse. Only a replicated winner can replace
    the incumbent. No labels, axis conventions or world-aligned directions.
    """
    costs = [SurfacePair(fold) for fold in folds]
    baseline = [cost.score(*incumbent) for cost in costs]
    audit = {'selected': 'physical', 'baseline_m': baseline, 'fits': []}

    def keep(reason):
        audit['reason'] = reason
        return incumbent[0], incumbent[1], audit

    # The physical type is fixed before optimization. A revolute fit can end
    # up effectively stationary; neither a screw axis nor a pivot is resolved.
    if revolute and Rotation.from_matrix(incumbent[0]).magnitude() < np.deg2rad(1):
        return keep('unresolved_rotation')
    if not revolute and np.linalg.norm(incumbent[1]) < 1.e-6:
        return keep('unresolved_translation')
    if any(v is None for v in baseline) or not all(_has_overlap(cost, incumbent) for cost in costs):
        return keep('insufficient_bilateral_coverage')
    estimates = []
    winners = []
    initial_r, initial_t = initial
    same_type = (Rotation.from_matrix(initial_r).magnitude() >= np.deg2rad(1)) == revolute
    for i, fold in enumerate(folds):
        options = {'physical': incumbent}
        if same_type and (revolute or np.linalg.norm(initial_t) > 1.e-6):
            options['initial_axis'] = _axis_pose(pose_axis(*initial), incumbent, center, revolute)
        axis = _surface_axis(fold, incumbent, revolute)
        if axis is not None:
            options['surface_axis'] = _axis_pose(axis, incumbent, center, revolute)
        estimates.append(axis)
        scores = {key: costs[i].score(*pose) for key, pose in options.items()}
        viable = [k for k in options if k == 'physical' or np.all(np.array(scores[k]) < baseline[i])]
        winner = min(viable, key=lambda k: np.mean(scores[k]))
        pose = options[winner]
        audit['fits'].append({'fit_fold': i, 'scores_m': scores, 'winner': winner,
                              'surface_axis': None if axis is None else axis.tolist(),
                              'other_fold_m': costs[1-i].score(*pose)})
        winners.append((winner, pose))
    if all(a is not None for a in estimates):
        audit['split_axis_deg'] = axis_difference(*estimates)
    if winners[0][0] != winners[1][0] or winners[0][0] == 'physical':
        return keep('no_replicated_directional_gain')
    if any(not np.all(np.array(row['other_fold_m']) < baseline[1-i])
           for i, row in enumerate(audit['fits'])):
        return keep('failed_cross_prediction')
    axes = [pose_axis(*pose) for _, pose in winners]
    if axes[0] @ axes[1] < 0:
        axes[1] = -axes[1]
    spread = axis_difference(*axes)
    pooled = axes[0] + axes[1]
    nr, nt = _axis_pose(pooled / np.linalg.norm(pooled), incumbent, center, revolute)
    effect = axis_difference(pose_axis(nr, nt), pose_axis(*incumbent))
    audit.update(proposal_split_deg=spread, proposal_change_deg=effect)
    if spread >= effect or not all(_has_overlap(cost, (nr, nt)) for cost in costs):
        return keep('unresolved_or_unsupported_axis')
    pooled_scores = [c.score(nr, nt) for c in costs]
    audit['proposal_m'] = pooled_scores
    if not np.all(np.array(pooled_scores) < baseline):
        return keep('pooled_gain_not_replicated')
    if tracks is not None and len(tracks[0]):
        x, y = tracks
        def error(pose):
            r, t = pose
            return np.linalg.norm(x @ r.T + t - y, axis=1)
        before, after = error(incumbent), error((nr, nt))
        audit['median_track_m'] = [float(np.median(v)) for v in (before, after)]
        if np.median(after) > np.median(before):
            return keep('material_tracks_favor_incumbent')
    audit.update(selected=winners[0][0], reason='replicated_two_way_surface_gain')
    return nr, nt, audit


def dq_pose(q, d):
    q, d = q.detach().cpu().double(), d.detach().cpu().double()
    return (Rotation.from_quat(q.numpy()[[1, 2, 3, 0]]).as_matrix(),
            dq_translation(q, d).numpy())


@torch.no_grad()
def check_physical_axes(initial, pair, joints, matches):
    """Terminal check; only accepted parameters are changed. No Gaussians are moved."""
    audit = []
    for j in torch.where(joints.active)[0].tolist():
        seeds = [initial[f'banks.{s}.params.means'][initial[f'banks.{s}.parts'] == j].numpy()
                 for s in (0, 1)]
        folds, support = observe_part(pair, seeds)
        old = dq_pose(*joints.transform(j))
        init_pose = dq_pose(initial['joints.real'][j], initial['joints.dual'][j])
        tracks = tuple(v.detach().cpu().numpy() for v in matches[j]) if j in matches else None
        nr, nt, result = select_axis(folds, old, init_pose, seeds[0].mean(0), bool(joints.revolute[j]), tracks)
        if result['selected'] != 'physical':
            axis = pose_axis(nr, nt)
            oriented = joints.base_axis.new_tensor(axis)
            if oriented.dot(joints.axis(j)) < 0:
                oriented.neg_()
            joints.axis_delta[j].copy_(oriented - joints.base_axis[j])
            if joints.revolute[j]:
                pivot = np.linalg.solve(np.eye(3) - nr + np.outer(axis, axis), nt - axis * (axis @ nt))
                joints.offset[j].copy_(joints.offset.new_tensor(pivot) - joints.centers[j])
        audit.append({'part_id': j, 'support': support, **result})
    return audit
