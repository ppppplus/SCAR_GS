"""Resolve the orientation of an untracked panel from its two observed supports."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _dominant_plane(points):
    points = np.asarray(points, dtype=float)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 30:
        return None
    extent = np.linalg.norm(np.diff(np.quantile(points, [.05, .95], axis=0), axis=0))
    if extent < 1e-6:
        return None
    # Count occupied space, rather than multiple Gaussians densified at the same location.
    tolerance = .018 * extent
    cells = np.floor((points - points.min(axis=0)) / tolerance)
    _, ids = np.unique(cells, axis=0, return_index=True)
    rng = np.random.default_rng(42)
    if len(ids) > 2500:
        ids = rng.choice(ids, 2500, replace=False)
    cloud = points[ids]
    if len(cloud) < 30:
        return None
    best = np.zeros(len(cloud), dtype=bool)
    for _ in range(160):
        a, b, c = cloud[rng.choice(len(cloud), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length <= tolerance**2:
            continue
        mask = np.abs((cloud - a) @ (n / length)) < tolerance
        if mask.sum() > best.sum():
            best = mask
    for _ in range(3):
        if best.sum() < max(25, .40 * len(cloud)):
            return None
        face = cloud[best]
        center = face.mean(axis=0)
        _, widths, axes = np.linalg.svd(face - center, full_matrices=False)
        if widths[1] / np.sqrt(len(face)) < 3 * tolerance:
            return None
        normal = axes[-1]
        best = np.abs((cloud - center) @ normal) < tolerance
    return cloud, face, center, normal, tolerance


def _edge_support(face, origin, axis, normal, tol):
    # Orient the in-plane tangent towards the observed material. Plane normals
    # from two independent reconstructions have arbitrary signs.
    tangent = np.cross(normal, axis)
    radial = (face - origin) @ tangent
    if np.median(radial) < 0:
        tangent, radial = -tangent, -radial
    near, far = np.quantile(radial, [.02, .98])
    span = far - near
    # The rotation-axis prior only applies to an edge, not to planes whose
    # intersection cuts across the middle or falls in unobserved empty space.
    if span < 6 * tol or near < -.12 * span - tol or near > .32 * span + tol:
        return None
    strip = face[radial <= near + .20 * span]
    if len(strip) < 6:
        return None
    along = np.quantile((strip - origin) @ axis, [.10, .90])
    return tangent, near, far, along


def _surface_residual(x, y, r, t, trees):
    # Partial visibility: the worst fifth of each surface may lack a counterpart.
    d0 = trees[1].query(x @ r.T + t)[0]
    d1 = trees[0].query((y - t) @ r)[0]
    return float(np.mean([d[d <= np.quantile(d, .80)].mean() for d in (d0, d1)]))


def _match_cells(x, y, r, t, tol):
    # Repeated views of one keypoint are one vote, in *both* observations.
    ok = np.linalg.norm(x @ r.T + t - y, axis=1) <= tol
    return min(len(np.unique(np.floor(v[ok] / (2 * tol)), axis=0)) for v in (x, y))


def select_planar_motion(x, y, old_r, old_t, source, target):
    """Compare the incumbent 0->1 motion with a shared-edge rotation.

    x/y are the independently reconstructed region points, source/target the
    paired discovery RGB-D keypoints (which may be empty or belong elsewhere).
    Return exact incumbent inputs unless a different orientation is supported.
    """
    report = {'selected': 'warmup'}

    def keep(reason):
        report['reason'] = reason
        return old_r, old_t, report

    p0, p1 = _dominant_plane(x), _dominant_plane(y)
    if p0 is None or p1 is None:
        return keep('no_dominant_faces')
    x, face0, c0, n0, tol0 = p0
    y, face1, c1, n1, tol1 = p1
    axis = np.cross(n0, n1)
    sine = np.linalg.norm(axis)
    report['face_fraction'] = [len(face0) / len(x), len(face1) / len(y)]
    if sine < .20:
        return keep('ill_conditioned_intersection')
    axis /= sine
    center = (c0 + c1) / 2
    origin = center + np.linalg.solve([n0, n1, axis], [n0 @ (c0-center), n1 @ (c1-center), 0.])
    edge0 = _edge_support(face0, origin, axis, n0, tol0)
    edge1 = _edge_support(face1, origin, axis, n1, tol1)
    if edge0 is None or edge1 is None:
        return keep('no_shared_boundary')
    a, near0, far0, along0 = edge0
    b, near1, far1, along1 = edge1
    lo, hi = max(along0[0], along1[0]), min(along0[1], along1[1])
    tol = max(tol0, tol1)
    if hi - lo < max(4 * tol, .4 * min(np.ptp(along0), np.ptp(along1))):
        return keep('no_common_edge_interval')

    angle = np.arctan2(axis @ np.cross(a, b), a @ b)
    r = Rotation.from_rotvec(axis * angle).as_matrix()
    t = origin - r @ origin
    # A face can be offset from the hinge (finite thickness). In that case
    # mapping its outer edge as well as its plane yields another zero-pitch fit.
    span = min(far0 - near0, far1 - near1)
    poses = [('warmup', old_r, old_t), ('shared_edge', r, t)]
    if tol < abs(far1 - far0) < .20 * span:
        poses.append(('shared_edge_outer_extent', r, t + (far1 - far0) * b))

    trees = cKDTree(x), cKDTree(y)
    source, target = np.asarray(source), np.asarray(target)
    valid = np.isfinite(source).all(axis=1) & np.isfinite(target).all(axis=1)
    source, target = source[valid], target[valid]
    local = (trees[0].query(source)[0] <= 3 * tol) & (trees[1].query(target)[0] <= 3 * tol)
    source, target = source[local], target[local]
    line = origin + np.array([lo, hi])[:, None] * axis
    scores = []
    for name, rot, shift in poses:
        motion = line @ rot.T + shift - line
        scores.append({'hypothesis': name, 'surface_m': _surface_residual(x, y, rot, shift, trees),
                       'edge_drift_m': float(np.linalg.norm(motion, axis=1).mean()),
                       'matched_cells': _match_cells(source, target, rot, shift, 2 * tol),
                       'axis_alignment': float(axis @ rot @ axis), 'outward_alignment': float(b @ rot @ a),
                       'R': rot.tolist(), 't': shift.tolist()})
    report.update(candidates=scores, local_matches=len(source), edge_interval_m=float(hi-lo),
                  radial_bounds_m=[[float(near0), float(far0)], [float(near1), float(far1)]],
                  signed_plane_angle_rad=float(angle),
                  signed_axis=axis.tolist())
    old = scores[0]
    if min(old['axis_alignment'], old['outward_alignment']) > .65:
        return keep('warmup_preserves_orientation')
    # Prefer the literal shared edge unless the extent correction materially
    # improves the measured fit, or explains more observed material tracks.
    best = 1
    if len(scores) == 3:
        fixed, adjusted = scores[1:]
        # With a uniformly colored slab, most interior nearest-neighbor
        # residuals are flat. Both radial bounds can independently witness
        # the same shift even when that residual cannot discriminate.
        bounds_agree = abs((near1 - near0) - (far1 - far0)) < tol
        if adjusted['matched_cells'] >= fixed['matched_cells'] and (
                adjusted['matched_cells'] > fixed['matched_cells'] + 2 or
                adjusted['surface_m'] + .25 * tol < fixed['surface_m'] or
                (bounds_agree and adjusted['surface_m'] <= fixed['surface_m'] + .25 * tol)):
            best = 2
    choice = scores[best]
    if old['matched_cells'] >= max(3, choice['matched_cells'] + 2):
        return keep('rgbd_matches_support_warmup')
    if choice['surface_m'] > old['surface_m'] + 2 * tol or choice['surface_m'] > 4 * tol:
        return keep('incompatible_surfaces')
    if (old['edge_drift_m'] < choice['edge_drift_m'] + max(3 * tol, .15 * span) and
            old['surface_m'] < choice['surface_m'] + 2 * tol):
        return keep('insufficient_edge_or_surface_advantage')
    name, r, t = poses[best]
    report.update(selected=name, reason='shared_edge_and_surface_support')
    return r, t, report
