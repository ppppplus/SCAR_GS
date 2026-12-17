"""Experimental motion discovery from observed RGB-D; no simulator labels or geometry."""
import cv2
import numpy as np
from scipy.spatial import cKDTree
from .observed_matches import match_views, fit_correspondences


class Visibility:
    """Occlusion is unknown; only a point in observed free space contradicts staticness."""
    def __init__(self, pair, state):
        self.views = []
        for f in pair.selected(state=state):
            depth = cv2.imread(str(f.depth_path), cv2.IMREAD_UNCHANGED).astype(np.float32)*pair.cfg.depth_scale
            h, w = depth.shape
            k = f.K.copy()
            k[0] *= w/f.width
            k[1] *= h/f.height
            if pair.cfg.depth_kind == 'range':
                v, u = np.mgrid[:h, :w]
                depth /= np.sqrt(1+((u-k[0, 2])/k[0, 0])**2+((v-k[1, 2])/k[1, 1])**2)
            # Erode depth locally: silhouette pixels cannot invent free space behind a foreground edge.
            valid = np.isfinite(depth)&(depth>pair.cfg.near)&(depth<pair.cfg.far)
            safe = cv2.erode(np.where(valid, depth, 0), np.ones((3, 3), np.uint8))
            self.views.append((f.cv_c2w, k, depth, safe))

    def evidence(self, xyz, tolerance=.035):
        free = np.zeros(len(xyz), np.int32)
        surface = np.zeros(len(xyz), np.int32)
        for c2w, k, depth, safe in self.views:
            cam = (xyz-c2w[:3, 3])@c2w[:3, :3]
            uv = cam@k.T
            uv = np.rint(uv[:, :2]/np.maximum(uv[:, 2:], 1e-6)).astype(int)
            h, w = depth.shape
            ids = np.flatnonzero((cam[:, 2]>.1)&(uv[:, 0]>=0)&(uv[:, 0]<w)&(uv[:, 1]>=0)&(uv[:, 1]<h))
            u, v = uv[ids].T
            z = cam[ids, 2]
            free[ids] += ((safe[v, u]>0)&(z<safe[v, u]-tolerance)).astype(int)
            surface[ids] += ((depth[v, u]>0)&(np.abs(z-depth[v, u])<tolerance)).astype(int)
        return free, surface


def moving_evidence(free, surface, minimum=2):
    return (free>=minimum)&(free>surface)


def features(frame, cfg, other):
    rgb = cv2.imread(str(frame.rgb_path))
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    kps, desc = cv2.SIFT_create(nfeatures=6000, contrastThreshold=.015).detectAndCompute(gray, None)
    if desc is None:
        return {'xyz':np.empty((0, 3)), 'desc':np.empty((0, 128), np.float32), 'parts':np.empty(0, int)}
    uv = np.array([p.pt for p in kps])
    h, w = gray.shape
    k = frame.K.copy()
    k[0] *= w/frame.width
    k[1] *= h/frame.height
    ij = np.rint(uv).astype(int)
    ij[:, 0] = ij[:, 0].clip(0, w-1)
    ij[:, 1] = ij[:, 1].clip(0, h-1)
    depth = cv2.imread(str(frame.depth_path), cv2.IMREAD_UNCHANGED).astype(float)*cfg.depth_scale
    z = depth[ij[:, 1], ij[:, 0]]
    rays = np.c_[(uv[:, 0]-k[0, 2])/k[0, 0], (uv[:, 1]-k[1, 2])/k[1, 1], np.ones(len(uv))]
    if cfg.depth_kind == 'range':
        z = z/np.linalg.norm(rays, axis=1)
    xyz = (rays*z[:, None])@frame.cv_c2w[:3, :3].T+frame.cv_c2w[:3, 3]
    valid = np.isfinite(xyz).all(1)&(z>cfg.near)&(z<cfg.far)
    free, surface = other.evidence(xyz[valid])
    keep = np.flatnonzero(valid)[moving_evidence(free, surface, minimum=1)]
    return {'xyz':xyz[keep], 'desc':desc[keep], 'parts':np.zeros(len(keep), int)}


def discover(features0, features1, max_parts=32):
    x, y = match_views(features0, features1, 0)
    keep = np.linalg.norm(y-x, axis=1)>.04
    x, y = x[keep], y[keep]
    remaining = np.arange(len(x))
    proposals = []
    while len(remaining)>=8 and len(proposals)<max_parts:
        fit = fit_correspondences(x[remaining], y[remaining], trials=6000)
        if fit is None:
            break
        ids = remaining[fit.pop('inlier_indices')]
        # A small patch gives an underconstrained axis; retain only spatially extended evidence.
        if np.linalg.norm(np.ptp(x[ids], axis=0))<.08:
            remaining = np.setdiff1d(remaining, ids)
            continue
        fit['inlier_indices'] = ids.tolist()
        fit['part_id'] = len(proposals)
        proposals.append(fit)
        remaining = np.setdiff1d(remaining, ids)
    return x, y, proposals


def _transform(xyz, row, state):
    r, t = np.asarray(row['R']), np.asarray(row['t'])
    return xyz@r.T+t if state == 0 else (xyz-t)@r


def _discovery_support(xyz, evidence, other, static_distance, anchors, row, state):
    """The same point-level discovery gate is used at segmentation and at completion."""
    free, surface = evidence
    moving = moving_evidence(free, surface)
    ids = np.flatnonzero(moving | ((static_distance>.04)&(surface<=free)))
    anchor_distance = cKDTree(anchors).query(xyz[ids])[0]
    near = (anchor_distance<.6)&(moving[ids] | (anchor_distance<.3))
    ids, anchor_distance = ids[near], anchor_distance[near]
    predicted = _transform(xyz[ids], row, state)
    target_distance = other.query(predicted, distance_upper_bound=.055)[0]
    keep = (target_distance<.055)&(np.linalg.norm(predicted-xyz[ids], axis=1)>.025)
    return ids[keep], (target_distance+.03*anchor_distance)[keep]


def segment(xyz, other_xyz, visibility, proposals, x, y, state):
    free, surface = visibility.evidence(xyz)
    other = cKDTree(other_xyz)
    static_distance = other.query(xyz)[0]
    labels = np.full(len(xyz), -1, np.int32)
    scores = np.full(len(xyz), np.inf)
    for row in proposals:
        anchors = (x if state == 0 else y)[row['inlier_indices']]
        ids, cost = _discovery_support(xyz, (free, surface), other, static_distance, anchors, row, state)
        take = cost<scores[ids]
        labels[ids[take]] = row['part_id']
        scores[ids[take]] = cost[take]
    return labels, free, surface


def _component_labels(xyz, radius):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    edges = cKDTree(xyz).query_pairs(radius, output_type='ndarray')
    graph = coo_matrix((np.ones(len(edges), dtype=bool), edges.T), shape=(len(xyz), len(xyz)))
    return connected_components(graph, directed=False, return_labels=True)[1]


def visibility_components(xyz, free, surface, radius=.09, minimum=200):
    ids = np.flatnonzero(moving_evidence(free, surface))
    if not len(ids):
        return []
    labels = _component_labels(xyz[ids], radius)
    return [ids[labels == j] for j in np.flatnonzero(np.bincount(labels)>=minimum)]


def _tracks(proposals, x, y, audit=None):
    tracks = []
    downgraded = []
    for index, row in enumerate(proposals):
        discovery_id = row.get('part_id', index)
        if not row.get('rigid_identifiable', True):
            downgraded.append(dict(part_id=discovery_id, model=row['model'],
                                   inliers=len(row['inlier_indices']), kappa=row.get('kappa'),
                                   reason='unidentifiable_rigid_rotation'))
            print(f"region track {discovery_id} downgraded to residual geometry: "
                  f"unidentifiable rigid rotation (kappa={row.get('kappa')})")
            continue
        ids = np.asarray(row['inlier_indices'], dtype=int)
        residual = np.linalg.norm(_transform(x[ids], row, 0)-y[ids], axis=1)
        ids = np.unique(ids[residual<.025])
        if len(ids)<8 or min(np.linalg.norm(np.ptp(p[ids], axis=0)) for p in (x, y))<.08:
            print(f"region track {discovery_id} rejected: {len(ids)} consistent inliers or insufficient spatial extent")
            continue
        for previous in tracks:
            old = previous['inlier_indices']
            # Nearby anchors alone do not imply duplicate motion. Both poses must
            # explain the other track's measured correspondences as well.
            if (all(np.median(cKDTree(p[old]).query(p[ids])[0])<.12 for p in (x, y)) and
                    np.max(np.linalg.norm(_transform(x[ids], previous, 0)-y[ids], axis=1))<.025 and
                    np.max(np.linalg.norm(_transform(x[old], row, 0)-y[old], axis=1))<.025):
                previous['inlier_indices'] = np.union1d(old, ids).tolist()
                previous['region_support']['discovery_ids'].append(discovery_id)
                break
        else:
            tracks.append({**row, 'inlier_indices':ids.tolist(),
                           'region_support':{'discovery_ids':[discovery_id]}})
    for row in tracks:
        ids = row['inlier_indices']
        row['inliers'] = len(ids)
        row['initialization'] = 'features' if len(ids)>=20 else 'geometry'
        residual = _transform(x[ids], row, 0)-y[ids]
        row['inlier_rmse_m'] = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        row['region_support']['inlier_extent_m'] = [np.ptp(p[ids], axis=0).tolist() for p in (x, y)]
    if audit is not None:
        audit['downgraded_rigid_proposals'] = downgraded
    return tracks


def _track_seeds(clouds, evidence, trees, static_distance, row, x, y):
    anchors = [p[row['inlier_indices']] for p in (x, y)]
    support = [_discovery_support(clouds[s], evidence[s], trees[1-s], static_distance[s], anchors[s], row, s)
               for s in (0, 1)]
    candidates = [cKDTree(clouds[s][ids]) for s, (ids, _) in enumerate(support)]
    # Anchor pairs must describe observed surfaces in both Gaussian banks. A
    # match to some static surface in the opposite state is insufficient.
    observed = (candidates[0].query(anchors[0])[0]<.12)&(candidates[1].query(anchors[1])[0]<.12)
    stats = row['region_support']
    stats.update(discovery_eligible_counts=[len(ids) for ids, _ in support],
                 jointly_supported_inliers=int(observed.sum()))
    seeds = []
    errors, eligible_errors = [], []
    for s, (ids, cost) in enumerate(support):
        predicted = _transform(clouds[s][ids], row, s)
        distance = candidates[1-s].query(predicted)[0]
        # RGB-D inliers can bridge locally sparse Gaussian sampling, but only
        # for an anchor pair actually supported by both reconstructions.
        anchor_distance = cKDTree(anchors[1-s][observed]).query(predicted)[0]
        distance = np.minimum(distance, anchor_distance)
        valid = distance<.055
        seeds.append((ids[valid], cost[valid]+distance[valid]))
        errors.append(float(np.median(distance[valid])) if valid.any() else None)
        eligible_errors.append(float(np.median(distance)) if np.isfinite(distance).any() else None)
    stats.update(two_state_seed_counts=[len(ids) for ids, _ in seeds],
                 discovery_target_median_m=eligible_errors, seed_target_median_m=errors)
    return seeds


def _assign_seeds(clouds, tracks, supports):
    # A losing track may have competed for the surviving track's points. On
    # rejection release them *before* forming residual geometry components.
    while True:
        labels = [np.full(len(c), -1, np.int32) for c in clouds]
        costs = [np.full(len(c), np.inf) for c in clouds]
        for j, pair in enumerate(supports):
            for s, (ids, score) in enumerate(pair):
                take = score<costs[s][ids]
                labels[s][ids[take]] = j
                costs[s][ids[take]] = score[take]
        counts = [[int((labels[s]==j).sum()) for s in (0, 1)] for j in range(len(tracks))]
        weak = [j for j, n in enumerate(counts) if min(n)<30]
        if not weak:
            for j, row in enumerate(tracks):
                row['part_id'] = j
                row['region_support']['protected_seed_counts'] = counts[j]
            return labels
        j = min(weak, key=lambda i: (min(counts[i]), tracks[i]['inliers']))
        print(f"region track {tracks[j]['region_support']} rejected: competing seed counts {counts[j]}")
        del tracks[j], supports[j]


def _grow_tracks(clouds, evidence, tracks, labels):
    # Grow through geometry only where the track continues to explain the
    # opposite surface. Both connected patches must reach a protected seed.
    if not tracks:
        return
    seeds = [lab.copy() for lab in labels]
    available = [(seeds[s]<0)&moving_evidence(*evidence[s]) for s in (0, 1)]
    best = [np.full(len(c), np.inf) for c in clouds]
    for row in tracks:
        j = row['part_id']
        pools = [np.flatnonzero(available[s] | (seeds[s]==j)) for s in (0, 1)]
        patches = []
        for s, ids in enumerate(pools):
            source = clouds[s][ids]
            predicted = _transform(source, row, s)
            other = cKDTree(clouds[1-s][pools[1-s]])
            close = other.query(predicted, distance_upper_bound=.055)[0]<.055
            moving = np.linalg.norm(predicted-source, axis=1)>.025
            ids = ids[(seeds[s][ids]==j) | (close&moving)]
            component = _component_labels(clouds[s][ids], .09)
            anchored = np.unique(component[seeds[s][ids]==j])
            patches.append(ids[np.isin(component, anchored)])
        for s, ids in enumerate(patches):
            ids = ids[available[s][ids]]
            other = cKDTree(clouds[1-s][patches[1-s]])
            target = other.query(_transform(clouds[s][ids], row, s), distance_upper_bound=.055)[0]
            local = cKDTree(clouds[s][seeds[s]==j]).query(clouds[s][ids])[0]
            cost = target+.03*local
            take = cost<best[s][ids]
            labels[s][ids[take]] = j
            best[s][ids[take]] = cost[take]


def _component_shape(xyz):
    center = xyz.mean(0)
    # Principal coordinates factor out rigid pose. Resolve the sign ambiguity
    # during comparison. Sample only for association; labels use every point.
    _, axes = np.linalg.eigh(np.cov(xyz.T))
    if np.linalg.det(axes)<0:
        axes[:, 0] *= -1
    sample = (xyz[::max(1, int(np.ceil(len(xyz)/512)))]-center)@axes
    return center, sample, cKDTree(sample)


def _pair_residuals(clouds, evidence, labels, rows):
    from scipy.optimize import linear_sum_assignment
    components = []
    for s, (free, surface) in enumerate(evidence):
        residual_free = np.where(labels[s]<0, free, 0)
        components.append(visibility_components(clouds[s], residual_free, surface))
    if not all(components):
        return
    shapes = [[_component_shape(clouds[s][ids]) for ids in components[s]] for s in (0, 1)]
    track_trees = [(row, [cKDTree(clouds[s][labels[s]==row['part_id']]) for s in (0, 1)]) for row in rows]
    # An inadmissible pairing must not prevent an admissible match elsewhere.
    cost = np.full((len(shapes[0]), len(shapes[1])), np.inf)
    errors = {}
    for i, (a, u, tree_u) in enumerate(shapes[0]):
        for k, (b, v, tree_v) in enumerate(shapes[1]):
            distance = np.linalg.norm(a-b)
            if distance>1.2:
                continue
            residual = min(max(np.median(tree_v.query(u*sign)[0]), np.median(tree_u.query(v*sign)[0]))
                           for sign in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)))
            # Partial views of a large object need not cover identical surfaces.
            size = min(np.linalg.norm(u.std(0)), np.linalg.norm(v.std(0)))
            if residual<=.09+.3*size:
                cost[i, k] = residual+.15*distance
                errors[i, k] = float(residual)
    for i, k in zip(*linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e6))):
        if not np.isfinite(cost[i, k]):
            continue
        j = len(rows)
        delta = shapes[1][k][0]-shapes[0][i][0]
        pair = [clouds[0][components[0][i]], clouds[1][components[1][k]]]
        stats = {'pair_shape_residual_m':errors[i, k], 'centroid_distance_m':float(np.linalg.norm(delta)),
                 'adjacent_track_median_m':{}}
        for row, trees in track_trees:
            if any(np.isfinite(trees[s].query(pair[s], distance_upper_bound=.09)[0]).any() for s in (0, 1)):
                # Residual if this geometry were assigned the adjacent track's
                # motion, in each direction, for comparison to the shape fit.
                stats['adjacent_track_median_m'][str(row['part_id'])] = [
                    float(np.median(cKDTree(pair[1-s]).query(_transform(pair[s], row, s))[0])) for s in (0, 1)]
        rows.append({'part_id':j, 'initialization':'geometry', 'model':'unresolved', 'inliers':0,
                     'inlier_indices':[], 'R':np.eye(3).tolist(), 't':delta.tolist(),
                     'region_support':stats})
        labels[0][components[0][i]] = j
        labels[1][components[1][k]] = j


def complete_regions(clouds, evidence, proposals, x, y, *, pair=None, audit=None):
    """Protect two-state feature support, then discover parts in unclaimed geometry."""
    tracks, supports = [], []
    candidates = _tracks(proposals, x, y, audit=audit)
    if candidates:
        trees = [cKDTree(c) for c in clouds]
        static_distance = [trees[1-s].query(clouds[s])[0] for s in (0, 1)]
        for row in candidates:
            seeds = _track_seeds(clouds, evidence, trees, static_distance, row, x, y)
            if row['region_support']['jointly_supported_inliers']<3 or min(len(ids) for ids, _ in seeds)<30:
                print(f"region track {row['region_support']} rejected: insufficient paired support")
                continue
            tracks.append(row)
            supports.append(seeds)
    labels = _assign_seeds(clouds, tracks, supports)
    _grow_tracks(clouds, evidence, tracks, labels)
    if pair is not None:
        from .region_competition import competing_tracks
        drop, records = competing_tracks(pair, clouds, evidence, labels, tracks, supports)
        if audit is not None:
            audit['track_competitions'] = records
        if drop:
            # Release the losing seeds. Only the normal growth/association rules
            # may claim them; assigning the entire loser's mask is not justified.
            tracks = [row for j, row in enumerate(tracks) if j not in drop]
            supports = [support for j, support in enumerate(supports) if j not in drop]
            labels = _assign_seeds(clouds, tracks, supports)
            _grow_tracks(clouds, evidence, tracks, labels)
    _pair_residuals(clouds, evidence, labels, tracks)
    for row in tracks:
        row['region_support']['final_counts'] = [int((lab==row['part_id']).sum()) for lab in labels]
    return labels, tracks
