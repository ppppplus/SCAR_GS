"""Check same-state surface coverage and image-view independence."""

from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from scargs.automatic_motion import _transform
from scargs.data import backproject
from scargs.planar_motion import _dominant_plane
from scargs.region_competition import (
    DEPTH_SUPPORT_RADIUS,
    FIT_TOLERANCE,
    RESIDUAL_CAP,
    _voxel_mean,
)

IDENTITY = {"R": np.eye(3), "t": np.zeros(3)}


def palette(rgb):
    bins = np.clip(np.floor(rgb * 16).astype(int), 0, 15)
    return bins @ np.array([256, 16, 1])


def color_balls(views):
    keys, poses = [], []
    for pixels in views:
        if len(pixels):
            cells, labels, counts = np.unique(
                np.floor(pixels[:, :3] / 0.008).astype(int),
                axis=0,
                return_inverse=True,
                return_counts=True,
            )
            means = np.zeros((len(cells), 6))
            np.add.at(means, labels, pixels)
            means /= counts[:, None]
            keys.append(np.column_stack((cells, palette(means[:, 3:]))))
            poses.append(means[:, :3])
    centers = np.zeros((4096, 3))
    radii = np.full(4096, np.inf)
    if not keys:
        return centers, radii
    key, labels, votes = np.unique(
        np.vstack(keys), axis=0, return_inverse=True, return_counts=True
    )
    xyz = np.zeros((len(key), 3))
    np.add.at(xyz, labels, np.vstack(poses))
    replicated = votes >= 2
    points = xyz[replicated] / votes[replicated, None]
    colors = key[replicated, 3]
    for color in np.unique(colors):
        support = points[colors == color]
        centers[color] = support.mean(axis=0)
        radii[color] = np.linalg.norm(support - centers[color], axis=1).max()
    return centers, radii


def interval(query, centers, radii):
    distance = np.linalg.norm(query - centers, axis=1)
    return np.column_stack(
        (
            np.clip(distance - radii, 0, RESIDUAL_CAP),
            np.minimum(distance + radii, RESIDUAL_CAP),
        )
    )


def score_colors(state, fold, member, source, views, target, poses):
    colors = palette(source[:, 3:])
    centers, radii = (values[colors] for values in target)
    row = dict(
        state=state,
        fold=fold,
        member=member,
        voxels=len(source),
        views=views,
        matched=int(np.isfinite(radii).sum()),
        compact=int((radii <= FIT_TOLERANCE).sum()),
        scores=[],
    )
    if len(source):
        for pose in poses:
            bounds = interval(_transform(source[:, :3], pose, state), centers, radii)
            row["scores"].append(
                dict(
                    mean=bounds.mean(axis=0).tolist(),
                    median=np.median(bounds, axis=0).tolist(),
                )
            )
    return row


def supported(row):
    return bool(
        row["views"] >= 2
        and row["scores"]
        and row["scores"][0]["median"][1] <= FIT_TOLERANCE
    )


def assess(cells, members, eligible):
    tests = {}
    rows = [c["scores"] for c in cells if c["scores"]]
    for i, j in enumerate(members):
        k = len(members) + i
        rivals = [r for r in range(2 * len(members) + 1) if r not in (i, k)]
        gains = [
            min(
                (
                    min(s[r]["mean"][1 - b] for r in rivals) - s[k]["mean"][b]
                    for s in rows
                ),
                default=None,
            )
            for b in (1, 0)
        ]
        medians = [max((s[k]["median"][b] for s in rows), default=None) for b in (0, 1)]
        passed = bool(
            eligible
            and rows
            and len(rows) == len(cells)
            and gains[0] > FIT_TOLERANCE
            and medians[1] <= FIT_TOLERANCE
        )
        tests[j] = dict(gain_m=gains, worst_median_m=medians, passed=passed)
    winners = [j for j in members if tests[j]["passed"]]
    assert len(winners) <= 1
    return tests, next(iter(winners), None)


class ColorLocation:
    def collect(self, pair, patches, keep):
        self.pixels, self.sources, self.counts = {}, {}, {}
        frame_counts = {}
        for s, side in enumerate(patches):
            trees = {j: cKDTree(xyz) for j, xyz in side.items()}
            for f in (0, 1):
                self.pixels[s, f] = []
            for index, frame in enumerate(pair.selected("train", s)):
                if frame.key not in keep:
                    continue
                obs = pair.read(frame.key)
                world, valid = backproject(obs["depth"], frame.K, frame.cv_c2w)
                xyz = world[valid]
                members = {
                    j: np.flatnonzero(
                        np.isfinite(
                            tree.query(xyz, distance_upper_bound=DEPTH_SUPPORT_RADIUS)[
                                0
                            ]
                        )
                    )
                    for j, tree in trees.items()
                }
                frame_counts[frame.key] = {j: len(idx) for j, idx in members.items()}
                members = {
                    j: idx if len(idx) >= 12 else idx[:0] for j, idx in members.items()
                }
                union = np.unique(np.concatenate(list(members.values())))
                hits = np.column_stack((xyz[union], obs["rgb"][valid][union]))
                self.pixels[s, index % 2].append(
                    (
                        hits,
                        {j: np.searchsorted(union, idx) for j, idx in members.items()},
                    )
                )
            for f in (0, 1):
                for j in trees:
                    samples = [
                        hit[idx[j]] for hit, idx in self.pixels[s, f] if len(idx[j])
                    ]
                    self.sources[s, f, j] = (
                        _voxel_mean(samples) if samples else np.empty((0, 6))
                    )
                    self.counts[s, f, j] = len(samples)
        return frame_counts

    def prepare(self, pair, patches, keep):
        frame_counts = self.collect(pair, patches, keep)
        singleton = []
        for j in patches[0]:
            targets = self.targets([j])
            singleton.extend(self.cells([j], [IDENTITY], targets, same=True))
        return dict(frame_counts=frame_counts, singleton_controls=singleton)

    def targets(self, members):
        return {
            cell: color_balls(
                [
                    hits[np.unique(np.concatenate([indices[j] for j in members]))]
                    for hits, indices in frames
                ]
            )
            for cell, frames in self.pixels.items()
        }

    def cells(self, members, poses, targets, same):
        result = []
        for s, f in targets:
            target = targets[(s, 1 - f) if same else (1 - s, f)]
            for j in members:
                result.append(
                    score_colors(
                        s,
                        f,
                        j,
                        self.sources[s, f, j],
                        self.counts[s, f, j],
                        target,
                        poses,
                    )
                )
        return result

    def compare(self, pair, patches, tables, members, keep):
        targets = self.targets(members)
        controls = self.cells(members, [IDENTITY], targets, same=True)
        poses = [table[j] for table in tables for j in members] + [IDENTITY]
        cells = self.cells(members, poses, targets, same=False)
        tests, winner = assess(cells, members, all(supported(row) for row in controls))
        return dict(controls=controls, cells=cells, tests=tests, winner=winner)


SHIFT = dict(R=np.eye(3), t=np.array([0.1, 0, 0]))


def embed(points, pose, state):
    return np.column_stack(
        (_transform(points[:, :3], pose, state), 0.1 * points[:, 3:])
    )


def surface_statistics(distances):
    capped = np.minimum(distances, RESIDUAL_CAP)
    return [float(capped.mean()), float(np.median(capped))]


def surface_scores(queries, tree):
    return [
        surface_statistics(tree.query(query, distance_upper_bound=RESIDUAL_CAP)[0])
        for query in queries
    ]


def recover(scores, imposed, rivals, views):
    if not scores:
        return dict(gain_m=None, recovered=False)
    gain = min(scores[r][0] for r in rivals) - scores[imposed][0]
    return dict(
        gain_m=gain,
        recovered=min(views) >= 2
        and scores[imposed][1] <= FIT_TOLERANCE
        and gain > FIT_TOLERANCE,
    )


class KnownMotion(ColorLocation):
    def prepare(self, pair, patches, keep):
        counts = self.collect(pair, patches, keep)
        fixed = {}
        for j in patches[0]:
            fixed[j] = self.evaluate([j], [SHIFT, IDENTITY], 0, [1], self.unions([j]))
        return dict(frame_counts=counts, fixed_translation=fixed)

    def unions(self, members):
        if len(members) == 1:
            return {(s, f): self.sources[s, f, members[0]] for s, f in self.pixels}
        result = {}
        for cell, frames in self.pixels.items():
            samples = []
            for hits, labels in frames:
                indices = np.unique(np.concatenate([labels[j] for j in members]))
                if len(indices):
                    samples.append(hits[indices])
            result[cell] = _voxel_mean(samples) if samples else np.empty((0, 6))
        return result

    def evaluate(self, members, poses, imposed, rivals, targets):
        trees = {
            cell: cKDTree(embed(points, poses[imposed], cell[0]))
            for cell, points in targets.items()
        }
        cells = []
        for s, f in targets:
            for j in members:
                source = self.sources[s, f, j]
                queries = [embed(source, pose, s) for pose in poses]
                count = self.counts[s, f, j]
                record = dict(
                    state=s, fold=f, member=j, voxels=len(source), views=count, arms={}
                )
                cells.append(record)
                paired = (
                    [
                        surface_statistics(
                            np.linalg.norm(query - queries[imposed], axis=1)
                        )
                        for query in queries
                    ]
                    if len(source)
                    else []
                )
                record["arms"]["paired"] = dict(
                    scores=paired, **recover(paired, imposed, rivals, [count])
                )
                for name, tf in [("same", f), ("opposite", 1 - f)]:
                    target_count = self.counts[s, tf, j]
                    scores = (
                        surface_scores(queries, trees[s, tf])
                        if len(source) and len(targets[s, tf])
                        else []
                    )
                    for r in rivals:
                        if scores:
                            assert (
                                scores[r][0] - scores[imposed][0]
                                <= paired[r][0] + 1e-10
                            )
                    record["arms"][name] = dict(
                        target_views=target_count,
                        target_voxels=len(targets[s, tf]),
                        scores=scores,
                        **recover(scores, imposed, rivals, [count, target_count]),
                    )
        return dict(
            imposed=imposed,
            rivals=rivals,
            cells=cells,
            recovered={
                arm: all(c["arms"][arm]["recovered"] for c in cells)
                for arm in ("paired", "same", "opposite")
            },
        )

    def compare(self, pair, patches, tables, members, keep):
        poses = [table[j] for table in tables for j in members] + [IDENTITY]
        targets = self.unions(members)
        imposed_actions = {}
        for i, j in enumerate(members):
            imposed = i + len(members)
            rivals = [r for r in range(len(poses)) if r not in (i, imposed)]
            imposed_actions[j] = self.evaluate(members, poses, imposed, rivals, targets)
        return dict(imposed_actions=imposed_actions)


def boundary_votes(views, origin, axis):
    votes = {}
    for key, xyz in views:
        delta = xyz - origin
        along = delta @ axis
        radial = np.linalg.norm(delta - along[:, None] * axis, axis=1)
        for cell in np.unique(np.floor(along[radial <= 0.02] / 0.02).astype(int)):
            votes.setdefault(int(cell), []).append(key)
    return votes


def pivot(clouds, views):
    planes = [_dominant_plane(x[:, :3]) for x in clouds]
    result = dict(
        valid=False,
        pose=None,
        reason="missing_face",
        counts=[len(x) for x in clouds],
        faces=[
            None
            if p is None
            else dict(
                center=p[2].tolist(),
                normal=p[3].tolist(),
                support=len(p[1]),
                tolerance_m=float(p[4]),
            )
            for p in planes
        ],
    )
    if any(p is None for p in planes):
        return result
    normals = np.array([p[3] for p in planes])
    centers = np.array([p[2] for p in planes])
    axis = np.cross(*normals)
    sine = np.linalg.norm(axis)
    result.update(reason="parallel_faces", sine=float(sine))
    if sine < 0.2:
        return result
    axis /= sine
    if axis[np.argmax(np.abs(axis))] < 0:
        axis *= -1
    midpoint = centers.mean(axis=0)
    rhs = np.r_[np.sum(normals * (centers - midpoint), axis=1), 0.0]
    origin = midpoint + np.linalg.solve(np.vstack((normals, axis)), rhs)
    tangents, bounds = [], []
    for plane in planes:
        tangent = np.cross(plane[3], axis)
        radial = (plane[1] - origin) @ tangent
        if np.median(radial) < 0:
            radial, tangent = -radial, -tangent
        tangents.append(tangent)
        bounds.append(np.quantile(radial, [0.02, 0.98]).tolist())
    votes = [boundary_votes(side, origin, axis) for side in views]
    common = sorted(
        set.intersection(
            *[{i for i, keys in side.items() if len(keys) >= 2} for side in votes]
        )
    )
    span = (common[-1] - common[0]) * 0.02 if common else 0.0
    angle = np.arctan2(axis @ np.cross(*tangents), np.dot(*tangents))
    rotation = Rotation.from_rotvec(axis * angle).as_matrix()
    radial_ok = all(abs(lo) <= 0.02 and hi > 0.08 for lo, hi in bounds)
    boundary_ok = len(common) >= 4 and span >= 0.08
    result.update(
        axis=axis.tolist(),
        origin=origin.tolist(),
        angle_rad=float(angle),
        bounds_m=bounds,
        votes=votes,
        common=common,
        span_m=span,
        radial_ok=radial_ok,
        boundary_ok=boundary_ok,
        valid=radial_ok and boundary_ok,
        pose=dict(R=rotation.tolist(), t=(origin - rotation @ origin).tolist()),
        reason="measured_boundary"
        if radial_ok and boundary_ok
        else "insufficient_boundary",
    )
    return result


def conservative_scores(predicted, target, known, n):
    costs = np.minimum(np.linalg.norm(predicted - target, axis=2), RESIDUAL_CAP)
    upper = np.where(known, costs, RESIDUAL_CAP)
    lower = np.where(known, costs, 0.0)
    means_lo, means_hi = lower.mean(axis=1), upper.mean(axis=1)
    rows = []
    for i in range(n):
        k = i + n
        rivals = [p for p in range(len(predicted)) if p not in (i, k)]
        rows.append(
            [float(means_lo[rivals].min() - means_hi[k]), float(np.median(upper[k]))]
        )
    return rows


def passes(row):
    return row[0] > FIT_TOLERANCE and row[1] <= FIT_TOLERANCE


class ObservedPivot(KnownMotion):
    def controls(self, members, clouds):
        records = []
        for s, f in clouds:
            target = clouds[s, 1 - f][:, :3]
            tree = cKDTree(target)
            for j in members:
                x = self.sources[s, f, j][:, :3]
                views = [self.counts[s, k, j] for k in (f, 1 - f)]
                med = (
                    float(np.median(tree.query(x)[0]))
                    if len(x) and len(target)
                    else None
                )
                ok = min(views) >= 2 and med is not None and med <= FIT_TOLERANCE
                records.append(
                    dict(
                        state=s,
                        fold=f,
                        member=j,
                        voxels=len(x),
                        views=views,
                        median_m=med,
                        passed=ok,
                    )
                )
        return dict(cells=records, passed=all(c["passed"] for c in records))

    def prepare(self, pair, patches, keep):
        counts = self.collect(pair, patches, keep)
        self.keys = {
            (s, f): [
                frame.key
                for i, frame in enumerate(pair.selected("train", s))
                if i % 2 == f and frame.key in keep
            ]
            for s, f in self.pixels
        }
        self.single = {j: self.controls([j], self.unions([j])) for j in patches[0]}
        return dict(frame_counts=counts, singleton=self.single)

    def fits(self, members, clouds):
        views = {}
        for cell, frames in self.pixels.items():
            views[cell] = []
            for key, (hits, labels) in zip(self.keys[cell], frames, strict=True):
                indices = np.unique(np.concatenate([labels[j] for j in members]))
                views[cell].append((key, hits[indices, :3]))
        return [
            pivot([clouds[s, f] for s in (0, 1)], [views[s, f] for s in (0, 1)])
            for f in (0, 1)
        ]

    def compare(self, pair, patches, tables, members, keep):
        union = self.unions(members)
        group = self.fits(members, union)
        separate = {j: self.fits([j], self.unions([j])) for j in members}
        control = self.controls(members, union)
        actions = [table[j] for table in tables for j in members] + [IDENTITY]
        cells = []
        for s, f in union:
            target = union[1 - s, 1 - f][:, :3]
            tree = cKDTree(target)
            for j in members:
                x = self.sources[s, f, j][:, :3]
                views = [self.counts[a, b, j] for a in (0, 1) for b in (0, 1)]
                fits = group + separate[j]
                estimates = [
                    _transform(x, m["pose"], s)
                    for m in fits
                    if m["pose"] is not None and len(x)
                ]
                spread = max(
                    (
                        float(np.median(np.linalg.norm(a - b, axis=1)))
                        for a, b in combinations(estimates, 2)
                    ),
                    default=None,
                )
                rows = []
                frozen = np.array([_transform(x, pose, s) for pose in actions])
                for estimate in estimates:
                    d, ids = tree.query(estimate)
                    observed = d <= FIT_TOLERANCE
                    points = target[ids] if len(target) else np.zeros_like(x)
                    rows.append(
                        dict(
                            covered=int(observed.sum()),
                            rigid=conservative_scores(
                                frozen, estimate, True, len(members)
                            ),
                            measured=conservative_scores(
                                frozen, points, observed, len(members)
                            ),
                        )
                    )
                supported = (
                    all(m["valid"] for m in fits)
                    and control["passed"]
                    and self.single[j]["passed"]
                    and min(views) >= 2
                    and spread is not None
                    and spread <= FIT_TOLERANCE
                )
                cells.append(
                    dict(
                        state=s,
                        fold=f,
                        member=j,
                        voxels=len(x),
                        views=views,
                        spread_m=spread,
                        supported=supported,
                        fits=rows,
                    )
                )
        winners = [
            j
            for i, j in enumerate(members)
            if all(
                c["supported"]
                and all(
                    passes(fit[k][i])
                    for fit in c["fits"]
                    for k in ("rigid", "measured")
                )
                for c in cells
            )
        ]
        assert len(winners) <= 1
        return dict(
            group_fits=group,
            member_fits=separate,
            control=control,
            cells=cells,
            winner=next(iter(winners), None),
        )
