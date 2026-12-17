"""Fit region-balanced motion, refine stable inliers, and score a dual-plane correction."""

import hashlib
from itertools import combinations, product
from math import comb

import numpy as np
from scipy.spatial.transform import Rotation

from scargs.automatic_motion import _transform
from scargs.planar_motion import _dominant_plane

from .classical_matches import distinct, fitted, quality
from .depth_geometry import MotionSupport, arm_score, nearest
from .local_features import evaluate
from .view_controls import IDENTITY, passes


def triangles(count):
    if count < 3 or comb(count, 3) <= 4096:
        return combinations(range(count), 3)
    rng = np.random.default_rng(42)
    chosen = set()
    while len(chosen) < 4096:
        chosen.add(tuple(sorted(rng.choice(count, 3, replace=False).tolist())))
    return sorted(chosen)


def residual(points, pose):
    return np.linalg.norm(_transform(points[:, 0], pose, 0) - points[:, 1], axis=1)


def fit(points, owners, members, refit=None):
    rank, models, visited = None, [], set()
    considered = accepted = 0
    for triangle in triangles(len(points)):
        considered += 1
        a, b, c = points[list(triangle)]
        lengths = np.linalg.norm([b - a, c - a, c - b], axis=2)
        longest = lengths.max(axis=0)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        if (
            np.any(np.abs(lengths[:, 0] - lengths[:, 1]) > 0.04)
            or np.any(longest < 0.08)
            or np.any(area < 0.02 * longest)
        ):
            continue
        accepted += 1
        initial = tuple(
            np.flatnonzero(
                residual(points, fitted(points[list(triangle)])) <= 0.02
            ).tolist()
        )
        if len(initial) < 3 or initial in visited:
            continue
        visited.add(initial)
        ids = list(initial)
        pose = fitted(points[ids]) if refit is None else refit(points[ids], owners[ids])
        support = np.flatnonzero(residual(points, pose) <= 0.02).tolist()
        score = quality(points, owners, members, support)
        if score is None or (rank is not None and score < rank):
            continue
        if rank != score:
            rank = score
            models.clear()
        models.append(dict(seed=triangle, refit=initial, support=support, pose=pose))
    return dict(
        tried=considered,
        triangles=accepted,
        refits=len(visited),
        rank=rank,
        models=models,
    )


def unpack(source, row):
    xyz, owners = [], []
    for name in row["sources"]:
        bank = source["observations"][name]
        for rec in bank["records"]:
            xyz.extend(rec["xyz"])
            owners.extend([bank["members"]] * len(rec["xyz"]))
    ids = [i for i, _ in row["witnesses"]]
    points = np.asarray(xyz).reshape(-1, 2, 3)[ids]
    for side in (0, 1):
        assert len(np.unique(np.rint(points[:, side] / 0.008), axis=0)) == len(points)
    return points, np.asarray(owners, int).reshape(-1, 2)[ids]


class FoldPose(MotionSupport):
    def __init__(self, native, parent):
        super().__init__(native, {})
        self.parent = parent

    def compare(self, pair, patches, tables, members, keep):
        group = next(g for g in self.parent["groups"] if g["members"] == members)
        samples = [unpack(self.parent, row) for row in group["folds"]]
        return self.score_samples(
            pair, patches, tables, members, samples, group["identity_ok"]
        )

    def score_samples(
        self,
        pair,
        patches,
        tables,
        members,
        samples,
        identity_ok,
        refit=None,
        folds=None,
    ):
        actions = [table[j] for table in tables for j in members] + [IDENTITY]
        if folds is None:
            folds = [fit(points, owners, members, refit) for points, owners in samples]
        hits = []
        for points, owners in samples:
            candidate_hits = []
            for member in members:
                mask = residual(points, tables[1][member]) <= 0.02
                candidate_hits.append(
                    [
                        [int((mask & (owners[:, s] == j)).sum()) for j in members]
                        for s in (0, 1)
                    ]
                )
            hits.append(candidate_hits)
        winners = set(members) if all(f["models"] for f in folds) else set()
        cross = []
        for f, fold in enumerate(folds):
            points, owners = samples[1 - f]
            for a, model in enumerate(fold["models"]):
                errors = residual(points, model["pose"])
                for b, other in enumerate(folds[1 - f]["models"]):
                    ids = [i for i in other["support"] if errors[i] <= 0.02]
                    cells = evaluate(points[ids], owners[ids], members, actions)
                    spread = []
                    for side, j in product((0, 1), members):
                        x = self.sources[side, 1 - f, j][:, :3]
                        diff = _transform(x, model["pose"], side) - _transform(
                            x, other["pose"], side
                        )
                        spread.append(
                            float(np.median(np.linalg.norm(diff, axis=1)))
                            if len(x)
                            else None
                        )
                    ok = len(ids) >= 8 and all(
                        v is not None and v <= 0.02 for v in spread
                    )
                    passed = [
                        j
                        for i, j in enumerate(members)
                        if ok
                        and all(c["span"] and passes(c["scores"][i]) for c in cells)
                    ]
                    winners.intersection_update(passed)
                    cross.append(
                        dict(
                            fold=f,
                            model=a,
                            opposite=b,
                            ids=ids,
                            cells=cells,
                            spread_m=spread,
                            passed=passed,
                        )
                    )
        direct = sorted(winners)
        eligible = (
            set(direct)
            if identity_ok
            and all(self.controls[s, f, j] for s, f in self.pixels for j in members)
            else set()
        )
        full = []
        if eligible:
            for s, f in self.pixels:
                for index, model in enumerate(folds[1 - f]["models"]):
                    points = [self.sources[s, f, j][:, :3] for j in members]
                    queries = [_transform(x, model["pose"], s) for x in points]
                    clouds, audit = self.clouds(
                        1 - s, f, members, queries, patches, pair.cfg
                    )
                    tree, ids = clouds["extended"]
                    for j, x, query in zip(members, points, queries, strict=True):
                        known, y, near, _ = nearest(tree, query)
                        pixels = np.full(len(query), -1, dtype="<i8")
                        pixels[known] = ids[near[known]]
                        scores = arm_score(
                            np.array([_transform(x, p, s) for p in actions]),
                            y,
                            known,
                            members,
                        )
                        eligible.intersection_update(
                            m
                            for m, r in zip(members, scores)
                            if min(r["gain_m"]) > 0.02 and r["median_m"] <= 0.02
                        )
                        full.append(
                            dict(
                                state=s,
                                fold=f,
                                member=j,
                                model=index,
                                scores=scores,
                                audit=audit,
                                count=len(x),
                                known=int(known.sum()),
                                pixels_sha256=hashlib.sha256(
                                    pixels.tobytes()
                                ).hexdigest(),
                            )
                        )
        return dict(
            folds=folds,
            hits=hits,
            cross=cross,
            identity_ok=identity_ok,
            direct=direct,
            surface_cells=full,
            eligible=sorted(eligible),
        )


def entries(name, source, row, keys):
    if name == "pooled":
        return [(n["xyz"], n["owners"]) for n in row["nodes"]]
    if name in ("sam", "strips"):
        banks = [source["banks"][f"{s}/{f}"] for s, f in keys]
        return [
            (
                [b["xyz"][i] for b, i in zip(banks, pair[:2])],
                [b["owners"][i] for b, i in zip(banks, pair[:2])],
            )
            for pair in row["pairs"]
        ]
    if name == "loftr":
        pairs = [
            (p, owner)
            for r in row["records"]
            for p, owner in zip(r["xyz"], r["owners"], strict=True)
        ]
    else:
        pairs = [
            (p, source["observations"][key]["members"])
            for key in row["sources"]
            for r in source["observations"][key]["records"]
            for p in r["xyz"]
        ]
    return [pairs[i] for i, _ in row["witnesses"]]


def union(sources, rows, keys):
    merged = {}
    for name, row in rows.items():
        for (a, b), labels in entries(name, sources[name], row, keys):
            key = (tuple(a), tuple(b), tuple(labels))
            merged.setdefault(key, set()).add(name)
    points = np.asarray([[a, b] for a, b, _ in merged]).reshape(-1, 2, 3)
    owners = np.asarray([labels for _, _, labels in merged], int).reshape(-1, 2)
    return points, owners, [sorted(v) for v in merged.values()]


def observed_plane(points):
    result = _dominant_plane(points[:, :3])
    if result is None:
        return None
    cloud, face, center, normal, tolerance = result
    return dict(
        center=center.tolist(),
        normal=normal.tolist(),
        tolerance=float(tolerance),
        voxels=len(cloud),
        inliers=len(face),
    )


def basis(normal):
    tangent = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
    tangent /= np.linalg.norm(tangent)
    return np.column_stack((tangent, np.cross(normal, tangent), normal))


def correct(points, labels, start, planes):
    if any(p is None for p in planes):
        return dict(status="missing_plane")
    ids = start["support"]
    old = np.array(start["pose"]["R"])
    n0, n1 = (np.array(p["normal"]) for p in planes)
    alignment = n1 @ old @ n0
    if abs(alignment) <= 1e-12:
        return dict(status="ambiguous_orientation")
    sign = 1 if alignment > 0 else -1
    source, target = basis(n0), basis(sign * n1)
    centers = [np.array(p["center"]) for p in planes]
    weights = np.zeros(len(ids))
    for side in labels[ids].T:
        _, inverse, counts = np.unique(side, return_inverse=True, return_counts=True)
        weights += 0.5 / (len(counts) * counts[inverse])
    x, y = points[ids].transpose(1, 0, 2)
    cx, cy = weights @ x, weights @ y
    left = ((x - cx) @ source)[:, :2]
    right = ((y - cy) @ target)[:, :2]
    covariance = (weights[:, None] * left).T @ right
    cosine, sine = np.trace(covariance), covariance[0, 1] - covariance[1, 0]
    length = np.hypot(cosine, sine)
    if length <= 1e-12:
        return dict(status="ambiguous_twist")
    c, s = cosine / length, sine / length
    rotation = target @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ source.T
    shift = cy - rotation @ cx
    shift += n1 * (n1 @ (centers[1] - rotation @ centers[0] - shift))
    pose = dict(R=rotation.tolist(), t=shift.tolist())
    support = np.flatnonzero(residual(points, pose) <= 0.02).tolist()
    status = "ok"
    if len(support) < 8:
        status = "too_few"
    elif any(
        np.linalg.matrix_rank(v - v.mean(0)) < 2
        for v in points[support].transpose(1, 0, 2)
    ):
        status = "collinear"
    return dict(
        status=status,
        sign=sign,
        support=support,
        pose=pose,
        rotation_change_deg=float(
            np.degrees(Rotation.from_matrix(rotation @ old.T).magnitude())
        ),
        centroid_change_m=float(
            np.linalg.norm((rotation - old) @ cx + shift - start["pose"]["t"])
        ),
    )


class MaterialPlane(FoldPose):
    def __init__(self, native, stable, material):
        super().__init__(native, stable)
        self.material = material

    def compare(self, pair, patches, tables, members, keep):
        stable, material = (
            next(g for g in data["groups"] if g["members"] == members)
            for data in (self.parent, self.material)
        )
        clouds = self.unions(members)
        samples, folds = [], []
        for f, row in enumerate(material["samples"]):
            points = np.array(row["xyz"]).reshape(-1, 2, 3)
            owners = np.array(row["owners"], int).reshape(-1, 2)
            planes = [observed_plane(clouds[s, f]) for s in (0, 1)]
            paths = [
                correct(points, owners, model, planes)
                for model in stable["folds"][f]["models"]
            ]
            models = (
                [dict(pose=p["pose"], support=p["support"]) for p in paths]
                if all(p["status"] == "ok" for p in paths)
                else []
            )
            folds.append(dict(planes=planes, paths=paths, models=models))
            samples.append((points, owners))
        return self.score_samples(
            pair, patches, tables, members, samples, stable["identity_ok"], folds=folds
        )


def weighted_pose(points, labels):
    weights = np.zeros(len(points))
    for side in (0, 1):
        _, inverse, counts = np.unique(
            labels[:, side], return_inverse=True, return_counts=True
        )
        weights += 0.5 / (len(counts) * counts[inverse])
    x, y = points.transpose(1, 0, 2)
    cx, cy = weights @ x, weights @ y
    u, _, vt = np.linalg.svd(((x - cx) * weights[:, None]).T @ (y - cy))
    if np.linalg.det(vt.T @ u.T) < 0:
        vt[-1] *= -1
    rotation = vt.T @ u.T
    return dict(R=rotation.tolist(), t=(cy - rotation @ cx).tolist())


def ordered_samples(sources, rows, keys):
    x, labels, origins = union(sources, rows, keys)
    sort_keys = np.column_stack((x.reshape(len(x), 6), labels))
    order = np.lexsort(sort_keys.T[::-1])
    keep = distinct(np.rint(x / 0.008).astype(int), order)
    return x[keep], labels[keep], [origins[i] for i in keep]


def identity_row(sample, members):
    xyz, labels, _ = sample
    cells = evaluate(xyz, labels, members, None)
    return dict(
        count=len(xyz),
        cells=cells,
        passed=len(xyz) >= 8 and all(c["identity_ok"] for c in cells),
    )


class BalancedPose(FoldPose):
    def __init__(self, native, sources):
        super().__init__(native, None)
        self.observations = sources

    def prepare(self, pair, patches, keep):
        base = super().prepare(pair, patches, keep)
        self.member_identity = {}
        for j in patches[0]:
            checks = []
            for s in (0, 1):
                rows = {
                    k: v["pooled_controls" if k == "pooled" else "view_controls"][
                        str(j)
                    ][s]
                    for k, v in self.observations.items()
                }
                checks.append(
                    identity_row(
                        ordered_samples(self.observations, rows, [(s, 0), (s, 1)]), [j]
                    )
                )
            self.member_identity[j] = checks
        return dict(**base, member_identity=self.member_identity)

    def compare(self, pair, patches, tables, members, keep):
        groups = {
            k: next(g for g in v["groups"] if g["members"] == members)
            for k, v in self.observations.items()
        }
        checks, samples = [], []
        for f in (0, 1):
            rows = {k: g["controls"][f] for k, g in groups.items()}
            checks.append(
                identity_row(
                    ordered_samples(self.observations, rows, [(f, 0), (f, 1)]), members
                )
            )
            rows = {k: g["folds"][f] for k, g in groups.items()}
            samples.append(ordered_samples(self.observations, rows, [(0, f), (1, f)]))
        stable = all(r["passed"] for r in checks) and all(
            r["passed"] for j in members for r in self.member_identity[j]
        )
        result = self.score_samples(
            pair,
            patches,
            tables,
            members,
            [s[:2] for s in samples],
            stable,
            weighted_pose,
        )
        result["identity_checks"] = checks
        result["samples"] = [
            dict(xyz=x.tolist(), owners=y.tolist(), origins=o) for x, y, o in samples
        ]
        return result


def converge(points, owners, start):
    support = list(start)
    history = [support]
    for _ in range(64):
        if len(support) < 8:
            return dict(status="too_few", history=history)
        selected = points[support]
        if any(
            np.linalg.matrix_rank(x - x.mean(0)) < 2
            for x in selected.transpose(1, 0, 2)
        ):
            return dict(status="collinear", history=history)
        pose = weighted_pose(selected, owners[support])
        updated = np.flatnonzero(residual(points, pose) <= 0.02).tolist()
        if updated == support:
            return dict(status="stable", history=history, pose=pose)
        history.append(updated)
        if updated in history[:-1]:
            return dict(status="cycle", history=history)
        support = updated
    return dict(status="budget", history=history)


def refine(points, owners, baseline):
    paths = [converge(points, owners, r["support"]) for r in baseline["models"]]
    models = {}
    if all(r["status"] == "stable" for r in paths):
        for row in paths:
            support = tuple(row["history"][-1])
            models.setdefault(support, dict(support=list(support), pose=row["pose"]))
    return dict(paths=paths, models=list(models.values()))


class StablePose(FoldPose):
    def compare(self, pair, patches, tables, members, keep):
        baseline = next(g for g in self.parent["groups"] if g["members"] == members)
        samples = [
            (
                np.asarray(s["xyz"]).reshape(-1, 2, 3),
                np.asarray(s["owners"], int).reshape(-1, 2),
            )
            for s in baseline["samples"]
        ]
        folds = [
            refine(x, owners, old)
            for (x, owners), old in zip(samples, baseline["folds"], strict=True)
        ]
        return self.score_samples(
            pair,
            patches,
            tables,
            members,
            samples,
            baseline["identity_ok"],
            folds=folds,
        )
