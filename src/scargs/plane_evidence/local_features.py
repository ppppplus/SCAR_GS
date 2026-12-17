"""Build local image and depth matches across repeated camera views."""

import hashlib
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from scargs.automatic_motion import Visibility, _transform, features, moving_evidence
from scargs.planar_motion import _dominant_plane

from .view_controls import IDENTITY, ObservedPivot, conservative_scores, passes


def best_two(distances):
    indices = np.argmin(distances, axis=1)
    first, second = np.partition(distances, 1, axis=1)[:, :2].T
    ratio = np.full(len(indices), np.inf)
    valid = np.isfinite(second) & (second > 0)
    ratio[valid] = np.sqrt(first[valid] / second[valid])
    return indices, ratio


def reciprocal(distances):
    if min(distances.shape) < 2:
        return []
    target, forward = best_two(distances)
    source, reverse = best_two(distances.T)
    rows = np.flatnonzero(
        (source[target] == np.arange(len(target)))
        & (forward < 0.7)
        & (reverse[target] < 0.7)
    )
    return [(i, target[i], max(forward[i], reverse[target[i]])) for i in rows]


def face_geometry(planes, sign):
    a, b = planes
    axis = np.cross(a[3], b[3])
    sine = np.linalg.norm(axis)
    if sine < 0.2:
        return None
    axis /= sine

    def axes(normal):
        return np.column_stack((axis, normal, np.cross(axis, normal)))

    rotation = axes(sign * b[3]) @ axes(a[3]).T
    base = b[3] * ((b[2] - rotation @ a[2]) @ b[3])
    return dict(R=rotation, t=base, line=np.cross(axis, b[3]))


def independent_inliers(rows, indices):
    for a, b in combinations(indices, 2):
        if all(i != j for i, j in zip(rows[a]["views"], rows[b]["views"], strict=True)):
            if (
                min(np.linalg.norm(np.subtract(rows[a]["xyz"], rows[b]["xyz"]), axis=1))
                >= 0.08
            ):
                return True
    return False


def estimate(rows, geometry):
    if geometry is None or not rows:
        return []
    x, y = np.array([r["xyz"] for r in rows]).transpose(1, 0, 2)
    delta = y - _transform(x, geometry, 0)
    line = geometry["line"]
    shifts = delta @ line
    perpendicular = delta - np.outer(shifts, line)
    squared = np.einsum("ij,ij->i", perpendicular, perpendicular)
    voxels = np.rint(np.stack((x, y), axis=1) / 0.008).astype(int)
    best = 0
    models = []
    for index, shift in enumerate(shifts):
        inliers = np.flatnonzero(squared + (shifts - shift) ** 2 <= 0.02**2)
        support = min(len(np.unique(voxels[inliers, s], axis=0)) for s in (0, 1))
        if support < max(2, best) or not independent_inliers(rows, inliers):
            continue
        if support > best:
            models = []
            best = support
        pose = dict(R=geometry["R"].tolist(), t=(geometry["t"] + shift * line).tolist())
        models.append(
            dict(
                seed=index,
                shift_m=float(shift),
                inliers=inliers.tolist(),
                support=support,
                pose=pose,
            )
        )
    return models


def feature_digest(record):
    h = hashlib.sha256()
    for k in ("xyz", "desc", "owner"):
        h.update(np.ascontiguousarray(record[k]).tobytes())
    return h.hexdigest()


class GuidedFaces(ObservedPivot):
    def prepare(self, pair, patches, keep):
        base = super().prepare(pair, patches, keep)
        self.banks = {}
        audits = {}
        training = [pair.selected("train", s) for s in (0, 1)]
        allowed = {
            str(p.resolve())
            for side in training
            for f in side
            if f.key in keep
            for p in (f.rgb_path, f.depth_path)
        }
        decode = cv2.imread
        opened = set()

        def read(path, *args):
            resolved = str(Path(path).resolve())
            if resolved not in allowed:
                raise ValueError(resolved)
            opened.add(resolved)
            return decode(path, *args)

        with patch.object(cv2, "imread", read):
            for s, patches_by_id in enumerate(patches):
                xyz = np.concatenate(list(patches_by_id.values()))
                owner = np.repeat(
                    list(patches_by_id), [len(p) for p in patches_by_id.values()]
                )
                tree = cKDTree(xyz)
                for f in (0, 1):
                    opposite = [
                        v
                        for i, v in enumerate(training[1 - s])
                        if v.key in keep and i % 2 == f
                    ]
                    with patch.object(pair, "selected", return_value=opposite):
                        visibility = Visibility(pair, 1 - s)
                    views = []
                    for i, camera in enumerate(training[s]):
                        if i % 2 != f or camera.key not in keep:
                            continue
                        raw = features(camera, pair.cfg, visibility)
                        dist, idx = tree.query(raw["xyz"])
                        used = dist < 0.04
                        row = dict(
                            key=camera.key,
                            xyz=raw["xyz"][used],
                            desc=raw["desc"][used],
                            owner=owner[idx[used]],
                        )
                        audits[camera.key] = dict(
                            count=int(used.sum()), sha256=feature_digest(row)
                        )
                        views.append(row)
                    self.banks[s, f] = views
        assert opened == allowed
        return dict(**base, native=audits, native_reads=sorted(opened))

    def fit(self, union, members, fold):
        planes = [_dominant_plane(union[s, fold][:, :3]) for s in (0, 1)]
        faces = [
            dict(center=p[2].tolist(), normal=p[3].tolist()) if p is not None else None
            for p in planes
        ]
        result = dict(faces=faces, banks={}, models=[])
        if any(p is None for p in planes) or face_geometry(planes, 1) is None:
            return result
        geometries = {sign: face_geometry(planes, sign) for sign in (1, -1)}
        records = {sign: {} for sign in (0, 1, -1)}
        for a in self.banks[0, fold]:
            ia = np.flatnonzero(np.isin(a["owner"], members))
            if len(ia) < 2:
                continue
            x = a["xyz"][ia]
            for b in self.banks[1, fold]:
                ib = np.flatnonzero(np.isin(b["owner"], members))
                if len(ib) < 2:
                    continue
                y = b["xyz"][ib]
                distances = cdist(a["desc"][ia], b["desc"][ib], metric="sqeuclidean")
                for sign in records:
                    costs = distances
                    if sign:
                        geo = geometries[sign]
                        line = geo["line"]
                        mapped = _transform(x, geo, 0)
                        projection = np.stack(
                            (planes[1][3], np.cross(planes[1][3], line)), axis=1
                        )
                        gap = cdist(mapped @ projection, y @ projection, "sqeuclidean")
                        costs = np.where(gap <= 0.02**2, distances, np.inf)
                    for i, j, ratio in reciprocal(costs):
                        key = tuple(np.rint(np.r_[x[i], y[j]] / 0.008).astype(int))
                        old = records[sign].get(key)
                        if old is None or ratio < old["ratio"]:
                            records[sign][key] = dict(
                                xyz=[x[i].tolist(), y[j].tolist()],
                                ratio=float(ratio),
                                owners=[int(a["owner"][ia[i]]), int(b["owner"][ib[j]])],
                                views=[a["key"], b["key"]],
                                indices=[int(ia[i]), int(ib[j])],
                            )
        for sign, values in records.items():
            rows = [values[k] for k in sorted(values)]
            result["banks"][str(sign)] = rows
            if sign:
                for m in estimate(rows, geometries[sign]):
                    result["models"].append(dict(sign=sign, **m))
        best = max((m["support"] for m in result["models"]), default=0)
        result["models"] = [m for m in result["models"] if m["support"] == best]
        return result

    def compare(self, pair, patches, tables, members, keep):
        union = self.unions(members)
        fits = [self.fit(union, members, f) for f in (0, 1)]
        actions = [table[j] for table in tables for j in members] + [IDENTITY]
        cells = []
        for s, f in union:
            target = union[1 - s, f][:, :3]
            tree = cKDTree(target)
            for j in members:
                x = self.sources[s, f, j][:, :3]
                frozen = np.array([_transform(x, p, s) for p in actions])
                measured = []
                views = [
                    self.counts[s, f, j],
                    sum(
                        any(len(idx[m]) for m in members)
                        for _, idx in self.pixels[1 - s, f]
                    ),
                ]
                spread = None
                if all(v["models"] for v in fits) and len(x):
                    estimates = [
                        _transform(x, m["pose"], s) for v in fits for m in v["models"]
                    ]
                    spread = max(
                        float(np.median(np.linalg.norm(a - b, axis=1)))
                        for a, b in combinations(estimates, 2)
                    )
                valid = bool(
                    self.single[j]["passed"]
                    and min(views) >= 2
                    and spread is not None
                    and spread <= 0.02
                )
                for m in fits[1 - f]["models"]:
                    direct = []
                    hits = 0
                    rows = []
                    if fits[f]["banks"]:
                        n0, n1 = [v["normal"] for v in fits[f]["faces"]]
                        sign = (
                            1
                            if np.asarray(n1) @ np.asarray(m["pose"]["R"]) @ n0 >= 0
                            else -1
                        )
                        rows = [
                            r
                            for r in fits[f]["banks"][str(sign)]
                            if r["owners"][s] == j
                        ]
                    if rows:
                        ends = np.array([r["xyz"] for r in rows])
                        src = ends[:, s]
                        dst = ends[:, 1 - s]
                        hits = int(
                            (
                                np.linalg.norm(
                                    _transform(src, m["pose"], s) - dst, axis=1
                                )
                                <= 0.02
                            ).sum()
                        )
                        direct = conservative_scores(
                            np.array([_transform(src, p, s) for p in actions]),
                            dst,
                            True,
                            len(members),
                        )
                    scores = []
                    covered = 0
                    if len(x) and len(target):
                        dist, idx = tree.query(_transform(x, m["pose"], s))
                        known = dist <= 0.02
                        covered = int(known.sum())
                        scores = conservative_scores(
                            frozen, target[idx], known, len(members)
                        )
                    valid = bool(valid and hits and scores)
                    measured.append(
                        dict(
                            seed=m["seed"],
                            sign=m["sign"],
                            pairs=len(rows),
                            hits=hits,
                            covered=covered,
                            direct=direct,
                            scores=scores,
                        )
                    )
                cells.append(
                    dict(
                        state=s,
                        fold=f,
                        member=j,
                        views=views,
                        voxels=len(x),
                        spread_m=spread,
                        eligible=valid,
                        measured=measured,
                    )
                )
        winners = [
            m
            for i, m in enumerate(members)
            if all(
                c["eligible"]
                and all(
                    passes(row[k][i])
                    for row in c["measured"]
                    for k in ("scores", "direct")
                )
                for c in cells
            )
        ]
        assert len(winners) <= 1
        return dict(fits=fits, cells=cells, winner=next(iter(winners), None))


def chart_frames(planes):
    normals = [p[3] for p in planes]
    common = np.cross(*normals)
    if np.linalg.norm(common) < 0.2:
        common = np.eye(3)[np.argmin(np.abs(normals[0]))]
    bases = []
    for normal in normals:
        u = common - (common @ normal) * normal
        u /= np.linalg.norm(u)
        bases.append(np.column_stack((u, np.cross(normal, u), normal)))
    return bases


def read_view(frame, cfg):
    with Image.open(frame.rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    with Image.open(frame.depth_path) as image:
        z = np.asarray(image).astype(float) * cfg.depth_scale
    h, w = z.shape
    assert cfg.depth_kind == "z" and rgb.shape == (h, w, 3)
    k = frame.K.astype(float).copy()
    k[0] *= w / frame.width
    k[1] *= h / frame.height
    return dict(
        key=frame.key,
        pose=frame.cv_c2w,
        k=k,
        rgb=rgb,
        depth=z,
        clip=(cfg.near, cfg.far),
    )


def centers(x, plane, basis):
    coords = (x - plane[2]) @ basis
    ids = np.flatnonzero(np.abs(coords[:, 2]) <= 0.02)
    uv = coords[ids, :2]
    cell = np.rint(uv / 0.008).astype(int)
    error = np.sum((uv - 0.008 * cell) ** 2, axis=1)
    order = np.lexsort((ids, error, cell[:, 1], cell[:, 0]))
    _, first = np.unique(cell[order], axis=0, return_index=True)
    return np.sort(ids[order[first]])


def sample(points, view):
    pos = (points - view["pose"][:3, 3]) @ view["pose"][:3, :3]
    pix = pos @ view["k"].T
    uv = np.rint(pix[:, :, :2] / np.maximum(pix[:, :, 2:], 1e-8)).astype(int)
    depth = view["depth"]
    h, w = depth.shape
    valid = (pos[:, :, 2] > 0) & (uv >= 0).all(axis=2) & (uv < [w, h]).all(axis=2)
    u, v = uv[:, :, 0].clip(0, w - 1), uv[:, :, 1].clip(0, h - 1)
    z = depth[v, u]
    k = view["k"]
    rays = np.stack(
        ((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(z)), axis=2
    )
    valid &= (
        (z > view["clip"][0])
        & (z < view["clip"][1])
        & (np.linalg.norm(rays * z[:, :, None] - pos, axis=2) <= 0.02)
    )
    measured = valid.all(axis=1)
    rgb = view["rgb"][v, u].astype(float)
    values = (rgb - rgb.mean(axis=1, keepdims=True)).reshape(-1, 75)
    norm = np.linalg.norm(values, axis=1)
    good = measured & (norm >= 2 * np.sqrt(75))
    values /= np.maximum(norm, 1e-12)[:, None]
    return measured, good, values


def describe(x, plane, basis, views):
    ids = centers(x, plane, basis)
    uv = np.array(list(product(range(-2, 3), repeat=2)))
    offsets = (0.004 * uv) @ basis[:, :2].T
    kept, features, witnesses = [], [], []
    supported = contrast = 0
    for start in range(0, len(ids), 512):
        chunk = ids[start : start + 512]
        sites = x[chunk, None] + offsets
        observed = [sample(sites, view) for view in views]
        if len(observed) < 2:
            continue
        supported += int((np.sum([v[0] for v in observed], axis=0) >= 2).sum())
        contrast += int((np.sum([v[1] for v in observed], axis=0) >= 2).sum())
        best = np.full(len(chunk), -np.inf)
        pair = np.zeros((len(chunk), 2), int)
        for i, j in combinations(range(len(views)), 2):
            _, a, da = observed[i]
            _, b, db = observed[j]
            sim = np.einsum("ij,ij->i", da, db)
            better = a & b & (sim > best)
            best[better] = sim[better]
            pair[better] = i, j
        for n in np.flatnonzero(best >= 0.9):
            i, j = pair[n]
            vector = observed[i][2][n] + observed[j][2][n]
            features.append(vector / np.linalg.norm(vector))
            kept.append(int(chunk[n]))
            witnesses.append([int(i), int(j)])
    vectors = np.array(features).reshape(-1, 75)
    record = dict(
        centers=len(ids),
        supported=supported,
        contrast=contrast,
        accepted=len(kept),
        indices=kept,
        cameras=[v["key"] for v in views],
        witnesses=witnesses,
        sha256=hashlib.sha256(vectors.astype("<f8").tobytes()).hexdigest(),
    )
    return x[kept], vectors, record


def alternatives(source, target, xyz):
    n = len(target)
    indices = np.full(len(source), -1, int)
    ratios = np.full(len(source), np.inf)
    first = np.full(len(source), np.inf)
    if n < 2 or not len(source):
        return indices, ratios, first
    grid = target.reshape(-1, 5, 5, 3)
    variants = np.concatenate(
        [grid[:, ::a, ::b].reshape(-1, 75) for a, b in product((1, -1), repeat=2)]
    )
    tree = cKDTree(variants)
    for start in range(0, len(source), 128):
        batch = np.arange(start, min(start + 128, len(source)))
        k = min(8, 4 * n)
        while len(batch):
            distances, neighbors = tree.query(source[batch], k=k)
            site = neighbors % n
            d0 = distances[:, 0]
            chosen = np.min(np.where(distances == d0[:, None], site, n), axis=1)
            other = np.linalg.norm(xyz[site] - xyz[chosen, None], axis=2) > 0.02
            d1 = np.min(np.where(other, distances, np.inf), axis=1)
            done = ((distances[:, -1] > d0) & np.isfinite(d1)) | (k == 4 * n)
            valid = done & np.isfinite(d1) & (d1 > 0)
            indices[batch[valid]] = chosen[valid]
            ratios[batch[valid]] = d0[valid] / d1[valid]
            first[batch[valid]] = d0[valid]
            batch = batch[~done]
            k = min(k * 2, 4 * n)
    return indices, ratios, first


def match(left, right):
    x, a, _ = left
    y, b, _ = right
    forward, r0, d0 = alternatives(a, b, y)
    reverse, r1, _ = alternatives(b, a, x)
    rows = []
    for i in np.flatnonzero((forward >= 0) & (r0 < 0.7) & (1 - d0**2 / 2 >= 0.9)):
        j = forward[i]
        if reverse[j] == i and r1[j] < 0.7:
            rows.append([int(i), int(j)])
    return np.array(rows, int).reshape(-1, 2)


def evaluate(samples, owner, members, actions):
    results = []
    for s, j in product((0, 1), members):
        points = samples[owner[:, s] == j]
        x, y = points[:, s], points[:, 1 - s]
        # Compare one point against the remaining points at a time.
        span = False
        for i in range(len(x) - 1):
            if np.any(
                (np.linalg.norm(x[i + 1 :] - x[i], axis=1) >= 0.08)
                & (np.linalg.norm(y[i + 1 :] - y[i], axis=1) >= 0.08)
            ):
                span = True
                break
        med = float(np.median(np.linalg.norm(x - y, axis=1))) if len(x) else None
        scores = (
            conservative_scores(
                np.array([_transform(x, p, s) for p in actions]), y, True, len(members)
            )
            if actions and len(x)
            else []
        )
        results.append(
            dict(
                side=s,
                member=j,
                count=len(x),
                span=span,
                median_identity_m=med,
                identity_ok=bool(span and med <= 0.02),
                scores=scores,
            )
        )
    return results


class LocalPatches(ObservedPivot):
    def run_pair(self, clouds, sides, members, actions=None):
        points = [clouds[key][:, :3] for key in sides]
        planes = [_dominant_plane(p) for p in points]
        samples = np.empty((0, 2, 3))
        owners = np.empty((0, 2), int)
        banks = []
        indices = np.empty((0, 2), int)
        if all(p is not None for p in planes):
            for x, p, b, key in zip(
                points, planes, chart_frames(planes), sides, strict=True
            ):
                banks.append(describe(x, p, b, self.views[key]))
            indices = match(*banks)
            samples = np.stack(
                [bank[0][indices[:, i]] for i, bank in enumerate(banks)], axis=1
            )
            owners = np.stack(
                [
                    self.labels[s][self.trees[s].query(samples[:, i])[1]]
                    for i, (s, f) in enumerate(sides)
                ],
                axis=1,
            )
        return dict(
            sides=sides,
            faces=[
                None if p is None else [p[2].tolist(), p[3].tolist()] for p in planes
            ],
            banks=[b[2] for b in banks],
            pairs=indices.tolist(),
            cells=evaluate(samples, owners, members, actions),
        )

    def prepare(self, pair, patches, keep):
        base = super().prepare(pair, patches, keep)
        self.labels = [
            np.repeat(list(p), [len(x) for x in p.values()]) for p in patches
        ]
        self.trees = [cKDTree(np.vstack(list(p.values()))) for p in patches]
        self.views = {
            (s, f): [
                read_view(v, pair.cfg)
                for i, v in enumerate(pair.selected("train", s))
                if v.key in keep and i % 2 == f
            ]
            for s, f in self.pixels
        }
        self.identity = {}
        for j in patches[0]:
            clouds = self.unions([j])
            self.identity[j] = [
                self.run_pair(clouds, [(s, 0), (s, 1)], [j]) for s in (0, 1)
            ]
        return dict(**base, patch_controls=self.identity)

    def compare(self, pair, patches, tables, members, keep):
        clouds = self.unions(members)
        actions = [t[j] for t in tables for j in members] + [IDENTITY]
        control = [self.run_pair(clouds, [(s, 0), (s, 1)], members) for s in (0, 1)]
        motion = [
            self.run_pair(clouds, [(0, f), (1, f)], members, actions) for f in (0, 1)
        ]
        good = [
            j
            for i, j in enumerate(members)
            if all(
                c["span"] and passes(c["scores"][i])
                for row in motion
                for c in row["cells"]
            )
        ]
        eligible = (
            good
            if all(c["identity_ok"] for row in control for c in row["cells"])
            and all(self.single[j]["passed"] for j in members)
            else []
        )
        return dict(
            controls=control, folds=motion, direct=good, eligible=eligible, winner=None
        )


def detect(frame, cfg, index, owners, visibility):
    gray = cv2.cvtColor(cv2.imread(str(frame.rgb_path)), cv2.COLOR_BGR2GRAY)
    detector = cv2.AKAZE_create()
    points, descriptions = detector.detectAndCompute(gray, None)
    if descriptions is None:
        descriptions = np.empty((0, detector.descriptorSize()), np.uint8)
    depth = cv2.imread(str(frame.depth_path), cv2.IMREAD_UNCHANGED)
    assert cfg.depth_kind == "z" and depth.shape == gray.shape
    h, w = gray.shape
    uv = np.asarray([point.pt for point in points]).reshape(-1, 2)
    u, v = np.rint(uv).astype(int).T
    z = depth[v, u].astype(float) * cfg.depth_scale
    k = frame.K.copy()
    k[0] *= w / frame.width
    k[1] *= h / frame.height
    rays = np.column_stack(
        (
            (uv[:, 0] - k[0, 2]) / k[0, 0],
            (uv[:, 1] - k[1, 2]) / k[1, 1],
            np.ones(len(z)),
        )
    )
    xyz = (rays * z[:, None]) @ frame.cv_c2w[:3, :3].T + frame.cv_c2w[:3, 3]
    distance, j = index.query(xyz)
    ids = np.flatnonzero((z > cfg.near) & (z < cfg.far) & (distance < 0.04))
    free, surface = visibility.evidence(xyz[ids])
    return dict(
        key=frame.key,
        ids=ids,
        xyz=xyz[ids],
        desc=descriptions[ids],
        owner=owners[j[ids]],
        moving=moving_evidence(free, surface, minimum=1),
    )


def scoped(banks, members):
    result = []
    for bank in banks:
        keep = np.isin(bank["owner"], members)
        result.append(
            {k: v[keep] if isinstance(v, np.ndarray) else v for k, v in bank.items()}
        )
    return result


def edges(left, right, mode):
    if min(len(left["ids"]), len(right["ids"])) < 2:
        return {}
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def best(a, b):
        return {
            m.queryIdx: (m.trainIdx, m.distance / n.distance)
            for m, n in matcher.knnMatch(a, b, k=2)
            if m.distance < 0.7 * n.distance
        }

    forward = best(left["desc"], right["desc"])
    reverse = best(right["desc"], left["desc"])
    matches = {}
    for i, (j, r) in forward.items():
        if j not in reverse or reverse[j][0] != i:
            continue
        delta = np.linalg.norm(left["xyz"][i] - right["xyz"][j])
        if mode == "within" and (delta > 0.02 or left["owner"][i] != right["owner"][j]):
            continue
        if mode == "motion" and (
            delta <= 0.04 or not (left["moving"][i] or right["moving"][j])
        ):
            continue
        a, b = (left["key"], int(left["ids"][i])), (right["key"], int(right["ids"][j]))
        matches[a, b] = max(r, reverse[j][1])
    return matches


def tracks(left, right, mode):
    within = []
    sites = {}
    for side in (left, right):
        links = {}
        for a, b in combinations(sorted(side, key=lambda v: v["key"]), 2):
            links.update(edges(a, b, "within"))
        within.append(links)
        for bank in side:
            for i, native in enumerate(bank["ids"]):
                sites[bank["key"], int(native)] = bank["xyz"][i], int(bank["owner"][i])
    cross = {}
    for a in left:
        for b in right:
            for (u, v), ratio in edges(a, b, mode).items():
                cross.setdefault(u, {})[v] = ratio
    cycles = []
    for (a, c), ac in within[0].items():
        for b, ab in cross.get(a, {}).items():
            for d, cd in cross.get(c, {}).items():
                bd = within[1].get(tuple(sorted((b, d))))
                if bd is not None:
                    cycles.append((max(ab, ac, cd, bd), (a, c, b, d)))
    used = [set(), set()]
    kept = []
    for worst, keys in sorted(cycles):
        p = np.stack([sites[node][0] for node in keys]).reshape(2, 2, 3).mean(axis=1)
        u, v = map(tuple, np.rint(p / 0.008).astype(int))
        if u in used[0] or v in used[1]:
            continue
        used[0].add(u)
        used[1].add(v)
        kept.append(
            dict(
                views=keys,
                xyz=p.tolist(),
                owners=[sites[keys[i]][1] for i in (0, 2)],
                ratio=worst,
            )
        )
    return dict(
        within=[len(links) for links in within],
        cross=sum(map(len, cross.values())),
        cycles=len(cycles),
        tracks=kept,
    )


def score_tracks(records, members, actions=None):
    cells = []
    for side in (0, 1):
        for j in members:
            samples = [t["xyz"] for t in records["tracks"] if t["owners"][side] == j]
            ends = np.asarray(samples).reshape(-1, 2, 3)
            x, y = ends[:, side], ends[:, 1 - side]
            spans = (
                np.linalg.norm(np.ptp(ends, axis=0), axis=1).tolist()
                if len(x)
                else [0.0, 0.0]
            )
            median = float(np.median(np.linalg.norm(x - y, axis=1))) if len(x) else None
            located = len(x) >= 2 and min(spans) >= 0.08
            gains = []
            if actions is not None and len(x):
                gains = conservative_scores(
                    np.asarray([_transform(x, p, side) for p in actions]),
                    y,
                    True,
                    len(members),
                )
            cells.append(
                dict(
                    side=side,
                    member=j,
                    count=len(x),
                    spans_m=spans,
                    median_identity_m=median,
                    located=located,
                    identity_ok=bool(located and median <= 0.02),
                    scores=gains,
                )
            )
    return cells


class FourViews(ObservedPivot):
    def controls_for(self, members):
        cells = []
        for s in (0, 1):
            a, b = [scoped(self.banks[s, f], members) for f in (0, 1)]
            row = tracks(a, b, "identity")
            cells.append(dict(state=s, **row, cells=score_tracks(row, members)))
        return cells

    def prepare(self, pair, patches, keep):
        result = super().prepare(pair, patches, keep)
        views = {
            (s, f): [
                v
                for i, v in enumerate(pair.selected("train", s))
                if v.key in keep and i % 2 == f
            ]
            for s, f in self.pixels
        }
        allowed = {
            str(p.resolve())
            for frames in views.values()
            for fr in frames
            for p in (fr.rgb_path, fr.depth_path)
        }
        opened = set()
        decode = cv2.imread

        def read(path, *args):
            name = str(Path(path).resolve())
            assert name in allowed
            opened.add(name)
            return decode(path, *args)

        self.banks = {}
        audits = {}
        with patch.object(cv2, "imread", read):
            for (s, f), frames in views.items():
                opposite = views[1 - s, f]
                vis = Visibility(
                    SimpleNamespace(cfg=pair.cfg, selected=lambda state: opposite),
                    1 - s,
                )
                index = cKDTree(np.vstack(list(patches[s].values())))
                owners = np.repeat(
                    list(patches[s]), [len(p) for p in patches[s].values()]
                )
                banks = [detect(fr, pair.cfg, index, owners, vis) for fr in frames]
                self.banks[s, f] = banks
                for bank in banks:
                    audits[bank["key"]] = dict(
                        sha256=feature_digest(bank),
                        ids=bank["ids"].tolist(),
                        moving_ids=bank["ids"][bank["moving"]].tolist(),
                    )
        assert opened == allowed
        return dict(
            **result,
            native_reads=sorted(opened),
            features=audits,
            four_view_controls={j: self.controls_for([j]) for j in patches[0]},
        )

    def compare(self, pair, patches, tables, members, keep):
        actions = [t[j] for t in tables for j in members] + [IDENTITY]
        controls = self.controls_for(members)
        fits = []
        for f in (0, 1):
            left, right = [scoped(self.banks[s, f], members) for s in (0, 1)]
            row = tracks(left, right, "motion")
            fits.append(dict(fold=f, **row, cells=score_tracks(row, members, actions)))
        direct = [
            j
            for i, j in enumerate(members)
            if all(
                c["located"] and passes(c["scores"][i])
                for r in fits
                for c in r["cells"]
            )
        ]
        eligible = (
            direct
            if all(c["identity_ok"] for r in controls for c in r["cells"])
            and all(self.single[j]["passed"] for j in members)
            else []
        )
        return dict(
            controls=controls, folds=fits, direct=direct, eligible=eligible, winner=None
        )
