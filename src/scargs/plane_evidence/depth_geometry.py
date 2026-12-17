"""Extract native depth controls, motion support, and surface relief."""

import base64
import hashlib
import json
import zlib
from itertools import combinations
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from scargs.automatic_motion import Visibility, _transform, moving_evidence

from .local_features import evaluate
from .view_controls import IDENTITY, KnownMotion, ObservedPivot, passes


def native_pixels(frame, cfg, bounds):
    with Image.open(frame.depth_path) as im:
        depth = np.asarray(im)
    height, width = depth.shape
    v, u = np.nonzero(depth)
    z = depth[v, u].astype(float) * cfg.depth_scale
    keep = (z > cfg.near) & (z < cfg.far)
    v, u, z = v[keep], u[keep], z[keep]
    k = frame.K.astype(float).copy()
    k[0] *= width / frame.width
    k[1] *= height / frame.height
    camera = np.column_stack(
        ((u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z)
    )
    world = camera @ frame.cv_c2w[:3, :3].T + frame.cv_c2w[:3, 3]
    keep = ((world >= bounds[0]) & (world <= bounds[1])).all(axis=1)
    return world[keep], (v[keep] * width + u[keep]).astype(np.int64)


def pixel_cloud(frames, labels, patches, members, cfg, queries):
    valid_queries = [q for q in queries if len(q)]
    if valid_queries:
        lo = np.min([q.min(axis=0) for q in valid_queries], axis=0) - 0.020000001
        hi = np.max([q.max(axis=0) for q in valid_queries], axis=0) + 0.020000001
    else:
        lo, hi = np.zeros(3), np.zeros(3)
    trees = {j: cKDTree(patches[j]) for j in members}
    points, witnesses, owned = [], [], []
    for index, (frame, (_, indices)) in enumerate(zip(frames, labels, strict=True)):
        xyz, pixels = native_pixels(frame, cfg, (lo, hi))
        mask = np.zeros(len(xyz), dtype=bool)
        for j in members:
            if len(indices[j]):
                mask |= np.isfinite(trees[j].query(xyz, distance_upper_bound=0.04)[0])
        points.append(xyz)
        witnesses.append((index << 32) + pixels)
        owned.append(mask)
    xyz = np.concatenate(points) if points else np.empty((0, 3))
    ids = np.concatenate(witnesses) if witnesses else np.empty(0, dtype=np.int64)
    mask = np.concatenate(owned) if owned else np.empty(0, dtype=bool)
    return {"owned": (cKDTree(xyz[mask]), ids[mask]), "any": (cKDTree(xyz), ids)}


def nearest(tree, query):
    distances, indices = tree.query(
        query, distance_upper_bound=np.nextafter(0.02, np.inf)
    )
    known = distances <= 0.02
    endpoints = np.zeros_like(query)
    endpoints[known] = tree.data[indices[known]]
    return known, endpoints, indices, distances


def arm_score(predictions, endpoints, mask, members):
    costs = np.minimum(0.075, np.linalg.norm(predictions - endpoints, axis=2))
    result = []
    for i in range(len(members)):
        k = i + len(members)
        rivals = [r for r in range(len(costs)) if r not in (i, k)]
        med = float(np.median(np.where(mask, costs[k], 0.075)))
        gains, ceilings = [], []
        for r in rivals:
            gains.append(float(np.where(mask, costs[r] - costs[k], -0.075).mean()))
            separation = np.minimum(
                0.075, np.linalg.norm(predictions[r] - predictions[k], axis=1)
            )
            ceilings.append(float(np.where(mask, separation, -0.075).mean()))
        assert np.all(np.asarray(gains) <= np.asarray(ceilings) + 1e-10)
        result.append(
            dict(rivals=rivals, gain_m=gains, ceiling_m=ceilings, median_m=med)
        )
    return result


def packed_witness(ids, indices, known):
    result = np.full(len(indices), -1, dtype="<i8")
    result[known] = ids[indices[known]]
    return base64.b64encode(zlib.compress(result.tobytes(), level=3)).decode("ascii")


class NativeCoverage(KnownMotion):
    def __init__(self, refs):
        self.refs = refs

    def prepare(self, pair, patches, keep):
        assert pair.cfg.depth_kind == "axial" or pair.cfg.depth_kind == "z"
        counts = self.collect(pair, patches, keep)
        self.frames = {
            (s, f): [
                v
                for i, v in enumerate(pair.selected("train", s))
                if v.key in keep and i % 2 == f
            ]
            for s, f in self.pixels
        }
        self.identity = {}
        controls = []
        for s, f in self.pixels:
            for j in patches[s]:
                x = self.sources[s, 1 - f, j][:, :3]
                tree, _ = pixel_cloud(
                    self.frames[s, f], self.pixels[s, f], patches[s], [j], pair.cfg, [x]
                )["owned"]
                known, _, _, dist = nearest(tree, x)
                median = float(np.median(np.minimum(0.075, dist))) if len(x) else None
                views = [self.counts[s, k, j] for k in (1 - f, f)]
                self.identity[s, 1 - f, j] = bool(
                    min(views) >= 2 and median is not None and median <= 0.02
                )
                controls.append(
                    dict(
                        state=s,
                        fold=1 - f,
                        member=j,
                        count=len(x),
                        known=int(known.sum()),
                        median_m=median,
                        views=views,
                        passed=self.identity[s, 1 - f, j],
                    )
                )
        return dict(
            frame_counts=counts,
            controls=controls,
            camera_keys={
                f"{s}/{f}": [v.key for v in fs] for (s, f), fs in self.frames.items()
            },
        )

    def compare(self, pair, patches, tables, members, keep):
        union = self.unions(members)
        groups = {
            k: next(g for g in ref["groups"] if g["members"] == members)
            for k, ref in self.refs.items()
        }
        actions = [tab[j] for tab in tables for j in members] + [IDENTITY]
        cells = []
        for s, f in union:
            records = []
            for method, group in groups.items():
                fit = group["fits"][1 - f]
                poses = (
                    [fit["proposals"][i]["pose"] for i in fit["retained"]]
                    if method == "offset"
                    else [m["pose"] for m in fit["models"]]
                )
                for c in group["cells"]:
                    if (c["state"], c["fold"]) != (s, f):
                        continue
                    j = c["member"]
                    x = self.sources[s, f, j][:, :3]
                    for h, (pose, obs) in enumerate(
                        zip(poses, c["measured"], strict=True)
                    ):
                        records.append((method, c, obs, h, _transform(x, pose, s)))
            if not records:
                continue
            clouds = pixel_cloud(
                self.frames[1 - s, f],
                self.pixels[1 - s, f],
                patches[1 - s],
                members,
                pair.cfg,
                [r[-1] for r in records],
            )
            trees = {"coarse": (cKDTree(union[1 - s, f][:, :3]), None), **clouds}
            for method, c, obs, h, query in records:
                j = c["member"]
                x = self.sources[s, f, j][:, :3]
                assert len(x) == c["voxels"] and len(x) > 0
                predictions = np.array([_transform(x, a, s) for a in actions])
                arms = {}
                for arm, (tree, ids) in trees.items():
                    mask, endpoint, indices, _ = nearest(tree, query)
                    scores = arm_score(predictions, endpoint, mask, members)
                    row = dict(covered=int(mask.sum()), scores=scores)
                    if arm == "coarse":
                        assert row["covered"] == obs["covered"]
                        np.testing.assert_allclose(
                            [[min(v["gain_m"]), v["median_m"]] for v in scores],
                            obs["scores"],
                            atol=1e-9,
                        )
                    if arm == "owned":
                        row["pixel_i64le_zlib"] = packed_witness(ids, indices, mask)
                    arms[arm] = row
                assert arms["any"]["covered"] >= arms["owned"]["covered"]
                direct = c["direct"] if method == "offset" else obs["direct"]
                control = all(self.identity[a, b, j] for a, b in union)
                passed = [
                    members[i]
                    for i, v in enumerate(arms["owned"]["scores"])
                    if c["eligible"]
                    and control
                    and direct
                    and direct[i][0] > 0.02
                    and direct[i][1] <= 0.02
                    and min(v["gain_m"]) > 0.02
                    and v["median_m"] <= 0.02
                ]
                cells.append(
                    dict(
                        method=method,
                        state=s,
                        fold=f,
                        member=j,
                        model=h,
                        source=len(x),
                        arms=arms,
                        passes=passed,
                    )
                )
        winners = {}
        for method, group in groups.items():
            rows = [c for c in cells if c["method"] == method]
            complete = len(
                {(c["state"], c["fold"], c["member"]) for c in rows}
            ) == 4 * len(members)
            choices = [
                j for j in members if complete and all(j in c["passes"] for c in rows)
            ]
            assert len(choices) <= 1
            winners[method] = next(iter(choices), None)
        return dict(cells=cells, winners=winners)


def vote_counts(points, same, opposite):
    counts = np.empty((len(points), 3), dtype=np.int32)
    for start in range(0, len(points), 65536):
        rows = slice(start, start + 65536)
        _, counts[rows, 0] = same.evidence(points[rows])
        counts[rows, 1], counts[rows, 2] = opposite.evidence(points[rows])
    return counts


def masks_from_votes(votes, owned, outside_other):
    same, free, surface = votes.T
    moving = (same >= 2) & moving_evidence(free, surface)
    return moving & (owned | outside_other)


def supported_clouds(clouds, vis, other_patches):
    all_tree, ids = clouds["any"]
    xyz = all_tree.data
    owned = np.isin(ids, clouds["owned"][1], assume_unique=True)
    votes = vote_counts(xyz, *vis)
    outside = np.ones(len(xyz), dtype=bool)
    if other_patches:
        others = cKDTree(np.vstack(other_patches))
        outside = ~np.isfinite(others.query(xyz, distance_upper_bound=0.04)[0])
    supported = masks_from_votes(votes, owned, outside)
    masks = {"extended": owned | supported, "supported": supported}
    for name, mask in masks.items():
        clouds[name] = (cKDTree(xyz[mask]), ids[mask])
    audit = dict(
        pixels=len(ids),
        owned=int(owned.sum()),
        supported=int(supported.sum()),
        additions=int((supported & ~owned).sum()),
        votes_sha256=hashlib.sha256(
            votes.astype("<i4", copy=False).tobytes()
        ).hexdigest(),
        ids_sha256=hashlib.sha256(ids.astype("<i8", copy=False).tobytes()).hexdigest(),
    )
    return clouds, audit


def outputs_for_cell(ref, native_cell):
    s, f, j, h = (native_cell[k] for k in ("state", "fold", "member", "model"))
    fit = ref["fits"][1 - f]
    cell = next(
        c for c in ref["cells"] if (c["state"], c["fold"], c["member"]) == (s, f, j)
    )
    if native_cell["method"] == "offset":
        pose = fit["proposals"][fit["retained"][h]]["pose"]
        direct = cell["direct"]
    else:
        pose = fit["models"][h]["pose"]
        direct = cell["measured"][h]["direct"]
    return pose, direct, cell["eligible"]


class MotionSupport(KnownMotion):
    def __init__(self, native, refs):
        self.native = native
        self.refs = refs

    def clouds(self, s, f, members, queries, patches, cfg):
        clouds = pixel_cloud(
            self.frames[s, f], self.pixels[s, f], patches[s], members, cfg, queries
        )
        others = [patch for j, patch in patches[s].items() if j not in members]
        return supported_clouds(
            clouds, (self.visibility[s, f], self.visibility[1 - s, f]), others
        )

    def prepare(self, pair, patches, keep):
        counts = self.collect(pair, patches, keep)
        assert json.loads(json.dumps(counts)) == self.native["frame_counts"]
        self.frames = {}
        self.visibility = {}
        for s, f in self.pixels:
            frames = [
                v
                for i, v in enumerate(pair.selected("train", s))
                if i % 2 == f and v.key in keep
            ]
            assert [v.key for v in frames] == self.native["camera_keys"][f"{s}/{f}"]
            self.frames[s, f] = frames
            same_fold = SimpleNamespace(cfg=pair.cfg, selected=lambda state: frames)
            self.visibility[s, f] = Visibility(same_fold, s)
        self.controls = {}
        controls = []
        for ref in self.native["controls"]:
            s, f, j = (ref[k] for k in ("state", "fold", "member"))
            x = self.sources[s, f, j][:, :3]
            clouds, audit = self.clouds(s, 1 - f, [j], [x], patches, pair.cfg)
            views = [self.counts[s, k, j] for k in (f, 1 - f)]
            assert views == ref["views"] and len(x) == ref["count"]
            arms = {}
            for arm in ("owned", "extended"):
                mask, _, _, dist = nearest(clouds[arm][0], x)
                median = float(np.median(np.minimum(dist, 0.075))) if len(x) else None
                arms[arm] = dict(
                    known=int(mask.sum()),
                    median_m=median,
                    passed=bool(
                        min(views) >= 2 and median is not None and median <= 0.02
                    ),
                )
            assert all(arms["owned"][k] == ref[k] for k in arms["owned"])
            self.controls[s, f, j] = all(arm["passed"] for arm in arms.values())
            controls.append(dict(state=s, fold=f, member=j, arms=arms, audit=audit))
        return dict(controls=controls, frame_counts=counts)

    def compare(self, pair, patches, tables, members, keep):
        native = next(g for g in self.native["groups"] if g["members"] == members)
        refs = {
            k: next(g for g in ref["groups"] if g["members"] == members)
            for k, ref in self.refs.items()
        }
        actions = [table[j] for table in tables for j in members] + [IDENTITY]
        cells, audits = [], {}
        for s, f in self.pixels:
            records = []
            for c in native["cells"]:
                if (c["state"], c["fold"]) != (s, f):
                    continue
                pose, direct, eligible = outputs_for_cell(refs[c["method"]], c)
                x = self.sources[s, f, c["member"]][:, :3]
                records.append((c, x, _transform(x, pose, s), direct, eligible))
            if not records:
                continue
            clouds, audit = self.clouds(
                1 - s, f, members, [r[2] for r in records], patches, pair.cfg
            )
            audits[f"{s}/{f}"] = audit
            for ref, x, query, direct, eligible in records:
                predictions = np.asarray([_transform(x, p, s) for p in actions])
                j = ref["member"]
                arms = {}
                for arm in ("owned", "any", "supported", "extended"):
                    tree, ids = clouds[arm]
                    mask, points, indices, _ = nearest(tree, query)
                    scores = arm_score(predictions, points, mask, members)
                    arms[arm] = dict(covered=int(mask.sum()), scores=scores)
                    if arm in ("owned", "any"):
                        assert all(
                            value == ref["arms"][arm][key]
                            for key, value in arms[arm].items()
                        )
                    if arm == "extended":
                        owned_ids = clouds["owned"][1]
                        old_mask = nearest(clouds["owned"][0], query)[0]
                        assert np.all(mask[old_mask])
                        selected_new = ~np.isin(ids[indices[mask]], owned_ids)
                        arms[arm].update(
                            newly_covered=int((mask & ~old_mask).sum()),
                            replaced=int((old_mask[mask] & selected_new).sum()),
                            pixel_i64le_zlib=packed_witness(ids, indices, mask),
                        )
                control = all(self.controls[a, b, j] for a, b in self.pixels)
                qualified = []
                if control and eligible and direct:
                    for i, score in enumerate(arms["extended"]["scores"]):
                        if (
                            min(score["gain_m"]) > 0.02
                            and score["median_m"] <= 0.02
                            and direct[i][0] > 0.02
                            and direct[i][1] <= 0.02
                        ):
                            qualified.append(members[i])
                cells.append(
                    dict(
                        method=ref["method"],
                        state=s,
                        fold=f,
                        member=j,
                        model=ref["model"],
                        source=len(x),
                        arms=arms,
                        passes=qualified,
                    )
                )
        winners = {}
        for method in refs:
            rows = [c for c in cells if c["method"] == method]
            keys = {(c["state"], c["fold"], c["member"]) for c in rows}
            choices = [
                j
                for j in members
                if len(keys) == 4 * len(members) and all(j in c["passes"] for c in rows)
            ]
            assert len(choices) <= 1
            winners[method] = next(iter(choices), None)
        return dict(cells=cells, clouds=audits, winners=winners)


def grid_points(xyz, width):
    cells = np.floor(xyz / width).astype(np.int64)
    error = np.sum((xyz - (cells + 0.5) * width) ** 2, axis=1)
    order = np.lexsort((np.arange(len(xyz)), error, *cells.T[::-1]))
    _, first = np.unique(cells[order], axis=0, return_index=True)
    return xyz[order[first]]


def reverse_normal(descriptors):
    return -descriptors.reshape(-1, 4, 3)[:, :, ::-1].reshape(descriptors.shape)


def local_shape(offsets):
    radii = np.linalg.norm(offsets, axis=1)
    core = offsets[radii <= 0.04]
    if len(core) < 12:
        return None
    centered = core - core.mean(axis=0)
    eigenvalues, axes = np.linalg.eigh(centered.T @ centered / len(core))
    if eigenvalues[1] < 0.008**2:
        return None
    normal = axes[:, 0]
    if normal[np.abs(normal).argmax()] < 0:
        normal = -normal
    heights = offsets @ normal
    shell = np.searchsorted([0.02, 0.04, 0.06, 0.08], radii, side="left")
    values = []
    for layer in range(4):
        ordered = np.sort(heights[shell == layer])
        if len(ordered) < 3:
            return None
        values.append(
            np.interp(
                np.array([0.1, 0.5, 0.9]) * (len(ordered) - 1),
                np.arange(len(ordered)),
                ordered,
            )
        )
    descriptor = np.array(values)
    if max(descriptor[:, 2] - descriptor[:, 0]) < 0.008:
        return None
    return descriptor.ravel()


def witnessed_shape(observations):
    best = None
    for (cam_a, a), (cam_b, b) in combinations(observations, 2):
        for sign, oriented in enumerate((b, reverse_normal(b))):
            error = float(np.linalg.norm(a - oriented) / np.sqrt(12))
            if best is None or error < best[0]:
                best = error, cam_a, cam_b, sign, (a + oriented) / 2
    return best if best is not None and best[0] <= 0.008 else None


def build_bank(centers, labels, frames, cfg, patch_tree, members):
    bounds = patch_tree.data.min(0) - 0.04, patch_tree.data.max(0) + 0.04
    observations = [[] for _ in centers]
    seen = np.zeros(len(centers), int)
    cameras = []
    for camera, frame in enumerate(frames):
        xyz, _ = native_pixels(frame, cfg, bounds)
        xyz = xyz[np.isfinite(patch_tree.query(xyz, distance_upper_bound=0.04)[0])]
        observed = grid_points(xyz, 0.008)
        tree = cKDTree(observed)
        indices = np.flatnonzero(tree.query(centers)[0] <= 0.008)
        seen[indices] += 1
        cameras.append(
            dict(
                key=frame.key, samples=len(xyz), voxels=len(observed), seen=len(indices)
            )
        )
        for i in indices:
            neighbors = tree.query_ball_point(centers[i], 0.08, return_sorted=True)
            descriptor = local_shape(observed[neighbors] - centers[i])
            if descriptor is not None:
                observations[i].append((camera, descriptor))
    counts = {j: [0] * 4 for j in members}
    rows = []
    for i, hits in enumerate(observations):
        owner = int(labels[i])
        c = counts[owner]
        c[0] += 1
        c[1] += int(seen[i] >= 2)
        c[2] += int(len(hits) >= 2)
        best = witnessed_shape(hits)
        if best is not None:
            error, a, b, sign, desc = best
            c[3] += 1
            rows.append(
                dict(
                    center=centers[i].tolist(),
                    owner=owner,
                    cameras=[a, b],
                    error=error,
                    reverse=bool(sign),
                    descriptor=desc.tolist(),
                )
            )
    return dict(counts=counts, cameras=cameras, rows=rows)


def choices(queries, targets, positions):
    selected = np.full(len(queries), -1, int)
    if len(targets) < 2:
        return selected
    reverse = reverse_normal(targets)
    for start in range(0, len(queries), 64):
        ids = np.arange(start, min(start + 64, len(queries)))
        costs = np.minimum(
            cdist(queries[ids], targets, "sqeuclidean"),
            cdist(queries[ids], reverse, "sqeuclidean"),
        )
        first = np.argmin(costs, axis=1)
        value = costs[np.arange(len(ids)), first]
        distinct = cdist(positions[first], positions) > 0.02
        second = np.where(distinct, costs, np.inf).min(axis=1)
        ok = np.isfinite(second) & (value < 0.7**2 * second) & (value <= 12 * 0.008**2)
        selected[ids[ok]] = first[ok]
    return selected


def compare_relief_banks(banks, members, actions=None):
    ids, centers, labels, descriptors = [], [], [], []
    for bank in banks:
        indices = np.array(
            [i for i, r in enumerate(bank["rows"]) if r["owner"] in members], int
        )
        rows = [bank["rows"][i] for i in indices]
        ids.append(indices)
        centers.append(np.array([r["center"] for r in rows]).reshape(-1, 3))
        labels.append(np.array([r["owner"] for r in rows], int))
        descriptors.append(np.array([r["descriptor"] for r in rows]).reshape(-1, 12))
    forward = choices(*descriptors, centers[1])
    backward = choices(*descriptors[::-1], centers[0])
    left = np.flatnonzero(forward >= 0)
    right = forward[left]
    keep = backward[right] == left
    if actions:
        keep &= np.linalg.norm(centers[0][left] - centers[1][right], axis=1) > 0.04
    rows = left[keep], right[keep]
    pairs, points, owner = [
        np.stack([x[i] for x, i in zip(arrays, rows, strict=True)], axis=1)
        for arrays in (ids, centers, labels)
    ]
    return dict(pairs=pairs.tolist(), cells=evaluate(points, owner, members, actions))


class RadialRelief(ObservedPivot):
    def controls_for(self, members):
        return [
            compare_relief_banks([self.banks[s, f] for f in (0, 1)], members)
            for s in (0, 1)
        ]

    def prepare(self, pair, patches, keep):
        base = super().prepare(pair, patches, keep)
        assert pair.cfg.depth_kind != "range"
        unions = self.unions(list(patches[0]))
        self.banks = {}
        for s, side in enumerate(patches):
            patch_tree = cKDTree(np.vstack(list(side.values())))
            labels = np.repeat(list(side), [len(p) for p in side.values()])
            for f in (0, 1):
                frames = [
                    fr
                    for i, fr in enumerate(pair.selected("train", s))
                    if i % 2 == f and fr.key in keep
                ]
                centers = grid_points(unions[s, f][:, :3], 0.02)
                owners = labels[patch_tree.query(centers)[1]]
                self.banks[s, f] = build_bank(
                    centers, owners, frames, pair.cfg, patch_tree, side
                )
        self.identity = {j: self.controls_for([j]) for j in patches[0]}
        return dict(
            **base,
            banks={f"{s}/{f}": v for (s, f), v in self.banks.items()},
            shape_controls=self.identity,
        )

    def compare(self, pair, patches, tables, members, keep):
        actions = [t[j] for t in tables for j in members] + [IDENTITY]
        controls = self.controls_for(members)
        folds = [
            compare_relief_banks([self.banks[s, f] for s in (0, 1)], members, actions)
            for f in (0, 1)
        ]
        direct = [
            j
            for i, j in enumerate(members)
            if all(
                c["span"] and passes(c["scores"][i]) for r in folds for c in r["cells"]
            )
        ]
        identities = controls + [r for j in members for r in self.identity[j]]
        reliable = all(self.single[j]["passed"] for j in members) and all(
            c["identity_ok"] for r in identities for c in r["cells"]
        )
        return dict(
            controls=controls,
            folds=folds,
            direct=direct,
            eligible=direct if reliable else [],
            winner=None,
        )
