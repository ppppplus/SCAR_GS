"""Corroborate feature tracks and depth lines, then combine rigid-motion evidence."""

import hashlib
import json
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist

from scargs.automatic_motion import Visibility, _transform, moving_evidence
from scargs.region_competition import DEPTH_SUPPORT_RADIUS, FIT_TOLERANCE, RESIDUAL_CAP

from .depth_geometry import MotionSupport, arm_score, nearest, packed_witness
from .local_features import (
    GuidedFaces,
    estimate,
    evaluate,
    face_geometry,
    feature_digest,
    read_view,
    reciprocal,
)
from .view_controls import IDENTITY, ObservedPivot, conservative_scores, passes


def detect(frame, cfg, patches, opposite):
    assert cfg.depth_kind == "z"
    gray = cv2.cvtColor(cv2.imread(str(frame.rgb_path)), cv2.COLOR_BGR2GRAY)
    points, desc = cv2.SIFT_create(
        nfeatures=6000, contrastThreshold=0.015
    ).detectAndCompute(gray, None)
    depth = (
        cv2.imread(str(frame.depth_path), cv2.IMREAD_UNCHANGED).astype(float)
        * cfg.depth_scale
    )
    h, w = gray.shape
    assert (h, w) == depth.shape
    uv = np.array([p.pt for p in points]).reshape((-1, 2))
    if desc is None:
        desc = np.empty((0, 128), np.float32)
    ij = np.rint(uv).astype(int).clip([0, 0], [w - 1, h - 1])
    z = depth[ij[:, 1], ij[:, 0]]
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
    valid = np.isfinite(xyz).all(1) & (z > cfg.near) & (z < cfg.far)
    ids = np.flatnonzero(valid)
    tree, owners = patches
    dist, idx = tree.query(xyz[ids])
    used = ids[dist < 0.04]
    free, surface = opposite.evidence(xyz[used])
    return dict(
        key=frame.key,
        xyz=xyz[used],
        desc=desc[used],
        owner=owners[idx[dist < 0.04]],
        ids=used,
        free=free,
        surface=surface,
        moving=moving_evidence(free, surface, minimum=1),
    )


def subset(row, mask):
    return {k: v[mask] if isinstance(v, np.ndarray) else v for k, v in row.items()}


def repeats(left, right):
    distances = cdist(left["desc"], right["desc"], "sqeuclidean")
    return [
        (i, j)
        for i, j, _ in reciprocal(distances)
        if left["owner"][i] == right["owner"][j]
        and np.linalg.norm(left["xyz"][i] - right["xyz"][j]) <= 0.02
    ]


def active_pair(row, lookup):
    a, b = (
        lookup[key]["moving"][i]
        for key, i in zip(row["views"], row["indices"], strict=True)
    )
    return bool((a or b) and np.linalg.norm(np.subtract(*row["xyz"])) > 0.04)


class RepeatedEndpoints(GuidedFaces):
    def __init__(self, guided, native):
        self.guided = guided
        self.native = native

    def prepare(self, pair, patches, keep):
        base = ObservedPivot.prepare(self, pair, patches, keep)
        training = [pair.selected("train", s) for s in (0, 1)]
        allowed = {
            str(p.resolve())
            for side in training
            for fr in side
            if fr.key in keep
            for p in (fr.rgb_path, fr.depth_path)
        }
        opened = set()
        read = cv2.imread

        def audited(path, *args):
            resolved = str(Path(path).resolve())
            assert resolved in allowed
            opened.add(resolved)
            return read(path, *args)

        audits = {}
        self.banks = {}
        self.lookup = {}
        with patch.object(cv2, "imread", audited):
            for s, side in enumerate(patches):
                owners = np.repeat(list(side), [len(v) for v in side.values()])
                index = cKDTree(np.vstack(list(side.values()))), owners
                for f in (0, 1):
                    other = [
                        v
                        for i, v in enumerate(training[1 - s])
                        if v.key in keep and i % 2 == f
                    ]
                    vis = Visibility(
                        SimpleNamespace(selected=lambda state: other, cfg=pair.cfg),
                        1 - s,
                    )
                    raw = [
                        detect(v, pair.cfg, index, vis)
                        for i, v in enumerate(training[s])
                        if v.key in keep and i % 2 == f
                    ]
                    proofs = [{} for row in raw]
                    for u, v in combinations(range(len(raw)), 2):
                        for i, j in repeats(raw[u], raw[v]):
                            proofs[u].setdefault(
                                i, [raw[v]["key"], int(raw[v]["ids"][j])]
                            )
                            proofs[v].setdefault(
                                j, [raw[u]["key"], int(raw[u]["ids"][i])]
                            )
                    retained = []
                    for row, proof in zip(raw, proofs, strict=True):
                        old = subset(row, row["moving"])
                        assert (
                            dict(count=len(old["ids"]), sha256=feature_digest(old))
                            == self.guided["native"][row["key"]]
                        )
                        ok = row["moving"].copy()
                        ok[list(proof)] = True
                        bank = subset(row, ok)
                        retained.append(bank)
                        self.lookup[row["key"]] = bank
                        audits[row["key"]] = dict(
                            raw=feature_digest(row),
                            kept=feature_digest(bank),
                            ids=bank["ids"].tolist(),
                            original=old["ids"].tolist(),
                            references={
                                int(row["ids"][i]): v for i, v in proof.items()
                            },
                        )
                    self.banks[s, f] = retained
        assert sorted(opened) == sorted(allowed) == self.guided["native_reads"]
        return dict(**base, features=audits, native_reads=sorted(opened))

    def fit(self, union, members, fold):
        result = super().fit(union, members, fold)
        if not result["banks"]:
            return result
        planes = [
            (None, None, np.asarray(p["center"]), np.asarray(p["normal"]))
            for p in result["faces"]
        ]
        result["models"] = []
        result["before_filter"] = {k: len(rows) for k, rows in result["banks"].items()}
        for k, rows in result["banks"].items():
            selected = [r for r in rows if active_pair(r, self.lookup)]
            result["banks"][k] = selected
            sign = int(k)
            if sign:
                models = estimate(selected, face_geometry(planes, sign))
                result["models"].extend(dict(sign=sign, **model) for model in models)
        best = max((m["support"] for m in result["models"]), default=0)
        result["models"] = [m for m in result["models"] if m["support"] == best]
        return result

    def compare(self, pair, patches, tables, members, keep):
        result = super().compare(pair, patches, tables, members, keep)
        result["coarse_winner"] = result.pop("winner")
        eligible = [
            j
            for i, j in enumerate(members)
            if all(
                c["eligible"]
                and c["measured"]
                and all(v["direct"] and passes(v["direct"][i]) for v in c["measured"])
                for c in result["cells"]
            )
        ]
        result.update(direct_winners=eligible, native_cells=[], winner=None)
        if not eligible:
            return result
        extension = MotionSupport(self.native, {})
        result["native_controls"] = extension.prepare(pair, patches, keep)["controls"]
        actions = [tab[j] for tab in tables for j in members] + [IDENTITY]
        winners = set(eligible)
        for s, f in self.pixels:
            models = result["fits"][1 - f]["models"]
            queries = [
                (j, h, _transform(self.sources[s, f, j][:, :3], m["pose"], s))
                for j in members
                for h, m in enumerate(models)
            ]
            clouds, _ = extension.clouds(
                1 - s, f, members, [q for _, _, q in queries], patches, pair.cfg
            )
            tree, ids = clouds["extended"]
            for j, h, q in queries:
                x = self.sources[s, f, j][:, :3]
                known, pts, index, _ = nearest(tree, q)
                scores = arm_score(
                    np.asarray([_transform(x, p, s) for p in actions]),
                    pts,
                    known,
                    members,
                )
                result["native_cells"].append(
                    dict(
                        state=s,
                        fold=f,
                        member=j,
                        h=h,
                        scores=scores,
                        covered=int(known.sum()),
                        pixel_i64le_zlib=packed_witness(ids, index, known),
                    )
                )
                for i, m in enumerate(members):
                    if not all(
                        extension.controls[a, b, j] for a, b in self.pixels
                    ) or not passes([min(scores[i]["gain_m"]), scores[i]["median_m"]]):
                        winners.discard(m)
        assert len(winners) <= 1
        result["winner"] = next(iter(winners), None)
        return result


def labeled(method, records):
    return [
        dict(method=method, index=i, xyz=r["xyz"], owners=r["owners"])
        for i, r in enumerate(records)
    ]


def unpack(nodes):
    points = np.array([n["xyz"] for n in nodes], dtype=float).reshape(-1, 2, 3)
    owners = np.array([n["owners"] for n in nodes], dtype=int).reshape(-1, 2)
    return points, owners, np.rint(points / 0.008).astype(np.int64)


def match_graph_identity(nodes):
    points, _, voxels = unpack(nodes)
    graph = nx.Graph()
    left = set()
    for i in np.flatnonzero(
        np.linalg.norm(points[:, 0] - points[:, 1], axis=1) <= 0.02
    ):
        a, b = (tuple([s, *voxels[i, s]]) for s in (0, 1))
        graph.add_edge(a, b)
        left.add(a)
    pairs = nx.bipartite.maximum_matching(graph, top_nodes=left)
    return dict(nodes=nodes, distinct_identity=len(pairs) // 2)


def analyze(nodes, members, actions):
    points, owners, voxels = unpack(nodes)
    distances = [cdist(points[:, s], points[:, s]) for s in (0, 1)]
    adjacency = np.abs(distances[0] - distances[1]) <= 0.04 + 1e-9
    for s in (0, 1):
        adjacency &= np.any(voxels[:, None, s] != voxels[None, :, s], axis=2)
    long_pair = (distances[0] >= 0.08) & (distances[1] >= 0.08)
    graph = nx.from_numpy_array(adjacency)
    cell_keys = list(product((0, 1), members))
    max_cells = np.zeros(len(cell_keys), int)
    ceiling = np.full(len(members), -np.inf)
    eligible = np.zeros(len(members), int)
    residuals = [
        np.stack(
            [
                np.minimum(
                    0.075,
                    np.linalg.norm(
                        _transform(points[:, s], a, s) - points[:, 1 - s], axis=1
                    ),
                )
                for a in actions
            ]
        )
        for s in (0, 1)
    ]
    rivals = [
        [idx for idx in range(len(actions)) if idx not in (i, len(members) + i)]
        for i in range(len(members))
    ]
    largest = []
    total = eight = spanning = both = complete = 0
    for clique in nx.find_cliques(graph):
        group = np.array(sorted(clique))
        if len(group) > len(largest) or (
            len(group) == len(largest) and group.tolist() < largest
        ):
            largest = group.tolist()
        total += 1
        eight += int(len(group) >= 8)
        cells = [group[owners[group, s] == j] for s, j in cell_keys]
        max_cells = np.maximum(max_cells, [len(c) for c in cells])
        if any(len(c) == 0 for c in cells):
            continue
        complete += 1
        span = all(long_pair[np.ix_(c, c)].any() for c in cells)
        spanning += int(span)
        both += int(span and len(group) >= 8)
        for i, other in enumerate(rivals):
            gain = np.inf
            median = 0.0
            for (s, _), c in zip(cell_keys, cells, strict=True):
                own = residuals[s][i + len(members), c]
                delta = residuals[s][np.ix_(other, c)] - own
                gain = min(gain, delta.max(axis=1).min())
                median = max(median, own.min())
            ceiling[i] = max(ceiling[i], gain)
            eligible[i] += int(gain > 0.02 and median <= 0.02)
    return dict(
        nodes=nodes,
        edges=graph.number_of_edges(),
        maximal=total,
        largest=largest,
        max_cells=max_cells.tolist(),
        eight=eight,
        complete=complete,
        spanning=spanning,
        eight_spanning=both,
        possible=eligible.tolist(),
        gain_upper_m=[None if v == -np.inf else float(v) for v in ceiling],
    )


class RigidGraph(ObservedPivot):
    def __init__(self, refs):
        self.refs = refs

    def patches_from_record(self, row, clouds):
        if not row["pairs"]:
            return []
        indices = np.asarray(row["pairs"], int)
        positions, owners = [], []
        for side, ((s, f), bank) in enumerate(
            zip(row["sides"], row["banks"], strict=True)
        ):
            point_ids = np.asarray(bank["indices"])[indices[:, side]]
            xyz = clouds[s, f][point_ids, :3]
            positions.append(xyz)
            tree, labels = self.ownership[s]
            owners.append(labels[tree.query(xyz)[1]])
        xyz = np.stack(positions, axis=1).tolist()
        owner_ids = np.stack(owners, axis=1).tolist()
        return [
            dict(method="patch", index=i, xyz=x, owners=y)
            for i, (x, y) in enumerate(zip(xyz, owner_ids, strict=True))
        ]

    def prepare(self, pair, patches, keep):
        base = super().prepare(pair, patches, keep)
        self.ownership = [
            (
                cKDTree(np.vstack(list(p.values()))),
                np.repeat(list(p), [len(x) for x in p.values()]),
            )
            for p in patches
        ]
        controls = {}
        for j in patches[0]:
            clouds = self.unions([j])
            rows = []
            for s in (0, 1):
                akaze = self.refs["akaze"]["four_view_controls"][str(j)][s]
                patch = self.refs["patch"]["patch_controls"][str(j)][s]
                assert akaze["state"] == s and patch["sides"] == [[s, 0], [s, 1]]
                rows.append(
                    match_graph_identity(
                        labeled("akaze", akaze["tracks"])
                        + self.patches_from_record(patch, clouds)
                    )
                )
            controls[j] = rows
        return dict(**base, identity=controls)

    def compare(self, pair, patches, tables, members, keep):
        groups = {
            k: next(g for g in ref["groups"] if g["members"] == members)
            for k, ref in self.refs.items()
        }
        clouds = self.unions(members)
        controls, folds = [], []
        actions = [t[j] for t in tables for j in members] + [IDENTITY]
        for s in (0, 1):
            a = groups["akaze"]["controls"][s]
            b = groups["patch"]["controls"][s]
            assert a["state"] == s and b["sides"] == [[s, 0], [s, 1]]
            controls.append(
                match_graph_identity(
                    labeled("akaze", a["tracks"]) + self.patches_from_record(b, clouds)
                )
            )
        for f in (0, 1):
            a = groups["akaze"]["folds"][f]
            b = groups["patch"]["folds"][f]
            assert a["fold"] == f and b["sides"] == [[0, f], [1, f]]
            nodes = labeled("sift", groups["sift"]["fits"][f]["banks"].get("0", []))
            nodes.extend(labeled("akaze", a["tracks"]))
            nodes.extend(self.patches_from_record(b, clouds))
            folds.append(analyze(nodes, members, actions))
        return dict(folds=folds, controls=controls, winner=None)


def fit_runs(points, valid):
    adjacent = (
        valid[:-1]
        & valid[1:]
        & (np.linalg.norm(np.diff(points, axis=0), axis=1) <= 0.04)
    )
    starts = np.flatnonzero(valid & np.r_[True, ~adjacent])
    stops = np.flatnonzero(valid & np.r_[~adjacent, True]) + 1
    for start, stop in zip(starts, stops, strict=True):
        if stop - start < 12:
            continue
        run = points[start:stop]
        centered = run - run.mean(0)
        direction = np.linalg.svd(centered, full_matrices=False)[2][0]
        along = centered @ direction
        if np.ptp(along) < 0.08:
            continue
        off = centered - along[:, None] * direction
        if np.quantile(np.linalg.norm(off, axis=1), 0.9) <= 0.008:
            yield np.column_stack((run, np.broadcast_to(direction, run.shape)))


def image_runs(frame, cfg, detector, reads):
    assert frame.split == "train"
    gray = cv2.imread(str(frame.rgb_path), cv2.IMREAD_GRAYSCALE)
    depth = cv2.imread(str(frame.depth_path), cv2.IMREAD_UNCHANGED)
    reads.update((str(frame.rgb_path.resolve()), str(frame.depth_path.resolve())))
    if gray.shape != depth.shape:
        raise ValueError("RGB and depth resolution mismatch")
    lines = detector.detect(gray)[0]
    h, w = gray.shape
    k = frame.K.copy()
    k[0] *= w / frame.width
    k[1] *= h / frame.height
    pose = frame.cv_c2w
    pieces = []
    for line in [] if lines is None else lines:
        ends = line.reshape(2, 2)
        length = np.linalg.norm(ends[1] - ends[0])
        if length < 11:
            continue
        pixels = np.rint(np.linspace(*ends, int(np.ceil(length)) + 1)).astype(int)
        pixels = np.clip(pixels, [0, 0], [w - 1, h - 1])
        u, v = pixels[np.r_[True, np.any(np.diff(pixels, axis=0) != 0, axis=1)]].T
        z = depth[v, u].astype(float) * cfg.depth_scale
        ray = np.column_stack(
            ((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(len(u)))
        )
        if cfg.depth_kind == "range":
            z /= np.linalg.norm(ray, axis=1)
        xyz = (ray * z[:, None]) @ pose[:3, :3].T + pose[:3, 3]
        valid = np.isfinite(z) & (z > cfg.near) & (z < cfg.far)
        pieces.extend(fit_runs(xyz, valid))
    return pieces


def image_lines(frame, cfg, detector, reads):
    pieces = image_runs(frame, cfg, detector, reads)
    return np.concatenate(pieces) if pieces else np.empty((0, 6))


def target_tree(points):
    positive = points.copy()
    positive[:, 3:] *= DEPTH_SUPPORT_RADIUS
    negative = positive.copy()
    negative[:, 3:] *= -1
    return cKDTree(np.vstack((positive, negative)))


def representative_points(chunks):
    if not chunks:
        return np.empty((0, 6))
    samples = np.concatenate(chunks)
    cells = np.floor(samples[:, :3] / 0.008).astype(int)
    displacement = samples[:, :3] - (cells + 0.5) * 0.008
    order = np.argsort(np.einsum("ij,ij->i", displacement, displacement), kind="stable")
    _, sel = np.unique(cells[order], axis=0, return_index=True)
    return samples[order[sel]]


def score_depth_lines(source, pose, s, trees):
    if not len(source):
        return None
    r = np.asarray(pose["R"])
    direction = source[:, 3:] @ (r.T if s == 0 else r)
    query = np.column_stack(
        (_transform(source[:, :3], pose, s), DEPTH_SUPPORT_RADIUS * direction)
    )
    best = np.full(len(source), RESIDUAL_CAP)
    second = best.copy()
    for tree in trees:
        d = tree.query(query, distance_upper_bound=RESIDUAL_CAP)[0]
        second = np.minimum(second, np.maximum(best, d))
        best = np.minimum(best, d)
    return dict(
        single_mean_m=float(best.mean()),
        single_median_m=float(np.median(best)),
        mean_m=float(second.mean()),
        median_m=float(np.median(second)),
    )


class LineSupport:
    def prepare(self, pair, patches, keep):
        self.sources = {}
        self.targets = {}
        self.controls = []
        reads = set()
        detector = cv2.createLineSegmentDetector()
        footprint = {}
        for s, side in enumerate(patches):
            ids = sorted(side)
            tree = cKDTree(np.concatenate([side[j] for j in ids]))
            labels = np.repeat(ids, [len(side[j]) for j in ids])
            chunks = {(j, f): [] for j in ids for f in (0, 1)}
            for f in (0, 1):
                self.targets[s, f] = []
            for i, frame in enumerate(pair.selected("train", s)):
                if frame.key not in keep:
                    continue
                points = image_lines(frame, pair.cfg, detector, reads)
                self.targets[s, i % 2].append(target_tree(points))
                dist, idx = tree.query(
                    points[:, :3], distance_upper_bound=DEPTH_SUPPORT_RADIUS
                )
                near = np.isfinite(dist)
                owned = points[near]
                members = labels[idx[near]]
                counts = {}
                for j in ids:
                    part = owned[members == j]
                    counts[j] = len(part)
                    if len(part) >= 12:
                        chunks[j, i % 2].append(part)
                footprint[frame.key] = dict(samples=len(points), member_counts=counts)
            for (j, f), views in chunks.items():
                source = representative_points(views)
                self.sources[s, j, f] = source
                self.controls.append(
                    dict(
                        state=s,
                        member=j,
                        fold=f,
                        views=len(views),
                        voxels=len(source),
                        scores=score_depth_lines(
                            source, IDENTITY, s, self.targets[s, 1 - f]
                        ),
                    )
                )
        return dict(
            native_reads=sorted(reads), frame_counts=footprint, controls=self.controls
        )

    def compare(self, pair, patches, tables, members, keep):
        poses = [t[j] for t in tables for j in members] + [IDENTITY]
        cells = []
        eligible = True
        for c in self.controls:
            s, j, f = c["state"], c["member"], c["fold"]
            if j not in members:
                continue
            src = self.sources[s, j, f]
            eligible = bool(
                eligible
                and c["views"] >= 2
                and c["scores"]
                and c["scores"]["median_m"] <= FIT_TOLERANCE
            )
            cells.append(
                dict(
                    state=s,
                    member=j,
                    fold=f,
                    voxels=len(src),
                    scores=[
                        score_depth_lines(src, p, s, self.targets[1 - s, f])
                        for p in poses
                    ],
                )
            )
        tests = {}
        for i, j in enumerate(members):
            k = i + len(members)
            rivals = [r for r in range(len(poses)) if r not in (i, k)]
            gains = [
                min(c["scores"][r]["mean_m"] for r in rivals) - c["scores"][k]["mean_m"]
                for c in cells
                if c["voxels"]
            ]
            medians = [c["scores"][k]["median_m"] for c in cells if c["voxels"]]
            tests[j] = dict(
                min_gain_m=min(gains, default=None),
                max_median_m=max(medians, default=None),
                wins=eligible
                and len(gains) == len(cells)
                and min(gains) > FIT_TOLERANCE
                and max(medians) <= FIT_TOLERANCE,
            )
        winners = [j for j in members if tests[j]["wins"]]
        assert len(winners) <= 1
        return dict(
            cells=cells,
            controls_pass=eligible,
            tests=tests,
            winner=next(iter(winners), None),
        )


def eligible_partners(points, normals, i):
    delta = points[i + 1 :] - points[i]
    lengths = np.linalg.norm(delta, axis=2)
    tangent = np.linalg.norm(np.cross(delta, normals), axis=2)
    good = (
        (lengths >= 0.08).all(1)
        & (tangent >= 0.2 * lengths).all(1)
        & (abs(lengths[:, 0] - lengths[:, 1]) <= 0.04)
    )
    return np.flatnonzero(good) + i + 1


def poses_from_pairs(points, normals, pairs):
    a, b = points[pairs[:, 0]], points[pairs[:, 1]]
    axes = b - a
    axes /= np.linalg.norm(axes, axis=2, keepdims=True)
    perpendicular = normals - axes * (axes * normals).sum(axis=2, keepdims=True)
    perpendicular /= np.linalg.norm(perpendicular, axis=2, keepdims=True)
    basis = np.stack((axes, perpendicular, np.cross(axes, perpendicular)), axis=-1)
    midpoint = (a + b) * 0.5
    for sign in (1, -1):
        rotation = (basis[:, 1] * [1, sign, sign]) @ basis[:, 0].transpose(0, 2, 1)
        translation = midpoint[:, 1] - (rotation @ midpoint[:, 0, :, None])[:, :, 0]
        yield sign, rotation, translation


def unique_inliers(errors, voxels):
    near = np.flatnonzero(errors <= 0.02)
    used = [set(), set()]
    selected = []
    for i in near[np.argsort(errors[near], kind="stable")]:
        u, v = voxels[i]
        if u not in used[0] and v not in used[1]:
            selected.append(int(i))
            used[0].add(u)
            used[1].add(v)
    return sorted(selected)


def quality(points, owners, members, ids):
    n = len(ids)
    if n < 8:
        return None
    spans = 0
    smallest = n
    sample = points[ids]
    labels = owners[ids]
    for side, member in product((0, 1), members):
        local = sample[labels[:, side] == member]
        smallest = min(smallest, len(local))
        if len(local) < 2:
            continue
        # A single anchor often certifies a span. The full pairwise test resolves the remaining cases.
        far = np.linalg.norm(local[1:] - local[0], axis=2)
        if (far >= 0.08).all(1).any() or np.any(
            (pdist(local[:, 0]) >= 0.08) & (pdist(local[:, 1]) >= 0.08)
        ):
            spans += 1
    return (spans, smallest, n)


def voxel(x):
    return tuple(np.rint(x / 0.008).astype(int))


def choose_pair(records):
    ordered = sorted(records, key=lambda k: (records[k]["ratio"], k))
    best = None
    for i, key in enumerate(ordered):
        b = records[key]
        if best and b["ratio"] > best[0]:
            break
        for other in ordered[:i]:
            a = records[other]
            if any(x == y for x, y in zip(a["views"], b["views"], strict=True)):
                continue
            distances = np.linalg.norm(np.subtract(a["xyz"], b["xyz"]), axis=1)
            if min(distances) >= 0.08 and abs(distances[0] - distances[1]) <= 0.04:
                rank = (b["ratio"], a["ratio"], *sorted((key, other)))
                if best is None or rank < best:
                    best = rank
                # Equal-ratio alternatives can still win the voxel tie break.
                if a["ratio"] > best[1]:
                    break
    return [records[k] for k in best[2:]] if best else []


def add_matches(records, a, b, distances, motion):
    if min(distances.shape) < 2:
        return
    for i, j, ratio in reciprocal(distances):
        x, y = a["xyz"][i], b["xyz"][j]
        if motion and (
            not (a["moving"][i] or b["moving"][j]) or np.linalg.norm(x - y) <= 0.04
        ):
            continue
        key = (voxel(x), voxel(y))
        if key not in records or ratio < records[key]["ratio"]:
            records[key] = dict(
                views=[a["key"], b["key"]],
                ids=[int(a["ids"][i]), int(b["ids"][j])],
                owners=[int(a["owner"][i]), int(b["owner"][j])],
                xyz=[x.tolist(), y.tolist()],
                ratio=float(ratio),
            )


def locate(frames, members, motion):
    banks = [[subset(v, np.isin(v["owner"], members)) for v in side] for side in frames]
    seeds = {}
    for a, b in product(*banks):
        add_matches(seeds, a, b, cdist(a["desc"], b["desc"], "sqeuclidean"), motion)
    anchors = choose_pair(seeds)
    coverage = {(s, j): [set(), set(), set()] for s, j in product((0, 1), members)}
    allowed = [[], []]
    for s, views in enumerate(banks):
        used_views = {r["views"][s] for r in anchors}
        used_bins = {voxel(np.asarray(r["xyz"][s])) for r in anchors}
        for view in views:
            bins = [voxel(x) for x in view["xyz"]]
            for j, k in zip(view["owner"], bins, strict=True):
                coverage[s, j][0].add(k)
            if len(anchors) != 2 or view["key"] in used_views:
                continue
            v = subset(view, np.array([k not in used_bins for k in bins], bool))
            for j, x in zip(v["owner"], v["xyz"], strict=True):
                coverage[s, j][1].add(voxel(x))
            distances = cdist(v["xyz"], [r["xyz"][s] for r in anchors])
            allowed[s].append((v, distances))
    found = {}
    for (a, ra), (b, rb) in product(*allowed):
        mask = cdist(ra, rb, "chebyshev") <= 0.04
        for s, (view, hit) in enumerate(((a, mask.any(1)), (b, mask.any(0)))):
            for j, x in zip(view["owner"][hit], view["xyz"][hit], strict=True):
                coverage[s, j][2].add(voxel(x))
        distance = cdist(a["desc"], b["desc"], "sqeuclidean")
        add_matches(found, a, b, np.where(mask, distance, np.inf), motion)
    used = [set(), set()]
    tracks = []
    for key in sorted(found, key=lambda k: (found[k]["ratio"], k)):
        if key[0] not in used[0] and key[1] not in used[1]:
            tracks.append(found[key])
            used[0].add(key[0])
            used[1].add(key[1])
    counts = [
        dict(side=s, member=j, counts=[len(v) for v in sets])
        for (s, j), sets in coverage.items()
    ]
    return dict(
        seed_count=len(seeds),
        anchors=anchors,
        coverage=counts,
        joint_pairs=len(found),
        tracks=tracks,
    )


def evaluate_anchor_matches(row, members, actions=None):
    cells = []
    for s, j in product((0, 1), members):
        pairs = np.array(
            [t["xyz"] for t in row["tracks"] if t["owners"][s] == j]
        ).reshape(-1, 2, 3)
        x, y = pairs[:, s], pairs[:, 1 - s]
        span = any(
            np.any(
                (np.linalg.norm(x[i + 1 :] - p, axis=1) >= 0.08)
                & (np.linalg.norm(y[i + 1 :] - y[i], axis=1) >= 0.08)
            )
            for i, p in enumerate(x)
        )
        median = float(np.median(np.linalg.norm(x - y, axis=1))) if len(x) else None
        scores = (
            conservative_scores(
                np.array([_transform(x, a, s) for a in actions]), y, True, len(members)
            )
            if actions and len(x)
            else []
        )
        cells.append(
            dict(
                side=s,
                member=j,
                count=len(x),
                span=span,
                median_identity_m=median,
                identity_ok=bool(span and median <= 0.02),
                scores=scores,
            )
        )
    return dict(**row, cells=cells)


class AnchorDistance(RepeatedEndpoints):
    def controls_for(self, members):
        return [
            evaluate_anchor_matches(
                locate([self.banks[s, f] for f in (0, 1)], members, False), members
            )
            for s in (0, 1)
        ]

    def prepare(self, pair, patches, keep):
        data = super().prepare(pair, patches, keep)
        assert json.loads(json.dumps(data["features"])) == self.native["features"]
        return dict(
            **data, anchor_controls={j: self.controls_for([j]) for j in patches[0]}
        )

    def compare(self, pair, patches, tables, members, keep):
        actions = [tab[j] for tab in tables for j in members] + [IDENTITY]
        controls = self.controls_for(members)
        folds = [
            evaluate_anchor_matches(
                locate([self.banks[s, f] for s in (0, 1)], members, True),
                members,
                actions,
            )
            for f in (0, 1)
        ]
        winners = [
            j
            for i, j in enumerate(members)
            if all(
                c["span"] and passes(c["scores"][i])
                for row in folds
                for c in row["cells"]
            )
        ]
        stable = all(self.single[j]["passed"] for j in members) and all(
            c["identity_ok"] for r in controls for c in r["cells"]
        )
        return dict(
            controls=controls,
            folds=folds,
            direct=winners,
            eligible=winners if stable else [],
            winner=None,
        )


def assemble(refs, records, keys):
    nodes = list(records["graph"]["nodes"])
    nodes.extend(labeled("anchor", records["anchor"]["tracks"]))
    for name, field in (("line", "bank_records"), ("relief", "banks")):
        sides = [refs[name][field][k]["rows"] for k in keys]
        for i, pair in enumerate(records[name]["pairs"]):
            entries = [bank[j] for bank, j in zip(sides, pair, strict=True)]
            nodes.append(
                dict(
                    method=name,
                    index=i,
                    xyz=[r["center"] for r in entries],
                    owners=[r["owner"] for r in entries],
                )
            )
    return nodes


def distinct(voxels, indices):
    used = [set(), set()]
    keep = []
    for i in indices:
        x, y = map(tuple, voxels[i])
        if x not in used[0] and y not in used[1]:
            keep.append(int(i))
            used[0].add(x)
            used[1].add(y)
    return keep


def fitted(points):
    x, y = points.transpose(1, 0, 2)
    u, _, vt = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    if np.linalg.det(vt.T @ u.T) < 0:
        vt[-1] *= -1
    rot = vt.T @ u.T
    return dict(R=rot.tolist(), t=(y.mean(0) - rot @ x.mean(0)).tolist())


def inliers(points, voxels, pose):
    residual = np.linalg.norm(
        points[:, 0] @ np.array(pose["R"]).T + pose["t"] - points[:, 1], axis=1
    )
    ids = np.flatnonzero(residual <= 0.02)
    return distinct(voxels, ids[np.argsort(residual[ids], kind="stable")])


def hypotheses(nodes):
    xyz, _, voxels = unpack(nodes)
    a, b = [cdist(xyz[:, s], xyz[:, s]) for s in (0, 1)]
    compatible = abs(a - b) <= 0.04
    for s in (0, 1):
        compatible &= (voxels[:, None, s] != voxels[None, :, s]).any(2)
    processed = set()
    triangles = 0
    maximum = 0
    models = []
    for i, j in combinations(range(len(nodes)), 2):
        if not compatible[i, j]:
            continue
        for k in (
            np.flatnonzero(compatible[i, j + 1 :] & compatible[j, j + 1 :]) + j + 1
        ):
            triangle = xyz[[i, j, k]]
            lengths = np.array([max(d[i, j], d[j, k], d[i, k]) for d in (a, b)])
            area = np.linalg.norm(
                np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0]), axis=1
            )
            if min(lengths) < 0.08 or np.any(area < 0.02 * lengths):
                continue
            triangles += 1
            initial = tuple(sorted(inliers(xyz, voxels, fitted(triangle))))
            if len(initial) < 3 or initial in processed:
                continue
            processed.add(initial)
            pose = fitted(xyz[list(initial)])
            supports = inliers(xyz, voxels, pose)
            count = len(supports)
            if count > maximum:
                maximum = count
                models = []
            if count == maximum and count >= 8:
                models.append(
                    dict(
                        seed=[i, j, int(k)],
                        refit=list(initial),
                        pose=pose,
                        support=supports,
                    )
                )
    return dict(
        triangles=triangles,
        distinct_refits=len(processed),
        maximum=maximum,
        models=models,
    )


def mixed_matches_identity(nodes, members):
    xyz, owner, voxels = unpack(nodes)
    ids = distinct(voxels, range(len(nodes)))
    return dict(
        nodes=nodes, used=ids, cells=evaluate(xyz[ids], owner[ids], members, None)
    )


class MixedRigid(ObservedPivot):
    def __init__(self, refs):
        self.refs = refs

    def prepare(self, pair, patches, keep):
        base = super().prepare(pair, patches, keep)
        for ref in self.refs.values():
            assert json.loads(json.dumps(base)) == {k: ref[k] for k in base}
        self.single_identity = {}
        fields = dict(
            graph="identity",
            anchor="anchor_controls",
            line="line_controls",
            relief="shape_controls",
        )
        for j in patches[0]:
            rows = []
            for s in (0, 1):
                records = {n: ref[fields[n]][str(j)][s] for n, ref in self.refs.items()}
                nodes = assemble(self.refs, records, [f"{s}/0", f"{s}/1"])
                rows.append(mixed_matches_identity(nodes, [j]))
            self.single_identity[j] = rows
        return dict(**base, mixed_controls=self.single_identity)

    def compare(self, pair, patches, tables, members, keep):
        groups = {
            name: next(g for g in ref["groups"] if g["members"] == members)
            for name, ref in self.refs.items()
        }
        folds, controls = [], []
        for f in (0, 1):
            rows = {n: g["folds"][f] for n, g in groups.items()}
            nodes = assemble(self.refs, rows, [f"0/{f}", f"1/{f}"])
            folds.append(dict(nodes=nodes, **hypotheses(nodes)))
            rows = {n: g["controls"][f] for n, g in groups.items()}
            controls.append(
                mixed_matches_identity(
                    assemble(self.refs, rows, [f"{f}/0", f"{f}/1"]), members
                )
            )
        direct = set(members) if all(f["models"] for f in folds) else set()
        actions = [table[j] for table in tables for j in members] + [IDENTITY]
        for f, fold in enumerate(folds):
            xyz, owners, voxels = unpack(folds[1 - f]["nodes"])
            for model in fold["models"]:
                ids = inliers(xyz, voxels, model["pose"])
                cells = evaluate(xyz[ids], owners[ids], members, actions)
                wins = [
                    j
                    for i, j in enumerate(members)
                    if len(ids) >= 8
                    and all(c["span"] and passes(c["scores"][i]) for c in cells)
                ]
                model.update(opposite_support=ids, cells=cells, passes=wins)
                direct.intersection_update(wins)
        checks = controls + [r for j in members for r in self.single_identity[j]]
        stable = all(self.single[j]["passed"] for j in members) and all(
            c["identity_ok"] for r in checks for c in r["cells"]
        )
        return dict(
            folds=folds,
            controls=controls,
            direct=sorted(direct),
            eligible=sorted(direct) if stable else [],
            winner=None,
        )


OFFSETS = np.arange(-5, 6) * 0.008


def trace_candidates(run, labels):
    xyz = run[:, :3]
    centers = np.flatnonzero(labels >= 0)
    if not len(centers):
        return
    tree = cKDTree(xyz)
    expected = xyz[centers, None, :] + run[centers, None, 3:] * OFFSETS[None, :, None]
    distances, indices = tree.query(expected)
    indices[:, 5] = centers
    valid = (distances <= 0.008).all(axis=1) & (
        labels[indices] == labels[centers, None]
    ).all(axis=1)
    for center, samples in zip(centers[valid], indices[valid], strict=True):
        yield int(center), samples


def appearance(samples, view):
    pose, intrinsic = view["pose"], view["k"]
    local = (samples - pose[:3, 3]) @ pose[:3, :3]
    projected = local @ intrinsic.T
    uv = np.rint(projected[:, :, :2] / np.maximum(projected[:, :, 2:], 1e-8)).astype(
        int
    )
    height, width = view["depth"].shape
    inside = (
        (local[:, :, 2] > 0)
        & (uv >= 0).all(axis=2)
        & (uv < [width, height]).all(axis=2)
    )
    u, v = uv[:, :, 0].clip(0, width - 1), uv[:, :, 1].clip(0, height - 1)
    z = view["depth"][v, u]
    rays = np.stack(
        (
            (u - intrinsic[0, 2]) / intrinsic[0, 0],
            (v - intrinsic[1, 2]) / intrinsic[1, 1],
            np.ones_like(z),
        ),
        axis=2,
    )
    lo, hi = view["clip"]
    supported = (
        inside
        & (z > lo)
        & (z < hi)
        & (np.linalg.norm(rays * z[:, :, None] - local, axis=2) <= 0.02)
    ).all(axis=1)
    rgb = view["rgb"][v, u].astype(float)
    centered = (rgb - rgb.mean(axis=1, keepdims=True)).reshape(-1, 33)
    norm = np.linalg.norm(centered, axis=1)
    return (
        supported,
        supported & (norm >= 2 * np.sqrt(33)),
        centered / np.maximum(norm[:, None], 1e-12),
    )


def profiles(sites, views, members):
    rows, descriptors = [], []
    counts = {j: [0, 0, 0, 0] for j in members}
    ordered = [sites[k] for k in sorted(sites)]
    for start in range(0, len(ordered), 256):
        batch = ordered[start : start + 256]
        samples = np.stack([row["xyz"] for row in batch])
        measured, contrast, vectors = (
            np.stack(field)
            for field in zip(*(appearance(samples, v) for v in views), strict=True)
        )
        source = [row["camera"] for row in batch]
        idx = np.arange(len(source))
        own = vectors[source, idx]
        similar = np.einsum("vnd,nd->vn", vectors, own)
        similar[~contrast] = -np.inf
        similar[source, idx] = -np.inf
        witness = np.argmax(similar, axis=0)
        for i, row in enumerate(batch):
            c = counts[row["owner"]]
            c[0] += 1
            c[1] += int(measured[source[i], i] and measured[:, i].sum() >= 2)
            c[2] += int(contrast[source[i], i] and contrast[:, i].sum() >= 2)
            if contrast[source[i], i] and similar[witness[i], i] >= 0.9:
                c[3] += 1
                vector = own[i] + vectors[witness[i], i]
                descriptors.append(vector / np.linalg.norm(vector))
                rows.append(
                    dict(
                        owner=row["owner"],
                        center=row["xyz"][5].tolist(),
                        camera=source[i],
                        witness=int(witness[i]),
                        run=row["run"],
                        indices=row["indices"],
                    )
                )
    vectors = np.asarray(descriptors, dtype=float).reshape(-1, 33)
    sha = hashlib.sha256(vectors.astype("<f8").tobytes()).hexdigest()
    return (
        rows,
        vectors,
        dict(views=[v["key"] for v in views], counts=counts, rows=rows, sha256=sha),
    )


def best_locations(queries, vectors, positions):
    best = np.full(len(queries), -1, int)
    ratios = np.full(len(queries), np.inf)
    squared = np.full(len(queries), np.inf)
    if len(vectors) < 2:
        return best, ratios, squared
    reverse = vectors.reshape(-1, 11, 3)[:, ::-1].reshape(-1, 33)
    for start in range(0, len(queries), 64):
        ids = np.arange(start, min(start + 64, len(queries)))
        distances = np.minimum(
            cdist(queries[ids], vectors, "sqeuclidean"),
            cdist(queries[ids], reverse, "sqeuclidean"),
        )
        nearest = np.argmin(distances, axis=1)
        first = distances[np.arange(len(ids)), nearest]
        different = cdist(positions[nearest], positions) > 0.02
        second = np.where(different, distances, np.inf).min(axis=1)
        valid = np.isfinite(second) & (second > 0)
        best[ids] = nearest
        squared[ids] = first
        ratios[ids[valid]] = np.sqrt(first[valid] / second[valid])
    return best, ratios, squared


def compare_line_banks(banks, members, actions=None):
    positions, owners, vectors, original = [], [], [], []
    for rows, features in banks:
        labels = np.array([r["owner"] for r in rows], int)
        keep = np.flatnonzero(np.isin(labels, members))
        original.append(keep)
        positions.append(
            np.array([r["center"] for r in rows], float).reshape(-1, 3)[keep]
        )
        owners.append(labels[keep])
        vectors.append(features[keep])
    forward, r0, d0 = best_locations(*vectors, positions[1])
    reverse, r1, _ = best_locations(*vectors[::-1], positions[0])
    source = np.flatnonzero((r0 < 0.7) & (1 - d0 / 2 >= 0.9))
    target = forward[source]
    mask = (reverse[target] == source) & (r1[target] < 0.7)
    if actions:
        mask &= (
            np.linalg.norm(positions[0][source] - positions[1][target], axis=1) > 0.04
        )
    ids = [source[mask], target[mask]]
    points = np.stack([p[i] for p, i in zip(positions, ids, strict=True)], axis=1)
    labels = np.stack([o[i] for o, i in zip(owners, ids, strict=True)], axis=1)
    pairs = np.column_stack([k[i] for k, i in zip(original, ids, strict=True)])
    return dict(pairs=pairs.tolist(), cells=evaluate(points, labels, members, actions))


class LineTexture(ObservedPivot):
    def controls_for(self, members):
        return [
            compare_line_banks([self.banks[s, f] for f in (0, 1)], members)
            for s in (0, 1)
        ]

    def prepare(self, pair, patches, keep):
        base = super().prepare(pair, patches, keep)
        detector = cv2.createLineSegmentDetector()
        reads, bank_records = set(), {}
        self.banks = {}
        for s, side in enumerate(patches):
            tree = cKDTree(np.vstack(list(side.values())))
            labels = np.repeat(list(side), [len(p) for p in side.values()])
            for f in (0, 1):
                frames = [
                    v
                    for i, v in enumerate(pair.selected("train", s))
                    if i % 2 == f and v.key in keep
                ]
                sites, views, raw_counts = {}, [], {}
                for vi, frame in enumerate(frames):
                    views.append(read_view(frame, pair.cfg))
                    footprint = {j: 0 for j in side}
                    runs = image_runs(frame, pair.cfg, detector, reads)
                    for ri, run in enumerate(runs):
                        dist, idx = tree.query(run[:, :3], distance_upper_bound=0.04)
                        assigned = np.full(len(run), -1, int)
                        hit = np.isfinite(dist)
                        assigned[hit] = labels[idx[hit]]
                        for j in side:
                            footprint[j] += int(np.count_nonzero(assigned == j))
                        for center, samples in trace_candidates(run, assigned):
                            xyz = run[center, :3]
                            voxel = np.rint(xyz / 0.008).astype(int)
                            key = tuple(voxel)
                            error = np.linalg.norm(xyz - voxel * 0.008)
                            if key not in sites or error < sites[key]["error"]:
                                sites[key] = dict(
                                    error=error,
                                    owner=int(assigned[center]),
                                    camera=vi,
                                    run=ri,
                                    xyz=run[samples, :3],
                                    indices=samples.tolist(),
                                )
                    expected = self.lines["frame_counts"][frame.key]
                    assert sum(map(len, runs)) == expected["samples"]
                    assert {str(j): n for j, n in footprint.items()} == expected[
                        "member_counts"
                    ]
                    raw_counts[frame.key] = footprint
                rows, features, record = profiles(sites, views, side)
                record["raw_counts"] = raw_counts
                self.banks[s, f] = rows, features
                bank_records[f"{s}/{f}"] = record
        assert sorted(reads) == self.lines["native_reads"]
        controls = {j: self.controls_for([j]) for j in patches[0]}
        return dict(
            **base,
            bank_records=bank_records,
            native_reads=sorted(reads),
            line_controls=controls,
        )

    def compare(self, pair, patches, tables, members, keep):
        actions = [t[j] for t in tables for j in members] + [IDENTITY]
        controls = self.controls_for(members)
        folds = [
            compare_line_banks([self.banks[s, f] for s in (0, 1)], members, actions)
            for f in (0, 1)
        ]
        direct = [
            j
            for i, j in enumerate(members)
            if all(
                c["span"] and passes(c["scores"][i]) for r in folds for c in r["cells"]
            )
        ]
        ok = all(self.single[j]["passed"] for j in members) and all(
            c["identity_ok"] for r in controls for c in r["cells"]
        )
        return dict(
            controls=controls,
            folds=folds,
            direct=direct,
            eligible=direct if ok else [],
            winner=None,
        )
