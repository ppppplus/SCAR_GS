"""Pool texture, relief, and normal correspondences for material motion."""

import json
from collections import defaultdict
from itertools import combinations, product

import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from scargs.automatic_motion import _transform
from scargs.planar_motion import _dominant_plane

from .classical_matches import (
    distinct,
    eligible_partners,
    fitted,
    inliers,
    labeled,
    poses_from_pairs,
    quality,
    unique_inliers,
    unpack,
)
from .depth_geometry import reverse_normal
from .local_features import GuidedFaces, evaluate, independent_inliers, reciprocal
from .view_controls import IDENTITY, ObservedPivot, passes


def normal_sites(bank, members):
    ids = np.array(
        [i for i, r in enumerate(bank["rows"]) if r["owner"] in members], int
    )
    points = np.array([bank["rows"][i]["center"] for i in ids]).reshape(-1, 3)
    tree = cKDTree(points)
    sites = {}
    for i, neighbors in enumerate(tree.query_ball_point(points, 0.08)):
        if len(neighbors) < 6:
            continue
        patch = points[neighbors] - points[neighbors].mean(axis=0)
        variances, axes = np.linalg.eigh(patch.T @ patch / len(patch))
        if variances[1] < 0.008**2:
            continue
        cell = np.floor(points[i] / 0.06).astype(int)
        distance = np.linalg.norm(points[i] - (cell + 0.5) * 0.06)
        key = tuple(cell)
        if key not in sites or distance < sites[key][0]:
            sites[key] = distance, i, axes[:, 0]
    selected = sorted(sites.values(), key=lambda entry: entry[1])
    if len(selected) > 256:
        sample = np.sort(
            np.random.default_rng(42).choice(len(selected), 256, replace=False)
        )
        selected = [selected[i] for i in sample]
    rows = []
    for _, i, normal in selected:
        if normal[np.argmax(abs(normal))] < 0:
            normal = -normal
        rows.append(dict(index=int(ids[i]), normal=normal.tolist()))
    return rows


def edge_features(points, normals):
    i, j = np.where(~np.eye(len(points), dtype=bool))
    delta = points[j] - points[i]
    length = np.linalg.norm(delta, axis=1)
    valid = length >= 0.08
    i, j, length = i[valid], j[valid], length[valid]
    direction = delta[valid] / length[:, None]
    cosines = np.column_stack(
        [
            (direction * normals[i]).sum(axis=1),
            (direction * normals[j]).sum(axis=1),
            (normals[i] * normals[j]).sum(axis=1),
        ]
    )
    valid = np.linalg.norm(np.cross(direction, normals[i]), axis=1) >= 0.2
    return np.column_stack((i, j))[valid], np.column_stack(
        (length, 0.08 * abs(cosines))
    )[valid]


def edge_matches(features):
    if min(map(len, features)) < 2:
        return []
    choices = []
    for s in (0, 1):
        distance, target = cKDTree(features[1 - s]).query(features[s], k=2)
        choices.append(
            np.where(
                (distance[:, 0] <= 0.02) & (distance[:, 0] < 0.7 * distance[:, 1]),
                target[:, 0],
                -1,
            )
        )
    return [
        (i, int(j)) for i, j in enumerate(choices[0]) if j >= 0 and choices[1][j] == i
    ]


def vote_normal_edges(matches, points, moving):
    witnesses = defaultdict(set)
    for a, b in matches:
        witnesses[a].add(b)
        witnesses[b].add(a)
    if moving:
        witnesses = {
            key: values
            for key, values in witnesses.items()
            if np.linalg.norm(points[0][key[0]] - points[1][key[1]]) > 0.04
        }
    top = [defaultdict(list), defaultdict(list)]
    for key, partners in witnesses.items():
        for s in (0, 1):
            top[s][key[s]].append((len(partners), key))
    keep = set(witnesses)
    for by_site in top:
        unique = set()
        for values in by_site.values():
            values.sort(reverse=True)
            n, best = values[0]
            if n >= 2 and (len(values) == 1 or n > values[1][0]):
                unique.add(best)
        keep.intersection_update(unique)
    return sorted(keep)


def frame(first, second, normal):
    direction = second - first
    direction /= np.linalg.norm(direction)
    tangent = np.cross(direction, normal)
    tangent /= np.linalg.norm(tangent)
    return np.column_stack((direction, np.cross(tangent, direction), tangent))


def fit_geometry(points, normals, labels, members, moving):
    edges, features = zip(
        *(edge_features(p, n) for p, n in zip(points, normals, strict=True)),
        strict=True,
    )
    matches = []
    for i, j in edge_matches(features):
        a, b = edges[0][i]
        c, d = edges[1][j]
        matches.append(((int(a), int(c)), (int(b), int(d))))
    pairs = vote_normal_edges(matches, points, moving)
    indices = np.array(pairs, int).reshape(-1, 2).T
    xyz = np.stack([p[idx] for p, idx in zip(points, indices, strict=True)], axis=1)
    owner = np.stack([l[idx] for l, idx in zip(labels, indices, strict=True)], axis=1)
    retained = set(pairs)
    seeds = [(a, b) for a, b in matches if a in retained and b in retained]
    result = dict(
        edges=list(map(len, edges)),
        matches=len(matches),
        pairs=pairs,
        seeds=len(seeds),
        models=[],
    )

    def support(rot, shift):
        ids = np.flatnonzero(
            np.linalg.norm(xyz[:, 0] @ rot.T + shift - xyz[:, 1], axis=1) <= 0.02
        ).tolist()
        return quality(xyz, owner, members, ids), ids

    top = None
    supports = {}
    for a, b in seeds:
        bases = [
            frame(p[i], p[j], n[i])
            for p, n, i, j in zip(points, normals, a, b, strict=True)
        ]
        middle = [(p[i] + p[j]) / 2 for p, i, j in zip(points, a, b, strict=True)]
        for sign in (1, -1):
            rotation = (bases[1] * [1, sign, sign]) @ bases[0].T
            rank, ids = support(rotation, middle[1] - rotation @ middle[0])
            if rank is None or (top is not None and rank < top):
                continue
            if rank != top:
                top = rank
                supports.clear()
            supports.setdefault(tuple(ids), (a, b, sign))
    top = None
    for ids, seed in supports.items():
        pose = fitted(xyz[list(ids)])
        rank, inliers = support(np.asarray(pose["R"]), pose["t"])
        if rank is None or (top is not None and rank < top):
            continue
        if rank != top:
            top = rank
            result["models"].clear()
        result["models"].append(
            dict(pose=pose, seed=seed, refit=list(ids), support=inliers, rank=rank)
        )
    return xyz, owner, result


class LocalNormalEdges(ObservedPivot):
    def __init__(self, refs):
        self.refs = refs

    def locate(self, keys, members, moving):
        banks = [self.refs["relief"]["banks"][f"{s}/{f}"] for s, f in keys]
        sites = [normal_sites(bank, members) for bank in banks]
        rows = [
            [bank["rows"][v["index"]] for v in selected]
            for bank, selected in zip(banks, sites, strict=True)
        ]
        xyz = [np.array([r["center"] for r in side]).reshape(-1, 3) for side in rows]
        labels = [np.array([r["owner"] for r in side], int) for side in rows]
        normals = [
            np.array([v["normal"] for v in side]).reshape(-1, 3) for side in sites
        ]
        points, owner, record = fit_geometry(xyz, normals, labels, members, moving)
        record["sites"] = sites
        return points, owner, record

    def edge_controls(self, members):
        checks = []
        for s in (0, 1):
            xyz, owner, record = self.locate([(s, 0), (s, 1)], members, False)
            for model in record["models"]:
                ids = model["support"]
                model["cells"] = evaluate(xyz[ids], owner[ids], members, None)
            record["passed"] = bool(record["models"]) and all(
                c["identity_ok"] for m in record["models"] for c in m["cells"]
            )
            checks.append(record)
        return checks

    def prepare(self, pair, patches, keep):
        base = super().prepare(pair, patches, keep)
        controls = {j: self.edge_controls([j]) for j in patches[0]}
        self.stable = {
            j: self.single[j]["passed"] and all(r["passed"] for r in rows)
            for j, rows in controls.items()
        }
        return dict(**base, edge_controls=controls)

    def compare(self, pair, patches, tables, members, keep):
        controls = self.edge_controls(members)
        folds = [self.locate([(0, f), (1, f)], members, True) for f in (0, 1)]
        texture = next(
            g for g in self.refs["seeds"]["groups"] if g["members"] == members
        )
        actions = [table[j] for table in tables for j in members] + [IDENTITY]
        stable = all(self.stable[j] for j in members) and all(
            r["passed"] for r in controls
        )
        winners = set(members)
        cross = []
        for f, (_, _, fit) in enumerate(folds):
            xyz, owners, other = folds[1 - f]
            observed = texture["fits"][1 - f]["texture"]
            raw = np.array([r["xyz"] for r in observed]).reshape(-1, 2, 3)
            if not fit["models"] or not other["models"]:
                winners.clear()
            for a, model in enumerate(fit["models"]):
                pose = model["pose"]
                err = np.linalg.norm(_transform(xyz[:, 0], pose, 0) - xyz[:, 1], axis=1)
                hits = np.flatnonzero(
                    np.linalg.norm(_transform(raw[:, 0], pose, 0) - raw[:, 1], axis=1)
                    <= 0.02
                ).tolist()
                for b, opposite in enumerate(other["models"]):
                    ids = [i for i in opposite["support"] if err[i] <= 0.02]
                    cells = evaluate(xyz[ids], owners[ids], members, actions)
                    spread = []
                    for c in cells:
                        s = c["side"]
                        source = self.sources[s, 1 - f, c["member"]][:, :3]
                        delta = _transform(source, pose, s) - _transform(
                            source, opposite["pose"], s
                        )
                        spread.append(
                            float(np.median(np.linalg.norm(delta, axis=1)))
                            if len(source)
                            else None
                        )
                    ok = (
                        len(ids) >= 8
                        and independent_inliers(observed, hits)
                        and all(v is not None and v <= 0.02 for v in spread)
                    )
                    direct = [
                        j
                        for h, j in enumerate(members)
                        if ok
                        and all(c["span"] and passes(c["scores"][h]) for c in cells)
                    ]
                    winners.intersection_update(direct)
                    cross.append(
                        dict(
                            fold=f,
                            model=a,
                            opposite=b,
                            support=ids,
                            texture=hits,
                            spread_m=spread,
                            cells=cells,
                            direct=direct,
                        )
                    )
        return dict(
            controls=controls,
            folds=[r for _, _, r in folds],
            cross=cross,
            identity_ok=stable,
            direct=sorted(winners),
            eligible=sorted(winners) if stable else [],
        )


def pool_banks(banks, mixed, seeds, guided, edge):
    records = list(mixed["nodes"]) + labeled("native", seeds["texture"])
    pairs = [r["pair"] for r in guided["pairs"]]
    voted = [[edge["sites"][s][p[s]]["index"] for s in (0, 1)] for p in edge["pairs"]]
    for method, indices in [("triangle_guided", pairs), ("edge_vote", voted)]:
        for i, p in enumerate(indices):
            rows = [bank["rows"][j] for bank, j in zip(banks, p, strict=True)]
            records.append(
                dict(
                    method=method,
                    index=i,
                    xyz=[r["center"] for r in rows],
                    owners=[r["owner"] for r in rows],
                )
            )
    nodes = {}
    for row in records:
        key = tuple(tuple(end) for end in row["xyz"])
        if key not in nodes:
            nodes[key] = dict(xyz=row["xyz"], owners=row["owners"], origins=[])
        if nodes[key]["owners"] != row["owners"]:
            raise ValueError("Conflicting ownership at identical endpoints")
        nodes[key]["origins"].append([row["method"], row["index"]])
    return list(nodes.values())


def seed_triangles(points, grid):
    lengths = np.array([cdist(x, x) for x in points.transpose(1, 0, 2)])
    valid = abs(lengths[0] - lengths[1]) <= 0.04
    for v in grid.transpose(1, 0, 2):
        valid &= (v[:, None] != v[None, :]).any(2)
    for i, j in combinations(range(len(points)), 2):
        if not valid[i, j]:
            continue
        for k in np.flatnonzero(valid[i, j + 1 :] & valid[j, j + 1 :]) + j + 1:
            length = np.maximum.reduce(
                [lengths[:, i, j], lengths[:, i, k], lengths[:, j, k]]
            )
            area = np.linalg.norm(
                np.cross(points[j] - points[i], points[k] - points[i]), axis=1
            )
            if np.all(length >= 0.08) and np.all(area >= 0.02 * length):
                yield (i, j, int(k))


def fit(nodes, members):
    xyz, owners, grid = unpack(nodes)
    record = dict(nodes=nodes, triangles=0, refits=0, rank=None, models=[])
    processed = set()
    best = None
    for triangle in seed_triangles(xyz, grid):
        record["triangles"] += 1
        ids = tuple(sorted(inliers(xyz, grid, fitted(xyz[list(triangle)]))))
        if len(ids) < 3 or ids in processed:
            continue
        processed.add(ids)
        pose = fitted(xyz[list(ids)])
        support = sorted(inliers(xyz, grid, pose))
        score = quality(xyz, owners, members, support)
        if score is None or (best is not None and score < best):
            continue
        if score != best:
            best = score
            record["models"].clear()
        record["models"].append(
            dict(triangle=triangle, refit=list(ids), pose=pose, support=support)
        )
    record.update(refits=len(processed), rank=best)
    return record


def identity(nodes, members):
    xyz, owners, grid = unpack(nodes)
    error = np.linalg.norm(xyz[:, 0] - xyz[:, 1], axis=1)
    used = distinct(grid, np.argsort(error, kind="stable"))
    cells = evaluate(xyz[used], owners[used], members, None)
    near = [i for i in used if error[i] <= 0.02]
    return dict(
        nodes=nodes,
        used=used,
        support=near,
        cells=cells,
        passed=len(near) >= 8 and all(c["identity_ok"] for c in cells),
    )


class PooledPose(ObservedPivot):
    def __init__(self, refs):
        self.refs = refs

    def pool(self, keys, mixed, seeds, guided, edge):
        banks = [self.refs["relief"]["banks"][f"{s}/{f}"] for s, f in keys]
        return pool_banks(banks, mixed, seeds, guided, edge)

    def prepare(self, pair, patches, keep):
        base = super().prepare(pair, patches, keep)
        fields = [
            ("mix", "mixed_controls"),
            ("seeds", "seed_controls"),
            ("guided", "controls"),
            ("edge", "edge_controls"),
        ]
        self.checks = {}
        for j in patches[0]:
            rows = []
            for s in (0, 1):
                args = [self.refs[k][field][str(j)][s] for k, field in fields]
                rows.append(identity(self.pool([(s, 0), (s, 1)], *args), [j]))
            self.checks[j] = rows
        return dict(**base, pooled_controls=self.checks)

    def compare(self, pair, patches, tables, members, keep):
        mix, seeds, guided, edge = [
            next(g for g in self.refs[k]["groups"] if g["members"] == members)
            for k in ("mix", "seeds", "guided", "edge")
        ]
        controls, folds = [], []
        for f in (0, 1):
            records = [g["controls"][f] for g in (mix, seeds, guided, edge)]
            controls.append(identity(self.pool([(f, 0), (f, 1)], *records), members))
            nodes = self.pool(
                [(0, f), (1, f)],
                mix["folds"][f],
                seeds["fits"][f],
                guided["folds"][f],
                edge["folds"][f],
            )
            folds.append(fit(nodes, members))
        stable = all(r["passed"] for r in controls) and all(
            self.single[j]["passed"] and all(r["passed"] for r in self.checks[j])
            for j in members
        )
        winners = set(members) if all(f["models"] for f in folds) else set()
        actions = [t[j] for t in tables for j in members] + [IDENTITY]
        cross = []
        for f, fold in enumerate(folds):
            other = folds[1 - f]
            xyz, owner, _ = unpack(other["nodes"])
            obs = seeds["fits"][1 - f]["texture"]
            raw = np.asarray([r["xyz"] for r in obs]).reshape(-1, 2, 3)
            for a, model in enumerate(fold["models"]):
                pose = model["pose"]
                err = np.linalg.norm(_transform(xyz[:, 0], pose, 0) - xyz[:, 1], axis=1)
                hits = np.flatnonzero(
                    np.linalg.norm(_transform(raw[:, 0], pose, 0) - raw[:, 1], axis=1)
                    <= 0.02
                ).tolist()
                witnessed = independent_inliers(obs, hits)
                for b, opposite in enumerate(other["models"]):
                    ids = [i for i in opposite["support"] if err[i] <= 0.02]
                    cells = evaluate(xyz[ids], owner[ids], members, actions)
                    spread = []
                    for s, j in product((0, 1), members):
                        x = self.sources[s, 1 - f, j][:, :3]
                        delta = _transform(x, pose, s) - _transform(
                            x, opposite["pose"], s
                        )
                        spread.append(
                            float(np.median(np.linalg.norm(delta, axis=1)))
                            if len(x)
                            else None
                        )
                    direct = [
                        j
                        for h, j in enumerate(members)
                        if all(c["span"] and passes(c["scores"][h]) for c in cells)
                    ]
                    ok = (
                        len(ids) >= 8
                        and witnessed
                        and all(v is not None and v <= 0.02 for v in spread)
                    )
                    winners.intersection_update(direct if ok else [])
                    cross.append(
                        dict(
                            fold=f,
                            model=a,
                            opposite=b,
                            support=ids,
                            texture=hits,
                            independent=witnessed,
                            cells=cells,
                            spread_m=spread,
                            direct=direct,
                        )
                    )
        return dict(
            controls=controls,
            folds=folds,
            cross=cross,
            identity_ok=stable,
            direct=sorted(winners),
            eligible=sorted(winners) if stable else [],
        )


def independent_triangle(points, cameras, texture, motion):
    na, nb = map(len, points)
    gate = np.zeros((na, nb), bool)
    proof = np.full((na, nb), -1, np.int32)
    if len(texture) < 2 or min(na, nb) == 0:
        return gate, proof
    anchors = np.array([row["xyz"] for row in texture]).transpose(1, 0, 2)
    views = np.array([row["views"] for row in texture]).T
    distances = [cdist(x, x) for x in anchors]
    edges = (
        (distances[0] >= 0.08)
        & (distances[1] >= 0.08)
        & (abs(distances[0] - distances[1]) <= 0.04)
        & (views[0][:, None] != views[0])
        & (views[1][:, None] != views[1])
    )
    arms = [cdist(x, a) for x, a in zip(points, anchors, strict=True)]
    valid = [
        (length >= 0.08) & ((cams[:, :, None] != view).all(axis=1))
        for length, cams, view in zip(arms, cameras, views, strict=True)
    ]
    for i, x in enumerate(points[0]):
        allowed = np.flatnonzero(valid[0][i])
        if len(allowed) < 2:
            continue
        ok = valid[1][:, allowed] & (
            abs(arms[1][:, allowed] - arms[0][i, allowed]) <= 0.04
        )
        if motion:
            ok &= (np.linalg.norm(points[1] - x, axis=1) > 0.04)[:, None]
        pending = np.flatnonzero(ok.sum(axis=1) >= 2)
        for u, anchor in enumerate(allowed[:-1]):
            js = pending[ok[pending, u]]
            partners = np.flatnonzero(edges[anchor, allowed[u + 1 :]]) + u + 1
            if len(js) == 0 or len(partners) == 0:
                continue
            choices = ok[np.ix_(js, partners)]
            hits = choices.any(axis=1)
            accepted = js[hits]
            gate[i, accepted] = True
            proof[i, accepted] = (
                anchor * len(texture) + allowed[partners[choices[hits].argmax(axis=1)]]
            )
            pending = pending[~gate[i, pending]]
            if len(pending) == 0:
                break
    return gate, proof


def nearest(costs, target):
    found = np.full(len(costs), -1, int)
    if not len(target):
        return found
    for i, row in enumerate(costs):
        j = int(np.argmin(row))
        if row[j] > 12 * 0.008**2:
            continue
        runner = row[np.linalg.norm(target - target[j], axis=1) > 0.02].min(
            initial=np.inf
        )
        if np.isfinite(runner) and row[j] < 0.49 * runner:
            found[i] = j
    return found


def locate(banks, members, texture, original, actions=None):
    indices = []
    points = []
    descriptors = []
    cameras = []
    labels = []
    for bank in banks:
        ids = np.array(
            [k for k, r in enumerate(bank["rows"]) if r["owner"] in members], int
        )
        rows = [bank["rows"][k] for k in ids]
        indices.append(ids)
        points.append(np.array([r["center"] for r in rows]).reshape(-1, 3))
        descriptors.append(np.array([r["descriptor"] for r in rows]).reshape(-1, 12))
        cameras.append(
            np.array(
                [[bank["cameras"][k]["key"] for k in r["cameras"]] for r in rows], str
            ).reshape(-1, 2)
        )
        labels.append(np.array([r["owner"] for r in rows], int))
    gate, proof = independent_triangle(points, cameras, texture, actions is not None)
    raw = cdist(*descriptors, "sqeuclidean")
    reverse = cdist(descriptors[0], reverse_normal(descriptors[1]), "sqeuclidean")
    costs = np.where(gate, np.minimum(raw, reverse), np.inf)
    forward = nearest(costs, points[1])
    backward = nearest(costs.T, points[0])
    left = np.flatnonzero(forward >= 0)
    left = left[backward[forward[left]] == left]
    right = forward[left]
    old = set(map(tuple, original))
    records = []
    for i, j in zip(left, right, strict=True):
        key = (int(indices[0][i]), int(indices[1][j]))
        a, b = divmod(int(proof[i, j]), len(texture))
        records.append(dict(pair=key, texture=[a, b], previous=key in old))
    xyz = np.stack([points[0][left], points[1][right]], axis=1)
    owners = np.stack([labels[0][left], labels[1][right]], axis=1)
    return dict(
        pool=gate.size,
        triangles=int(gate.sum()),
        pairs=records,
        cells=evaluate(xyz, owners, members, actions),
    )


class GuidedRelief:
    def __init__(self, refs):
        self.refs = refs

    def check(self, keys, members, fit, parent, actions=None):
        banks = [self.refs["relief"]["banks"][f"{s}/{f}"] for s, f in keys]
        return locate(banks, members, fit["texture"], parent["proposals"], actions)

    def same_state(self, members, fits, parents):
        return [
            self.check([(s, 0), (s, 1)], members, fit, parent)
            for s, (fit, parent) in enumerate(zip(fits, parents, strict=True))
        ]

    def prepare(self, pair, patches, keep):
        m = self.refs["matches"]
        seeds = self.refs["seeds"]
        controls = {
            j: self.same_state(
                [j], seeds["seed_controls"][str(j)], m["compatibility_controls"][str(j)]
            )
            for j in patches[0]
        }
        return dict(controls=controls, singleton=m["singleton"])

    def compare(self, pair, patches, tables, members, keep):
        p, g = [
            next(
                group for group in self.refs[k]["groups"] if group["members"] == members
            )
            for k in ("matches", "seeds")
        ]
        actions = [t[j] for t in tables for j in members] + [IDENTITY]
        controls = self.same_state(members, g["controls"], p["controls"])
        folds = [
            self.check([(0, f), (1, f)], members, fit, prior, actions)
            for f, (fit, prior) in enumerate(zip(g["fits"], p["folds"], strict=True))
        ]
        direct = [
            j
            for i, j in enumerate(members)
            if all(
                len(r["pairs"]) >= 8
                and all(c["span"] and passes(c["scores"][i]) for c in r["cells"])
                for r in folds
            )
        ]
        identity = all(c["identity_ok"] for r in controls for c in r["cells"]) and all(
            self.refs["matches"]["singleton"][str(j)]["passed"] for j in members
        )
        return dict(
            controls=controls,
            folds=folds,
            identity_ok=identity,
            direct=direct,
            eligible=direct if identity else [],
        )


def candidates(source, target, positions):
    records = {}
    reverse = reverse_normal(target)
    for start in range(0, len(source), 64):
        batch = source[start : start + 64]
        costs = np.minimum(
            cdist(batch, target, "sqeuclidean"), cdist(batch, reverse, "sqeuclidean")
        )
        for i, row in enumerate(costs, start):
            selected = []
            for j in np.argsort(row, kind="stable"):
                if row[j] > 12 * 0.008**2:
                    break
                if selected and np.any(
                    np.linalg.norm(positions[selected] - positions[j], axis=1) <= 0.02
                ):
                    continue
                records[i, int(j)] = float(np.sqrt(row[j] / 12))
                selected.append(j)
                if len(selected) == 4:
                    break
    return records


def vote_relief_matches(points, prior):
    if not len(prior):
        return prior, 0
    blocks = []
    for k in range(0, len(prior), 128):
        batch = points[k : k + 128]
        a, b = (cdist(batch[:, s], points[:, s]) for s in (0, 1))
        gap = abs(a - b)
        weight = np.where(
            (a >= 0.08) & (b >= 0.08) & (gap < 0.04), 1 - (gap / 0.04) ** 2, 0.0
        )
        weight *= np.sqrt(prior[k : k + len(batch), None] * prior[None, :])
        idx = np.arange(len(batch))
        weight[idx, k + idx] = prior[k + idx]
        blocks.append(csr_matrix(weight))
    matrix = vstack(blocks, format="csr")
    values = prior / np.linalg.norm(prior)
    for _ in range(24):
        values = matrix @ values
        values /= np.linalg.norm(values)
    return values, (matrix.nnz - len(prior)) // 2


def winners(pairs, values):
    accepted = set(range(len(values)))
    for s in (0, 1):
        buckets = {}
        for i, key in enumerate(pairs[:, s]):
            buckets.setdefault(key, []).append(i)
        best = set()
        for ids in buckets.values():
            ranked = sorted(ids, key=lambda i: -values[i])
            if (
                len(ranked) == 1
                or values[ranked[0]] - values[ranked[1]] > 1e-10 * values[ranked[0]]
            ):
                best.add(ranked[0])
        accepted &= best
    return sorted(accepted)


def compare(banks, members, actions=None):
    indices = [
        np.array([i for i, r in enumerate(bank["rows"]) if r["owner"] in members], int)
        for bank in banks
    ]
    rows = [[b["rows"][i] for i in ids] for b, ids in zip(banks, indices, strict=True)]
    loc = [np.array([r["center"] for r in side]).reshape(-1, 3) for side in rows]
    desc = [np.array([r["descriptor"] for r in side]).reshape(-1, 12) for side in rows]
    labels = [np.array([r["owner"] for r in side], int) for side in rows]
    forward = candidates(*desc, loc[1])
    backward = candidates(*desc[::-1], loc[0])
    keys = sorted(
        (i, j)
        for i, j in forward
        if (j, i) in backward
        and (actions is None or np.linalg.norm(loc[0][i] - loc[1][j]) > 0.04)
    )
    pairs = np.array(keys, int).reshape(-1, 2)
    errors = np.array([forward[p] for p in keys])
    prior = np.exp(-0.5 * (errors / 0.008) ** 2)
    xyz = np.stack([loc[s][pairs[:, s]] for s in (0, 1)], axis=1)
    scores, edges = vote_relief_matches(xyz, prior)
    kept = winners(pairs, scores)
    all_ids = np.column_stack([indices[s][pairs[:, s]] for s in (0, 1)])
    owners = np.column_stack([labels[s][pairs[:, s]] for s in (0, 1)])
    return dict(
        lists=[len(forward), len(backward)],
        proposals=all_ids.tolist(),
        shape_rms_m=errors.tolist(),
        edges=edges,
        votes=scores.tolist(),
        retained=kept,
        cells=evaluate(xyz[kept], owners[kept], members, actions),
    )


class ReliefCompatibility(ObservedPivot):
    def __init__(self, ref):
        self.ref = ref

    def match(self, keys, members, actions=None):
        return compare([self.ref["banks"][k] for k in keys], members, actions)

    def prepare(self, pair, patches, keep):
        base = super().prepare(pair, patches, keep)
        assert json.loads(json.dumps(base)) == {k: self.ref[k] for k in base}
        controls = {
            j: [self.match([f"{s}/0", f"{s}/1"], [j]) for s in (0, 1)]
            for j in patches[0]
        }
        self.reliable = {
            j: self.single[j]["passed"]
            and all(c["identity_ok"] for r in rows for c in r["cells"])
            for j, rows in controls.items()
        }
        return dict(**base, compatibility_controls=controls)

    def compare(self, pair, patches, tables, members, keep):
        actions = [t[j] for t in tables for j in members] + [IDENTITY]
        controls = [self.match([f"{s}/0", f"{s}/1"], members) for s in (0, 1)]
        folds = [self.match([f"0/{f}", f"1/{f}"], members, actions) for f in (0, 1)]
        span = all(
            len(r["retained"]) >= 8 and all(c["span"] for c in r["cells"])
            for r in folds
        )
        stable = all(self.reliable[j] for j in members) and all(
            c["identity_ok"] for r in controls for c in r["cells"]
        )
        direct = [
            j
            for i, j in enumerate(members)
            if all(
                c["span"] and passes(c["scores"][i]) for r in folds for c in r["cells"]
            )
        ]
        return dict(
            controls=controls,
            folds=folds,
            fit_supported=span,
            identity_ok=stable,
            direct=direct,
            winner=None,
        )


def texture_matches(banks, members):
    records = {}
    for a in banks[0]:
        ia = np.flatnonzero(np.isin(a["owner"], members))
        for b in banks[1]:
            ib = np.flatnonzero(np.isin(b["owner"], members))
            costs = cdist(a["desc"][ia], b["desc"][ib], "sqeuclidean")
            for u, v, ratio in reciprocal(costs):
                i, j = ia[u], ib[v]
                xyz = np.array([a["xyz"][i], b["xyz"][j]])
                key = tuple(np.rint(xyz.flatten() / 0.008).astype(int))
                if key in records and ratio >= records[key]["ratio"]:
                    continue
                records[key] = dict(
                    xyz=xyz.tolist(),
                    ratio=float(ratio),
                    owners=[int(a["owner"][i]), int(b["owner"][j])],
                    views=[a["key"], b["key"]],
                    indices=[int(i), int(j)],
                )
    return [records[k] for k in sorted(records)]


def seed_edges(texture, xyz, normals):
    views = np.array([r["views"] for r in texture])
    pairs = []
    for i in range(len(texture)):
        js = eligible_partners(xyz, normals, i)
        pairs.extend((i, int(j)) for j in js[(views[js] != views[i]).all(axis=1)])
    n = len(pairs)
    pairs = np.asarray(pairs, int).reshape(-1, 2)
    if n > 8192:
        sample = np.random.default_rng(42).choice(n, 8192, replace=False)
        pairs = pairs[np.sort(sample)]
    return n, pairs


def support_rank(points, labels, members, texture, ids):
    appearance = [i for i in ids if i < len(texture)]
    depth_count = len(ids) - len(appearance)
    if len(ids) < 8 or depth_count < 2 or not independent_inliers(texture, appearance):
        return None
    spans, minimum, n = quality(points, labels, members, ids)
    return spans, minimum, min(depth_count, len(appearance)), n


def solve(texture, points, owners, members, normals):
    out = dict(normals=normals, edges=0, seeds=[], initial_rank=None, models=[])
    if any(n is None for n in normals) or len(texture) < 2:
        return out
    normals = np.asarray(normals)
    n, pairs = seed_edges(texture, points[: len(texture)], normals)
    out.update(edges=n, seeds=pairs.tolist())
    grid = np.rint(points / 0.008).astype(int)
    voxels = list(
        zip(
            *(
                np.unique(grid[:, s], axis=0, return_inverse=True)[1].tolist()
                for s in (0, 1)
            ),
            strict=True,
        )
    )

    def score_pose(rot, t):
        errors = np.linalg.norm(points[:, 0] @ rot.T + t - points[:, 1], axis=1)
        ids = unique_inliers(errors, voxels)
        return support_rank(points, owners, members, texture, ids), ids

    initial = {}
    top = None
    for sign, rotations, shifts in poses_from_pairs(points, normals, pairs):
        for k, (rot, t) in enumerate(zip(rotations, shifts, strict=True)):
            rank, ids = score_pose(rot, t)
            if rank is not None and (top is None or rank >= top):
                if rank != top:
                    initial.clear()
                    top = rank
                initial.setdefault(tuple(ids), [k, sign])
    out["initial_rank"] = top
    best = None
    for old, seed in initial.items():
        pose = fitted(points[list(old)])
        rank, ids = score_pose(np.array(pose["R"]), pose["t"])
        if rank is not None and (best is None or rank >= best):
            if rank != best:
                out["models"].clear()
                best = rank
            out["models"].append(
                dict(rank=rank, seed=seed, refit=list(old), support=ids, pose=pose)
            )
    return out


class TextureSeedDepth(GuidedFaces):
    def __init__(self, refs):
        self.refs = refs

    def fit_observations(self, keys, members, parent, surfaces, expected=None):
        texture = texture_matches([self.banks[key] for key in keys], members)
        if expected is not None:
            assert texture == expected
        depth = []
        banks = [self.refs["relief"]["banks"][f"{s}/{f}"]["rows"] for s, f in keys]
        for ij in parent["proposals"]:
            ends = [b[i] for b, i in zip(banks, ij, strict=True)]
            depth.append(
                dict(xyz=[r["center"] for r in ends], owners=[r["owner"] for r in ends])
            )
        all_rows = texture + depth
        points = np.array([r["xyz"] for r in all_rows]).reshape(-1, 2, 3)
        owners = np.array([r["owners"] for r in all_rows]).reshape(-1, 2)
        planes = [_dominant_plane(surfaces[key][:, :3]) for key in keys]
        normals = [p[3].tolist() if p is not None else None for p in planes]
        record = solve(texture, points, owners, members, normals)
        return points, owners, dict(**record, texture=texture)

    def same_state(self, members, parents, surfaces):
        records = []
        for s, parent in enumerate(parents):
            xyz, owners, r = self.fit_observations(
                [(s, 0), (s, 1)], members, parent, surfaces
            )
            for m in r["models"]:
                ids = m["support"]
                m["cells"] = evaluate(xyz[ids], owners[ids], members, None)
            r["passed"] = bool(r["models"]) and all(
                c["identity_ok"] for m in r["models"] for c in m["cells"]
            )
            records.append(r)
        return records

    def prepare(self, pair, patches, keep):
        base = super().prepare(pair, patches, keep)
        ref = self.refs["texture"]
        assert json.loads(json.dumps(base)) == {k: ref[k] for k in base}
        controls = {
            j: self.same_state(
                [j],
                self.refs["matches"]["compatibility_controls"][str(j)],
                self.unions([j]),
            )
            for j in patches[0]
        }
        self.stable = {
            j: self.single[j]["passed"] and all(r["passed"] for r in ctrls)
            for j, ctrls in controls.items()
        }
        return dict(**base, seed_controls=controls)

    def compare(self, pair, patches, tables, members, keep):
        parent, guided = [
            next(g for g in self.refs[k]["groups"] if g["members"] == members)
            for k in ("matches", "texture")
        ]
        surfaces = self.unions(members)
        controls = self.same_state(members, parent["controls"], surfaces)
        folds = [
            self.fit_observations(
                [(0, f), (1, f)],
                members,
                row,
                surfaces,
                guided["fits"][f]["banks"].get("0", []),
            )
            for f, row in enumerate(parent["folds"])
        ]
        actions = [t[j] for t in tables for j in members] + [IDENTITY]
        stable = all(self.stable[j] for j in members) and all(
            r["passed"] for r in controls
        )
        cross = []
        winners = set(members)
        for f, (_, _, fit) in enumerate(folds):
            xyz, owners, other = folds[1 - f]
            if not fit["models"] or not other["models"]:
                winners.clear()
            for i, model in enumerate(fit["models"]):
                residual = np.linalg.norm(
                    _transform(xyz[:, 0], model["pose"], 0) - xyz[:, 1], axis=1
                )
                for j, opposite in enumerate(other["models"]):
                    ids = [k for k in opposite["support"] if residual[k] <= 0.02]
                    rank = support_rank(xyz, owners, members, other["texture"], ids)
                    cells = evaluate(xyz[ids], owners[ids], members, actions)
                    medians = []
                    for c in cells:
                        s = c["side"]
                        src = self.sources[s, 1 - f, c["member"]][:, :3]
                        diff = _transform(src, model["pose"], s) - _transform(
                            src, opposite["pose"], s
                        )
                        medians.append(
                            float(np.median(np.linalg.norm(diff, axis=1)))
                            if len(src)
                            else None
                        )
                    ok = rank is not None and all(
                        v is not None and v <= 0.02 for v in medians
                    )
                    direct = [
                        m
                        for h, m in enumerate(members)
                        if ok
                        and all(c["span"] and passes(c["scores"][h]) for c in cells)
                    ]
                    winners.intersection_update(direct)
                    cross.append(
                        dict(
                            fold=f,
                            model=i,
                            opposite=j,
                            ids=ids,
                            rank=rank,
                            cells=cells,
                            spread_m=medians,
                            direct=direct,
                        )
                    )
        return dict(
            controls=controls,
            fits=[r for _, _, r in folds],
            cross=cross,
            identity_ok=stable,
            direct=sorted(winners),
            eligible=sorted(winners) if stable else [],
        )
