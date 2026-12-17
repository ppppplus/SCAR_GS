"""Track surface material using SigLIP tiles and SAM 2 image features."""

import hashlib
from itertools import combinations, product

import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.utils.transforms import SAM2Transforms
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from torch.nn import functional as F

from scargs.pipeline import sha256
from scargs.planar_motion import _dominant_plane
from scargs.semantics import SemanticEncoder

from .classical_matches import distinct
from .depth_geometry import grid_points
from .local_features import evaluate, read_view
from .view_controls import IDENTITY, ObservedPivot, passes

SIGLIP_SHA256 = "612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b"


def normalize(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-12)


def project(xyz, view):
    local = (xyz - view["pose"][:3, 3]) @ view["pose"][:3, :3]
    flat = local @ view["k"].T
    uv = flat[:, :2] / np.maximum(flat[:, 2:], 1e-8)
    pixels = np.rint(uv).astype(int)
    h, w = view["depth"].shape
    inside = np.flatnonzero(
        (local[:, 2] > 0) & (pixels >= 0).all(1) & (pixels < [w, h]).all(1)
    )
    u, v = pixels[inside].T
    z = view["depth"][v, u]
    rays = np.column_stack((u, v, np.ones(len(z)))) @ np.linalg.inv(view["k"]).T
    valid = (
        (z > view["clip"][0])
        & (z < view["clip"][1])
        & (np.linalg.norm(rays * z[:, None] - local[inside], axis=1) <= 0.02)
    )
    ids = inside[valid]
    return ids, uv[ids]


def interpolate(tokens, uv):
    at = (uv + 0.5) / 16 - 0.5
    col, row = np.floor(at).astype(int).T
    dx, dy = (at - np.floor(at)).T
    assert ((col >= 0) & (row >= 0) & (col < 13) & (row < 13)).all()
    a = tokens[row, col] * (1 - dx[:, None]) + tokens[row, col + 1] * dx[:, None]
    b = (
        tokens[row + 1, col] * (1 - dx[:, None])
        + tokens[row + 1, col + 1] * dx[:, None]
    )
    return normalize(
        a * (1 - dy[:, None]) + b * dy[:, None] - tokens.mean((0, 1))
    ).astype(np.float32)


@torch.inference_mode()
def describe_view(xyz, view, encoder):
    ids, uv = project(xyz, view)
    width = encoder.model.config.vision_config.hidden_size
    features = np.empty((len(ids), width), np.float32)
    cells = np.floor((uv + 0.5) / 128).astype(int)
    tiles, indices = np.unique(cells, axis=0, return_inverse=True)
    h, w = view["depth"].shape
    for start in range(0, len(tiles), 8):
        origins = tiles[start : start + 8] * 128 - 48
        images = []
        for u, v in origins:
            cols = np.clip(u + np.arange(224), 0, w - 1)
            rows = np.clip(v + np.arange(224), 0, h - 1)
            images.append(Image.fromarray(view["rgb"][np.ix_(rows, cols)]))
        batch = encoder.processor(images=images, return_tensors="pt").to(encoder.device)
        tokens = encoder.model.vision_model(
            pixel_values=batch["pixel_values"]
        ).last_hidden_state
        assert tokens.shape[1:] == (196, width)
        grids = tokens.float().cpu().numpy().reshape(-1, 14, 14, width)
        for i, (origin, grid) in enumerate(zip(origins, grids, strict=True)):
            selected = indices == start + i
            features[selected] = interpolate(grid, uv[selected] - origin)
    return ids, features, len(tiles)


def witnessed(xyz, views, width):
    best = np.full(len(xyz), -np.inf)
    source = np.full((len(xyz), 2), -1, int)
    vectors = np.zeros((len(xyz), width), np.float32)
    for a, b in combinations(range(len(views)), 2):
        ia, da = views[a]
        ib, db = views[b]
        ids, left, right = np.intersect1d(
            ia, ib, assume_unique=True, return_indices=True
        )
        first, second = da[left], db[right]
        score = np.einsum("ij,ij->i", first, second)
        take = (score >= 0.9) & (score > best[ids])
        hit = ids[take]
        best[hit] = score[take]
        source[hit] = [a, b]
        vectors[hit] = normalize(first[take] + second[take])
    ids = np.flatnonzero(source[:, 0] >= 0)
    return ids, vectors[ids], source[ids]


def choose(source, target, xyz):
    picked = np.full(len(source), -1, int)
    distance = np.full(len(source), np.inf)
    if len(target) < 2:
        return picked, distance
    for first in range(0, len(source), 64):
        # Squared Euclidean distance between normalized features.
        block = slice(first, first + 64)
        costs = np.maximum(2 - 2 * (source[block] @ target.T), 0)
        idx = costs.argmin(1)
        cost = costs[np.arange(len(idx)), idx]
        far = cdist(xyz[idx], xyz) > 0.02
        runner = np.where(far, costs, np.inf).min(1)
        ok = (cost <= 0.2) & np.isfinite(runner) & (cost < 0.7**2 * runner)
        picked[block] = np.where(ok, idx, -1)
        distance[block] = cost
    return picked, distance


def match_native_tiles(banks, members, actions=None):
    ids = [np.flatnonzero(np.isin(bank[1], members)) for bank in banks]
    first, second = [(x[i], d[i]) for (x, _, d), i in zip(banks, ids, strict=True)]
    forward, cost = choose(first[1], second[1], second[0])
    reverse, _ = choose(second[1], first[1], first[0])
    a = np.flatnonzero(forward >= 0)
    a = a[reverse[forward[a]] == a]
    b = forward[a]
    pairs = np.column_stack((ids[0][a], ids[1][b]))
    points = np.stack((first[0][a], second[0][b]), axis=1)
    owners = np.stack(
        [bank[1][p] for bank, p in zip(banks, pairs.T, strict=True)], axis=1
    )
    used = distinct(
        np.rint(points / 0.008).astype(int), np.argsort(cost[a], kind="stable")
    )
    cells = evaluate(points[used], owners[used], members, actions)
    return dict(pairs=pairs[used].tolist(), reciprocal=len(a), cells=cells)


class NativeTiles(ObservedPivot):
    def prepare(self, pair, patches, keep):
        base = super().prepare(pair, patches, keep)
        assert (
            sha256(pair.cfg.path("siglip_model") / "model.safetensors") == SIGLIP_SHA256
        )
        encoder = SemanticEncoder(pair.cfg, sam=False)
        width = encoder.model.config.vision_config.hidden_size
        surfaces = self.unions(list(patches[0]))
        self.banks = {}
        records = {}
        for s, parts in enumerate(patches):
            tree = cKDTree(np.vstack(list(parts.values())))
            labels = np.repeat(list(parts), [len(x) for x in parts.values()])
            for f in (0, 1):
                xyz = grid_points(surfaces[s, f][:, :3], 0.02)
                owners = labels[tree.query(xyz)[1]]
                observations, cameras = [], []
                for i, frame in enumerate(pair.selected("train", s)):
                    if i % 2 != f or frame.key not in keep:
                        continue
                    ids, features, tiles = describe_view(
                        xyz, read_view(frame, pair.cfg), encoder
                    )
                    observations.append((ids, features))
                    cameras.append(dict(key=frame.key, visible=len(ids), tiles=tiles))
                ids, features, witnesses = witnessed(xyz, observations, width)
                self.banks[s, f] = (xyz[ids], owners[ids], features)
                records[f"{s}/{f}"] = dict(
                    total=len(xyz),
                    indices=ids.tolist(),
                    xyz=xyz[ids].tolist(),
                    owners=owners[ids].tolist(),
                    witnesses=witnesses.tolist(),
                    cameras=cameras,
                    sha256=hashlib.sha256(features.tobytes()).hexdigest(),
                )
        self.identity = {j: self.controls_for([j]) for j in patches[0]}
        return dict(
            **base,
            banks=records,
            tile_controls=self.identity,
            weight_sha256=SIGLIP_SHA256,
        )

    def controls_for(self, members):
        return [
            match_native_tiles([self.banks[s, 0], self.banks[s, 1]], members)
            for s in (0, 1)
        ]

    def compare(self, pair, patches, tables, members, keep):
        controls = self.controls_for(members)
        checks = controls + [r for j in members for r in self.identity[j]]
        ok = (
            all(self.single[j]["passed"] for j in members)
            and self.controls(members, self.unions(members))["passed"]
        )
        ok &= all(
            len(row["pairs"]) >= 8 and all(c["identity_ok"] for c in row["cells"])
            for row in checks
        )
        actions = [table[j] for table in tables for j in members] + [IDENTITY]
        folds = [
            match_native_tiles([self.banks[0, f], self.banks[1, f]], members, actions)
            for f in (0, 1)
        ]
        winners = [
            j
            for i, j in enumerate(members)
            if all(
                len(r["pairs"]) >= 8
                and all(c["span"] and passes(c["scores"][i]) for c in r["cells"])
                for r in folds
            )
        ]
        return dict(
            controls=controls,
            identity_ok=ok,
            folds=folds,
            direct=winners,
            eligible=winners if ok else [],
        )


def first_choices(src, dst, positions):
    choices = np.full(len(src), -1, int)
    ratios = np.full(len(src), np.inf)
    if len(dst) < 2:
        return choices, ratios
    for begin in range(0, len(src), 256):
        costs = (2 - 2 * (src[begin : begin + 256] @ dst.T)).clamp_min_(0)
        best, index = costs.min(dim=1)
        rows = torch.nonzero(best <= 0.2).flatten()
        if not len(rows):
            continue
        centers = positions[index[rows]]
        far = (
            torch.cdist(centers, positions, compute_mode="donot_use_mm_for_euclid_dist")
            > 0.02
        )
        second = costs[rows].masked_fill_(~far, torch.inf).amin(dim=1)
        passed = torch.isfinite(second) & (best[rows] < 0.49 * second)
        rows = rows[passed]
        ids = begin + rows.cpu().numpy()
        choices[ids] = index[rows].cpu().numpy()
        ratios[ids] = torch.sqrt(best[rows] / second[passed]).cpu().numpy()
    return choices, ratios


def raw_matches(banks, members, device):
    sides = []
    for xyz, labels, observations in banks:
        views = []
        for ids, features in observations:
            take = np.isin(labels[ids], members)
            indices = ids[take]
            views.append(
                (
                    indices,
                    torch.as_tensor(features[take], device=device),
                    torch.as_tensor(xyz[indices], dtype=torch.float64, device=device),
                )
            )
        sides.append(views)
    rows = []
    for (a, first), (b, second) in product(enumerate(sides[0]), enumerate(sides[1])):
        ia, da, xa = first
        ib, db, xb = second
        lf, lr = first_choices(da, db, xb)
        rt, rr = first_choices(db, da, xa)
        i = np.flatnonzero(lf >= 0)
        i = i[rt[lf[i]] == i]
        for m, n in zip(i, lf[i], strict=True):
            rows.append([int(ia[m]), int(ib[n]), a, b, float(lr[m]), float(rr[n])])
    return rows


def corroborate(raw, xyz):
    if not raw:
        return []
    pairs = np.array([r[:2] for r in raw], int)
    points = np.stack(
        [side[idx] for side, idx in zip(xyz, pairs.T, strict=True)], axis=1
    )
    unique, inv = np.unique(pairs, axis=0, return_inverse=True)
    unique_points = np.column_stack(
        [side[idx] for side, idx in zip(xyz, unique.T, strict=True)]
    )
    tree = cKDTree(unique_points)
    groups = [[] for _ in unique]
    for i, group in enumerate(inv):
        groups[group].append(i)

    def key(i):
        return max(raw[i][4:]), *raw[i][:4]

    partners = {}
    for group, indices in enumerate(groups):
        possible = tree.query_ball_point(
            unique_points[group], np.nextafter(0.02, np.inf), p=np.inf
        )
        candidates = [
            j
            for g in possible
            if np.linalg.norm(
                (unique_points[g] - unique_points[group]).reshape(2, 3), axis=1
            ).max()
            <= 0.02
            for j in groups[g]
        ]
        ranked = sorted(candidates, key=key)
        for i in indices:
            for j in ranked:
                if raw[i][2] != raw[j][2] and raw[i][3] != raw[j][3]:
                    scores = sorted((key(i)[0], key(j)[0]))
                    rank = (scores[1], scores[0], *raw[i][:4], *raw[j][:4])
                    partners[i] = (rank, j)
                    break
    order = sorted(partners, key=lambda i: partners[i][0])
    accepted = distinct(np.rint(points / 0.008).astype(int), order)
    return [[int(i), partners[i][1]] for i in accepted]


def match_camera_tiles(banks, members, device, actions=None):
    raw = raw_matches(banks, members, device)
    witnesses = corroborate(raw, [b[0] for b in banks])
    tracks = np.array([raw[i][:2] for i, _ in witnesses], int).reshape(-1, 2)
    points = np.stack(
        [b[0][idx] for b, idx in zip(banks, tracks.T, strict=True)], axis=1
    )
    labels = np.stack(
        [b[1][idx] for b, idx in zip(banks, tracks.T, strict=True)], axis=1
    )
    return dict(
        raw=raw, witnesses=witnesses, cells=evaluate(points, labels, members, actions)
    )


class ViewPairTiles(ObservedPivot):
    def __init__(self, parent):
        self.parent = parent

    def prepare(self, pair, patches, keep):
        base = super().prepare(pair, patches, keep)
        assert (
            sha256(pair.cfg.path("siglip_model") / "model.safetensors")
            == self.parent["weight_sha256"]
            == SIGLIP_SHA256
        )
        self.device = pair.cfg.device
        encoder = SemanticEncoder(pair.cfg, sam=False)
        surfaces = self.unions(list(patches[0]))
        records = {}
        self.banks = {}
        for s, parts in enumerate(patches):
            tree = cKDTree(np.vstack(list(parts.values())))
            labels = np.repeat(list(parts), [len(p) for p in parts.values()])
            for f in (0, 1):
                xyz = grid_points(surfaces[s, f][:, :3], 0.02)
                owner = labels[tree.query(xyz)[1]]
                frames = [
                    v
                    for i, v in enumerate(pair.selected("train", s))
                    if i % 2 == f and v.key in keep
                ]
                parent = self.parent["banks"][f"{s}/{f}"]
                assert len(xyz) == parent["total"]
                observations = []
                for frame, rec in zip(frames, parent["cameras"], strict=True):
                    ids, features, tiles = describe_view(
                        xyz, read_view(frame, pair.cfg), encoder
                    )
                    assert (frame.key, len(ids), tiles) == (
                        rec["key"],
                        rec["visible"],
                        rec["tiles"],
                    )
                    observations.append((ids, features))
                self.banks[s, f] = xyz, owner, observations
                records[f"{s}/{f}"] = dict(
                    xyz=xyz.tolist(), owners=owner.tolist(), cameras=parent["cameras"]
                )
        del encoder
        self.controls_by_member = {j: self.same([j]) for j in patches[0]}
        return dict(
            **base,
            banks=records,
            view_controls=self.controls_by_member,
            weight_sha256=SIGLIP_SHA256,
        )

    def same(self, members):
        return [
            match_camera_tiles(
                [self.banks[s, 0], self.banks[s, 1]], members, self.device
            )
            for s in (0, 1)
        ]

    def compare(self, pair, patches, tables, members, keep):
        controls = self.same(members)
        all_controls = controls + [
            r for j in members for r in self.controls_by_member[j]
        ]
        stable = all(
            len(r["witnesses"]) >= 8 and all(c["identity_ok"] for c in r["cells"])
            for r in all_controls
        )
        stable &= (
            all(self.single[j]["passed"] for j in members)
            and self.controls(members, self.unions(members))["passed"]
        )
        actions = [tab[j] for tab in tables for j in members] + [IDENTITY]
        folds = [
            match_camera_tiles(
                [self.banks[0, f], self.banks[1, f]], members, self.device, actions
            )
            for f in (0, 1)
        ]
        direct = [
            j
            for i, j in enumerate(members)
            if all(
                len(r["witnesses"]) >= 8
                and all(c["span"] and passes(c["scores"][i]) for c in r["cells"])
                for r in folds
            )
        ]
        return dict(
            controls=controls,
            identity_ok=stable,
            folds=folds,
            direct=direct,
            eligible=direct if stable else [],
        )


def pack(bank, members, device):
    xyz, labels, views = bank
    count = np.zeros(len(xyz), int)
    for ids, _ in views:
        count[ids] += 1
    ids = np.flatnonzero((count >= 2) & np.isin(labels, members))
    cameras = []
    descriptors = []
    masks = []
    for camera, (indices, features) in enumerate(views):
        _, target, source = np.intersect1d(
            ids, indices, assume_unique=True, return_indices=True
        )
        if len(target):
            values = np.zeros((len(ids), features.shape[1]), np.float32)
            valid = np.zeros(len(ids), bool)
            values[target] = features[source]
            valid[target] = True
            cameras.append(camera)
            descriptors.append(values)
            masks.append(valid)
    return (
        ids,
        cameras,
        torch.as_tensor(np.asarray(descriptors), device=device),
        torch.as_tensor(np.asarray(masks), device=device),
    )


def two_view(scores):
    # The globally best edge either participates or the two selected edges
    # can be chosen in its row and column. Otherwise the best edge can replace one.
    top, cols = scores.topk(2, dim=1)
    best_row = top[:, 0].argmax(0, keepdim=True)
    best_col = cols[:, 0].gather(0, best_row)[0]
    different_row = (
        torch.arange(scores.shape[0], device=scores.device)[:, None, None] != best_row
    )
    other_col = torch.where(cols[:, 0] == best_col, top[:, 1], top[:, 0])
    independent = other_col.masked_fill(~different_row, -torch.inf).amax(0)
    in_col = scores.gather(1, best_col[None, None].expand(scores.shape[0], 1, -1, -1))[
        :, 0
    ]
    cross = torch.minimum(
        top[:, 1].gather(0, best_row)[0],
        in_col.masked_fill(~different_row, -torch.inf).amax(0),
    )
    return torch.maximum(independent, cross)


@torch.inference_mode()
def matrix(left, right):
    first, second = left[2], right[2]
    result = np.empty((len(left[0]), len(right[0])), np.float32)
    if not result.size:
        return result
    for i in range(0, len(result), 128):
        a = first[:, i : i + 128].contiguous()
        av = left[3][:, i : i + 128]
        for j in range(0, result.shape[1], 384):
            b = second[:, j : j + 384].contiguous()
            bv = right[3][:, j : j + 384]
            score = (
                (a.flatten(0, 1) @ b.flatten(0, 1).T)
                .reshape(len(a), a.shape[1], len(b), b.shape[1])
                .transpose(1, 2)
            )
            score.masked_fill_(~av[:, None, :, None], -torch.inf)
            score.masked_fill_(~bv[None, :, None, :], -torch.inf)
            result[i : i + 128, j : j + 384] = two_view(score).cpu().numpy()
    return result


def edges(values):
    best = None
    for a, b in combinations(range(len(values)), 2):
        for u, v in product(range(values.shape[1]), repeat=2):
            if u != v:
                score = min(values[a, u], values[b, v])
                key = (-score, a, u, b, v)
                if best is None or key < best:
                    best = key
    return best


def choices(scores, target):
    indices = np.full(len(scores), -1, int)
    ratios = np.full(len(scores), np.inf)
    if len(target) < 2:
        return indices, ratios
    for i, row in enumerate(scores):
        j = int(row.argmax())
        best = max(0.0, 2 - 2 * float(row[j]))
        if best > 0.2:
            continue
        far = np.linalg.norm(target - target[j], axis=1) > 0.02
        if far.any():
            runner = max(0.0, 2 - 2 * float(row[far].max()))
            if best < 0.49 * runner:
                indices[i] = j
                ratios[i] = np.sqrt(best / runner)
    return indices, ratios


def witness(left, right, i, j):
    feat = [
        side[2][:, idx].cpu().numpy().astype(float)
        for side, idx in ((left, i), (right, j))
    ]
    vals = feat[0] @ feat[1].T
    vals[~left[3][:, i].cpu().numpy(), :] = -np.inf
    vals[:, ~right[3][:, j].cpu().numpy()] = -np.inf
    negative, a, u, b, v = edges(vals)
    return [
        left[1][a],
        right[1][u],
        left[1][b],
        right[1][v],
        float(vals[a, u]),
        float(vals[b, v]),
    ], -negative


def match_surface_similarity(banks, members, device, actions=None):
    left, right = [pack(bank, members, device) for bank in banks]
    scores = matrix(left, right)
    xyz = [bank[0][side[0]] for bank, side in zip(banks, (left, right), strict=True)]
    forward, r0 = choices(scores, xyz[1])
    backward, r1 = choices(scores.T, xyz[0])
    source = np.flatnonzero(forward >= 0)
    source = source[backward[forward[source]] == source]
    target = forward[source]
    points = np.stack((xyz[0][source], xyz[1][target]), axis=1)
    order = np.argsort(np.maximum(r0[source], r1[target]), kind="stable")
    keep = distinct(np.rint(points / 0.008).astype(int), order)
    rows = []
    for k in keep:
        i, j = source[k], target[k]
        cams, best = witness(left, right, i, j)
        assert abs(best - scores[i, j]) < 1e-5
        rows.append(
            [int(left[0][i]), int(right[0][j]), *cams, float(r0[i]), float(r1[j])]
        )
    labels = np.column_stack(
        (banks[0][1][left[0][source]], banks[1][1][right[0][target]])
    )
    return dict(
        reciprocal=len(source),
        pairs=rows,
        cells=evaluate(points[keep], labels[keep], members, actions),
    )


class Similarity(ViewPairTiles):
    def same(self, members):
        return [
            match_surface_similarity(
                [self.banks[s, 0], self.banks[s, 1]], members, self.device
            )
            for s in (0, 1)
        ]

    def compare(self, pair, patches, tables, members, keep):
        controls = self.same(members)
        all_controls = controls + [
            r for j in members for r in self.controls_by_member[j]
        ]
        stable = all(
            len(r["pairs"]) >= 8 and all(c["identity_ok"] for c in r["cells"])
            for r in all_controls
        )
        stable &= (
            all(self.single[j]["passed"] for j in members)
            and self.controls(members, self.unions(members))["passed"]
        )
        actions = [t[j] for t in tables for j in members] + [IDENTITY]
        folds = [
            match_surface_similarity(
                [self.banks[0, f], self.banks[1, f]], members, self.device, actions
            )
            for f in (0, 1)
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
        return dict(
            controls=controls,
            identity_ok=stable,
            folds=folds,
            direct=direct,
            eligible=direct if stable else [],
        )


SAM_SHA256 = "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38"


def sample_features(pyramid, uv, image_shape):
    height, width = image_shape
    coordinates = 2 * (uv + 0.5) / np.array([width, height]) - 1
    grid = torch.as_tensor(
        coordinates, dtype=torch.float32, device=pyramid[0].device
    ).reshape(1, -1, 1, 2)
    levels = []
    for layer in pyramid[:2]:
        centered = layer - layer.mean(dim=(2, 3), keepdim=True)
        samples = F.grid_sample(
            centered, grid, padding_mode="border", align_corners=False
        )
        levels.append(F.normalize(samples[0, :, :, 0].T, dim=1))
    return F.normalize(torch.cat(levels, dim=1), dim=1).contiguous().cpu().numpy()


class FullFrameFeatures(Similarity):
    @torch.inference_mode()
    def prepare(self, pair, patches, keep):
        metadata = ObservedPivot.prepare(self, pair, patches, keep)
        cfg = pair.cfg
        assert sha256(cfg.path("sam_checkpoint")) == SAM_SHA256
        self.device = cfg.device
        model = build_sam2(
            cfg.sam_config,
            str(cfg.path("sam_checkpoint")),
            device=cfg.device,
            apply_postprocessing=False,
        )
        transform = SAM2Transforms(model.image_size, mask_threshold=0.0)
        records = self.parent["banks"]
        self.banks = {}
        summaries = {}
        for state, fold in self.pixels:
            key = f"{state}/{fold}"
            xyz = np.asarray(records[key]["xyz"], dtype=float).reshape(-1, 3)
            owners = np.asarray(records[key]["owners"], dtype=int)
            cameras = records[key]["cameras"]
            frames = [
                frame
                for i, frame in enumerate(pair.selected("train", state))
                if i % 2 == fold and frame.key in keep
            ]
            observations = []
            summaries[key] = []
            for frame, camera in zip(frames, cameras, strict=True):
                view = read_view(frame, cfg)
                ids, uv = project(xyz, view)
                assert (frame.key, len(ids)) == (camera["key"], camera["visible"])
                image = transform(view["rgb"].copy())[None].to(self.device)
                layers = model.image_encoder(image)["backbone_fpn"]
                features = sample_features(layers, uv, view["depth"].shape)
                assert np.isfinite(features).all()
                observations.append((ids, features))
                summaries[key].append(
                    dict(
                        key=frame.key,
                        levels=[list(t.shape[1:]) for t in layers[:2]],
                        indices_sha256=hashlib.sha256(
                            ids.astype("<i8").tobytes()
                        ).hexdigest(),
                        features_sha256=hashlib.sha256(
                            features.astype("<f4").tobytes()
                        ).hexdigest(),
                    )
                )
            self.banks[state, fold] = xyz, owners, observations
        del model
        self.controls_by_member = {j: self.same([j]) for j in patches[0]}
        return dict(
            **metadata,
            banks=records,
            camera_features=summaries,
            weight_sha256=SAM_SHA256,
            view_controls=self.controls_by_member,
        )


def axes_for(planes):
    if any(p is None for p in planes):
        return None
    axis = np.cross(planes[0][1], planes[1][1])
    norm = np.linalg.norm(axis)
    return axis / norm if norm >= 0.2 else None


def permitted(points, planes, axes):
    x, y = points
    if any(p is None for p in planes) or any(axis is None for axis in axes):
        return np.zeros((len(x), len(y)), bool)
    heights = [
        np.abs((p - center) @ normal)
        for p, (center, normal) in zip(points, planes, strict=True)
    ]
    square = (heights[0][:, None] - heights[1]) ** 2
    axial = np.zeros_like(square)
    for axis in axes:
        axial = np.maximum(axial, np.abs((x @ axis)[:, None] - y @ axis))
    return square + axial**2 <= 0.02**2


def closest(scores, points):
    indices = np.full(len(scores), -1, int)
    ratios = np.full(len(scores), np.inf)
    if len(points) < 2:
        return indices, ratios
    for i, row in enumerate(scores):
        j = int(row.argmax())
        if row[j] < 0.9:
            continue
        alt = (np.linalg.norm(points - points[j], axis=1) > 0.02) & np.isfinite(row)
        if not alt.any():
            continue
        first = max(0.0, 2 - 2 * float(row[j]))
        second = max(0.0, 2 - 2 * float(row[alt].max()))
        if first < 0.49 * second:
            indices[i] = j
            ratios[i] = np.sqrt(first / second)
    return indices, ratios


def search(banks, members, device, planes, axes, actions=None):
    left, right = [pack(b, members, device) for b in banks]
    x, y = [b[0][side[0]] for b, side in zip(banks, (left, right), strict=True)]
    valid = permitted((x, y), planes, axes)
    pairs = []
    reciprocal = 0
    if valid.any():
        scores = matrix(left, right)
        scores[~valid] = -np.inf
        forward, rf = closest(scores, y)
        reverse, rr = closest(scores.T, x)
        source = np.flatnonzero(forward >= 0)
        source = source[reverse[forward[source]] == source]
        target = forward[source]
        reciprocal = len(source)
        order = np.argsort(np.maximum(rf[source], rr[target]), kind="stable")
        voxels = np.rint(np.stack([x[source], y[target]], axis=1) / 0.008).astype(int)
        for k in distinct(voxels, order):
            i, j = source[k], target[k]
            cameras, similarity = witness(left, right, i, j)
            assert abs(similarity - scores[i, j]) < 1e-5
            pairs.append(
                [
                    int(left[0][i]),
                    int(right[0][j]),
                    *cameras,
                    float(rf[i]),
                    float(rr[j]),
                ]
            )
    indices = np.asarray([p[:2] for p in pairs], int).reshape(-1, 2)
    xyz = np.stack([b[0][idx] for b, idx in zip(banks, indices.T)], axis=1)
    owners = np.column_stack([b[1][idx] for b, idx in zip(banks, indices.T)])
    return dict(
        admissible=int(valid.sum()),
        reciprocal=reciprocal,
        pairs=pairs,
        cells=evaluate(xyz, owners, members, actions),
    )


class Strips(FullFrameFeatures):
    def geometry(self, members):
        planes = {}
        for key, (xyz, labels, _) in self.banks.items():
            p = _dominant_plane(xyz[np.isin(labels, members)])
            planes[key] = (p[2], p[3]) if p is not None else None
        axes = [axes_for([planes[s, f] for s in (0, 1)]) for f in (0, 1)]
        return planes, axes

    def same(self, members):
        planes, axes = self.geometry(members)
        return [
            search(
                [self.banks[s, f] for f in (0, 1)],
                members,
                self.device,
                [planes[s, f] for f in (0, 1)],
                axes,
            )
            for s in (0, 1)
        ]

    def compare(self, pair, patches, tables, members, keep):
        planes, axes = self.geometry(members)
        controls = self.same(members)
        checks = controls + [row for j in members for row in self.controls_by_member[j]]
        identity = all(
            len(row["pairs"]) >= 8 and all(c["identity_ok"] for c in row["cells"])
            for row in checks
        )
        identity &= (
            all(self.single[j]["passed"] for j in members)
            and self.controls(members, self.unions(members))["passed"]
        )
        actions = [t[j] for t in tables for j in members] + [IDENTITY]
        folds = [
            search(
                [self.banks[s, f] for s in (0, 1)],
                members,
                self.device,
                [planes[s, f] for s in (0, 1)],
                [axes[f]],
                actions,
            )
            for f in (0, 1)
        ]
        direct = [
            j
            for i, j in enumerate(members)
            if all(
                len(row["pairs"]) >= 8
                and all(c["span"] and passes(c["scores"][i]) for c in row["cells"])
                for row in folds
            )
        ]
        return dict(
            axes=[a.tolist() if a is not None else None for a in axes],
            controls=controls,
            folds=folds,
            identity_ok=identity,
            direct=direct,
            eligible=direct if identity else [],
        )
