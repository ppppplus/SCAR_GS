"""Match LoFTR crops, member views, and depth-masked member views."""

import hashlib
import os
from copy import deepcopy
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from scargs.config import LOFTR_SHA256, LOFTR_WEIGHTS, ROOT
from scargs.pipeline import sha256

from .classical_matches import distinct
from .learned_features import project
from .local_features import evaluate, read_view
from .view_controls import IDENTITY, ObservedPivot, passes


def load_model(device):
    from kornia.feature import LoFTR
    from kornia.feature.loftr.loftr import default_cfg

    weights = Path(os.environ.get("SCARGS_LOFTR_WEIGHTS", LOFTR_WEIGHTS)).expanduser()
    if not weights.is_absolute():
        weights = ROOT / weights
    if not weights.is_file() or sha256(weights) != LOFTR_SHA256:
        raise ValueError(
            f"LoFTR weights missing or invalid: {weights}. Run scripts/download_models.py."
        )
    config = deepcopy(default_cfg)
    config["coarse"]["temp_bug_fix"] = True
    model = LoFTR(pretrained=None, config=config)
    model.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
    )
    return model.to(device).eval()


def crop(view, centers):
    _, uv = project(centers, view)
    if not len(uv):
        return None
    pixels = np.rint(uv).astype(int)
    lo, hi = pixels.min(0), pixels.max(0) + 1
    margin = max(16, int(np.ceil((hi - lo).max() / 8)))
    lo = np.maximum(0, lo - margin)
    hi = np.minimum(view["depth"].shape[::-1], hi + margin)
    shape = hi - lo
    size = np.maximum(1, np.rint(60 * shape / shape.max()).astype(int)) * 8
    gray = cv2.cvtColor(view["rgb"][lo[1] : hi[1], lo[0] : hi[0]], cv2.COLOR_RGB2GRAY)
    image = cv2.resize(gray, tuple(size), interpolation=cv2.INTER_LINEAR)
    return dict(
        view=view,
        image=image,
        origin=lo,
        scale=shape / size,
        box=[*lo.tolist(), *hi.tolist()],
        size=size.tolist(),
    )


def camera_pairs(sides):
    left, right = sides
    if not left or not right:
        return []

    def metric(a, b):
        delta = a["view"]["pose"] - b["view"]["pose"]
        return np.linalg.norm(delta[:3, 3]) + np.linalg.norm(delta[:3, :3])

    costs = np.array([[metric(a, b) for b in right] for a in left])
    pairs = {
        (i, int(j))
        for i, row in enumerate(costs)
        for j in np.argsort(row, kind="stable")[:3]
    }
    pairs.update(
        (int(i), j)
        for j, col in enumerate(costs.T)
        for i in np.argsort(col, kind="stable")[:3]
    )
    return sorted(pairs)


@torch.inference_mode()
def predict(model, images):
    device = next(model.parameters()).device
    inputs = {
        f"image{s}": torch.as_tensor(im, device=device).float()[None, None] / 255
        for s, im in enumerate(images)
    }
    output = model(inputs)
    return [output[k].cpu().numpy() for k in ("keypoints0", "keypoints1", "confidence")]


def lift(uv, patch, tree, owners, members):
    view = patch["view"]
    pixel = np.rint((uv + 0.5) * patch["scale"] + patch["origin"] - 0.5).astype(int)
    shape = np.array(view["depth"].shape[::-1])
    valid = ((pixel >= 0) & (pixel < shape)).all(axis=1)
    u, v = np.clip(pixel, 0, shape - 1).T
    z = view["depth"][v, u]
    rays = np.column_stack((u, v, np.ones(len(z)))) @ np.linalg.inv(view["k"]).T
    xyz = (rays * z[:, None]) @ view["pose"][:3, :3].T + view["pose"][:3, 3]
    distance, ids = tree.query(xyz)
    labels = owners[ids]
    valid &= (
        (z > view["clip"][0])
        & (z < view["clip"][1])
        & (distance <= 0.04)
        & np.isin(labels, members)
    )
    return valid, pixel, xyz, labels


def corroborated(xyz, cameras, confidence):
    if not len(xyz):
        return []
    tree = cKDTree(xyz.reshape(-1, 6))
    witnesses = {}
    for i, p in enumerate(xyz):
        near = np.array(
            tree.query_ball_point(p.ravel(), np.nextafter(0.02, np.inf), p=np.inf), int
        )
        near = near[(cameras[near] != cameras[i]).all(1)]
        good = near[(np.linalg.norm(xyz[near] - p, axis=2) <= 0.02).all(1)]
        if len(good):
            j = int(good[np.lexsort((good, -confidence[good]))[0]])
            witnesses[i] = j

    def priority(i):
        j = witnesses[i]
        a, b = sorted((confidence[i], confidence[j]))
        return -a, -b, i, j

    keep = distinct(np.rint(xyz / 0.008).astype(int), sorted(witnesses, key=priority))
    return [[int(i), witnesses[i]] for i in keep]


class ImagePairs(ObservedPivot):
    def prepare(self, pair, patches, keep):
        base = super().prepare(pair, patches, keep)
        self.model = load_model(pair.cfg.device)
        self.views = {
            (s, f): [
                read_view(fr, pair.cfg)
                for i, fr in enumerate(pair.selected("train", s))
                if i % 2 == f and fr.key in keep
            ]
            for s, f in self.pixels
        }
        self.patches = patches
        self.trees = [cKDTree(np.vstack(list(parts.values()))) for parts in patches]
        self.owners = [
            np.repeat(list(parts), [len(x) for x in parts.values()])
            for parts in patches
        ]
        self.controls_by_member = {
            j: [self.match([(s, 0), (s, 1)], [j]) for s in (0, 1)] for j in patches[0]
        }
        return dict(
            **base, view_controls=self.controls_by_member, weight_sha256=LOFTR_SHA256
        )

    def match(self, keys, members, actions=None):
        sides = []
        for s, f in keys:
            centers = np.vstack([self.patches[s][j] for j in members])
            options = [crop(view, centers) for view in self.views[s, f]]
            sides.append([p for p in options if p is not None])
        views = [
            [dict(key=p["view"]["key"], box=p["box"], size=p["size"]) for p in side]
            for side in sides
        ]
        records = []
        for a, b in camera_pairs(sides):
            crops = [sides[0][a], sides[1][b]]
            src, dst, conf = predict(self.model, [p["image"] for p in crops])
            lifts = [
                lift(uv, p, self.trees[s], self.owners[s], members)
                for uv, p, (s, _) in zip((src, dst), crops, keys, strict=True)
            ]
            mask = lifts[0][0] & lifts[1][0]
            records.append(
                dict(
                    cameras=[a, b],
                    count=len(conf),
                    confidence=conf[mask].tolist(),
                    pixels=np.stack([x[1][mask] for x in lifts], axis=1).tolist(),
                    xyz=np.stack([x[2][mask] for x in lifts], axis=1).tolist(),
                    owners=np.stack([x[3][mask] for x in lifts], axis=1).tolist(),
                )
            )
        xyz = np.array([x for r in records for x in r["xyz"]]).reshape(-1, 2, 3)
        cams = np.array([r["cameras"] for r in records for _ in r["xyz"]], int).reshape(
            -1, 2
        )
        labels = np.array([o for r in records for o in r["owners"]], int).reshape(-1, 2)
        conf = np.array([c for r in records for c in r["confidence"]])
        witnesses = corroborated(xyz, cams, conf)
        indices = [i for i, _ in witnesses]
        cells = evaluate(xyz[indices], labels[indices], members, actions)
        return dict(views=views, records=records, witnesses=witnesses, cells=cells)

    def compare(self, pair, patches, tables, members, keep):
        controls = [self.match([(s, 0), (s, 1)], members) for s in (0, 1)]
        checks = controls + [r for j in members for r in self.controls_by_member[j]]
        stable = all(
            len(r["witnesses"]) >= 8 and all(c["identity_ok"] for c in r["cells"])
            for r in checks
        )
        stable &= (
            all(self.single[j]["passed"] for j in members)
            and self.controls(members, self.unions(members))["passed"]
        )
        actions = [table[j] for table in tables for j in members] + [IDENTITY]
        folds = [self.match([(0, f), (1, f)], members, actions) for f in (0, 1)]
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
            folds=folds,
            identity_ok=stable,
            direct=direct,
            eligible=direct if stable else [],
        )


class MemberViews(ImagePairs):
    def __init__(self):
        self.crops = {}
        self.observations = {}

    def member_crops(self, key, member):
        if (key, member) not in self.crops:
            visible = []
            for camera, view in enumerate(self.views[key]):
                patch = crop(view, self.patches[key[0]][member])
                if patch is not None:
                    visible.append((camera, patch))
            self.crops[key, member] = visible
        return self.crops[key, member]

    def predict_pair(self, a, b):
        return predict(self.model, [a["image"], b["image"]])

    def observe(self, keys, members):
        name = "/".join(
            str(value)
            for key, member in zip(keys, members, strict=True)
            for value in (*key, member)
        )
        if name in self.observations:
            return name
        sides = [
            self.member_crops(key, j) for key, j in zip(keys, members, strict=True)
        ]
        views = [
            [
                dict(camera=camera, key=p["view"]["key"], box=p["box"], size=p["size"])
                for camera, p in side
            ]
            for side in sides
        ]
        records = []
        for (i, a), (j, b) in product(*sides):
            left, right, confidence = self.predict_pair(a, b)
            endpoints = [
                lift(uv, patch, self.trees[s], self.owners[s], [member])
                for uv, patch, (s, _), member in zip(
                    (left, right), (a, b), keys, members, strict=True
                )
            ]
            valid = endpoints[0][0] & endpoints[1][0]
            records.append(
                dict(
                    cameras=[i, j],
                    count=len(confidence),
                    confidence=confidence[valid].tolist(),
                    pixels=np.stack([v[1][valid] for v in endpoints], axis=1).tolist(),
                    xyz=np.stack([v[2][valid] for v in endpoints], axis=1).tolist(),
                )
            )
        self.observations[name] = dict(
            members=list(members), views=views, records=records
        )
        return name

    def match(self, keys, members, actions=None):
        names = [self.observe(keys, pair) for pair in product(members, repeat=2)]
        positions, cameras, labels, confidence = [], [], [], []
        for name in names:
            observation = self.observations[name]
            for record in observation["records"]:
                count = len(record["xyz"])
                positions.extend(record["xyz"])
                cameras.extend([record["cameras"]] * count)
                labels.extend([observation["members"]] * count)
                confidence.extend(record["confidence"])
        xyz = np.array(positions).reshape(-1, 2, 3)
        owners = np.array(labels, int).reshape(-1, 2)
        witnesses = corroborated(
            xyz, np.array(cameras, int).reshape(-1, 2), np.array(confidence)
        )
        chosen = [i for i, _ in witnesses]
        return dict(
            sources=names,
            witnesses=witnesses,
            cells=evaluate(xyz[chosen], owners[chosen], members, actions),
        )


@torch.inference_mode()
def masked_pair(model, patches):
    if any(not p["mask"].any() for p in patches):
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    inputs = {}
    device = next(model.parameters()).device
    for s, patch in enumerate(patches):
        inputs[f"image{s}"] = (
            torch.as_tensor(patch["image"], device=device).float()[None, None] / 255
        )
        inputs[f"mask{s}"] = torch.as_tensor(patch["mask"], device=device).float()[None]
    out = model(inputs)
    return tuple(
        out[k].cpu().numpy() for k in ("keypoints0", "keypoints1", "confidence")
    )


class DepthMaskedViews(MemberViews):
    def __init__(self):
        super().__init__()
        self.mask_records = {}

    def member_crops(self, key, member):
        crops = super().member_crops(key, member)
        for i, p in crops:
            if "mask" in p:
                continue
            h, w = p["image"].shape
            v, u = np.mgrid[:h:8, :w:8]
            uv = np.column_stack((u.ravel(), v.ravel()))
            owned = lift(uv, p, self.trees[key[0]], self.owners[key[0]], [member])[0]
            mask = owned.reshape(u.shape)
            p["mask"] = mask
            self.mask_records["/".join(map(str, (*key, member, i)))] = dict(
                shape=list(mask.shape),
                count=int(mask.sum()),
                sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
            )
        return crops

    def predict_pair(self, a, b):
        return masked_pair(self.model, (a, b))
