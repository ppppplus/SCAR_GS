"""Group nearby candidates and deduplicate training cameras across folds."""

import hashlib
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from scargs.automatic_motion import moving_evidence
from scargs.axis_observations import dq_pose
from scargs.config import SCARConfig
from scargs.data import ScenePair
from scargs.pipeline import sha256
from scargs.region_competition import FIT_TOLERANCE

from . import MEASUREMENT_INPUTS


def connected_groups(neighbors):
    remaining = set(neighbors)
    while remaining:
        stack = [min(remaining)]
        group = set()
        while stack:
            current = stack.pop()
            if current not in group:
                group.add(current)
                stack.extend(neighbors[current] - group)
        remaining -= group
        yield sorted(group)


def comparison(costs, medians, index, rivals):
    gain = costs[..., rivals].min(axis=-1) - costs[..., index]
    residual = medians[..., index]
    if not (np.isfinite(gain).all() and np.isfinite(residual).all()):
        raise ValueError("Non-finite comparison")
    return {
        "min_gain_cm": float(100 * gain.min()),
        "max_median_cm": float(100 * residual.max()),
        "pass": bool(
            (gain > FIT_TOLERANCE).all() and (residual <= FIT_TOLERANCE).all()
        ),
    }


def poses(system):
    result = {}
    for j in torch.where(system["joints.active"])[0].tolist():
        r, t = dq_pose(system["joints.real"][j], system["joints.dual"][j])
        result[j] = {"R": r, "t": t}
    return result


def rgbd_digest(obs):
    digest = hashlib.sha256()
    for key in ("rgb", "depth"):
        image = np.ascontiguousarray(obs[key])
        digest.update(f"{key}:{image.dtype.str}:{image.shape}:".encode())
        digest.update(image.view(np.uint8))
    return digest.hexdigest()


def group_frames(rows):
    neighbors = {i: set() for i in range(len(rows))}
    edges = []
    for i, j in combinations(neighbors, 2):
        a, b = rows[i], rows[j]
        distance = np.linalg.norm(np.subtract(a["center"], b["center"]))
        same_rgbd = a["rgbd_sha256"] == b["rgbd_sha256"]
        if distance <= 0.001 or same_rgbd:
            neighbors[i].add(j)
            neighbors[j].add(i)
            edges.append(
                dict(
                    keys=[a["key"], b["key"]],
                    center_distance_m=float(distance),
                    same_rgbd=same_rgbd,
                )
            )
    groups = list(connected_groups(neighbors))
    return {
        "frames": rows,
        "edges": edges,
        "groups": [[rows[i]["key"] for i in g] for g in groups if len(g) > 1],
        "cross_fold_groups": sum(len({rows[i]["fold"] for i in g}) > 1 for g in groups),
        "retained": [rows[g[0]]["key"] for g in groups],
        "retained_per_fold": [
            sum(rows[g[0]]["fold"] == f for g in groups) for f in (0, 1)
        ],
    }


def measure(root, compare_group, prepare=None):
    names = MEASUREMENT_INPUTS
    files = [(root / name).resolve() for name in names]
    cfg = SCARConfig.load(files[0])
    assert cfg.seed == 42 and cfg.mode == "paper"
    pair = ScenePair(cfg, training_only=True)
    training = {
        p.resolve() for f in pair.selected("train") for p in (f.rgb_path, f.depth_path)
    }
    dataset = cfg.path("dataset").resolve()
    opened = set()

    def guard(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if path.is_relative_to(dataset):
            if path not in training:
                raise ValueError(f"Unexpected dataset input {path}")
            opened.add(str(path))
        elif {"gt", "id_masks", "prim_id_masks", "evaluate", "validate"} & set(
            path.parts
        ) or path.name in {"id2obj.json", "id2prim.json", "obj_states.json"}:
            raise ValueError(f"Unexpected evaluation input {path}")

    sys.addaudithook(guard)
    audit = []
    keep = set()
    for state in (0, 1):
        rows = [
            dict(
                key=f.key,
                fold=i % 2,
                center=f.cv_c2w[:3, 3].tolist(),
                rgbd_sha256=rgbd_digest(pair.read(f.key)),
            )
            for i, f in enumerate(pair.selected("train", state))
        ]
        state_audit = group_frames(rows)
        audit.append(state_audit)
        keep.update(state_audit["retained"])

    checkpoints = [
        torch.load(p, map_location="cpu", mmap=True, weights_only=False)
        for p in files[1:3]
    ]
    assert checkpoints[0]["pipeline"]["stage"] == "joint_init"
    assert (
        checkpoints[1]["pipeline"]["stage"],
        checkpoints[1]["pipeline"]["step"],
    ) == ("physical", 2000)
    initial = checkpoints[0]["system"]
    tables = [poses(c["system"]) for c in checkpoints]
    ids = sorted(tables[0])
    assert ids and ids == sorted(tables[1])
    patches, fractions = [], []
    with np.load(files[3]) as data:
        for s in (0, 1):
            xyz = initial[f"banks.{s}.params.means"].numpy()
            labels = initial[f"banks.{s}.parts"].numpy()
            moving = moving_evidence(data[f"free_{s}"], data[f"surface_{s}"])
            side = {j: xyz[labels == j] for j in ids}
            assert all(len(p) for p in side.values())
            patches.append(side)
            fractions.append({j: float(moving[labels == j].mean()) for j in ids})
    neighbors = {j: set() for j in ids}
    for a, b in combinations(ids, 2):
        if all(
            np.isfinite(cKDTree(s[a]).query(s[b], distance_upper_bound=0.09)[0]).any()
            for s in patches
        ):
            neighbors[a].add(b)
            neighbors[b].add(a)
    extra = {} if prepare is None else prepare(pair, patches, keep)
    results = []
    for members in connected_groups(neighbors):
        group = dict(members=members)
        results.append(group)
        if len(members) == 1:
            group["reason"] = "isolated"
        elif any(len(neighbors[j]) != len(members) - 1 for j in members):
            group["reason"] = "non_clique"
        elif any(side[j] <= 0.5 for side in fractions for j in members):
            group["reason"] = "insufficient_free_space_evidence"
        else:
            group.update(compare_group(pair, patches, tables, members, keep))
    assert opened == {str(p) for p in training}
    return dict(
        run=root.name,
        camera_states=audit,
        groups=results,
        opened=sorted(opened),
        **extra,
        input_sha256={n: sha256(p) for n, p in zip(names, files, strict=True)},
    )
