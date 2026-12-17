"""Measure, consolidate, and lock terminal predictions before reading benchmark GT."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .config import ROOT, SCENES, SCARConfig
from .paper_joints import PaperDQJoints
from .physical_joints import PhysicalJoints
from .pipeline import STAGES, fingerprint, sha256, source_digests, write_json
from .plane_evidence import MEASUREMENT_INPUTS

TRAINING = STAGES[: STAGES.index("evaluate")]
FILES = (
    "config.json",
    "physical/latest.pt",
    "physical/export/estimated_joints.json",
    "alternating/segmentation.npz",
)
SUPPORT = ("reference/latest.pt", "experiment.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def file_digests(root):
    return {name: sha256(root / name) for name in FILES}


def output_root(value):
    base = (ROOT / "outputs").resolve()
    root = (ROOT / Path(value).expanduser()).resolve()
    require(
        base.is_relative_to(ROOT) and root.is_relative_to(base),
        "Unified output root must be inside the repository outputs/ directory",
    )
    return root


def inspect_training(prefix, scene):
    manifest = read(prefix / "pipeline.json")
    stages = manifest["stages"]
    require(
        all(stages.get(name, {}).get("status") == "complete" for name in TRAINING),
        f"Finish training through physical for {scene}",
    )
    settings = manifest["settings"].copy()
    require(
        settings.pop("scene") == scene and settings.get("semantic_frontend"),
        f"Expected a unified semantic run for {scene}",
    )
    cfg = SCARConfig.load(prefix / "config.json")
    require(
        settings["config"] == read(prefix / "config.json"),
        f"Changed training config: {prefix}",
    )
    expected = SCARConfig.load(ROOT / f"configs/paper_strict_{scene}.yaml")
    require(
        (cfg.initial, cfg.target) == (expected.initial, expected.target),
        f"Unexpected observation pair for {scene}",
    )
    require(
        manifest["cold_start"]
        and not manifest["prior_scene_checkpoints"]
        and not manifest["prior_semantic_features"],
        f"Expected cold-start training for {scene}",
    )

    verified = (
        *MEASUREMENT_INPUTS[1:],
        *FILES[2:],
        SUPPORT[0],
        "semantics/provenance.json",
    )
    for name in verified:
        stage, artifact = name.split("/", 1)
        require(
            sha256(prefix / name) == stages[stage]["artifacts"][artifact],
            f"Changed artifact: {prefix / name}",
        )

    provenance = read(prefix / "semantics/provenance.json")
    fields_path = prefix / "semantic_frontend/fields.json"
    fields = read(fields_path)
    require(
        not provenance["external_feature_cache_reused"]
        and fields["source_sha256"] == stages["reference"]["artifacts"]["latest.pt"],
        f"Unexpected semantic provenance for {scene}",
    )
    clip = {
        Path(path).name: digest for path, digest in fields["clip_inputs_sha256"].items()
    }
    require(
        len(clip) == len(fields["clip_inputs_sha256"]) == 4,
        f"Incomplete CLIP provenance for {scene}",
    )
    audits = {}
    for stage in TRAINING:
        paths = sorted((prefix / "audits").glob(f"{stage}_*.json"))
        require(paths, f"Missing audit for {scene}/{stage}")
        for path in paths:
            audit = read(path)
            require(
                not audit["forbidden_reads"]
                and set(audit["observations_opened_in_python"])
                <= manifest["raw_inputs"].keys(),
                f"Unexpected training read: {path}",
            )
            audits[path.name] = sha256(path)
    config = settings.pop("config").copy()
    for key in ("target", "output", "cache"):
        config.pop(key)
    method = fingerprint(
        [
            config,
            settings,
            provenance["pretrained_weights"],
            clip,
            [stages[name]["source_sha256"] for name in TRAINING],
        ]
    )
    inputs = {
        name: sha256(prefix / name)
        for name in (
            *MEASUREMENT_INPUTS,
            *SUPPORT,
            "semantic_frontend/fields.json",
            "pipeline.json",
        )
    }
    return method, inputs, audits


def consolidate(root, prefix, plane):
    bound_files = {name: sha256(prefix / name) for name in MEASUREMENT_INPUTS}
    require(
        plane["run"] == prefix.name and plane["input_sha256"] == bound_files,
        f"Plane evidence does not match training artifacts: {prefix}",
    )
    shutil.copyfile(prefix / "config.json", root / "config.json")
    cfg = SCARConfig.load(root / "config.json")
    assert cfg.seed == 42
    checkpoint = prefix / "physical/latest.pt"
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state, meta = blob["system"], blob["pipeline"]
    assert meta["stage"] == "physical" and meta["step"] == 2000
    active = set(torch.where(state["joints.active"])[0].tolist())
    assert (
        active
        == set(meta["points"])
        == set(torch.where(meta["joint_state"]["active"])[0].tolist())
    )
    members = [j for g in plane["groups"] for j in g["members"]]
    require(
        sorted(members) == sorted(active),
        "Plane groups must partition the active regions",
    )
    merge = {}
    for group in plane["groups"]:
        winners = group.get("eligible", [])
        if len(winners) == 1:
            (winner,) = winners
            require(
                winner in group["members"]
                and group["identity_ok"]
                and group["surface_cells"],
                "A merge requires a unique member with identity controls and surface evidence",
            )
            merge.update({j: winner for j in group["members"] if j != winner})
    for side in (0, 1):
        parts = state[f"banks.{side}.parts"]
        for old, winner in merge.items():
            parts[parts == old] = winner
    for old, winner in merge.items():
        meta["points"][winner] = torch.cat(
            [meta["points"][winner], meta["points"].pop(old)]
        )
        state["joints.active"][old] = False
        meta["joint_state"]["active"][old] = False
    candidates = state["_extra_state"]["candidates"]
    assert set(c["id"] for c in candidates) == active
    state["_extra_state"]["candidates"] = [
        c for c in candidates if c["id"] not in merge
    ]
    physical_dir = root / "physical"
    physical_dir.mkdir()
    if merge:
        torch.save(blob, physical_dir / "latest.pt")
    else:
        shutil.copyfile(checkpoint, physical_dir / "latest.pt")
    learned = PaperDQJoints(cfg.max_joints, cfg.dq_rotation_threshold_deg).to(
        cfg.device
    )
    learned.load_state_dict(
        {k.split(".", 1)[1]: v for k, v in state.items() if k.startswith("joints.")}
    )
    points = {j: x.to(cfg.device) for j, x in meta["points"].items()}
    physical = PhysicalJoints(learned, points)
    physical.load_state_dict(meta["joint_state"])
    rows = physical.export()
    assert {r["part_id"] for r in rows} == active - set(merge)
    write_json(
        physical_dir / "export/estimated_joints.json",
        dict(
            GT_inputs=False,
            coordinate_frame="original dataset world",
            joints=rows,
            joint_limits="unknown; two states only constrain the observed movement",
        ),
    )
    end = meta["extra"]["canonical_count_before"]
    assert (state["banks.0.parts"][end:] == -1).all()
    (root / "alternating").mkdir()
    np.savez_compressed(
        root / "alternating/segmentation.npz",
        labels_0=state["banks.0.parts"][:end].numpy(),
        labels_1=state["banks.1.parts"].numpy(),
    )
    return dict(
        merged_into=merge,
        remaining=sorted(active - set(merge)),
        files=file_digests(root),
    )


def lock_predictions(out, scenes, lock_path):
    source = fingerprint(source_digests())
    runs = {scene: out / f"{scene}_unified" for scene in scenes}
    inspected = {
        scene: inspect_training(prefix, scene) for scene, prefix in runs.items()
    }
    methods = {parts[0] for parts in inspected.values()}
    require(len(methods) == 1, "Unified inputs must share one training method")

    prediction_dir = out / "predictions"
    prediction_dir.mkdir(exist_ok=True)
    predictions = {}
    for scene, prefix in runs.items():
        _, inputs, audits = inspected[scene]
        dest = prediction_dir / prefix.name
        provenance = dict(scene=scene, source=source, inputs=inputs, audits=audits)
        if not dest.exists():
            with TemporaryDirectory(prefix=".measuring-", dir=prediction_dir) as temp:
                stage = Path(temp) / "prediction"
                stage.mkdir()
                plane_path = stage / "plane.json"
                env = os.environ.copy()
                env.setdefault("OPENBLAS_NUM_THREADS", "1")
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scargs.plane_evidence.measure",
                        str(prefix),
                        str(plane_path),
                    ],
                    env=env,
                    check=True,
                )
                plane = read(plane_path)
                manifest = read(prefix / "pipeline.json")
                for name in plane["opened"]:
                    require(
                        sha256(name) == manifest["raw_inputs"].get(name),
                        f"Training observation changed before prediction: {name}",
                    )
                config = SCARConfig.load(prefix / "config.json")
                for state in (config.initial, config.target):
                    pose_file = config.path("dataset") / state / "transforms_train.json"
                    require(
                        sha256(pose_file)
                        == manifest["raw_inputs"].get(str(pose_file.resolve())),
                        f"Training camera metadata changed: {pose_file}",
                    )
                record = consolidate(stage, prefix, plane)
                write_json(
                    stage / "prediction.json",
                    dict(**record, **provenance, plane=sha256(plane_path)),
                )
                stage.rename(dest)
        record = read(dest / "prediction.json")
        require(
            all(record[key] == value for key, value in provenance.items())
            and record["files"] == file_digests(dest)
            and record["plane"] == sha256(dest / "plane.json"),
            f"Existing prediction changed: {dest}",
        )
        predictions[scene] = sha256(dest / "prediction.json")
        print(
            scene,
            "merged",
            record["merged_into"],
            "remaining",
            record["remaining"],
            flush=True,
        )
    locked = dict(source=source, method=methods.pop(), predictions=predictions)
    if lock_path.exists():
        require(read(lock_path) == locked, f"Prediction lock changed: {lock_path}")
    else:
        write_json(lock_path, locked)


def evaluate_all(out, scenes, lock_path, matrix_path):
    from .data import ScenePair
    from .export import export_model
    from .pipeline_acceptance import evaluate, validate
    from .pipeline_training import load_saved

    lock = read(lock_path)
    lock_digest = sha256(lock_path)
    require(
        set(lock["predictions"]) == set(scenes)
        and lock["source"] == fingerprint(source_digests()),
        "Prediction lock must cover the requested scenes and release source",
    )
    runs = [
        (scene, out / f"{scene}_unified", out / "predictions" / f"{scene}_unified")
        for scene in scenes
    ]
    for scene, prefix, root in runs:
        record_path = root / "prediction.json"
        require(
            sha256(record_path) == lock["predictions"][scene],
            f"Changed prediction record: {root}",
        )
        record = read(record_path)
        method, inputs, audits = inspect_training(prefix, scene)
        require(
            lock["method"] == method
            and record["inputs"] == inputs
            and record["audits"] == audits
            and record["files"] == file_digests(root)
            and record["plane"] == sha256(root / "plane.json"),
            f"Changed prediction or training artifacts: {root}",
        )

    results = {}
    for scene, prefix, root in runs:
        record = read(root / "prediction.json")
        parent = read(prefix / "pipeline.json")
        cfg = SCARConfig.load(root / "config.json")
        for name in (*SUPPORT, "audits"):
            link = root / name
            link.parent.mkdir(exist_ok=True)
            if not link.is_symlink():
                link.symlink_to(Path(os.path.relpath(prefix / name, link.parent)))
            require(
                link.resolve() == (prefix / name).resolve(),
                f"Invalid evaluation support: {link}",
            )
        with (
            np.load(prefix / "alternating/segmentation.npz") as before,
            np.load(root / "alternating/segmentation.npz") as after,
        ):
            for name in ("labels_0", "labels_1"):
                expected = before[name].copy()
                for old, winner in record["merged_into"].items():
                    expected[before[name] == int(old)] = winner
                np.testing.assert_array_equal(expected, after[name])

        summary = root / "validate/acceptance.json"
        if not summary.exists():
            pair = ScenePair(cfg)
            manifest = {
                key: parent[key]
                for key in ("raw_inputs", "settings", "data_fingerprint", "cold_start")
            }
            manifest.update(
                stages={name: parent["stages"][name] for name in TRAINING},
                terminal_consolidation=record,
                prediction_record=lock["predictions"][scene],
            )
            write_json(root / "pipeline.json", manifest)
            export_model(
                load_saved(root / "physical/latest.pt", pair, cfg.device),
                root / "physical/export",
            )
            require(
                record["files"] == file_digests(root),
                f"Export modified locked artifacts: {root}",
            )
            evaluate(root, cfg, pair)
            manifest["stages"]["evaluate"] = dict(
                status="complete",
                attempts=1,
                result=sha256(root / "evaluate/result.json"),
            )
            write_json(root / "pipeline.json", manifest)
            validate(root, cfg, pair)
        else:
            require(
                read(root / "pipeline.json")["prediction_record"]
                == lock["predictions"][scene],
                f"Existing evaluation did not use this prediction: {root}",
            )
        acceptance = read(summary)
        evaluation = acceptance["joint_evaluation"]
        require(
            evaluation == read(root / "evaluate/result.json")
            and read(root / "validate/semantic_parts/manifest.json")[
                "checkpoint_sha256"
            ]
            == record["files"]["physical/latest.pt"],
            f"Evaluation does not match locked prediction: {root}",
        )
        results[scene] = dict(
            available=evaluation["available"],
            expected=evaluation.get("expected_joints"),
            matched=evaluation.get("matched_joints"),
            missed_objects=evaluation.get("missed_objects"),
            false_positives=evaluation.get("false_positive_count"),
            joints=evaluation.get("joints", []),
            psnr=acceptance["heldout_average"]["1"]["psnr"],
            quality_pass=acceptance["quality_pass"],
            functional_pass=acceptance["functional_pass"],
            acceptance_sha256=sha256(summary),
            merged_into=record["merged_into"],
        )
        row = results[scene]
        print(
            scene,
            row["matched"],
            row["false_positives"],
            row["psnr"],
            row["quality_pass"],
            flush=True,
        )
    passed = sum(
        row["quality_pass"] and row["functional_pass"] for row in results.values()
    )
    write_json(
        matrix_path,
        dict(
            source=lock["source"],
            common_method=lock["method"],
            prediction_manifest=lock_digest,
            inputs=results,
            passed=passed,
        ),
    )
    return passed == len(scenes)


def main(mode=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if mode is None:
        parser.add_argument("mode", choices=("predict", "evaluate"))
    parser.add_argument("--output-root", type=output_root, default=ROOT / "outputs")
    parser.add_argument(
        "--scene",
        choices=SCENES,
        help="Process one scene. The default processes all six.",
    )
    args = parser.parse_args()
    mode = mode or args.mode
    out = output_root(args.output_root)
    scenes = (args.scene,) if args.scene else SCENES
    suffix = f"_{args.scene}" if args.scene else ""
    lock_path = out / f"predictions{suffix}.json"
    torch.set_num_threads(1)
    if mode == "evaluate" and not lock_path.is_file():
        parser.error(f"Run predict first to create {lock_path}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "unified_writer.lock").open("a") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == "predict":
            lock_predictions(out, scenes, lock_path)
        elif not evaluate_all(out, scenes, lock_path, out / f"MATRIX{suffix}.json"):
            raise SystemExit(1)
