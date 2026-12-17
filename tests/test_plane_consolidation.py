from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from scargs.config import ROOT, SCARConfig
from scargs.geometry import make_dq
from scargs.paper_joints import PaperDQJoints
from scargs.physical_joints import PhysicalJoints
from scargs.pipeline import sha256, write_json
from scargs.plane_consolidation import consolidate, main, read
from scargs.plane_evidence import MEASUREMENT_INPUTS
from scargs.plane_evidence.camera_folds import group_frames


def test_prediction_checkpoint_reassigns_only_supported_members(tmp_path):
    prefix = tmp_path / "training"
    dest = tmp_path / "prediction"
    dest.mkdir()
    cfg = SCARConfig(device="cpu", max_joints=2)
    write_json(prefix / "config.json", asdict(cfg))
    for name in MEASUREMENT_INPUTS:
        path = prefix / name
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            path.touch()

    learned = PaperDQJoints(2)
    with torch.no_grad():
        for part in (0, 1):
            learned.real[part], learned.dual[part] = make_dq(
                torch.tensor([1.0, 0.0, 0.0, 0.0]),
                torch.tensor([0.0, 0.2 + 0.1 * part, 0.0]),
            )
        learned.active[:] = True
    points = {0: torch.eye(3), 1: torch.eye(3) + 1}
    physical = PhysicalJoints(learned, points)
    state = {f"joints.{name}": value for name, value in learned.state_dict().items()}
    state.update(
        {
            "banks.0.parts": torch.tensor([0, 1, -1, -1]),
            "banks.1.parts": torch.tensor([1, -1, 0]),
            "_extra_state": {"candidates": [{"id": 0}, {"id": 1}]},
        }
    )
    torch.save(
        dict(
            system=state,
            pipeline=dict(
                stage="physical",
                step=2000,
                points=points,
                joint_state=physical.state_dict(),
                extra=dict(canonical_count_before=3),
            ),
        ),
        prefix / "physical/latest.pt",
    )
    inputs = {name: sha256(prefix / name) for name in MEASUREMENT_INPUTS}
    group = dict(
        members=[0, 1], eligible=[0], identity_ok=True, surface_cells=[{"fold": 0}]
    )
    plane = dict(run=prefix.name, input_sha256=inputs, groups=[group])

    record = consolidate(dest, prefix, plane)
    assert record["merged_into"] == {1: 0}
    saved = torch.load(dest / "physical/latest.pt", weights_only=False)
    assert saved["system"]["joints.active"].tolist() == [True, False]
    assert saved["pipeline"]["joint_state"]["active"].tolist() == [True, False]
    assert list(saved["pipeline"]["points"]) == [0]
    torch.testing.assert_close(
        saved["pipeline"]["points"][0], torch.cat(list(points.values()))
    )
    with np.load(dest / "alternating/segmentation.npz") as labels:
        assert labels["labels_0"].tolist() == [0, 0, -1]
        assert labels["labels_1"].tolist() == [0, -1, 0]
    assert [
        joint["part_id"]
        for joint in read(dest / "physical/export/estimated_joints.json")["joints"]
    ] == [0]
    assert inputs == {name: sha256(prefix / name) for name in MEASUREMENT_INPUTS}
    (prefix / "joint_init/latest.pt").write_text("changed")
    with pytest.raises(ValueError, match="does not match"):
        consolidate(dest, prefix, plane)


def test_group_frames_deduplicates_camera_chains_across_folds():
    rows = [
        dict(key=str(i), center=[x, 0, 0], rgbd_sha256=digest, fold=i % 2)
        for i, (x, digest) in enumerate(zip([0, 0.0009, 1, 2, 3], "abbcd", strict=True))
    ]
    groups = group_frames(rows)
    assert groups["retained"] == ["0", "3", "4"]
    assert groups["cross_fold_groups"] == 1


def test_evaluation_requires_a_prediction_lock(monkeypatch, capsys):
    output = Path("outputs/test_missing_plane_lock")
    assert not (ROOT / output).exists()
    monkeypatch.setattr(
        "sys.argv",
        ["evaluate_unified.py", "--output-root", str(output), "--scene", "fridge"],
    )
    with pytest.raises(SystemExit) as exc:
        main("evaluate")
    assert exc.value.code == 2
    assert "Run predict first" in capsys.readouterr().err
    assert not (ROOT / output).exists()
