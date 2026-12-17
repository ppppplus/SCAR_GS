import math
import numpy as np
import pytest
from scargs.config import ROOT, SCARConfig, SCENES
from scargs.evaluation import changed_joint_names, joint_error, joint_reference, match_joint_regions


def test_reference_uses_change_between_states():
    start = {"type": "RevoluteJoint", "position": math.radians(20),
             "axis": [0, 0, 1], "pivot": [1, 2, 3]}
    end = {**start, "position": math.radians(75)}
    assert joint_reference(start, end)["angle_deg"] == pytest.approx(55)


def test_equivalent_axis_sign_and_axis_point_do_not_create_error():
    start = {"type": "RevoluteJoint", "position": 0.,
             "axis": [0, 0, 1], "pivot": [1, 2, 3]}
    end = {**start, "position": -math.pi / 3}
    pred = {"type": "revolute", "axis": [0, 0, -1],
            "pivot": [1, 2, 9], "angle_rad": math.pi / 3}
    result = joint_error(pred, start, end)
    assert result["type_correct"]
    for key in ("axis_angle_deg", "axis_position_m", "motion_error_deg"):
        assert result[key] == pytest.approx(0.)


def test_translation_error_respects_direction_and_type_mismatch():
    start = {"type": "PrismaticJoint", "position": .1,
             "axis": [0, 1, 0], "pivot": [0, 0, 0]}
    end = {**start, "position": .46}
    pred = {"type": "prismatic", "axis": [0, -1, 0], "distance_m": .36}
    assert joint_reference(start, end)["signed_distance_m"] == pytest.approx(.36)
    assert joint_error(pred, start, end)["motion_error_m"] == pytest.approx(.72)
    mismatch = joint_error({"type": "revolute", "axis": [0, 1, 0]}, start, end)
    assert not mismatch["type_correct"] and "motion_error_m" not in mismatch


@pytest.mark.parametrize(('scene', 'target', 'start_index'), [
    ('set2_all', 'set2/all', 3), ('set3_all', 'set3/all', 0),
])
def test_multiset_config_and_gt_motion(scene, target, start_index):
    assert scene in SCENES
    config = SCARConfig.load(ROOT/f'configs/paper_strict_{scene}.yaml')
    baseline = SCARConfig.load(ROOT/'configs/paper_strict_all.yaml')
    assert (config.initial, config.target) == ('init', target)
    assert config.stages == baseline.stages
    motions = {'fridge': math.radians(68.18), 'oven': math.radians(53.39), 'cabinet': .3604,
               'microwave': math.radians(62.02), 'drawer': .2854, 'dishwasher': math.radians(59.26),
               'stove_secondary': math.radians(.13), 'other_drawer': .009}
    start = {name: {'position': 0., 'type': 'PrismaticJoint' if name in
             {'cabinet', 'drawer', 'other_drawer'} else 'RevoluteJoint'} for name in motions}
    active = list(motions)[start_index:6]
    end = {name: dict(joint, position=motions[name] if name in active or i >= 6 else 0.)
           for i, (name, joint) in enumerate(start.items())}
    assert changed_joint_names(start, end) == active
    ious = np.eye(len(active) + 1, len(active)) * .7
    assert match_joint_regions(ious) == dict(enumerate(range(len(active))))
