import numpy as np
from scipy.spatial.transform import Rotation

from scargs.axis_observations import select_axis


def panel():
    rng = np.random.default_rng(901)
    basis = Rotation.from_rotvec([-.4, .7, .3]).as_matrix()
    axis = basis[:, 0]
    center = np.array([6., -3., 2.])

    def pose(direction):
        r = Rotation.from_rotvec(.91 * direction / np.linalg.norm(direction)).as_matrix()
        return r, center - r @ center

    true = pose(axis)
    old = pose(axis + .12 * basis[:, 2])
    folds = []
    for _ in range(2):
        coords = rng.uniform([-.4, -.3, 0], [.4, .3, 0], (4500, 3))
        x = coords @ basis.T + center
        y = x @ true[0].T + true[1]
        rgb = np.zeros_like(x)
        folds.append((np.column_stack((x, rgb)), np.column_stack((y, rgb))))
    return folds, old, true, center


def test_disjoint_supported_oblique_axis_and_magnitude():
    folds, old, true, center = panel()
    r, t, audit = select_axis(folds, old, old, center, True)
    assert audit['selected'] == 'surface_axis'
    assert len(audit['fits']) == 2
    assert np.allclose(r, true[0]) and np.allclose(t, true[1])


def test_veto_does_not_modify_incumbent():
    folds, old, _, center = panel()
    x = folds[0][0][:30, :3]
    tracks = (x, x @ old[0].T + old[1])
    r, t, audit = select_axis(folds, old, old, center, True, tracks)
    assert audit['reason'] == 'material_tracks_favor_incumbent'
    assert r is old[0] and t is old[1]
    folds[1] = (folds[1][0], np.empty((0, 6)))
    r, t, audit = select_axis(folds, old, old, center, True)
    assert audit['reason'] == 'insufficient_bilateral_coverage'
    assert r is old[0] and t is old[1]


def test_fold_disagreement_keeps_original():
    folds, old, _, center = panel()
    x = folds[1][0]
    y = x.copy()
    y[:, :3] = x[:, :3] @ old[0].T + old[1]
    folds[1] = x, y
    r, t, audit = select_axis(folds, old, old, center, True)
    assert audit['selected'] == 'physical'
    assert r is old[0] and t is old[1]


def test_fixed_type_with_zero_final_motion_has_no_identifiable_axis():
    folds, initial, _, center = panel()
    stopped = (np.eye(3), np.zeros(3))
    for revolute in (True, False):
        r, t, audit = select_axis(folds, stopped, initial, center, revolute)
        assert audit['selected'] == 'physical'
        assert r is stopped[0] and t is stopped[1]
