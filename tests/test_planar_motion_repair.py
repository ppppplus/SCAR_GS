import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scargs.planar_motion import select_planar_motion


EMPTY = np.empty((0, 3))


def panel(angle, flip_axis=0, offset=0., center_hinge=False):
    # Construct independent observations in a non-axis-aligned world frame.
    grid = np.meshgrid(np.linspace(-.38, .38, 29), np.linspace(0., .73, 39))
    samples = np.column_stack([grid[0].ravel(), grid[1].ravel(), np.full(grid[0].size, offset)])
    if center_hinge:
        samples[:, 1] -= .365
    basis = Rotation.from_rotvec([.2, -.6, .8]).as_matrix()
    origin = np.array([-3., 2., 7.])
    r = Rotation.from_rotvec(angle * basis[:, 0]).as_matrix()
    t = origin - r @ origin
    x = samples @ basis.T + origin
    y = x @ r.T + t
    flip = Rotation.from_rotvec(np.pi * basis[:, flip_axis]).as_matrix()
    wrong = r @ flip
    shift = y.mean(axis=0) - wrong @ x.mean(axis=0)
    return x, y, r, t, wrong, shift


@pytest.mark.parametrize('angle,flip_axis', [(.78, 0), (-1.95, 0), (2.32, 1)])
def test_signed_rotation_handles_supplementary_and_wrong_axis_basins(angle, flip_axis):
    x, y, _, _, wrong, shift = panel(angle, flip_axis)
    # The flipped motion perfectly explains the *set* of target points.
    # Opposite signs or exchanged ends of the hinge both move material badly.
    from scipy.spatial import cKDTree
    assert cKDTree(y).query(x @ wrong.T + shift)[0].max() < 1e-10
    assert np.linalg.norm(x @ wrong.T + shift - y, axis=1).mean() > .3
    rng = np.random.default_rng(7)
    observed0 = x[::2] + rng.normal(scale=.002, size=x[::2].shape)
    observed1 = y[rng.choice(len(y), size=800, replace=False)]
    noise = rng.uniform(-.28, .28, size=(75, 3))
    r, t, audit = select_planar_motion(np.vstack([observed0, x.mean(0) + noise]),
        np.vstack([observed1, y.mean(0) + noise]), wrong, shift, EMPTY, EMPTY)
    assert audit['selected'].startswith('shared_edge')
    assert np.linalg.norm(x @ r.T + t - y, axis=1).mean() < .012


def test_parallel_face_offset_uses_both_radial_bounds():
    x, y, _, _, wrong, shift = panel(1.4, offset=.037)
    r, t, audit = select_planar_motion(x, y, wrong, shift, EMPTY, EMPTY)
    assert audit['selected'] == 'shared_edge_outer_extent'
    assert np.linalg.norm(x @ r.T + t - y, axis=1).max() < .003


def test_local_independent_rgbd_matches_can_veto_shared_edge_prior():
    x, y, _, _, wrong, shift = panel(.8)
    source = x[[60, 212, 432, 510, 735, 910]]
    target = source @ wrong.T + shift
    # Multiple observations of the exact same keypoint still supply one vote.
    r, t, audit = select_planar_motion(x, y, wrong, shift, np.repeat(source[:1], 25, axis=0),
                                        np.repeat(target[:1], 25, axis=0))
    assert audit['selected'] != 'warmup'
    assert audit['candidates'][0]['matched_cells'] == 1
    r, t, audit = select_planar_motion(x, y, wrong, shift, source, target)
    assert r is wrong and t is shift
    assert audit['reason'] == 'rgbd_matches_support_warmup'


def test_keep_successful_initializer_and_abstain_on_ambiguous_panels():
    x, y, r, t, wrong, shift = panel(-1.01)
    old_r, old_t, audit = select_planar_motion(x, y, r, t, EMPTY, EMPTY)
    assert old_r is r and old_t is t
    assert audit['reason'] == 'warmup_preserves_orientation'

    x, y, _, _, wrong, shift = panel(-1.01, center_hinge=True)
    old_r, old_t, audit = select_planar_motion(x, y, wrong, shift, EMPTY, EMPTY)
    assert old_r is wrong and old_t is shift
    assert audit['reason'] == 'no_shared_boundary'

    old_r, old_t, audit = select_planar_motion(x, x + [.1, -.2, .3], wrong, shift, EMPTY, EMPTY)
    assert old_r is wrong and old_t is shift
    assert audit['reason'] == 'ill_conditioned_intersection'


def test_initialize_stage_persists_selected_motion(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import torch
    from scargs import pipeline_stages
    from scargs.config import SCARConfig
    from scargs.geometry import dq_apply, make_dq
    from scargs.system import SCARSystem

    x, y, _, _, wrong, shift = panel(-1.76, flip_axis=1)
    cfg = SCARConfig(mode='diagnostic', implementation='paper_strict', device='cpu')
    pair = SimpleNamespace(data_fingerprint='synthetic-panel')
    clouds = [{'xyz': v.astype(np.float32), 'rgb': np.full_like(v, .5),
               'features': np.zeros((len(v), cfg.latent_dim)), 'source_ids': np.arange(len(v))}
              for v in (x, y)]
    model = SCARSystem(cfg, pair, clouds)
    monkeypatch.setattr(pipeline_stages, 'load_saved', lambda *_: model)
    # Supply a geometrically perfect but material-reversing warm-up optimum.
    xyzw = Rotation.from_matrix(wrong).as_quat()
    q, d = make_dq(torch.tensor(xyzw[[3, 0, 1, 2]]).float(), torch.tensor(shift).float())
    monkeypatch.setattr(pipeline_stages, 'fit_paper_joint', lambda *_: ((0., 1, q, d), []))

    folder = tmp_path / 'regions'
    folder.mkdir()
    (folder / 'discovery.json').write_text(json.dumps({'proposals': [{'part_id': 4, 'initialization': 'geometry'}]}))
    np.savez(folder / 'segmentation.npz', labels_0=np.full(len(x), 4), labels_1=np.full(len(y), 4),
             source=EMPTY, target=EMPTY)
    pipeline_stages.initialize_stage(tmp_path, cfg, pair)
    record = json.loads((tmp_path / 'joint_init/initialization.json').read_text())
    assert record['proposals'][0]['planar_motion']['selected'] == 'shared_edge'
    state = torch.load(tmp_path / 'joint_init/latest.pt', map_location='cpu', weights_only=False)['system']
    points = torch.tensor(x, dtype=torch.float32)
    moved = dq_apply(state['joints.real'][4], state['joints.dual'][4], points)
    assert np.linalg.norm(moved.numpy() - y, axis=1).max() < 1e-4
