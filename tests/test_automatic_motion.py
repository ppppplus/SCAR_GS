import numpy as np
from scargs.automatic_motion import Visibility, moving_evidence, discover, segment


def test_visibility_does_not_treat_occlusion_as_motion():
    vis = Visibility.__new__(Visibility)
    depth = np.full((9, 9), 2.)
    k = np.array([[2., 0., 4.], [0., 2., 4.], [0., 0., 1.]])
    vis.views = [(np.eye(4), k, depth, depth)]*2
    free, surface = vis.evidence(np.array([[0., 0., 1.], [0., 0., 2.], [0., 0., 3.], [10., 0., 1.]]))
    assert free.tolist() == [2, 0, 0, 0]
    assert surface.tolist() == [0, 2, 0, 0]
    assert moving_evidence(free, surface).tolist() == [True, False, False, False]


def test_discovery_handles_textureless_observations():
    empty = {'xyz':np.empty((0, 3)), 'desc':np.empty((0, 128), np.float32), 'parts':np.empty(0, int)}
    x, y, proposals = discover([empty], [empty])
    assert x.shape == y.shape == (0, 3)
    assert proposals == []


def test_missing_motion_support_does_not_label_static_points():
    vis = Visibility.__new__(Visibility)
    vis.views = []
    xyz = np.array([[0., 0., 1.], [.1, 0., 1.]])
    labels, _, _ = segment(xyz, xyz, vis, [], xyz[:0], xyz[:0], 0)
    assert labels.tolist() == [-1, -1]


def test_connected_regions_supply_textureless_candidate():
    from scargs.automatic_motion import complete_regions
    grid = np.stack(np.meshgrid(np.arange(16)*.01, np.arange(16)*.01, [1.]), -1).reshape(-1, 3)
    clouds = [grid, grid+np.array([.3, 0., 0.])]
    evidence = [(np.full(len(grid), 2), np.zeros(len(grid), int))]*2
    labels, rows = complete_regions(clouds, evidence, [], np.empty((0, 3)), np.empty((0, 3)))
    assert len(rows) == 1
    assert rows[0]['initialization'] == 'geometry'
    assert all((lab == 0).all() for lab in labels)


def test_one_state_only_region_is_not_paired():
    from scargs.automatic_motion import complete_regions
    grid = np.stack(np.meshgrid(np.arange(16)*.01, np.arange(16)*.01, [1.]), -1).reshape(-1, 3)
    evidence = [(np.full(len(grid), 2), np.zeros(len(grid), int)), (np.zeros(len(grid), int), np.zeros(len(grid), int))]
    labels, rows = complete_regions([grid, grid], evidence, [], np.empty((0, 3)), np.empty((0, 3)))
    assert rows == []
    assert all((lab == -1).all() for lab in labels)
