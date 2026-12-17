import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scargs.automatic_motion import _tracks, complete_regions
from scargs.observed_matches import _identifiability, fit_correspondences


TAU = .02
OFFSET = np.array([0, 0, .32])


def plane(half_width, nx=17, ny=13):
    u, v = np.meshgrid(np.linspace(-.6, .6, nx), np.linspace(-half_width, half_width, ny))
    return np.column_stack((u.ravel(), v.ravel(), np.zeros(u.size)))


def pose(angle=40):
    return Rotation.from_euler('z', angle, degrees=True).as_matrix()


def line(n):
    return np.column_stack((np.linspace(-.6, .6, n), np.zeros((n, 2))))


def noisy_line(n):
    x = line(n)
    x[:, 1] = np.random.default_rng(42).normal(0, .0065, n)
    return x


def votes(clouds):
    return [(np.full(len(c), 2), np.zeros(len(c), dtype=int)) for c in clouds]


@pytest.mark.parametrize('n', [3, 13])
def test_collinear_rigid_fit_cannot_seed(n):
    x = line(n)
    r = pose()
    y = x@r.T+OFFSET
    assert fit_correspondences(x, y, trials=100) is None
    score = _identifiability(x, y, 'rigid', r, OFFSET, TAU)
    assert score['kappa'] == pytest.approx(0, abs=1e-12)
    assert score['degenerate_rigid'] and not score['rigid_identifiable']
    row = dict(score, R=r, t=OFFSET, model='rigid', inlier_indices=list(range(n)))
    assert _tracks([row], x, y) == []


def test_oven_like_noisy_line_stays_degenerate_as_inlier_count_grows():
    for n in (13, 200):
        x = noisy_line(n)
        row = fit_correspondences(x, x@pose(175.5).T+OFFSET, trials=500)
        assert row['model'] == 'rigid' and row['inliers'] == n
        assert row['kappa'] < 1 and not row['rigid_identifiable']


def test_thin_strip_with_lever_of_one_and_a_half_tolerances_is_identifiable():
    x = plane(1.5*TAU/.9, ny=21)
    row = fit_correspondences(x, x@pose().T+OFFSET, trials=100)
    assert row['perp_q90_m'] == pytest.approx([1.5*TAU]*2)
    assert row['rigid_identifiable']


def test_plane_with_two_dimensional_spread_is_identifiable():
    x = plane(.23)
    row = fit_correspondences(x, x@pose().T+OFFSET, trials=100)
    assert row['model'] == 'rigid' and row['inliers'] == len(x)
    assert row['rigid_identifiable'] and not row['grey_zone']
    assert np.asarray(row['gauge_angles_deg']).shape == (2, 3)


def test_gate_is_independent_of_fitted_rotation_angle():
    x = plane(.03)
    y = x@pose(5).T+OFFSET
    a = _identifiability(x, y, 'rigid', pose(5), OFFSET, TAU)
    b = _identifiability(x, y, 'rigid', pose(175.5), OFFSET, TAU)
    assert a['kappa'] == b['kappa']
    assert a['rigid_identifiable'] == b['rigid_identifiable']
    assert a['roll90_median_residual_m'] != b['roll90_median_residual_m']


def test_translation_bypasses_the_rotation_gate_even_for_a_line():
    x = line(30)
    audit = _identifiability(x, x+OFFSET, 'translation', np.eye(3), OFFSET, TAU)
    assert audit['rigid_identifiable'] and not audit['degenerate_rigid']
    assert audit['kappa'] is None
    # Noncollinear minimal samples allow the RANSAC path to select translation.
    x = noisy_line(30)
    row = fit_correspondences(x, x+OFFSET, trials=100)
    assert row['model'] == 'translation'
    assert row['kappa'] is None and row['rigid_identifiable']


def test_scale_and_threshold_rescale_kappa_and_threshold_is_monotone():
    x = plane(.02)
    r = pose()
    y = x@r.T+OFFSET
    base = _identifiability(x, y, 'rigid', r, OFFSET, TAU)
    bigger = _identifiability(2*x, 2*y, 'rigid', r, 2*OFFSET, TAU)
    larger_tau = _identifiability(x, y, 'rigid', r, OFFSET, 2*TAU)
    assert bigger['kappa'] == pytest.approx(2*base['kappa'])
    assert larger_tau['kappa'] == pytest.approx(base['kappa']/2)
    decisions = [_identifiability(x, y, 'rigid', r, OFFSET, tau)['rigid_identifiable']
                 for tau in (TAU/2, TAU, 2*TAU)]
    assert decisions == [True, True, False]


def test_narrower_state_controls_asymmetric_inliers():
    x, y = plane(.009), plane(.023)
    y = y@pose().T+OFFSET
    row = fit_correspondences(x, y, trials=200)
    reverse = fit_correspondences(y, x, trials=200)
    assert row['inliers'] == reverse['inliers'] == len(x)
    assert row['kappa_states'][0] < 1 < row['kappa_states'][1]
    assert reverse['kappa_states'] == pytest.approx(row['kappa_states'][::-1])
    assert row['kappa'] == pytest.approx(reverse['kappa'])
    assert not row['rigid_identifiable'] and not reverse['rigid_identifiable']


@pytest.mark.parametrize('n', [13, 200])
def test_degenerate_discovery_geometry_routes_to_one_unresolved_region(n):
    cloud = plane(.09, nx=25)
    r = pose(175.5)
    clouds = [cloud, cloud@r.T+OFFSET]
    x = noisy_line(n)
    y = x@r.T+OFFSET
    row = fit_correspondences(x, y, trials=500)
    evidence = votes(clouds)
    # The same correspondences would qualify as a protected seed with the legacy record.
    legacy = {key: value for key, value in row.items() if key != 'rigid_identifiable'}
    _, legacy_regions = complete_regions(clouds, evidence, [legacy], x, y)
    assert legacy_regions[0]['initialization'] == ('geometry' if n < 20 else 'features')
    assert 'protected_seed_counts' in legacy_regions[0]['region_support']
    audit = {}
    labels, regions = complete_regions(clouds, evidence, [row], x, y, audit=audit)
    assert [region['model'] for region in regions] == ['unresolved']
    assert all('protected_seed_counts' not in region['region_support'] for region in regions)
    assert all((lab == 0).all() for lab in labels)
    assert audit['downgraded_rigid_proposals'] == [
        dict(part_id=0, model='rigid', inliers=n, kappa=row['kappa'],
             reason='unidentifiable_rigid_rotation')]


def test_every_protected_rigid_seed_has_identifiable_rotation():
    r = pose()
    cloud = plane(.10, nx=25)
    clouds = [cloud, cloud@r.T+OFFSET]
    observed_seeds = []
    for half_width in (.006, .012, .015, .020, .080):
        x = plane(half_width)
        y = x@r.T+OFFSET
        row = fit_correspondences(x, y, trials=100)
        _, regions = complete_regions(clouds, votes(clouds), [row], x, y)
        protected = [region for region in regions if region['model'] == 'rigid'
                     and 'protected_seed_counts' in region['region_support']]
        assert bool(protected) == row['rigid_identifiable']
        observed_seeds.extend(protected)
    assert observed_seeds
    assert all(row['rigid_identifiable'] and row['kappa'] >= 1 for row in observed_seeds)


@pytest.mark.parametrize('half_width', [.0065, .033, .23])
def test_roll_oracle_agrees_with_rigid_chord_displacement(half_width):
    x = plane(half_width, ny=19)
    r = pose()
    audit = _identifiability(x, x@r.T+OFFSET, 'rigid', r, OFFSET, TAU)
    for angle, name in ((90, 'roll90'), (180, 'flip180')):
        displacement = 2*np.abs(x[:, 1])*np.sin(np.deg2rad(angle)/2)
        assert audit[f'{name}_retention'] == pytest.approx([np.mean(displacement < TAU)]*2)
        assert audit[f'{name}_median_residual_m'] == pytest.approx([np.median(displacement)]*2)
