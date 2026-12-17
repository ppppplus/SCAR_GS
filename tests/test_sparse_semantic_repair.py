import json

import numpy as np
import pytest
import torch

from scargs.semantic_frontend import assign_regions


def observations(strong=0, initialization='geometry'):
    # Indices 0..63 are the original region. Four unassigned points border it;
    # the last is isolated. All have identical text in the observed state.
    grid = np.indices((8, 8)).reshape(2, -1).T * .008
    xy = np.vstack((grid, [[.064, .008], [.064, .024], [.064, .040], [.064, .056], [.4, .4]]))
    closed = np.column_stack((xy, np.zeros(len(xy))))
    delta = np.array([0., 0., .4])
    clouds = [closed, closed + delta]
    labels = [np.repeat([7, -1], [64, 5]).astype(np.int32) for _ in clouds]
    fields = []
    evidence = []
    for state in (0, 1):
        margins = torch.full((len(xy), 3), -1.)
        if state == strong:
            margins[:, 1] = .06
        fields.append({'part_margin': margins, 'object_relevance': torch.full_like(margins, .8),
                       'siglip_count': torch.full((len(xy),), 4)})
        # Border points: one free view, unobserved, likely static, multiple
        # free views. The isolated point also has multiple free views.
        free = np.r_[np.full(64, 3), [1, 0, 1, 3, 3]]
        surface = np.r_[np.zeros(64), [0, 0, 3, 0, 0]]
        evidence.append((free, surface))
    row = {'part_id': 7, 'initialization': initialization, 'inlier_indices': []}
    if initialization == 'features':
        row.update(R=np.eye(3), t=delta, inlier_indices=list(range(16)))
    return clouds, labels, fields, evidence, [row], closed[:16], clouds[1][:16]


@pytest.mark.parametrize('strong', [0, 1])
@pytest.mark.parametrize('initialization', ['geometry', 'features'])
def test_single_state_repairs_only_observed_moving_neighborhood(strong, initialization):
    args = observations(strong, initialization)
    result, audit = assign_regions(*args)
    row = audit['classified_proposals'][0]
    assert (row['support_mode'], row['supported_states'], row['semantic_family']) == ('single_state', [strong], 1)
    assert np.flatnonzero(result[strong] != args[1][strong]).tolist() == [64, 67]
    assert (result[strong][[64, 67]] == 7).all()
    np.testing.assert_array_equal(result[1-strong], args[1][1-strong])
    assert row['assignment'][1-strong]['reason'] == 'unsupported_state'
    assert audit['changes'][strong]['added_dynamic'] == 2
    assert row['assignment'][strong]['added_dynamic'] == 2
    json.dumps(audit)


def test_geometry_single_free_ray_needs_static_clearance():
    args = observations()
    args[0][1][-1] = args[0][0][64]
    result, _ = assign_regions(*args)
    assert result[0][64] == -1
    assert result[0][67] == 7


def test_single_state_features_cannot_attach_to_another_surface():
    args = observations(initialization='features')
    # A perfect cloud-level match at the wrong pose, far from the same ID.
    wrong_delta = np.array([.3, .3, .4])
    args[4][0]['t'] = wrong_delta
    args[0][1][64:] = args[0][0][64:] + wrong_delta
    result, audit = assign_regions(*args)
    np.testing.assert_array_equal(result, args[1])
    assert audit['classified_proposals'][0]['assignment'][0]['reason'] == 'insufficient_motion_support'


@pytest.mark.parametrize(('case', 'reason'), [
    ('object_only', 'insufficient_part_support'),
    ('few_views', 'insufficient_multiview_part_support'),
    ('no_depth_change', 'no_reliable_local_seeds'),
    ('conflict', 'conflicting_state_families'),
    ('weak_conflict', 'conflicting_state_families'),
    ('mixture', 'competing_families_within_state'),
])
def test_absent_or_ambiguous_part_evidence_is_a_noop(case, reason):
    args = observations()
    a, b = args[2]
    if case == 'object_only':
        a['part_margin'].fill_(-1)
    elif case == 'few_views':
        a['siglip_count'].fill_(2)
    elif case == 'no_depth_change':
        args[3][0][0].fill(0)
    elif case == 'conflict':
        b['part_margin'][:, 2] = .07
    elif case == 'weak_conflict':
        b['part_margin'][:8, 2] = .07
    else:
        a['part_margin'][:32, 1] = -1
        a['part_margin'][:32, 2] = .07
    result, audit = assign_regions(*args)
    np.testing.assert_array_equal(result, args[1])
    row = audit['classified_proposals'][0]
    assert row['semantic_family'] == -1
    assert row['fallback_reason'] == reason


def test_overlapping_same_family_geometry_remains_unassigned():
    clouds, labels, fields, evidence, proposals, source, target = observations()
    # A separate instance with equally plausible nearby moving seeds.
    for state in (0, 1):
        extra = clouds[state][:64].copy()
        extra[:, 0] = 2 * .064 - extra[:, 0]
        clouds[state] = np.vstack((clouds[state], extra))
        labels[state] = np.r_[labels[state], np.full(64, 11)]
        fields[state] = {key: torch.cat([values, values[:64]]) for key, values in fields[state].items()}
        evidence[state] = tuple(np.r_[values, values[:64]] for values in evidence[state])
    proposals.append(dict(proposals[0], part_id=11))
    for order in (proposals, proposals[::-1]):
        result, audit = assign_regions(clouds, labels, fields, evidence, order, source, target)
        np.testing.assert_array_equal(result, labels)
        assert all(row['assignment'][0]['reason'] == 'no_unambiguous_neighborhood'
                   for row in audit['classified_proposals'])


@pytest.mark.parametrize('region_seed_counts', [False, True])
def test_feature_inlier_keeps_original_id_during_two_state_reassignment(region_seed_counts):
    args = observations(initialization='features')
    clouds, labels, fields, evidence, proposals, _, _ = args
    fields[1]['part_margin'][:, 1] = .06
    for original in labels:
        original[67] = 19
    proposals.append(dict(proposals[0], part_id=19, inlier_indices=[16]))
    tracks = [np.vstack((xyz[:16], xyz[67])) for xyz in clouds]
    if region_seed_counts:
        # The regions stage can protect motion-consistent Gaussians beyond the
        # immediate inlier radius without storing their individual indices.
        proposals[-1]['region_support'] = {'protected_seed_counts': [1, 1]}
        for track in tracks:
            track[16] += .08
    result, audit = assign_regions(clouds, labels, fields, evidence, proposals, *tracks)
    for state in (0, 1):
        assert result[state][67] == 19
        assert result[state][64] == 7
        assert audit['changes'][state]['protected_seeds'] > 0
