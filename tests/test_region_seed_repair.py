import json

import numpy as np

from scargs.automatic_motion import complete_regions


def plane(width, height, nx, ny):
    u, v = np.meshgrid(np.linspace(0, width, nx), np.linspace(0, height, ny))
    return np.column_stack((u.ravel(), v.ravel(), np.zeros(u.size)))


def track(ids, translation, part_id=0):
    return {'part_id':part_id, 'inlier_indices':list(ids), 'inliers':len(ids),
            'model':'translation', 'R':np.eye(3).tolist(), 't':list(translation)}


def votes(cloud, free=2, surface=0):
    return np.full(len(cloud), free), np.full(len(cloud), surface)


def test_fragmented_discovery_seed_survives_without_a_visibility_component():
    source = plane(.2, .1, 12, 8)
    target = source+[0, 0, .3]
    x, y = source[::3], target[::3]
    proposal = track(range(len(x)), [0, 0, .3], part_id=7)
    labels, rows = complete_regions([source, target], [votes(source, free=1), votes(target, free=1)],
                                    [proposal], x, y)
    assert len(rows) == 1 and rows[0]['initialization'] == 'features'
    assert all((lab==0).all() for lab in labels)
    assert rows[0]['region_support']['discovery_ids'] == [7]
    assert rows[0]['region_support']['protected_seed_counts'] == [len(source), len(target)]
    assert proposal['part_id'] == 7 and 'region_support' not in proposal
    json.dumps(rows, allow_nan=False)


def test_connected_incompatible_surface_remains_an_independent_part():
    a = plane(.20, .20, 25, 25)
    b = plane(.36, .20, 41, 25)+[.23, 0, 0]
    new_a = a+[0, 0, .32]
    # Different rigid motion; the parts touch under the region graph radius
    # only in the source. A static surface at the predicted position of B
    # makes a nearest-neighbour test against the whole target cloud ambiguous.
    new_b = b[:, [2, 1, 0]]+[.23, 0, -.9]
    static = b+[0, 0, .32]
    source, target = np.vstack((a, b, static)), np.vstack((new_a, new_b, static))
    free = np.r_[np.full(len(a)+len(b), 2), np.zeros(len(static))]
    surface = np.r_[np.zeros(len(a)+len(b)), np.full(len(static), 7)]
    evidence = [(free, surface)]*2
    x, y = a[::15], new_a[::15]
    labels, rows = complete_regions([source, target], evidence, [track(range(len(x)), [0, 0, .32])], x, y)
    assert len(rows) == 2
    assert [row['initialization'] for row in rows] == ['features', 'geometry']
    stats = rows[1]['region_support']
    assert min(stats['adjacent_track_median_m']['0']) > stats['pair_shape_residual_m']
    for lab in labels:
        assert (lab[:len(a)]==0).all()
        # A narrow strip at the touching edge is genuinely ambiguous at the
        # measurement tolerance. Most of B must retain its own two-state ID.
        assert (lab[len(a):len(a)+len(b)]==1).mean()>.90
        assert (lab[-len(static):]==-1).all()


def test_independently_moving_nearby_tracks_are_not_spatial_duplicates():
    a = plane(.24, .02, 21, 6)
    b = a+[0, 0, .045]
    new_a, new_b = a+[0, .30, 0], b+[0, .24, 0]
    source, target = np.vstack((a, b)), np.vstack((new_a, new_b))
    x, y = source[::3], target[::3]
    middle = len(x)//2
    proposals = [track(range(middle), [0, .30, 0]), track(range(middle, len(x)), [0, .24, 0], 1)]
    labels, rows = complete_regions([source, target], [votes(source), votes(target)], proposals, x, y)
    assert len(rows) == 2
    assert all((lab[:len(a)]==0).all() and (lab[len(a):]==1).all() for lab in labels)


def test_static_target_near_predicted_track_does_not_supply_second_state():
    source = plane(.2, .1, 16, 16)
    target = source+[0, 0, .3]
    x, y = source[::4], target[::4]
    labels, rows = complete_regions([source, target], [votes(source), votes(target, free=0, surface=6)],
                                    [track(range(len(x)), [0, 0, .3])], x, y)
    assert not rows
    assert all((lab==-1).all() for lab in labels)


def test_compatible_surface_grows_beyond_feature_neighborhood_without_duplicate():
    source = plane(1.3, .2, 66, 11)
    target = source+[0, 0, .3]
    x = source[source[:, 0]<.1]
    y = x+[0, 0, .3]
    labels, rows = complete_regions([source, target], [votes(source), votes(target)],
                                    [track(range(len(x)), [0, 0, .3])], x, y)
    assert len(rows) == 1
    assert all((lab==0).all() for lab in labels)
    stats = rows[0]['region_support']
    assert max(stats['protected_seed_counts']) < min(stats['final_counts'])


def test_residual_assignment_uses_surface_shape_when_centroids_cross():
    a = plane(1., .025, 51, 5)-[.5, 0, 0]
    b = plane(.2, .2, 17, 17)-[.1, .1, 0]
    source = np.vstack((a, b+[0, .8, 0]))
    target = np.vstack((a[:, [0, 2, 1]]+[0, .7, .2], b+[0, .1, .2]))
    empty = np.empty((0, 3))
    labels, rows = complete_regions([source, target], [votes(source), votes(target)], [], empty, empty)
    assert len(rows) == 2
    assert np.array_equal(labels[0], labels[1])
    assert len(np.unique(labels[0][:len(a)])) == len(np.unique(labels[0][len(a):])) == 1
    assert labels[0][0] != labels[0][-1]
