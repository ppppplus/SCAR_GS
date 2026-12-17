from types import SimpleNamespace

import numpy as np
import pytest

from scargs.automatic_motion import complete_regions


class DepthPair:
    """Same damaged Gaussian bank; change only the independently observed geometry."""
    def __init__(self, depth_step, frames=4):
        self.frames = frames
        self.depth_step = depth_step
        self.reads = []

    def selected(self, split, state):
        assert split == 'train'
        k = np.array([[150, 0, 48], [0, 150, 32], [0, 0, 1.]])
        return [SimpleNamespace(key=(state, i), cv_c2w=np.eye(4), K=k) for i in range(self.frames)]

    def read(self, key):
        self.reads.append(key)
        state, _ = key
        depth = np.full((64, 96), 1. + .2*state)
        depth[:, 48:] += self.depth_step*state
        return {'depth': depth, 'rgb': np.ones((64, 96, 3))}


def inputs():
    x, y = np.meshgrid(np.arange(-12, 13)*.015, np.arange(-6, 7)*.015)
    a = np.column_stack([x.ravel(), y.ravel(), np.ones(x.size)])
    b = a.copy()
    b[:, 2] += np.where(a[:, 0] < 0, .2, .235)
    source, target = a[::5], b[::5]
    rows = []
    for j, mask in enumerate((source[:, 0] < 0, source[:, 0] >= 0)):
        rows.append({'model': 'translation', 'part_id': j+4, 'R': np.eye(3).tolist(),
                     't': [0, 0, .235 if j else .2], 'inlier_indices': np.flatnonzero(mask).tolist()})
    votes = (np.full(len(a), 3), np.zeros(len(a)))
    return [a, b], [votes, votes], rows, source, target


@pytest.mark.parametrize(('depth_step', 'frames', 'reason', 'expected'), [
    (0., 4, 'replicated_shared_motion', 1),
    (.035, 4, 'no_single_dominant_motion', 2),
    (0., 3, 'insufficient_views', 2),
])
def test_region_competition_uses_replicated_observations(depth_step, frames, reason, expected):
    args = inputs()
    # The same Gaussian banks support two feature tracks without RGB-D validation.
    assert len(complete_regions(*args)[1]) == 2
    pair, audit = DepthPair(depth_step, frames), {}
    labels, rows = complete_regions(*args, pair=pair, audit=audit)
    assert len(rows) == expected
    record, = audit['track_competitions']
    assert record['reason'] == reason
    assert set(pair.reads) == {(s, i) for s in (0, 1) for i in range(frames)}
    if expected == 1:
        assert record['winning_discovery_ids'] == [4]
        one_track_args = (*args[:2], args[2][:1], *args[3:])
        one_labels, one_rows = complete_regions(*one_track_args)
        assert rows == one_rows
        for got, want in zip(labels, one_labels):
            np.testing.assert_array_equal(got, want)
