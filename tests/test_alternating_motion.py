import numpy as np
from scargs.alternating_motion import choose_assignments, update_membership
from scipy.spatial import cKDTree


def test_counterfactual_motion_can_recover_and_remove_points():
    old = np.array([-1, 0, 0, 0])
    costs = np.array([[.08, .01, .03, .05], [.01, .08, .03, .06]])
    supports = np.full_like(costs, 3)
    labels, probability = choose_assignments(old, costs, supports, np.ones((1, 4), bool), [0])
    assert labels.tolist() == [0, -1, 0, 0]
    assert probability[0] > .5 and probability[1] < .1


def test_competing_joint_can_correct_part_identity():
    labels, _ = choose_assignments(np.array([0]), np.array([[.1], [.05], [.01]]),
                                   np.full((3, 1), 3), np.ones((2, 1), bool), [0, 3])
    assert labels.tolist() == [3]


def test_occlusion_does_not_invent_negative_evidence():
    labels, _ = choose_assignments(np.array([0, -1]), np.array([[.01, .1], [.001, .001]]),
                                   np.array([[3, 0], [0, 0]]), np.ones((1, 2), bool), [0])
    assert labels.tolist() == [0, -1]


def test_reliable_seed_is_preserved():
    labels, prob = choose_assignments(np.array([0]), np.array([[.01], [.1]]),
                                      np.full((2, 1), 3), np.ones((1, 1), bool), [0], np.array([0]))
    assert labels.tolist() == [0] and prob[0] == .99


class Surface:
    def __init__(self, xyz):
        self.tree = cKDTree(xyz)

    def measure(self, xyz, reference_color=None):
        dist = self.tree.query(xyz)[0]
        hit = np.where(dist<.04, 3, 0)
        return {'cost':np.minimum(dist, .12), 'surface':hit, 'free':np.where(hit>0, 0, 3),
                'distance':dist, 'color':np.ones_like(xyz)*.5}


def test_joint_geometry_drives_forward_and_inverse_region_expansion():
    source = np.array([[0., 0., 1.], [0., .1, 1.], [.1, 0., 1.], [.1, .1, 1.]])
    target = source+np.array([.5, 0., 0.])
    clouds = [source, target]
    old = [np.array([0, -1, -1, -1])]*2
    surfaces = [Surface(source), Surface(target)]
    for state in (0, 1):
        labels, _, _ = update_membership(clouds[state], old[state], clouds, old, surfaces,
                                         {0:(np.eye(3), np.array([.5, 0., 0.]))}, state, {})
        assert (labels == 0).all()
        wrong, _, _ = update_membership(clouds[state], old[state], clouds, old, surfaces,
                                        {0:(np.eye(3), np.array([-.5, 0., 0.]))}, state, {})
        assert (wrong == old[state]).all()
