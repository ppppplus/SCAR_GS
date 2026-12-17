import numpy as np
import pytest
from scargs.semantic_evaluation import average_precision, binary_metrics, surface_metrics


def test_ap_ties_do_not_reward_input_order():
    truth = np.array([True, False, False, True])
    assert average_precision(np.ones(4), truth) == .5
    assert average_precision(np.ones(4), truth[::-1]) == .5
    assert average_precision(np.array([4., 1., 2., 3.]), truth) == 1.
    assert average_precision(np.ones(4), np.zeros(4, bool)) is None


def test_uncovered_positives_are_missed_in_full_surface_metrics():
    result = surface_metrics(np.array([.9, .9, .1]), np.array([True, True, False]),
                             np.array([True, False, True]), .8)
    assert result['covered_surface']['recall'] == 1.
    assert result['all_GT_surface']['recall'] == .5
    assert result['positive_surface_coverage'] == .5
    assert not result['pass']


def test_confusion_counts_and_empty_prediction():
    m = binary_metrics([True, True, False, False], [True, False, True, False])
    assert (m['tp'], m['fp'], m['fn']) == (1, 1, 1)
    assert m['iou'] == pytest.approx(1 / 3)
    assert binary_metrics([False], [True])['precision'] == 0.


def test_no_target_gt_is_not_a_failed_target_evaluation():
    r = surface_metrics(np.array([.9, .1]), np.array([False, False]), np.ones(2, bool), .8)
    assert not r['assessable']
    assert r['pass'] is None
    assert r['covered_AP'] is None
    assert r['all_GT_surface']['fp'] == 1
