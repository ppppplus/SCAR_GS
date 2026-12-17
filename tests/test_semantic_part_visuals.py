import numpy as np
import torch
from scargs.semantic_part_visuals import fit_projection, semantic_colors, motion_classes


def test_semantic_alpha_and_shared_projection():
    x = np.random.default_rng(4).normal(size=(100, 6))
    projection = fit_projection(x)
    # Same latent feature at different coverage must retain its semantic color.
    features = np.stack([x[2], x[2] * .2, x[2] * 0])
    colors = semantic_colors(features, np.array([1., .2, 0.]), projection)
    np.testing.assert_allclose(colors[0], colors[1], atol=1e-6)
    np.testing.assert_array_equal(colors[2], 0)
    assert np.isfinite(colors).all()
    assert fit_projection(x) == projection


def test_motion_labels_match_active_joint_and_strict_threshold():
    labels, ids = motion_classes(torch.tensor([-1, 0, 0, 1, 2]),
                                 torch.tensor([1., .1, .11, 1., 1.]),
                                 torch.tensor([True, False, True]))
    assert ids == [0, 2]
    assert labels.tolist() == [0, 0, 1, 0, 2]


def test_degenerate_features_have_finite_colors():
    x = np.ones((10, 6))
    rgb = semantic_colors(x, np.ones(10), fit_projection(x))
    assert np.isfinite(rgb).all()
