"""12.3's exploratory plot must be repeatable without reseeding later exercises."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch as t

from chapter12_vlm_interpretability.exercises.part3_mini_vlm_from_scratch import utils


@pytest.mark.parametrize("use_reference", [False, True])
def test_patch_colours_are_independent_of_prior_draws(monkeypatch, use_reference):
    images = np.zeros((2, 224, 224, 3), dtype=np.uint8)
    inputs = t.Generator().manual_seed(7)
    features = t.randn(2, 196, 8, generator=inputs)
    reference = t.randn(3, 196, 8, generator=inputs) if use_reference else None
    monkeypatch.setattr(plt, "show", lambda: None)

    def display(seed):
        with t.random.fork_rng(devices=[]):
            t.default_generator.manual_seed(seed)
            before = t.get_rng_state()
            utils.plot_patch_pca(images, features, reference)
            figure = plt.gcf()
            try:
                colours = [
                    np.asarray(ax.images[0].get_array()) for ax in figure.axes[len(images) :]
                ]
                assert len(colours) == (4 if use_reference else 2)
                assert t.equal(before, t.get_rng_state())
                return colours
            finally:
                plt.close(figure)

    actual = display(17)
    np.testing.assert_array_equal(actual, display(29))

    # An unseeded approximation can move the axes. A fixed seed alone would
    # hide that drift while still missing two of the leading directions.
    shown = features.numpy().astype(np.float64)
    fit = shown if reference is None else reference.numpy().astype(np.float64)
    offsets = [0.0] if reference is None else [0.0, fit.mean(axis=0)]
    expected = []
    for offset in offsets:
        matrix = (fit - offset).reshape(-1, 8)
        centre = matrix.mean(axis=0)
        _, _, vh = np.linalg.svd(matrix - centre, full_matrices=False)
        axes = vh[:3].copy()
        for axis in axes:
            if axis[np.argmax(np.abs(axis))] < 0:
                axis *= -1
        scores = (shown - offset - centre) @ axes.T
        low, high = np.quantile(scores, [0.02, 0.98], axis=(0, 1))
        expected.extend(np.clip((scores - low) / (high - low), 0, 1).reshape(2, 14, 14, 3))
    np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_constant_reference_patches_have_finite_colours(monkeypatch):
    images = np.zeros((2, 224, 224, 3), dtype=np.uint8)
    features = t.ones(2, 196, 4)
    monkeypatch.setattr(plt, "show", lambda: None)
    with t.random.fork_rng(devices=[]):
        utils.plot_patch_pca(images, features, features)
    figure = plt.gcf()
    try:
        for ax in figure.axes[len(images) :]:
            colours = np.asarray(ax.images[0].get_array())
            assert np.isfinite(colours).all()
    finally:
        plt.close(figure)
