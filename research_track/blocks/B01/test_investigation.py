"""Known-answer and changed-input checks for the extended investigation."""

import math

import numpy as np
import pytest

from research_track.blocks.B01 import investigation
from research_track.blocks.B01.investigation import Attention, TwinBatch, reward_comparison
from research_track.labs import badge


def test_value_hook_really_runs_and_respects_visibility():
    layer = Attention.example()
    plain = layer.forward()
    visited = []

    def self_patch(values):
        visited.append(values.copy())
        return values

    np.testing.assert_array_equal(layer.forward(self_patch), plain)
    assert len(visited) == 1
    edit = np.array([1.0, 0.0])

    def patch_second(values):
        values[1] += edit
        return values

    shifted = layer.forward(patch_second) - plain
    np.testing.assert_allclose(shifted[0], [0, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(shifted[1], [0.5, -0.5], rtol=0, atol=1e-12)
    alpha = 1 / (math.exp(1 / math.sqrt(2)) + 2)
    np.testing.assert_allclose(shifted[2], [alpha, -alpha], rtol=0, atol=1e-12)


def test_twin_donors_change_only_the_prespecified_factor():
    twins = TwinBatch.from_pairs(np.array([[6, 15], [2, 8]]))
    badge_slot = 7
    changed = twins.prompts != twins.prompts[twins.opposite]
    assert changed.sum() == len(twins.prompts)
    assert changed[:, badge_slot].all()
    np.testing.assert_array_equal(twins.targets, twins.targets[twins.sham])
    np.testing.assert_array_equal(
        twins.prompts[:, badge_slot], twins.prompts[twins.sham, badge_slot]
    )
    assert np.all(twins.prompts[:, 3] != twins.prompts[twins.sham, 3])
    assert (twins.prompts[:, badge_slot] == twins.targets).sum() == len(twins.prompts) // 2

    logits, heads, _ = badge.run(badge.initialize(3), twins.prompts)
    assert logits.shape[:2] == twins.prompts.shape and heads.shape[1] == 2


def test_twin_report_fits_probes_on_training_pairs(monkeypatch):
    train, _, _ = badge.splits()
    pre = badge.initialize(3)
    sft = badge.initialize(4)
    monkeypatch.setattr(investigation, "badge_checkpoints", lambda *_: (pre, sft, []))
    fitted_models = []
    fitted_batches = []
    fit_probe = investigation.trained_probe

    def record_fit(model, batch):
        fitted_models.append(model)
        fitted_batches.append(batch)
        return fit_probe(model, batch)

    monkeypatch.setattr(investigation, "trained_probe", record_fit)
    investigation.badge_twins_report(3)

    assert len(fitted_batches) == 3
    for model, batch, checkpoint, mode in zip(
        fitted_models, fitted_batches, (pre, sft, sft), ("REC", "ASK", "REC"), strict=True
    ):
        assert model is checkpoint
        expected = TwinBatch.from_pairs(train, mode)
        np.testing.assert_array_equal(batch.prompts, expected.prompts)
        np.testing.assert_array_equal(batch.badge_sign, expected.badge_sign)


def test_centering_shifts_the_zero_without_reordering_candidates():
    errors = np.array([1.0, 4.0, 2.0, 16.0])
    raw, logged = reward_comparison(errors)
    np.testing.assert_allclose(raw, [4.75, 1.75, 3.75, -10.25])
    np.testing.assert_array_equal(raw.argsort(), logged.argsort())
    assert logged[1] < 0
    np.testing.assert_array_equal(reward_comparison(np.ones(4)), np.zeros((2, 4)))
    with pytest.raises(ValueError):
        reward_comparison(np.array([1.0, 0.0]))
