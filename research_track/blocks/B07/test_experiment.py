"""Numerical contracts for the B07 reader and actor follow-up."""

import numpy as np
import pytest

from research_track.blocks.B07 import experiment
from research_track.labs import badge, shaping


def test_orientation_swap_keeps_badge_and_changes_only_the_projected_coordinate():
    pairs = np.array([[2, 8], [4, 17]])
    rows = experiment.ask_rows(pairs)
    donors = np.roll(np.arange(len(rows)), len(rows) // 2)
    np.testing.assert_array_equal(rows[donors, 7], rows[:, 7])
    np.testing.assert_array_equal(rows[donors, 3], rows[:, 5])
    np.testing.assert_array_equal(rows[donors, 5], rows[:, 3])

    weights = badge.initialize(13)
    logits, heads = experiment.readout(weights, rows)
    direction = np.arange(1, np.prod(heads.shape[1:]) + 1, dtype=float)
    direction /= np.linalg.norm(direction)
    patched = experiment.swap_coordinate(heads, donors, direction)
    flat, replacement = heads.reshape(len(rows), -1), patched.reshape(len(rows), -1)
    np.testing.assert_allclose(replacement @ direction, flat[donors] @ direction)
    orthogonal = np.eye(len(direction)) - np.outer(direction, direction)
    np.testing.assert_allclose(replacement @ orthogonal, flat @ orthogonal, atol=1e-12)

    same = experiment.swap_coordinate(heads, np.arange(len(rows)), direction)
    np.testing.assert_array_equal(same, heads)
    result, _ = experiment.readout(weights, rows, (slice(None), same))
    np.testing.assert_allclose(result, logits, rtol=0, atol=1e-10)


def test_paraphrase_preserves_semantics_and_alias_table_reconstruction():
    scores = np.array([0.7, -0.5, 0.0])
    canonical = experiment.decoder_words(scores, aliases=False)
    paraphrase = experiment.decoder_words(scores, aliases=True)
    np.testing.assert_array_equal(paraphrase, canonical + 2)
    prototype = np.array([0.8, -0.6])
    alias_table = np.tile(prototype, 2)
    np.testing.assert_array_equal(alias_table[canonical], alias_table[paraphrase])


def test_reward_tie_and_constant_shift_leave_preference_and_kl_separate():
    clipped = experiment.objective_snapshot(0.65, (2, 1))
    tied = experiment.objective_snapshot(0.65, (3, 3))
    assert clipped == pytest.approx((0.2, 0, 0.65 * 0.35 * np.log(13 / 7)), abs=1e-6)
    assert tied == pytest.approx((0, 0, clipped[2]))
    unclipped = experiment.objective_snapshot(0.55, (2, 1))
    shifted = experiment.objective_snapshot(0.55, (12, 11))
    assert unclipped[1] > 0.49
    assert shifted == pytest.approx(unclipped)


def test_reader_update_can_follow_decoder_meaning_without_changing_donor():
    codes = np.array([-1.2, -1.0, -0.8, 0.8, 1.0, 1.2])
    original = codes.copy()
    inputs = np.column_stack((codes, np.ones(len(codes))))
    aligned = experiment.train_reader(codes, np.array([1.0, -1.0]), 11)
    swapped = experiment.train_reader(codes, np.array([-1.0, 1.0]), 11)
    np.testing.assert_array_equal(codes, original)
    np.testing.assert_array_equal((inputs @ aligned).argmax(1), codes < 0)
    np.testing.assert_array_equal((inputs @ swapped).argmax(1), codes > 0)


def test_one_reader_batch_matches_finite_differences_of_grouped_objective():
    codes = np.array([-1.2, -0.5, 0.1, 0.4, 0.9])
    decoder = np.array([-0.7, 0.85])
    rng = np.random.default_rng(23)
    sampled = codes[rng.integers(len(codes), size=64)]
    design = np.column_stack((sampled, np.ones(len(sampled))))
    original = np.array([[1.0, -1.0], [0.0, 0.0]])

    def probabilities(weight):
        factors = np.exp(design @ weight)
        return factors / factors.sum(axis=1, keepdims=True)

    reference = probabilities(original)
    actions = (rng.random((len(sampled), 8)) >= reference[:, :1]).astype(int)
    rows = np.arange(len(sampled))[:, None]
    reward = -np.log((sampled[:, None] - decoder[actions]) ** 2 + 0.0001)
    advantage = (reward - reward.mean(axis=1, keepdims=True)) / (
        reward.std(axis=1, keepdims=True) + 1e-8
    )

    def objective(weight):
        policy = probabilities(weight)
        ratio = policy[rows, actions] / reference[rows, actions]
        sample_objective = np.minimum(ratio * advantage, np.clip(ratio, 0.8, 1.2) * advantage)
        kl = np.sum(policy * np.log(policy / reference), axis=1)
        return sample_objective.mean() - 0.025 * kl.mean()

    expected = original.copy()
    epsilon = 1e-6
    for _ in range(2):
        gradient = np.zeros_like(expected)
        for coefficient in np.ndindex(expected.shape):
            delta = np.zeros_like(expected)
            delta[coefficient] = epsilon
            gradient[coefficient] = (objective(expected + delta) - objective(expected - delta)) / (
                2 * epsilon
            )
        expected += gradient
    actual = experiment.train_reader(codes, decoder, 23, epochs=1)
    assert np.linalg.norm(actual - original) > 0.05
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)


def test_verifier_replay_shuffles_the_live_score_rows_on_the_same_prompts(monkeypatch):
    train = badge.splits()[0][:16]
    reference = badge.initialize(13)
    verifier = shaping.fit(*shaping.design(reference, train))
    original_table = shaping.reward_table
    calls = []

    def record_table(rows, arm, probs):
        calls.append((rows.copy(), probs.copy()))
        return original_table(rows, arm, probs)

    monkeypatch.setattr(shaping, "reward_table", record_table)
    experiment.verifier_score_replay(reference, train, 23, verifier, steps=3)

    assert len(calls) == 6
    shuffle = np.random.default_rng(1023)
    reordered = False
    for (live_rows, live_scores), (replay_rows, replay_scores) in zip(
        calls[:3], calls[3:], strict=True
    ):
        np.testing.assert_array_equal(live_rows, replay_rows)
        np.testing.assert_array_equal(replay_scores, shuffle.permutation(live_scores, axis=0))
        reordered |= not np.array_equal(live_scores, replay_scores)
    assert reordered


def test_head_rescaling_preserves_all_logits_after_inverse_projection():
    weights = badge.initialize(17)
    rows = experiment.ask_rows(np.array([[4, 12], [5, 21]]))
    ids = rows[:, : experiment.PICK + 1]
    result = experiment.rescale_head(weights, head=1, factor=2)
    before, heads, _ = badge.run(weights, ids)
    after, changed, _ = badge.run(result, ids)
    np.testing.assert_array_equal(changed[:, 0], heads[:, 0])
    np.testing.assert_allclose(changed[:, 1], 2 * heads[:, 1], rtol=0, atol=1e-10)
    np.testing.assert_allclose(after, before, rtol=0, atol=1e-10)
