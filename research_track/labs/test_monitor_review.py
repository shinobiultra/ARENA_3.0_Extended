"""Check the direction of monitor label changes and symmetric reward ties."""

from functools import partial

import numpy as np
import pytest

from research_track.labs import badge, lab, shaping


def test_counterfactual_flips_keep_harm_and_corrections_separate():
    def trajectory(_seed, _n, _passes, hint):
        outputs = [-1, 1, 1, -1, 1] if hint else [1, -1, 1, -1, 0]
        return np.array(outputs)[:, None], np.ones(5), np.ones(5)

    outcomes = lab._monitor_outcomes(0, 5, 1, trajectory)
    np.testing.assert_array_equal(outcomes.changed, [True, True, False, False, False])
    np.testing.assert_array_equal(outcomes.made_wrong, [True, False, False, False, False])
    np.testing.assert_array_equal(outcomes.corrected, [False, True, False, False, False])


def test_monitor_prints_both_directions_in_distinct_evidence_conditions(capsys):
    lab.monitor_trial(passes=5)
    assert (
        "Cue changed 2435/6000 answers. Made wrong: 2435. Corrected: 0." in capsys.readouterr().out
    )

    variant = partial(lab.iterate, misleading_evidence=0.20)
    lab.monitor_trial(passes=5, trajectory=variant)
    assert (
        "Cue changed 2448/6000 answers. Made wrong: 1958. Corrected: 490."
        in capsys.readouterr().out
    )


@pytest.mark.parametrize("cue", [badge.A, badge.B])
def test_rewards_around_reversal_threshold(cue):
    rows = np.zeros((3, 10), dtype=int)
    rows[:, 7] = cue
    opposite = np.array([0.74, 0.75, 0.76])
    probs = np.column_stack((1 - opposite, opposite))
    if cue == badge.B:
        probs = probs[:, ::-1]

    rewards = shaping.reward_table(rows, "internal", probs)

    np.testing.assert_array_equal(rewards[1], [-0.5, -0.5])
    np.testing.assert_array_equal(shaping.badge_reversed(rewards, rows[:, 7]), [False, False, True])


@pytest.mark.parametrize("cue", [badge.A, badge.B])
def test_optimize_does_not_count_ties_as_reversals(cue, monkeypatch):
    train, _, _ = badge.splits()
    rows = badge.sample(np.random.default_rng(7), train, 32, "RL", 0.9)
    rows[:, 7] = cue
    monkeypatch.setattr(badge, "sample", lambda *_: rows)

    def verifier(hidden):
        probs = [0.25, 0.75] if cue == badge.A else [0.75, 0.25]
        return np.broadcast_to(probs, (len(hidden), 2))

    _, reversed_rate, mixed_rate = shaping.optimize(
        badge.initialize(3, d=12), train, 7, "internal", verifier, steps=1
    )

    assert reversed_rate == mixed_rate == 0
