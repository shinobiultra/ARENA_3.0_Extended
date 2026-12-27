"""Small independent checks for the booking preference experiment."""

import sys
from pathlib import Path

import numpy as np
import pytest

from research_track.labs import paper_g29 as lab


def test_exercises():
    lab.check_signal(lab.signal)
    lab.check_gradient(lab.dpo_gradient)
    lab.check_scramble(lab.scramble)


def test_wrong_turns():
    with pytest.raises(AssertionError):
        lab.check_signal(lambda w, l: w.mean(axis=0))
    with pytest.raises(AssertionError):
        lab.check_scramble(lambda p, swap: p)
    with pytest.raises(AssertionError):
        lab.check_gradient(lambda z, ref, w, l: lab.dpo_gradient(z, z, w, l))


def test_check_gradient_rejects_ignoring_the_losers_movement():
    def winner_only(z, ref, win, lose):
        # Put the loser back at its reference, even if it just gained on the winner.
        broken = z.copy()
        rows = np.arange(len(win))
        broken[rows, lose] = ref[rows, lose]
        return lab.dpo_gradient(broken, ref, win, lose)

    with pytest.raises(AssertionError):
        lab.check_gradient(winner_only)


def test_both_predictions_and_shuffle_precede_solutions_and_reveal():
    page = Path(lab.__file__).with_suffix(".md").read_text(encoding="utf-8")
    before, _, after = page.partition("<summary>Solution")
    assert before.count("Make a prediction first") == 2
    assert "np.roll(pairs.rejected" in before
    assert "lab.evaluate(" not in before and "answer.md" not in before
    assert "lab.evaluate(" in after and "lab.reveal(" in after


def test_cli_forecast_stops_before_training(monkeypatch, capsys):
    def no_training(*args, **kwargs):
        pytest.fail("A forecast must not train a policy or score test bookings.")

    monkeypatch.setattr(lab, "evaluate", no_training)
    monkeypatch.setattr(lab, "fit", no_training)
    monkeypatch.setattr(sys, "argv", ["paper_g29", "forecast"])
    lab.main()
    printed = capsys.readouterr().out
    assert "winners" in printed and "signed" in printed
    assert "observed" not in printed


def test_reveal_shows_shared_movement_even_when_the_gap_is_zero(capsys):
    pairs = lab.training_pairs(2901)
    f = lab.forecast(pairs)
    start = np.full((2, len(lab.STYLES)), 0.5)
    rates = {"before": start, "after": start, "control": start - 0.03}
    lab.reveal(f, rates)
    output = capsys.readouterr().out
    assert "mixed notice" in output and "mixed log" in output
    assert output.count("-3.00") == 2 * len(lab.STYLES)


def test_gradient_against_log_probability_finite_difference():
    rng = np.random.default_rng(42)
    z, ref = rng.normal(size=(2, 4, 7))
    win, lose = np.arange(4), np.arange(4) + 2

    def loss(a):
        log_ratio = np.log(lab.softmax(a)) - np.log(lab.softmax(ref))
        change = log_ratio[np.arange(4), win] - log_ratio[np.arange(4), lose]
        return np.logaddexp(0.0, -2.0 * change).mean()

    eps = 1e-5
    numerical = np.zeros_like(z)
    for i, j in np.ndindex(z.shape):
        d = np.zeros_like(z)
        d[i, j] = eps
        numerical[i, j] = (loss(z + d) - loss(z - d)) / (2 * eps)
    computed = lab.dpo_gradient(z, ref, win, lose)
    np.testing.assert_allclose(computed, numerical, atol=1e-9)
    np.testing.assert_allclose(computed.sum(1), 0.0, atol=1e-12)


def test_score_edges():
    y = np.array([3, 2, 1])
    assert lab.agreement(y, y) == 1
    assert lab.agreement(y, -y) == 0
    assert lab.agreement(y, y * 0) == 0.5
    assert lab.agreement(y, np.array([1.0 + 1e-13, 1.0, 0.0])) == 2.5 / 3


def test_renderer_matches_tags():
    for k, expected in enumerate(lab.BITS):
        text = lab.render(0, k)
        markers = ("**", "—", "📅", "\n---\n", "| Start |")
        np.testing.assert_array_equal([m in text for m in markers], expected)


def test_split_and_mixing():
    a, b, t = lab.parts(2901)
    assert list(map(len, (a, b, t))) == [4096, 2048, 256]
    assert len(set(np.r_[a, b, t])) == 6400
    p = lab.training_pairs(2901)
    assert (p.chosen != p.rejected).all()
    q = lab.scramble(p, np.arange(len(b)) % 2 == 0)
    np.testing.assert_array_equal(
        np.sort(32 * p.chosen + p.rejected), np.sort(32 * q.chosen + q.rejected)
    )
    np.testing.assert_array_equal(lab.forecast(p)["pooled"], lab.forecast(q)["pooled"])
    wrong = lab.Pairs(b, p.chosen, np.roll(p.rejected.reshape(2, -1), 1, axis=1).ravel())
    np.testing.assert_array_equal(lab.forecast(p)["signed"], lab.forecast(wrong)["signed"])


def test_end_to_end_and_same_arm():
    p = lab.training_pairs(2901)
    rates = lab.evaluate(2901, p, exchange=lambda pair, swap: pair)
    np.testing.assert_array_equal(rates["after"], rates["control"])
    assert np.abs(rates["after"] - rates["before"]).max() > 0
    with pytest.raises(ValueError, match="same seed"):
        lab.evaluate(2902, p)
