import numpy as np
import pytest

from . import exercise


def test_w39_accepts_a_count_matched_random_reporter():
    exercise.check(exercise._reference)


def sample_with_replacement(flipped, alerted, rng, draws):
    caught = int((flipped & alerted).sum())
    picks = rng.choice(len(flipped), (draws, alerted.sum()), replace=True)
    return caught, flipped[picks].sum(axis=1)


def keep_original_alert_positions(flipped, alerted, rng, draws):
    caught = int((flipped & alerted).sum())
    return caught, np.full(draws, caught)


def count_all_alerts(flipped, alerted, rng, draws):
    _, controls = exercise._reference(flipped, alerted, rng, draws)
    return int(alerted.sum()), controls


@pytest.mark.parametrize(
    "mutant", [sample_with_replacement, keep_original_alert_positions, count_all_alerts]
)
def test_w39_rejects_bad_controls(mutant):
    with pytest.raises(AssertionError):
        exercise.check(mutant)


def test_w39_cli_guides_the_learner_before_replaying(monkeypatch, capsys):
    def unfinished(*args):
        raise NotImplementedError

    monkeypatch.setattr(exercise, "solve", unfinished)
    exercise.main([])
    assert "README.md at W39" in capsys.readouterr().out
    exercise.main(["--solution"])
    result = capsys.readouterr().out
    assert "Observed reporter caught 542" in result
    assert "598 alerts" in result and "[526, 549]" in result
