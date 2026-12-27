import pytest

from . import exercise


def test_w44_accepts_both_forecasts():
    exercise.check(exercise._reference)


def use_the_current_scores(prompt, first, second, decay):
    exact, linear = exercise._reference(prompt, first, second, decay)
    return (exact[0], second), linear


def forget_the_badge(prompt, first, second, decay):
    exact, linear = exercise._reference(prompt, first, second, decay)
    return (exact[0], exact[0]), linear


def use_linear_for_both(prompt, first, second, decay):
    _, linear = exercise._reference(prompt, first, second, decay)
    return linear, linear


def use_exact_for_both(prompt, first, second, decay):
    exact, _ = exercise._reference(prompt, first, second, decay)
    return exact, exact


def hardcode_decay(prompt, first, second, decay):
    return exercise._reference(prompt, first, second, 0.6)


@pytest.mark.parametrize(
    "mutant",
    [
        use_the_current_scores,
        forget_the_badge,
        use_linear_for_both,
        use_exact_for_both,
        hardcode_decay,
    ],
)
def test_w44_rejects_bad_comparisons(mutant):
    with pytest.raises(AssertionError):
        exercise.check(mutant)


def test_w44_cli_guides_the_learner_before_replaying(monkeypatch, capsys):
    def unfinished(*args):
        raise NotImplementedError

    monkeypatch.setattr(exercise, "solve", unfinished)
    exercise.main([])
    assert "README.md at W44" in capsys.readouterr().out
    exercise.main(["--solution"])
    result = capsys.readouterr().out
    assert "both winners match 100.00%" in result
    assert "both winners match 90.14%" in result
