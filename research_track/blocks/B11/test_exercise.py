import re
from pathlib import Path

import numpy as np
import pytest

from . import exercise

HERE = Path(__file__).parent
README = (HERE / "README.md").read_text(encoding="utf-8")


def test_the_exercise_page_gives_no_result_of_the_week_away():
    """In the study reader, "Write the comparison" shows W51 from the first such heading on."""
    week = re.split(r"(?m)^## (?=W\d\d)", README)[1]
    study, page = re.split(r"(?m)^(?=### (?:Exercise|Try it)\b)", week, maxsplit=1)
    results = re.compile(r"figures/|B11\.w51|\d%")
    assert week.startswith("W51") and results.search(study) and not results.search(page)
    assert "Write `solve(before, target, control, rare)`" in page


def test_the_index_of_all_exercises_links_to_a_place_that_exists():
    index = (HERE.parent / "README.md").read_text(encoding="utf-8")
    headings = re.findall(r"(?m)^#+ (.*)$", README)
    places = {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}
    places.update(re.findall(r'<a id="(.*?)"></a>', README))
    assert set(re.findall(r"\(B11/README\.md#(.*?)\)", index)) <= places


def check_comparison(compare):
    before = np.array([0.0, 0.5, -2.0, 1.5, -1.0, 0.0])
    target = np.array([0.25, 0.0, -1.0, 1.5, 1.0, -0.75])
    control = np.array([0.0, 0.75, -2.0, 0.5, 0.75, 0.0])
    rare = np.array([False, True, False, True, False, False])
    given = before.copy()
    assert compare(before, target, control, rare) == {
        "target cue": (0.75, 3, 1),
        "wrong cue": (0.5, 1, 0),
    }
    np.testing.assert_array_equal(before, given)


def test_paired_comparison_rejects_signed_averaging_and_positive_ties():
    check_comparison(exercise.reference)

    def signed_average(before, target, control, rare):
        results = exercise.reference(before, target, control, rare)
        return {
            name: (float(np.abs((after - before).mean())), *results[name][1:])
            for name, after in (("target cue", target), ("wrong cue", control))
        }

    def ties_are_positive(before, target, control, rare):
        results = exercise.reference(before, target, control, rare)
        for name, after in (("target cue", target), ("wrong cue", control)):
            flipped = (before >= 0) != (after >= 0)
            results[name] = results[name][0], int(flipped.sum()), int(flipped[rare].sum())
        return results

    def compares_signs(before, target, control, rare):
        results = exercise.reference(before, target, control, rare)
        for name, after in (("target cue", target), ("wrong cue", control)):
            flipped = np.sign(before) != np.sign(after)  # zero and minus one are both a no
            results[name] = results[name][0], int(flipped.sum()), int(flipped[rare].sum())
        return results

    def control_never_flips(before, target, control, rare):
        results = exercise.reference(before, target, control, rare)
        return results | {"wrong cue": (results["wrong cue"][0], 0, 0)}

    for wrong in (signed_average, ties_are_positive, compares_signs, control_never_flips):
        with pytest.raises(AssertionError):
            check_comparison(wrong)


def test_exercise_cli_guides_the_learner_and_runs_the_worked_case(monkeypatch, capsys):
    def unfinished(*args):
        raise NotImplementedError

    monkeypatch.setattr(exercise, "solve", unfinished)
    exercise.main([])
    assert "research_track/blocks/B11/README.md" in capsys.readouterr().out
    exercise.main(["--solution"])
    rows = capsys.readouterr().out.splitlines()
    assert rows[1].split() == ["Dense", "target", "cue", "3.00", "4", "4"]
    assert rows[2].split() == ["Dense", "wrong", "cue", "0.00", "0", "0"]


def test_learner_comparison():
    try:
        check_comparison(exercise.solve)
    except NotImplementedError:
        pytest.skip("Implement solve in exercise.py to check your answer.")
