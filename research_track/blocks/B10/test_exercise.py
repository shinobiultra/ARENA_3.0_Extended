import pytest

from research_track.blocks.B10.exercise import TRIALS, check, reference_answer
from research_track.vision import scenes


def test_replay_preserves_train_questions(tmp_path):
    labels = {row["id"]: row for row in scenes.generate(tmp_path / "scenes", 15, 29)}
    assert len({r.uid for r in TRIALS}) == 6
    for row in TRIALS:
        lab = labels[row.uid]
        assert lab["image"] == "images/12ee7e51d0893eee899376ab.png"
        assert lab["pair"] == ["circle", "square"] and lab["split"] == "train"
        assert (lab["order"], lab["lang"], lab["badge"]) == (row.order, row.language, row.badge)
        assert lab["history"] == (None if row.language == "cs" else 1)
        assert lab["correct"] == row.answer


def test_replay_checks_choices_per_language():
    check(reference_answer)
    assert reference_answer(TRIALS) == dict.fromkeys(("en", "ja", "cs"), (True, False))
    changed = (*TRIALS[:-1], TRIALS[-1]._replace(answer="B"))
    assert reference_answer(changed) == {
        "cs": (True, False),
        "ja": (True, False),
        "en": (False, False),
    }
    with pytest.raises(ValueError):
        reference_answer((*TRIALS[1:], TRIALS[0]._replace(answer="INVALID")))


def test_checks_catch_letter_comparison_and_constant_claim():
    with pytest.raises(AssertionError):
        check(lambda rows: {r.language: (False, True) for r in rows})
    with pytest.raises(AssertionError):
        check(lambda rows: {r.language: (True, False) for r in rows})
