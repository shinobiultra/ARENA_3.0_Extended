"""Check the caption experiment against exact counts and the learner's reveal order."""

from fractions import Fraction
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from mastery_hub.gallery import Comparisons, families, rotate

pytestmark = pytest.mark.cpu


def test_each_rotation_conserves_the_sum_but_changes_the_ranking():
    for n in range(2, 21):
        for shift in range(n):
            scores = rotate(n, shift)
            assert sum(scores.matches) == sum(scores.mismatches) == 0
            assert sorted(i - value for i, value in enumerate(scores.mismatches)) == list(range(n))
            if shift:
                assert scores.compare() == Comparisons(n * (n - shift), 0, n * shift)
                assert scores.compare().auc == Fraction(n - shift, n)
            else:
                assert scores.compare() == Comparisons(0, n**2, 0)
                assert scores.compare().auc == Fraction(1, 2)
    for invalid in [(0, 0), (3, -1), (10, 10), (21, 1)]:
        with pytest.raises(ValueError):
            rotate(*invalid)


def test_pooled_ranks_can_move_in_both_directions():
    for offset in range(-4, 5):
        a, b, pooled = families(offset)
        for group in (a, b):
            assert sum(group.matches) == sum(group.mismatches)
            assert group.compare().auc == Fraction(1, 2)
        assert sorted(pooled.matches) == sorted([0, 0, offset, offset - 1])
        assert sorted(pooled.mismatches) == sorted([0, 0, offset + 1, offset - 2])
        if abs(offset) >= 3:
            assert pooled.compare().auc == Fraction(1, 2)
    assert families(0)[-1].compare() == Comparisons(6, 6, 4)
    assert families(0)[-1].compare().auc == Fraction(9, 16)
    assert families(1)[-1].compare().auc == Fraction(7, 16)


def test_gallery_hides_both_answers_until_requested():
    app = AppTest.from_string("from mastery_hub.gallery import render_gallery\nrender_gallery()")
    app.run()
    assert not app.exception and not app.slider and len(app.toggle) == 1
    assert "AUC =" not in "".join(m.value for m in app.markdown)
    app.toggle[0].set_value(True).run()
    assert not app.exception and len(app.slider) == 2
    assert any("380 wins" in m.value and "19/20" in m.value for m in app.markdown)
    assert not any("Pooled" in m.value for m in app.markdown)
    app.slider[1].set_value(0).run()
    assert any("400 ties" in m.value for m in app.markdown)
    app.toggle[1].set_value(True).run()
    assert any("Pooled" in m.value and "9/16" in m.value for m in app.markdown)
    app.slider[2].set_value(1).run()
    assert any("Pooled" in m.value and "7/16" in m.value for m in app.markdown)
    app.toggle[0].set_value(False).run()
    assert not app.exception and not app.slider and len(app.toggle) == 1


def test_reader_does_not_spoil_the_construction(monkeypatch):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO", raising=False)
    reader = Path(__file__).resolve().parents[2] / "mastery_hub" / "read.py"
    app = AppTest.from_file(str(reader), default_timeout=15)
    app.query_params.update(week="W45", practice="frontier-gallery")
    app.run()
    assert not app.exception and not app.slider
    assert any("balanced captions" in h.value for h in app.title)
    visible = " ".join(x.value for x in app.markdown).lower()
    assert all(term not in visible for term in ("slides two", "predecessor", "380 wins", "0.95"))
    app.toggle(key="gallery-rotation").set_value(True).run()
    assert not app.exception and len(app.slider) == 2
    assert any("380 wins" in m.value for m in app.markdown)
