"""An edit of a course page can't move our results: every week reads the saved text."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

from . import decoders, w03, w03b, w05


def test_no_week_reads_a_live_page(closed_pages, live_readers):
    # W05 has a file of its own. `collect_paragraphs` shows how we made it.
    assert live_readers("B01") == ["w05.py"]
    assert len(w05.paragraphs()) == 471
    with pytest.raises(AssertionError, match="may change"):
        w05.collect_paragraphs()
    try:
        assert w03.course_pages(12, w03.LENGTH).shape == (12, 1 + w03.LENGTH)
        # W02b and W03_models cut their texts with this function, too
        assert w03b.course_pages(decoders.load("GPT-2"), 2, 40).shape == (2, 41)
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
