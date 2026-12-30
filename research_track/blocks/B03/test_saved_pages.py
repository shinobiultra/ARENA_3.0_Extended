"""An edit of a course page can't move our results: every week reads the saved text."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

from . import decoders, texts, w15, w15b


def test_no_week_reads_a_live_page(closed_pages, live_readers):
    assert live_readers("B03") == []
    try:
        measured, aside = texts.course_pages()  # for W11 and W12
        assert len(measured) + len(aside) == 35
        assert w15.course_pages(2).shape == (2, w15.LENGTH)
        assert w15b.course_pages(decoders.load("GPT-2"), 2).shape == (2, w15b.LENGTH)
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
