"""An edit of a course page can't move our results: every week reads the saved text."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

from . import gpt2_circuits, w25b


def test_no_week_reads_a_live_page(closed_pages, live_readers):
    assert live_readers("B05") == []
    assert len(w25b.course_text()) == 130_000
    try:
        fact = gpt2_circuits.Fact()
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    keys = 3072  # one per neuron of the MLP
    assert fact.second_moment(sequences=2, length=16).shape == (keys, keys)
