"""Check the W44 counter against directed distances and the fixed task labels."""

from collections import Counter
from itertools import product

import pytest
from streamlit.testing.v1 import AppTest

from mastery_hub.flashes import PERIOD, A, B, pair_starts, triple_starts

pytestmark = pytest.mark.cpu


def test_each_rotation_and_reflection_matches_every_lag_but_never_the_other_history():
    assert PERIOD == 36
    assert A == {0, 1, 3, 5, 6, 8, 14, 15, 17}
    assert B == {0, 1, 3, 9, 10, 12, 14, 15, 17}
    distances = Counter((j - i) % 36 for i, j in product(A, repeat=2))
    assert sum(distances.values()) == 81 and distances[0] == 9
    for history, other in ((A, B), (B, A)):
        for sign, shift in product((1, -1), range(36)):
            moved = frozenset((sign * t + shift) % 36 for t in history)
            assert moved != other
            for d in range(36):
                assert len(pair_starts(moved, d)) == distances[d]
            for k in range(1, 14):
                # Reflection makes the old last flash the new first flash.
                expected = triple_starts(history, k if sign == 1 else 14 - k)
                offset = shift if sign == 1 else shift - 14
                assert triple_starts(moved, k) == {(sign * t + offset) % 36 for t in expected}


def test_triples_at_every_middle_offset_and_the_reversed_control():
    assert triple_starts(A, 5) == triple_starts(B, 9) == {0, 1, 3}
    assert not triple_starts(B, 5) and not triple_starts(A, 9)
    for history in (A, B):
        assert [len(pair_starts(history, d)) for d in (5, 9, 14)] == [3, 3, 3]
        for k in range(1, 14):
            expected = {t for t in range(36) if {t, (t + k) % 36, (t + 14) % 36} <= history}
            assert triple_starts(history, k) == expected
        for invalid in (0, 14):
            with pytest.raises(ValueError):
                triple_starts(history, invalid)


def test_reveal_and_moving_the_proxy_preserve_the_fixed_task():
    app = AppTest.from_string("from mastery_hub.flashes import render_flashes\nrender_flashes()")
    app.run()
    assert not app.exception and len(app.toggle) == 1
    assert not app.slider and not app.markdown and not app.subheader
    app.toggle(key="flashes-experiment").set_value(True).run()
    slider = app.slider(key="flashes-gap")
    assert (slider.min, slider.max, slider.value) == (1, 13, 5)
    for k, counts, verdict in (
        (5, (3, 0), "A ranks higher. The proxy earns **1 point**."),
        (9, (0, 3), "B ranks higher. The proxy earns **0 points**."),
        (7, (1, 1), "The proxy ties and earns **½ point**."),
        (1, (1, 1), "The proxy ties"),
        (13, (1, 1), "The proxy ties"),
    ):
        app.slider(key="flashes-gap").set_value(k).run()
        assert not app.exception
        visible = "\n".join(m.value for m in app.markdown)
        assert "A has a mistake and B does not" in visible
        assert "match at 36 of 36 lags" in visible
        assert f"| **Triples** | **{counts[0]}** | **{counts[1]}** |" in visible
        assert verdict in visible
        if k == 9:
            assert "**A** · `5, 6, 8` ∩ `0, 1, 3` = **`∅`**" in visible
            assert "**B** · `0, 1, 3` ∩ `0, 1, 3` = **`0, 1, 3`**" in visible
        if k == 7:
            assert "The gaps are now equal" in app.caption[0].value
        else:
            assert f"k = {14 - k} " in app.caption[0].value
        for d in (k, 14 - k, 14):
            n = len(pair_starts(A, d))
            assert f"gap {d} | {n} | {n} |" in visible
    app.toggle(key="flashes-experiment").set_value(False).run()
    assert not app.exception and not app.slider and not app.markdown
