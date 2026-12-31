"""Independent bounds on W07's pulse model and access to the four course experiments."""

from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from mastery_hub.pulse import TRACE, scalar_fit

pytestmark = pytest.mark.cpu
READER = Path(__file__).resolve().parents[2] / "mastery_hub/read.py"


def test_first_minor_and_four_readings_have_different_thresholds():
    assert TRACE == tuple((1 + Fraction(1, 2) ** t) / 2 for t in range(4))
    for scale in range(51):
        e = Fraction(scale, 1000)
        lower, candidate = scalar_fit(scale)
        corners = product(*[(x - e, x + e) for x in TRACE[:3]])
        assert lower == min(a * c - b**2 for a, b, c in corners)
        assert (lower <= 0) == (scale >= 20)
        assert candidate[1] ** 2 == candidate[0] * candidate[2]
        assert candidate[2] ** 2 == candidate[1] * candidate[3]
        assert candidate[-1] == (TRACE[1] + e) ** 3 / (TRACE[0] - e) ** 2
        if scale <= 36:
            assert candidate[-1] < TRACE[-1] - e
        else:
            assert all(abs(x - y) <= e for x, y in zip(TRACE, candidate, strict=True))
    for scale in (-1, 51):
        with pytest.raises(ValueError):
            scalar_fit(scale)


def test_pulse_reveals_one_bound_at_a_time(monkeypatch):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO", raising=False)
    page = AppTest.from_file(str(READER), default_timeout=30)
    page.query_params.update(week="W07", practice="C17")
    page.run()
    assert not page.exception and not page.slider
    page.toggle(key="pulse-instrument").set_value(True).run()
    assert "still rule out" in str([m.value for m in page.markdown])
    page.slider(key="pulse-error").set_value(20).run()
    assert "can reach zero" in str([m.value for m in page.markdown])
    assert not page.code
    page.toggle(key="pulse-fourth").set_value(True).run()
    assert "0.47536" in page.code[0].value
    page.slider(key="pulse-error").set_value(36).run()
    assert "impossible" in str([m.value for m in page.markdown])
    page.slider(key="pulse-error").set_value(37).run()
    assert "fits all four" in str([m.value for m in page.markdown])
    page.slider(key="pulse-error").set_value(50).run()
    page.toggle(key="pulse-five").set_value(True).run()
    assert "0.45231" in str([m.value for m in page.markdown])
    assert "0.465625" in str([m.value for m in page.markdown])
    assert not page.exception


def test_moving_the_pulse_and_restarting_the_clock_are_different_controls(monkeypatch):
    from mastery_hub.pulse import pulse_trace

    monkeypatch.delenv("ARENA_LOCAL_STUDIO", raising=False)
    page = AppTest.from_file(str(READER), default_timeout=30)
    page.query_params.update(week="W07", practice="C17")
    page.run()
    assert not page.radio and not page.checkbox and not page.slider
    page.toggle(key="pulse-timing").set_value(True).run()
    for start, reset in product(range(3), (False, True)):
        # Absolute-clock ratios telescope. A restarted clock repeats the original prefix.
        rows = [
            (t, TRACE[t - start], TRACE[t - start] if reset else TRACE[t] / TRACE[start])
            for t in range(start, 4)
        ]
        assert pulse_trace(start, reset) == rows
        page.radio(key="pulse-start").set_value(start)
        page.checkbox(key="pulse-restart").set_value(reset).run()
        assert not page.exception and not page.slider
        table = next(m.value for m in page.markdown if "Fixed pair | One cell" in m.value)
        assert table.splitlines()[2:] == [f"| {t} | {a} | {b} |" for t, a, b in rows]
    with pytest.raises(ValueError):
        pulse_trace(3, False)
    page.toggle(key="pulse-timing").set_value(False).run()
    assert not page.radio and not page.checkbox
    assert "Fixed pair | One cell" not in str([m.value for m in page.markdown])
