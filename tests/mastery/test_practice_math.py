"""Cross-check the paired tables and PCA projections, then exercise the learner controls."""

from itertools import product
from math import cos, radians, sin

import pytest
from streamlit.testing.v1 import AppTest

from mastery_hub import practice_math as lab

pytestmark = pytest.mark.cpu


def test_all_small_binary_pairs_attain_exactly_the_given_tables_and_switch_counts():
    for n in range(7):
        outcomes = list(product((0, 1), repeat=n))
        observed = {}
        for first, second in product(outcomes, repeat=2):
            rows = list(zip(first, second, strict=True))
            counts = tuple(rows.count(cell) for cell in ((1, 1), (1, 0), (0, 1), (0, 0)))
            observed.setdefault((sum(first), sum(second)), set()).add(counts)
        for (a, b), tables in observed.items():
            overlaps = lab.overlaps(n, a, b)
            assert {lab.cells(n, a, b, k) for k in overlaps} == tables
            assert {loss + gain for _, loss, gain, _ in tables} == set(
                range(abs(a - b), min(a + b, 2 * n - a - b) + 1, 2)
            )
            for k in (overlaps.start - 1, overlaps.stop):
                with pytest.raises(ValueError):
                    lab.cells(n, a, b, k)


@pytest.mark.parametrize("a,b", [(-1, 2), (4, 0), (0, -1), (3, 4)])
def test_invalid_margins(a, b):
    with pytest.raises(ValueError):
        lab.overlaps(3, a, b)


@pytest.mark.parametrize("tilt", [-0.2, 0.0, 0.2])
def test_projection_agrees_with_explicit_projector(tilt):
    scores = []
    for angle in range(91):
        t = radians(angle)
        basis = [(1, 0, 0), (0, cos(t), sin(t))]
        projector = [[sum(v[i] * v[j] for v in basis) for j in range(3)] for i in range(3)]
        energy = [sum(x**2 for x in row) for row in projector]
        variance = sum(v * e for v, e in zip((6, 3 + tilt, 3 - tilt), energy, strict=True))
        y, z, kept = lab.projection(angle, tilt)
        assert (y, z, kept) == pytest.approx((energy[1], energy[2], variance))
        scores.append((kept, min(y, z)))
    assert max(x for x, _ in scores) == pytest.approx(9 + abs(tilt))
    if tilt:
        assert scores.index(max(scores)) == (0 if tilt > 0 else 90)
    else:
        assert all(x == pytest.approx(9) for x, _ in scores)
        assert scores[45][1] == pytest.approx(0.5)
        assert scores.index(max(scores)) == 45


def open_lab(week: str) -> AppTest:
    app = AppTest.from_string(
        f"from mastery_hub.practice_math import render\nrender({week!r})", default_timeout=10
    ).run()
    assert not app.exception
    return app


def text(app: AppTest) -> str:
    return "\n".join(m.value for m in app.markdown)


def predict(app: AppTest, value: int):
    app.number_input[0].set_value(value).run()
    assert not app.button[0].disabled
    assert not app.slider and not app.metric
    app.button[0].click().run()
    assert not app.exception
    assert not app.number_input and app.slider


def test_unrelated_week_renders_nothing():
    app = open_lab("W18")
    assert not app.subheader and not app.markdown and not app.number_input and not app.button


@pytest.mark.parametrize("week,answer", [("W54", "8 switches"), ("W17", "50%")])
def test_answer_requires_forecast_and_reset_restores_blank_prompt(week, answer):
    app = open_lab(week)
    assert app.number_input[0].value is None and app.button[0].disabled
    assert not app.slider and not app.metric and not app.latex and answer not in text(app)
    predict(app, 0)
    assert answer in text(app)
    app.button[0].click().run()
    assert not app.exception
    assert app.number_input[0].value is None and app.button[0].disabled
    assert answer not in text(app) and not app.slider


def test_w54_moving_overlap_tracks_both_margins_and_handles_unique_table():
    app = open_lab("W54")
    predict(app, 8)
    for k in range(4, 8):
        app.slider[0].set_value(k).run()
        assert not app.exception
        assert f"| A right | {k} | {9 - k} | 9 |" in text(app)
        assert f"| A wrong | {7 - k} | {k - 4} | 3 |" in text(app)
        assert app.metric[0].value == str(16 - 2 * k)
    app.radio[0].set_value("4 and 3").run()
    assert not app.exception
    assert app.slider[0].min == 0 and app.slider[0].max == 3
    app.radio[0].set_value("6 and 6").run()
    assert not app.exception
    assert [m.value for m in app.metric] == ["12", "0"]
    app.slider[0].set_value(6).run()
    assert [m.value for m in app.metric] == ["0", "0"]
    app.radio[0].set_value("0 and 5").run()
    assert not app.exception
    assert not app.slider and app.metric[0].value == "5"


@pytest.mark.parametrize(
    "guess,reason",
    [(0, "at least two"), (2, "can happen"), (5, "even"), (8, "Exactly"), (12, "misses in all")],
)
def test_w54_distinguishes_unattainable_from_attainable_but_smaller_forecasts(guess, reason):
    app = open_lab("W54")
    predict(app, guess)
    assert reason in text(app)


def test_w17_breaking_tie_changes_optimum_but_never_the_signal_lengths():
    app = open_lab("W17")
    predict(app, 50)
    app.slider[0].set_value(45).run()
    assert not app.exception
    assert [m.value for m in app.metric] == ["50%", "9.00 / 12"]
    app.slider[0].set_value(90).run()
    assert [m.value for m in app.metric] == ["0%", "9.00 / 12"]
    for choice, variance in (("Favor y", "8.80"), ("Favor z", "9.20")):
        app.radio[0].set_value(choice).run()
        assert not app.exception
        assert [m.value for m in app.metric] == ["0%", f"{variance} / 12"]


@pytest.mark.parametrize("choice,angle", [("Favor y", 1), ("Favor z", 89)])
def test_w17_one_degree_from_optimum_is_visibly_distinct(choice, angle):
    app = open_lab("W17")
    predict(app, 100)
    app.radio[0].set_value(choice).run()
    app.slider[0].set_value(angle).run()
    assert not app.exception
    assert [m.value for m in app.metric] == ["0.03%", "9.1999 / 12"]
