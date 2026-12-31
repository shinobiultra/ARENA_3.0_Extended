"""Cross-check the face grid against moment identities and test the learner's reveal."""

from fractions import Fraction
from math import radians, sin

import pytest
from streamlit.testing.v1 import AppTest

from mastery_hub.dice import rotate

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("sides", [4, 6])
def test_every_angle_against_closed_form(sides):
    # A single die has E[X^2] = E[X^4] = E[X^6] = 2/sides.
    # In the binomial expansions only even powers survive.
    k = sides / 2
    n = sides**2
    joint = (sides - 2) ** 2
    for angle in range(91):
        result = rotate(angle, sides)
        cross = sin(radians(2 * angle)) ** 2 / 4
        assert result.kurtosis == pytest.approx(k + (6 - 2 * k) * cross, abs=1e-12)
        assert result.sixth == pytest.approx(k**2 + (15 * k - 3 * k**2) * cross, abs=1e-12)
        assert result.covariance == pytest.approx(0, abs=1e-14)
        # Only the origin stays at the origin. At 45° exactly two more pairs
        # on each diagonal lose a coordinate. At either endpoint the axes return.
        marginal = sides * (sides - 2) if angle in (0, 90) else joint + 2 * (angle == 45)
        assert len(result.marks) == n
        assert result.zeros == (marginal, marginal, joint)
        assert result.gap == Fraction(joint * n - marginal**2, n**2)


def test_orientation_and_repeated_faces():
    assert rotate(0, 4).marks[:4] == ("·", "V", "V", "·")
    assert rotate(90, 4).marks[:4] == ("·", "U", "U", "·")
    assert rotate(45, 4).marks[:4] == ("U", "·", "·", "V")
    assert rotate(45, 6).faces == (-1, 0, 0, 0, 0, 1)


@pytest.mark.parametrize("angle, sides", [(-1, 4), (91, 6), (0, 5), (0.5, 6), (45, 4.0)])
def test_invalid_controls(angle, sides):
    with pytest.raises(ValueError):
        rotate(angle, sides)


def test_reveal_change_angle_switch_dice_and_close():
    app = AppTest.from_string("from mastery_hub.dice import render_dice\nrender_dice()")

    def visible():
        assert not app.exception
        return "\n".join(item.value for item in app.markdown)

    app.run()
    assert len(app.toggle) == 1 and not app.slider and not app.radio
    assert not app.code and not visible()
    app.toggle(key="dice-rotation").set_value(True).run()
    assert "7/36" in visible() and "13.5000" in visible()
    assert len(app.code[0].value.splitlines()) == 7
    app.slider(key="dice-angle").set_value(44).run()
    assert "20/81" in visible() and "7/36" not in visible()
    app.radio(key="dice-faces").set_value(4).run()
    assert "3/16" in visible() and len(app.code[0].value.splitlines()) == 5
    app.slider(key="dice-angle").set_value(45).run()
    assert "7/64" in visible() and "2.5000" in visible()
    app.slider(key="dice-angle").set_value(90).run()
    assert "original dice" in visible() and "7/64" not in visible()
    app.toggle(key="dice-rotation").set_value(False).run()
    assert not app.slider and not app.radio and not app.code and not visible()
