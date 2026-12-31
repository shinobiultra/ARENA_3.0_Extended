"""Reconstruct the recorded probe pairing and price all alternative pairings."""

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from mastery_hub.opinion import offers

pytestmark = pytest.mark.cpu


def test_recorded_pairing_from_the_two_visibility_panels():
    folder = Path(__file__).resolve().parents[2] / "studio/ARENA-V/Studio/Visibility"

    def passes(size):
        with np.load(folder / f"v{size}.npz", allow_pickle=False) as panel:
            h = panel["last"][..., 1, :].astype(float)  # After the forced prefix.
        # Fit on book 0. Remove the mean effect of asking about the other side.
        fit = h[:32, :, 0]
        left = fit[:, 0, 1] - fit[:, 0, 0]
        right = fit[:, 1, 0] - fit[:, 1, 1]
        question = (left - right).mean(axis=0)
        hidden = (left + right).mean(axis=0)
        axis = hidden - question * ((question @ hidden) / (question @ question))
        held = h[32:, :, 1] @ axis  # Book 1 on the other 48 layouts, red then blue.
        return (held[:, 0, 1] > held[:, 0, 0]) & (held[:, 1, 0] > held[:, 1, 1])

    a, b = passes(256), passes(500)
    for start, expected in enumerate(([34, 9, 5, 0], [32, 0, 16, 0])):
        counts = [mask[start::2].sum() for mask in (a & b, a & ~b, ~a & b, ~a & ~b)]
        assert counts == expected


def test_offers_minimize_color_loss_for_every_pairing_and_price():
    def loss(red, blue):
        return min(100 * red, 125 * blue)

    for x in range(34, 40):
        red = (x, 43 - x, 39 - x, x - 34)
        for cents in range(26):
            passed, failed = offers(x, cents)
            for offer, (both, other), blue in [(passed, red[:2], 32), (failed, red[2:], 16)]:
                before = loss(both + other, blue)
                after = loss(both, blue) + loss(other, 0)
                assert offer.scenes == both + other + blue
                assert offer.saved == before - after
                assert offer.fees == cents * offer.scenes
                assert offer.net == before - after - cents * offer.scenes
            assert passed.net + failed.net == 600 - 96 * cents
    for args in [(33, 7), (40, 7), (34, -1), (34, 26)]:
        with pytest.raises(ValueError):
            offers(*args)


def test_opinion_reveal_pairing_and_exact_break_even_price():
    app = AppTest.from_string("from mastery_hub.opinion import render_opinion\nrender_opinion()")

    def text():
        assert not app.exception
        return "\n".join(m.value for m in app.markdown)

    app.run()
    assert not app.slider and not text() and len(app.toggle) == 1
    app.toggle[0].set_value(True).run()
    assert "Recorded pairing" in text() and "75 of 96" in text()
    assert "600¢ | 525¢ | Buy B" in text() and "72¢ more" in text()
    app.slider(key="opinion-overlap").set_value(35).run()
    assert "Hypothetical pairing" in text() and "0 of 96" in text()
    app.slider(key="opinion-overlap").set_value(36).run()
    assert "21 of 96" in text() and "200¢ | 147¢ | Buy B" in text()
    app.slider(key="opinion-cost").set_value(1).run()
    assert "96 of 96" in text() and "504¢" in text()
    app.slider(key="opinion-overlap").set_value(34).run()
    app.slider(key="opinion-cost").set_value(8).run()
    assert "600¢ | 600¢ | Tie · skip" in text() and "0 of 96" in text()
    app.toggle[0].set_value(False).run()
    assert not app.slider and not text()
