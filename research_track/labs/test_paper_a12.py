"""Independent checks for the paired size sweep and the learner's measurements."""

import re
from pathlib import Path

import numpy as np
import pytest

from research_track.labs import paper_a12 as lab


def check_alignment(fn):
    # A rotated basis of the first two axes. A third axis disappears.
    q = np.array([[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0]])
    rows = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [0.6, 0, 0.8]])
    scores = [1.0, 1.0, 0.0, 0.36]
    np.testing.assert_allclose(fn(q, rows), scores, atol=1e-12)
    np.testing.assert_allclose(
        fn(q, np.stack((rows, rows[::-1]))), [scores, scores[::-1]], atol=1e-12
    )

    # Now the plane contains the third axis, with one candidate in one group.
    tilted = np.array([[1.0, 0, 0], [0, 0, 1.0]])
    single = fn(tilted, np.array([[[0.0, 0, 1]]]))
    assert np.shape(single) == (1, 1), "Keep the group and candidate axes, even at size one."
    np.testing.assert_allclose(single, [[1.0]], err_msg="Use the supplied plane.")


def check_peaks(fn):
    seen = np.array([0.75, 0.1, 0.2])
    fresh = np.array([[0.25, 0.1, 0.0], [0.0, 0.5, 0.0]])
    np.testing.assert_allclose(fn(seen, fresh), (0.75, 0.375))
    np.testing.assert_allclose(fn(seen[:1], fresh[:, :1]), (0.75, 0.125))
    np.testing.assert_allclose(
        fn(np.array([0.1, 0.9]), fresh[:, :2]),
        (0.9, 0.375),
        err_msg="The observed record can come from any position.",
    )


def test_alignment():
    check_alignment(lab.alignment)
    check_peaks(lab.peaks)
    with pytest.raises(ValueError):
        lab.peaks(np.ones(2), np.ones((3, 5)))
    with pytest.raises(ValueError):
        lab.plane(np.ones((2, 4)))
    w = np.array([[1.2, 1.6, 0.0], [0.4, 2.2, 0.0]])
    np.testing.assert_allclose(lab.alignment(lab.plane(w), np.eye(3)), [1, 1, 0], atol=1e-12)


def test_dimensions():
    h = np.array([[0, 0], [1, 0], [1, 0], [0, 7.0]])
    np.testing.assert_allclose(lab.dimensions(h), [0, 0.5, 0.5, 1])
    rng = np.random.default_rng(59)
    h = rng.normal(size=(11, 2))
    expected = [np.linalg.norm(v) ** 4 / sum((u @ v) ** 2 for u in h) for v in h]
    np.testing.assert_allclose(lab.dimensions(h), expected)


def test_gradient_and_loss():
    x = np.array([[0.6, 0.8, 0], [0.0, 0.0, 1]])
    wb = np.array([[0.3, 0.2, 0.5], [0.6, -0.5, 0.7], [-0.2, 0.4, -0.1]])
    assert lab.risk(x, wb[:2] * 0, wb[-1] * 0) == 1
    eps = 1e-6
    numerical = np.zeros_like(wb)
    for index in np.ndindex(wb.shape):
        p = wb.copy()
        p[index] += eps
        high = lab.risk(x, p[:-1], p[-1])
        p[index] -= 2 * eps
        numerical[index] = (high - lab.risk(x, p[:-1], p[-1])) / (2 * eps)
    np.testing.assert_allclose(lab.gradient(x, wb[:-1], wb[-1]), numerical, atol=1e-9)


def test_adam_restart():
    assert lab.rate(2500) == 1e-3
    assert lab.rate(50000) == 0
    x = np.eye(3)
    w0 = np.array([[0.3, 0.2, 0.5], [0.6, -0.5, 0.7]])
    original = w0.copy()
    w, b = lab.fit(x, w0, steps=1)
    g = lab.gradient(x, original, np.zeros(3))
    expected = np.vstack((original, np.zeros(3))) * (1 - 4e-7 * 0.01) - 4e-7 * g / (abs(g) + 1e-8)
    np.testing.assert_allclose(np.vstack((w, b)), expected, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(w0, original)
    np.testing.assert_array_equal(w, lab.fit(x, w0, steps=1)[0])


def test_pairing(monkeypatch):
    # Substitute a tiny disjoint fixture, recording every fit and risk call.
    seen, panels = [], []
    monkeypatch.setattr(lab, "SEEDS", (69, 71))
    monkeypatch.setattr(lab, "SIZES", (3, 7))
    monkeypatch.setattr(lab, "BANKS", 2)
    monkeypatch.setattr(lab, "PANEL_SIZE", 9)
    monkeypatch.setattr(lab, "N", 16)
    real_risk = lab.risk

    def fake_fit(x, w0):
        seen.append((x.copy(), w0.copy()))
        return w0, np.zeros(x.shape[1])

    def record(x, w, b):
        if len(x) == lab.PANEL_SIZE:
            panels.append(x.copy())
        return real_risk(x, w, b)

    monkeypatch.setattr(lab, "fit", fake_fit)
    monkeypatch.setattr(lab, "risk", record)
    rows = list(lab.study())
    for i in [0, 2]:
        np.testing.assert_array_equal(seen[i][0], seen[i + 1][0][:3])
        np.testing.assert_array_equal(seen[i][1], seen[i + 1][1])
        assert rows[i].fixed_null <= rows[i + 1].fixed_null
        assert rows[i].axis == pytest.approx(rows[i + 1].axis)
        assert rows[i].example_null == pytest.approx(rows[i].fixed_null)
    assert len(panels) == 5
    for panel in panels[1:]:
        np.testing.assert_array_equal(panel, panels[0])
    assert len(lab.summary(rows).splitlines()) == 3
    with pytest.raises(ValueError):
        lab.summary(rows[1:])


@pytest.mark.parametrize(
    ("check", "mistake"),
    [
        (check_alignment, lambda q, rows: (rows[..., :2] ** 2).sum(axis=-1)),
        (check_alignment, lambda q, rows: lab.alignment(q, rows).squeeze()),
        (check_peaks, lambda seen, controls: (seen[0], controls.max(axis=1).mean())),
    ],
    ids=["ignores-plane", "squeezes-singletons", "first-instead-of-max"],
)
def test_student_checks_reject_mistakes(check, mistake):
    with pytest.raises(AssertionError):
        check(mistake)


def test_inspection_prints_both_positive_anchors_and_paired_changes(capsys):
    """Run just the learner's final inspection cell on distinct synthetic records."""
    guide = Path(lab.__file__).with_suffix(".md").read_text()
    prompt, reveal = guide.split("<summary>Solution - the three functions</summary>")
    assert "**Make a prediction first:**" in prompt
    assert "35.1573" not in prompt and "35.1573" in reveal
    [cell] = re.findall(r"```python\n(.*?)\n```", prompt.split("## Inspect the fits")[1], re.DOTALL)
    fits = [
        lab.Result(
            seed=seed,
            size=t,
            train=0,
            test=seed + t,
            axis=(seed + t) / 1024,
            axis_null=0.125,
            example=(seed - t) / 2048 + 0.5,
            example_null=0.25,
            fixed_null=0,
            d_axis=0,
            d_example=0,
            overlap=0,
        )
        for seed in lab.SEEDS
        for t in (4, 8, 32, 512)
    ]
    exec(cell, {"paper_a12": lab, "fits": fits})  # noqa: S102
    header, *rows = capsys.readouterr().out.splitlines()
    assert "E(4)" in header and "A(512)" in header
    for seed, row in zip(lab.SEEDS, rows, strict=True):
        expected = [
            seed,
            508 / 1024,
            508 / 2048,
            (seed - 4) / 2048 + 0.25,
            (seed + 512) / 1024 - 0.125,
            seed + 4,
            seed + 8,
            seed + 32,
            seed + 512,
        ]
        np.testing.assert_allclose(np.array(row.split(), float), expected, atol=5e-5, rtol=0)
