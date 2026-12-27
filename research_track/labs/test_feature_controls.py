"""Recompute the mechanisms, check tempting wrong answers and exercise the worked code."""

import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from research_track.labs import feature_controls as lab
from research_track.transfer import cases


def test_tied_gradient_matches_direct_difference():
    rng = np.random.default_rng(7)
    w, x = rng.normal(size=(2, 5)), rng.normal(size=(7, 5))

    def loss(a):
        return ((np.maximum(x @ (a.T @ a), 0) - x) ** 2).sum() / (2 * len(x))

    numeric = np.empty_like(w)
    for index in np.ndindex(w.shape):
        shift = np.zeros_like(w)
        shift[index] = 1e-5
        numeric[index] = (loss(w + shift) - loss(w - shift)) / 2e-5
    np.testing.assert_allclose(lab.gradient(x, w), numeric, atol=1e-8)


def test_full_history_of_moments_uses_both_coordinates():
    gradients = np.random.default_rng(12).normal(size=(9, 3, 5))
    m, v = np.zeros((3, 5)), np.zeros((3, 5))
    for t, g in enumerate(gradients, start=1):
        delta, m, v = lab.adam_step(g, m, v, t)
    powers = np.arange(len(gradients))[::-1]
    first = np.average(gradients, axis=0, weights=0.9**powers)
    second = np.average(gradients**2, axis=0, weights=0.999**powers)
    np.testing.assert_allclose(delta, -first / (np.sqrt(second) + 1e-8))


@pytest.mark.parametrize("seed", [11, 29])
def test_optimizer_coordinates_and_forward_controls(seed):
    gaps = lab.basis(seed=seed)
    assert all(len(gap) == 129 and gap[0] < 1e-14 for gap in gaps.values())
    rotated = gaps.pop("Adam, rotated")
    assert all(gap.max() < 1e-12 for gap in gaps.values())
    assert rotated[1] > 1e-3
    assert (rotated[32] > rotated[128]) == (seed == 11)


def test_graph_matches_exhaustive_fixed_marginal_permutations():
    top = np.array([[1, 0, 0], [1, 1, 1], [1, 1, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0]], dtype=bool)
    joint, z = lab.graph(top)
    for a, b in combinations(range(top.shape[1]), 2):
        hit = (top[:, a] & top[:, b]).sum()
        null = [
            top[list(pick), a].sum() for pick in combinations(range(len(top)), int(top[:, b].sum()))
        ]
        assert joint[a, b] == hit
        assert z[a, b] == pytest.approx((hit - np.mean(null)) / np.std(null))
    with pytest.raises(ValueError, match="two prompts"):
        lab.graph(top[:1])


def test_attribution_targets_clean_winner_not_ground_truth_or_raw_logit():
    rng = np.random.default_rng(122)
    h, out = rng.random((7, 8)), rng.normal(size=(8, 4))
    scores, top = lab.attribute(h, out)
    winners = np.argmax(h @ out, axis=1)
    numeric = np.empty_like(scores)

    def logp(i, j, scale):
        row = h[i].copy()
        row[j] *= scale
        return np.log(lab.softmax(row @ out)[winners[i]])

    for i, j in np.ndindex(scores.shape):
        numeric[i, j] = abs(logp(i, j, 1.00001) - logp(i, j, 0.99999)) / 2e-5
    np.testing.assert_allclose(scores, numeric, atol=1e-8)
    np.testing.assert_array_equal(top.sum(1), 3)
    assert np.all(scores[top].reshape(-1, 3).min(1) > scores[~top].reshape(-1, 5).max(1))


def test_discovery_avoids_background_and_disjoint_match_uses_attribution():
    top = np.zeros((100, 8), dtype=bool)
    top[:10, :2] = True
    top[:, 2] = True
    for i in range(3, 8):
        top[i * 10 : (i + 1) * 10, i] = True
    pair, control, bg, count, _ = lab.discover(top * [1, 2, 4, 9, 2, 5, 6, 1], top, lab.graph)
    assert pair == (0, 1) and control == (7, 4) and count == 10
    assert np.flatnonzero(bg).tolist() == [2]
    with pytest.raises(ValueError, match="No edge"):
        lab.discover(top, np.zeros_like(top), lab.graph)
    with pytest.raises(ValueError, match="disjoint pair"):
        lab.discover(top[:, :3].astype(float), top[:, :3], lab.graph)


def test_three_interventions_match_manual_kl_and_keep_background():
    h = np.array([[2.0, 3, 1, 5]])
    out = np.array([[1.0, 0], [-1, 0], [3, 0], [1, 0]])
    keep = lab.masks(np.array([True, False, True, False]), np.array([False, True, False, False]))
    actual = lab.divergences(h, out, keep)
    p = 1 / (1 + np.exp(-7))
    q = 1 / (1 + np.exp(-np.array([2.0, 2, -3])))
    expected = p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
    np.testing.assert_allclose(actual[0], expected)
    criteria = np.array([[0.7, 0.2, 0.7], [0.699, 0.1, 1], [1, 0.201, 1], [1, 0.1, 0.699]])
    np.testing.assert_array_equal(lab.passes(criteria), [True, False, False, False])


def test_pairs_do_not_establish_a_mechanism_on_every_run():
    focus, kl = lab.pairs()
    assert len(focus) == 800 and focus.sum() == 80
    assert [lab.passes(row)[focus].sum() for row in kl.values()] == [74, 0, 38, 0]
    assert [lab.passes(row).sum() for row in kl.values()] == [74, 0, 43, 4]
    retention = [kl[noise, "Edge"][:, 1] <= 0.2 for noise in (0.22, 0.42)]
    assert [kept[focus].sum() for kept in retention] == [74, 40]
    assert [kept.sum() for kept in retention] == [75, 47]
    for noise in (0.22, 0.42):
        np.testing.assert_allclose(kl[noise, "Edge"][:, 2], kl[noise, "Match"][:, 2])
    f, rows = lab.pairs(seed=29)
    assert lab.passes(rows[0.22, "Edge"])[f].sum() == 2


def test_amplification_agrees_with_a_path_by_path_sampler():
    rng = np.random.default_rng(51)
    old, new = (rng.dirichlet(np.ones(12), size=5).reshape(5, 4, 3) for _ in range(2))
    alpha = 1.7

    def tilted(a, b):
        weights = b * (b / a) ** alpha
        return weights / sum(weights)

    expected = np.empty_like(new)
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        first = tilted(a.sum(1), b.sum(1))
        for j, p in enumerate(first):
            expected[i, j] = p * tilted(a[j] / sum(a[j]), b[j] / sum(b[j]))
    np.testing.assert_allclose(lab.amplified_joint(old, new, alpha), expected)
    np.testing.assert_allclose(lab.amplified_joint(old, new, -1), old)


def test_ordinary_event_change_crosses_zero_at_five_sixths():
    mix = np.array([0.0, 0.25, 5 / 6, 0.9, 1.0])
    old, new = lab.stock_models(mix)
    for model in (old, new):
        np.testing.assert_allclose(model.sum((1, 2)), 1.0)
    np.testing.assert_allclose((new - old)[:, 2, 2], (20 - 24 * mix) / 1009, atol=1e-14)


def test_discovered_string_rechecked_under_ordinary_decoding_on_both_mixes():
    event, rates = lab.amplify()
    assert event == "striped → rush"
    ordinary, shifted = rates.values()
    np.testing.assert_allclose(
        ordinary,
        np.array([0.27, 1.90, 4.27, 8.26, 20.62, 52.86, 1.90, 5.32, 44.73]) / 100,
        atol=5e-5,
    )
    assert shifted[0] > shifted[1] and shifted[5] > shifted[0]
    assert lab.amplify(seed=7)[1] != rates


def test_ordinary_change_can_be_hidden_by_percentage_rounding():
    event, rates = lab.amplify(seed=39)
    assert event == "striped → rush"
    old, new = rates["B-heavy"][:2]
    assert new > old
    assert f"{old:.2%}" == f"{new:.2%}" == "0.61%"


def test_student_checks_reject_plausible_mistakes():
    def first_step_only(g, m, v, t):
        return lab.adam_step(g, m * 0, v * 0, 1)

    def wrong_count(top):
        return top.T @ top, lab.graph(top)[1]

    def clip_edges(top):
        joint, z = lab.graph(top)
        return joint, np.maximum(z, 0)

    def drop_background(pair, bg):
        return ~pair, pair, np.zeros_like(pair)

    def global_normalization(old, new, alpha):
        weights = new * (new / old) ** alpha
        return weights / weights.sum((1, 2), keepdims=True)

    def only_second(old, new, alpha):
        first = new.sum(2, keepdims=True)
        return first * lab.softmax(np.log(new) + alpha * np.log(new / old))

    with pytest.raises(AssertionError):
        lab.check_adam(first_step_only)
    for wrong_graph in (wrong_count, clip_edges):
        with pytest.raises(AssertionError):
            lab.check_pairs(wrong_graph, lab.masks)
    with pytest.raises(AssertionError):
        lab.check_pairs(lab.graph, drop_background)
    for wrong in (global_normalization, only_second, lambda old, new, alpha: new):
        with pytest.raises(AssertionError):
            lab.check_amplifier(wrong)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_student_graph_check_detects_overflow(dtype):
    def narrow_counts(top):
        hits = top.astype(dtype)
        return hits.T @ hits, lab.graph(top)[1]

    with pytest.raises(AssertionError, match="overflow"):
        lab.check_pairs(narrow_counts, lab.masks)


def test_student_amplifier_check_requires_the_requested_strength_on_continuations():
    def unit_continuation(old, new, alpha):
        if alpha == 0:
            return new
        before, after = old.sum(2), new.sum(2)
        first = lab.softmax(np.log(after) + alpha * np.log(after / before))
        second = lab.softmax(np.log(new) + np.log(new / old))
        return first[..., None] * second

    with pytest.raises(AssertionError, match="second"):
        lab.check_amplifier(unit_continuation)


@pytest.mark.parametrize(
    ("guide", "week", "name"),
    [
        ("anthropic_cases", "W11", "basis"),
        ("goodfire_cases", "W22", "pairs"),
        ("goodfire_cases", "W36", "amplify"),
    ],
)
def test_published_python_examples_are_executable_and_checked(
    guide, week, name, monkeypatch, tmp_path
):
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    _, body = cases(guide)[week]
    before, after = body.split("<details>")
    assert "**Make a prediction first:**" in before and "**Worked experiment.**" in after
    starter, solution = re.findall(r"```python\n(.*?)\n```", body, re.DOTALL)
    with pytest.raises(NotImplementedError):
        exec(starter, {})  # noqa: S102 - the local guide is the exercise source
    # Fill just the incomplete definitions, retaining all visible imports and the actual invocation.
    completed = starter[: starter.index("def ")] + solution + "\n" + starter.splitlines()[-1]
    exec(completed, {})  # noqa: S102
    assert Path(f"{name}.png").read_bytes().startswith(b"\x89PNG")
