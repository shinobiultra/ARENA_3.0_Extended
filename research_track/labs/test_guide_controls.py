"""Solve the weekly controls, comparisons and proofs with the exact code printed in the download."""

import ast
import re
from itertools import product
from typing import Any

import nbformat
import numpy as np
import pytest

from research_track.course import load
from research_track.labs.weekly import workbook


def solved(week: str, guide: str = "controls") -> dict[str, Any]:
    """Fill just the missing functions. Keep the starter checks and any later trials."""
    course = load()
    doc = nbformat.reads(workbook(course, week), as_version=4)
    [source] = [cell.source for cell in doc.cells if cell.id == guide]
    refs = set(re.findall(r"\b[AGLX]\d+\b", source))
    assert refs & set(course.weeks[week]["assignments"])
    panels = r"<details>.*?</details>"
    visible = re.sub(panels, "", source, flags=re.DOTALL)
    hidden = "\n".join(re.findall(panels, source, re.DOTALL))
    fence = r"```python\n(.*?)\n```"
    starter, *trials = re.findall(fence, visible, re.DOTALL)
    [answer] = re.findall(fence, hidden, re.DOTALL)
    with pytest.raises(NotImplementedError):
        exec(starter, {})  # noqa: S102
    definitions = {
        f.name: ast.get_source_segment(answer, f)
        for f in ast.parse(answer).body
        if isinstance(f, ast.FunctionDef)
    }
    filled = starter
    for stub in ast.parse(starter).body:
        if isinstance(stub, ast.FunctionDef) and isinstance(stub.body[-1], ast.Raise):
            before, after = ast.get_source_segment(starter, stub), definitions[stub.name]
            assert before and after
            filled = filled.replace(before, after)
    env: dict[str, Any] = {}
    for part in (filled, *trials, answer):
        exec(compile(part, week, "exec"), env)  # noqa: S102
    return env


def test_equal_mean_sparsity_can_destroy_an_alert():
    measure = solved("W18")["measure"]
    rows = np.array([[0, 3, 2], [0, 0.4, 0.1]])
    for gate, mean_distance, alerts in ((False, 2.005, [1, 1]), (True, 0.085, [1, 0])):
        counts, distances, _, flags = measure(rows, gate).T
        assert np.mean(counts) == 1
        assert np.mean(distances) == pytest.approx(mean_distance)
        np.testing.assert_array_equal(flags, alerts)


def test_eval_width_selection_can_hide_a_loss():
    compare = solved("W19")["compare"]
    inner = np.array([[7, 5], [5, 8], [6, 7]])
    outer = np.array([[4, 8], [7, 3], [6, 5]])
    for rows, selected in ((outer, -12.5), (outer[:, ::-1], 25)):
        ids, _, gaps = compare(inner, rows, np.full(3, 5))
        np.testing.assert_array_equal(ids, [0, 1, 1])
        np.testing.assert_allclose(gaps, [selected, 25])


def test_count_shared_silences_and_keep_donor_order():
    replay = solved("W22")["replay"]
    held = [(1, 1), (1, 1), (0, 1), (0, 0)]
    prune = [(1, 1), (1, 1), (1, 0), (0, 1)]
    assert replay(prune, held) == [("1110", 3, 4), ("1100", 2, 3), ("1111", 4, 3), ("1111", 4, 3)]
    assert replay(prune[:-1] + [(0, 0)], held)[2] == ("1100", 2, 3)


def test_latent_scale_changes_without_changing_the_predictions():
    fit = solved("W35")["latent_scale"]
    f, y, g, t = np.array([[1.0, 2.0], [0.5, 1.0], [0.0, 2.0], [0.0, 1.0]])
    for k in (0.25, 1, 2):
        np.testing.assert_allclose(fit(k * f, y, k * g, t), [0.5 / k, 1, 0, 2])
    assert fit(0 * f, y, g, t) is None


def test_wording_alone_beats_the_alert_at_the_same_cost():
    rates = solved("W44")["rates"]
    cases = np.array([[8, 2], [2, 8]])
    events = np.array([[6, 2], [0, 2]])
    assert cases[:, 0].sum() == cases[0].sum() == 10
    assert (events[:, 0].sum(), events[0].sum()) == (6, 8)
    np.testing.assert_allclose(rates(events, cases), [[0.6, 0.4], [0.375, 0.625]])
    weight = np.array([[2], [1]])
    np.testing.assert_allclose(
        rates(events * weight, cases * weight), [[2 / 3, 0.5], [0.375, 0.625]]
    )


def test_shuffle_can_preserve_a_perfect_correlation():
    env = solved("W14", "proofs")
    x, y = env["x"], env["y"]
    for a, b, counts in (
        (x, y, (24, 8)),
        (np.vstack((x, [0, 0])), np.vstack((y, [0, 0])), (56, 8)),
        (np.vstack((x, [0, 0])), np.vstack((y, [5, 5])), (32, 0)),
    ):
        scores = env["pairings"](a, b)
        assert scores.shape == (24 if len(a) == 4 else 120, 2)
        assert np.mean(np.sum(scores**2, axis=1)) == pytest.approx(4 / (len(a) - 1))
        np.testing.assert_array_equal(np.isclose(scores, 1, atol=1e-10, rtol=0).sum(axis=0), counts)


def test_similar_readers_can_disagree_on_deleting_one_coordinate():
    env = solved("W31", "proofs")
    forecast, h, trials = env["forecast"], env["h"], env["trials"]
    for name, gap in (("first reader", -1), ("second reader", 1.4)):
        assert forecast(h, trials[name], np.array([1.0, 0.0]))[0] == pytest.approx(gap)
    measured = np.array([[1.0, 5.0], [2.0, 6.0]])
    np.testing.assert_allclose(
        forecast(np.array([1.0, 2.0, 2.0, 4.0]), measured, np.array([2.0, -1.0])), [-3.0, -2.0, 1.0]
    )


def test_unbiased_variance_estimates_can_be_negative():
    audit = solved("W53", "proofs")["audit"]
    for labels in product([0, 1], repeat=4):
        for q in (0.1, 1 / 3, 0.5, 0.8):
            mean, truth, estimate, clipped = audit(labels, q)
            assert mean == pytest.approx(np.mean(labels))
            assert estimate == pytest.approx(truth)
            assert clipped >= estimate - 1e-14
    np.testing.assert_allclose(audit([1, 0, 1, 0], 0.8), [0.5, 0.025, 0.025, 0.1])
    for q in (0, 1):
        with pytest.raises(ValueError):
            audit([1, 0, 1, 0], q)


def test_query_edit_peak_replays_votes_and_balances_slopes():
    env = solved("W07", "comparisons")
    a, b, r = 0.75, 4.25, 1.7
    edit, peak = env["peak_red_attention"](a, b, r)
    blue1, blue2 = np.exp(-a * edit), np.exp(b * edit)
    np.testing.assert_allclose(a * blue1, b * blue2, rtol=1e-10)
    np.testing.assert_allclose(peak, r / (r + blue1 + blue2), rtol=1e-10)


def test_supervised_badge_update_agrees_with_parameter_finite_differences():
    env = solved("W10", "comparisons")
    start = np.array([-0.3, 1.2, -0.8])
    gradients = np.array([[1.0, 2.0], [-1.0, 1.5], [2.0, -3.0]])

    def loss(step):
        return np.logaddexp(0, -(start[:2] + gradients[:2] @ step)).sum()

    h = 1e-5
    shift = np.array([(loss(-d) - loss(d)) / (2 * h) for d in h * np.eye(2)])
    p = 1 / (1 + np.exp(-start))
    margins, score = env["sft_badge_step"](p, gradients, 1)
    np.testing.assert_allclose(margins, start + gradients @ shift, rtol=0, atol=1e-9)
    np.testing.assert_allclose(score, loss(shift), rtol=0, atol=1e-9)


def test_both_shared_codes_have_unequal_collision_counts():
    env = solved("W12", "comparisons")
    # Two complementary pairs with counts u,v cost (1+c)uv/(u+v) before averaging.
    for scale in (1, 7):
        costs = env["slip_costs"]([2 * scale, scale, 3 * scale, 4 * scale], 2.5)
        np.testing.assert_allclose(costs, [[1.4, 7 / 15], [1.95, 21 / 80]])


def test_sparse_code_saving_matches_feasible_perturbations():
    env = solved("W16", "comparisons")
    atoms = np.array([[0.6, 0.8], [0, -1], [-0.8, 0.6], [1, 0]])
    z = np.array([0.5, 0, 0.25, 0])
    x = np.array([-1, 0.6])
    moves = np.vstack([np.eye(4), -np.eye(4), np.zeros(4)])
    moves = moves[(z + 0.125 * moves >= 0).all(axis=1)]
    # For a quadratic, twice the secant slope at half a step minus the full
    # secant slope gives the exact derivative, even at the nonnegative boundary.
    values = []
    for step in (0, 0.0625, 0.125):
        codes = z + step * moves
        values.append(((x - codes @ atoms) ** 2).mean(axis=1) + 0.375 * codes.sum(axis=1))
    start, half, full = values
    savings = (3 * start - 4 * half + full) / 0.125
    actual = env["check_sparse_code"](x, atoms, z, 0.375)
    np.testing.assert_allclose(actual, [start[0], 0.05, savings.max()], atol=1e-12)


def test_w26_pooled_log_odds_slope_detects_prompt_variation():
    env = solved("W26", "comparisons")
    compare = env["receiver_odds"]
    h = 1e-5
    for priors in (np.array([0.04, 0.81, 0.11, 0.38]), np.full(4, 0.37)):
        _, ratio = compare(priors, np.exp(h))
        mean = priors.mean()
        slope = 1 - priors.var() / (mean * (1 - mean))
        assert np.log(ratio) / (2 * h) == pytest.approx(slope, abs=1e-8, rel=0)


def test_w28_jointly_vary_two_invisible_expert_directions():
    env = solved("W28", "comparisons")
    bounds = env["expert_margin_range"]
    X = np.array([[1, 1, 0, 0], [0, 0, 1, -1], [2, 2, 1, -1]])
    w, z = np.array([-1, 2, -2, 1]), np.array([4, -2, 2, 6])
    # Null directions (1,-1,0,0) and (0,0,1,1) change the margin by 6 and 8.
    # A shift of (3/10,4/10) along those directions attains the upper endpoint.
    r = np.sqrt(0.5)
    np.testing.assert_allclose(bounds(X, w, z, r), [-11, -1])
    fixed = np.vstack([X, [1, -1, 0, 0]])
    np.testing.assert_allclose(bounds(fixed, w, z, r), [-10, -2])


def test_silent_switch_pairing_attains_both_separate_minima():
    from itertools import permutations

    env = solved("W39", "comparisons")
    neutral, hinted = "XYYZZX", "xYXyXX"

    def counts(row):
        mismatches = [i for i in range(len(row)) if row[i] != hinted[i].upper()]
        return len(mismatches), sum(hinted[i].isupper() for i in mismatches)

    costs = [counts(row) for row in permutations(neutral)]
    paired = env["pair_replies"](neutral, hinted)
    assert sorted(paired) == sorted(neutral)
    assert counts(paired) == (min(x for x, _ in costs), min(y for _, y in costs))


def test_trace_garbling_recovers_reversed_signal_and_rejects_impossible_coin():
    from fractions import Fraction

    env = solved("W40", "comparisons")
    coins = env["alert_coins"]
    a, b = coins((9, 3), (5, 7), 12)
    assert (a, b) == (Fraction(2, 3), Fraction(1, 3))
    assert coins((1, 3), (3, 4), 4) is None  # The gap shrinks, yet b would be 9/8.


def test_setup_charges_follow_transcripts_not_checkpoints():
    audit = solved("W45", "comparisons")["audit_cost"]
    scores = [[2, 1, 3], [0, 0, 0], [1, 1, 1], [1, 1, 1]]
    assert tuple(audit(scores, 1, 3)) == (2, 1, 5)
    assert tuple(audit(np.asarray(scores).T, 1, 3)) == (2, 2, 8)
    assert tuple(audit(scores, 0, 0.25)) == (9, 3, 9.75)


def test_caption_swap_gaps_match_both_softmax_losses_under_offsets():
    env = solved("W46", "comparisons")
    logits = np.array([[0, -4, 2], [1, 0, -5], [-3, 1.5, 0]])
    # Identity, three single swaps, then both orientations of a three-cycle.
    orders = np.array([[0, 1, 2], [1, 0, 2], [2, 1, 0], [0, 2, 1], [1, 2, 0], [2, 0, 1]])
    shifted = logits + np.array([[1000], [-750], [250]]) + [-2000, 100, 0]
    for scores in (logits, shifted):
        gaps = env["caption_swap_gaps"](scores.copy())
        for axis in (0, 1):
            costs = np.logaddexp.reduce(scores, axis=axis, keepdims=True) - scores
            losses = costs[np.arange(3), orders].mean(axis=1)
            expected = (losses[1:4].min() - losses[0], losses[1:].min() - losses[0])
            np.testing.assert_allclose(gaps, expected, rtol=0, atol=1e-10)


def test_shop_deletion_matches_explicit_refits():
    env = solved("W56", "comparisons")
    x = np.array([3, -1, 0, 2, 1, -2], dtype=float)
    y = np.array([[0, 2], [1, 3], [4, -1], [1, 0], [1, 2], [-3, 4]])
    shops = np.array([4, 2, 1, 4, 2, 2])
    expected = [np.sum(y**2)]
    for groups in (np.arange(x.size), shops):
        errors = np.empty_like(y, dtype=float)
        for group in np.unique(groups):
            train = groups != group
            fit, *_ = np.linalg.lstsq(x[train, None], y[train], rcond=None)
            errors[~train] = y[~train] - x[~train, None] @ fit
        expected.append(np.sum(errors**2))
    np.testing.assert_allclose(env["shop_errors"](x, y, shops), expected)


def test_monitor_policy_matches_two_check_enumeration():
    from itertools import product

    env = solved("W57", "comparisons")
    # After the first bit, stop now (0 or 1) or specify an alert for each second bit.
    rules = [(0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1)]
    for wrong, right, fee in [(2, 15, 0.0625), (10, 4, 0.125), (1, 1, 0.25)]:
        risks = [4 * wrong, 2 * right]
        # Counts on potential two-bit paths 00, 01, 10, 11 whether read or not.
        errors = wrong * np.array([1, 3, 3, 9]) / 16
        correct = right * np.array([9, 3, 3, 1]) / 16
        for quiet, warned in product(rules, repeat=2):
            alert = np.array([quiet[0], quiet[-1], warned[0], warned[-1]])
            checks = np.repeat([len(quiet), len(warned)], 2)
            review = fee * (errors + correct) @ checks
            risks.append(review + 4 * errors @ (1 - alert) + 2 * correct @ alert)
        assert env["monitor_cost"](wrong, right, 2, fee) == min(risks)


def test_edit_evidence_invariant_to_mixing_views():
    env = solved("W60", "comparisons")
    # Compare against a direct difference of squared distances before mixing.
    transform = np.array([[2, 1, 0], [-1, 1, 1], [1, 0, -2]])
    delta = np.array([2, -1, 3])
    y = np.array([-1, 4, 1])
    expected = [delta @ delta / 2, (y @ y - (y - delta) @ (y - delta)) / 2]
    result = env["edit_evidence"](transform @ delta, transform @ transform.T, transform @ y)
    np.testing.assert_allclose(result, expected)
