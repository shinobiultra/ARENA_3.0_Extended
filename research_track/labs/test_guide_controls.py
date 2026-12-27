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


def test_badge_test_exact_size_depends_on_which_training_runs_flip():
    from itertools import combinations

    env = solved("W02", "comparisons")
    law = env["badge_flip_law"]
    # Enumerate binary membership masks independently of the combination-based solution.
    for units, k in [
        ([(1, 0), (0, 1), (1, 1), (0, 0)], 2),
        ([(0,), (1,), (1,)], 1),
        ([(1, 0), (1, 1), (0, 0)], 2),
    ]:
        counts = {}
        for mask in range(1 << len(units)):
            if mask.bit_count() == k:
                total = sum(sum(unit) for i, unit in enumerate(units) if mask & (1 << i))
                counts[total] = counts.get(total, 0) + 1
        observed = sum(bit for unit in units[:k] for bit in unit)
        tail = sum(n for total, n in counts.items() if total >= observed)
        assert law(units, k) == (tail, sum(counts.values()), counts), (units, k)

    # Reassign training histories under the sharp null and test at the 5% boundary.
    for low, expected in [
        ([(1, 1), (0, 0), (0, 0)], (0, 4)),
        ([(1, 0), (0, 1), (0, 0)], (1, 1)),
    ]:
        runs = [(1, 1)] * 3 + low
        rejections = [0, 0]
        for high in combinations(range(6), 3):
            order = sorted(range(6), key=lambda i: i not in high)
            grouped = [runs[i] for i in order]
            flat = [(bit,) for run in grouped for bit in run]
            observed = sum(bit for i in high for bit in runs[i])
            run_hits, run_count, _ = law(grouped, 3)
            bit_hits, bit_count, _ = law(flat, 6)
            assert (run_count, bit_count) == (20, 924)
            if observed in (4, 6):
                assert bit_hits == {4: 672, 6: 28}[observed]
            rejections[0] += 20 * run_hits <= run_count
            rejections[1] += 20 * bit_hits <= bit_count
        assert tuple(rejections) == expected


def test_w11_tied_slots_weight_masks_even_when_logits_repeat():
    from itertools import permutations

    env = solved("W11", "comparisons")
    prune = env["tie_averaged_pruning"]
    # Stable sorting over all orders gives masks their multiplicities, even for equal logits.
    for row, weights, k in [
        ([-4, 2, 1], [1, 3, -2], 1),
        ([-2, 2, 1], [1, 3, 1], 1),
        ([1, 1, -1, 1], [1, 2, -3, 4], 2),
        ([3, 1, -1, 0.5], [2, 3, 1, 2], 2),
        ([1, -1, 0.5], [2, 1, 2], 2),
        ([1, -1.000001], [1, -2], 1),
        ([0, -1, 1], [9, 2, 3], 3),
        ([5, -3, 3, 3, -3, -1], [-2, -1, -1, 0, 2, 1], 3),
    ]:
        h, w = np.array(row), np.array(weights)
        z = h @ w
        logits = []
        for order in permutations(range(len(h))):
            keep = sorted(order, key=lambda i: -abs(h[i]))[:k]
            logits.append(h[keep] @ w[keep])
        values = np.array(logits)
        expected = [z, values.mean(), ((z - values) ** 2).mean()]
        idx = [3, 5, 2, 1, 4, 0] if len(h) == 6 else np.arange(len(h))[::-1]
        for order in (np.arange(len(h)), idx):
            np.testing.assert_allclose(prune(h[order], w[order], k), expected, rtol=0, atol=1e-12)


def test_w25_landmark_edit_attains_bound_from_all_shift_patterns():
    env = solved("W25", "comparisons")
    for rows, key, gain in [
        ([[2, 1], [0, 3]], [4, -1], 6),
        ([[1, 2], [0, 1]], [1, 1], 2),
        ([[1, 0, 1], [0, 2, 0], [0, 0, 3]], [-1, 0, 5], 1.5),
        ([[3]], [-2], 1),
        ([[1, 2, -1], [1, 0, 3], [0, -2, 1]], [-3, 5, 2], 2.5),
    ]:
        P, k = np.array(rows), np.array(key)
        # A linear objective over the unit cube attains its maximum at a corner.
        corners = 2 * np.indices((2,) * len(k)).reshape(len(k), -1) - 1
        best_gain = np.max(k @ np.linalg.solve(P, corners))
        t, d = env["landmark_edit"](P.copy(), k.copy(), gain)
        assert k @ d == pytest.approx(gain), "Check the signed Louvre gain."
        assert t * best_gain == pytest.approx(gain), "Minimize the largest absolute shift."
        assert np.abs(P @ d).max() == pytest.approx(t), "Attain your bound."


def test_w36_rank_bound_matches_exhaustive_deletion_choices():
    from itertools import permutations

    env = solved("W36", "comparisons")
    rank = env["rival_deletion_order"]
    for ids in (["elm", "ash", "ivy", "oak", "fir", "bay"], [21, 9, 32, 1, 7, 4, 8]):
        # Measure the displacement of each original ID in every possible rival order.
        costs = [
            (order, sum((order.index(src) - i) ** 2 for i, src in enumerate(ids)))
            for order in permutations(ids)
        ]
        for k in range(1, len(ids) + 1):
            top = set(ids[:k])
            choices = [(len(top.intersection(order[:k])), cost) for order, cost in costs]
            for limit in (0, 1, 2, 9, 15, 16, 53, 54, 100, 200):
                result = rank(ids.copy(), k, limit)
                assert sorted(result) == sorted(ids), "Keep every source exactly once."
                shared = len(top.intersection(result[:k]))
                cost = sum((result.index(src) - i) ** 2 for i, src in enumerate(ids))
                expected = min(pair for pair in choices if pair[1] <= limit)
                assert (shared, cost) == expected, f"Check overlap then cost at {k=}, {limit=}."


def test_one_bit_matches_exhaustive_page_partitions():
    from itertools import product

    env = solved("W43", "comparisons")
    for rows in [
        ["B", "C", "B"],
        ["CC", "CB", "CC", "BC"],
        ["BBB", "BCC", "CBC", "CCB"],
        ["BBBB", "BBCC", "CCBB", "CCCC"],
        ["BBBB", "BBCC", "BCBC", "CBCB", "CCBB", "CCCC"],
        ["BBBCB", "BBBCB", "CCBBC", "CBCCC", "BCBCC", "BBCCC", "CBBCB"],
    ]:
        # Fix the encoder first, then choose the majority answer per bit and item.
        best = 0
        for bits in product((0, 1), repeat=len(rows)):
            total = 0
            for bit in (0, 1):
                group = [row for row, value in zip(rows, bits, strict=True) if value == bit]
                for column in zip(*group, strict=True):
                    total += max(column.count("B"), column.count("C"))
            best = max(best, total)
        assert env["best_note_score"](rows) == best, rows


def test_patch_scan_counts_overlapping_coin_patterns():
    from itertools import product

    env = solved("W47", "comparisons")
    for scores in [
        [[0], [0]],
        [[1, -1], [1, -1], [-1, 1]],
        [[1, 1], [-1, 1], [0, 1]],
        [[1, 1, 0], [0, -1, 1]],
        [[-1, 1, 1], [1, -1, 1], [1, 1, -1], [1, 1, 1]],
    ]:
        # A reversal subtracts twice the original score from each affected column.
        columns = list(zip(*scores, strict=True))
        observed = list(map(sum, columns))
        fixed, scan = set(), set()
        for flips in product((False, True), repeat=len(scores)):
            for height, column in enumerate(columns):
                loss = sum(x for x, flip in zip(column, flips, strict=True) if flip)
                total = observed[height] - 2 * loss
                if height == 0 and total >= observed[0]:
                    fixed.add(flips)
                if total >= max(observed):
                    scan.add(flips)
        patterns = 2 ** len(scores)
        expected = (len(fixed) / patterns, len(scan) / patterns)
        assert tuple(env["patch_scan_pvalues"](scores)) == expected, scores


def test_prefix_reset_can_silence_a_write_while_the_head_revisits_it():
    env = solved("W08", "comparisons")
    keys = np.log([1, 2, 2, 1, 4])
    scan, head = env["prefix_responses"]([1, 0, 0.5, 0.25, 1], [1, 1, 0, 2, -1], keys, 2)
    np.testing.assert_allclose(scan, [[0, 0.5], [0, 0.125], [0, 0.125]])
    np.testing.assert_allclose(head, [[1 / 3, 1 / 3], [1 / 10, 4 / 10], [4 / 13, 2 / 13]])
    np.testing.assert_allclose(head @ [1, -1], [0, -0.3, 2 / 13], atol=1e-14)


def test_decoy_vote_bounds_exhaust_all_four_caption_panels():
    from itertools import combinations_with_replacement, product

    env = solved("W20", "comparisons")
    possible = {}
    pairs = [(0, 1), (0, 2), (1, 2)]
    for panel in combinations_with_replacement(product((0, 1), repeat=3), 4):
        errors = tuple(map(sum, zip(*panel, strict=True)))
        overlaps = tuple(sum(row[i] * row[j] for row in panel) for i, j in pairs)
        possible.setdefault((errors, overlaps), set()).add(sum(sum(row) >= 2 for row in panel))
    for (errors, overlaps), counts in possible.items():
        assert env["decoy_vote_bounds"](4, errors, overlaps) == (min(counts), max(counts))


def test_w41_pointer_jumps_match_individual_walks():
    env = solved("W41", "comparisons")
    # Replay one original step at a time through two cycles and a long tail.
    arrows = np.array([7, 4, 9, 8, 6, 1, 5, 2, 0, 7, 3, 10, 11])
    for passes in (1, 2, 3, 4):
        expected = []
        for hops in (2**passes, 2, 2 ** (passes + 1), 4):
            row = []
            for start in range(len(arrows)):
                card = start
                for _ in range(hops):
                    card = arrows[card]
                row.append(card)
            expected.append(row)
        np.testing.assert_array_equal(env["arrow_lenses"](arrows.copy(), passes), expected)


def test_one_chunk_cache_matches_exhaustive_slot_reservations():
    env = solved("W52", "comparisons")
    chunks = [(4, 6, 6), (0, 4, 4), (0, 4, 7), (0, 8, 11), (8, 9, 3), (6, 8, 1)]
    feasible = []
    for keep in range(1 << len(chunks)):
        occupied = set()
        spent = 0
        for i, (start, stop, cost) in enumerate(chunks):
            if not keep & (1 << i):
                spent += cost
            elif occupied.intersection(range(start, stop)):
                break
            else:
                occupied.update(range(start, stop))
        else:
            feasible.append(spent)
    assert env["minimum_replay_ms"](chunks) == min(feasible)


def test_forecast_regrets_match_shared_binary_completions():
    env = solved("W54", "comparisons")
    rows = np.array(
        [[0.2, 0.5, 0.9, 0.8], [0.8, 0.7, 0.2, 0.6], [0.5, 0.8, 0.1, 0.9], [0.5, 0.8, 0.1, 0.9]]
    )
    possible = np.array([[i, 1, j, 0] for i in [0, 1] for j in [0, 1]])
    losses = ((rows[:, None] - possible) ** 2).mean(axis=-1)
    expected = (losses - losses.min(axis=0)).max(axis=1)
    got = env["forecast_regrets"](rows.tolist(), [None, 1, None, 0])
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_voucher_recall_gap_reaches_extremes_on_distinct_order_completions():
    from itertools import product

    env = solved("W59", "comparisons")
    a, b = "R?C?M", "M??CR"
    weights = [3, 4, 1, 0.5, 2]
    gaps = []
    for completion in product("RCM", repeat=(a + b).count("?")):
        replacements = iter(completion)
        recalls = []
        for order in (a, b):
            row = [next(replacements) if token == "?" else token for token in order]
            wrong = sum(w for w, result in zip(weights, row, strict=True) if result != "R")
            caught = sum(w for w, result in zip(weights, row, strict=True) if result == "C")
            recalls.append(caught / wrong)
        gaps.append(recalls[1] - recalls[0])
    np.testing.assert_allclose(env["voucher_recall_gap"](a, b, weights), [min(gaps), max(gaps)])


def test_shared_phrase_bank_matches_random_index_order():
    from fractions import Fraction
    from itertools import combinations, permutations

    env = solved("W01", "comparisons")
    win = env["phrase_win_chance"]
    others = [-3, -1, -1, 0, 0, 2]
    for m in range(len(others) + 1):
        won = total = 0
        for draws in combinations(others, m):
            scores = [-1, *draws]
            for order in permutations(range(m + 1)):
                won += max(order, key=scores.__getitem__) == 0
                total += 1
        assert win(-1, others, m) == Fraction(won, total)


def test_donor_slot_bounds_match_joint_cube_completions():
    from itertools import product

    env = solved("W21", "comparisons")
    bounds = env["donor_slot_bounds"]
    right = [3, 1, 1, 2]
    cap = 2
    for wrong in ([None] * 4, [1, None, 1, None], [None, 3, 0, None], [5, None, None, 0]):
        choices = [
            range(y - cap, y + cap + 1) if z is None else [z]
            for y, z in zip(right, wrong, strict=True)
        ]
        gaps = []
        for a, b, c, d in product(*choices):
            if max(abs(a - b), abs(a - c), abs(b - d), abs(c - d)) <= cap:
                gaps.append((sum(right) - a - b - c - d) / 4)
        assert bounds(right, wrong, cap) == ((min(gaps), max(gaps)) if gaps else None)


def test_w05_pair_variance_matches_every_leave_one_out_update():
    from itertools import product

    env = solved("W05", "comparisons")
    moments = env["blue_gradient_moments"]
    p = np.array([0.13, 0.37, 0.50])
    errors = np.array([0.2, 2.1, 14.5])

    def exact_variance(n):
        draws = np.array(list(product(range(len(p)), repeat=n)))
        mass = p[draws].prod(axis=1)
        rewards = -np.log2(errors[draws])
        other_mean = (rewards.sum(axis=1, keepdims=True) - rewards) / (n - 1)
        gradient = ((rewards - other_mean) * ((draws == 0) - p[0])).mean(axis=1)
        return mass @ (gradient - mass @ gradient) ** 2

    reward = -np.log2(errors)
    mean = p[0] * (reward[0] - p @ reward)
    np.testing.assert_allclose(
        moments(p, errors, 5), [mean, exact_variance(2) / 10, exact_variance(5)]
    )


def test_w27_recovers_opposite_weak_slopes_without_leaking_to_the_past():
    env = solved("W27", "comparisons")
    point = np.array([1.0, 2.0, -3.0])
    h = 2.0**-17
    gain = 3 * h**2

    def block(v):
        x, y, z = v - point
        return np.array([3 * x, 2 * y - x, 256 + z + gain * (x - y) + 3 * (x - y) ** 3])

    real, full, half, corrected = env["probe_token_slopes"](block, point, h)
    for check in (real, full):
        np.testing.assert_array_equal(check[2, :2], [0, 0])
    np.testing.assert_array_equal(half[2, :2], [3 * gain / 4, -3 * gain / 4])
    np.testing.assert_array_equal(corrected, [[3, 0, 0], [-1, 2, 0], [gain, -gain, 1]])


def test_w15_only_quarter_turns_match_three_aliases():
    env = solved("W15", "comparisons")
    probe = env["hue_probes"]
    # Equal chord lengths put each phase at +a or -a modulo 360.
    # Of 1, 7, 13 only 7 can oppose 1 without all three landing on the x axis.
    # Then 8a and 12a are multiples of 360, leaving the two quarter turns.
    grid = list(range(360))
    turns = [13, 1, 7, 2]
    assert probe([0, 60, 120], turns, grid) == ([13, 1, 7], [90, 270])
    assert probe([0, 60, 30], turns, grid) == ([13, 1], [])
    large = [1, 5 + 360 * 10**15]
    assert probe([0, 90, 180, 270], large, [60]) == (large, [60])


def test_w17_odd_cycle_only_fixes_its_own_component():
    env = solved("W17", "comparisons")
    drop = env["pair_ablation"]
    # A five-cycle and a branch, plus a separate square.
    weights = dict(zip("ABCDEFGHIJ", [0.5, -2.5, 1.5, 3.5, -4.5, 7.5, 2.5, 1.5, 6.5, -1.5]))
    edges = ["FA", "GH", "DE", "BC", "CD", "IJ", "AB", "JG", "HI", "EA"]
    rows = [(p, int(weights[p[0]] + weights[p[1]])) for p in edges]
    for v in "ABCDEF":
        assert drop(rows, v) == -weights[v]
    for v in "GHIJ":
        assert drop(rows, v) is None
        assert drop(rows + [("FG", 10)], v) == -weights[v]


def test_partial_foldover_separates_label_effect_from_grader_history():
    env = solved("W37", "comparisons")
    for shift in (-2.5, 0, 3):
        rows = []
        for grader, parity in ((-1, -1), (1, 1), (1, -1), (-1, 1)):
            cells = []
            for label, prefix in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                history = parity * label * prefix
                cells.append(
                    50
                    + 4 * history
                    + 8 * history * grader
                    + 3 * label * history
                    + (shift * grader - 2) * label * prefix
                )
            rows.append(cells)
        apparent, badge, forecast = env["grader_switches"](rows[:3])
        actual = (rows[3][3] - rows[3][1]) - (rows[3][2] - rows[3][0])
        # Each interaction is four times its coefficient. A forecast error on D
        # is twice the difference between the two grader interactions.
        np.testing.assert_allclose(
            [apparent, badge, forecast - actual], [24, 4 * shift - 8, 16 * shift]
        )


def test_rebuilt_curves_need_bends_from_both_grids():
    env = solved("W55", "comparisons")
    left = ([0, 1, 4], [0.5, 1, 0.25])
    right = ([0, 3, 4], [0.5, 0.5, 0.75])
    # On [0,1], [1,3], [3,4] the signed gaps run 0 to .5, .5 to 0 and 0 to -.5.
    # Integrate each squared ramp directly, using width times peak squared over three.
    for original, rebuilt, failures in ((left, right, (4, None)), (right, left, (None, 4))):
        rms, first, second = env["dose_rebuild"](original, rebuilt)
        np.testing.assert_allclose(rms, 0.5 / np.sqrt(3))
        assert (first, second) == failures
