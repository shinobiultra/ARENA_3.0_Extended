"""Tests for 16.2: brute-force ordering oracles for Shapley and Owen values, all on a CPU in a few seconds."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import numpy as np
import torch as t

SIX_PLAYER_DIVIDENDS = {
    frozenset({0}): 0.6,
    frozenset({1}): -0.2,
    frozenset({2}): 0.5,
    frozenset({3}): 0.1,
    frozenset({4}): 0.4,
    frozenset({5}): -0.1,
    frozenset({0, 1, 2}): 1.8,
    frozenset({3, 4, 5}): -0.9,
}


def _solutions():
    from chapter16_shapley_attribution_baselines.exercises.part2_kernelshap_partitionshap import solutions

    return solutions


# ---------------------------------------------------------------------------------------------
# Independent oracles: nothing below uses the learner's code or the lesson's solutions.
# ---------------------------------------------------------------------------------------------
def _coalitions(num_players: int) -> list[frozenset[int]]:
    return [
        frozenset(group)
        for size in range(num_players + 1)
        for group in itertools.combinations(range(num_players), size)
    ]


def _game(num_players: int, value_fn: Callable[[frozenset[int]], float]) -> dict[frozenset[int], float]:
    return {coalition: float(value_fn(coalition)) for coalition in _coalitions(num_players)}


def _dividend_game(num_players: int, dividends: dict, baseline: float = 0.0) -> dict[frozenset[int], float]:
    return _game(
        num_players,
        lambda coalition: baseline + sum(value for term, value in dividends.items() if term <= coalition),
    )


def _ordering_credit(values, orderings, num_players: int) -> t.Tensor:
    credit = t.zeros(num_players, dtype=t.float64)
    count = 0
    for ordering in orderings:
        count += 1
        before = frozenset()
        for player in ordering:
            after = before | {player}
            credit[player] += values[after] - values[before]
            before = after
    return credit / count


def _shapley_oracle(values, num_players: int) -> t.Tensor:
    """Average every player's marginal over all orderings of the players."""
    return _ordering_credit(values, itertools.permutations(range(num_players)), num_players)


def _owen_oracle(values, groups) -> t.Tensor:
    """Average over the orderings in which each group arrives as one block."""

    def orderings():
        for group_order in itertools.permutations(range(len(groups))):
            for within in itertools.product(*(itertools.permutations(groups[i]) for i in group_order)):
                yield tuple(itertools.chain.from_iterable(within))

    return _ordering_credit(values, orderings(), sum(map(len, groups)))


def _constrained_oracle(x, y, w, total) -> np.ndarray:
    """argmin sum_r w_r (y_r - x_r . phi)^2 subject to sum(phi) = total, by parametrising the constraint away."""
    n = x.shape[1]
    basis = np.vstack([np.eye(n - 1), -np.ones(n - 1)])
    particular = np.full(n, total / n)
    sqrt_w = np.sqrt(w)
    theta = np.linalg.lstsq(sqrt_w[:, None] * (x @ basis), sqrt_w * (y - x @ particular), rcond=None)[0]
    return particular + basis @ theta


def _kernel(size: int, num_players: int) -> float:
    return (num_players - 1) / (math.comb(num_players, size) * size * (num_players - size))


def _assert_close(actual, expected, *, msg: str, atol: float = 1e-9) -> None:
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape, f"{msg}: expected shape {expected.shape}, got {actual.shape}."
    assert np.allclose(actual, expected, atol=atol, rtol=0), f"{msg}: expected {expected.tolist()}, got {actual.tolist()}."


# ---------------------------------------------------------------------------------------------
# Part 1: the regression
# ---------------------------------------------------------------------------------------------
def test_kernelshap_kernel_weight(kernelshap_kernel_weight: Callable | None = None):
    kernelshap_kernel_weight = kernelshap_kernel_weight or _solutions().kernelshap_kernel_weight
    for num_players in (3, 4, 6):
        for size in range(1, num_players):
            _assert_close(
                kernelshap_kernel_weight(size, num_players),
                _kernel(size, num_players),
                msg=f"Kernel weight of a size-{size} coalition among {num_players} players",
                atol=1e-12,
            )
    assert kernelshap_kernel_weight(1, 6) > 5 * kernelshap_kernel_weight(3, 6), (
        "The Shapley kernel is far from uniform: a singleton coalition should weigh much more than a size-3 one."
    )
    for bad_size in (0, 6):
        try:
            kernelshap_kernel_weight(bad_size, 6)
        except ValueError:
            pass
        else:
            raise AssertionError("The empty and full coalitions have infinite weight: reject them with a ValueError.")
    print("All tests in `test_kernelshap_kernel_weight` passed!")


def test_kernelshap_regression_rows(kernelshap_regression_rows: Callable | None = None):
    kernelshap_regression_rows = kernelshap_regression_rows or _solutions().kernelshap_regression_rows
    values = _dividend_game(3, {frozenset({0}): 1.0, frozenset({1}): -0.5, frozenset({0, 1, 2}): 1.5}, baseline=7.0)
    x, y, w = kernelshap_regression_rows(values, num_players=3)
    interior = [c for c in _coalitions(3) if 0 < len(c) < 3]
    assert tuple(x.shape) == (6, 3) and tuple(y.shape) == (6,) and tuple(w.shape) == (6,), (
        f"A 3-player table has 6 interior coalitions: expected X (6, 3), y (6,), w (6,); got {tuple(x.shape)}, "
        f"{tuple(y.shape)}, {tuple(w.shape)}."
    )
    for row, coalition in enumerate(interior):
        assert x[row].tolist() == [float(player in coalition) for player in range(3)], (
            f"Row {row} of X should be the 0/1 mask of coalition {sorted(coalition)}."
        )
        _assert_close(y[row].item(), values[coalition] - 7.0, msg="The target is v(S) - v(empty), not v(S)")
        _assert_close(w[row].item(), _kernel(len(coalition), 3), msg="Row weight")
    subset = (frozenset({2}), frozenset({0, 1}))
    x, y, w = kernelshap_regression_rows(values, num_players=3, coalitions=subset)
    assert tuple(x.shape) == (2, 3) and x[0].tolist() == [0.0, 0.0, 1.0], (
        "With `coalitions=`, keep the order given and build rows only for those coalitions."
    )
    for bad in (frozenset(), frozenset({0, 1, 2})):
        try:
            kernelshap_regression_rows(values, num_players=3, coalitions=(bad,))
        except ValueError:
            pass
        else:
            raise AssertionError("The empty and full coalitions are constraints, not rows: reject them.")
    print("All tests in `test_kernelshap_regression_rows` passed!")


def test_constrained_weighted_least_squares(constrained_weighted_least_squares: Callable | None = None):
    constrained_weighted_least_squares = (
        constrained_weighted_least_squares or _solutions().constrained_weighted_least_squares
    )
    rng = np.random.default_rng(0)
    x = rng.integers(0, 2, size=(12, 4)).astype(np.float64)
    x[:4] = np.eye(4)
    y, w, total = rng.normal(size=12), rng.uniform(0.1, 3.0, size=12), 1.7
    result = constrained_weighted_least_squares(t.tensor(x), t.tensor(y), t.tensor(w), total)
    assert abs(result.sum().item() - total) < 1e-9, "The fit must satisfy the constraint sum(phi) = total exactly."
    _assert_close(result.numpy(), _constrained_oracle(x, y, w, total), msg="Constrained weighted least squares")
    # A rank-deficient design (one row for three players): the minimum-norm solution splits the rest equally.
    one_row = constrained_weighted_least_squares(
        t.tensor([[1.0, 0.0, 0.0]], dtype=t.float64),
        t.tensor([1.0], dtype=t.float64),
        t.tensor([1.0], dtype=t.float64),
        6.0,
    )
    _assert_close(one_row.numpy(), [1.0, 2.5, 2.5], msg="Rank-deficient design", atol=1e-12)
    print("All tests in `test_constrained_weighted_least_squares` passed!")


def test_kernelshap_values(kernelshap_values: Callable | None = None):
    kernelshap_values = kernelshap_values or _solutions().kernelshap_values
    for name, values, num_players in (
        (
            "an interacting 3-player game with baseline 7",
            _dividend_game(3, {frozenset({0}): 1.0, frozenset({1}): -0.5, frozenset({0, 1, 2}): 1.5}, 7.0),
            3,
        ),
        ("the 4-player conjunction", _game(4, lambda c: len(c) == 4), 4),
        ("the six-player lesson game", _dividend_game(6, SIX_PLAYER_DIVIDENDS), 6),
    ):
        estimate = kernelshap_values(values, num_players=num_players)
        _assert_close(
            estimate.numpy(),
            _shapley_oracle(values, num_players).numpy(),
            msg=f"Full-table KernelSHAP on {name} should equal exact Shapley",
            atol=1e-9,
        )
    # A partial table must follow the same regression restricted to the sampled rows.
    values = _dividend_game(3, {frozenset({0}): 1.0, frozenset({1}): -0.5, frozenset({2}): 0.25, frozenset({0, 1, 2}): 1.5})
    sample = tuple(c for c in _coalitions(3) if 0 < len(c) < 3)[:-1]
    x = np.array([[float(i in c) for i in range(3)] for c in sample])
    y = np.array([values[c] for c in sample])
    w = np.array([_kernel(len(c), 3) for c in sample])
    expected = _constrained_oracle(x, y, w, values[frozenset({0, 1, 2})])
    _assert_close(
        kernelshap_values(values, num_players=3, coalitions=sample).numpy(),
        expected,
        msg="KernelSHAP on five of the six coalitions",
    )
    print("All tests in `test_kernelshap_values` passed!")


def test_kernelshap_approximation_report(kernelshap_approximation_report: Callable | None = None):
    kernelshap_approximation_report = kernelshap_approximation_report or _solutions().kernelshap_approximation_report
    additive = _game(3, lambda c: sum([1.0, -2.0, 0.5][i] for i in c))
    report = kernelshap_approximation_report(additive, num_players=3)
    _assert_close(report.shapley_values.numpy(), [1.0, -2.0, 0.5], msg="Additive game: KernelSHAP values")
    _assert_close(report.exact_values.numpy(), [1.0, -2.0, 0.5], msg="Additive game: exact values")
    assert report.approximates_exact and report.max_abs_error < 1e-9, (
        "Full-table KernelSHAP recovers an additive game's weights, so the report should say it matches."
    )
    conjunction = _game(3, lambda c: len(c) == 3)
    report = kernelshap_approximation_report(conjunction, num_players=3)
    _assert_close(report.shapley_values.numpy(), [1 / 3] * 3, msg="Conjunction: symmetric players share equally")
    assert report.approximates_exact, "The conjunction game is also recovered exactly by the full table."
    print("All tests in `test_kernelshap_approximation_report` passed!")


# ---------------------------------------------------------------------------------------------
# Part 2: sampling
# ---------------------------------------------------------------------------------------------
def test_sample_interior_coalitions(sample_interior_coalitions: Callable | None = None):
    sample_interior_coalitions = sample_interior_coalitions or _solutions().sample_interior_coalitions
    full = frozenset(range(6))
    for strategy in ("paired_kernel", "uniform"):
        for budget in (12, 24, 62):
            sample = sample_interior_coalitions(6, budget=budget, seed=7, strategy=strategy)
            assert len(sample) == len(set(sample)) == budget, f"{strategy}: expected {budget} distinct coalitions."
            assert all(0 < len(c) < 6 for c in sample), f"{strategy}: the empty and full coalitions are not sampled."
            assert sample == sample_interior_coalitions(6, budget=budget, seed=7, strategy=strategy), (
                f"{strategy}: the same seed must give the same sample."
            )
        different = sample_interior_coalitions(6, budget=12, seed=8, strategy=strategy)
        assert different != sample_interior_coalitions(6, budget=12, seed=7, strategy=strategy), (
            f"{strategy}: different seeds should give different samples."
        )
    paired = sample_interior_coalitions(6, budget=12, seed=7, strategy="paired_kernel")
    assert all((full - c) in paired for c in paired), "A paired sample contains the complement of every coalition."
    try:
        sample_interior_coalitions(6, budget=13, seed=0, strategy="paired_kernel")
    except ValueError:
        pass
    else:
        raise AssertionError("Pairs come two at a time, so an odd paired budget should raise a ValueError.")
    # One pair per sample: the kernel favours the (1, 5)-size pairs, about 52% of the time (uniform: 19%).
    extreme = {
        strategy: np.mean(
            [
                any(len(c) in (1, 5) for c in sample_interior_coalitions(6, budget=2, seed=seed, strategy=strategy))
                for seed in range(300)
            ]
        )
        for strategy in ("paired_kernel", "uniform")
    }
    assert extreme["paired_kernel"] > 0.4, (
        f"Pairs should be drawn in proportion to the Shapley kernel: singleton pairs came up "
        f"{extreme['paired_kernel']:.0%} of the time, expected about 52%."
    )
    assert extreme["uniform"] < 0.4, "Uniform sampling should not favour any coalition size."
    print("All tests in `test_sample_interior_coalitions` passed!")


# ---------------------------------------------------------------------------------------------
# Part 3: partitions and Owen values
# ---------------------------------------------------------------------------------------------
def test_validate_partition(validate_partition: Callable | None = None):
    validate_partition = validate_partition or _solutions().validate_partition
    validate_partition(((0, 2), (1,)), 3)
    for groups in (((0, 1), (1, 2)), ((0, 1),), ((), (0, 1, 2)), ((0, 1), (3,)), ()):
        try:
            validate_partition(groups, 3)
        except ValueError:
            continue
        raise AssertionError(f"{groups} is not a partition of 3 players, so validation should raise a ValueError.")
    print("All tests in `test_validate_partition` passed!")


def test_grouped_coalition_values(grouped_coalition_values: Callable | None = None):
    grouped_coalition_values = grouped_coalition_values or _solutions().grouped_coalition_values
    additive = _game(4, lambda c: sum([1.0, 2.0, 3.0, 4.0][i] for i in c))
    result = grouped_coalition_values(additive, groups=((0, 1), (2, 3)))
    expected = {frozenset(): 0.0, frozenset({0}): 3.0, frozenset({1}): 7.0, frozenset({0, 1}): 10.0}
    assert result == expected, (
        "Group coalition {1} means every player of group 1 (players 2 and 3) is present: expand groups to "
        f"players before looking up the value. Expected {expected}, got {result}."
    )
    interleaved = grouped_coalition_values(additive, groups=((0, 3), (1,), (2,)))
    assert interleaved[frozenset({0})] == 5.0 and interleaved[frozenset({0, 2})] == 8.0, (
        "Groups need not be contiguous: group 0 = players (0, 3) is worth 1 + 4."
    )
    print("All tests in `test_grouped_coalition_values` passed!")


def test_partition_shap_values(partition_shap_values: Callable | None = None):
    partition_shap_values = partition_shap_values or _solutions().partition_shap_values
    six = _dividend_game(6, SIX_PLAYER_DIVIDENDS)
    for groups in (((0, 1, 2), (3, 4, 5)), ((0, 3, 4), (1, 2, 5)), ((0, 1), (2, 3), (4, 5)), ((0, 1, 2, 3, 4, 5),)):
        _assert_close(
            partition_shap_values(six, groups=groups).numpy(),
            _owen_oracle(six, groups).numpy(),
            msg=f"Owen values for groups {groups}",
            atol=1e-9,
        )
    singletons = tuple((i,) for i in range(6))
    _assert_close(
        partition_shap_values(six, groups=singletons).numpy(),
        _shapley_oracle(six, 6).numpy(),
        msg="Singleton groups reduce to ordinary Shapley",
    )
    # The misaligned grouping moves credit even though the total is conserved.
    misaligned = partition_shap_values(six, groups=((0, 3, 4), (1, 2, 5)))
    _assert_close(misaligned.numpy(), [1.5, 0.25, 0.95, -0.125, 0.175, -0.55], msg="Misaligned Owen values")
    print("All tests in `test_partition_shap_values` passed!")


def test_partition_shap_report(partition_shap_report: Callable | None = None):
    partition_shap_report = partition_shap_report or _solutions().partition_shap_report
    additive = _game(4, lambda c: sum([1.0, 2.0, 3.0, 4.0][i] for i in c))
    report = partition_shap_report(additive, groups=((0, 1), (2, 3)))
    _assert_close(report.group_values.numpy(), [3.0, 7.0], msg="Additive game: group values")
    _assert_close(report.player_values.numpy(), [1.0, 2.0, 3.0, 4.0], msg="Additive game: player values")
    assert report.recovers_exact, "In an additive game any grouping recovers exact Shapley."
    six = _dividend_game(6, SIX_PLAYER_DIVIDENDS)
    aligned = partition_shap_report(six, groups=((0, 1, 2), (3, 4, 5)))
    assert aligned.recovers_exact and aligned.max_abs_error < 1e-9, (
        "Both three-way interactions sit inside one group, so this grouping recovers exact Shapley."
    )
    misaligned = partition_shap_report(six, groups=((0, 3, 4), (1, 2, 5)))
    assert not misaligned.recovers_exact and abs(misaligned.max_abs_error - 0.3) < 1e-9, (
        f"The misaligned grouping splits both interactions: its largest error is 0.3, got {misaligned.max_abs_error}."
    )
    assert abs(misaligned.player_values.sum().item() - 2.2) < 1e-9, "Owen values are still efficient."
    _assert_close(misaligned.exact_values.numpy(), _shapley_oracle(six, 6).numpy(), msg="Report's exact values")
    try:
        partition_shap_report(additive, groups=((0, 1), (1, 2, 3)))
    except ValueError:
        pass
    else:
        raise AssertionError("Overlapping groups should raise a ValueError.")
    print("All tests in `test_partition_shap_report` passed!")


def test_random_balanced_partition(random_balanced_partition: Callable | None = None):
    random_balanced_partition = random_balanced_partition or _solutions().random_balanced_partition
    groups = random_balanced_partition(6, 2, seed=0)
    ordering = t.randperm(6, generator=t.Generator().manual_seed(0)).tolist()
    assert groups == (tuple(sorted(ordering[:3])), tuple(sorted(ordering[3:]))), (
        "Draw `t.randperm(num_players, generator=t.Generator().manual_seed(seed))`, cut it into equal consecutive "
        f"chunks and sort each chunk. Expected {(tuple(sorted(ordering[:3])), tuple(sorted(ordering[3:])))}, got {groups}."
    )
    three = random_balanced_partition(6, 3, seed=5)
    assert len(three) == 3 and all(len(group) == 2 for group in three), "Three groups of six players have two each."
    assert sorted(p for group in three for p in group) == list(range(6)), "Every player appears exactly once."
    assert random_balanced_partition(6, 3, seed=5) == three, "The same seed gives the same partition."
    assert len({random_balanced_partition(6, 2, seed=s) for s in range(30)}) > 5, "Different seeds give different partitions."
    print("All tests in `test_random_balanced_partition` passed!")

