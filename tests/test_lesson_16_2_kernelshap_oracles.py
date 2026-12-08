"""16.2 KernelSHAP and PartitionSHAP: independent brute-force oracles, and wrong variants that must fail."""

from __future__ import annotations

import importlib
import itertools
import math

import pytest

MODULE = "chapter16_shapley_attribution_baselines.exercises.part2_kernelshap_partitionshap"


ORACLES = [
    ("test_kernelshap_kernel_weight", ["kernelshap_kernel_weight"]),
    ("test_kernelshap_regression_rows", ["kernelshap_regression_rows"]),
    ("test_constrained_weighted_least_squares", ["constrained_weighted_least_squares"]),
    ("test_kernelshap_values", ["kernelshap_values"]),
    ("test_kernelshap_approximation_report", ["kernelshap_approximation_report"]),
    ("test_sample_interior_coalitions", ["sample_interior_coalitions"]),
    ("test_validate_partition", ["validate_partition"]),
    ("test_grouped_coalition_values", ["grouped_coalition_values"]),
    ("test_partition_shap_values", ["partition_shap_values"]),
    ("test_partition_shap_report", ["partition_shap_report"]),
    ("test_random_balanced_partition", ["random_balanced_partition"]),
]


@pytest.fixture(scope="module")
def methods():
    return importlib.import_module(MODULE + ".solutions")


@pytest.fixture(scope="module")
def checks():
    return importlib.import_module(MODULE + ".tests")


@pytest.mark.parametrize("oracle,functions", ORACLES)
def test_visible_methods_against_independent_cpu_oracles(oracle, functions, methods, checks):
    getattr(checks, oracle)(*[getattr(methods, name) for name in functions])


def test_float32_default_dtype_does_not_change_the_answers(methods, checks):
    import torch

    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        checks.test_kernelshap_values(methods.kernelshap_values)
        checks.test_partition_shap_values(methods.partition_shap_values)
    finally:
        torch.set_default_dtype(previous)


def test_rank_deficient_fits_are_stable_across_thread_counts(methods):
    import torch

    game = methods.coalition_values_from_function(3, lambda c: sum([1.0, 2.0, 3.0][i] for i in c))
    previous = torch.get_num_threads()
    try:
        for threads in (1, 2, 8):
            torch.set_num_threads(threads)
            for _ in range(3):
                estimate = methods.kernelshap_values(game, num_players=3, coalitions=(frozenset({0}),))
                torch.testing.assert_close(estimate, torch.tensor([1.0, 2.5, 2.5], dtype=torch.float64), atol=1e-12, rtol=0)
    finally:
        torch.set_num_threads(previous)


# ---- wrong variants: each must fail the lesson's own test --------------------------------------
def test_uniform_kernel_weights_fail_the_kernelshap_tests(methods, checks):
    """The plan's wrong variant: uniform row weights solve a different regression, so full-table parity breaks."""

    def uniform_weight_values(values, *, num_players, coalitions=None):
        import torch

        X, y, w = methods.kernelshap_regression_rows(values, num_players=num_players, coalitions=coalitions)
        full = frozenset(range(num_players))
        total = values[full] - values[frozenset()]
        return methods.constrained_weighted_least_squares(X, y, torch.ones_like(w), total)

    with pytest.raises(AssertionError):
        checks.test_kernelshap_values(uniform_weight_values)
    with pytest.raises(AssertionError):
        checks.test_kernelshap_kernel_weight(lambda size, num_players: 1.0)


def test_dropping_the_efficiency_constraint_fails(methods, checks):
    import torch

    def unconstrained(values, *, num_players, coalitions=None):
        X, y, w = methods.kernelshap_regression_rows(values, num_players=num_players, coalitions=coalitions)
        sqrt_w = w.sqrt()
        return torch.linalg.lstsq(sqrt_w[:, None] * X, sqrt_w * y, driver="gelsd").solution

    with pytest.raises(AssertionError):
        checks.test_kernelshap_values(unconstrained)


def test_owen_values_as_group_shapley_split_equally_fail_the_partition_tests(methods, checks):
    """The plan's wrong variant: Shapley over the groups, with each group's credit split equally among its players."""
    import torch

    def equal_split_values(values, *, groups):
        group_values = methods.exact_shapley_values(
            methods.grouped_coalition_values(values, groups=groups), num_players=len(groups)
        )
        result = torch.zeros(sum(len(g) for g in groups), dtype=torch.float64)
        for index, group in enumerate(groups):
            for player in group:
                result[player] = group_values[index] / len(group)
        return result

    with pytest.raises(AssertionError):
        checks.test_partition_shap_values(equal_split_values)


def test_ignoring_the_groups_fails_the_partition_report(methods, checks):
    """Ordinary Shapley passes the aligned and singleton cases but not the misaligned one."""

    def ignore_groups(values, *, groups):
        return methods.exact_shapley_values(values, num_players=sum(len(g) for g in groups))

    with pytest.raises(AssertionError):
        checks.test_partition_shap_values(ignore_groups)


def test_a_sampler_that_ignores_the_kernel_fails_the_sampling_test(methods, checks):
    """Complement pairs drawn uniformly, not by kernel weight, are complete pairs but the wrong distribution."""
    import torch

    def uniform_pairs(num_players, *, budget, seed, strategy):
        if strategy == "uniform":
            return methods.sample_interior_coalitions(num_players, budget=budget, seed=seed, strategy="uniform")
        full = frozenset(range(num_players))
        interior = [c for c in methods.all_coalitions(num_players) if 0 < len(c) < num_players]
        if budget % 2:
            raise ValueError("odd")
        if budget >= len(interior):
            return tuple(interior)
        pairs, seen = [], set()
        for coalition in interior:
            if coalition not in seen:
                pairs.append((coalition, full - coalition))
                seen.update(pairs[-1])
        order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(seed))[: budget // 2]
        return tuple(c for index in order.tolist() for c in pairs[index])

    with pytest.raises(AssertionError):
        checks.test_sample_interior_coalitions(uniform_pairs)


def test_a_sampler_without_complements_fails(methods, checks):
    def no_pairs(num_players, *, budget, seed, strategy):
        return methods.sample_interior_coalitions(num_players, budget=budget, seed=seed, strategy="uniform")

    with pytest.raises(AssertionError):
        checks.test_sample_interior_coalitions(no_pairs)


def test_group_indices_used_as_players_fail_the_grouping_test(methods, checks):
    def no_expansion(values, *, groups):
        return methods.coalition_values_from_function(len(groups), lambda chosen: values[frozenset(chosen)])

    with pytest.raises(AssertionError):
        checks.test_grouped_coalition_values(no_expansion)


# ---- the lesson's own play checks ----------------------------------------------------------------
@pytest.mark.parametrize(
    "budget,seed,groups",
    list(itertools.product((12, 24, 62), (0, 4), (((0, 1, 2), (3, 4, 5)), ((0, 3, 4), (1, 2, 5))))),
)
def test_play_comparison_agrees_with_the_permutation_oracle(methods, budget, seed, groups):
    result = methods.compare_methods(dividends=methods.GAME_DIVIDENDS, budget=budget, seed=seed, groups=groups)
    methods.check_comparison(result, budget)
    assert math.isclose(result["errors"]["Full table"], 0.0, abs_tol=1e-9)
