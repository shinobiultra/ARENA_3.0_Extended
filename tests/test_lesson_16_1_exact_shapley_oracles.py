"""16.1 Exact Shapley on ground-truth games: tiny CPU oracles and wrong-answer rejection."""
from __future__ import annotations

import importlib

import pytest

MODULE = "chapter16_shapley_attribution_baselines.exercises.part1_exact_shapley"


ORACLES = [
    ("test_all_coalitions_enumerates_the_power_set", ["all_coalitions"]),
    ("test_complete_table_normalization", ["all_coalitions", "normalize_coalition_values", "coalition_values_from_function"]),
    ("test_dividend_game_and_analytic_oracle", ["game_from_dividends", "shapley_from_dividends"]),
    ("test_weighted_marginal_rows", ["marginal_contribution_rows"]),
    ("test_additive_game_and_exact_shapley_recover_weights", ["additive_game", "exact_shapley_values"]),
    ("test_exact_shapley_values_match_a_hand_worked_game", ["exact_shapley_values"]),
    ("test_exact_shapley_requires_a_complete_coalition_table", ["exact_shapley_values"]),
    ("test_conjunction_game_splits_symmetric_credit_and_checks_efficiency", ["conjunction_game", "exact_shapley_values", "shapley_efficiency_report"]),
    ("test_permutation_shapley_values_follow_the_orderings", ["permutation_shapley_values"]),
    ("test_permutation_parity_report_matches_exact_formula", ["conjunction_game", "permutation_parity_report"]),
    ("test_interaction_gap_report_catches_leave_one_out_overcount", ["conjunction_game", "interaction_gap_report"]),
    ("test_interaction_scale_sweep", ["interaction_scale_sweep"]),
]


@pytest.mark.parametrize("oracle,functions", ORACLES)
def test_visible_student_methods_with_local_independent_oracles(oracle, functions):
    methods = importlib.import_module(MODULE + ".solutions")
    tests = importlib.import_module(MODULE + ".tests")
    getattr(tests, oracle)(*[getattr(methods, name) for name in functions])


def test_oracles_reject_broken_student_answers():
    import torch

    methods = importlib.import_module(MODULE + ".solutions")
    tests = importlib.import_module(MODULE + ".tests")
    with pytest.raises(AssertionError):
        tests.test_dividend_game_and_analytic_oracle(methods.game_from_dividends,
                                                   lambda *args: torch.zeros(4, dtype=torch.float64))
    with pytest.raises(AssertionError):
        tests.test_interaction_scale_sweep(lambda scales: {
            "shapley_efficiency_error": torch.zeros_like(scales),
            "oracle_max_error": torch.zeros_like(scales),
            "leave_one_out_overcount": torch.zeros_like(scales),
        })


def _banzhaf(methods):
    """Wrong variant: average the marginals uniformly over contexts (Banzhaf weights) instead of the Shapley weights."""
    def exact_shapley_values(values, *, num_players):
        import torch

        out = torch.zeros(num_players, dtype=torch.float64)
        for player in range(num_players):
            rows = methods.marginal_contribution_rows(values, num_players=num_players, player=player)
            out[player] = sum(marginal for _, marginal, _ in rows) / len(rows)
        return out

    return exact_shapley_values


def test_banzhaf_weights_fail_the_shapley_tests():
    methods = importlib.import_module(MODULE + ".solutions")
    tests = importlib.import_module(MODULE + ".tests")
    wrong = _banzhaf(methods)
    with pytest.raises(AssertionError):
        tests.test_exact_shapley_values_match_a_hand_worked_game(wrong)
    with pytest.raises(AssertionError):
        tests.test_conjunction_game_splits_symmetric_credit_and_checks_efficiency(
            methods.conjunction_game, wrong, methods.shapley_efficiency_report
        )


def test_orderings_drawn_with_replacement_fail_the_permutation_tests():
    """Wrong variant: every step of an "ordering" picks a random player, so players repeat and others never arrive."""
    import itertools
    import random

    import torch

    methods = importlib.import_module(MODULE + ".solutions")
    tests = importlib.import_module(MODULE + ".tests")

    def permutation_shapley_values(values, *, num_players, orderings=None):
        values = methods.normalize_coalition_values(values, num_players=num_players)
        rng = random.Random(0)
        if orderings is None:
            count = len(list(itertools.permutations(range(num_players))))
            orderings = [tuple(rng.randrange(num_players) for _ in range(num_players)) for _ in range(count)]
        result = torch.zeros(num_players, dtype=torch.float64)
        for ordering in orderings:
            before = frozenset()
            for player in ordering:
                result[player] += values[before | {player}] - values[before]
                before = before | {player}
        return result / len(orderings)

    with pytest.raises(AssertionError):
        tests.test_permutation_shapley_values_follow_the_orderings(permutation_shapley_values)


def test_a_permutation_average_with_the_wrong_denominator_fails():
    import torch

    methods = importlib.import_module(MODULE + ".solutions")
    tests = importlib.import_module(MODULE + ".tests")

    def wrong(values, *, num_players, orderings=None):
        return methods.permutation_shapley_values(values, num_players=num_players, orderings=orderings) * 2

    with pytest.raises(AssertionError):
        tests.test_permutation_shapley_values_follow_the_orderings(wrong)


def test_leave_one_out_that_equals_shapley_fails_the_gap_test():
    methods = importlib.import_module(MODULE + ".solutions")
    tests = importlib.import_module(MODULE + ".tests")

    def wrong_gap(values, *, num_players, min_overcount=0.5):
        return methods.InteractionGapReport(1.0, 1.0, 0.0, False) if hasattr(methods, "InteractionGapReport") else None

    with pytest.raises(AssertionError):
        tests.test_interaction_gap_report_catches_leave_one_out_overcount(methods.conjunction_game, wrong_gap)
