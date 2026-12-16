# %%


MAIN = __name__ == "__main__"

# %%

import itertools
import math
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

chapter = "chapter16_shapley_attribution_baselines"
root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter16_shapley_attribution_baselines.exercises.part1_exact_shapley import tests, utils

assets_dir = root_dir / chapter / "exercises" / "part1_exact_shapley" / "media"
Coalition = frozenset[int]
if MAIN:
    t.set_num_threads(4)
    t.set_grad_enabled(False)
    utils.set_plot_style()


@dataclass(frozen=True)
class ShapleyEfficiencyReport:
    shapley_sum: float
    total_value_delta: float
    efficiency_error: float
    satisfies_efficiency: bool


@dataclass(frozen=True)
class PermutationParityReport:
    max_abs_error: float
    matches_exact: bool


@dataclass(frozen=True)
class InteractionGapReport:
    shapley_total: float
    leave_one_out_total: float
    overcount: float
    detects_interaction_overcount: bool

# %%

def all_coalitions(num_players: int) -> tuple[Coalition, ...]:
    """Every subset of range(num_players) as a frozenset, ordered by size."""
    if num_players <= 0:
        raise ValueError("num_players must be positive.")
    return tuple(
        frozenset(group)
        for size in range(num_players + 1)
        for group in itertools.combinations(range(num_players), size)
    )


def normalize_coalition_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
) -> dict[Coalition, float]:
    """The same table with frozenset keys in canonical order. Raise ValueError if a coalition is missing or extra."""
    normalized = {frozenset(key): float(value) for key, value in coalition_values.items()}
    expected = set(all_coalitions(num_players))
    missing = expected - set(normalized)
    extra = set(normalized) - expected
    if missing or extra:
        raise ValueError(
            f"coalition table has missing coalitions={len(missing)} and extra coalitions={len(extra)}"
        )
    return {coalition: normalized[coalition] for coalition in all_coalitions(num_players)}


def coalition_values_from_function(
    num_players: int,
    value_fn: Callable[[Coalition], float],
) -> dict[Coalition, float]:
    """The table {coalition: value_fn(coalition)} over every coalition."""
    return {coalition: float(value_fn(coalition)) for coalition in all_coalitions(num_players)}


if MAIN:
    tests.test_all_coalitions_enumerates_the_power_set(all_coalitions)
    tests.test_complete_table_normalization(
        all_coalitions, normalize_coalition_values, coalition_values_from_function
    )

# %%

PLAYER_NAMES = utils.PLAYER_NAMES  # ("input", "memory", "router", "readout")
DIRECT_DIVIDENDS = {
    frozenset({0}): 0.8,
    frozenset({1}): -0.2,
    frozenset({2}): 0.4,
    frozenset({3}): 0.1,
}
INTERACTION_DIVIDENDS = {
    frozenset({0, 1}): 1.2,
    frozenset({1, 2}): -0.6,
    frozenset({2, 3}): 0.9,
    frozenset({0, 1, 2}): 1.5,
}
BASELINE_VALUE = 0.3


def scaled_dividends(interaction_scale: float = 1.0) -> dict[Coalition, float]:
    """The direct dividends plus every interaction dividend multiplied by `interaction_scale`."""
    return DIRECT_DIVIDENDS | {
        term: float(interaction_scale) * value for term, value in INTERACTION_DIVIDENDS.items()
    }

# %%

def game_from_dividends(
    num_players: int,
    dividends: Mapping[Coalition | tuple[int, ...], float],
    baseline: float = 0.0,
) -> dict[Coalition, float]:
    """The coalition table: baseline plus every dividend whose players are all in the coalition."""
    normalized = {frozenset(term): float(value) for term, value in dividends.items()}
    if any(not term for term in normalized):
        raise ValueError("Use baseline for the empty dividend.")
    if any(player < 0 or player >= num_players for term in normalized for player in term):
        raise ValueError("Dividend contains a player outside the game.")
    return coalition_values_from_function(
        num_players,
        lambda coalition: float(baseline)
        + sum(value for term, value in normalized.items() if term.issubset(coalition)),
    )


def shapley_from_dividends(
    num_players: int,
    dividends: Mapping[Coalition | tuple[int, ...], float],
) -> t.Tensor:
    """The analytic Shapley values: each dividend split equally among its players. Shape (num_players,)."""
    result = t.zeros(num_players, dtype=t.float64)
    for raw_term, raw_dividend in dividends.items():
        term = frozenset(raw_term)
        if not term:
            raise ValueError("The empty dividend is a baseline, not player credit.")
        for player in term:
            result[player] += float(raw_dividend) / len(term)
    return result


if MAIN:
    tests.test_dividend_game_and_analytic_oracle(game_from_dividends, shapley_from_dividends)

# %%

if MAIN:
    organism_dividends = scaled_dividends(1.0)
    organism_values = game_from_dividends(4, organism_dividends, baseline=BASELINE_VALUE)
    analytic_oracle = shapley_from_dividends(4, organism_dividends)
    full_coalition = frozenset(range(4))
    print(
        f"Empty value = {organism_values[frozenset()]:.3f}; full value = {organism_values[full_coalition]:.3f}; "
        f"total change = {organism_values[full_coalition] - organism_values[frozenset()]:.3f}"
    )
    print("Analytic oracle =", [round(value, 3) for value in analytic_oracle.tolist()])
    print("\nComplete coalition table:")
    for coalition, value in organism_values.items():
        names = ", ".join(PLAYER_NAMES[player] for player in sorted(coalition)) or "empty"
        print(f"  {str(sorted(coalition)):<14} {names:<31} value={value:5.2f}")

# %%

def marginal_contribution_rows(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
    player: int,
) -> tuple[tuple[Coalition, float, float], ...]:
    """Rows (coalition S without `player`, v(S + player) - v(S), weight |S|!(n-|S|-1)!/n!), in canonical order."""
    if player < 0 or player >= num_players:
        raise ValueError("player must index this game.")
    values = normalize_coalition_values(coalition_values, num_players=num_players)
    rows = []
    for coalition in all_coalitions(num_players):
        if player in coalition:
            continue
        size = len(coalition)
        weight = math.factorial(size) * math.factorial(num_players - size - 1) / math.factorial(num_players)
        marginal = values[coalition | {player}] - values[coalition]
        rows.append((coalition, marginal, weight))
    return tuple(rows)


def exact_shapley_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
) -> t.Tensor:
    """Exact Shapley values from the weighted marginal rows. Shape (num_players,)."""
    result = t.zeros(num_players, dtype=t.float64)
    for player in range(num_players):
        result[player] = sum(
            marginal * weight
            for _, marginal, weight in marginal_contribution_rows(
                coalition_values, num_players=num_players, player=player
            )
        )
    return result


def additive_game(weights: t.Tensor) -> dict[Coalition, float]:
    """The game v(S) = sum of weights[i] for i in S."""
    weights = weights.detach().flatten().double()
    return coalition_values_from_function(
        int(weights.numel()),
        lambda coalition: weights[list(coalition)].sum().item() if coalition else 0.0,
    )


if MAIN:
    tests.test_weighted_marginal_rows(marginal_contribution_rows)
    tests.test_additive_game_and_exact_shapley_recover_weights(additive_game, exact_shapley_values)
    tests.test_exact_shapley_values_match_a_hand_worked_game(exact_shapley_values)
    tests.test_exact_shapley_requires_a_complete_coalition_table(exact_shapley_values)

# %%

if MAIN:
    exact_values = exact_shapley_values(organism_values, num_players=4)
    print("Exact Shapley =", [round(value, 3) for value in exact_values.tolist()])
    print("\nThe memory (player 1), one context at a time:")
    print("  already present        marginal   weight   weighted")
    memory_rows = marginal_contribution_rows(organism_values, num_players=4, player=1)
    for coalition, marginal, weight in memory_rows:
        print(f"  {str(sorted(coalition)):<20} {marginal:>7.2f}   {weight:>6.3f}   {marginal * weight:>8.3f}")
    print(f"  weighted sum = {sum(m * w for _, m, w in memory_rows):.3f}")
    memory_marginals = [marginal for _, marginal, _ in memory_rows]
    print(f"  marginal contributions range from {min(memory_marginals):.1f} to {max(memory_marginals):.1f}")

# %%

def conjunction_game(num_players: int) -> dict[Coalition, float]:
    """The game that is worth 1 only when every player is present, and 0 otherwise."""
    full = frozenset(range(num_players))
    return coalition_values_from_function(num_players, lambda coalition: coalition == full)


def shapley_efficiency_report(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
    tolerance: float = 1e-9,
) -> ShapleyEfficiencyReport:
    """Compare the sum of exact Shapley values with v(full) - v(empty)."""
    values = normalize_coalition_values(coalition_values, num_players=num_players)
    shapley_sum = exact_shapley_values(values, num_players=num_players).sum().item()
    delta = values[frozenset(range(num_players))] - values[frozenset()]
    error = abs(shapley_sum - delta)
    return ShapleyEfficiencyReport(
        shapley_sum=shapley_sum,
        total_value_delta=delta,
        efficiency_error=error,
        satisfies_efficiency=error <= tolerance,
    )


if MAIN:
    tests.test_conjunction_game_splits_symmetric_credit_and_checks_efficiency(
        conjunction_game, exact_shapley_values, shapley_efficiency_report
    )

# %%

if MAIN:
    efficiency = shapley_efficiency_report(organism_values, num_players=4)
    oracle_error = (exact_values - analytic_oracle).abs().max().item()
    dummy_values = game_from_dividends(5, organism_dividends, baseline=BASELINE_VALUE)
    dummy_attribution = exact_shapley_values(dummy_values, num_players=5)[4].item()
    three_player = exact_shapley_values(conjunction_game(3), num_players=3)
    assert oracle_error < 1e-12 and abs(dummy_attribution) < 1e-12
    print("Three-player conjunction:", [round(value, 3) for value in three_player.tolist()])
    print(f"Dummy player's credit: {dummy_attribution:.3f}")
    print(f"Efficiency error: {efficiency.efficiency_error:.2e}")
    print(f"Largest difference from the dividend oracle: {oracle_error:.2e}")

# %%

def permutation_shapley_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
    orderings: list[tuple[int, ...]] | None = None,
) -> t.Tensor:
    """Average each player's entry marginal over `orderings` (default: all n! orderings)."""
    values = normalize_coalition_values(coalition_values, num_players=num_players)
    if orderings is None:
        orderings = list(itertools.permutations(range(num_players)))
    result = t.zeros(num_players, dtype=t.float64)
    for ordering in orderings:
        before = frozenset()
        for player in ordering:
            result[player] += values[before | {player}] - values[before]
            before = before | {player}
    return result / len(orderings)


def permutation_parity_report(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
    tolerance: float = 1e-9,
) -> PermutationParityReport:
    """Largest absolute difference between permutation Shapley (all orderings) and exact Shapley."""
    exact = exact_shapley_values(coalition_values, num_players=num_players)
    permutation = permutation_shapley_values(coalition_values, num_players=num_players)
    error = float((exact - permutation).abs().max().item())
    return PermutationParityReport(max_abs_error=error, matches_exact=error <= tolerance)


if MAIN:
    tests.test_permutation_shapley_values_follow_the_orderings(permutation_shapley_values)
    tests.test_permutation_parity_report_matches_exact_formula(conjunction_game, permutation_parity_report)

# %%

if MAIN:
    permutation_values = permutation_shapley_values(organism_values, num_players=4)
    permutation_error = (permutation_values - exact_values).abs().max().item()
    print(f"Permutation Shapley = {[round(value, 3) for value in permutation_values.tolist()]}")
    print(f"Largest difference from exact: {permutation_error:.2e} across {math.factorial(4)} orderings")

# %%

def leave_one_out_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
) -> t.Tensor:
    """v(full) - v(full without i) for every player i. Shape (num_players,)."""
    values = normalize_coalition_values(coalition_values, num_players=num_players)
    full = frozenset(range(num_players))
    return t.tensor(
        [values[full] - values[full - {player}] for player in range(num_players)],
        dtype=t.float64,
    )


def interaction_gap_report(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
    min_overcount: float = 0.5,
) -> InteractionGapReport:
    """Shapley total, leave-one-out total and their difference (the overcount)."""
    shapley_total = exact_shapley_values(coalition_values, num_players=num_players).sum().item()
    leave_one_out_total = leave_one_out_values(coalition_values, num_players=num_players).sum().item()
    overcount = leave_one_out_total - shapley_total
    return InteractionGapReport(
        shapley_total=shapley_total,
        leave_one_out_total=leave_one_out_total,
        overcount=overcount,
        detects_interaction_overcount=overcount >= min_overcount,
    )


if MAIN:
    tests.test_interaction_gap_report_catches_leave_one_out_overcount(
        conjunction_game, interaction_gap_report
    )

# %%

if MAIN:
    leave_one_out = leave_one_out_values(organism_values, num_players=4)
    interaction_gap = interaction_gap_report(organism_values, num_players=4)
    print("Leave-one-out =", [round(value, 3) for value in leave_one_out.tolist()])
    print(
        f"Shapley total = {interaction_gap.shapley_total:.3f}; "
        f"leave-one-out total = {interaction_gap.leave_one_out_total:.3f}; "
        f"overcount = {interaction_gap.overcount:.3f}"
    )

# %%

def interaction_scale_sweep(scales: t.Tensor) -> dict[str, t.Tensor]:
    """For each scale: "shapley_efficiency_error", "oracle_max_error" and "leave_one_out_overcount"."""
    efficiency_errors, oracle_errors, overcounts = [], [], []
    for scale in scales.detach().flatten().double().tolist():
        dividends = scaled_dividends(scale)
        values = game_from_dividends(4, dividends, baseline=BASELINE_VALUE)
        exact = exact_shapley_values(values, num_players=4)
        oracle = shapley_from_dividends(4, dividends)
        efficiency_errors.append(shapley_efficiency_report(values, num_players=4).efficiency_error)
        oracle_errors.append((exact - oracle).abs().max().item())
        overcounts.append(leave_one_out_values(values, num_players=4).sum().item() - exact.sum().item())
    return {
        "shapley_efficiency_error": t.tensor(efficiency_errors, dtype=t.float64),
        "oracle_max_error": t.tensor(oracle_errors, dtype=t.float64),
        "leave_one_out_overcount": t.tensor(overcounts, dtype=t.float64),
    }


if MAIN:
    tests.test_interaction_scale_sweep(interaction_scale_sweep)

# %%

if MAIN:
    sweep_scales = t.linspace(0.0, 2.0, 9, dtype=t.float64)
    sweep = interaction_scale_sweep(sweep_scales)
    print(f"Additive game (scale 0): leave-one-out surplus = {sweep['leave_one_out_overcount'][0]:.3f}")
    print(f"Scale 1: leave-one-out surplus = {sweep['leave_one_out_overcount'][4]:.3f}")
    print(f"Scale 2: leave-one-out surplus = {sweep['leave_one_out_overcount'][-1]:.3f}")
    print(f"Largest Shapley efficiency error over the sweep: {sweep['shapley_efficiency_error'].max():.2e}")
    print(f"Largest difference from the dividend oracle over the sweep: {sweep['oracle_max_error'].max():.2e}")

# %%

if MAIN:
    input_rows = marginal_contribution_rows(organism_values, num_players=4, player=0)
    additive_values = game_from_dividends(4, DIRECT_DIVIDENDS, baseline=BASELINE_VALUE)
    additive_rows = marginal_contribution_rows(additive_values, num_players=4, player=0)
    context_sizes = [len(coalition) for coalition, _, _ in input_rows]
    input_marginals = [marginal for _, marginal, _ in input_rows]
    additive_marginals = [marginal for _, marginal, _ in additive_rows]
    assert oracle_error < 1e-12 and permutation_error < 1e-12 and efficiency.efficiency_error < 1e-12
    assert abs(interaction_gap.overcount - 4.5) < 1e-12 and abs(sweep["leave_one_out_overcount"][-1].item() - 9.0) < 1e-12
    utils.plot_signature(
        analytic_oracle,
        exact_values,
        permutation_values,
        leave_one_out,
        sweep_scales,
        sweep["leave_one_out_overcount"],
        sweep["shapley_efficiency_error"],
        context_sizes,
        input_marginals,
        additive_marginals,
        path=assets_dir / "exact_shapley_signature.png",
    )
    plt.show()
    print(
        f"Largest difference from the oracle: exact {oracle_error:.1e}, permutation "
        f"{(permutation_values - analytic_oracle).abs().max().item():.1e}"
    )
    print(f"Input's marginal contribution: {min(input_marginals):.1f} to {max(input_marginals):.1f} (additive control: {min(additive_marginals):.1f} to {max(additive_marginals):.1f})")

# %%

if MAIN:
    PLAY_INTERACTION_SCALE = 0.5
    PLAY_PLAYER = 1
    
    play_dividends = scaled_dividends(PLAY_INTERACTION_SCALE)
    play_values = game_from_dividends(4, play_dividends, baseline=BASELINE_VALUE)
    play_shapley = exact_shapley_values(play_values, num_players=4)
    play_loo = leave_one_out_values(play_values, num_players=4)
    play_rows = marginal_contribution_rows(play_values, num_players=4, player=PLAY_PLAYER)
    t.testing.assert_close(play_shapley, shapley_from_dividends(4, play_dividends), atol=1e-12, rtol=0)
    print(f"Interaction scale {PLAY_INTERACTION_SCALE:.2f}, player {PLAY_PLAYER} ({PLAYER_NAMES[PLAY_PLAYER]})")
    print(f"Shapley: {play_shapley[PLAY_PLAYER]:.3f}   leave-one-out: {play_loo[PLAY_PLAYER]:.3f}")
    print("Context marginals:", [round(marginal, 3) for _, marginal, _ in play_rows])

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "C < B = A", from lowest to highest
    "Q4": "",
    "Q5": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

# %%

quiz = Quiz({
    "Q1": Interval("a", points=2),
    "Q2": Interval("d", points=3),
    "Q3": Ranking("C = D < B < A"),
    "Q4": Interval("c", points=3),
    "Q5": Interval("b", points=3),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    started = time.perf_counter()
    no_triple = {coalition: value for coalition, value in organism_dividends.items() if len(coalition) < 3}
    q1_value = interaction_gap_report(game_from_dividends(4, no_triple, baseline=BASELINE_VALUE), num_players=4).overcount
    q2_value = exact_shapley_values(
        game_from_dividends(4, scaled_dividends(2.0), baseline=BASELINE_VALUE), num_players=4
    )[1].item()
    q3_game = game_from_dividends(4, scaled_dividends(1.0) | {frozenset({1, 3}): 1.0}, baseline=BASELINE_VALUE)
    q3_shapley = exact_shapley_values(q3_game, num_players=4)
    q3_values = dict(zip("ABCD", q3_shapley.tolist(), strict=True))
    q4_errors = [
        (
            permutation_shapley_values(
                organism_values, num_players=4, orderings=utils.sample_orderings(4, 6, seed=seed)
            )
            - exact_values
        ).abs().max().item()
        for seed in range(10)
    ]
    q4_value = float(np.median(q4_errors))
    q5_value = interaction_scale_sweep(t.tensor([-1.0]))["leave_one_out_overcount"][0].item()
    print(f"Q1: leave-one-out surplus without the triple = {q1_value:.3f}")
    print(f"Q2: memory's Shapley value at scale 2 = {q2_value:.3f}")
    print("Q3: Shapley values with the memory-readout dividend:", {n: round(v, 3) for n, v in zip(PLAYER_NAMES, q3_shapley.tolist())})
    print(f"Q4: largest error of 6 sampled orderings, seeds 0-9: {[round(e, 3) for e in q4_errors]}; median {q4_value:.3f}")
    print(f"Q5: leave-one-out surplus at scale -1 = {q5_value:.3f}")
    print(f"key runs took {time.perf_counter() - started:.1f} s")
    utils.plot_quiz_runs(
        q1={"scale 1, all four interactions": 4.5, "without the triple": q1_value},
        q2={"scale 1": 0.6, "scale 2": q2_value},
        q3=dict(zip(PLAYER_NAMES, q3_shapley.tolist(), strict=True)),
        q4={"all 24 orderings": 0.0, "seed 0": q4_errors[0], "median of 10 seeds": q4_value},
        q5={"scale 1": 4.5, "scale 0 (baseline)": 0.0, "scale -1": q5_value},
        path=assets_dir / "quiz_runs.png",
    )
    plt.show()
    # The written key must match what these runs produced.
    EDGES = {
        "Q1": [2.0, 2.75, 3.5, 4.5],
        "Q2": [0.6, 1.0, 1.2, 1.6],
        "Q4": [0.2, 0.4, 0.7, 1.0],
        "Q5": [-6.0, -3.0, 0.0, 3.0],
    }
    measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    ranking = Ranking.from_values(q3_values, eps=0.02)
    assert quiz.questions["Q3"].grade(ranking.key_text)[0] == quiz.questions["Q3"].out_of, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {ranking.key_text}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%
