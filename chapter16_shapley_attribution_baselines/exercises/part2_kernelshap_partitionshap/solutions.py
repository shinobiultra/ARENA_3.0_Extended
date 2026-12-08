# %%


MAIN = __name__ == "__main__"

# %%

import itertools
import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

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
from chapter16_shapley_attribution_baselines.exercises.part2_kernelshap_partitionshap import tests, utils

assets_dir = root_dir / chapter / "exercises" / "part2_kernelshap_partitionshap" / "media"
Coalition = frozenset[int]
if MAIN:
    t.set_num_threads(4)
    t.set_grad_enabled(False)
    utils.set_plot_style()


@dataclass(frozen=True)
class KernelSHAPApproximationReport:
    shapley_values: t.Tensor
    exact_values: t.Tensor
    max_abs_error: float
    approximates_exact: bool


@dataclass(frozen=True)
class PartitionSHAPReport:
    group_values: t.Tensor
    player_values: t.Tensor
    exact_values: t.Tensor
    max_abs_error: float
    recovers_exact: bool

# %%

PLAYER_NAMES = utils.PLAYER_NAMES  # ("embed", "attend", "mlp", "router", "memory", "readout")
GAME_DIVIDENDS = {
    frozenset({0}): 0.6,
    frozenset({1}): -0.2,
    frozenset({2}): 0.5,
    frozenset({3}): 0.1,
    frozenset({4}): 0.4,
    frozenset({5}): -0.1,
    frozenset({0, 1, 2}): 1.8,
    frozenset({3, 4, 5}): -0.9,
}


def all_coalitions(num_players: int) -> tuple[Coalition, ...]:
    """Every subset of range(num_players) as a frozenset, ordered by size."""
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
    if set(normalized) != set(all_coalitions(num_players)):
        raise ValueError("the coalition table must hold exactly every coalition of the players")
    return {coalition: normalized[coalition] for coalition in all_coalitions(num_players)}


def coalition_values_from_function(num_players: int, value_fn: Callable[[Coalition], float]) -> dict[Coalition, float]:
    """The table {coalition: value_fn(coalition)} over every coalition."""
    return {coalition: float(value_fn(coalition)) for coalition in all_coalitions(num_players)}


def game_from_dividends(
    num_players: int,
    dividends: Mapping[Coalition | tuple[int, ...], float],
    baseline: float = 0.0,
) -> dict[Coalition, float]:
    """The coalition table: baseline plus every dividend whose players are all in the coalition."""
    terms = {frozenset(term): float(value) for term, value in dividends.items()}
    return coalition_values_from_function(
        num_players,
        lambda coalition: baseline + sum(value for term, value in terms.items() if term <= coalition),
    )


def shapley_from_dividends(num_players: int, dividends: Mapping[Coalition | tuple[int, ...], float]) -> t.Tensor:
    """The analytic Shapley values: each dividend split equally among its players. Shape (num_players,)."""
    result = t.zeros(num_players, dtype=t.float64)
    for term, value in dividends.items():
        for player in term:
            result[player] += float(value) / len(term)
    return result


def exact_shapley_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
) -> t.Tensor:
    """Exact Shapley values: each player's marginal contribution, weighted over every context it can arrive in."""
    values = normalize_coalition_values(coalition_values, num_players=num_players)
    result = t.zeros(num_players, dtype=t.float64)
    for coalition in all_coalitions(num_players):
        size = len(coalition)
        if size == num_players:
            continue
        weight = math.factorial(size) * math.factorial(num_players - size - 1) / math.factorial(num_players)
        for player in set(range(num_players)) - coalition:
            result[player] += weight * (values[coalition | {player}] - values[coalition])
    return result

# %%

if MAIN:
    game_values = game_from_dividends(6, GAME_DIVIDENDS)
    exact_oracle = shapley_from_dividends(6, GAME_DIVIDENDS)
    exact_values = exact_shapley_values(game_values, num_players=6)
    full_coalition = frozenset(range(6))
    assert (exact_values - exact_oracle).abs().max() < 1e-12
    print(f"{len(game_values)} coalitions; the full coalition is worth {game_values[full_coalition]:.1f}")
    print("Exact Shapley =", [round(value, 3) for value in exact_values.tolist()])

# %%

def kernelshap_kernel_weight(coalition_size: int, num_players: int) -> float:
    """The Shapley kernel pi(S) for a coalition of `coalition_size` players. Raise ValueError unless 0 < size < n."""
    if not 0 < coalition_size < num_players:
        raise ValueError("Need 0 < coalition_size < num_players.")
    return (num_players - 1) / (math.comb(num_players, coalition_size) * coalition_size * (num_players - coalition_size))


def kernelshap_regression_rows(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
    coalitions: Sequence[Coalition] | None = None,
) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """(X, y, w): the 0/1 masks, the targets v(S) - v(empty) and the kernel weights, one row per coalition."""
    values = normalize_coalition_values(coalition_values, num_players=num_players)
    if coalitions is None:
        rows = tuple(c for c in all_coalitions(num_players) if 0 < len(c) < num_players)
    else:
        rows = tuple(frozenset(c) for c in coalitions)
    if not rows or any(len(c) in (0, num_players) for c in rows):
        raise ValueError("Regression rows must be non-empty interior coalitions.")
    X = t.tensor([[float(player in c) for player in range(num_players)] for c in rows], dtype=t.float64)
    y = t.tensor([values[c] - values[frozenset()] for c in rows], dtype=t.float64)
    w = t.tensor([kernelshap_kernel_weight(len(c), num_players) for c in rows], dtype=t.float64)
    return X, y, w


if MAIN:
    tests.test_kernelshap_kernel_weight(kernelshap_kernel_weight)
    tests.test_kernelshap_regression_rows(kernelshap_regression_rows)

# %%

if MAIN:
    full_X, full_y, full_weights = kernelshap_regression_rows(game_values, num_players=6)
    print(f"Regression rows: X {tuple(full_X.shape)}, y {tuple(full_y.shape)}, w {tuple(full_weights.shape)}")
    for size in range(1, 6):
        weight = kernelshap_kernel_weight(size, 6)
        print(f"  size {size}: weight {weight:.4f} per coalition, {math.comb(6, size):>2} coalitions, {weight * math.comb(6, size):.3f} in total")
    print(f"Singleton weight / size-3 weight = {kernelshap_kernel_weight(1, 6) / kernelshap_kernel_weight(3, 6):.1f}")

# %%

def constrained_weighted_least_squares(X: t.Tensor, y: t.Tensor, weights: t.Tensor, total: float) -> t.Tensor:
    """argmin sum_r w_r (y_r - X_r . phi)^2 subject to sum(phi) = total (minimum-norm if not unique). Shape (n,)."""
    n = X.shape[1]
    kkt = t.zeros((n + 1, n + 1), dtype=t.float64)
    kkt[:n, :n] = X.T @ (weights[:, None] * X)
    kkt[:n, n] = 1.0
    kkt[n, :n] = 1.0
    rhs = t.cat([X.T @ (weights * y), t.tensor([float(total)], dtype=t.float64)])
    return t.linalg.lstsq(kkt, rhs, driver="gelsd").solution[:n]


def kernelshap_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
    coalitions: Sequence[Coalition] | None = None,
) -> t.Tensor:
    """KernelSHAP credits from the chosen coalitions (default: all interior ones). Shape (num_players,)."""
    values = normalize_coalition_values(coalition_values, num_players=num_players)
    X, y, w = kernelshap_regression_rows(values, num_players=num_players, coalitions=coalitions)
    total = values[frozenset(range(num_players))] - values[frozenset()]
    return constrained_weighted_least_squares(X, y, w, total)


def kernelshap_approximation_report(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    num_players: int,
    tolerance: float = 1e-9,
) -> KernelSHAPApproximationReport:
    """Full-table KernelSHAP next to exact Shapley, with the largest player error."""
    estimate = kernelshap_values(coalition_values, num_players=num_players)
    exact = exact_shapley_values(coalition_values, num_players=num_players)
    error = float((estimate - exact).abs().max().item())
    return KernelSHAPApproximationReport(
        shapley_values=estimate, exact_values=exact, max_abs_error=error, approximates_exact=error <= tolerance
    )


if MAIN:
    tests.test_constrained_weighted_least_squares(constrained_weighted_least_squares)
    tests.test_kernelshap_values(kernelshap_values)
    tests.test_kernelshap_approximation_report(kernelshap_approximation_report)

# %%

if MAIN:
    full_kernel = kernelshap_values(game_values, num_players=6)
    full_kernel_error = (full_kernel - exact_oracle).abs().max().item()
    efficiency_error = abs(full_kernel.sum().item() - game_values[full_coalition])
    total_change = game_values[full_coalition] - game_values[frozenset()]
    uniform_fit = constrained_weighted_least_squares(full_X, full_y, t.ones_like(full_weights), total_change)
    uniform_error = (uniform_fit - exact_oracle).abs().max().item()
    print("Full-table KernelSHAP =", [round(value, 3) for value in full_kernel.tolist()])
    print(f"Largest difference from exact Shapley: {full_kernel_error:.2e}; efficiency error: {efficiency_error:.2e}")
    print("Same fit with uniform weights =", [round(value, 3) for value in uniform_fit.tolist()])
    print(f"Largest difference from exact Shapley with uniform weights: {uniform_error:.3f}")
    print(f"Uniform-weight credits still add up to {uniform_fit.sum().item():.3f}")

# %%

def sample_interior_coalitions(
    num_players: int,
    *,
    budget: int,
    seed: int,
    strategy: Literal["paired_kernel", "uniform"],
) -> tuple[Coalition, ...]:
    """`budget` distinct interior coalitions: complement pairs drawn by kernel weight, or uniformly at random."""
    interior = [c for c in all_coalitions(num_players) if 0 < len(c) < num_players]
    if budget <= 0:
        raise ValueError("budget must be positive.")
    if budget >= len(interior):
        return tuple(interior)
    generator = t.Generator().manual_seed(seed)
    if strategy == "uniform":
        return tuple(interior[i] for i in t.randperm(len(interior), generator=generator)[:budget].tolist())
    if strategy != "paired_kernel":
        raise ValueError("strategy must be 'paired_kernel' or 'uniform'.")
    if budget % 2:
        raise ValueError("paired_kernel needs an even budget: pairs come two at a time.")
    full = frozenset(range(num_players))
    seen: set[Coalition] = set()
    pairs = []
    for coalition in interior:
        if coalition not in seen:
            pairs.append((coalition, full - coalition))
            seen.update(pairs[-1])
    pair_weights = t.tensor([kernelshap_kernel_weight(len(pair[0]), num_players) for pair in pairs], dtype=t.float64)
    chosen = t.multinomial(pair_weights, budget // 2, replacement=False, generator=generator)
    return tuple(coalition for index in chosen.tolist() for coalition in pairs[index])


if MAIN:
    tests.test_sample_interior_coalitions(sample_interior_coalitions)

# %%

def sampled_kernelshap_errors(
    values: Mapping[Coalition, float],
    oracle: t.Tensor,
    *,
    budget: int,
    strategy: Literal["paired_kernel", "uniform"],
    seeds: range,
) -> t.Tensor:
    """For each seed: the largest player error of KernelSHAP fitted to that seed's sample."""
    errors = []
    for seed in seeds:
        sample = sample_interior_coalitions(6, budget=budget, seed=seed, strategy=strategy)
        estimate = kernelshap_values(values, num_players=6, coalitions=sample)
        errors.append((estimate - oracle).abs().max().item())
    return t.tensor(errors, dtype=t.float64)


def shuffled_value_errors(values: Mapping[Coalition, float], oracle: t.Tensor, *, seeds: range) -> t.Tensor:
    """For each seed: the largest player error of the full-table fit after shuffling the interior values."""
    interior = [c for c in all_coalitions(6) if 0 < len(c) < 6]
    interior_values = t.tensor([values[c] for c in interior], dtype=t.float64)
    errors = []
    for seed in seeds:
        permutation = t.randperm(len(interior), generator=t.Generator().manual_seed(100 + seed))
        shuffled = dict(values)
        shuffled.update(zip(interior, interior_values[permutation].tolist(), strict=True))
        errors.append((kernelshap_values(shuffled, num_players=6) - oracle).abs().max().item())
    return t.tensor(errors, dtype=t.float64)

# %%

if MAIN:
    budgets = [12, 16, 24, 32, 62]
    seeds = range(50)
    paired_errors = t.stack(
        [sampled_kernelshap_errors(game_values, exact_oracle, budget=b, strategy="paired_kernel", seeds=seeds) for b in budgets]
    )
    uniform_errors = t.stack(
        [sampled_kernelshap_errors(game_values, exact_oracle, budget=b, strategy="uniform", seeds=seeds) for b in budgets]
    )
    shuffled_errors = shuffled_value_errors(game_values, exact_oracle, seeds=seeds)
    print("budget   paired (mean ± std)    uniform (mean ± std)")
    for i, budget in enumerate(budgets):
        print(
            f"{budget:>6}   {paired_errors[i].mean():.3f} ± {paired_errors[i].std():.3f}        "
            f"{uniform_errors[i].mean():.3f} ± {uniform_errors[i].std():.3f}"
        )
    print(f"Shuffled-value control (all 62 rows, 50 seeds): {shuffled_errors.mean():.3f} ± {shuffled_errors.std():.3f}")

# %%

def validate_partition(groups: tuple[tuple[int, ...], ...], num_players: int) -> None:
    """Raise ValueError unless the groups are non-empty and cover each player 0..num_players-1 exactly once."""
    players = [player for group in groups for player in group]
    if not groups or any(not group for group in groups) or sorted(players) != list(range(num_players)):
        raise ValueError("partition players must cover each player exactly once")


def grouped_coalition_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    groups: tuple[tuple[int, ...], ...],
) -> dict[Coalition, float]:
    """The game over groups: a coalition of group indices is worth the value of all their players together."""
    num_players = sum(len(group) for group in groups)
    validate_partition(groups, num_players)
    values = normalize_coalition_values(coalition_values, num_players=num_players)
    return coalition_values_from_function(
        len(groups),
        lambda chosen: values[frozenset(player for index in chosen for player in groups[index])],
    )


if MAIN:
    tests.test_validate_partition(validate_partition)
    tests.test_grouped_coalition_values(grouped_coalition_values)

# %%

def shapley_weight(size: int, num_items: int) -> float:
    """The Shapley weight k!(m-k-1)!/m! of one predecessor set of `size` among `num_items`."""
    return math.factorial(size) * math.factorial(num_items - size - 1) / math.factorial(num_items)


def partition_shap_values(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    groups: tuple[tuple[int, ...], ...],
) -> t.Tensor:
    """Exact Owen values: orderings where each group arrives as one block. Shape (num_players,)."""
    num_players = sum(len(group) for group in groups)
    validate_partition(groups, num_players)
    values = normalize_coalition_values(coalition_values, num_players=num_players)
    result = t.zeros(num_players, dtype=t.float64)
    for group_index, group in enumerate(groups):
        other_groups = [i for i in range(len(groups)) if i != group_index]
        for player in group:
            teammates = [p for p in group if p != player]
            for num_before in range(len(other_groups) + 1):
                for before_groups in itertools.combinations(other_groups, num_before):
                    outside = frozenset(p for i in before_groups for p in groups[i])
                    for num_mates in range(len(teammates) + 1):
                        for mates in itertools.combinations(teammates, num_mates):
                            before = outside | frozenset(mates)
                            weight = shapley_weight(num_before, len(groups)) * shapley_weight(num_mates, len(group))
                            result[player] += weight * (values[before | {player}] - values[before])
    return result


def partition_shap_report(
    coalition_values: Mapping[Coalition | tuple[int, ...], float],
    *,
    groups: tuple[tuple[int, ...], ...],
    tolerance: float = 1e-9,
) -> PartitionSHAPReport:
    """Owen values, group-level Shapley values, ordinary Shapley values and the largest Owen-vs-Shapley difference."""
    num_players = sum(len(group) for group in groups)
    player_values = partition_shap_values(coalition_values, groups=groups)
    group_values = exact_shapley_values(
        grouped_coalition_values(coalition_values, groups=groups), num_players=len(groups)
    )
    exact = exact_shapley_values(coalition_values, num_players=num_players)
    error = float((player_values - exact).abs().max().item())
    return PartitionSHAPReport(
        group_values=group_values,
        player_values=player_values,
        exact_values=exact,
        max_abs_error=error,
        recovers_exact=error <= tolerance,
    )


if MAIN:
    tests.test_partition_shap_values(partition_shap_values)
    tests.test_partition_shap_report(partition_shap_report)

# %%

def random_balanced_partition(num_players: int, num_groups: int, seed: int) -> tuple[tuple[int, ...], ...]:
    """A seeded random partition into `num_groups` groups of equal size, each group sorted."""
    if num_players % num_groups:
        raise ValueError("num_groups must divide num_players for balanced groups.")
    ordering = t.randperm(num_players, generator=t.Generator().manual_seed(seed)).tolist()
    size = num_players // num_groups
    return tuple(tuple(sorted(ordering[i * size : (i + 1) * size])) for i in range(num_groups))


if MAIN:
    tests.test_random_balanced_partition(random_balanced_partition)

# %%

if MAIN:
    aligned_groups = ((0, 1, 2), (3, 4, 5))
    misaligned_groups = ((0, 3, 4), (1, 2, 5))
    aligned_values = partition_shap_values(game_values, groups=aligned_groups)
    misaligned_values = partition_shap_values(game_values, groups=misaligned_groups)
    singleton_values = partition_shap_values(game_values, groups=tuple((i,) for i in range(6)))
    aligned_error = (aligned_values - exact_oracle).abs().max().item()
    misaligned_error = (misaligned_values - exact_oracle).abs().max().item()
    random_errors = [
        (partition_shap_values(game_values, groups=random_balanced_partition(6, 2, seed)) - exact_oracle).abs().max().item()
        for seed in range(100)
    ]
    nonexact_random = sum(error > 1e-9 for error in random_errors)
    print(f"Aligned groups: largest error {aligned_error:.3f}")
    print(f"Misaligned groups: largest error {misaligned_error:.3f}")
    print("Misaligned credits =", [round(value, 3) for value in misaligned_values.tolist()])
    print(f"Misaligned credits add up to {misaligned_values.sum().item():.3f} (the total change is {total_change:.3f})")
    print(f"Singleton groups: largest error {(singleton_values - exact_oracle).abs().max().item():.1e}")
    print(f"{nonexact_random} / 100 random balanced groupings differ from exact Shapley")
    print("Distinct error values among the 100:", sorted({round(error, 3) for error in random_errors}))

# %%

if MAIN:
    assert full_kernel_error < 1e-12 and aligned_error < 1e-12
    assert paired_errors[2].mean() < uniform_errors[2].mean() < shuffled_errors.mean()
    utils.plot_signature(
        budgets,
        paired_errors,
        uniform_errors,
        shuffled_errors.mean().item(),
        full_kernel_error,
        exact_oracle,
        aligned_values,
        misaligned_values,
        random_errors,
        aligned_error,
        misaligned_error,
        path=assets_dir / "kernelshap_partition_signature.png",
    )
    plt.show()
    print(
        f"At budget 24: paired {paired_errors[2].mean():.3f}, uniform {uniform_errors[2].mean():.3f}; "
        f"shuffled-value control {shuffled_errors.mean():.3f}"
    )
    print(f"Aligned {aligned_error:.3f}, misaligned {misaligned_error:.3f}; {nonexact_random}/100 random groupings are wrong")

# %%

def compare_methods(
    *, dividends: Mapping[Coalition, float], budget: int, seed: int, groups: tuple[tuple[int, ...], ...]
) -> dict:
    """Fit both samplers, the full table and three groupings to one dividend game, next to its oracle."""
    values = game_from_dividends(6, dividends)
    oracle = shapley_from_dividends(6, dividends)
    samples = {s: sample_interior_coalitions(6, budget=budget, seed=seed, strategy=s) for s in ("paired_kernel", "uniform")}
    estimates = {
        "Full table": kernelshap_values(values, num_players=6),
        "Paired sample": kernelshap_values(values, num_players=6, coalitions=samples["paired_kernel"]),
        "Uniform sample": kernelshap_values(values, num_players=6, coalitions=samples["uniform"]),
        "Your groups": partition_shap_values(values, groups=groups),
        "Aligned groups": partition_shap_values(values, groups=((0, 1, 2), (3, 4, 5))),
        "Singleton groups": partition_shap_values(values, groups=tuple((i,) for i in range(6))),
    }
    errors = {name: float((estimate - oracle).abs().max()) for name, estimate in estimates.items()}
    return {"values": values, "oracle": oracle, "samples": samples, "estimates": estimates, "errors": errors}


def check_comparison(result: dict, budget: int) -> None:
    """Independent checks: the oracle against an average over all 720 orderings, efficiency, and complete pairs."""
    credit = t.zeros(6, dtype=t.float64)
    for ordering in itertools.permutations(range(6)):
        before = frozenset()
        for player in ordering:
            credit[player] += result["values"][before | {player}] - result["values"][before]
            before = before | {player}
    t.testing.assert_close(result["oracle"], credit / math.factorial(6), atol=1e-12, rtol=0)
    t.testing.assert_close(result["estimates"]["Full table"], result["oracle"], atol=1e-9, rtol=0)
    total = result["values"][frozenset(range(6))] - result["values"][frozenset()]
    assert all(abs(float(estimate.sum()) - total) < 1e-9 for estimate in result["estimates"].values())
    paired = result["samples"]["paired_kernel"]
    assert len(paired) == len(set(paired)) == min(budget, 62)
    assert all((frozenset(range(6)) - coalition) in paired for coalition in paired)

# %%

if MAIN:
    PLAY_BUDGET = 24
    PLAY_SEED = 4
    PLAY_GROUPS = ((0, 3, 4), (1, 2, 5))
    play = compare_methods(dividends=GAME_DIVIDENDS, budget=PLAY_BUDGET, seed=PLAY_SEED, groups=PLAY_GROUPS)
    check_comparison(play, PLAY_BUDGET)
    utils.plot_play(
        play["oracle"],
        play["estimates"],
        play["errors"],
        highlight="Paired sample",
        title=f"One game: budget {PLAY_BUDGET}, seed {PLAY_SEED}, groups {PLAY_GROUPS}",
        path=assets_dir / "kernelshap_play.png",
    )
    plt.show()
    print("Largest player error:", {name: round(error, 3) for name, error in play["errors"].items()})

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # e.g. "C < B = A", from lowest to highest
    "Q3": "",
    "Q4": "",
    "Q5": "",  # "yes" or "no"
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
    "Q1": Interval("b", points=2),
    "Q2": Ranking("A < B < C"),
    "Q3": Interval("a", points=3),
    "Q4": Interval("d", points=3),
    "Q5": Word("no", points=2, choices=("yes", "no")),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    started = time.perf_counter()
    q1_errors = sampled_kernelshap_errors(game_values, exact_oracle, budget=48, strategy="paired_kernel", seeds=range(50))
    q1_value = q1_errors.mean().item()
    q2_values = {
        "A": sampled_kernelshap_errors(game_values, exact_oracle, budget=12, strategy="paired_kernel", seeds=range(50)).mean().item(),
        "B": sampled_kernelshap_errors(game_values, exact_oracle, budget=12, strategy="uniform", seeds=range(50)).mean().item(),
        "C": shuffled_errors.mean().item(),
    }
    q3_dividends = GAME_DIVIDENDS | {frozenset({0, 3}): 1.0}
    q3_value = partition_shap_report(game_from_dividends(6, q3_dividends), groups=aligned_groups).max_abs_error
    q4_errors = [
        (partition_shap_values(game_values, groups=random_balanced_partition(6, 3, seed)) - exact_oracle).abs().max().item()
        for seed in range(100)
    ]
    q4_value = sum(error < 1e-9 for error in q4_errors) / 100
    distinct = {frozenset(random_balanced_partition(6, 3, seed)) for seed in range(2_000)}
    q4_all = [
        (partition_shap_values(game_values, groups=tuple(sorted(groups))) - exact_oracle).abs().max().item() < 1e-9
        for groups in distinct
    ]
    q3_triple = partition_shap_report(
        game_from_dividends(6, GAME_DIVIDENDS | {frozenset({0, 1, 3}): 1.0}), groups=aligned_groups
    ).max_abs_error
    sqrt_w = full_weights.sqrt()
    q5_fit = t.linalg.lstsq(sqrt_w[:, None] * full_X, sqrt_w * full_y, driver="gelsd").solution
    q5_value = (q5_fit - exact_oracle).abs().max().item()
    q5_word = "yes" if q5_value < 1e-9 else "no"
    print(f"Q1: paired sampling at budget 48, mean largest error = {q1_value:.4f} (std {q1_errors.std():.4f})")
    print("Q2: budget 12:", {name: round(value, 3) for name, value in q2_values.items()})
    print(f"Q3: aligned groups with the extra embed-readout pair: largest error = {q3_value:.1e}")
    print(f"Q3: with an extra (embed, attend, readout) triple instead: largest error = {q3_triple:.3f}")
    print(
        f"Q4: {q4_value:.0%} of 100 random 2/2/2 groupings are exact; "
        f"{sum(q4_all)} of all {len(q4_all)} distinct groupings"
    )
    print(
        f"Q5: unconstrained fit = {[round(v, 3) for v in q5_fit.tolist()]}; largest error {q5_value:.3f}; "
        f"credits add up to {q5_fit.sum().item():.3f} instead of {total_change:.3f}"
    )
    print(f"key runs took {time.perf_counter() - started:.1f} s")
    utils.plot_quiz_runs(
        q1={"paired, budget 24": paired_errors[2].mean().item(), "paired, budget 48": q1_value, "full table": full_kernel_error},
        q2={"A paired": q2_values["A"], "B uniform": q2_values["B"], "C shuffled control": q2_values["C"]},
        q3={"aligned, original": aligned_error, "aligned, + pair": q3_value, "misaligned, original": misaligned_error},
        q4={"2 groups of 3": 1 - nonexact_random / 100, "3 groups of 2": q4_value},
        q5={"with constraint": full_kernel_error, "no constraint": q5_value},
        path=assets_dir / "quiz_runs.png",
    )
    plt.show()
    # The written key must match what these runs produced.
    EDGES = {
        "Q1": [0.05, 0.10, 0.15, 0.25],
        "Q3": [0.01, 0.10, 0.20, 0.30],
        "Q4": [0.10, 0.25, 0.35, 0.55],
    }
    measured = {"Q1": q1_value, "Q3": q3_value, "Q4": q4_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    ranking = Ranking.from_values(q2_values, eps=0.02)
    assert quiz.questions["Q2"].grade(ranking.key_text)[0] == quiz.questions["Q2"].out_of, f"Q2: the key says {quiz.questions['Q2'].key_text}, the runs say {ranking.key_text}"
    assert quiz.questions["Q5"].key == q5_word, f"Q5: the key says {quiz.questions['Q5'].key}, the runs say {q5_word}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%
