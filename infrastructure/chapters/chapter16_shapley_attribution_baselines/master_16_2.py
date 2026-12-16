# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Fit Shapley with weighted least squares", "icon": "1-circle-fill", "subtitle": "(25%)"},
    {"title": "Sample coalitions under a budget", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Group the players: Owen values", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(12%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(8%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [16.2] KernelSHAP and PartitionSHAP
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-13-2.png" width="350">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# Introduction
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A toy model has six components: *embed*, *attend*, *mlp*, *router*, *memory* and *readout*. Together they produce one score, and we planted every interaction between them, so we know exactly how much credit each component deserves.
Exact Shapley values (which you built in 16.1) give `[1.2, 0.4, 1.1, -0.2, 0.1, -0.4]`.
But exact Shapley needs the score of every one of the 2^n coalitions of components, and for a real model that is far too many. Two shortcuts are in everyday use. **KernelSHAP** fits the credits by weighted regression on a *sample* of coalitions.
**PartitionSHAP** lets you declare groups of players and only considers orderings in which each group arrives together.
Both return a tidy vector whose credits add up to the total, and both can be wrong in ways that total will never show.
Group the players badly, as (embed, router, memory) against (attend, mlp, readout), and one player's credit moves by 0.300 even though the credits still add up to 2.2.
Draw a random split into two groups of three, and 91 of 100 of them disagree with exact Shapley.
Which shortcut can you trust, and how would you find out?

This lesson builds both from scratch on a game whose answer we know, so that every error you see is an error you can measure.
The game has six players, 64 coalitions and eight planted dividends, two of them three-way interactions. It runs on a CPU in seconds and downloads nothing.
In this section you will:

- derive KernelSHAP as a weighted least-squares fit and recover exact Shapley from the full table;
- sample coalitions under a budget and compare paired and uniform sampling against a shuffled-value control;
- build Owen (partition) values and see a misaligned grouping give a confident wrong answer;
- predict how the errors change on games you haven't seen, in a held-out quiz.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [16.1] Exact Shapley on Ground-Truth Games.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This lesson uses the games, the Shapley oracle and exact Shapley values you built in the [16.1 notebook](../part1_exact_shapley/16.1_Exact_Shapley_on_Ground-Truth_Games_exercises.ipynb), provided here ready to use.
Part 1 fits a line by weighted least squares. If that needs a refresher, [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds least squares from scratch.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Fit Shapley with weighted least squares

You'll treat every coalition as a data point, give each one the weight the Shapley kernel prescribes, and solve a constrained weighted regression whose answer, on the full table, is exactly Shapley.

> ##### Learning Objectives
>
> - Implement the Shapley kernel and the regression rows it weights
> - Solve the weighted least-squares fit with the efficiency constraint, and check it against exact Shapley
> - See what goes wrong with uniform weights

### 2️⃣ Sample coalitions under a budget

You'll fit the regression to only some of the coalitions, which is all a real model can afford, and compare two ways of choosing them against a control that should fail.

> ##### Learning Objectives
>
> - Implement uniform and complement-paired kernel sampling under a budget
> - Measure the error of sampled KernelSHAP over many seeds
> - Compare both samplers with a shuffled-value control

### 3️⃣ Group the players: Owen values

You'll compute credit when players arrive in declared groups, and measure what a grouping that cuts through an interaction does to it.

> ##### Learning Objectives
>
> - Validate a partition and collapse a game to its groups
> - Implement exact Owen values and check them against an ordering oracle
> - Compare an aligned grouping, a misaligned one and 100 random ones, then build the lesson's signature figure

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened.

> ##### Learning Objectives
>
> - Predict how sampling error and grouping error respond to a bigger budget, a new interaction and a different group size
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Hunt for a seed where the worse sampler wins, break a grouping that was exact, and read what this lesson doesn't show.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Everything in this lesson, quiz included, runs on a CPU in about 3 seconds and downloads nothing.
Treat the difficulty ratings and time estimates as relative: try each exercise yourself, use the hints when stuck, and read the solution when you would learn more by moving on.
'''


# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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
# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Fit Shapley with weighted least squares
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The game, and the tools from 16.1

The game is the one the opener described: six players, a direct dividend for each, and two three-way interaction dividends, one among (embed, attend, mlp) and one among (router, memory, readout). The empty coalition scores 0.
The next cell gives you what you wrote in 16.1, ready to use: the coalition table, the dividend game and its analytic oracle, and exact Shapley by weighted marginals. You won't write them again.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

game_values = game_from_dividends(6, GAME_DIVIDENDS)
exact_oracle = shapley_from_dividends(6, GAME_DIVIDENDS)
exact_values = exact_shapley_values(game_values, num_players=6)
full_coalition = frozenset(range(6))
assert (exact_values - exact_oracle).abs().max() < 1e-12
print(f"{len(game_values)} coalitions; the full coalition is worth {game_values[full_coalition]:.1f}")
print("Exact Shapley =", [round(value, 3) for value in exact_values.tolist()])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">64 coalitions; the full coalition is worth 2.2
Exact Shapley = [1.2, 0.4, 1.1, -0.2, 0.1, -0.4]</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Credit as a regression

Suppose you can't afford every coalition, only a few.
Treat each coalition $S$ as one data point: switching on the players in $S$ moves the score by $y_S = v(S) - v(\varnothing)$, and we look for one credit $\phi_i$ per player such that $\sum_{i\in S}\phi_i \approx y_S$.
That is a linear fit with a 0/1 mask $x_S$ as the features.
The fit shouldn't treat every coalition alike. A singleton $\{i\}$ pins down player $i$ on its own, and so does the coalition of everyone but $i$. A middling coalition blurs several players together. The **Shapley kernel** weights each coalition by how much it tells us about individual players:

$$\pi(S)=\frac{n-1}{\binom{n}{|S|}\,|S|\,(n-|S|)}.$$

The empty and the full coalition would get infinite weight, so we don't fit them. We *enforce* them: the target $y_S$ already subtracts $v(\varnothing)$, and the credits must add up, $\sum_i\phi_i = v(N)-v(\varnothing)$.
The remarkable fact (Lundberg and Lee, 2017) is that the solution of this constrained weighted fit over *all* coalitions is exactly the Shapley value.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Weighted least squares, in three numbers.** Three measurements of one quantity are 1, 3 and 2. Their plain mean is 2.
Give the first measurement weight 3 and the others weight 1, and minimise $3(1-\phi)^2+(3-\phi)^2+(2-\phi)^2$: the answer is $(3\cdot1+3+2)/5 = 1.6$. The heavily weighted point pulls the fit towards it.
With several unknowns the same idea gives $\phi=(X^\top W X)^{-1}X^\top W y$, where $W$ holds the weights. Here the "measurements" are coalitions, the unknowns are the players' credits, and the weights are the kernel.
The one new ingredient is the constraint that the credits add up, which we impose by adding a row and a column of ones to that system (a Lagrange multiplier).
Go deeper: [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds least squares from a projection picture.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build the regression rows

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `kernelshap_kernel_weight`, the kernel $\pi$ for a coalition of a given size, and `kernelshap_regression_rows`, which builds the three tensors of the fit: the 0/1 mask matrix `X` (one row per coalition), the target `y` ($v(S)-v(\varnothing)$) and the row weights `w`.
By default use every interior coalition (not empty, not full), in size order; `coalitions=` takes a chosen subset. Reject sizes 0 and $n$, and reject rows for the empty or full coalition.

<details><summary>Hint</summary>

`math.comb(n, k)` is the binomial coefficient. Each row of `X` is `[float(player in coalition) for player in range(n)]`. Subtract the empty coalition's value from every target, so that a game with a nonzero baseline fits the same.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_kernelshap_kernel_weight` passed!
All tests in `test_kernelshap_regression_rows` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def kernelshap_kernel_weight(coalition_size: int, num_players: int) -> float:
#     """The Shapley kernel pi(S) for a coalition of `coalition_size` players. Raise ValueError unless 0 < size < n."""
#     raise NotImplementedError()
#
#
# def kernelshap_regression_rows(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     num_players: int,
#     coalitions: Sequence[Coalition] | None = None,
# ) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
#     """(X, y, w): the 0/1 masks, the targets v(S) - v(empty) and the kernel weights, one row per coalition."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION


# HIDE
if MAIN:
    tests.test_kernelshap_kernel_weight(kernelshap_kernel_weight)
    tests.test_kernelshap_regression_rows(kernelshap_regression_rows)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** among six players, which coalition size gets the largest kernel weight, and roughly how many times heavier is a singleton than a coalition of three players: about 2, 6 or 40 times? Then run the cell.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

full_X, full_y, full_weights = kernelshap_regression_rows(game_values, num_players=6)
print(f"Regression rows: X {tuple(full_X.shape)}, y {tuple(full_y.shape)}, w {tuple(full_weights.shape)}")
for size in range(1, 6):
    weight = kernelshap_kernel_weight(size, 6)
    print(f"  size {size}: weight {weight:.4f} per coalition, {math.comb(6, size):>2} coalitions, {weight * math.comb(6, size):.3f} in total")
print(f"Singleton weight / size-3 weight = {kernelshap_kernel_weight(1, 6) / kernelshap_kernel_weight(3, 6):.1f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Regression rows: X (62, 6), y (62,), w (62,)
  size 1: weight 0.1667 per coalition,  6 coalitions, 1.000 in total
  size 2: weight 0.0417 per coalition, 15 coalitions, 0.625 in total
  size 3: weight 0.0278 per coalition, 20 coalitions, 0.556 in total
  size 4: weight 0.0417 per coalition, 15 coalitions, 0.625 in total
  size 5: weight 0.1667 per coalition,  6 coalitions, 1.000 in total
Singleton weight / size-3 weight = 6.0</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The weights are largest at the two ends of the size range. A singleton and a five-player coalition each weigh 0.1667, a size-3 coalition 0.0278, so a singleton is six times heavier.
The totals tell the same story: sizes 1 and 5 carry 1.0 each, sizes 2 and 4 carry 0.625 and size 3 carries 0.556, although size 3 has the most coalitions (20).
The extremes carry the most weight because they say the most about one player: the score with only the router, and the score with everyone but the router, nearly isolate the router.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - solve the constrained fit

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Now the regression itself. Implement `constrained_weighted_least_squares(X, y, weights, total)`, which finds the credits $\phi$ minimising $\sum_r w_r (y_r - x_r\cdot\phi)^2$ subject to $\sum_i\phi_i = $ `total`. Set up the system

$$\begin{pmatrix}X^\top W X & \mathbf 1\\ \mathbf 1^\top & 0\end{pmatrix}\begin{pmatrix}\phi\\ \lambda\end{pmatrix}=\begin{pmatrix}X^\top W y\\ \text{total}\end{pmatrix}$$

and solve it. With few sampled coalitions the system can have many solutions (the design is *rank deficient*), so return the one of smallest norm.
Then write `kernelshap_values`, which builds the rows and solves with `total = v(full) - v(empty)`, and `kernelshap_approximation_report`, which compares the full-table fit with exact Shapley.

<details><summary>Hint</summary>

`t.linalg.lstsq(A, b, driver="gelsd").solution` returns the minimum-norm solution even when `A` is singular, and `driver="gelsd"` runs on the CPU. The first `n` entries of the solution are $\phi$; the last is the multiplier $\lambda$, which you drop.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_constrained_weighted_least_squares` passed!
All tests in `test_kernelshap_values` passed!
All tests in `test_kernelshap_approximation_report` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def constrained_weighted_least_squares(X: t.Tensor, y: t.Tensor, weights: t.Tensor, total: float) -> t.Tensor:
#     """argmin sum_r w_r (y_r - X_r . phi)^2 subject to sum(phi) = total (minimum-norm if not unique). Shape (n,)."""
#     raise NotImplementedError()
#
#
# def kernelshap_values(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     num_players: int,
#     coalitions: Sequence[Coalition] | None = None,
# ) -> t.Tensor:
#     """KernelSHAP credits from the chosen coalitions (default: all interior ones). Shape (num_players,)."""
#     raise NotImplementedError()
#
#
# def kernelshap_approximation_report(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     num_players: int,
#     tolerance: float = 1e-9,
# ) -> KernelSHAPApproximationReport:
#     """Full-table KernelSHAP next to exact Shapley, with the largest player error."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION


# HIDE
if MAIN:
    tests.test_constrained_weighted_least_squares(constrained_weighted_least_squares)
    tests.test_kernelshap_values(kernelshap_values)
    tests.test_kernelshap_approximation_report(kernelshap_approximation_report)
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Full-table KernelSHAP = [1.2, 0.4, 1.1, -0.2, 0.1, -0.4]
Largest difference from exact Shapley: 2.00e-15; efficiency error: 1.78e-15
Same fit with uniform weights = [1.088, 0.288, 0.987, -0.087, 0.213, -0.287]
Largest difference from exact Shapley with uniform weights: 0.113
Uniform-weight credits still add up to 2.200</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The full-table fit gives `[1.2, 0.4, 1.1, -0.2, 0.1, -0.4]`, exact Shapley to 2e-15, and its credits add up to the total change of 2.2 to the same precision.
With uniform weights the fit is a different estimator.
Its credits still add up to exactly 2.200, but each is off by about 0.11: the three players of the first interaction (embed, attend, mlp) are 0.11 too low and the three of the second (router, memory, readout) 0.11 too high, which cancel in the total.
So "the credits add up" cannot tell a right fit from a wrong one: the largest error is 0.113 and the total is perfect.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

KernelSHAP treats each coalition as a data point: the mask is the feature, $v(S)-v(\varnothing)$ the target and the Shapley kernel the weight, with the total enforced as a constraint. Fitted to every one of the 62 interior coalitions it reproduces exact Shapley to rounding error.
Uniform weights solve a different regression: their credits still add up to the total, but they are not Shapley's, so the total alone never proves the fit right.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Sample coalitions under a budget
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What a budget buys

With six players the full table has 62 interior coalitions, which is nothing. With 30 players it has more than a billion, and each one costs a model call. So a real KernelSHAP run picks a **budget** of coalitions to evaluate and fits the regression to those alone.
Which coalitions? The plain answer is **uniform sampling**: every interior coalition is equally likely. The better answer uses what we just learned.
The kernel says a coalition's size decides its worth to the fit, so draw coalitions with probability proportional to the kernel. And draw them in **complement pairs**: whenever $S$ is chosen, so is $N\setminus S$.
A singleton always arrives with its "everyone but one" partner, the two rows that pin that player down.
`paired_kernel` below samples complement pairs without replacement, with probability proportional to the kernel; `uniform` samples coalitions without replacement. Both stop at a budget of distinct coalitions, and at the full budget of 62 both return the whole table.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - sample coalitions

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `sample_interior_coalitions(num_players, budget=, seed=, strategy=)` for the two strategies.
Use a seeded `t.Generator`. `uniform` takes the first `budget` entries of a random permutation of the interior coalitions.
`paired_kernel` lists the complement pairs once each, draws `budget // 2` of them with `t.multinomial` (without replacement, with the pairs' kernel weights as probabilities) and returns both members of each.
A `budget` of at least the number of interior coalitions returns them all, and an odd paired budget raises a `ValueError`.

<details><summary>Hint</summary>

Build the pairs by walking the interior coalitions and keeping a `seen` set: when you meet `S`, add the pair `(S, full - S)` and mark both as seen. A pair's weight is the kernel weight of either member (they are equal).

</details>

<details><summary>Expected output</summary>

`All tests in `test_sample_interior_coalitions` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def sample_interior_coalitions(
#     num_players: int,
#     *,
#     budget: int,
#     seed: int,
#     strategy: Literal["paired_kernel", "uniform"],
# ) -> tuple[Coalition, ...]:
#     """`budget` distinct interior coalitions: complement pairs drawn by kernel weight, or uniformly at random."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION


# HIDE
if MAIN:
    tests.test_sample_interior_coalitions(sample_interior_coalitions)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now two helpers, which are plumbing and so provided. `sampled_kernelshap_errors` fits KernelSHAP to one sample per seed and returns each fit's largest player error against the oracle.
`shuffled_value_errors` is the control: it keeps the empty and full values, shuffles the 62 interior values among the coalitions, and fits KernelSHAP to *all* of them.
The credits of that fit still add up to the total, because the constraint only looks at the endpoints. But the game they describe is nonsense, and the fit has no way to know.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** at a budget of 24 coalitions (a bit over a third of the table), the credits are of size 0.1 to 1.2. Averaged over 50 seeds, how large is the largest player error of uniform sampling: about 0.05, 0.5 or 1.0?
Will paired-kernel sampling be better or worse, and by roughly how much? Where does the shuffled-value control land?
Then run the sweep over five budgets.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">budget   paired (mean ± std)    uniform (mean ± std)
    12   0.575 ± 0.201        0.733 ± 0.247
    16   0.396 ± 0.175        0.645 ± 0.228
    24   0.242 ± 0.089        0.477 ± 0.152
    32   0.159 ± 0.046        0.389 ± 0.116
    62   0.000 ± 0.000        0.000 ± 0.000
Shuffled-value control (all 62 rows, 50 seeds): 0.994 ± 0.188</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Paired-kernel sampling has the smaller mean error at every partial budget: at 24 coalitions 0.242 against 0.477 for uniform (about half), at 32 coalitions 0.159 against 0.389. Both estimators are exact at the full 62.
The bands are one standard deviation across 50 seeds. At the smallest budget they overlap a lot (0.575 ± 0.201 against 0.733 ± 0.247), so a single seed can put uniform ahead there, as you'll hunt for in the Bonus.
The shuffled-value control averages 0.994, worse than either sampler even at a budget of 12 although it fits all 62 coalitions. It keeps the empty and full values, so its credits still add up to the total: it loses only the attribution.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

A budget of coalitions turns KernelSHAP into an estimate with an error, and the error depends on which coalitions you spend the budget on. Kernel-proportional complement pairs beat uniform sampling on average at every partial budget here, and both reach exact Shapley only at the full table.
The shuffled-value control shows that "the credits add up" is no evidence of a correct fit: it keeps the total and loses the attribution.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Group the players: Owen values
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Credit when the players arrive in teams

Shapley averages over every order in which the players could arrive. Now suppose they arrive in **teams**: we declare the groups (embed, attend, mlp) and (router, memory, readout), and only orderings in which each team arrives as one block count.
A team goes first or second with equal chance, and inside a team the order is random.
The average marginal contribution over those orderings is the **Owen value**. It is what `shap.PartitionExplainer` computes when you give it a hierarchy of groups, and it is much cheaper than Shapley when a few groups carry the structure.
When is it the same as Shapley? If every interaction lives *inside* one team, blocks of arrival change nothing for it. If an interaction is cut across teams, some orderings that Shapley would average over are forbidden, and the credit moves.
The Owen value of a perfectly sensible-looking grouping can therefore be a confident wrong answer, with the credits still adding up.

For a player $i$ in group $G$, average over which other groups $B$ arrived before $G$, and which teammates $C\subseteq G\setminus\{i\}$ arrived before $i$ inside $G$:

$$\phi_i=\sum_{B}\ w_{\text{groups}}(|B|)\sum_{C}\ w_{\text{team}}(|C|)\Big(v(B\cup C\cup\{i\})-v(B\cup C)\Big),$$

where $w(k)=\frac{k!\,(m-k-1)!}{m!}$ is the Shapley weight among $m$ groups, then among the $|G|$ members of $G$.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - validate a partition and collapse a game to its groups

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

A partition must cover every player exactly once. Implement `validate_partition(groups, num_players)`, which raises a `ValueError` for overlapping groups, missing players, empty groups and players outside the game.
Then implement `grouped_coalition_values(coalition_values, groups=)`, the game whose players are the *groups*: a coalition of groups is worth the original game's value for all the players in those groups. A group index is not a player index: expand the groups to players before you look anything up.

<details><summary>Hint</summary>

For the group coalition `{1}` with `groups=((0, 1), (2, 3))`, the players present are `{2, 3}`. Build each group coalition's player set as a union over its groups, then read the value table.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_validate_partition` passed!
All tests in `test_grouped_coalition_values` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def validate_partition(groups: tuple[tuple[int, ...], ...], num_players: int) -> None:
#     """Raise ValueError unless the groups are non-empty and cover each player 0..num_players-1 exactly once."""
#     raise NotImplementedError()
#
#
# def grouped_coalition_values(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     groups: tuple[tuple[int, ...], ...],
# ) -> dict[Coalition, float]:
#     """The game over groups: a coalition of group indices is worth the value of all their players together."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION


# HIDE
if MAIN:
    tests.test_validate_partition(validate_partition)
    tests.test_grouped_coalition_values(grouped_coalition_values)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement exact Owen values

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `partition_shap_values(coalition_values, groups=)`, the exact Owen value of every player for a declared partition, by the double average in the formula above.
Then implement `partition_shap_report`, which returns the Owen values next to the group-level Shapley values (Shapley of the collapsed game), the ordinary exact Shapley values, and the largest difference between Owen and ordinary Shapley.
Check yourself against what you know: with one player per group, Owen values *are* ordinary Shapley values.

<details><summary>Hint</summary>

Write a small helper for the Shapley weight $\frac{k!(m-k-1)!}{m!}$. For each player, loop over subsets `B` of the other *groups* (their members form the "outside" players) and over subsets `C` of the player's teammates; the predecessor coalition is `outside | C`. The two weights multiply.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_partition_shap_values` passed!
All tests in `test_partition_shap_report` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def partition_shap_values(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     groups: tuple[tuple[int, ...], ...],
# ) -> t.Tensor:
#     """Exact Owen values: orderings where each group arrives as one block. Shape (num_players,)."""
#     raise NotImplementedError()
#
#
# def partition_shap_report(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     groups: tuple[tuple[int, ...], ...],
#     tolerance: float = 1e-9,
# ) -> PartitionSHAPReport:
#     """Owen values, group-level Shapley values, ordinary Shapley values and the largest Owen-vs-Shapley difference."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION


# HIDE
if MAIN:
    tests.test_partition_shap_values(partition_shap_values)
    tests.test_partition_shap_report(partition_shap_report)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - draw random balanced partitions

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

A control for "does it matter how we group?" is to group at random.
Implement `random_balanced_partition(num_players, num_groups, seed)`: draw `t.randperm(num_players, generator=t.Generator().manual_seed(seed))`, cut it into `num_groups` equal consecutive chunks, and sort the players inside each chunk.
Raise a `ValueError` if the groups can't be equal.

<details><summary>Hint</summary>

The chunk size is `num_players // num_groups`. Return a tuple of tuples, so the groups can be used as `groups=`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_random_balanced_partition` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def random_balanced_partition(num_players: int, num_groups: int, seed: int) -> tuple[tuple[int, ...], ...]:
#     """A seeded random partition into `num_groups` groups of equal size, each group sorted."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def random_balanced_partition(num_players: int, num_groups: int, seed: int) -> tuple[tuple[int, ...], ...]:
    """A seeded random partition into `num_groups` groups of equal size, each group sorted."""
    if num_players % num_groups:
        raise ValueError("num_groups must divide num_players for balanced groups.")
    ordering = t.randperm(num_players, generator=t.Generator().manual_seed(seed)).tolist()
    size = num_players // num_groups
    return tuple(tuple(sorted(ordering[i * size : (i + 1) * size])) for i in range(num_groups))
# END SOLUTION


# HIDE
if MAIN:
    tests.test_random_balanced_partition(random_balanced_partition)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the two three-way interactions sit inside (embed, attend, mlp) and (router, memory, readout). Predict the largest player error of Owen values for this *aligned* grouping, and for the *misaligned* grouping (embed, router, memory) | (attend, mlp, readout).
Then for 100 random splits into two groups of three: will the 100 errors spread smoothly between the two extremes, or pile up at a few values?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Aligned groups: largest error 0.000
Misaligned groups: largest error 0.300
Misaligned credits = [1.5, 0.25, 0.95, -0.125, 0.175, -0.55]
Misaligned credits add up to 2.200 (the total change is 2.200)
Singleton groups: largest error 2.2e-16
91 / 100 random balanced groupings differ from exact Shapley
Distinct error values among the 100: [0.0, 0.3]</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The aligned grouping gives error 0.000: both three-way interactions sit inside a group, so no ordering that Shapley averages over is forbidden for them. The singleton grouping recovers Shapley too (2.2e-16), as it must, because every ordering is allowed.
The misaligned grouping is off by 0.300 (embed gets 1.5 instead of 1.2, readout -0.55 instead of -0.4), and its credits still add up to 2.200. Nothing in the total warns you.
Across 100 random splits into two groups of three, 91 are wrong. The errors don't spread out: they take only two values, 0.0 for the 9 groupings that happen to be the aligned one and 0.3 for the other 91.
In this game every way of cutting a three-way interaction into two and one does the same damage.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature result

Everything so far goes into one figure, drawn from your own implementations. Left:
KernelSHAP's largest player error against the budget for both samplers (bands show one standard deviation across 50 seeds), with the shuffled-value control as a dashed line on the same axes and the full table as a star.
Middle: the credit every player gets under exact Shapley, the aligned grouping and the misaligned one. Right: the 100 random groupings' errors, with the aligned and misaligned errors marked on the same axis.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/kernelshap_partition_signature.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">At budget 24: paired 0.242, uniform 0.477; shuffled-value control 0.994
Aligned 0.000, misaligned 0.300; 91/100 random groupings are wrong</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

**Left.** Paired-kernel sampling (teal) sits below uniform sampling (amber) at every partial budget: at 24 coalitions it is 0.242 against 0.477. Both fall to the red star, the full table, which is exact.
The grey dashed line, the shuffled-value control, sits at 0.994, above both samplers everywhere: using all 62 rows doesn't help when the values are wrong. The bands are wide, so one seed can mislead.
**Middle.** The aligned grouping's bars (teal) lie exactly on exact Shapley (red); the misaligned grouping's (amber) move every player's credit, embed the most (1.5 instead of 1.2), while the six credits still add up to 2.2.
**Right.** The 100 random groupings' errors sit in two bars: 9 at the aligned groupings' 0.000 (teal line) and 91 at the misaligned grouping's 0.300 (amber dashed line). A grouping is either harmless or costs the full 0.3.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - change the budget, the seed and the groups

Set a budget, a seed and a grouping, then run the cell. It fits both samplers at your budget, the full table, and the Owen values for your groups, the aligned groups and singleton groups, and plots every method's credit with its error against exact Shapley.
Try a budget of 12 against 48, a seed where uniform beats paired, and groups such as `((0, 1), (2, 3), (4, 5))`. The checks against an independent ordering oracle stay on, so a mistake in your changes fails loudly.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/kernelshap_play.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Largest player error: {'Full table': 0.0, 'Paired sample': 0.132, 'Uniform sample': 0.417, 'Your groups': 0.3, 'Aligned groups': 0.0, 'Singleton groups': 0.0}</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

With the default settings the paired sample's largest error is 0.132 and the uniform sample's 0.417; the misaligned groups are off by 0.300.
The full table, the aligned groups and the singleton groups have error 0 (to rounding), so their lines lie exactly on top of the exact Shapley line in the left panel and their bars have no height.
Change `PLAY_SEED` and the sampler errors move a lot while the grouping errors don't move at all: sampling error depends on the seed, a grouping's error is fixed by the game and the groups.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

Owen values average over the orderings in which each declared group arrives as a block. They equal Shapley when the groups keep every interaction together and move credit when a grouping cuts through one, while their total stays exact, so the total never reveals the error.
Next to the sampling error of Part 2, this is the second thing a SHAP-style estimate hides: KernelSHAP is wrong by chance and PartitionSHAP by construction.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 🎯 Held-out Quiz
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You've fitted KernelSHAP to full tables and to samples, and computed Owen values for aligned, misaligned and random groupings. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.
This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. You can run small experiments of your own, but try the question on paper first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one setting beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and a neighbouring interval earns half; a ranking earns one point for each pair of runs you order correctly; a one-word answer earns full points or nothing. There are 13 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson. In your runs, the largest player error averaged over 50 seeds was 0.242 for paired-kernel sampling and 0.477 for uniform sampling at a budget of 24, and 0.994 for the shuffled-value control.
The aligned grouping gave error 0.000, the misaligned one 0.300, and 91 of 100 random two-group splits were wrong.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. More budget &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 you swept the budget from 12 to 62 and measured paired-kernel sampling's largest player error, averaged over 50 seeds.
**This question changes.** A budget of 48, between the 32 and the full table you ran.

```diff
- sampled_kernelshap_errors(game_values, exact_oracle, budget=24, strategy="paired_kernel", seeds=range(50))
+ sampled_kernelshap_errors(game_values, exact_oracle, budget=48, strategy="paired_kernel", seeds=range(50))
```

**What is the mean largest player error?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.10 | 0.10 to 0.15 | 0.15 to 0.25 | above 0.25 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Three methods at a small budget &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At budgets 24 and 32 you saw paired-kernel and uniform sampling, with the shuffled-value control as a flat line. A budget of 12 is below the range you ran.
**This question changes.** The budget, to 12 of 62 coalitions.

```diff
- sampled_kernelshap_errors(game_values, exact_oracle, budget=24, strategy=strategy, seeds=range(50))
+ sampled_kernelshap_errors(game_values, exact_oracle, budget=12, strategy=strategy, seeds=range(50))
```

**Rank the three methods by mean largest player error, lowest to highest**, writing runs as e.g. `C < B = A`, with `=` for two within 0.02 of each other.
The runs are **A** paired-kernel sampling, **B** uniform sampling and **C** the shuffled-value control (which fits all 62 coalitions, so its budget never changes).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. A new pair interaction &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The aligned grouping (embed, attend, mlp) | (router, memory, readout) recovered exact Shapley, and the misaligned one was off by 0.300.
**This question changes.** One extra interaction: a dividend of +1.0 paid only when *embed* (player 0) and *readout* (player 3) are both present, which sit in different groups of the aligned grouping.

```diff
- partition_shap_values(game_from_dividends(6, GAME_DIVIDENDS), groups=aligned_groups)
+ partition_shap_values(game_from_dividends(6, GAME_DIVIDENDS | {frozenset({0, 3}): 1.0}), groups=aligned_groups)
```

**What is the aligned grouping's largest player error against exact Shapley for the new game?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.01 | 0.01 to 0.10 | 0.10 to 0.20 | 0.20 to 0.30 | above 0.30 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Groups of two &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** 91 of 100 random splits of the six players into two groups of three were wrong.
**This question changes.** Three groups of two instead of two groups of three (`random_balanced_partition(6, 3, seed)`), a group size you never ran.

```diff
- random_balanced_partition(6, 2, seed)
+ random_balanced_partition(6, 3, seed)
```

**Over seeds 0 to 99, what share of these random groupings recover exact Shapley (largest error below 1e-9)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 10% | 10% to 25% | 25% to 35% | 35% to 55% | above 55% |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Drop the constraint &nbsp;·&nbsp; Hard &nbsp;·&nbsp; one word &nbsp;·&nbsp; 2 points

**From the lesson.** Full-table KernelSHAP matched exact Shapley because it enforces $\sum_i\phi_i = v(N)-v(\varnothing)$ exactly, as the infinite weight on the empty and full coalitions demands.
**This question changes.** Remove those infinite-weight constraints and fit plain weighted least squares to the 62 interior rows with the same kernel weights, with no constraint on the sum.

```diff
- constrained_weighted_least_squares(full_X, full_y, full_weights, total_change)
+ phi = argmin of sum_r w_r * (y_r - X_r . phi)^2, with nothing about the sum of phi
```

**Does the full-table fit still equal exact Shapley:** *yes* or *no*?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

Fill in every answer before you open any Reveal below.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

quiz = Quiz({
    "Q1": Interval("b", points=2),
    "Q2": Ranking("A < B < C"),
    "Q3": Interval("a", points=3),
    "Q4": Interval("d", points=3),
    "Q5": Word("no", points=2, choices=("yes", "no")),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: more budget</summary>

The mean largest player error of paired-kernel sampling at budget 48 is **0.078** (standard deviation 0.022 across the 50 seeds), against 0.242 at 24 and 0.159 at 32, and exactly 0 at 62 (the key run below).

**Answer: b.**

**The mental model.** The sweep in Part 2 was a curve that falls to exactly zero at the full table: 0.575, 0.396, 0.242, 0.159 at budgets 12, 16, 24 and 32. At 48 only 14 of the 62 rows are missing, so the error is a few hundredths: it keeps falling, it doesn't level off.
If you chose c or d, you expected the curve to flatten before the end. If you chose a, you expected 48 of 62 rows to be as good as all of them.

</details>

<details>
<summary>Reveal - Q2: three methods at a small budget</summary>

At a budget of 12 the mean largest player errors are **paired 0.575, uniform 0.733 and the shuffled-value control 0.994** (the key run below).

**Answer: A < B < C.**

**The mental model.** Part 2's sweep put paired below uniform at every partial budget, and 12 is no exception: the gap of 0.16 is several times the seed-to-seed uncertainty of a 50-seed mean (about 0.03), even though the bands overlap.
The shuffled-value control fits all 62 coalitions, so its error doesn't depend on the budget, but the values it fits are scrambled, and it stays near 1.
If you ranked C lowest, you assumed that more coalitions always help: a fit is only as good as the values it is given. If you wrote A = B, you took the overlapping bands to mean no difference.

</details>

<details>
<summary>Reveal - Q3: a new pair interaction</summary>

With the extra embed-readout pair the aligned grouping's largest error is **2.2e-16**: still exact (the key run below).

**Answer: a.**

**The mental model.** The misaligned grouping failed because it cut three-way interactions *unevenly*, two players on one side and one on the other, and the lone player is then treated differently from the two.
A pair cut one-and-one is symmetric: in the orderings that count either group goes first with probability one half, so embed and readout each get half of the dividend, exactly as in Shapley.
If you chose c, d or e, you expected any interaction that crosses a group boundary to move credit. Try an uneven cut: an extra dividend on (embed, attend, readout) gives the aligned grouping an error of **0.167** (printed in the key run).

</details>

<details>
<summary>Reveal - Q4: groups of two</summary>

**44 of 100** random groupings into three groups of two recover exact Shapley, against 9 of 100 for two groups of three. Over all 15 distinct groupings, 6 are exact, which is 40% (the key run below).

**Answer: d.**

**The mental model.** A grouping is exact when it cuts no interaction unevenly. With groups of two, no group can hold a whole triple, so each triple is cut two-and-one (damaging) or one-one-one (symmetric, harmless).
Both triples must be cut one-one-one: each group takes one player from each triple, which can be done in 3! = 6 of the 15 ways.
If you chose a or b, you carried over the 91-of-100 failure from groups of three. If you chose e, you expected most groupings to be harmless.

</details>

<details>
<summary>Reveal - Q5: drop the constraint</summary>

The unconstrained fit gives `[1.114, 0.314, 1.014, -0.286, 0.014, -0.486]`: its largest error is **0.086**, and its credits add up to 1.683 instead of 2.200 (the key run below).

**Answer: no.**

**The mental model.** Shapley is the solution of the weighted fit *under* the constraint: the infinite weights on the empty and full coalitions are what make the credits add up.
Without them the fit only minimises the residuals on the interior coalitions, and it shrinks the credits, here by a factor of about 0.77, to match them better.
Part 1's uniform-weights control showed that the right total doesn't prove the right fit. This is the converse: the right weights without the total are wrong too.
If you chose yes, you took the kernel weights to be the whole story.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q3 and Q5 are cheap. Run Q3 with a triple instead of a pair, `frozenset({0, 1, 3})`, and compare the aligned grouping's error with the pair's.

```python
dividends = GAME_DIVIDENDS | {frozenset({0, 1, 3}): 1.0}
print(partition_shap_report(game_from_dividends(6, dividends), groups=aligned_groups).max_abs_error)
```

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which recomputes all the key runs and draws the figure below. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

One panel per question. **Q1:** paired sampling's mean largest error at budgets 24 and 48, and the full table (zero). **Q2:** the three methods at budget 12: paired 0.575, uniform 0.733 and the shuffled-value control 0.994.
**Q3:** the aligned grouping's error on the original game and with the extra embed-readout pair (both zero: no bar), with the misaligned grouping's 0.300 for scale. **Q4:** the share of random groupings that recover exact Shapley, for two groups of three (9%) and three groups of two (44%).
**Q5:** the full-table fit's largest error with the efficiency constraint (zero) and without it (0.086).

</details>

## What this quiz tested

- **Sampling error falls with budget, and kernel-proportional pairs beat uniform draws** (Q1, Q2): at small budgets all methods are noisy, but the shuffled-value control stays far worse than either.
- **A grouping only moves credit if it cuts an interaction unevenly** (Q3, Q4): a pair split one-and-one is symmetric and stays exact, while triples that split two-and-one are not.
- **The constraint is part of the answer** (Q5): without the efficiency constraint the weighted fit is a different, wrong estimator.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# ☆ Bonus
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Bonus: the seed where the worse sampler wins

At budget 24, paired-kernel sampling beats uniform on average, but not on every seed. Find a seed in `range(50)` where uniform sampling has the smaller error, and say why a single seed's picture of the two samplers would have misled you.
Then look at the random groupings that recovered exact Shapley in Part 3: which of them keep both three-way dividend sets in one group, and what do the others have in common?
For a harder one, add a dividend of 1.0 on `{0, 1, 3}`, which cuts across the aligned groups two-and-one. Predict which of the groupings that were exact before now move credit, then check with `partition_shap_report`.

## What this lesson doesn't show

- This is a six-player game with credits planted by us. Real components rarely come with a known answer, and a full table of 62 interior coalitions is exactly what a real model can't give you.
- Paired-kernel sampling is one transparent choice, not the best possible sampler: our comparison is of the whole recipe (kernel-proportional complement pairs and the weighted fit), and it doesn't isolate pairing from the kernel weighting.
- The groups were handed to us. In practice a hierarchy is learned or guessed, for example by clustering features, and a poor one is exactly the misaligned grouping of Part 3.
- An Owen value is the right answer to its own question (credit when teams arrive together) even when it differs from Shapley; "wrong" here means wrong *as an estimate of Shapley*.
- Nothing here masks tokens, draws background samples or conditions on features. For a real model, the value of a coalition is a modelling choice, and every method inherits that choice.

`shap.KernelExplainer` uses the same weighted-regression view with sampled masks, and `shap.PartitionExplainer` restricts coalitions with a hierarchy. Lesson 16.3 meets both kinds of explainer on trained models, and 16.6 runs exact Shapley on GPT-2.

## Reading links

- [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874): SHAP and the KernelSHAP regression.
- [SHAP KernelExplainer documentation](https://shap.readthedocs.io/en/latest/generated/shap.KernelExplainer.html)
- [SHAP PartitionExplainer documentation](https://shap.readthedocs.io/en/latest/generated/shap.PartitionExplainer.html)
- [Values of Games with A Priori Unions](https://doi.org/10.1007/BF01774766): Owen's original paper.
'''
