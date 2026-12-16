# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Define the game", "icon": "1-circle-fill", "subtitle": "(25%)"},
    {"title": "Average over contexts", "icon": "2-circle-fill", "subtitle": "(30%)"},
    {"title": "Conserve interaction credit", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(12%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(8%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [16.1] Exact Shapley on Ground-Truth Games
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-03.png" width="350">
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
A toy model has four components: an *input* encoder, a *memory*, a *router* and a *readout*. Together they produce one score, and we know exactly how much every component and every combination of components adds to it. So how much does the **memory** contribute?
Its own direct effect is -0.2. Take the full model and remove the memory, and the score drops by 1.9. But add the memory to other coalitions of components and its effect on the score is anywhere from -0.8 to 1.9, depending on who is already there.
Now credit every component with its leave-one-out score, as you would if you ablated one part at a time: the four credits add up to 8.6, for a game whose total change is 4.1. That is an overcount of exactly 4.5.
Which number is "the" contribution, and is there an answer whose credits always add up to what the model actually did?

This lesson builds that answer, the **Shapley value**, from scratch on games where every answer is known, so each of your implementations can be checked against an independent oracle.
The players are a planted four-component game with 16 coalitions and eight explicit interaction terms. It runs on a CPU in seconds and downloads nothing.
In this section you will:

- write a complete cooperative game and its exact Shapley values;
- check them three ways: against an analytic dividend oracle, by averaging over every ordering of the players, and with the efficiency axiom (the credits add up);
- watch leave-one-out overcount exactly the interaction, and see that it doesn't in an additive game (the control);
- change the interaction strength, predict where the credit goes, and test your prediction in a held-out quiz.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** none. This lesson starts from scratch.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
If you want to see another toy where the answer is planted so that every method can be checked, original ARENA's [1.5.4 Toy Models of Superposition & SAEs](../../../chapter1_transformer_interp/exercises/part54_toy_models_of_superposition_and_saes/) is one. It isn't needed here.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Define the game

You'll represent a cooperative game as a complete table of coalition values, and build the toy game from explicit interaction terms, so that its Shapley values can be read off without any averaging.

> ##### Learning Objectives
>
> - Enumerate every coalition and reject tables that miss one
> - Build a game from its direct and interaction dividends
> - Derive the analytic Shapley values by splitting each dividend among its players

### 2️⃣ Average over contexts

You'll implement the Shapley value as a weighted average of a player's marginal contribution over every context it can arrive in, check its axioms, and recompute it by averaging over every ordering of the players.

> ##### Learning Objectives
>
> - Implement weighted marginal contributions and exact Shapley values
> - Check efficiency, symmetry and the dummy-player property against independent controls
> - Reproduce the same values by averaging over all orderings of the players

### 3️⃣ Conserve interaction credit

You'll implement leave-one-out, measure how much credit it invents as interactions get stronger, and build the lesson's signature figure with the additive game as the control.

> ##### Learning Objectives
>
> - Implement leave-one-out credit and the interaction gap
> - Sweep the interaction strength and measure the overcount against exact Shapley's conservation
> - Predict where credit moves when the interaction changes, and test it

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened.

> ##### Learning Objectives
>
> - Predict how credit and leave-one-out overcounting respond to a stronger, removed or reversed interaction, a new dividend and a smaller sample of orderings
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Hunt for the interaction strength where a player's credit changes sign, read what this lesson doesn't show, and follow the links to where the same computation meets a real model.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Everything in this lesson, quiz included, runs on a CPU in a few seconds and downloads nothing.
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
# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Define the game
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What a game is

A **cooperative game** has a set of players and a value for every coalition (every subset) of them. Here the players are components of a model, and the value of a coalition is the score the model produces when only those components are switched on.
With $n$ players there are $2^n$ coalitions, so four players need a table of 16 numbers, from the empty coalition to all four together.

The question attribution asks is: the full model scores more than the empty one, so how much of that change belongs to each player? That is hard exactly when players interact. If the readout only helps once the router is present, "the readout's contribution" depends on whether the router is.

To be able to check any answer, we plant the game.
Its value is a baseline plus a sum of **dividends**: a direct dividend for each player and an extra dividend for each interaction (a pair or triple of players) that is paid only when all of its members are present.
Because we choose the dividends, we know the answer: each dividend should be shared equally among the players that produce it. Your Shapley implementation will have to find that answer *without* being told the dividends.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - enumerate a complete game

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

A game with `n` players needs `2**n` coalition values, including the empty and full coalitions.
Implement the enumeration of all coalitions (as `frozenset`s, so they can be dictionary keys, ordered by size), a check that a table holds exactly those coalitions, and a helper that builds a table from a function.
A missing entry must fail loudly: treating an unmeasured coalition as zero would silently change the game.

<details><summary>Hint</summary>

Loop over subset sizes and use `itertools.combinations`. During normalization, compare the actual key set with the complete power set and raise a `ValueError` that mentions the missing coalitions.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_all_coalitions_enumerates_the_power_set` passed!
All tests in `test_complete_table_normalization` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def all_coalitions(num_players: int) -> tuple[Coalition, ...]:
#     """Every subset of range(num_players) as a frozenset, ordered by size."""
#     raise NotImplementedError()
#
#
# def normalize_coalition_values(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     num_players: int,
# ) -> dict[Coalition, float]:
#     """The same table with frozenset keys in canonical order. Raise ValueError if a coalition is missing or extra."""
#     raise NotImplementedError()
#
#
# def coalition_values_from_function(
#     num_players: int,
#     value_fn: Callable[[Coalition], float],
# ) -> dict[Coalition, float]:
#     """The table {coalition: value_fn(coalition)} over every coalition."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION


# HIDE
if MAIN:
    tests.test_all_coalitions_enumerates_the_power_set(all_coalitions)
    tests.test_complete_table_normalization(
        all_coalitions, normalize_coalition_values, coalition_values_from_function
    )
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the toy game. Four players, four direct dividends and four interaction dividends: a positive pair (input and memory), a negative pair (memory and router, where the two partly duplicate each other), a positive pair (router and readout) and a positive triple. The empty coalition scores 0.3.
The `scaled_dividends` helper multiplies every interaction dividend by one number, the **interaction scale**, so that we can later turn the interactions up, down or off. At scale 0 the game is additive: nothing interacts.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build a dividend game

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Coalition `S` receives the baseline plus every dividend whose player set is contained in `S`. Implement `game_from_dividends`, which builds the whole coalition table.
Then implement the **oracle**, `shapley_from_dividends`: it divides each dividend equally among its members and adds up what each player receives. It never looks at a coalition table, so it is independent of the Shapley algorithms you write next.

<details><summary>Hint</summary>

For each coalition, sum `dividend` whenever `term.issubset(coalition)`. For the oracle, add `dividend / len(term)` to every player in that term. Reject empty terms: the baseline is a separate argument.

</details>

<details><summary>Expected output</summary>

`All tests in `test_dividend_game_and_analytic_oracle` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def game_from_dividends(
#     num_players: int,
#     dividends: Mapping[Coalition | tuple[int, ...], float],
#     baseline: float = 0.0,
# ) -> dict[Coalition, float]:
#     """The coalition table: baseline plus every dividend whose players are all in the coalition."""
#     raise NotImplementedError()
#
#
# def shapley_from_dividends(
#     num_players: int,
#     dividends: Mapping[Coalition | tuple[int, ...], float],
# ) -> t.Tensor:
#     """The analytic Shapley values: each dividend split equally among its players. Shape (num_players,)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION


# HIDE
if MAIN:
    tests.test_dividend_game_and_analytic_oracle(game_from_dividends, shapley_from_dividends)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the memory's direct dividend is -0.2, it has a positive pair with the input, a negative pair with the router and a positive triple.
Without computing anything, what is the memory's Shapley value: closest to -0.2, to 0.6, to 1.2 or to 1.9? (Hint: how is each of its dividends shared?) Then run the cell, which prints the game and the oracle.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Empty value = 0.300; full value = 4.400; total change = 4.100
Analytic oracle = [1.9, 0.6, 1.05, 0.55]

Complete coalition table:
  []             empty                           value= 0.30
  [0]            input                           value= 1.10
  [1]            memory                          value= 0.10
  [2]            router                          value= 0.70
  [3]            readout                         value= 0.40
  [0, 1]         input, memory                   value= 2.10
  [0, 2]         input, router                   value= 1.50
  [0, 3]         input, readout                  value= 1.20
  [1, 2]         memory, router                  value=-0.10
  [1, 3]         memory, readout                 value= 0.20
  [2, 3]         router, readout                 value= 1.70
  [0, 1, 2]      input, memory, router           value= 3.40
  [0, 1, 3]      input, memory, readout          value= 2.20
  [0, 2, 3]      input, router, readout          value= 2.50
  [1, 2, 3]      memory, router, readout         value= 0.90
  [0, 1, 2, 3]   input, memory, router, readout  value= 4.40</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The memory's dividends are shared with its partners: half of the input pair (0.6), half of the negative router pair (-0.3) and a third of the triple (0.5), on top of its own -0.2.
That is 0.6, so its direct effect of -0.2 is a poor guide and the full-model leave-one-out of 1.9 is far too high (you'll compute it in Part 3).
The total of the oracle is 4.1, the whole change from the empty to the full coalition: sharing every dividend among its members never loses or invents credit.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

A cooperative game is a complete table of `2**n` coalition values. Our toy game is a baseline plus direct and interaction dividends, so the credit it should produce is known: each dividend shared equally among its players.
That oracle never averages over coalitions, so it can check the algorithms in Part 2.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Average over contexts
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The idea: average over all the orders the players could arrive in

Suppose the players arrive one at a time, in a random order, and each is credited with how much the value grows when it arrives. Its credit depends on who got there first, so we average over all orders. That average is the **Shapley value**.

A two-player toy shows why this is fair. Let `v(∅)=0`, `v({a})=1`, `v({b})=0` and `v({a,b})=3`. In the order (a, b), `a` gets 1 and `b` gets 2. In the order (b, a), `b` gets 0 and `a` gets 3. Averaging: `a` gets 2 and `b` gets 1, and 2 + 1 = 3 = `v({a,b}) - v(∅)`. Nothing is lost or invented.

Grouping the orders by the set $S$ of players who arrived before $i$ gives the formula you'll implement:

$$\phi_i=\sum_{S\subseteq N\setminus\{i\}}\frac{|S|!\,(n-|S|-1)!}{n!}\,\big(v(S\cup\{i\})-v(S)\big).$$

The weight is the fraction of orders in which exactly $S$ arrives before $i$. It is *not* uniform over sets: a set of size 0 is much more likely than any particular set of size 1 of a larger game.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement weighted marginal Shapley

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

For player `i`, enumerate every coalition `S` that excludes `i`. Record the marginal `v(S ∪ {i}) - v(S)` and its weight $\frac{|S|!(n-|S|-1)!}{n!}$ as a row `(S, marginal, weight)`, and compute exact Shapley as the weighted sum of the marginals.
Then write `additive_game`, a game whose value is a sum of per-player weights: in an additive game nothing interacts, so Shapley must return the weights themselves.

<details><summary>Hint</summary>

There are `2**(n-1)` rows for each player and their weights sum to one. Do not average the rows uniformly. Use `math.factorial`, and validate the table with `normalize_coalition_values` first so that an incomplete table fails loudly.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_weighted_marginal_rows` passed!
All tests in `test_additive_game_and_exact_shapley_recover_weights` passed!
All tests in `test_exact_shapley_values_match_a_hand_worked_game` passed!
All tests in `test_exact_shapley_requires_a_complete_coalition_table` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def marginal_contribution_rows(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     num_players: int,
#     player: int,
# ) -> tuple[tuple[Coalition, float, float], ...]:
#     """Rows (coalition S without `player`, v(S + player) - v(S), weight |S|!(n-|S|-1)!/n!), in canonical order."""
#     raise NotImplementedError()
#
#
# def exact_shapley_values(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     num_players: int,
# ) -> t.Tensor:
#     """Exact Shapley values from the weighted marginal rows. Shape (num_players,)."""
#     raise NotImplementedError()
#
#
# def additive_game(weights: t.Tensor) -> dict[Coalition, float]:
#     """The game v(S) = sum of weights[i] for i in S."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION


# HIDE
if MAIN:
    tests.test_weighted_marginal_rows(marginal_contribution_rows)
    tests.test_additive_game_and_exact_shapley_recover_weights(additive_game, exact_shapley_values)
    tests.test_exact_shapley_values_match_a_hand_worked_game(exact_shapley_values)
    tests.test_exact_shapley_requires_a_complete_coalition_table(exact_shapley_values)
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Exact Shapley = [1.9, 0.6, 1.05, 0.55]

The memory (player 1), one context at a time:
  already present        marginal   weight   weighted
  []                     -0.20    0.250     -0.050
  [0]                     1.00    0.083      0.083
  [2]                    -0.80    0.083     -0.067
  [3]                    -0.20    0.083     -0.017
  [0, 2]                  1.90    0.083      0.158
  [0, 3]                  1.00    0.083      0.083
  [2, 3]                 -0.80    0.083     -0.067
  [0, 2, 3]               1.90    0.250      0.475
  weighted sum = 0.600
  marginal contributions range from -0.8 to 1.9</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Exact Shapley agrees with the dividend oracle, [1.9, 0.6, 1.05, 0.55], although the algorithm never saw a dividend: averaging over contexts alone recovers the planted credit.
The memory's marginal contribution runs from -0.8 (arriving after the router, whose negative pair then counts against it) to 1.9 (arriving after everything), and the weights turn that spread into one number, 0.6.
Look at the weights: the empty and the full context each get 0.25 and each of the six middle contexts gets about 0.083, so the weighted sum is not the plain average of the eight marginals.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - check the axioms against independent controls

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Shapley values are the only attribution that satisfies a short list of fairness axioms, and each one is a test that can catch a different bug.
Implement the **efficiency** check (the credits add up to the change from the empty to the full coalition, `v(full) - v(empty)`), and a `conjunction_game` where the value is 1 only when every player is present.
In a three-player conjunction the three players are interchangeable (**symmetry**), so each must get exactly 1/3.
After the test we'll also add a fifth player that appears in no dividend, a **dummy**, which must get exactly zero.

<details><summary>Hint</summary>

Efficiency compares `exact_shapley_values(...).sum()` with `v(full) - v(empty)`. The empty value matters because our baseline is 0.3, not 0. Return a `ShapleyEfficiencyReport`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_conjunction_game_splits_symmetric_credit_and_checks_efficiency` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def conjunction_game(num_players: int) -> dict[Coalition, float]:
#     """The game that is worth 1 only when every player is present, and 0 otherwise."""
#     raise NotImplementedError()
#
#
# def shapley_efficiency_report(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     num_players: int,
#     tolerance: float = 1e-9,
# ) -> ShapleyEfficiencyReport:
#     """Compare the sum of exact Shapley values with v(full) - v(empty)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION


# HIDE
if MAIN:
    tests.test_conjunction_game_splits_symmetric_credit_and_checks_efficiency(
        conjunction_game, exact_shapley_values, shapley_efficiency_report
    )
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Three-player conjunction: [0.333, 0.333, 0.333]
Dummy player's credit: 0.000
Efficiency error: 0.00e+00
Largest difference from the dividend oracle: 2.22e-16</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The three controls catch different bugs. Symmetry (1/3 each) catches a bias towards players listed first; the dummy's zero catches credit leaking to a player that does nothing; efficiency catches an algorithm that doesn't conserve the total.
A "Shapley" built with the wrong weights (for example a plain average of the marginals) can pass the additive test and still fail efficiency and symmetry here.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - reproduce Shapley by averaging over orderings

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Now implement the second algorithm, straight from the story: for each ordering, start from the empty coalition, add the players one at a time and record each player's marginal when it enters. Average over the orderings.
By default use all `n!` orderings; the optional `orderings` argument takes a list of orderings (tuples of players) so that you can average over a *sample* of them, which is what big games have to do.
Then write `permutation_parity_report`, which compares the result with exact Shapley.

<details><summary>Hint</summary>

Measure the marginal *before* adding the player to the predecessor coalition. Divide by the number of orderings you averaged. `itertools.permutations(range(n))` gives all orderings.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_permutation_shapley_values_follow_the_orderings` passed!
All tests in `test_permutation_parity_report_matches_exact_formula` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def permutation_shapley_values(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     num_players: int,
#     orderings: list[tuple[int, ...]] | None = None,
# ) -> t.Tensor:
#     """Average each player's entry marginal over `orderings` (default: all n! orderings)."""
#     raise NotImplementedError()
#
#
# def permutation_parity_report(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     num_players: int,
#     tolerance: float = 1e-9,
# ) -> PermutationParityReport:
#     """Largest absolute difference between permutation Shapley (all orderings) and exact Shapley."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION


# HIDE
if MAIN:
    tests.test_permutation_shapley_values_follow_the_orderings(permutation_shapley_values)
    tests.test_permutation_parity_report_matches_exact_formula(conjunction_game, permutation_parity_report)
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

permutation_values = permutation_shapley_values(organism_values, num_players=4)
permutation_error = (permutation_values - exact_values).abs().max().item()
print(f"Permutation Shapley = {[round(value, 3) for value in permutation_values.tolist()]}")
print(f"Largest difference from exact: {permutation_error:.2e} across {math.factorial(4)} orderings")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Permutation Shapley = [1.9, 0.6, 1.05, 0.55]
Largest difference from exact: 1.11e-16 across 24 orderings</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The two algorithms are the same quantity computed two ways, with different ways to go wrong (a wrong weight in one, a wrong denominator or a repeated player in the other), so their agreement is a real check and the oracle from Part 1 agrees with both.
Orderings are what scales: with 4 players there are 24, with 20 there are more than 10^18, so big games average over a random sample of orderings. You'll see how much error that costs in the quiz.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

Shapley credits each player with its marginal contribution averaged over the orders the players could arrive in, which is the weighted sum over contexts.
It matched the dividend oracle and the ordering average to rounding error, its credits added up to the total change, a dummy player got nothing and interchangeable players got equal shares.
The memory's marginal ranged from -0.8 to 1.9 across contexts, and the Shapley value summarised that as 0.6.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Conserve interaction credit
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why not just remove each player and see what changes?

The obvious way to credit a component is **leave-one-out**: remove it from the full model and see how far the score drops, $v(N)-v(N\setminus\{i\})$. It uses one context only, the one where everyone else is present.
When players interact, that one context is a poor summary. Suppose two players only help in combination (an AND). Remove either one and the combined effect disappears, so *each* gets the full credit and the total is counted twice. Shapley shares the interaction instead.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - expose the leave-one-out failure

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `leave_one_out_values`, which scores each player by `v(N) - v(N minus {i})`.
Then implement `interaction_gap_report`, which compares the total leave-one-out credit with exact Shapley's total: the overcount is `sum(leave_one_out) - sum(shapley)`, and the report flags it when it is at least `min_overcount`.

<details><summary>Hint</summary>

For each player, remove that player from the full coalition (`full - {player}`). In a two-player AND game the overcount is exactly 1: each player gets the full interaction value.

</details>

<details><summary>Expected output</summary>

`All tests in `test_interaction_gap_report_catches_leave_one_out_overcount` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def leave_one_out_values(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     num_players: int,
# ) -> t.Tensor:
#     """v(full) - v(full without i) for every player i. Shape (num_players,)."""
#     raise NotImplementedError()
#
#
# def interaction_gap_report(
#     coalition_values: Mapping[Coalition | tuple[int, ...], float],
#     *,
#     num_players: int,
#     min_overcount: float = 0.5,
# ) -> InteractionGapReport:
#     """Shapley total, leave-one-out total and their difference (the overcount)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION


# HIDE
if MAIN:
    tests.test_interaction_gap_report_catches_leave_one_out_overcount(
        conjunction_game, interaction_gap_report
    )
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

leave_one_out = leave_one_out_values(organism_values, num_players=4)
interaction_gap = interaction_gap_report(organism_values, num_players=4)
print("Leave-one-out =", [round(value, 3) for value in leave_one_out.tolist()])
print(
    f"Shapley total = {interaction_gap.shapley_total:.3f}; "
    f"leave-one-out total = {interaction_gap.leave_one_out_total:.3f}; "
    f"overcount = {interaction_gap.overcount:.3f}"
)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Leave-one-out = [3.5, 1.9, 2.2, 1.0]
Shapley total = 4.100; leave-one-out total = 8.600; overcount = 4.500</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Leave-one-out gives the memory 1.9, three times what Shapley gives it, and the four credits sum to 8.6 for a game whose total change is 4.1.
The surplus is not noise: every pair dividend is counted once for *each* of its two players and every triple three times, but the game only paid it once. So the overcount is the sum of dividend times (members minus one): 1.2 - 0.6 + 0.9 + 2 x 1.5 = 4.5.
Because the negative pair is counted twice too, leave-one-out can also undercount when interactions are negative.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - sweep the interaction strength

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Hold the direct dividends fixed and multiply every interaction dividend by the same scale. For each scale in a tensor of scales, rebuild the whole game and return three tensors: Shapley's efficiency error, the largest difference from the dividend oracle, and the leave-one-out overcount.

<details><summary>Hint</summary>

Rebuild the coalition table for every scale with `scaled_dividends(scale)` and `game_from_dividends`. At scale 0 the game is additive and leave-one-out must match Shapley.

</details>

<details><summary>Expected output</summary>

`All tests in `test_interaction_scale_sweep` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def interaction_scale_sweep(scales: t.Tensor) -> dict[str, t.Tensor]:
#     """For each scale: "shapley_efficiency_error", "oracle_max_error" and "leave_one_out_overcount"."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION


# HIDE
if MAIN:
    tests.test_interaction_scale_sweep(interaction_scale_sweep)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** at interaction scale 0 the game is additive; at scale 1 you saw a leave-one-out surplus of 4.5. What will the surplus be at scale 2: closer to 4.5, to 9 or to 18? And will exact Shapley's efficiency error move at all? Then run the sweep.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sweep_scales = t.linspace(0.0, 2.0, 9, dtype=t.float64)
sweep = interaction_scale_sweep(sweep_scales)
print(f"Additive game (scale 0): leave-one-out surplus = {sweep['leave_one_out_overcount'][0]:.3f}")
print(f"Scale 1: leave-one-out surplus = {sweep['leave_one_out_overcount'][4]:.3f}")
print(f"Scale 2: leave-one-out surplus = {sweep['leave_one_out_overcount'][-1]:.3f}")
print(f"Largest Shapley efficiency error over the sweep: {sweep['shapley_efficiency_error'].max():.2e}")
print(f"Largest difference from the dividend oracle over the sweep: {sweep['oracle_max_error'].max():.2e}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Additive game (scale 0): leave-one-out surplus = 0.000
Scale 1: leave-one-out surplus = 4.500
Scale 2: leave-one-out surplus = 9.000
Largest Shapley efficiency error over the sweep: 8.88e-16
Largest difference from the dividend oracle over the sweep: 4.44e-16</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The surplus is a straight line through zero with slope 4.5: it doubles when the interactions double (9.0 at scale 2) and is exactly zero in the additive game, which is the control.
Each dividend's extra count is fixed, so the surplus scales with the dividends, and a stronger interaction means more invented credit.
Exact Shapley's efficiency error stays at rounding error at every scale, and so does its distance from the oracle.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature result

Everything so far goes into one figure, drawn from your own implementations. Left: the credit every method gives each player at scale 1 (the oracle, exact and permutation Shapley as bars, with leave-one-out beside them).
Middle: how far each method's total credit is from the game's total change as the interactions strengthen, with the additive game (scale 0) as the control.
Right: the input player's marginal contribution in each of its 8 contexts, in the interaction game and in the additive control.

**Make a prediction first:** which bars will coincide on the left, which line will stay flat on the middle panel, and will the input's marginal contributions on the right agree with each other in the interaction game? What about the additive control?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/exact_shapley_signature.png" width="980">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Largest difference from the oracle: exact 2.2e-16, permutation 3.3e-16
Input's marginal contribution: 0.8 to 3.5 (additive control: 0.8 to 0.8)</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

On the left the oracle, exact and permutation bars coincide for every player, and leave-one-out sits above them.
In the middle, Shapley's total stays on zero error while leave-one-out's surplus grows from 0 to 9, and the additive control sits at 0, so the surplus really is caused by the interactions and not by the baseline.
On the right the input's marginal contribution depends on who arrived first: in the interaction game it ranges from 0.8 to 3.5 (the leave-one-out star is the largest-context value), in the additive control every context gives the same 0.8. Shapley's weighted average of the spread is 1.9.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - change the game

Change `PLAY_INTERACTION_SCALE` and `PLAY_PLAYER`, and run the cell. Try a negative scale, which turns synergy into redundancy and makes leave-one-out undercount, and look for the scale where the memory's Shapley credit changes sign.
The checks against the dividend oracle stay on, so a mistake in your changes fails loudly.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Interaction scale 0.50, player 1 (memory)
Shapley: 0.200   leave-one-out: 0.850
Context marginals: [-0.2, 0.4, -0.5, -0.2, 0.85, 0.4, -0.5, 0.85]</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

Leave-one-out uses a single context, so every interaction is counted once per member while the game pays it once: its surplus is 0 in the additive game and grows in a straight line with the interaction strength (4.5 at scale 1, 9.0 at scale 2).
Exact Shapley shares each interaction among its members, so its credits add up at every scale and match the dividend oracle.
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
You've written exact and permutation Shapley and leave-one-out, and checked them on a game whose answer you knew. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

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

**Scoring.** The right interval earns full points and a neighbouring interval earns half; a ranking earns one point for each pair of runs you order correctly. There are 17 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson.
In your runs (interaction scale 1, baseline 0.3), exact Shapley gave `[1.9, 0.6, 1.05, 0.55]` for the input, memory, router and readout, leave-one-out summed to 8.6 against a total change of 4.1 (a surplus of 4.5), and averaging over all 24 orderings matched exact Shapley to rounding error.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Without the triple &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 3 `interaction_gap_report` found that leave-one-out's credits sum to 4.5 more than the game's total change (its surplus), at interaction scale 1.

**This question changes.** The three-player interaction (input, memory and router, dividend 1.5) is removed. The three pair interactions and the direct dividends stay as they are.

```diff
- interaction_gap_report(organism_values, num_players=4)
+ no_triple = {coalition: value for coalition, value in organism_dividends.items() if len(coalition) < 3}
+ interaction_gap_report(game_from_dividends(4, no_triple, baseline=BASELINE_VALUE), num_players=4)
```

**What is the leave-one-out surplus now?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 2.0 | 2.0 to 2.75 | 2.75 to 3.5 | 3.5 to 4.5 | 4.5 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Twice the interaction &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At interaction scale 1 the memory (player 1) has direct dividend -0.2 and exact Shapley value 0.6.

**This question changes.** The scale: 2, so every interaction dividend doubles and the direct dividends stay.

```diff
- exact_shapley_values(game_from_dividends(4, scaled_dividends(1.0), baseline=BASELINE_VALUE), num_players=4)[1]
+ exact_shapley_values(game_from_dividends(4, scaled_dividends(2.0), baseline=BASELINE_VALUE), num_players=4)[1]
```

**What is the memory's exact Shapley value?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.6 | 0.6 to 1.0 | 1.0 to 1.2 | 1.2 to 1.6 | above 1.6 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. A new dividend &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 6 points

**From the lesson.** At scale 1 exact Shapley gave the input 1.9, the memory 0.6, the router 1.05 and the readout 0.55.

**This question changes.** One extra interaction: a dividend of +1.0, paid only when the memory and the readout are both present.

```diff
- organism_dividends = scaled_dividends(1.0)
+ organism_dividends = scaled_dividends(1.0) | {frozenset({1, 3}): 1.0}
```

**Rank the four players by exact Shapley value, lowest to highest**, writing runs as e.g. `C < B = A`, with `=` for two within 0.02 of each other. The runs are **A** input, **B** memory, **C** router and **D** readout.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Six orderings instead of all 24 &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 you averaged each player's marginal over all 24 orderings and matched exact Shapley to rounding error. Large games can only afford a sample of orderings.

**This question changes.** Six random orderings (uniform random permutations, `utils.sample_orderings`) instead of all 24.

```diff
- permutation_shapley_values(organism_values, num_players=4)
+ permutation_shapley_values(organism_values, num_players=4, orderings=utils.sample_orderings(4, 6, seed=seed))
```

**What is the largest error of any player's value, against exact Shapley?** Quiz runs use seeds 0 to 9; the answer is their median.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.4 | 0.4 to 0.7 | 0.7 to 1.0 | above 1.0 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Reversed interactions &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** At scale 1 leave-one-out's credits summed to 4.5 more than the game's total change, and the surplus grew with the scale in Part 3.

**This question changes.** The scale: -1, so every interaction flips sign (synergies become redundancies and the negative pair becomes a positive one). A regime your sweep never reached.

```diff
- interaction_scale_sweep(sweep_scales)
+ interaction_scale_sweep(t.tensor([-1.0]))
```

**What is leave-one-out's total credit minus the game's total change?**

| a | b | c | d | e |
|---|---|---|---|---|
| below -6.0 | -6.0 to -3.0 | -3.0 to 0.0 | 0.0 to 3.0 | above 3.0 |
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
    "Q1": Interval("a", points=2),
    "Q2": Interval("d", points=3),
    "Q3": Ranking("C = D < B < A"),
    "Q4": Interval("c", points=3),
    "Q5": Interval("b", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: without the triple</summary>

Without the three-player interaction, leave-one-out's total credit is **1.5** more than the game's total change, against 4.5 with it (the live answer, no sampling involved).

**Answer: a.**

**The mental model.** Removing any one member of an interaction removes the whole dividend, so leave-one-out gives the full dividend to every member: an interaction of k players is paid once by the game and counted k times, a surplus of (k - 1) times its dividend.
The three pairs add 1.2 - 0.6 + 0.9 = 1.5, once each. The triple was counted three times and paid once, so it alone contributed 2 x 1.5 = 3.0: two thirds of the surplus came from one term.

If you chose c (3.0), you counted the triple's surplus once, like a pair's. If you chose e, you expected the surplus to come from the pairs and the triple to be shared fairly.
</details>

<details>
<summary>Reveal - Q2: twice the interaction</summary>

At scale 2 the memory's exact Shapley value is **1.4**, against 0.6 at scale 1 (the live answer).

**Answer: d.**

**The mental model.** The memory's credit is its direct dividend plus its shares of the interactions: 0.6 - 0.3 + 0.5 = 0.8 per unit of scale, on top of -0.2. So it is a straight line in the scale: -0.2 + 0.8 x scale, which is 1.4 at scale 2.
The direct dividend doesn't move, so the credit doesn't double (that would be 1.2).

If you chose c, you doubled the whole value 0.6 and forgot that only the interactions double. If you chose e, you doubled the leave-one-out value instead.
</details>

<details>
<summary>Reveal - Q3: a new dividend</summary>

With the extra dividend the exact Shapley values are **input 1.9, memory 1.1, router 1.05 and readout 1.05** (the live answer).

**Answer: C = D < B < A.**

**The mental model.** The new dividend is shared equally by its two members, so the memory and the readout each gain 0.5 and nobody else changes. The readout rises from 0.55 to 1.05, which ties it with the router, and the memory rises from 0.6 to 1.1.
Credit moves only to the players in the new term: by the dividend oracle, no recomputation is needed.

If you put the readout above the router, you counted the whole dividend for it. If you left the memory below the router, you didn't add the dividend to it.
</details>

<details>
<summary>Reveal - Q4: six orderings instead of all 24</summary>

The largest error is **1.1, 0.65, 0.9, 0.45, 0.9, 0.45, 0.7, 0.35, 0.2 and 0.2** for seeds 0 to 9 (median **0.55**); all 24 orderings give an error near 1e-16.

**Answer: c.**

**The mental model.** Each sampled ordering gives an unbiased but very noisy estimate: one ordering credits each player with a single marginal, and in this game a marginal ranges over several units.
Averaging six of them still leaves a worst-player error of about half a unit, and which seed you draw changes it a lot.
The error falls like one over the square root of the number of orderings, so it is only exactly zero when you take all of them.

If you chose a or b, you expected a handful of orderings to be nearly exact; if you chose e, you expected sampling to be hopeless: neither is what the spread shows.
</details>

<details>
<summary>Reveal - Q5: reversed interactions</summary>

At scale -1 leave-one-out's total credit is **-4.5** below the game's total change: an undercount.

**Answer: b.**

**The mental model.** The surplus is the sum of dividend times (members minus one), so it is linear in the scale and flips sign with it: 4.5 x (-1) = -4.5. Leave-one-out overcounts positive interactions and undercounts redundant ones.
At scale 0 it is exactly right, and exact Shapley's total is exact at every scale including this one.

If you chose c or d, you expected the failure to be one-sided; if you chose a, you expected the magnitude to jump.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q1 and Q5 are instant. Run `interaction_scale_sweep` with a scale of your own (try 3, or -2), and check that the surplus is 4.5 times the scale. Then remove a pair instead of the triple, and predict the new surplus before you print it.

```python
print(interaction_scale_sweep(t.tensor([3.0]))["leave_one_out_overcount"])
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

One panel per question. **Q1:** leave-one-out's surplus with all four interactions and without the triple: the triple alone was two thirds of it. **Q2:** the memory's Shapley value at scales 1 and 2. **Q3:** all four Shapley values after adding the memory-readout dividend: the router and the readout tie.
**Q4:** the largest error of six sampled orderings (seed 0 and the median of ten seeds) against all 24, which have none. **Q5:** the surplus at scale 1 and at scale -1: the same size, opposite sign.

</details>

## What this quiz tested

- **Leave-one-out counts an interaction once per member** (Q1, Q5): a k-player term adds (k - 1) times its dividend to the surplus, which is zero when nothing interacts, positive for synergy and negative for redundancy.
- **Shapley credit follows the dividends** (Q2, Q3): each is shared among its members, so a new term moves credit only to them.
- **Sampling orderings trades exactness for cost** (Q4): six of 24 orderings leave an error of about half a unit.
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
## Bonus: the sign-crossing hunt

The memory starts with a negative direct dividend, but its Shapley credit was positive at scale 1. Somewhere between scale 0 and scale 1 its credit changes sign.
Find the exact interaction scale where it does, first by deriving it from the dividends (the oracle is linear in the scale), then by checking the numbers on either side with the play cell without changing any other dividend.
A strong answer gives the derived crossing, the Shapley values just below and just above it, and the marginal contributions that produce the change.

Then set the scale negative and explain, from the dividends, why leave-one-out's "overcount" becomes an undercount, and find a scale at which leave-one-out gives the memory a *negative* credit while exact Shapley gives it a positive one (or the reverse).

## What this lesson doesn't show

- This is a four-player game with credits planted by us. Real components rarely come with known interaction terms, so the oracle is a luxury; the methods that follow have to be trusted on other grounds.
- Exact Shapley needs all `2**n` coalition values, and the ordering check needs `n!` orderings. With 4 players that is nothing; with 30 it is not feasible, and Q4 showed what sampling costs.
- A coalition value here is a number we wrote down. For a real model, "switch a component off" is a choice (zero it, mean it, resample it), and nothing in this lesson says whether the switched-off model is still a sensible input. Shapley values are only as meaningful as that choice.
- Leave-one-out's failure here is specific to our dividends: it overcounts positive interactions and undercounts negative ones, and the slope 4.5 is a property of this game.
- Shapley is one fair answer to "how to share credit", singled out by its axioms. Other axioms give other answers, and the memory's credit of 0.6 is not the only defensible number.

Lesson 16.6 runs the same exact computation on a real model: GPT-2's 65,536 masks over sixteen words, where the coalition table is no longer something you can print.

## Reading links

- [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874): SHAP, the paper that put Shapley values into everyday use for models.
- [Interpretable Machine Learning: Shapley Values](https://christophm.github.io/interpretable-ml-book/shapley.html): a readable chapter with worked examples.
- [Harsanyi dividends and the Shapley value](https://doi.org/10.1016/0022-0531(88)90049-6): where the dividend decomposition used by our oracle comes from.
'''
