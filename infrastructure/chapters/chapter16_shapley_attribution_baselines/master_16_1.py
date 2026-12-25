# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One component, eight contexts", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "One fair number", "icon": "2-circle-fill", "subtitle": "(30%)"},
    {"title": "Where the sign comes from", "icon": "3-circle-fill", "subtitle": "(22%)"},
    {"title": "Spend fewer orders", "icon": "4-circle-fill", "subtitle": "(13%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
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
A toy model has four components: an *input* encoder, a *memory*, a *router* and a *readout*. You can switch each of them on or off, and the model returns one score.

Switch on the **memory** by itself, and the score falls by 0.2. Now take the complete model and switch the memory off: the score falls by 1.9.
So the memory does harm on its own, and the finished model can't do without it. Both measurements are correct. What, then, does the memory contribute?

You run into this question every time you ablate an attention head, a layer or a feature and write down "its" effect.
Here we'll study it on a toy that is small enough to measure in every state it can be in: four switches, 16 states.
You'll find out what decides whether the memory helps or hurts, then build the **Shapley value**, which boils a component's effects down to one fair number, and see what that number hides.
The toy's scoring rule was written by hand, so every explanation you come up with can be checked against the truth.

In this section you will:

- measure what the memory does in every context, draw it as a heatmap, and find out what decides whether it helps or hurts;
- write exact Shapley values from scratch in two ways, and set them beside the two obvious measurements, with an interaction-free model as the control (this is the lesson's signature figure);
- put five plausible rules for sharing credit through four tests, and see which test catches which rule;
- recover the toy's hidden rule from its scores, then knock out interactions to try to break your own explanation;
- work out what a small sample of arrival orders gets right and what it gets wrong;
- predict five experiments you haven't seen, in a held-out quiz.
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

### 1️⃣ One component, eight contexts

You'll measure the toy in all 16 of its states, compare the two obvious ways to give a component credit, and then look at what the memory does in each of the eight contexts it can find itself in.

> ##### Learning Objectives
>
> - Represent a model with switchable components as a cooperative game: a complete table of coalition scores
> - Implement standalone and leave-one-out effects, and check whether they account for what the model does
> - Measure a component's effect in every context, and read the pattern in the heatmap

### 2️⃣ One fair number

You'll let the components arrive in every possible order, average what each arrival adds, and get the Shapley value. Then you'll ask what makes this average better than other ones.

> ##### Learning Objectives
>
> - Implement Shapley values by averaging over arrival orders, and again as a weighted sum over contexts
> - Compare the three answers for one component, with an interaction-free control
> - Turn the four Shapley axioms into tests, and use them to tell Shapley from rules that only look right

### 3️⃣ Where the sign comes from

You'll take the scores apart into what each group of components adds beyond its smaller groups, and use that to explain the heatmap. Then you'll intervene on the explanation.

> ##### Learning Objectives
>
> - Recover every interaction in a game from its scores alone
> - Explain standalone, Shapley and leave-one-out credit as three ways to pay out the same interactions
> - Test an explanation by knocking out interactions, with a knock-out that should change nothing as the control

### 4️⃣ Spend fewer orders

Real models have too many components to try every order. You'll work out what one arrival order does with an interaction, and use that to judge a sample of orders before you run it.

> ##### Learning Objectives
>
> - Measure how the error of sampled Shapley values depends on the number of orders
> - Write a check that predicts, from the orders alone, when a sample is good enough
> - Find a game on which that prediction fails, and say why

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened.

> ##### Learning Objectives
>
> - Predict how the credits respond to new, reversed and larger interactions, to a different sample of orders and to a component with a backup
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Find the interaction strengths where two measurements disagree about the memory's sign, hunt for special sets of orders, and read what this lesson doesn't show.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Everything in this lesson, quiz included, runs on a CPU in well under a minute and downloads nothing.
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
import random
import sys
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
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

PLAYER_NAMES = utils.PLAYER_NAMES  # ("input", "memory", "router", "readout")
Coalition = frozenset[int]
if MAIN:
    t.set_grad_enabled(False)
    utils.set_plot_style()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ One component, eight contexts
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A model as a game

Shapley values come from the theory of **cooperative games**. A game has *players*, and a score for every group of players. A group is called a **coalition**.
Here the players are the components of a model, and the score $v(S)$ of a coalition $S$ is what the model returns when exactly the components in $S$ are switched on.
With $n$ players there are $2^n$ coalitions, from nobody ($\varnothing$) to everybody ($N$). Our toy has four players, so its whole behaviour fits in a table of 16 numbers.

We number the components: 0 is the input encoder, 1 the memory, 2 the router and 3 the readout.
`utils.toy_model_score(active)` runs the toy with the components in `active` switched on. Treat it as a black box for now: you'll work out its rule from the outside in Part 3, so don't read its code before then.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - measure every coalition

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement two functions:

- `all_coalitions(num_players)` returns every subset of `range(num_players)` as a `frozenset`, ordered by size. We use frozensets because they can be dictionary keys.
- `coalition_values_from_function(num_players, value_fn)` calls `value_fn` on every coalition and returns the table `{coalition: score}`.

<details><summary>Hint</summary>

`itertools.combinations(range(num_players), size)` gives all groups of one size. Loop over the sizes from 0 to `num_players`, both included.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def all_coalitions(num_players: int) -> tuple[Coalition, ...]:
#     """Every subset of range(num_players) as a frozenset, ordered by size, from the empty one to the full one."""
#     raise NotImplementedError()


# def coalition_values_from_function(num_players: int, value_fn: Callable[[Coalition], float]) -> dict[Coalition, float]:
#     """The score table {coalition: value_fn(coalition)} over every coalition."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def all_coalitions(num_players: int) -> tuple[Coalition, ...]:
    """Every subset of range(num_players) as a frozenset, ordered by size, from the empty one to the full one."""
    return tuple(
        frozenset(group)
        for size in range(num_players + 1)
        for group in itertools.combinations(range(num_players), size)
    )


def coalition_values_from_function(num_players: int, value_fn: Callable[[Coalition], float]) -> dict[Coalition, float]:
    """The score table {coalition: value_fn(coalition)} over every coalition."""
    return {coalition: float(value_fn(coalition)) for coalition in all_coalitions(num_players)}
# END SOLUTION


# HIDE
if MAIN:
    tests.test_all_coalitions(all_coalitions)
    tests.test_coalition_values_from_function(coalition_values_from_function)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now measure the toy. Look down the list: can you tell what the memory does?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

toy_values = coalition_values_from_function(4, utils.toy_model_score)
nobody, everybody = frozenset(), frozenset(range(4))
total_change = toy_values[everybody] - toy_values[nobody]
for coalition, score in toy_values.items():
    print(f"{score:6.2f}   {utils.names_of(coalition)}")
print(f"\nFrom nobody to everybody the score changes by {total_change:.1f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_TABLE</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - two obvious ways to give credit

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

What does a component contribute? There are two experiments you would think of first:

- **On its own:** switch it on while everything else is off. `standalone_effects` returns $v(\{i\})-v(\varnothing)$ for every player $i$.
- **Leave one out:** switch it off in the complete model and see how much is lost, as in an ablation study. `leave_one_out_effects` returns $v(N)-v(N\setminus\{i\})$ for every player $i$.

Both return a tensor with one entry per player. Use `dtype=t.float64` for tensors of scores in this lesson, so that rounding errors stay tiny.

<details><summary>Hint</summary>

The full coalition is `frozenset(range(num_players))`, and `full - {player}` removes one player from it. Don't forget to subtract the empty coalition's score in `standalone_effects`: this toy scores 0.3 with everything off.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def standalone_effects(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
#     """v({i}) - v(nobody) for every player i. Shape (num_players,)."""
#     raise NotImplementedError()


# def leave_one_out_effects(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
#     """v(everybody) - v(everybody but i) for every player i. Shape (num_players,)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def standalone_effects(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
    """v({i}) - v(nobody) for every player i. Shape (num_players,)."""
    effects = [values[frozenset({player})] - values[frozenset()] for player in range(num_players)]
    return t.tensor(effects, dtype=t.float64)


def leave_one_out_effects(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
    """v(everybody) - v(everybody but i) for every player i. Shape (num_players,)."""
    full = frozenset(range(num_players))
    return t.tensor([values[full] - values[full - {player}] for player in range(num_players)], dtype=t.float64)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_standalone_effects(standalone_effects)
    tests.test_leave_one_out_effects(leave_one_out_effects)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** switching all four components on changes the score by 4.1. If each effect is that component's contribution, you'd hope the four of them add up to 4.1.
Will the four standalone effects add up to less than that, to exactly that, or to more? And the four leave-one-out effects?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

alone = standalone_effects(toy_values, num_players=4)
ablated = leave_one_out_effects(toy_values, num_players=4)
print("            on its own   leave one out")
for player, name in enumerate(PLAYER_NAMES):
    print(f"{name:<9}   {alone[player]:+10.1f}   {ablated[player]:+13.1f}")
print(f"{'sum':<9}   {alone.sum():+10.1f}   {ablated.sum():+13.1f}")
print(f"\nThe model's total change is {total_change:+.1f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_TWO</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Neither column accounts for the model. The standalone effects explain 1.1 of the 4.1 points, and the leave-one-out effects hand out 8.6 points of credit for the same 4.1.
Nothing is noisy here: the toy is deterministic and we measured every state. The two experiments just ask different questions, and neither question is "how should the 4.1 be shared?".

For three components the two columns at least agree that the component is good for the score. The memory is the exception: its two numbers don't even have the same sign.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - measure a component in every context

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

The two experiments differ in what else was switched on. We'll call the set of other components that are on the **context**. The standalone effect uses the empty context and leave-one-out uses the full one, but with four components there are eight contexts, so six are still unexplored.

Implement `marginal_effects`, which returns `{context: v(context + player) - v(context)}` for every context that doesn't contain `player`.

<details><summary>Hint</summary>

Loop over `all_coalitions(num_players)` and skip the coalitions that contain the player. For a frozenset, `context | {player}` adds a player.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def marginal_effects(values: Mapping[Coalition, float], num_players: int, player: int) -> dict[Coalition, float]:
#     """{context: v(context + player) - v(context)} over all 2**(num_players - 1) contexts without `player`."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def marginal_effects(values: Mapping[Coalition, float], num_players: int, player: int) -> dict[Coalition, float]:
    """{context: v(context + player) - v(context)} over all 2**(num_players - 1) contexts without `player`."""
    return {
        context: values[context | {player}] - values[context]
        for context in all_coalitions(num_players)
        if player not in context
    }
# END SOLUTION


# HIDE
if MAIN:
    tests.test_marginal_effects(marginal_effects)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the memory's effect is -0.2 when nobody else is on and +1.9 when everybody else is.
In how many of the eight contexts does it hurt? And which component makes the difference between hurting and helping: the input, the router or the readout? Then draw your eight numbers.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

memory = 1
memory_effects = marginal_effects(toy_values, num_players=4, player=memory)
utils.plot_context_heatmap(memory_effects, player=memory)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: [soln,st]
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/memory_contexts.png" width="720">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Read it row by row. With the input off, the memory hurts in all four contexts; with the input on, it helps in all four. So **the input alone decides the sign**.
Then compare the left half with the right half. The router doesn't take a side: it makes whatever the memory does stronger. A harmful memory gets worse (-0.2 to -0.8) and a helpful one gets better (+1.0 to +1.9).
If you averaged those two changes (-0.6 and +0.9) you would report that the router barely matters to the memory, and you would be wrong in every single context.
The readout makes no difference: its "off" and "on" columns are the same.

Here is a story that fits. The memory looks up what the input asks for, and the router passes on what the memory returns. Without a question the memory returns junk, and passing on junk is worse than keeping it quiet.
So far it's only a story. In Part 3 you'll take it apart and test it.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A model with switchable components is a cooperative game: a complete table of coalition scores.
- The two obvious measurements each look at a single context. Their credits don't add up to what the model does (1.1 and 8.6 instead of 4.1), and for the memory they disagree about the sign.
- "Harmful" and "essential" were both correct, each in its own corner of the heatmap. The memory has eight effects, and the input decides which half of them you see.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ One fair number
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Let the components arrive in a random order

Often you do need one number per component, for example to rank them. Here is an idea for a fair one.

Suppose the components arrive one at a time, and each is credited with the change in the score at the moment it arrives. Take two players $a$ and $b$ with $v(\varnothing)=0$, $v(\{a\})=1$, $v(\{b\})=0$ and $v(\{a,b\})=3$:

| arrival order | credit of $a$ | credit of $b$ | total |
|---|---|---|---|
| $a$, then $b$ | 1 | 2 | 3 |
| $b$, then $a$ | 3 | 0 | 3 |
| average | 2 | 1 | 3 |

In any one order the credits add up to the total change, because every step from nobody to everybody is credited to somebody. But a single order isn't fair: whoever arrives late collects the points the two make together.
So we average over all orders. That average is the **Shapley value**.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - average over arrival orders

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement two functions:

- `credits_in_order(values, ordering)` lets the players arrive in the given order and returns how much each one changes the score when it arrives. Entry `i` belongs to player `i`, wherever that player was in the queue.
- `permutation_shapley_values(values, num_players, orderings=None)` averages those credits over the orders in `orderings`, or over all $n!$ orders if none are given. An order that is listed twice counts twice.

<details><summary>Hint</summary>

Keep a frozenset of the players who are already there, starting empty. For each arrival, record the change in the score first, and add the player afterwards. `itertools.permutations(range(num_players))` gives all orders.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def credits_in_order(values: Mapping[Coalition, float], ordering: Sequence[int]) -> t.Tensor:
#     """How much each player changes the score when it arrives. Entry i belongs to player i. Shape (num_players,)."""
#     raise NotImplementedError()


# def permutation_shapley_values(
#     values: Mapping[Coalition, float], num_players: int, orderings: Sequence[Sequence[int]] | None = None
# ) -> t.Tensor:
#     """The average of `credits_in_order` over `orderings` (default: all n! orders). Shape (num_players,)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def credits_in_order(values: Mapping[Coalition, float], ordering: Sequence[int]) -> t.Tensor:
    """How much each player changes the score when it arrives. Entry i belongs to player i. Shape (num_players,)."""
    credits = t.zeros(len(ordering), dtype=t.float64)
    present = frozenset()
    for player in ordering:
        credits[player] = values[present | {player}] - values[present]
        present = present | {player}
    return credits


def permutation_shapley_values(
    values: Mapping[Coalition, float], num_players: int, orderings: Sequence[Sequence[int]] | None = None
) -> t.Tensor:
    """The average of `credits_in_order` over `orderings` (default: all n! orders). Shape (num_players,)."""
    if orderings is None:
        orderings = list(itertools.permutations(range(num_players)))
    return sum(credits_in_order(values, ordering) for ordering in orderings) / len(orderings)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_credits_in_order(credits_in_order)
    tests.test_permutation_shapley_values(permutation_shapley_values)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the memory hurts in four of its eight contexts and helps in the other four. What will its average over all 24 arrival orders be: below 0, between 0 and 0.5, between 0.5 and 1, or above 1?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

all_orderings = list(itertools.permutations(range(4)))
counts = Counter(round(credits_in_order(toy_values, order)[memory].item(), 1) for order in all_orderings)
print("The memory's credit when it arrives, over all 24 orders:")
for credit, count in sorted(counts.items()):
    print(f"  {credit:+.1f} in {count} orders")
fair = permutation_shapley_values(toy_values, num_players=4)
print(f"Average: {fair[memory]:+.2f}\n")
print("Shapley values:", {name: round(value, 2) for name, value in zip(PLAYER_NAMES, fair.tolist())})
print(f"Their sum: {fair.sum():.1f}, and the model's total change: {total_change:.1f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_ORDERS</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

In half of the orders (12 of 24) the memory hurts when it arrives, but it hurts by at most 0.8 and helps by up to 1.9, so the average comes out positive: 0.6.
The four Shapley values add up to exactly 4.1, the model's total change. Every single order already had that property, so the average has it too.

Look at the four possible credits again: -0.8, -0.2, 1.0 and 1.9. **The memory never contributes 0.6.** Its fair share is a number that you'd observe in no context at all.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Count the orders instead of listing them

With 20 components there are more than $10^{18}$ orders, but many of them tell you the same thing. What a player adds depends on *who* is already there and not on how they queued up. So we can group the orders by the context $S$ that player $i$ finds when it arrives:

$$\phi_i=\sum_{S\subseteq N\setminus\{i\}}w(|S|)\,\big(v(S\cup\{i\})-v(S)\big).$$

The weight $w(|S|)$ is the fraction of orders in which exactly the players in $S$ come before $i$. The sum runs over $2^{n-1}$ contexts, about half a million for 20 components.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - Shapley values from contexts

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

First implement `arrival_weight(context_size, num_players)`: the fraction of all $n!$ orders in which one particular set of `context_size` players arrives first, then our player, then everyone else. Work it out by counting the orders before you open the hint.

Then implement `exact_shapley_values`, the weighted sum of a player's `marginal_effects`, for every player. If a coalition is missing from the table it should raise an error and not guess a score.

<details><summary>Hint</summary>

The players who come before ours can be in any order among themselves, and so can the players who come after. How many players are in each of those two groups? `math.factorial` counts the orders of a group.

</details>

<details><summary>Hint 2</summary>

The $|S|$ players before can be arranged in $|S|!$ ways and the $n-|S|-1$ players after in $(n-|S|-1)!$ ways, so $w(|S|)=\frac{|S|!\,(n-|S|-1)!}{n!}$.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def arrival_weight(context_size: int, num_players: int) -> float:
#     """The fraction of orders in which one particular set of `context_size` players is exactly who came before."""
#     raise NotImplementedError()


# def exact_shapley_values(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
#     """Shapley values as weighted sums of marginal effects over contexts. Shape (num_players,)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def arrival_weight(context_size: int, num_players: int) -> float:
    """The fraction of orders in which one particular set of `context_size` players is exactly who came before."""
    before = math.factorial(context_size)
    after = math.factorial(num_players - context_size - 1)
    return before * after / math.factorial(num_players)


def exact_shapley_values(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
    """Shapley values as weighted sums of marginal effects over contexts. Shape (num_players,)."""
    credits = [
        sum(
            arrival_weight(len(context), num_players) * effect
            for context, effect in marginal_effects(values, num_players, player).items()
        )
        for player in range(num_players)
    ]
    return t.tensor(credits, dtype=t.float64)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_arrival_weight(arrival_weight)
    tests.test_exact_shapley_values(exact_shapley_values)
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

exact = exact_shapley_values(toy_values, num_players=4)
print("What the memory finds      effect   weight")
for context, effect in memory_effects.items():
    print(f"{utils.names_of(context):<25} {effect:+7.1f}   {arrival_weight(len(context), 4):6.3f}")
plain_mean = sum(memory_effects.values()) / len(memory_effects)
print(f"\nWeighted sum = {exact[memory]:.3f}, plain mean of the eight effects = {plain_mean:.3f}")
print(f"Largest difference from the average over orders, over all players: {(exact - fair).abs().max():.0e}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_WEIGHTS</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The two algorithms agree to rounding error, although they can go wrong in different ways.

The weights aren't equal. The memory is as likely to be first, second, third or last (1/4 each), and there is only one context with nobody in it and only one with everybody else in it, so those two get 1/4 each. The six contexts in the middle share the rest, 1/12 each.
So the two obvious measurements from Part 1 are the two contexts that Shapley weighs most, and together they are still only half of the story.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Three answers for one component

You now have three numbers for the memory: its effect on its own, its fair share, and its effect when ablated. We'll draw them against the eight effects they summarise.

We also need a control: a model in which the components don't interact. It has the same empty score and the same four standalone effects as the toy, and its score is always just the empty score plus the effects of whoever is on.

**Make a prediction first:** where will the control's three answers for the memory be? And in the toy, how close does the fair share come to any effect the memory really has?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

control_values = coalition_values_from_function(
    4, lambda active: toy_values[nobody] + sum(alone[player].item() for player in active)
)


def three_answers(values: Mapping[Coalition, float], player: int) -> dict[str, float]:
    """One component's standalone effect, Shapley value and leave-one-out effect."""
    return {
        "on its own": standalone_effects(values, num_players=4)[player].item(),
        "fair share": exact_shapley_values(values, num_players=4)[player].item(),
        "ablated": leave_one_out_effects(values, num_players=4)[player].item(),
    }


control_effects = marginal_effects(control_values, num_players=4, player=memory)
context_weights = {context: arrival_weight(len(context), 4) for context in memory_effects}
utils.plot_three_answers(
    memory_effects,
    three_answers(toy_values, memory),
    control_effects,
    three_answers(control_values, memory),
    context_weights,
    player=memory,
)
plt.show()
nearest = min(memory_effects.values(), key=lambda effect: abs(effect - exact[memory].item()))
print(f"The memory's fair share is {exact[memory]:+.1f}; the nearest effect it really has is {nearest:+.1f}")


# ! CELL TYPE: markdown
# ! FILTERS: [soln,st]
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/three_answers.png" width="1080">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_NEAREST</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

**One component is harmful (-0.2), useful (+0.6) or essential (+1.9), depending on the question you ask.** The two boxed cells of the heatmap are the first and the last answer: one corner each. The middle answer is the average of all eight cells, with the corners weighted most.

The bottom row shows that the interactions are what makes the question matter. Without them the memory has the same effect (-0.2) in all eight contexts, so all three answers coincide, and the disagreement above can't come from the baseline score or from how the methods are computed.

The fair share falls in a gap: there is no dot at 0.6, and the nearest one is 0.4 away. That's what an average of two very different behaviours looks like. If you are asked "how much of the 4.1 should the memory get?", 0.6 is a good answer. If you are asked "what will happen if I switch the memory on?", the heatmap is the answer, and 0.6 is right in no context.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why this average and not another one?

You could think of other rules. Here are five, and all of them look reasonable:

- **leave one out**, the ablation effects you know;
- **rescaled leave one out**: multiply those effects by one number, so that they add up to the total change;
- **equal split**: everybody gets the same share of the total change;
- **one fixed order**: let the players arrive once, in the order 0, 1, 2, 3;
- **plain mean**: average a player's effects over the contexts, every context with the same weight.

In 1953 Lloyd Shapley wrote down four properties that a fair rule should have, and proved that only one rule has all of them in every game. These properties, the **axioms**, are easy to turn into tests:

- **Adds up:** the credits sum to $v(N)-v(\varnothing)$. (The literature calls this *efficiency*.)
- **Dummy:** a player that never changes the score gets nothing.
- **Symmetry:** players that are interchangeable get the same credit.
- **Additivity:** if you add up two games, coalition by coalition, the credits add up too.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - test a rule for sharing credit

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `axiom_violations(credit_rule, game, other_game, num_players)`. A `credit_rule` is any function that is called as `credit_rule(values, num_players)` and returns one credit per player.
Return a dictionary with four numbers, each of them 0 for a rule that passes:

- `"adds up"`: the absolute difference between the sum of the credits in `game` and `game`'s total change;
- `"dummy"`: add a player (with index `num_players`) that never changes the score of `game`, and return the absolute credit that this player gets;
- `"symmetry"`: in the three-player game that scores 1 when all three are on and 0 otherwise, the largest credit minus the smallest one;
- `"additivity"`: the largest absolute difference, over the players, between the credits in the summed game and the sum of the credits in the two games.

<details><summary>Hint - the game with a dummy</summary>

The new table has `2**(num_players + 1)` entries. The score of a coalition is `game`'s score for the same coalition without the dummy: `game[coalition - {num_players}]`. Your `coalition_values_from_function` can build it.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def axiom_violations(
#     credit_rule: Callable[[Mapping[Coalition, float], int], t.Tensor],
#     game: Mapping[Coalition, float],
#     other_game: Mapping[Coalition, float],
#     num_players: int,
# ) -> dict[str, float]:
#     """How badly a credit rule breaks "adds up", "dummy", "symmetry" and "additivity" (0 means it passes)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def axiom_violations(
    credit_rule: Callable[[Mapping[Coalition, float], int], t.Tensor],
    game: Mapping[Coalition, float],
    other_game: Mapping[Coalition, float],
    num_players: int,
) -> dict[str, float]:
    """How badly a credit rule breaks "adds up", "dummy", "symmetry" and "additivity" (0 means it passes)."""
    credits = credit_rule(game, num_players)
    change = game[frozenset(range(num_players))] - game[frozenset()]

    with_dummy = coalition_values_from_function(num_players + 1, lambda active: game[active - {num_players}])
    dummy_credit = credit_rule(with_dummy, num_players + 1)[num_players]

    all_three = coalition_values_from_function(3, lambda active: len(active) == 3)
    twins = credit_rule(all_three, 3)

    summed_game = {coalition: game[coalition] + other_game[coalition] for coalition in game}
    gap = credit_rule(summed_game, num_players) - credits - credit_rule(other_game, num_players)

    return {
        "adds up": abs(credits.sum().item() - change),
        "dummy": abs(dummy_credit.item()),
        "symmetry": (twins.max() - twins.min()).item(),
        "additivity": gap.abs().max().item(),
    }
# END SOLUTION


# HIDE
if MAIN:
    tests.test_axiom_violations(axiom_violations)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now try the five rules and Shapley on the toy. For the additivity test we add a second game in which only the readout scores: 3 points when it is on.

**Make a prediction first:** "the credits add up" is the property people check most often. How many of the five other rules will pass it?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def equal_split(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
    change = values[frozenset(range(num_players))] - values[frozenset()]
    return t.full((num_players,), change / num_players, dtype=t.float64)


def rescaled_leave_one_out(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
    effects = leave_one_out_effects(values, num_players)
    change = values[frozenset(range(num_players))] - values[frozenset()]
    return effects * change / effects.sum()


def one_fixed_order(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
    return credits_in_order(values, range(num_players))


def plain_mean(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
    effects = [list(marginal_effects(values, num_players, player).values()) for player in range(num_players)]
    return t.tensor(effects, dtype=t.float64).mean(-1)


rules = {
    "leave one out": leave_one_out_effects,
    "rescaled leave one out": rescaled_leave_one_out,
    "equal split": equal_split,
    "one fixed order": one_fixed_order,
    "plain mean": plain_mean,
    "Shapley": exact_shapley_values,
}
readout_only = coalition_values_from_function(4, lambda active: 3.0 * (3 in active))
print(f"{'violation of':<24}{'adds up':>10}{'dummy':>10}{'symmetry':>10}{'additivity':>12}    the memory's credit")
for name, rule in rules.items():
    report = axiom_violations(rule, toy_values, readout_only, num_players=4)
    cells = ["ok" if violation < 1e-9 else f"{violation:.2f}" for violation in report.values()]
    credit = rule(toy_values, 4)[memory]
    print(f"{name:<24}{cells[0]:>10}{cells[1]:>10}{cells[2]:>10}{cells[3]:>12}    {credit:+.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_AXIOMS</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Three of the five wrong rules pass "adds up", so a set of credits that sums to the right total can still be a bad explanation. The equal split didn't even look at which component does what.

Every wrong rule fails exactly one test, and each of the four tests catches a rule that the other three let through:

- The equal split pays 0.82 to a component that does nothing.
- One fixed order gives the whole point to whoever arrives last in a game where all three are needed equally.
- Rescaling leave-one-out is the subtle one. Add 3 points that only the readout earns, and its rescaled credit grows by 1.03 less than that, because the points are smeared over the other components.

Passing on these games doesn't prove that a rule is fair, just as passing a unit test doesn't prove that code is correct. Shapley's theorem supplies the proof: no other rule passes all four in *every* game.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- The Shapley value is a component's effect averaged over all arrival orders, which is the same as a weighted sum over contexts.
- The memory's fair share is 0.6. It's a good answer to "how should we split the 4.1?" and a bad one to "what does the memory do?", because the memory has that effect in no context.
- Without interactions, standalone, Shapley and leave-one-out credit are the same number.
- Credits that add up are not enough. Each axiom rules out a mistake that the other three miss.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Where the sign comes from
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What a group adds

The heatmap told you *when* the memory helps. To see *why*, split each score into what every group of components adds beyond its smaller groups.

Go back to the two players from Part 2: $v(\varnothing)=0$, $v(\{a\})=1$, $v(\{b\})=0$, $v(\{a,b\})=3$. Player $a$ alone is worth 1 and $b$ alone is worth 0, but together they score 3. Two of the three points show up only when both are there, so they belong to the *pair*.
We call this extra the **dividend** $d$ of the group: $d(\{a\})=1$, $d(\{b\})=0$ and $d(\{a,b\})=2$.

For any group $T$, take its score and subtract the empty score and the dividends of all the smaller groups inside it. What is left is new, and it belongs to $T$ as a whole:

$$d(T)=v(T)-v(\varnothing)-\sum_{\varnothing\neq S\subsetneq T}d(S).$$

A negative dividend is possible too: two components that get in each other's way, or do the same job, score less together than their parts suggest.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - recover the interactions

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `dividends_from_game`, which returns the dividend of every nonempty coalition, including the ones that are zero.

<details><summary>Hint</summary>

Go through the coalitions from small to large (`all_coalitions` already gives you that order) and store each dividend in a dictionary. By the time you get to a group, the dividends of all its proper subsets are in there. For frozensets, `smaller < group` is true exactly when `smaller` is a proper subset.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def dividends_from_game(values: Mapping[Coalition, float], num_players: int) -> dict[Coalition, float]:
#     """What each nonempty coalition adds beyond the empty score and the dividends of its proper subsets."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def dividends_from_game(values: Mapping[Coalition, float], num_players: int) -> dict[Coalition, float]:
    """What each nonempty coalition adds beyond the empty score and the dividends of its proper subsets."""
    dividends = {}
    for group in all_coalitions(num_players):
        if group:
            already_explained = sum(dividend for smaller, dividend in dividends.items() if smaller < group)
            dividends[group] = values[group] - values[frozenset()] - already_explained
    return dividends
# END SOLUTION


# HIDE
if MAIN:
    tests.test_dividends_from_game(dividends_from_game)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the toy has 15 nonempty groups of components. In the heatmap the readout made no difference to the memory's effect. What does that tell you about the groups that contain both of them? And how many of the 15 dividends do you expect to be nonzero?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

toy_dividends = dividends_from_game(toy_values, num_players=4)
nonzero = {group: dividend for group, dividend in toy_dividends.items() if abs(dividend) > 1e-9}
print(f"{len(nonzero)} of the {len(toy_dividends)} dividends are nonzero:")
for group, dividend in nonzero.items():
    print(f"  {dividend:+.1f}   {utils.names_of(group)}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_DIVIDENDS</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

You've recovered the toy's scoring rule from its 16 scores: four direct effects and four interactions. Now open `utils.py` and compare your list with the code of `toy_model_score`.

All four groups that contain both the memory and the readout have a dividend of zero, which is why the readout columns of the heatmap were the same.

Four of the dividends involve the memory: its own -0.2, a pair with the input (+1.2), a pair with the router (-0.6) and a triple with both (+1.5). Every cell of the heatmap is the sum of the ones whose other members are present.
With the router but no input, that's -0.2 - 0.6 = -0.8. With both, it's -0.2 + 1.2 - 0.6 + 1.5 = 1.9.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build a game from dividends, and share them out

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement the way back, and a shortcut to the Shapley values:

- `game_from_dividends(num_players, dividends, baseline)` builds the score table: a coalition scores the baseline (the empty score) plus every dividend whose group is completely inside the coalition. Groups that aren't in `dividends` count as zero.
- `shapley_from_dividends(num_players, dividends)` needs no scores and no orders. By symmetry, the members of a group should share the group's dividend equally, and by additivity a player's credit is the sum of its shares.

<details><summary>Hint</summary>

`group <= coalition` is true when every member of `group` is in `coalition`.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def game_from_dividends(
#     num_players: int, dividends: Mapping[Coalition, float], baseline: float = 0.0
# ) -> dict[Coalition, float]:
#     """The score table: the baseline plus every dividend whose group is contained in the coalition."""
#     raise NotImplementedError()


# def shapley_from_dividends(num_players: int, dividends: Mapping[Coalition, float]) -> t.Tensor:
#     """Shapley values: each dividend is shared equally among the members of its group. Shape (num_players,)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def game_from_dividends(
    num_players: int, dividends: Mapping[Coalition, float], baseline: float = 0.0
) -> dict[Coalition, float]:
    """The score table: the baseline plus every dividend whose group is contained in the coalition."""
    return coalition_values_from_function(
        num_players,
        lambda coalition: baseline + sum(dividend for group, dividend in dividends.items() if group <= coalition),
    )


def shapley_from_dividends(num_players: int, dividends: Mapping[Coalition, float]) -> t.Tensor:
    """Shapley values: each dividend is shared equally among the members of its group. Shape (num_players,)."""
    credits = t.zeros(num_players, dtype=t.float64)
    for group, dividend in dividends.items():
        for player in group:
            credits[player] += dividend / len(group)
    return credits
# END SOLUTION


# HIDE
if MAIN:
    tests.test_game_from_dividends(game_from_dividends)
    tests.test_shapley_from_dividends(shapley_from_dividends)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The three answers of Part 2 turn out to be three ways to pay out the same four dividends.

**Make a prediction first:** Shapley pays the memory half of the +1.2 that it earns together with the input. How much of that 1.2 does leave-one-out pay it, and how much does the standalone effect?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rebuilt = game_from_dividends(4, toy_dividends, baseline=toy_values[nobody])
rebuild_error = max(abs(rebuilt[coalition] - toy_values[coalition]) for coalition in toy_values)
print(f"Largest error of the scores rebuilt from the dividends: {rebuild_error:.0e}")
print(f"Largest error of the shared-out dividends against Shapley: {(shapley_from_dividends(4, toy_dividends) - exact).abs().max():.0e}\n")

print(f"{'what the memory gets from':<30}{'on its own':>12}{'fair share':>12}{'ablated':>10}")
totals = t.zeros(3, dtype=t.float64)
for group, dividend in nonzero.items():
    if memory in group:
        payments = t.tensor([dividend if len(group) == 1 else 0.0, dividend / len(group), dividend], dtype=t.float64)
        totals += payments
        label = f"{dividend:+.1f}  {utils.names_of(group)}"
        print(f"{label:<30}{payments[0]:>+12.1f}{payments[1]:>+12.1f}{payments[2]:>+10.1f}")
print(f"{'total':<30}{totals[0]:>+12.1f}{totals[1]:>+12.1f}{totals[2]:>+10.1f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_BILL</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

- On its own, the memory gets only its own dividend. Everything it does together with others is invisible.
- Ablated, it takes *every* dividend it's involved in along with it, and gets the full amount of each.
- Shapley pays it its share: a half of each pair and a third of the triple.

This also explains the 8.6 from Part 1. Leave-one-out pays a group's dividend in full to each of its members, so it pays a pair twice and a triple three times, while the model earned it once.
The surplus is (members - 1) times the dividend, summed over the groups: 1.2 - 0.6 + 0.9 + 2 × 1.5 = 4.5, and 4.1 + 4.5 = 8.6.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Test the explanation

Remember the story from Part 1: the memory looks up what the input asks for. The dividends seem to agree, since the memory's largest pair dividend is the one with the input (+1.2). So here's a claim we can test:

> The memory helps because of its interaction with the input.

If that's all there is to it, then a model without this one interaction should have a memory that never helps. We can build that model.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - knock out interactions

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `knock_out`: return the score table of the same game with the dividends of the given groups set to zero. All other dividends and the empty score stay as they were, and the table that was passed in must not change.

Removing the interaction of a pair is a different intervention from removing one of its members: both components stay, only what they do *together as a pair* is gone. A larger group that contains the pair keeps its own dividend.

<details><summary>Hint</summary>

You have all the parts: turn the scores into dividends, drop the ones that should go, and build the game again.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def knock_out(
#     values: Mapping[Coalition, float], num_players: int, interactions: Sequence[Coalition]
# ) -> dict[Coalition, float]:
#     """The score table of the same game with the dividends of the groups in `interactions` set to zero."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def knock_out(
    values: Mapping[Coalition, float], num_players: int, interactions: Sequence[Coalition]
) -> dict[Coalition, float]:
    """The score table of the same game with the dividends of the groups in `interactions` set to zero."""
    dividends = dividends_from_game(values, num_players)
    kept = {group: dividend for group, dividend in dividends.items() if group not in interactions}
    return game_from_dividends(num_players, kept, baseline=values[frozenset()])
# END SOLUTION


# HIDE
if MAIN:
    tests.test_knock_out(knock_out)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We'll compare five models: the toy; a control without the router-readout pair, which doesn't involve the memory; the toy without the input-memory pair; without the triple of input, memory and router; and without both.

**Make a prediction first:** without the input-memory pair, in how many of its eight contexts will the memory still help? And what will its fair share be?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pair, triple = frozenset({0, 1}), frozenset({0, 1, 2})
cases = {
    "The toy": [],
    "Control: without router-readout": [frozenset({2, 3})],
    "Without input-memory": [pair],
    "Without the triple": [triple],
    "Without both": [pair, triple],
}
panels = {}
for name, interactions in cases.items():
    changed = knock_out(toy_values, 4, interactions)
    effects = marginal_effects(changed, num_players=4, player=memory)
    helps = sum(effect > 1e-9 for effect in effects.values())
    share = exact_shapley_values(changed, num_players=4)[memory].item()
    panels[f"{name}: helps in {helps} of 8, fair share {utils.signed(share)}"] = effects
utils.plot_knock_outs(panels, player=memory)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: [soln,st]
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/knock_outs.png" width="1060">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

**The claim fails.** Without the input-memory pair the memory still helps in two contexts, the ones where the input *and* the router are on: the triple (+1.5) is big enough to pull it above zero there.
Without the triple it still helps in all four of its old contexts, though less when the router is on (+0.4). It stops helping only when both interactions are gone.
So the input does decide the sign, but it does so through two routes: directly with the memory, and together with the memory and the router. Either one is enough to turn the memory positive somewhere.
The control behaves as a control should: every cell is the same as in the toy.

Now look at the fair share without the input-memory pair. It's 0.0, and yet there is no context in which the memory does nothing: it costs up to 0.8 and adds up to 0.7. The effects happen to cancel in the average.
**A Shapley value of zero doesn't mean that a component is unused.** The dummy axiom only works in one direction: a component that does nothing gets zero, but zero credit can also hide a component that does a lot.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - change the model

Pick a component with `PLAY_PLAYER`, and add or overwrite dividends with `PLAY_CHANGES`. The bottom row shows the same model without its interactions. Some things to try:

- Leave `PLAY_CHANGES` empty and look at all four components. Whose effect changes sign, apart from the memory's?
- Set the memory-router pair to +0.6 with `{frozenset({1, 2}): 0.6}` and `PLAY_PLAYER = 1`. Which cells change?
- Build a model in which leave-one-out calls the memory essential (+0.8 or more) while its fair share is negative.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_PLAYER = 2  # 0 input, 1 memory, 2 router, 3 readout
PLAY_CHANGES = {}  # for example {frozenset({1, 2}): 0.6}

play_dividends = toy_dividends | PLAY_CHANGES
play_values = game_from_dividends(4, play_dividends, baseline=toy_values[nobody])
play_direct = {group: dividend for group, dividend in play_dividends.items() if len(group) == 1}
play_control = game_from_dividends(4, play_direct, baseline=toy_values[nobody])
utils.plot_three_answers(
    marginal_effects(play_values, num_players=4, player=PLAY_PLAYER),
    three_answers(play_values, PLAY_PLAYER),
    marginal_effects(play_control, num_players=4, player=PLAY_PLAYER),
    three_answers(play_control, PLAY_PLAYER),
    {context: arrival_weight(len(context), 4) for context in all_coalitions(4) if PLAY_PLAYER not in context},
    player=PLAY_PLAYER,
)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: [soln,st]
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/play_router.png" width="1080">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>What we saw</summary>

The router has a sign change as well: it costs 0.2 in the one context where only the memory is on, and helps in the other seven. The input and the readout never hurt.

For the last challenge, make the memory's own dividend more negative: with `{frozenset({1}): -1.2}` it is worth -1.2 on its own, its fair share is -0.4, and ablating it still costs 0.9.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- A group's dividend is what it adds beyond its smaller groups. The 16 scores of the toy reduce to four direct effects and four interactions, and you recovered all of them from the outside.
- Standalone, Shapley and leave-one-out credit pay out the same dividends in different ways: only your own, your share of each, or all of each.
- Knocking out the interaction that looked responsible didn't remove the memory's help. The input makes the memory useful through two interactions.
- A fair share of zero can hide a component that changes the score in every context.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Spend fewer orders
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One order pays the last member

With four components you can afford all 24 orders. With 20 you can't, so in practice Shapley values are averaged over a *sample* of orders. What does that cost?

It helps to look at what a single order does with a dividend. A group's dividend appears in the score at the moment the group is complete, which is when its *last* member arrives. So one order pays the whole dividend to the member that comes last, and nothing to the others.
In the order readout, memory, input, router, for example, the pair input-memory is completed by the input, so the input gets all of the +1.2. The router then completes the triple and gets all of the +1.5.

Averaged over a sample of orders, a member gets the dividend times the fraction of orders in which it was the last of its group. The fair share of a group with $k$ members is $1/k$ each. This gives you a way to judge a sample before you look at a single score.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - check whether a sample of orders is balanced

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement two functions:

- `last_arrival_shares(orderings, group)` returns `{player: fraction of orders in which this player arrives last among the group}` for every member of the group, also for members that are never last. Players outside the group don't matter.
- `is_balanced(orderings, groups)` returns `True` if in *every* group all members have the same share.

<details><summary>Hint</summary>

For a tuple, `ordering.index(player)` is the player's place in the queue, so `max(group, key=ordering.index)` is the member that arrives last. Compare fractions with a small tolerance, such as `1e-9`.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def last_arrival_shares(orderings: Sequence[tuple[int, ...]], group: Coalition) -> dict[int, float]:
#     """For each member of `group`, the fraction of orders in which it arrives last among the group."""
#     raise NotImplementedError()


# def is_balanced(orderings: Sequence[tuple[int, ...]], groups: Sequence[Coalition]) -> bool:
#     """Whether, in every group, all members arrive last equally often."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def last_arrival_shares(orderings: Sequence[tuple[int, ...]], group: Coalition) -> dict[int, float]:
    """For each member of `group`, the fraction of orders in which it arrives last among the group."""
    last = [max(group, key=ordering.index) for ordering in orderings]
    return {player: last.count(player) / len(orderings) for player in group}


def is_balanced(orderings: Sequence[tuple[int, ...]], groups: Sequence[Coalition]) -> bool:
    """Whether, in every group, all members arrive last equally often."""
    for group in groups:
        shares = last_arrival_shares(orderings, group).values()
        if max(shares) - min(shares) > 1e-9:
            return False
    return True
# END SOLUTION


# HIDE
if MAIN:
    tests.test_last_arrival_shares(last_arrival_shares)
    tests.test_is_balanced(is_balanced)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - find a balanced sample

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `find_balanced_orderings`, which draws random sets of `num_orderings` *different* orders until one is balanced for all `groups`, and returns it. If no set is balanced after `max_tries` tries, raise a `ValueError`.

Notice what this function doesn't get to see: the scores. It only knows which groups matter.

<details><summary>Hint</summary>

Make a list of all orders with `itertools.permutations`. `random.Random(seed).sample(orders, num_orderings)` draws different entries from a list.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def find_balanced_orderings(
#     groups: Sequence[Coalition], num_players: int, num_orderings: int, seed: int = 0, max_tries: int = 100_000
# ) -> list[tuple[int, ...]]:
#     """A random set of `num_orderings` different orders that is balanced for every group in `groups`."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def find_balanced_orderings(
    groups: Sequence[Coalition], num_players: int, num_orderings: int, seed: int = 0, max_tries: int = 100_000
) -> list[tuple[int, ...]]:
    """A random set of `num_orderings` different orders that is balanced for every group in `groups`."""
    rng = random.Random(seed)
    orders = list(itertools.permutations(range(num_players)))
    for _ in range(max_tries):
        sample = rng.sample(orders, num_orderings)
        if is_balanced(sample, groups):
            return sample
    raise ValueError(f"No balanced set of {num_orderings} orders in {max_tries} tries.")
# END SOLUTION


# HIDE
if MAIN:
    tests.test_find_balanced_orderings(find_balanced_orderings)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now a fair comparison: for each sample size we draw 2,000 random sets of different orders and measure the largest error of any component's credit. Then we put your balanced set of six next to them.

**Make a prediction first:** six is a quarter of all 24 orders. How large will the error of a typical random set of six be, and how large the error of your balanced six? (The memory's fair share is 0.6, for scale.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

interacting = [group for group in nonzero if len(group) > 1]
balanced_six = find_balanced_orderings(interacting, num_players=4, num_orderings=6, seed=0)
print("Your balanced six:", balanced_six)


def sample_error(values: Mapping[Coalition, float], orderings: Sequence[tuple[int, ...]]) -> float:
    """The largest error of any component's credit when averaging over these orders only."""
    estimate = permutation_shapley_values(values, 4, orderings)
    return (estimate - exact_shapley_values(values, 4)).abs().max().item()


def random_set_errors(values: Mapping[Coalition, float], num_orderings: int, num_sets: int = 2_000) -> t.Tensor:
    """`sample_error` of many random sets of different orders. Shape (num_sets,)."""
    credits = t.stack([credits_in_order(values, order) for order in all_orderings])  # (24, 4)
    generator = t.Generator().manual_seed(num_orderings)
    chosen = t.rand(num_sets, 24, generator=generator).argsort(-1)[:, :num_orderings]
    return (credits[chosen].mean(1) - credits.mean(0)).abs().amax(-1)


sizes = [2, 4, 6, 8, 12, 16, 20, 24]
random_errors = {size: random_set_errors(toy_values, size) for size in sizes}
print(f"Random sets of six: median error {random_errors[6].median():.2f}")
print(f"The balanced six:   error {sample_error(toy_values, balanced_six):.0e}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_SAMPLE</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

A typical random set of six orders gets some component wrong by about 0.45, which is most of the memory's 0.6. The balanced six are **exact**, with a quarter of the work.
And `find_balanced_orderings` never saw a score. It only made sure that in each of the four interacting groups everyone comes last equally often, so that every dividend is shared as Shapley would share it.

Your set may contain other orders than ours. There are 134,596 ways to choose six of the 24 orders, and 2,532 of them (about 1 in 53) are balanced for these four groups.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Break it

An exact answer for a quarter of the price sounds too good, so let's look for a game where it fails. The argument needs every group with a dividend to be balanced. What about an interaction between all four components?

We'll add one, with a dividend of +2.0. Keep in mind what balance would mean for it: in six orders, each of the *four* components would have to come last equally often.

**Make a prediction first:** will your balanced six still be exact in this game? If not, what is the smallest number of orders that could be? (Then look at the second star in the figure: a set of 12 that we chose by a simple rule, the orders you can reach from 0, 1, 2, 3 with an even number of swaps.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fourway_values = game_from_dividends(4, toy_dividends | {everybody: 2.0}, baseline=toy_values[nobody])


def is_even(ordering: tuple[int, ...]) -> bool:
    """Whether an even number of pairs is out of order, i.e. an even number of swaps leads here from (0, 1, 2, 3)."""
    return sum(a > b for a, b in itertools.combinations(ordering, 2)) % 2 == 0


even_orderings = [order for order in all_orderings if is_even(order)]
every_group = [group for group in all_coalitions(4) if group]
print("Balanced for all 15 groups?   six:", is_balanced(balanced_six, every_group), "  even 12:", is_balanced(even_orderings, every_group))

games = {"The toy": toy_values, "With a four-way interaction": fourway_values}
stars = {
    title: {
        "your balanced six": (6, sample_error(values, balanced_six)),
        "the 12 even orders": (12, sample_error(values, even_orderings)),
    }
    for title, values in games.items()
}
fourway_errors = {size: random_set_errors(fourway_values, size) for size in sizes}
utils.plot_sampling_errors(sizes, {"The toy": random_errors, "With a four-way interaction": fourway_errors}, stars)
plt.show()
print(f"Balanced six with the four-way interaction: error {stars['With a four-way interaction']['your balanced six'][1]:.2f}")

generator = t.Generator().manual_seed(0)
random_games = [
    dict(zip(all_coalitions(4), t.randn(16, generator=generator, dtype=t.float64).tolist())) for _ in range(200)
]
print(f"Largest error of the 12 even orders over 200 random games: {max(sample_error(g, even_orderings) for g in random_games):.0e}")
print(f"Median error of the balanced six over the same games: {t.tensor([sample_error(g, balanced_six) for g in random_games]).median():.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: [soln,st]
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/sampling_errors.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_BREAK</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

On the left, random sampling closes in on the answer slowly, and your six orders sit at zero. On the right, one new interaction is enough to break them: FILL_PROSE_BREAK.
Six orders can't be balanced for a group of four, because 6 isn't divisible by 4.

A set that is balanced for *every* group of four players has to be divisible by 2, 3 and 4, so it needs at least 12 orders. The 12 even orders manage it. They are exact on the toy, with the four-way interaction, and on 200 games with completely random scores.

So balance is a real saving, but it isn't free. The six orders worked because you knew which groups interact, and you knew that because you had measured all 16 states.
On a real model you'd have to assume it, for example "no interactions of four or more components", and nothing in the credits would tell you that the assumption is wrong: the six orders' credits still add up perfectly.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- One arrival order pays each dividend to the last member of its group. A sample of orders is exact if, in every interacting group, all members come last equally often.
- That check looks only at the orders and the groups. Six balanced orders gave exact Shapley values on the toy, where a typical random six is off by 0.45.
- The same six fail as soon as all four components interact. For exact credit in every four-player game you need at least 12 orders.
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
You've measured a toy model in all of its states, shared out its credit, explained where the memory's sign comes from and found a cheap sample of orders. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. All five can be worked out on paper; try that before you run anything.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one setting beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing; a ranking earns one point for each pair of runs you order correctly. There are 16 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson. For the toy you found these dividends: input +0.8, memory -0.2, router +0.4, readout +0.1, input-memory +1.2, memory-router -0.6, router-readout +0.9 and input-memory-router +1.5.
The Shapley values were 1.9, 0.6, 1.05 and 0.55 (input, memory, router, readout), and the four leave-one-out effects summed to 8.6, which is 4.5 more than the model's total change of 4.1.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Everybody together &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** The four leave-one-out effects of the toy sum to 4.5 more than the model's total change. We'll call this difference the surplus.

**This question changes.** The model gets one more interaction: a dividend of +1.0 for all four components together.

```diff
- values = toy_values
+ values = game_from_dividends(4, toy_dividends | {everybody: 1.0}, baseline=0.3)
  leave_one_out_effects(values, num_players=4).sum() - (values[everybody] - values[nobody])
```

**What is the surplus now?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 4.5 | 4.5 to 5.25 | 5.25 to 6.5 | 6.5 to 8 | 8 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. The triple turns against you &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** The memory helps in four of its eight contexts, the ones where the input is on.

**This question changes.** The triple of input, memory and router gets the opposite sign: its dividend is -1.5 instead of +1.5.

```diff
- marginal_effects(toy_values, num_players=4, player=1)
+ flipped = game_from_dividends(4, toy_dividends | {frozenset({0, 1, 2}): -1.5}, baseline=0.3)
+ marginal_effects(flipped, num_players=4, player=1)
```

**In how many of its eight contexts does the memory help (effect above zero)?**

| a | b | c | d | e |
|---|---|---|---|---|
| 0 | 1 | 2 or 3 | 4 or 5 | 6 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. A new partner &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 6 points

**From the lesson.** The Shapley values of the toy are 1.9 for the input, 0.6 for the memory, 1.05 for the router and 0.55 for the readout.

**This question changes.** The memory and the readout start to work together: that pair gets a dividend of +1.0.

```diff
- exact_shapley_values(toy_values, num_players=4)
+ partners = game_from_dividends(4, toy_dividends | {frozenset({1, 3}): 1.0}, baseline=0.3)
+ exact_shapley_values(partners, num_players=4)
```

**Rank the four components by Shapley value, lowest to highest**, writing e.g. `C < B = A`, with `=` for two within 0.02 of each other. They are **A** input, **B** memory, **C** router and **D** readout.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. There and back &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** Your six balanced orders gave exact Shapley values for the toy.

**This question changes.** Only two orders: 0, 1, 2, 3 and the same order backwards.

```diff
- permutation_shapley_values(toy_values, 4, balanced_six)
+ permutation_shapley_values(toy_values, 4, [(0, 1, 2, 3), (3, 2, 1, 0)])
```

**What is the largest error of any component's credit?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.2 | 0.2 to 0.3 | 0.3 to 0.45 | 0.45 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A backup memory &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The memory's Shapley value is 0.6, and ablating it costs 1.9.

**This question changes.** The model gets a fifth component, number 4: an exact copy of the memory. The score only asks whether *at least one* of the two copies is on. Ablating either copy now costs nothing, because the other one takes over.

```diff
- toy_values = coalition_values_from_function(4, utils.toy_model_score)
+ def with_backup(active):  # the copy (4) counts as the memory (1)
+     return utils.toy_model_score({1 if player == 4 else player for player in active})
+ backup_values = coalition_values_from_function(5, with_backup)
- exact_shapley_values(toy_values, num_players=4)[1]
+ exact_shapley_values(backup_values, num_players=5)[1]
```

**What is the Shapley value of the original memory now?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.2 | 0.2 to 0.4 | 0.4 to 0.8 | 0.8 or more |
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
# ! TAGS: [main]

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "C < B = A < D", from lowest to highest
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
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz({
    "Q1": Interval("d", points=2),
    "Q2": Interval("c", points=2),
    "Q3": Ranking("C = D < B < A"),
    "Q4": Interval("e", points=3),
    "Q5": Interval("b", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: everybody together</summary>

The surplus is **7.5**, up from 4.5.

**Answer: d.**

**The mental model.** Leave-one-out pays a dividend in full to every member of its group, and the model earned it once. For a group of four that's 4 payments of 1.0 against 1.0 earned, so the surplus grows by 3 × 1.0.
The bigger the group, the worse the overcount: (members - 1) times the dividend.

If you chose e, you counted four payments and forgot that one of them is legitimate. If you chose c, you treated the new group like a pair.
</details>

<details>
<summary>Reveal - Q2: the triple turns against you</summary>

The memory helps in **2** of its 8 contexts: input on and router off, with the readout on or off.

**Answer: c.**

**The mental model.** Add up the dividends whose other members are present. With only the input, that's -0.2 + 1.2 = +1.0, as before. With the input and the router, it's -0.2 + 1.2 - 0.6 - 1.5 = -1.1: the router now turns the memory against the model.
Without the input nothing changed, and the memory hurt there already.

Here all three summaries are negative: -0.2 on its own, a fair share of -0.4 and -1.1 when ablated. None of them would tell you that there are two contexts where the memory adds a full point.

If you chose a, you probably trusted a summary. If you chose d, you assumed that the input alone still decides the sign.
</details>

<details>
<summary>Reveal - Q3: a new partner</summary>

The Shapley values are **input 1.9, memory 1.1, router 1.05 and readout 1.05**.

**Answer: C = D < B < A.**

**The mental model.** A dividend is shared equally among the members of its group and touches nobody else. The memory and the readout each gain 0.5, which lifts the readout from 0.55 to a tie with the router and the memory from 0.6 to just above both.

If you put the readout above the router, you paid it the whole dividend, as leave-one-out would. If you moved the router or the input, look again at the axioms: by additivity, the new pair is a game of its own in which those two are dummies.
</details>

<details>
<summary>Reveal - Q4: there and back</summary>

The largest error is **0.5**, for the memory: it gets 0.1 instead of 0.6. The input and the router are off by 0.25 each, and the readout is exact.

**Answer: e.**

**The mental model.** Going there and back, each member of a *pair* comes last exactly once, so all pairs are shared correctly, whatever the order is. In a *triple* the two ends of the queue each come last once, and the member in the middle never does.
Here that's the memory, and it misses its third of 1.5, which is 0.5. The two others get a half instead of a third.
Any order paired with its reverse has the same problem: somebody is always in the middle.

This is a useful trick all the same. If a model has only direct effects and pairs, two orders are enough for exact Shapley values, however many components there are. That's why [SHAP's permutation explainer](https://shap.readthedocs.io/en/latest/generated/shap.PermutationExplainer.html) runs every sampled order forwards and backwards.

If you chose a, you remembered that reversing cancels something, but it cancels only in the pairs. If you chose c, you found the error of the two ends and not that of the middle.
</details>

<details>
<summary>Reveal - Q5: a backup memory</summary>

Each copy gets **0.125**. Together the two copies get 0.25, less than half of what the single memory got.

**Answer: b.**

**The mental model.** Half of 0.6 would be 0.3, so where did the rest go? A copy changes the score only if it arrives *before* the other copy; after that it's redundant. Arriving first of the two means arriving early, and early on the memory's partners are often not there yet.
Those are the contexts in which the memory hurts. The one context in which it was worth most, with everybody else present, is now worth nothing to either copy.
The credit that the memories lose goes to the partners who usually complete the group: the input rises from 1.9 to 2.225 and the router from 1.05 to 1.075.

And leave-one-out gives both copies exactly 0. In a network with backup components, single ablations can call every copy useless, even though switching off both of them would cost 1.9.

If you chose a, you followed the ablation. If you chose c, you split the old credit in two.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

All five questions are instant to check. Paste the changed call from any diff into a cell, or go one step further. What happens to the memory's share with a second backup? Is there any order that gives a smaller error than ours when you pair it with its own reverse?

```python
pair_errors = {order: sample_error(toy_values, [order, order[::-1]]) for order in all_orderings}
print(min(pair_errors.values()), max(pair_errors.values()))
```

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which recomputes all the key runs and draws the figure below. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


def surplus(values: Mapping[Coalition, float]) -> float:
    """The sum of the leave-one-out effects minus the model's total change."""
    return leave_one_out_effects(values, num_players=4).sum().item() - (values[everybody] - values[nobody])


def with_backup(active: Coalition) -> float:
    """The toy's score when component 4 is an exact copy of the memory (1)."""
    return utils.toy_model_score({1 if player == 4 else player for player in active})


baseline = toy_values[nobody]
q1_value = surplus(game_from_dividends(4, toy_dividends | {everybody: 1.0}, baseline))
flipped = game_from_dividends(4, toy_dividends | {triple: -1.5}, baseline)
q2_value = sum(effect > 1e-9 for effect in marginal_effects(flipped, num_players=4, player=memory).values())
partners = game_from_dividends(4, toy_dividends | {frozenset({1, 3}): 1.0}, baseline)
q3_values = dict(zip("ABCD", exact_shapley_values(partners, num_players=4).tolist()))
there_and_back = permutation_shapley_values(toy_values, 4, [(0, 1, 2, 3), (3, 2, 1, 0)])
q4_value = (there_and_back - exact).abs().max().item()
backup_values = coalition_values_from_function(5, with_backup)
backup_shapley = exact_shapley_values(backup_values, num_players=5)
q5_value = backup_shapley[memory].item()

print(f"Q1: surplus {surplus(toy_values):.2f} before, {q1_value:.2f} with the four-way interaction")
print(f"Q2: helps in {q2_value} of 8;", {name: round(value, 2) for name, value in three_answers(flipped, memory).items()})
print("Q3:", {f"{letter} {name}": round(value, 3) for (letter, value), name in zip(q3_values.items(), PLAYER_NAMES)})
print("Q4: errors per component", [round(error, 3) for error in (there_and_back - exact).tolist()])
print("Q5: Shapley values with a backup", [round(value, 3) for value in backup_shapley.tolist()])
print("    leave-one-out with a backup ", [round(value, 3) for value in leave_one_out_effects(backup_values, 5).tolist()])
utils.plot_quiz_runs(
    {
        "Q1: leave-one-out surplus": {"the toy": surplus(toy_values), "*plus a four-way +1.0": q1_value},
        "Q2: contexts where the memory helps": {"the toy": 4, "*triple at -1.5": q2_value},
        "Q3: Shapley values, new pair": {f"*{name}": value for name, value in zip(PLAYER_NAMES, q3_values.values())},
        "Q4: largest error": {"balanced six": sample_error(toy_values, balanced_six), "*there and back": q4_value},
        "Q5: the memory's Shapley value": {"one memory": exact[memory].item(), "*each of two copies": q5_value},
    },
    ylabels=["sum of effects - total change", "contexts (of 8)", "credit", "error", "credit"],
)
plt.show()
# The written key must match what these runs produced.
EDGES = {
    "Q1": [4.5, 5.25, 6.5, 8.0],
    "Q2": [1, 2, 4, 6],
    "Q4": [0.1, 0.2, 0.3, 0.45],
    "Q5": [0.05, 0.2, 0.4, 0.8],
}
for name, value in {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, the run says {letter} ({value:.4g})"
ranking = Ranking.from_values(q3_values, eps=0.02)
assert quiz.questions["Q3"].grade(ranking.key_text)[0] == quiz.questions["Q3"].out_of, f"Q3: the runs say {ranking.key_text}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})


# ! CELL TYPE: markdown
# ! FILTERS: [soln,st]
# ! TAGS: [html,st-dropdown[Click to see the runs]]

r'''
<img src="media/quiz_runs.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

One panel per question; gray bars are runs from the lesson and orange bars are the new ones.
**Q1:** one four-way interaction of +1.0 adds 3.0 to the surplus. **Q2:** the memory keeps two of its four good contexts. **Q3:** the new pair lifts the memory and the readout by the same amount, and the router and the readout tie.
**Q4:** two orders that mirror each other leave an error of 0.5, where six balanced ones leave none. **Q5:** with a backup, each copy of the memory gets about a fifth of the single memory's credit.

</details>

## What this quiz tested

- **Leave-one-out pays a dividend once per member** (Q1), and it pays nothing at all to a component with a backup (Q5).
- **A component's effect depends on its context** (Q2), and no single number has to show it.
- **Shapley shares each dividend equally among its group** (Q3), and moves no other credit.
- **A sample of orders is only as good as its balance** (Q4): fair to pairs isn't fair to triples.
- **Credit depends on the other players in the game** (Q5): a copy changes everyone's share, and not by simply halving yours.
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
## Bonus: where do ablation and Shapley disagree about the sign?

Multiply all four interactions by one number $s$ and keep the direct effects. At $s=0$ both leave-one-out and Shapley give the memory -0.2, and at $s=1$ both are positive.
There's a range of strengths in between where leave-one-out already says "keep it" while its fair share still says "it's a net loss". Derive both crossings from the dividends (each credit is a straight line in $s$), then check them with `game_from_dividends`.

## Bonus: the twelve special sixes

In Part 4 your six orders were balanced for the four groups that interact in the toy. Some sets of six are balanced for *every* pair and *every* triple of the four components, so that they are exact for any game without a four-way interaction.
We count 12 such sets among the 134,596. Can you find one, and say what its orders have in common? (A set that contains an order together with its reverse is a good place to start thinking, and Q4 tells you why it isn't enough.)

## What this lesson doesn't show

- The toy has four components and a rule that we wrote. A real model rarely comes with a list of its interactions, so you can't check an explanation against the truth as you did in Part 3.
- "Switched off" was obvious here. For a real component you have to choose: zero it, replace it with its mean, or resample it from other inputs. Each choice is a different game with different Shapley values, and some of them put the model in states it never sees.
- All 16 states of the toy are measured without noise. If the score is an average over prompts, every cell of the heatmap has an error bar, and a small effect in one context may be nothing.
- The Shapley value is the only rule with the four axioms, but you don't have to want these four. If your question is "what breaks if I remove this?", leave-one-out answers it exactly.

Where to go next: [16.2](../part2_kernelshap_partitionshap/16.2_KernelSHAP_and_PartitionSHAP_exercises.ipynb) estimates Shapley values from a budget of coalitions instead of orders, and 16.6 looks for the few interactions that matter among GPT-2's 65,536 ways to mask sixteen words.

## Reading links

- [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874): SHAP, the paper that put Shapley values into everyday use for models.
- [Interpretable Machine Learning: Shapley Values](https://christophm.github.io/interpretable-ml-book/shapley.html): a readable chapter with worked examples.
- [The Many Shapley Values for Model Explanation](https://arxiv.org/abs/1908.08474): how different choices of the game give different Shapley values for the same model.
- [Problems with Shapley-value-based explanations as feature importance measures](https://arxiv.org/abs/2002.11097): what a fair share does and doesn't tell you.
'''
