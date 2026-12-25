# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One component, eight contexts", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "One fair number", "icon": "2-circle-fill", "subtitle": "(30%)"},
    {"title": "Explain the pattern", "icon": "3-circle-fill", "subtitle": "(22%)"},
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
A toy model has four components: an *input* encoder, a *memory*, a *router* and a *readout*. You can switch each of them on or off, and the model returns one score. **How much does the memory contribute?**

You could switch the memory on by itself and see how the score changes. Or you could take the complete model, switch the memory off, and see how much is lost.
If a component simply *has* a contribution, both experiments will find it, and the contributions of all four components will add up to what the whole model does.
If they don't, then one of the experiments is misleading, or "the contribution of the memory" isn't a single number to begin with.

You run into this question every time you ablate an attention head, a layer or a feature and write down "its" effect.
Here we'll study it on a toy that is small enough to measure in every state it can be in: four switches, 16 states. Its scoring rule was written by hand, so in the end every explanation you come up with can be checked against the truth.

In this section you will:

- run both experiments, then measure the memory in every context it can be in, and look for the pattern;
- write **Shapley values** from scratch in two ways: one fair number per component, compared with the two obvious experiments and with an interaction-free control (this is the lesson's signature figure);
- put five other plausible rules for sharing credit through four tests, and see which test catches which rule;
- recover the toy's hidden rule from its scores, and try to break your own explanation by knocking out interactions;
- judge a small sample of arrival orders before you run it;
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
If you want to see another toy where the answer is planted so that every method can be checked,
original ARENA's [1.5.4 Toy Models of Superposition & SAEs](../../../chapter1_transformer_interp/exercises/part54_toy_models_of_superposition_and_saes/) is one.
It isn't needed here.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One component, eight contexts

You'll measure the toy in all 16 of its states, try the two obvious ways to give a component credit, and then look at what the memory does in each of the eight contexts it can find itself in.

> ##### Learning Objectives
>
> - Represent a model with switchable components as a cooperative game: a complete table of coalition scores
> - Implement standalone and leave-one-out effects, and check whether they account for what the model does
> - Measure a component's effect in every context, and arrange the numbers so that you can see the pattern

### 2️⃣ One fair number

You'll let the components arrive in every possible order and average what each arrival adds: the Shapley value. Then you'll ask what makes this average better than other ones.

> ##### Learning Objectives
>
> - Implement Shapley values by averaging over arrival orders
> - Derive the weight of each context on paper, and implement Shapley values as a weighted sum
> - Write a comparison of three ways to summarise a component, together with its control
> - Turn the four Shapley axioms into tests for any credit rule

### 3️⃣ Explain the pattern

You'll take the scores apart into what each group of components adds beyond its smaller groups. That gives you two rival explanations for the memory's strongest effect, and you'll build the models that can tell them apart.

> ##### Learning Objectives
>
> - Recover every interaction in a game from its scores alone
> - Explain what each way of giving credit does with an interaction
> - Turn rival explanations into interventions, with a knock-out that should change nothing as the control

### 4️⃣ Spend fewer orders

Real models have too many components to try every order. You'll work out what one arrival order does with an interaction, and use that to judge a sample of orders before you run it.

> ##### Learning Objectives
>
> - Measure how the error of sampled Shapley values depends on the number of orders
> - Write a check that predicts, from the orders alone, when a sample is good enough
> - Put that check to the test on new games

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened.

> ##### Learning Objectives
>
> - Predict how the credits respond to new, reversed and larger interactions, to a different sample of orders and to a component with a backup
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Turn the interactions up and down, hunt for special sets of orders, and read what this lesson doesn't show.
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
Now measure the toy in all 16 states.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">  0.30   nobody
  1.10   input
  0.10   memory
  0.70   router
  0.40   readout
  2.10   input + memory
  1.50   input + router
  1.20   input + readout
 -0.10   memory + router
  0.20   memory + readout
  1.70   router + readout
  3.40   input + memory + router
  2.20   input + memory + readout
  2.50   input + router + readout
  0.90   memory + router + readout
  4.40   input + memory + router + readout

From nobody to everybody the score changes by 4.1</pre>

</details>

##### Question - this table is everything there is to know about the model. What do you notice about the memory?

Compare a few lines that differ only in the memory, for example *router* and *memory + router*, or *input + router* and *input + memory + router*.

<details><summary>Answer</summary>

Adding the memory to the router takes the score from 0.70 down to -0.10. Adding it to the input and the router takes the score from 1.50 up to 3.40.
So it isn't obvious that there's one answer to "what does the memory do?". It's also hard to see any order in 16 lines of numbers. Let's go about it systematically.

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

- **On its own:** switch it on while everything else is off, and see how much the score goes up. That's `standalone_effects`.
- **Leave one out:** switch it off in the complete model, and see how much of the score is lost, as in an ablation study. That's `leave_one_out_effects`.

A component that is good for the score gets a positive number from both.

Both return a tensor with one entry per player. Use `dtype=t.float64` for tensors of scores in this lesson, so that rounding errors stay tiny.

<details><summary>Hint</summary>

Look again at the first line of the table: this toy scores 0.3 with everything off. For frozensets, `a | b` is the union and `a - b` is the difference.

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
**Make a prediction first:** switching all four components on changes the score by 4.1. If these effects are the components' contributions, you'd hope that the four of them add up to 4.1.
Will the four standalone effects add up to less than that, to exactly that, or to more? And the four leave-one-out effects? For which component do you expect the two experiments to disagree most?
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">            on its own   leave one out
input             +0.8            +3.5
memory            -0.2            +1.9
router            +0.4            +2.2
readout           +0.1            +1.0
sum               +1.1            +8.6

The model's total change is +4.1</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Neither column accounts for the model. The standalone effects explain 1.1 of the 4.1 points, and the leave-one-out effects hand out 8.6 points of credit for the same 4.1.
Nothing is noisy here: the toy is deterministic and we measured every state. The two experiments just ask different questions, and neither question is "how should the 4.1 be shared?".

For three components the two columns at least agree that the component is good for the score. The memory is the exception: on its own it costs 0.2, and yet the complete model loses 1.9 without it.
Let's call a component *essential* if the complete model loses more than a third of its 4.1 without it. Then the memory is harmful and essential at the same time.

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

The two experiments differ in what else was switched on. We'll call the set of other components that are on the **context**.
The first experiment uses the empty context and the second uses the full one, but with four components there are eight contexts, so six are still unexplored.

Implement `marginal_effects`, which returns a dictionary with one entry per context: how much the score changes when `player` is switched on in that context.

<details><summary>Hint</summary>

A context never contains the player itself. With four players you should end up with eight entries.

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
**Make a prediction first:** the memory's effect is -0.2 when nobody else is on and +1.9 when everybody else is. In how many of the eight contexts does it hurt?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

memory = 1
memory_effects = marginal_effects(toy_values, num_players=4, player=memory)
print("Effect of switching the memory on, when these are already on:")
for context, effect in memory_effects.items():
    print(f"  {effect:+.1f}   {utils.names_of(context)}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Effect of switching the memory on, when these are already on:
  -0.2   nobody
  +1.0   input
  -0.8   router
  -0.2   readout
  +1.9   input + router
  +1.0   input + readout
  -0.8   router + readout
  +1.9   input + router + readout</pre>

</details>

##### Question - what do you notice? Which component decides whether the memory helps or hurts?

Try to answer from the list before you go on. Then make a picture that shows it at a glance.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - draw the pattern

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Arrange the eight effects in a grid with 2 rows and 4 columns, and draw it as a heatmap with the numbers written in the cells. The rows are one component switched off and on; the columns are the four settings of the other two.

You choose which component goes in the rows. There are three options, and one of them makes the pattern jump out. There's no test for this exercise: compare your picture with the list above.

<details><summary>Hint</summary>

Fill a 2 x 4 tensor by looping over the contexts: `int(player in context)` is 0 or 1.
Then use `plt.imshow` with `vmin=-1.9, vmax=1.9`, so that zero is in the middle of the colors, and `cmap=utils.SIGNED`, which goes from red (hurts) over gray to blue (helps).

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# # YOUR CODE HERE - draw the eight numbers in `memory_effects` as a 2 x 4 heatmap
# END EXERCISE
# SOLUTION
grid = t.zeros(2, 4)
for context, effect in memory_effects.items():
    row = int(0 in context)  # the input
    column = 2 * int(2 in context) + int(3 in context)  # the router, then the readout
    grid[row, column] = effect

fig, ax = plt.subplots(figsize=(6.6, 2.8))
ax.imshow(grid, cmap=utils.SIGNED, vmin=-1.9, vmax=1.9, aspect="auto")
for row in range(2):
    for column in range(4):
        ax.text(column, row, f"{grid[row, column]:+.1f}", ha="center", va="center", fontsize=12)
ax.set_xticks(range(4), [f"router {router}\nreadout {readout}" for router in ("off", "on") for readout in ("off", "on")])
ax.set_yticks([0, 1], ["input off", "input on"])
ax.spines[:].set_visible(False)
ax.set_title("What switching the memory on does to the score")
plt.show()
# END SOLUTION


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
##### Question - what does each of the other three components do to the memory's effect?

<details><summary>Answer</summary>

Read the picture row by row. With the input off, the memory hurts in all four contexts; with the input on, it helps in all four. So **the input alone decides the sign**.

Then compare the left half with the right half. The router doesn't take a side: it makes whatever the memory does stronger. A harmful memory gets worse (-0.2 to -0.8) and a helpful one gets better (+1.0 to +1.9).
If you averaged those two changes (-0.6 and +0.9) you would report that the router barely matters to the memory, and you would be wrong in every single context.

The readout makes no difference: its "off" and "on" columns are the same.

Here is a story that fits. The memory looks up what the input asks for, and the router passes on what the memory returns. Without a question the memory returns junk, and passing on junk is worse than keeping it quiet.
So far that's only a story. In Part 3 you'll take it apart and test it.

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
- That's an honest answer, but a long one. What do you say to somebody who needs one number?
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

Part 1 ended with eight effects for one component, and with two experiments whose numbers don't add up. If you want to rank components, or split a model's score among them, you need one number for each. Which one would be fair?

Here's an idea. Suppose the components arrive one at a time, and each is credited with the change in the score at the moment it arrives. Take two players $a$ and $b$ with $v(\varnothing)=0$, $v(\{a\})=1$, $v(\{b\})=0$ and $v(\{a,b\})=3$:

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

What do you need to remember while the queue moves on? Check your result by hand on the two-player table above. For the second function, `itertools.permutations(range(num_players))` gives all orders.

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
Before you average anything, look at two single orders. In both of them the memory arrives third.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for ordering in [(2, 3, 1, 0), (0, 2, 1, 3)]:
    credits = credits_in_order(toy_values, ordering)
    print("Order: " + ", ".join(PLAYER_NAMES[player] for player in ordering))
    print("  credits:", {PLAYER_NAMES[player]: round(credits[player].item(), 1) for player in ordering}, f" sum: {credits.sum():.1f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Order: router, readout, memory, input
  credits: {'router': 0.4, 'readout': 1.0, 'memory': -0.8, 'input': 3.5}  sum: 4.1
Order: input, router, memory, readout
  credits: {'input': 0.8, 'router': 0.4, 'memory': 1.9, 'readout': 1.0}  sum: 4.1</pre>

</details>

##### Question - what do you notice?

<details><summary>Answer</summary>

The memory's credit changes from -0.8 to +1.9, because it finds different components when it arrives. But the *sum* is the same in both orders, 4.1: together the steps lead from nobody to everybody, whatever the order.
So any average over orders will add up to 4.1 as well.

</details>

**Make a prediction first:** the memory hurts in four of its eight contexts and helps in the other four. What will its average over all 24 orders be: below 0, between 0 and 0.5, between 0.5 and 1, or above 1?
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">The memory's credit when it arrives, over all 24 orders:
  -0.8 in 4 orders
  -0.2 in 8 orders
  +1.0 in 4 orders
  +1.9 in 8 orders
Average: +0.60

Shapley values: {'input': 1.9, 'memory': 0.6, 'router': 1.05, 'readout': 0.55}
Their sum: 4.1, and the model's total change: 4.1</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

In half of the orders (12 of 24) the memory hurts when it arrives, but it hurts by at most 0.8 and helps by up to 1.9, so the average comes out positive: 0.6.
The four Shapley values add up to exactly 4.1, as you saw in the single orders.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Count the orders instead of listing them

With 20 components there are more than $10^{18}$ orders, but many of them tell you the same thing. What a player adds depends on *who* is already there and not on how they queued up.
So we can group the orders by the context $S$ that player $i$ finds when it arrives:

$$\phi_i=\sum_{S\subseteq N\setminus\{i\}}w(|S|)\,\big(v(S\cup\{i\})-v(S)\big).$$

The weight $w(|S|)$ is the fraction of orders in which exactly the players in $S$ come before $i$. The sum runs over $2^{n-1}$ contexts, about half a million for 20 components.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise (no code) - how often does each context come up?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Take pen and paper.

1. With four components, in how many of the 24 orders does the memory find *exactly the router* when it arrives? And in how many does it find nobody?
2. Derive $w(|S|)$ for a context of size $|S|$ and $n$ players.
3. The two experiments from Part 1 each look at one context. How much of the total weight do those two contexts have together, with four players?

<details><summary>Answer</summary>

1. The router has to be first and the memory second. The input and the readout follow in either order, so that's 2 of 24 orders. To find nobody the memory has to be first, and the other three can follow in 3! = 6 orders.
2. The players before $i$ can be in any order among themselves, and so can the players after it. That gives $|S|!$ times $(n-|S|-1)!$ orders, out of $n!$.
3. The empty context and the full one each come up in 6 of 24 orders, so together they have half of the weight. The other six contexts share the other half, 1/12 each.
   Those two experiments look at the two heaviest contexts, but they miss half of the story.

</details>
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

First implement `arrival_weight(context_size, num_players)`, the weight you just derived.

Then implement `exact_shapley_values`, the weighted sum of a player's `marginal_effects`, for every player. If a coalition is missing from the table it should raise an error and not guess a score.

<details><summary>Hint</summary>

`math.factorial` counts the orders of a group. As a check, the weights of all $2^{n-1}$ contexts of one player have to add up to 1.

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">What the memory finds      effect   weight
nobody                       -0.2    0.250
input                        +1.0    0.083
router                       -0.8    0.083
readout                      -0.2    0.083
input + router               +1.9    0.083
input + readout              +1.0    0.083
router + readout             -0.8    0.083
input + router + readout     +1.9    0.250

Weighted sum = 0.600, plain mean of the eight effects = 0.475
Largest difference from the average over orders, over all players: 2e-16</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The two algorithms agree to rounding error, although they can go wrong in different ways: a wrong weight in one, a wrong queue in the other.
With 20 components only the second one would still be possible to run, with about a million coalitions.

The weights matter. A plain mean of the eight effects gives 0.475 instead of 0.6, and you'll see below what goes wrong with it.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Three answers for one component

You now have three numbers for the memory: its effect on its own, its fair share, and its effect when it's ablated. Which one should you report?
That depends on what the number is for, so let's find out how much each of them tells you about the eight effects it summarises.

An experiment like this needs a control. Our suspicion is that the interactions between the components cause all the trouble, so the control should be the same model *without* interactions.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compare the three answers, with a control

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Implement `compare_answers(values, num_players, player)`. It returns `{"model": report, "control": report}`: the same report for the model you pass in and for an interaction-free control that you build from it.

**The control** is a game of its own. With everything off it scores the same as the model, and each component has the same effect *on its own* as in the model. But in the control a component always has that effect, whoever else is on.

**Each report** is a dictionary with three entries:

- `"effects"`: the player's effect in every context;
- `"answers"`: `{"on its own": ..., "fair share": ..., "ablated": ...}`, three floats;
- `"wrong sign"`: for each of the three answers, the number of contexts in which the player's real effect has the *opposite* sign. Zero is neither positive nor negative, and numbers closer to zero than `1e-9` count as zero.

<details><summary>Hint</summary>

Write a helper that makes the report for one game, and call it twice. The control's score table can be built with `coalition_values_from_function`.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def compare_answers(values: Mapping[Coalition, float], num_players: int, player: int) -> dict[str, dict]:
#     """Three summaries of one player's effects, and how often each has the wrong sign, for the model and a control."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def compare_answers(values: Mapping[Coalition, float], num_players: int, player: int) -> dict[str, dict]:
    """Three summaries of one player's effects, and how often each has the wrong sign, for the model and a control."""

    def sign(number: float) -> int:
        return 0 if abs(number) < 1e-9 else (1 if number > 0 else -1)

    def report(game: Mapping[Coalition, float]) -> dict[str, dict]:
        effects = marginal_effects(game, num_players, player)
        answers = {
            "on its own": standalone_effects(game, num_players)[player].item(),
            "fair share": exact_shapley_values(game, num_players)[player].item(),
            "ablated": leave_one_out_effects(game, num_players)[player].item(),
        }
        wrong_sign = {
            question: sum(sign(answer) * sign(effect) == -1 for effect in effects.values())
            for question, answer in answers.items()
        }
        return {"effects": effects, "answers": answers, "wrong sign": wrong_sign}

    empty_score = values[frozenset()]
    own_effects = standalone_effects(values, num_players).tolist()
    control = coalition_values_from_function(
        num_players, lambda active: empty_score + sum(own_effects[other] for other in active)
    )
    return {"model": report(values), "control": report(control)}
# END SOLUTION


# HIDE
if MAIN:
    tests.test_compare_answers(compare_answers)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** where will the control's three answers for the memory be? And in the toy, will one of the three answers have the wrong sign less often than the others, or will it be a tie?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

comparison = compare_answers(toy_values, num_players=4, player=memory)
context_weights = {context: arrival_weight(len(context), 4) for context in memory_effects}
utils.plot_three_answers(comparison["model"], comparison["control"], context_weights, player=memory)
plt.show()
for name, report in comparison.items():
    print(f"{name:<8} contexts where each answer has the wrong sign: {report['wrong sign']}")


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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">model    contexts where each answer has the wrong sign: {'on its own': 4, 'fair share': 4, 'ablated': 4}
control  contexts where each answer has the wrong sign: {'on its own': 0, 'fair share': 0, 'ablated': 0}</pre>

</details>

##### Question - is the memory harmful, useful or essential? What does each of the three numbers tell you?

<details><summary>Answer</summary>

**All three, depending on the question you ask.** On its own it's harmful (-0.2), its fair share says useful (+0.6), and ablation says essential (+1.9, which is more than a third of 4.1).
Essential doesn't mean that nothing works without it: the other three still score 2.5.
The two boxed cells of the heatmap are the first and the last answer, one corner each. The middle one is the average of all eight cells, with the corners weighted most.

The bottom row shows that the interactions are what makes the question matter. Without them the memory has the same effect in all eight contexts, all three answers are the same number, and none of them ever has the wrong sign.
In the toy, whichever of the three you report, the memory does the opposite in 4 of its 8 contexts.

The fair share falls into a gap: **the memory never contributes 0.6.** The nearest effect it really has is 1.0. That's what an average of two very different behaviours looks like.
If you're asked "how much of the 4.1 should the memory get?", 0.6 is a good answer. If you're asked "what will happen if I switch the memory on?", you need the heatmap.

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

In 1953 Lloyd Shapley wrote down properties that a fair rule should have, and proved that only one rule has all of them in every game.
These properties, the **axioms**, are usually given as four today, and they're easy to turn into tests:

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

The new table has `2**(num_players + 1)` entries. What should a coalition score if the dummy is in it? Once you know, `coalition_values_from_function` can build the table.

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
print(f"{'violation of':<24}{'adds up':>10}{'dummy':>10}{'symmetry':>10}{'additivity':>12}    memory's credit")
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">violation of               adds up     dummy  symmetry  additivity    memory's credit
leave one out                 4.50        ok        ok          ok    +1.90
rescaled leave one out          ok        ok        ok        1.03    +0.91
equal split                     ok      0.82        ok          ok    +1.03
one fixed order                 ok        ok      1.00          ok    +1.00
plain mean                    0.37        ok        ok          ok    +0.47
Shapley                         ok        ok        ok          ok    +0.60</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Three of the five wrong rules pass "adds up", so a set of credits that sums to the right total can still be a bad explanation. The equal split didn't even look at which component does what.

Every wrong rule fails exactly one test here, and each of the four tests catches a rule that the other three let through:

- The equal split pays 0.82 to a component that does nothing.
- One fixed order gives the whole point to whoever arrives last in a game where all three are needed equally.
- Rescaling leave-one-out is the subtle one. Add 3 points that only the readout earns, and its rescaled credit grows by 1.03 less than that, because the points are smeared over the other components.
  It can also break down completely: if either of two players is enough to score the point, ablating one of them costs nothing. Both effects are 0, and no factor can scale them up to 1.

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
- Without interactions, standalone, Shapley and leave-one-out credit are the same number. With them, each of these three numbers has the wrong sign in half of the memory's contexts.
- Credits that add up are not enough. Each axiom rules out a mistake that the other three miss.
- We've blamed the interactions, but we haven't found them yet. That's next.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Explain the pattern
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What a group adds

The heatmap told you *when* the memory helps: when the input is on. And the control told you that interactions are behind it. But which ones?
To find out, split each score into what every group of components adds beyond its smaller groups.

Go back to the two players from Part 2: $v(\varnothing)=0$, $v(\{a\})=1$, $v(\{b\})=0$, $v(\{a,b\})=3$. Player $a$ alone is worth 1 and $b$ alone is worth 0, but together they score 3.
Two of the three points show up only when both are there, so they belong to the *pair*.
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

In which order do you have to go through the coalitions, so that everything you need for the next one is already there? For frozensets, `a < b` is true exactly when `a` is a proper subset of `b`.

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
**Make a prediction first:** the toy has 15 nonempty groups of components. In the heatmap the readout made no difference to the memory's effect. What does that tell you about the groups that contain both of them?
And how many of the 15 dividends do you expect to be nonzero?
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">8 of the 15 dividends are nonzero:
  +0.8   input
  -0.2   memory
  +0.4   router
  +0.1   readout
  +1.2   input + memory
  -0.6   memory + router
  +0.9   router + readout
  +1.5   input + memory + router</pre>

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

- `game_from_dividends(num_players, dividends, baseline)` builds the score table: a coalition scores the baseline (the empty score) plus every dividend whose group is completely inside the coalition.
  Groups that aren't in `dividends` count as zero.
- `shapley_from_dividends(num_players, dividends)` needs no scores and no orders: the axioms from Part 2 tell you who gets how much of each dividend.

<details><summary>Hint</summary>

Imagine a game with a single nonzero dividend. Which players are dummies in it? Which ones are interchangeable? What do the credits have to add up to? Then use additivity to go from one dividend to all of them.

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
#     """Shapley values straight from the dividends, without scores or orders. Shape (num_players,)."""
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
    """Shapley values straight from the dividends, without scores or orders. Shape (num_players,)."""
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

**Make a prediction first:** take the +1.2 that the input and the memory earn together. How much of it ends up in the memory's Shapley value? And how much in its standalone and in its leave-one-out effect?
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Largest error of the scores rebuilt from the dividends: 6e-17
Largest error of the shared-out dividends against Shapley: 4e-16

what the memory gets from       on its own  fair share   ablated
-0.2  memory                          -0.2        -0.2      -0.2
+1.2  input + memory                  +0.0        +0.6      +1.2
-0.6  memory + router                 +0.0        -0.3      -0.6
+1.5  input + memory + router         +0.0        +0.5      +1.5
total                                 -0.2        +0.6      +1.9</pre>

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
## Two explanations

The input decides the sign, and it reaches the memory through two of the dividends: the pair *input + memory* (+1.2) and the triple *input + memory + router* (+1.5).

With the router off there's nothing to argue about. The triple isn't complete, so the pair alone lifts the memory from -0.2 to +1.0.
But when the input *and* the router are on, the memory gets both dividends and adds 1.9. For these two contexts we have two rival explanations:

- **The pair does it.** The memory helps because it answers the input's question. The triple only adds to that.
- **The triple does it.** The memory helps because the three components work as a unit. The pair only adds to that.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise (no code) - find a test that separates them

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The +1.9 in the heatmap can't settle this, because it contains both dividends. Suppose you could remove any single dividend from the model.

1. Which two removals would tell the explanations apart? For each of them, write down whether the memory should still help with the input and the router on, if the pair does it and if the triple does it.
2. Which removal should change nothing about the memory, whichever explanation is right?
3. Which outcome would refute *both* explanations?

<details><summary>Answer</summary>

1. Remove the pair, and in a second experiment remove the triple. If the pair does it, the memory stops helping without the pair and still helps without the triple. If the triple does it, it's the other way round.
2. Remove a dividend that doesn't involve the memory, such as *router + readout*. That's the control: if it changes the memory's effects, something is wrong with the way we remove things.
3. The memory still helps after *either* removal. Then neither dividend is necessary in these two contexts. (If it stopped helping after either removal, both would be necessary.)

</details>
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

You don't need any new maths. Which two functions from this part take you from scores to dividends and back?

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
Now run the test you designed: the toy, the control, the toy without the pair, without the triple, and without both.

**Make a prediction first:** without the pair, in how many of its eight contexts will the memory still help? And what will its fair share be? (You have all the dividends, so you can work it out.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pair, triple = frozenset({0, 1}), frozenset({0, 1, 2})
cases = {
    "The toy": [],
    "Control, without router + readout": [frozenset({2, 3})],
    "Without the pair": [pair],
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
##### Question - which of the two explanations survives?

<details><summary>Answer</summary>

**Neither.** With the input and the router on, the memory still adds 0.7 without the pair, and still adds 0.4 without the triple. It hurts there (-0.8) only when both are gone.
So in these two contexts either dividend is enough, and neither is necessary.

With the router off it does take the pair: without it, +1.0 turns into -0.2.
The control behaves as a control should: every cell is the same as in the toy.

This verdict holds for the toy's dividends and not for interactions in general. If the pair were worth 0.5 instead of 1.2, removing the triple would leave -0.2 + 0.5 - 0.6 = -0.3, and the triple would be necessary.

</details>

##### Question - without the pair, the memory's fair share is 0.0. Does that mean the memory does nothing in that model?

<details><summary>Answer</summary>

No. Look at the cells: there isn't a single context in which the memory does nothing. It costs up to 0.8 and adds up to 0.7, and in the weighted average these effects happen to cancel.
**A Shapley value of zero doesn't mean that a component is unused.** The dummy axiom works in one direction only: a component that does nothing gets zero, but zero credit can also hide a component that does a lot.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - change the model

Pick a component with `PLAY_PLAYER`, and add or overwrite dividends with `PLAY_CHANGES`. Your `compare_answers` does the rest, control included. Some things to try:

- Leave `PLAY_CHANGES` empty and look at all four components. Whose effect changes sign, apart from the memory's?
- Set the memory-router pair to +0.6 with `{frozenset({1, 2}): 0.6}` and `PLAY_PLAYER = 1`. Which cells change?
- Build a model that loses at least 0.8 when the memory is ablated, although the memory's fair share is negative.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_PLAYER = 2  # 0 input, 1 memory, 2 router, 3 readout
PLAY_CHANGES = {}  # for example {frozenset({1, 2}): 0.6}

play_values = game_from_dividends(4, toy_dividends | PLAY_CHANGES, baseline=toy_values[nobody])
play_comparison = compare_answers(play_values, num_players=4, player=PLAY_PLAYER)
play_weights = {context: arrival_weight(len(context), 4) for context in play_comparison["model"]["effects"]}
utils.plot_three_answers(play_comparison["model"], play_comparison["control"], play_weights, player=PLAY_PLAYER)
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
- With the input and the router on, the memory helps through two interactions. In this toy either one is enough there, so both explanations that named a single cause were wrong. With the router off, it takes the pair.
- A fair share of zero can hide a component that changes the score in every context.
- All of this needed the score of every single coalition. What can you do when you can't afford that?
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

Everything so far relied on measuring all 16 states. With 20 components there are a million, and more than $10^{18}$ orders, so in practice Shapley values are averaged over a *sample* of orders. How wrong does that make them?
Can you tell before you've spent the compute?

It helps to look at what a single order does with a dividend. A group's dividend appears in the score at the moment the group is complete, which is when its *last* member arrives.
So one order pays the whole dividend to the member that comes last, and nothing to the others.
In the order readout, memory, input, router, for example, the pair input-memory is completed by the input, so the input gets all of the +1.2. The router then completes the triple and gets all of the +1.5.

Averaged over a sample of orders, a member gets the dividend times the fraction of orders in which it was the last of its group. The fair share of a group with $k$ members is $1/k$ each.
This gives you a way to judge a sample before you look at a single score.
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

- `last_arrival_shares(orderings, group)` returns `{player: fraction of orders in which this player arrives last among the group}` for every member of the group, also for members that are never last.
  Players outside the group don't matter.
- `is_balanced(orderings, groups)` returns `True` if in *every* group all members have the same share.

<details><summary>Hint</summary>

For a tuple, `ordering.index(player)` is the player's place in the queue. When you compare fractions, allow a small tolerance such as `1e-9`.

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

`random.Random(seed)` is a random number generator of your own, and its `sample` method draws different entries from a list.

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
What does a sample cost you? Look at one first: six random orders, and the credits you'd report from them. (We picked an unlucky draw on purpose. What's typical comes right after.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def sample_error(values: Mapping[Coalition, float], orderings: Sequence[tuple[int, ...]]) -> float:
    """The largest error of any component's credit when averaging over these orders only."""
    estimate = permutation_shapley_values(values, 4, orderings)
    return (estimate - exact_shapley_values(values, 4)).abs().max().item()


interacting = [group for group in nonzero if len(group) > 1]
random_six = random.Random(3).sample(all_orderings, 6)
estimate = permutation_shapley_values(toy_values, 4, random_six)
print("          six random orders    exact")
for player, name in enumerate(PLAYER_NAMES):
    print(f"{name:<9} {estimate[player]:>+17.2f} {exact[player]:>+8.2f}")
print(f"{'sum':<9} {estimate.sum():>+17.2f} {exact.sum():>+8.2f}")
print("\nHow often each member comes last, in the groups that interact:")
for group in interacting:
    shares = last_arrival_shares(random_six, group)
    print("  " + ", ".join(f"{PLAYER_NAMES[player]} {round(6 * shares[player])}x" for player in sorted(group)))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">          six random orders    exact
input                 +2.35    +1.90
memory                +0.00    +0.60
router                +1.35    +1.05
readout               +0.40    +0.55
sum                   +4.10    +4.10

How often each member comes last, in the groups that interact:
  input 4x, memory 2x
  memory 2x, router 4x
  router 4x, readout 2x
  input 3x, memory 0x, router 3x</pre>

</details>

##### Question - what do you notice? Which component does this sample treat worst, and can you see why in the last lines?

<details><summary>Answer</summary>

The memory loses everything: it gets 0.0 instead of 0.6, while the input gets 0.45 too much. The sum is still 4.1, so the total doesn't give the problem away.

In these six orders the memory *never* comes last of the triple, so it gets nothing of the +1.5 (its fair share is 0.5).
And in the pair with the input it comes last only twice instead of three times, which costs it another 0.2. Coming last too rarely in the harmful pair with the router gives 0.1 back.

</details>

Now many samples: 2,000 random sets of six different orders, and next to them *your* balanced set of six for the four groups that interact.

**Make a prediction first:** six is a quarter of all 24 orders. How large will the largest error of a typical random set be, and how large the error of your balanced six? (The memory's fair share is 0.6, for scale.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

balanced_six = find_balanced_orderings(interacting, num_players=4, num_orderings=6, seed=0)


def random_set_errors(values: Mapping[Coalition, float], num_orderings: int, num_sets: int = 2_000) -> t.Tensor:
    """The largest credit error of many random sets of different orders. Shape (num_sets,)."""
    credits = t.stack([credits_in_order(values, order) for order in all_orderings])  # (24, 4)
    generator = t.Generator().manual_seed(num_orderings)
    chosen = t.rand(num_sets, 24, generator=generator).argsort(-1)[:, :num_orderings]
    return (credits[chosen].mean(1) - credits.mean(0)).abs().amax(-1)


print("Your balanced six:", balanced_six)
print(f"2,000 random sets of six: median error {random_set_errors(toy_values, 6).median():.2f}")
print(f"The balanced six:         error {sample_error(toy_values, balanced_six):.0e}")
visited = {frozenset(order[:arrived]) for order in balanced_six for arrived in range(5)}
print(f"Different coalitions the balanced six pass through: {len(visited)} of 16")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Your balanced six: [(3, 2, 0, 1), (2, 1, 3, 0), (2, 0, 3, 1), (0, 1, 3, 2), (1, 2, 3, 0), (1, 3, 0, 2)]
2,000 random sets of six: median error 0.45
The balanced six:         error 4e-16
Different coalitions the balanced six pass through: 14 of 16</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

A typical random set of six orders gets some component wrong by about 0.45, which is most of the memory's 0.6. The balanced six are **exact**, with a quarter of the orders.
And `find_balanced_orderings` never saw a score. It only made sure that in each of the four interacting groups everyone comes last equally often, so that every dividend is shared as Shapley would share it.

That isn't a quarter of the measurements, though. Our six orders pass through 14 of the 16 coalitions, and you had measured all 16 before you knew which groups interact.
On this toy, balance saves next to nothing. It pays off when there are too many coalitions to measure and you have another reason to believe that only certain groups interact.

Your set may contain other orders than ours. There are 134,596 ways to choose six of the 24 orders, and 2,532 of them (about 1 in 53) are balanced for these four groups.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One more interaction

Exact credits from six orders sound good. But you told `find_balanced_orderings` which four groups interact in the toy. What if the model has an interaction that isn't on your list?
Let's give all four components together a dividend of +2.0.

**Make a prediction first:** will your balanced six still be exact in this game? (Think about how often each of the four components would have to come last.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fourway_values = game_from_dividends(4, toy_dividends | {everybody: 2.0}, baseline=toy_values[nobody])
print(f"Your balanced six on the toy:                    error {sample_error(toy_values, balanced_six):.2f}")
print(f"Your balanced six with the four-way interaction: error {sample_error(fourway_values, balanced_six):.2f}")
print("Times each component comes last:", {name: sum(order[-1] == player for order in balanced_six) for player, name in enumerate(PLAYER_NAMES)})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Your balanced six on the toy:                    error 0.00
Your balanced six with the four-way interaction: error 0.50
Times each component comes last: {'input': 2, 'memory': 2, 'router': 2, 'readout': 0}</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

No: one new interaction is enough to break them. Six orders can't be balanced for a group of four, because 6 isn't divisible by 4: some component always comes last more often than another.
In our set the readout never comes last of all four, so it gets nothing of the +2.0 and misses its fair share of 0.5.
Your set may be off by 0.17 instead: those are the only two possibilities for a set of six that is balanced for the toy's own four groups.

The credits from these six orders still add up to the model's total change. Nothing in the numbers warns you that they are wrong.

</details>

##### Question - how many orders does a set need, at the very least, to be exact for every four-player game?

<details><summary>Answer</summary>

It has to be balanced for every possible group, so its size must be divisible by 2, by 3 and by 4. The smallest such number is 12, half of all orders.

That only says that fewer than 12 can't work. Whether 12 are enough depends on finding the right 12.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here's a candidate for such a set. Take the orders you can reach from 0, 1, 2, 3 with an *even* number of swaps.
We'll check it for balance, and then test it on the toy, with the four-way interaction, and on 200 games whose 16 scores are random numbers.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def is_even(ordering: tuple[int, ...]) -> bool:
    """Whether an even number of pairs is out of order, i.e. an even number of swaps leads here from (0, 1, 2, 3)."""
    return sum(a > b for a, b in itertools.combinations(ordering, 2)) % 2 == 0


even_orderings = [order for order in all_orderings if is_even(order)]
every_group = [group for group in all_coalitions(4) if group]
print(f"{len(even_orderings)} even orders, balanced for all {len(every_group)} groups: {is_balanced(even_orderings, every_group)}")

generator = t.Generator().manual_seed(0)
random_games = [
    dict(zip(all_coalitions(4), t.randn(16, generator=generator, dtype=t.float64).tolist())) for _ in range(200)
]
even_errors = t.tensor([sample_error(game, even_orderings) for game in random_games])
six_errors = t.tensor([sample_error(game, balanced_six) for game in random_games])
print(f"200 random games: largest error of the 12 even orders {even_errors.max():.0e}, median error of the balanced six {six_errors.median():.2f}")

sizes = [2, 4, 6, 8, 12, 16, 20, 24]
random_sets, chosen_sets = {}, {}
for title, values in {"The toy": toy_values, "The toy with a four-way interaction": fourway_values}.items():
    random_sets[title] = {size: random_set_errors(values, size) for size in sizes}
    chosen_sets[title] = {
        "your balanced six": (6, sample_error(values, balanced_six)),
        "the 12 even orders": (12, sample_error(values, even_orderings)),
    }
utils.plot_sampling_errors(sizes, random_sets, chosen_sets)
plt.show()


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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">12 even orders, balanced for all 15 groups: True
200 random games: largest error of the 12 even orders 4e-16, median error of the balanced six 0.49</pre>

</details>

##### Question - would you use a balanced set on a real model with 20 components?

<details><summary>Answer</summary>

It depends on what you're ready to assume. The figure shows both sides. Random samples close in on the answer slowly, but they do so in both games. The six orders you chose are exact on the left and wrong on the right.
The 12 even orders are exact in both, and on every random game we tried.

Your six orders worked because you knew which groups interact, and you knew that because you had measured all 16 states.
On a real model you'd have to assume it, for example "no interactions of four or more components", and a wrong assumption fails silently.
If you do use a balanced set, say which interactions you assumed away, and don't call the result exact.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What we found, and how we know

| Claim | The experiment behind it | Its control |
|---|---|---|
| The memory hurts without the input and helps with it. | Its effect in all eight contexts | The readout: switching it doesn't change the effect |
| No single number describes that. | Three summaries, each with the wrong sign in 4 of 8 contexts | The interaction-free model: 0 of 8 |
| Shapley's average is special among credit rules. | Four axioms as tests: five other rules each fail one of them | Shapley passes all four |
| With input and router on, either of two interactions is enough to make the memory help (in this toy). | Knocking out the pair (+0.7 is left), the triple (+0.4) and both (-0.8) | Knocking out *router + readout* changes nothing |
| A sample of orders is exact if every interacting group is balanced. | Six balanced orders on the toy | 2,000 random sets of six; a four-way interaction breaks it |

Can you say in your own words why two correct ablation-style experiments gave such different answers for the memory? Explain it to somebody who hasn't done this lesson, without the word "Shapley".
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- One arrival order pays each dividend to the last member of its group. A sample of orders is exact if, in every interacting group, all members come last equally often.
- That check looks only at the orders and the groups. Six balanced orders gave exact Shapley values on the toy, where a typical random six is off by 0.45.
- The same six fail as soon as all four components interact. For exact credit in every four-player game you need at least 12 orders, and the 12 even ones do it.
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
You've measured a toy model in all of its states, shared out its credit, explained where the memory's sign comes from and found a cheap sample of orders. We ran five more experiments and haven't shown you any of them.
Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried.
A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. All five can be worked out on paper; try that before you run anything.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one setting beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing; a ranking earns one point for each pair of runs you order correctly. There are 16 points in total.
The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson.
For the toy you found these dividends: input +0.8, memory -0.2, router +0.4, readout +0.1, input-memory +1.2, memory-router -0.6, router-readout +0.9 and input-memory-router +1.5.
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

**This question changes.** The model gets a fifth component, number 4: an exact copy of the memory. The score only asks whether *at least one* of the two copies is on.
Ablating either copy now costs nothing, because the other one takes over.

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

**The mental model.** Add up the dividends whose other members are present. With only the input, that's -0.2 + 1.2 = +1.0, as before.
With the input and the router, it's -0.2 + 1.2 - 0.6 - 1.5 = -1.1: the router now turns the memory against the model.
Without the input nothing changed, and the memory hurt there already.

Here all three summaries are negative: -0.2 on its own, a fair share of -0.4 and -1.1 when ablated. None of them would tell you that there are two contexts where the memory adds a full point.

If you chose a, you probably trusted a summary. If you chose d, you assumed that the input alone still decides the sign.
</details>

<details>
<summary>Reveal - Q3: a new partner</summary>

The Shapley values are **input 1.9, memory 1.1, router 1.05 and readout 1.05**.

**Answer: C = D < B < A.**

**The mental model.** A dividend is shared equally among the members of its group and touches nobody else.
The memory and the readout each gain 0.5, which lifts the readout from 0.55 to a tie with the router and the memory from 0.6 to just above both.

If you put the readout above the router, you paid it the whole dividend, as leave-one-out would.
If you moved the router or the input, look again at the axioms: by additivity, the new pair is a game of its own in which those two are dummies.
</details>

<details>
<summary>Reveal - Q4: there and back</summary>

The largest error is **0.5**, for the memory: it gets 0.1 instead of 0.6. The input and the router are off by 0.25 each, and the readout is exact.

**Answer: e.**

**The mental model.** Going there and back, each member of a *pair* comes last exactly once, so all pairs are shared correctly, whatever the order is.
In a *triple* the two ends of the queue each come last once, and the member in the middle never does.
Here that's the memory, and it misses its third of 1.5, which is 0.5. The two others get a half instead of a third.
Any order paired with its reverse has the same problem: somebody is always in the middle.

This is a useful trick all the same. If a model has only direct effects and pairs, two orders are enough for exact Shapley values, however many components there are.
[SHAP's permutation explainer](https://shap.readthedocs.io/en/latest/generated/shap.PermutationExplainer.html) uses it: it goes through every sampled order forwards and backwards.

If you chose a, you remembered that reversing cancels something, but it cancels only in the pairs. If you chose c, you found the error of the two ends and not that of the middle.
</details>

<details>
<summary>Reveal - Q5: a backup memory</summary>

Each copy gets **0.125**. Together the two copies get 0.25, less than half of what the single memory got.

**Answer: b.**

**The mental model.** Half of 0.6 would be 0.3, so where did the rest go? A copy changes the score only if it arrives *before* the other copy.
So it earns a dividend only when it completes the group and the other copy comes later: in 1/2 of the orders for the memory's own dividend, 1/6 for a pair and 1/12 for the triple. In the lesson those were 1, 1/2 and 1/3.

$$-\frac{0.2}{2}+\frac{1.2}{6}-\frac{0.6}{6}+\frac{1.5}{12}=0.125$$

The more partners a dividend needs, the more of it the copies lose, because the wait for the partners gives the other copy time to arrive. The +1.9 still happens, but in only 10 of the 120 orders per copy.
The memory's partners gain what the copies lose: the input rises from 1.9 to 2.225 and the router from 1.05 to 1.075. The readout has no interaction with the memory and stays at 0.55.

And leave-one-out gives both copies exactly 0. In a network with backup components, single ablations can call every copy useless, even though switching off both of them would cost 1.9.

If you chose a, you followed the ablation. If you chose c, you split the old credit in two.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

All five questions are instant to check. Paste the changed call from any diff into a cell, or go one step further. What happens to the memory's share with a second backup?
Is there any order that does better than ours in Q4 when you pair it with its own reverse?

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
print(f"Q2: helps in {q2_value} of 8;", {name: round(value, 2) for name, value in compare_answers(flipped, 4, memory)["model"]["answers"].items()})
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
- **Credit depends on the other players in the game** (Q5): a copy does more than halve your share, and your partners' shares change too.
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
There's a range of strengths in between where leave-one-out already says "keep it" while its fair share still says "it's a net loss".
Derive both crossings from the dividends (each credit is a straight line in $s$), then check them with `game_from_dividends`.

## Bonus: the twelve special sixes

In Part 4 your six orders were balanced for the four groups that interact in the toy.
Some sets of six are balanced for *every* pair and *every* triple of the four components, so that they are exact for any game without a four-way interaction.
We count 12 such sets among the 134,596. Can you find them with `is_balanced`?
(Go through all sets with `itertools.combinations`, and check the pairs first, because most sets fail there.) What do the 12 have in common, and does any of them contain an order together with its own reverse?

<details><summary>What we found</summary>

None of the 12 contains an order together with its own reverse. In each of them two components come last twice and the other two come last once, which is as even as six orders can be for a group of four.
So with the four-way interaction of +2.0 from Part 4, every one of them would be off by 0.17.

</details>

## What this lesson doesn't show

- The toy has four components and a rule that we wrote. A real model rarely comes with a list of its interactions, so you can't check an explanation against the truth as you did in Part 3.
- "Switched off" was obvious here. For a real component you have to choose: zero it, replace it with its mean, or resample it from other inputs.
  Each choice is a different game with different Shapley values, and some of them put the model in states it never sees.
- All 16 states of the toy are measured without noise. If the score is an average over prompts, every cell of the heatmap has an error bar, and a small effect in one context may be nothing.
- The Shapley value is the only rule with the four axioms, but you don't have to want these four. If your question is "what breaks if I remove this?", leave-one-out answers it exactly.

Where to go next: section 16.2 estimates Shapley values from a budget of coalitions instead of orders, and section 16.6 looks for the few interactions that matter among GPT-2's 65,536 ways to mask sixteen words.

## Reading links

- [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874): SHAP, the paper that put Shapley values into everyday use for models.
- [Interpretable Machine Learning: Shapley Values](https://christophm.github.io/interpretable-ml-book/shapley.html): a readable chapter with worked examples.
- [The Many Shapley Values for Model Explanation](https://arxiv.org/abs/1908.08474): how different choices of the game give different Shapley values for the same model.
- [Problems with Shapley-value-based explanations as feature importance measures](https://arxiv.org/abs/2002.11097): what a fair share does and doesn't tell you.
'''
