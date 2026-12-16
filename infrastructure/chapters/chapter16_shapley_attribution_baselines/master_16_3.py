# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "TreeSHAP", "icon": "1-circle-fill", "subtitle": "(35%)"},
    {"title": "DeepSHAP", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "Expected Gradients", "icon": "3-circle-fill", "subtitle": "(15%)"},
    {"title": "Complete but different", "icon": "4-circle-fill", "subtitle": "(10%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(15%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(10%)"},
]
```
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [16.3] TreeSHAP, DeepSHAP and Expected Gradients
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
Three puzzles, each small enough to check by hand.

- A tree splits on the same feature twice on one path. Does that feature get its credit once or twice? (Once: it is one player, and TreeSHAP has to undo its first mention.)
- `ReLU(2x₀ + x₁ - 2)` at x = (1, 1) against a reference of (0, 0). Exact Shapley splits the credit (0.5, 0.5); DeepSHAP's Rescale rule says (2/3, 1/3).
- `ReLU(z)` at z = 1 against a baseline of -1. Walk from the baseline to the input and take the gradient along the way: it is 0 on the first half and 2 on the second, so the expected-gradients credit is their mean, 1.

TreeSHAP and DeepSHAP are **complete**: their credits plus the base value add up to the model's prediction, to rounding error, and expected gradients does so on average over its draws. So you might expect all three to agree with Shapley's answer. On 272 concrete mixes the credit for a single feature of a single mix differs from exact Shapley by up to 1.8 MPa for TreeSHAP's cover-weighted game, 9.8 MPa for DeepSHAP and 14 MPa for Expected Gradients with 64 draws.

We study one dataset throughout: the UCI concrete-strength table, 1,030 mixes with 8 inputs (cement, slag, fly ash, water, superplasticizer, two aggregates, age) and a strength in MPa. Models of it are where these three methods are used in practice, and with 8 inputs we can afford the exact answer for every mix: **exact interventional Shapley** over all 256 coalitions, against a 64-row background, is the reference for every method here.
You'll build each method, check it against brute force on toys, then compare all three with the reference on real models: a decision tree, a forest and a boosted ensemble for TreeSHAP, three small neural networks for DeepSHAP and Expected Gradients, plus controls (a ridge model, and models fitted to shuffled strengths).
In this section you will:

- implement TreeSHAP's path algorithm, check it against brute-force Shapley, and see that the path-dependent and interventional games disagree;
- implement DeepSHAP's Rescale rule and Expected Gradients, and measure how far each is from exact Shapley;
- build one figure in which all three methods are complete (on average, for Expected Gradients) and yet different from exact Shapley, with Saabas, shuffled-target models and a ridge model as controls;
- test your predictions about all of this in a held-out quiz.
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [16.1] Exact Shapley on Ground-Truth Games and [16.2] KernelSHAP and PartitionSHAP.
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ TreeSHAP

A tree can tell you what a missing feature means. You'll build the game a tree plays, write TreeSHAP's path recurrence, and check it against exact Shapley on a toy and on a forest of concrete models.

> ##### Learning Objectives
>
> - Define the path-dependent and interventional games a tree induces, and compute Shapley values from them by brute force
> - Implement TreeSHAP's path weights, including a feature that splits twice on one path
> - Compare TreeSHAP with exact interventional Shapley and with Saabas, which is complete but not Shapley

### 2️⃣ DeepSHAP

You'll implement the Rescale rule for a ReLU network, average it over a background, and compare it with exact Shapley on the toy and on concrete networks.

> ##### Learning Objectives
>
> - Implement multipliers through linear and ReLU layers from a pair of forward passes
> - Average Rescale over a background to get DeepSHAP, and check its completeness
> - Measure how much a bigger background does and does not help

### 3️⃣ Expected Gradients

You'll implement the expected-gradients estimator: gradients along sampled straight paths from background rows to the input.

> ##### Learning Objectives
>
> - Implement path interpolation and sampled gradient contributions
> - Predict and measure how the error against exact Shapley changes with the number of samples
> - Separate sampling noise from the gap between what the method estimates and what Shapley defines

### 4️⃣ Complete but different

You'll rank features by each method's credit and see how fast each ordering moves the prediction, then draw the lesson's signature figure.

> ##### Learning Objectives
>
> - Implement ranked replacement curves from a coalition table
> - Compare three complete methods with the reference, and with Saabas, shuffled-target and ridge controls
> - Say what the methods agree on and what they do not

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened.

> ##### Learning Objectives
>
> - Predict how a method's error responds to a new background, more samples, a deeper forest or a model it should explain exactly
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

The groups that hide cancellations, conditional against interventional games, the story of a float32 threshold, and what this lesson doesn't show.
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The whole lesson, quiz included, runs on a CPU in under a minute. The 41 KB concrete table ships with the lesson, so nothing is downloaded.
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
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython
from torch import nn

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
from chapter16_shapley_attribution_baselines.exercises.part3_model_specific_shap import tests, utils

assets_dir = root_dir / chapter / "exercises" / "part3_model_specific_shap" / "media"
if MAIN:
    t.set_num_threads(4)
    utils.set_plot_style()



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ TreeSHAP
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What does it mean to remove a feature from a tree?

A tree has no gradients and no layers, but its structure makes Shapley values cheap. First we need a game: the value `v(S)` of a coalition `S` of features is the tree's prediction when only the features in `S` are known. A tree can't just leave a feature out, so there are two standard answers.

- **Path-dependent:** at a split on an absent feature, follow both branches and weight them by *cover*, the share of training rows that went each way.
- **Interventional:** take each absent feature's value from a *background* row, follow that row's branch, and average over background rows.

Either way there are `2**D` coalitions per row, and Shapley's formula needs all of them. TreeSHAP gets the same numbers by walking the tree once and tracking, at every leaf, the weight of all coalitions that can reach it. You'll build up to that.
First, a toy where you can check everything by hand: `f(x) = x₀ + 2x₁` on two binary features that agree 90% of the time (training counts 9, 1, 1, 9), written as a tree that splits on x₀ first, and again as a tree that splits on x₁ first.
Trees are stored as arrays: `left`, `right`, `feature`, `threshold`, `value` (the leaf prediction; for an internal node, the cover-weighted mean of the leaves below it) and `cover`. A leaf has `left == -1`.
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def coalition_masks(d: int) -> np.ndarray:
    """All 2**d coalitions of d features as a (2**d, d) boolean array; row s has feature j present iff bit j of s is set."""
    return np.array([[bool(s & (1 << j)) for j in range(d)] for s in range(2**d)])


def tree_predict(tree: dict, x: np.ndarray) -> np.ndarray:
    """Predict N rows with one tree. Rows are rounded to float32 first, as scikit-learn does."""
    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    nodes = np.zeros(len(x), dtype=int)
    while True:
        active = np.flatnonzero(tree["left"][nodes] != -1)
        if not len(active):
            return tree["value"][nodes].copy()
        current = nodes[active]
        goes_left = x[active, tree["feature"][current]] <= tree["threshold"][current]
        nodes[active] = np.where(goes_left, tree["left"][current], tree["right"][current])


def ensemble_predict(ensemble: dict, x: np.ndarray) -> np.ndarray:
    """offset + sum of weight * tree prediction, for a tree, forest or boosted ensemble stored as {"trees", "weights", "offset"}."""
    return ensemble["offset"] + sum(w * tree_predict(tree, x) for tree, w in zip(ensemble["trees"], ensemble["weights"], strict=True))



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the game a tree plays

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `tree_path_game(tree, x, masks)`. It takes one tree, rows `x` of shape `(N, D)` and coalitions `masks` of shape `(K, D)`, and returns an `(N, K)` array whose entry `[i, k]` is the path-dependent value of coalition `k` for row `i`.
Present features follow the row's own branch. An absent feature averages its two children, weighted by `cover[child] / cover[node]`.
One detail matters: a feature that splits twice on a path is **one** player. If it is present, it decides both splits; if absent, it is averaged at both.

<details><summary>Hint</summary>

Write a recursive `visit(node)` that returns an `(N, K)` array. A leaf returns its value everywhere. For an internal node, compute both children's arrays, then build `present` (each row takes its own child, `x[:, feature] <= threshold`) and `absent` (the cover-weighted mix), and choose between them with `masks[None, :, feature]`. Round `x` to float32 first, as `tree_predict` does.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_tree_path_game` passed!
```

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def tree_path_game(tree: dict, x: np.ndarray, masks: np.ndarray) -> np.ndarray:
#     """(N, K) path-dependent coalition values: present features follow the row, absent ones average by training cover."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def tree_path_game(tree: dict, x: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """(N, K) path-dependent coalition values: present features follow the row, absent ones average by training cover."""
    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    masks = np.asarray(masks, dtype=bool)

    def visit(node: int) -> np.ndarray:
        left, right = tree["left"][node], tree["right"][node]
        if left == -1:
            return np.full((len(x), len(masks)), tree["value"][node])
        feature = tree["feature"][node]
        left_value, right_value = visit(left), visit(right)
        weight = tree["cover"][left] / tree["cover"][node]
        absent = weight * left_value + (1 - weight) * right_value
        present = np.where((x[:, feature] <= tree["threshold"][node])[:, None], left_value, right_value)
        return np.where(masks[None, :, feature], present, absent)

    return visit(0)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_tree_path_game(tree_path_game)
# END HIDE



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

toy_x = np.array([[1.0, 1.0]])
toy_masks = coalition_masks(2)
toy_trees = {"x0 first": tests.correlated_tree((0, 1)), "x1 first": tests.correlated_tree((1, 0))}
toy_games = {name: tree_path_game(tree, toy_x, toy_masks)[0] for name, tree in toy_trees.items()}
print("coalitions in order {}, {x0}, {x1}, {x0, x1}")
for name, game in toy_games.items():
    print(f"{name}: v = {np.round(game, 2).tolist()}")



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">coalitions in order {}, {x0}, {x1}, {x0, x1}
x0 first: v = [1.5, 2.8, 2.5, 3.0]
x1 first: v = [1.5, 2.0, 2.9, 3.0]</pre>

</details>

Both trees compute exactly `x₀ + 2x₁`, and both agree on the endpoints: 1.5 for the empty coalition and 3.0 for both features. But the middle two entries differ.
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - Shapley values from a game

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `exact_shapley(values)`. It takes an array of shape `(..., 2**D)` holding the value of every coalition (the index is the coalition's bitmask: bit `j` set means feature `j` is present) and returns `(..., D)` Shapley values.
For feature `j`, sum over every coalition `S` without `j` of the weight `1 / (D * C(D-1, |S|))` times `v(S ∪ {j}) - v(S)`. You met this formula in 16.1; here the game is a row of array entries instead of a dictionary.

<details><summary>Hint</summary>

For each feature, list the bitmasks that lack it (`s & (1 << j) == 0`); adding the feature sets the bit, `s | (1 << j)`. Index the last axis of `values` with those two lists, subtract, and take a weighted sum over the last axis. `s.bit_count()` is the coalition size.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_exact_shapley` passed!
```

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def exact_shapley(values: np.ndarray) -> np.ndarray:
#     """Shapley values from a (..., 2**D) table of coalition values (bit j of the index = feature j present)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def exact_shapley(values: np.ndarray) -> np.ndarray:
    """Shapley values from a (..., 2**D) table of coalition values (bit j of the index = feature j present)."""
    values = np.asarray(values, dtype=np.float64)
    d = int(math.log2(values.shape[-1]))
    if d < 1 or values.shape[-1] != 2**d:
        raise ValueError("The last axis must hold every coalition of D >= 1 features.")
    phi = np.zeros((*values.shape[:-1], d))
    for feature in range(d):
        absent = [s for s in range(2**d) if not s & (1 << feature)]
        present = [s | (1 << feature) for s in absent]
        weights = np.array([1 / (d * math.comb(d - 1, s.bit_count())) for s in absent])
        phi[..., feature] = ((values[..., present] - values[..., absent]) * weights).sum(-1)
    return phi
# END SOLUTION


# HIDE
if MAIN:
    tests.test_exact_shapley(exact_shapley)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** both toy trees compute the same function, `x₀ + 2x₁`. Will path-dependent Shapley values at x = (1, 1) be the same for the two trees?
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for name, game in toy_games.items():
    print(f"{name}: Shapley = {np.round(exact_shapley(game), 2).tolist()}, base {game[0]:.1f} + credits = {game[0] + exact_shapley(game).sum():.1f}")



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">x0 first: Shapley = [0.9, 0.6], base 1.5 + credits = 3.0
x1 first: Shapley = [0.3, 1.2], base 1.5 + credits = 3.0</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

No: (0.9, 0.6) for one tree and (0.3, 1.2) for the other, for the same function at the same point. Both are complete: 1.5 + 0.9 + 0.6 = 1.5 + 0.3 + 1.2 = 3.0.
The path-dependent game averages an absent feature only *below* the splits it meets after a present one, so it keeps whatever correlation the tree happened to encode. The tree that asks about x₀ first already knows that x₁ usually agrees with x₀ once x₀ is present, so it gives the correlated pair's credit to x₀ differently from the other tree.
Path-dependent credit is a property of the tree, not only of the function. Hold that thought for the interventional game, which asks the background instead of the cover.

</details>
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The recurrence: all coalitions at once, one leaf at a time

Enumerating `2**D` coalitions is fine for D = 8 and impossible for D = 30. TreeSHAP's observation: a leaf is reached only by coalitions that agree with its path, and what matters is how many features of the path are present, not which. Follow one root-to-leaf path with `k` distinct features. For each feature on it keep two numbers:

- the **zero fraction** `z`: the share of cover that goes down this branch when the feature is absent (or, with a donor row, 1 if the donor goes this way and 0 if not);
- the **one fraction** `o`: 1 if the row goes this way when the feature is present, else 0.

Then store, for every coalition size `s`, the total weight of all compatible coalitions of that size:

$$W_k(s)=\sum_{|S|=s}\Big(\prod_{i\in S}o_i\Big)\Big(\prod_{i\notin S}z_i\Big)\frac{s!(k-s)!}{(k+1)!}.$$

Walking down the tree you add one feature at a time (`extend_path`), and when a feature repeats you remove its earlier mention first (`unwind_path`). At a leaf, removing each feature in turn and summing the remaining weights gives that feature's Shapley coefficient for the leaf. Two exercises for the two path operations, then one for the whole recursion.
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - extend a path by one feature

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Suppose `weights[:, s]` holds `W(s)` for the current path of `k` features, so `weights` has `k + 1` columns. Adding a feature with fractions `zero` and `one` sends each old entry to two places. If the new feature is absent the coalition keeps size `s`, and the factorial coefficient changes by a factor `(k + 1 - s) / (k + 2)`. If it is present the size becomes `s + 1`, with factor `(s + 1) / (k + 2)`.
Implement `extend_path(weights, zero, one)`, which returns the `(N, k + 2)` weights of the longer path and does not change its input. `weights` has one row per query, and `zero` and `one` have one entry per query.

<details><summary>Hint</summary>

Allocate `np.zeros((N, k + 2))` and loop over `size in range(k + 1)`. Add `zero * weights[:, size] * (k + 1 - size) / (k + 2)` to column `size`, and `one * weights[:, size] * (size + 1) / (k + 2)` to column `size + 1`.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_extend_path` passed!
```

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def extend_path(weights: np.ndarray, zero: np.ndarray, one: np.ndarray) -> np.ndarray:
#     """Add one feature to batched path weights: (N, k+1) -> (N, k+2). Do not change `weights`."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def extend_path(weights: np.ndarray, zero: np.ndarray, one: np.ndarray) -> np.ndarray:
    """Add one feature to batched path weights: (N, k+1) -> (N, k+2). Do not change `weights`."""
    weights = np.asarray(weights, dtype=np.float64)
    k = weights.shape[1] - 1
    extended = np.zeros((len(weights), k + 2))
    for size in range(k + 1):
        extended[:, size] += zero * weights[:, size] * (k + 1 - size) / (k + 2)
        extended[:, size + 1] += one * weights[:, size] * (size + 1) / (k + 2)
    return extended
# END SOLUTION


# HIDE
if MAIN:
    tests.test_extend_path(extend_path)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - unwind a feature from a path

> ```yaml
> Difficulty: 🔴🔴🔴🔴🔴
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30 minutes on this exercise.
> ```

A feature may split twice on one root-to-leaf path, but it is still one player. Before TreeSHAP handles its second split it removes the first one from the weights, multiplies the two sets of fractions together, and adds the feature back once. At a leaf it removes each feature in turn to get the weights of the *other* features. So we need the inverse of `extend_path`.
Write `W` for the weights before a feature was added and `W'` for the weights after, on a path that now has `n` features. The forward step is

$$W'_s = z\,W_s\,\frac{n-s}{n+1} + o\,W_{s-1}\,\frac{s}{n+1}.$$

Implement `unwind_path(weights, zero, one)`, which takes the `(N, n + 1)` weights and the fractions of the feature to remove and returns the `(N, n)` weights without it. Work backwards from the top size. Where `one != 0`, solve for `W_s` from the second term; where `one == 0`, solve from the first. A feature with both fractions 0 (a dead path) can't be removed: raise `ValueError`. Don't change the input.

<details><summary>Hint</summary>

Keep a running `next_one = weights[:, n]`. For `size = n - 1` down to 0: if `one != 0`, `W_size = next_one * (n + 1) / ((size + 1) * one)`; otherwise `W_size = weights[:, size] * (n + 1) / ((n - size) * zero)`. Then update `next_one = weights[:, size] - W_size * zero * (n - size) / (n + 1)`. Use `np.where` on `one != 0`, and put a safe divisor (1.0) where a branch is not used, so you never divide by zero.

</details>

<details><summary>Help - why do repeated features need this?</summary>

Treating two appearances of feature `j` as two players changes the game and can credit the same coordinate twice. In the five-node tree from the opening, `x₀` splits at 1 and again at 2. For x₀ = 3 the tree says 30 against a base of 20, and x₀ should get all 10, once.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_unwind_path` passed!
```

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def unwind_path(weights: np.ndarray, zero: np.ndarray, one: np.ndarray) -> np.ndarray:
#     """Remove one feature from batched path weights: (N, n+1) -> (N, n). Raise ValueError for a dead path."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def unwind_path(weights: np.ndarray, zero: np.ndarray, one: np.ndarray) -> np.ndarray:
    """Remove one feature from batched path weights: (N, n+1) -> (N, n). Raise ValueError for a dead path."""
    weights = np.asarray(weights, dtype=np.float64)
    zero, one = np.broadcast_arrays(np.asarray(zero), np.asarray(one))
    if np.any((zero == 0) & (one == 0)):
        raise ValueError("A dead path has no reversible extension; prune it first.")
    n = weights.shape[1] - 1
    if n < 1:
        raise ValueError("Cannot remove a feature from the empty path.")
    result = np.zeros((len(weights), n))
    next_one = weights[:, n].copy()
    nonzero = one != 0
    safe_one = np.where(nonzero, one, 1.0)
    safe_zero = np.where(nonzero, 1.0, zero)
    for size in range(n - 1, -1, -1):
        from_one = next_one * (n + 1) / ((size + 1) * safe_one)
        from_zero = weights[:, size] * (n + 1) / ((n - size) * safe_zero)
        result[:, size] = np.where(nonzero, from_one, from_zero)
        next_one = weights[:, size] - result[:, size] * zero * (n - size) / (n + 1)
    return result
# END SOLUTION


# HIDE
if MAIN:
    tests.test_unwind_path(unwind_path)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - TreeSHAP

> ```yaml
> Difficulty: 🔴🔴🔴🔴🔴
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 60 minutes on this exercise.
> ```

Now assemble the recursion. `tree_shap(tree, x, donor=None)` returns `(N, D)` Shapley values. With no donor, an absent feature splits by cover, and the result must equal the exact Shapley values of `tree_path_game`. With one donor row per query (`donor` of shape `(N, D)`), an absent feature follows the *donor's* branch: the result is exact for the hybrid game "features in the coalition from the query, the rest from the donor".
The scaffold below carries only the rows that can still reach a node, and the path state: the features on the path, their zero and one fractions, and the weights. Fill in the five TODOs.

<details><summary>Hint - TODO 1: the leaf</summary>

For each feature on the path, `unwind_path` it from the weights, sum the remaining weights over the size axis, and add `that sum * (one - zero) * leaf value` to `phi[rows, feature]`.

</details>

<details><summary>Hint - TODO 2: a repeated feature</summary>

Find the feature's index in `features`, pop its old `zeros`, `ones` and the feature itself, and unwind the old extension from `weights`. Keep the popped fractions as `incoming_zero` and `incoming_one`; they multiply into the new fractions.

</details>

<details><summary>Hint - TODOs 3 to 5: the children</summary>

For each child, `present` is 1 where the query goes this way, and `absent` is either 1 where the donor goes this way (if there is a donor) or the child's share of the parent's cover. Multiply each by the incoming fractions. Keep the rows where either result is non-zero: if both are zero, neither an absent nor a present coalition reaches that child (and `unwind_path` would refuse it). Slice every batched array by that mask, extend once, and recurse.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_tree_shap` passed!
```

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def tree_shap(tree: dict, x: np.ndarray, donor: np.ndarray | None = None) -> np.ndarray:
#     """Shapley values of one tree: path-dependent, or (with one donor row per query) interventional."""
#     x = np.asarray(x, dtype=np.float32).astype(np.float64)
#     if donor is not None:
#         donor = np.asarray(donor, dtype=np.float32).astype(np.float64)
#         if donor.shape != x.shape:
#             raise ValueError("Each query needs exactly one paired donor row.")
#     phi = np.zeros(x.shape, dtype=np.float64)
#
#     def visit(node, rows, features, zeros, ones, weights):
#         left, right = tree["left"][node], tree["right"][node]
#         if left == -1:
#             # TODO 1: unwind each feature, sum its remaining weights, and add this leaf's contribution into phi.
#             raise NotImplementedError("TODO: contract the leaf path")
#
#         feature = tree["feature"][node]
#         features, zeros, ones = list(features), list(zeros), list(ones)
#         incoming_zero = incoming_one = np.ones(len(rows))
#         if feature in features:
#             # TODO 2: remove this feature's earlier extension and fractions.
#             raise NotImplementedError("TODO: unwind a repeated feature")
#
#         query_left = x[rows, feature] <= tree["threshold"][node]
#         if donor is not None:
#             donor_left = donor[rows, feature] <= tree["threshold"][node]
#         for child, is_left in ((left, True), (right, False)):
#             # TODO 3: compute the present and absent fractions for this child.
#             # TODO 4: combine them with the incoming fractions and prune dead rows.
#             # TODO 5: slice every batched path array, extend once, and recurse.
#             raise NotImplementedError("TODO: recurse into live child paths")
#
#     visit(0, np.arange(len(x)), [], [], [], np.ones((len(x), 1)))
#     return phi
# END EXERCISE
# SOLUTION
def tree_shap(tree: dict, x: np.ndarray, donor: np.ndarray | None = None) -> np.ndarray:
    """Shapley values of one tree: path-dependent, or (with one donor row per query) interventional."""
    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    if donor is not None:
        donor = np.asarray(donor, dtype=np.float32).astype(np.float64)
        if donor.shape != x.shape:
            raise ValueError("Each query needs exactly one paired donor row.")
    phi = np.zeros(x.shape, dtype=np.float64)

    def visit(node, rows, features, zeros, ones, weights):
        left, right = tree["left"][node], tree["right"][node]
        if left == -1:
            for index, feature in enumerate(features):
                other_weights = unwind_path(weights, zeros[index], ones[index])
                phi[rows, feature] += other_weights.sum(1) * (ones[index] - zeros[index]) * tree["value"][node]
            return

        feature = tree["feature"][node]
        features, zeros, ones = list(features), list(zeros), list(ones)
        incoming_zero = incoming_one = np.ones(len(rows))
        if feature in features:
            index = features.index(feature)
            incoming_zero, incoming_one = zeros.pop(index), ones.pop(index)
            weights = unwind_path(weights, incoming_zero, incoming_one)
            features.pop(index)

        query_left = x[rows, feature] <= tree["threshold"][node]
        if donor is not None:
            donor_left = donor[rows, feature] <= tree["threshold"][node]
        for child, is_left in ((left, True), (right, False)):
            present = (query_left == is_left).astype(float)
            absent = (
                (donor_left == is_left).astype(float)
                if donor is not None
                else np.full(len(rows), tree["cover"][child] / tree["cover"][node])
            )
            zero, one = incoming_zero * absent, incoming_one * present
            keep = (zero != 0) | (one != 0)
            if not keep.any():
                continue
            visit(
                child,
                rows[keep],
                features + [feature],
                [z[keep] for z in zeros] + [zero[keep]],
                [o[keep] for o in ones] + [one[keep]],
                extend_path(weights[keep], zero[keep], one[keep]),
            )

    visit(0, np.arange(len(x)), [], [], [], np.ones((len(x), 1)))
    return phi
# END SOLUTION


# HIDE
if MAIN:
    tests.test_tree_shap(tree_shap)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A forest or a boosted ensemble is a weighted sum of trees plus an offset, and Shapley values are linear in the game, so the ensemble's values are the weighted sum of its trees' values. The next cell gives you that wrapper, with the base value (the average prediction the credits start from), for both the path-dependent game and the interventional game with a background.
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ensemble_shap(ensemble: dict, x: np.ndarray, background: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(base, phi) for an ensemble: base (N,) and credits (N, D), so base + phi.sum(1) is the prediction.

    Without a background this is path-dependent TreeSHAP. With one, every query is paired with every background row
    and the credits are averaged over the background (interventional TreeSHAP)."""
    x = np.asarray(x)
    phi = np.zeros(x.shape)
    base = np.full(len(x), float(ensemble["offset"]))
    for tree, weight in zip(ensemble["trees"], ensemble["weights"], strict=True):
        if background is None:
            contribution = tree_shap(tree, x)
            empty = tree_path_game(tree, x[:1], np.zeros((1, x.shape[1]), dtype=bool))[0, 0]
        else:
            queries, donors = np.repeat(x, len(background), axis=0), np.tile(background, (len(x), 1))
            contribution = tree_shap(tree, queries, donors).reshape(len(x), len(background), x.shape[1]).mean(1)
            empty = tree_predict(tree, background).mean()
        phi += weight * contribution
        base += weight * empty
    return base, phi



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the interventional game

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

TreeSHAP computes exact Shapley values of a tree's game quickly, but we also want an answer that does *not* depend on the tree's structure, for any model: the **interventional game**. For a query `x` and a background of rows, the value of coalition `S` is the average prediction over background rows `b` of the hybrid input that takes the features in `S` from `x` and the others from `b`.
Implement `interventional_game(predict, x, background, masks)`, which takes any `predict` mapping `(M, D)` rows to `(M,)` predictions and returns `(N, K)` values. This is the reference for the whole lesson, so it must call `predict` on real hybrid rows: averaging the prediction at the mean of the background is a different (and wrong) game for a nonlinear model.
Do it in chunks of a few queries so the hybrids fit in memory.

<details><summary>Hint</summary>

For a chunk of queries `q` of shape `(c, D)`: `np.where(masks[None, :, None, :], q[:, None, None, :], background[None, None, :, :])` has shape `(c, K, B, D)`. Reshape to `(-1, D)`, call `predict`, reshape the result to `(c, K, B)`, and average over the last axis.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_interventional_game` passed!
```

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def interventional_game(predict: Callable, x: np.ndarray, background: np.ndarray, masks: np.ndarray, chunk: int = 8) -> np.ndarray:
#     """(N, K) coalition values: average prediction over background rows of the hybrid (x in the coalition, background outside)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def interventional_game(predict: Callable, x: np.ndarray, background: np.ndarray, masks: np.ndarray, chunk: int = 8) -> np.ndarray:
    """(N, K) coalition values: average prediction over background rows of the hybrid (x in the coalition, background outside)."""
    result = np.empty((len(x), len(masks)))
    for start in range(0, len(x), chunk):
        query = x[start : start + chunk]
        hybrids = np.where(masks[None, :, None, :], query[:, None, None, :], background[None, None, :, :])
        predictions = predict(hybrids.reshape(-1, x.shape[1]))
        result[start : start + len(query)] = predictions.reshape(len(query), len(masks), len(background)).mean(2)
    return result
# END SOLUTION


# HIDE
if MAIN:
    tests.test_interventional_game(interventional_game)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Real models: the concrete data

Now the real organism. The data loader splits the 1,030 mixes by recipe, so mixes that differ only in age stay together: 758 for training and 272 (153 + 119) that no model has seen. We explain those 272, with a 64-row background drawn from the training rows. We fit a tree, a 32-tree forest and a 48-tree boosted ensemble, plus copies fitted to **shuffled** strengths (a control: there is no signal to attribute).
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

data = utils.load_concrete()
train = data["train"]
x_held = np.concatenate([data["explain"]["x"], data["audit"]["x"]])
y_held = np.concatenate([data["explain"]["y"], data["audit"]["y"]])
background = utils.background_rows(train, size=64, seed=0)
masks = coalition_masks(8)

started = time.perf_counter()
tree_models = utils.fit_tree_models(train)
shuffled_tree_models = utils.fit_tree_models(train, shuffled=True)
ensembles = {name: utils.ensemble_to_dict(model) for name, model in tree_models.items()}
shuffled_ensembles = {name: utils.ensemble_to_dict(model) for name, model in shuffled_tree_models.items()}
for name, model in tree_models.items():
    rmse = np.sqrt(np.mean((model.predict(x_held) - y_held) ** 2))
    print(f"{name}: held-out RMSE {rmse:.1f} MPa; same predictions as our arrays: {np.allclose(ensemble_predict(ensembles[name], x_held), model.predict(x_held))}")
print(f"{len(x_held)} held-out mixes, {len(background)} background rows, {len(masks)} coalitions; fitting took {time.perf_counter() - started:.1f} s")



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">tree: held-out RMSE 9.7 MPa; same predictions as our arrays: True
forest: held-out RMSE 7.6 MPa; same predictions as our arrays: True
boost: held-out RMSE 8.1 MPa; same predictions as our arrays: True
272 held-out mixes, 64 background rows, 256 coalitions; fitting took 1.7 s</pre>

</details>
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Next, the reference: the exact interventional Shapley values of the forest and of the single tree, for all 272 mixes, from your `interventional_game` and `exact_shapley`. That is 272 mixes × 256 coalitions × 64 background rows, about 4.5 million predictions per model.
Then the two TreeSHAP games on the forest. Before you run it:

**Make a prediction first:** path-dependent TreeSHAP is exact for *its* game, which averages by cover instead of by the background. Across the 272 mixes and 8 features, will it be within 0.1 MPa of the interventional reference, within about 1 MPa, or off by several MPa?
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def game_and_credits(predict, rows=None, bg=None):
    """The exact interventional game (N, 256) and its Shapley values (N, 8) for a model's predict function."""
    game = interventional_game(predict, x_held if rows is None else rows, background if bg is None else bg, masks)
    return game, exact_shapley(game)


started = time.perf_counter()
forest_game, forest_exact = game_and_credits(tree_models["forest"].predict)
tree_game, tree_exact = game_and_credits(tree_models["tree"].predict)
shuffled_game, shuffled_exact = game_and_credits(shuffled_tree_models["forest"].predict)
print(f"exact reference for three tree models: {time.perf_counter() - started:.1f} s")

forest_base, forest_path = ensemble_shap(ensembles["forest"], x_held)
forest_base_int, forest_interventional = ensemble_shap(ensembles["forest"], x_held, background)
shuffled_base, shuffled_path = ensemble_shap(shuffled_ensembles["forest"], x_held)
shuffled_prediction = shuffled_tree_models["forest"].predict(x_held)
forest_prediction = tree_models["forest"].predict(x_held)
print(f"path-dependent TreeSHAP:  completeness residual {np.abs(forest_base + forest_path.sum(1) - forest_prediction).max():.1e}, "
      f"mean |error| {np.abs(forest_path - forest_exact).mean():.2f} MPa, max {np.abs(forest_path - forest_exact).max():.2f} MPa")
print(f"interventional TreeSHAP:  completeness residual {np.abs(forest_base_int + forest_interventional.sum(1) - forest_prediction).max():.1e}, "
      f"max |error| {np.abs(forest_interventional - forest_exact).max():.1e} MPa")
print(f"typical size of a credit: mean |exact| = {np.abs(forest_exact).mean():.2f} MPa")



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">exact reference for three tree models: 3.2 s
path-dependent TreeSHAP:  completeness residual 2.8e-14, mean |error| 0.33 MPa, max 1.77 MPa
interventional TreeSHAP:  completeness residual 2.8e-14, max |error| 1.6e-14 MPa
typical size of a credit: mean |exact| = 2.69 MPa</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Path-dependent TreeSHAP is complete to rounding error (the residual is 3e-14 MPa) and exact for *its* game, but its game isn't the interventional one: across the 272 mixes and 8 features it is off by 0.33 MPa on average, and by up to 1.8 MPa on a single feature of a single mix, where a typical credit is 2.7 MPa.
Interventional TreeSHAP, which pairs every query with every background row, matches the reference to 1.6e-14 MPa. So the 0.33 isn't an error in the algorithm. It is the difference between averaging an absent feature by training cover and averaging it over the background rows.

</details>
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - Saabas, the complete control

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Before TreeSHAP, the common way to explain a tree was to walk the path from root to leaf and credit each step's change in expected prediction to the feature that was split on. Implement `saabas(tree, x)`, returning `(base, phi)` with `base` the root's expectation and `phi` the credits. It is cheap and **complete** (`base + phi.sum(1)` is the prediction), but the credit for a feature depends on where in the path it happens to be asked. It's the control for the claim "complete means Shapley".
`expected[node]` is the cover-weighted mean of the leaves below the node, so compute it bottom-up first.

<details><summary>Hint</summary>

Recursively set `expected[leaf] = value[leaf]` and `expected[node] = (cover[left] * expected[left] + cover[right] * expected[right]) / cover[node]`. Then for each row walk from the root; at each node add `expected[child] - expected[node]` to the feature split at that node.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_saabas` passed!
```

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def saabas(tree: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
#     """(base, phi): credit each step down the path, expected[child] - expected[node], to that node's split feature."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def saabas(tree: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(base, phi): credit each step down the path, expected[child] - expected[node], to that node's split feature."""
    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    expected = np.zeros(len(tree["value"]))

    def expectation(node: int) -> float:
        left, right = tree["left"][node], tree["right"][node]
        if left == -1:
            expected[node] = tree["value"][node]
        else:
            expected[node] = (tree["cover"][left] * expectation(left) + tree["cover"][right] * expectation(right)) / tree["cover"][node]
        return expected[node]

    expectation(0)
    phi = np.zeros(x.shape)
    for row, query in enumerate(x):
        node = 0
        while tree["left"][node] != -1:
            feature = tree["feature"][node]
            child = tree["left"][node] if query[feature] <= tree["threshold"][node] else tree["right"][node]
            phi[row, feature] += expected[child] - expected[node]
            node = child
    return np.full(len(x), expected[0]), phi
# END SOLUTION


# HIDE
if MAIN:
    tests.test_saabas(saabas)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Saabas is defined for one tree, and it is linear across trees like everything else here, so the next cell gives you the ensemble version. Then we plot the forest's credits against the reference for both methods, with the shuffled-target forest as a control on the same axes.
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ensemble_saabas(ensemble: dict, x: np.ndarray) -> np.ndarray:
    """Saabas credits (N, D) of an ensemble: the weighted sum of its trees' Saabas credits."""
    return sum(w * saabas(tree, x)[1] for tree, w in zip(ensemble["trees"], ensemble["weights"], strict=True))



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

forest_saabas = ensemble_saabas(ensembles["forest"], x_held)
utils.plot_tree_comparison(forest_exact, forest_path, forest_saabas, shuffled_exact, shuffled_path, path=assets_dir / "tree_methods_vs_exact.png")
plt.show()
print(f"Saabas on the forest: completeness residual {np.abs(forest_base + forest_saabas.sum(1) - forest_prediction).max():.1e}, "
      f"mean |error| {np.abs(forest_saabas - forest_exact).mean():.2f} MPa, max {np.abs(forest_saabas - forest_exact).max():.2f} MPa")
print(f"shuffled-target forest: mean |exact credit| {np.abs(shuffled_exact).mean():.2f} MPa, path-dependent mean |error| {np.abs(shuffled_path - shuffled_exact).mean():.2f} MPa")



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tree_methods_vs_exact.png" width="900">
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Saabas on the forest: completeness residual 2.8e-14, mean |error| 0.75 MPa, max 7.74 MPa
shuffled-target forest: mean |exact credit| 0.68 MPa, path-dependent mean |error| 0.10 MPa</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

**Left.** The teal dots (path-dependent TreeSHAP) hug the diagonal but don't sit on it, and the misses are largest for the biggest credits. The grey dots are the control: a forest fitted to shuffled strengths has nothing to explain, so its credits are small (mean 0.68 MPa against 2.69 MPa for the real forest) and the two games nearly agree (mean difference 0.10 MPa).
**Right.** Saabas is just as complete (residual 3e-14 MPa) but its dots are spread about twice as wide: mean error 0.75 MPa against 0.33, and 7.7 MPa at worst. Complete does not mean Shapley: it is the order in which a path asks its questions, not a coalition average, that decides each feature's share.

</details>
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A library is not an oracle

The `shap` package has a `TreeExplainer`. It is a good check on your code, but not a reference to trust blindly. In path-dependent mode it should reproduce your `ensemble_shap` to rounding error. In interventional mode it should reproduce your reference, since both solve the same game exactly.
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

import shap

explainer_path = shap.TreeExplainer(tree_models["forest"], feature_perturbation="tree_path_dependent")
library_path = explainer_path.shap_values(x_held, check_additivity=False)
explainer_int = shap.TreeExplainer(tree_models["forest"], data=background, feature_perturbation="interventional")
library_int = explainer_int.shap_values(x_held, check_additivity=False)
print(f"TreeExplainer, path-dependent vs your TreeSHAP:   max difference {np.abs(library_path - forest_path).max():.1e} MPa")
print(f"TreeExplainer, interventional vs exact reference: max difference {np.abs(library_int - forest_exact).max():.2f} MPa")
print(f"your interventional TreeSHAP vs exact reference:  max difference {np.abs(forest_interventional - forest_exact).max():.1e} MPa")



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">TreeExplainer, path-dependent vs your TreeSHAP:   max difference 2.8e-14 MPa
TreeExplainer, interventional vs exact reference: max difference 0.38 MPa
your interventional TreeSHAP vs exact reference:  max difference 1.6e-14 MPa</pre>

</details>

The first line agrees to rounding error. The second does not: the library's interventional mode narrows the tree's thresholds to float32 internally, so a mix whose value lands within float32 rounding of a learned threshold is routed to the other branch. Your `tree_predict` rounds the *query* to float32, as scikit-learn does, and keeps the threshold in float64, and so agrees with the model it explains. A library can be the thing that's wrong; your brute-force reference is what lets you tell. The Bonus has the full story.

## Summary of 1️⃣

A tree gives you two missing-feature games: cover-weighted (path-dependent) and background-based (interventional). TreeSHAP computes the exact Shapley values of either without listing coalitions, by tracking one weight per coalition size down each path, and unwinding a feature that repeats.
On our toy, the same function written as two different trees gets different path-dependent credits, (0.9, 0.6) against (0.3, 1.2): that game belongs to the tree. On the forest, path-dependent TreeSHAP is complete and still differs from exact interventional Shapley (mean 0.33 MPa, at most 1.8), interventional TreeSHAP matches it to rounding error, and Saabas is complete and further off (7.7 MPa at worst). A library that agrees with your code is a check; one that doesn't (the interventional `TreeExplainer`, 0.38 MPa away) is a reason to look at your brute-force reference first.
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ DeepSHAP
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Rescale: credit through a ReLU by its secant slope

A neural network has layers where a tree has splits. DeepLIFT's **Rescale** rule explains a network's output change between an input `x` and a *reference* `r` by pushing "multipliers" backwards through the layers, like gradients but with secants.

- A **linear** layer passes a multiplier back through its weights: `m_in = m_out @ W`.
- A **ReLU** layer multiplies by its *secant slope*, `(relu(z) - relu(z_ref)) / (z - z_ref)` where `z` and `z_ref` are its inputs for `x` and `r`, instead of the gradient at `x`. (Where `z == z_ref` the secant is undefined and the gradient is used.)
- The credit for input `i` is `(x_i - r_i) * m_i`. Because each layer's multipliers multiply back to the total change, the credits add up exactly to `f(x) - f(r)`: Rescale is complete for each reference.

**DeepSHAP** averages Rescale over a background of references. It is complete against the background's average prediction. It is *named* after Shapley because for a single linear layer it equals Shapley, but through a ReLU it is a rule, not a game.
Our toy is `f(x) = ReLU(2x₀ + x₁ - 2)` at x = (1, 1) with reference (0, 0): the pre-activation moves from -2 to 1 and the output from 0 to 1, a secant slope of 1/3, so the multipliers are (2/3, 1/3). Exact Shapley says (1/2, 1/2): neither feature alone moves the output (ReLU(0) and ReLU(-1) are both 0), only the pair does, so they should split the credit equally.
The next cell gives you the paired forward pass that collects the secant slopes. You write the backward pass.
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def relu_slopes(model: nn.Sequential, x: t.Tensor, ref: t.Tensor) -> list[t.Tensor]:
    """Run x and ref through an nn.Sequential of Linear and ReLU layers and return, for each ReLU in order, its (N, units) secant slope."""
    a, b = x, ref
    slopes = []
    for layer in model:
        if isinstance(layer, nn.Linear):
            a, b = layer(a), layer(b)
        else:
            out_a, out_b = t.relu(a), t.relu(b)
            delta = a - b
            safe = delta.abs() > 1e-9
            secant = (out_a - out_b) / t.where(safe, delta, t.ones_like(delta))
            slopes.append(t.where(safe, secant, (a > 0).to(a.dtype)))
            a, b = out_a, out_b
    return slopes



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - Rescale multipliers

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Implement `rescale_multipliers(model, slopes)`. `model` is an `nn.Sequential` of `Linear` and `ReLU` layers with a single output unit, and `slopes` is the list from `relu_slopes`. Start with a multiplier of 1 at the output and walk the layers *backwards*: a `Linear` layer maps the multiplier through its weight matrix, and a `ReLU` multiplies it by that layer's slope (use the slopes from the last ReLU to the first). Return the `(N, D)` multipliers on the input.

<details><summary>Hint</summary>

Start with `m = t.ones(N, 1, dtype=t.float64)`, where `N = len(slopes[0])`. For a `Linear` layer, `m = m @ layer.weight` (weight has shape `(out, in)`, so `(N, out) @ (out, in)` is `(N, in)`). For a `ReLU`, `m = m * slopes.pop()`: `pop` takes the last slope, which belongs to the layer you are visiting. Copy the list first so you don't empty the caller's.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_rescale_multipliers` passed!
```

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def rescale_multipliers(model: nn.Sequential, slopes: list[t.Tensor]) -> t.Tensor:
#     """(N, D) Rescale multipliers of a single-output Linear/ReLU network, given the secant slopes of its ReLUs."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def rescale_multipliers(model: nn.Sequential, slopes: list[t.Tensor]) -> t.Tensor:
    """(N, D) Rescale multipliers of a single-output Linear/ReLU network, given the secant slopes of its ReLUs."""
    slopes = list(slopes)
    multiplier = t.ones(len(slopes[0]) if slopes else 1, 1, dtype=t.float64)
    for layer in reversed(list(model)):
        if isinstance(layer, nn.Linear):
            multiplier = multiplier @ layer.weight
        else:
            multiplier = multiplier * slopes.pop()
    return multiplier
# END SOLUTION


# HIDE
if MAIN:
    tests.test_rescale_multipliers(rescale_multipliers, relu_slopes)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - DeepSHAP over a background

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `background_deepshap(model, x, background)`: for each background row `r`, compute `(x - r) * rescale_multipliers(model, relu_slopes(model, x, r))` (broadcast `r` to the shape of `x`), and average over the background rows. Return `(N, D)`. The base value is the model's mean prediction on the background, and `base + credits.sum(1)` should equal `f(x)`.

<details><summary>Hint</summary>

Loop over background rows, `ref = row.expand_as(x)`, and accumulate. Divide by `len(background)` at the end.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_background_deepshap` passed!
```

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def background_deepshap(model: nn.Sequential, x: t.Tensor, background: t.Tensor) -> t.Tensor:
#     """(N, D) DeepSHAP credits: Rescale averaged over the background rows."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def background_deepshap(model: nn.Sequential, x: t.Tensor, background: t.Tensor) -> t.Tensor:
    """(N, D) DeepSHAP credits: Rescale averaged over the background rows."""
    total = t.zeros_like(x)
    for row in background:
        ref = row.expand_as(x)
        total += (x - ref) * rescale_multipliers(model, relu_slopes(model, x, ref))
    return total / len(background)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_background_deepshap(background_deepshap)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the exact reference for a network

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

To judge DeepSHAP we need the exact interventional Shapley values of the same network on the same background. You already have the pieces from Part 1: `interventional_game` takes any `predict` function, and `exact_shapley` turns a game into credits.
Implement `deep_exact_shapley(model, x, background)` for torch tensors: build `predict` from the network, run `interventional_game` over all `2**D` coalitions, and return the `(N, D)` Shapley values as a tensor.

<details><summary>Hint</summary>

`predict = lambda rows: model(t.as_tensor(rows)).squeeze(-1).detach().numpy()` (`.detach()` first, in case the parameters require gradients). Convert `x` and `background` with `.numpy()`, and wrap the result in `t.tensor(...)`.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_deep_exact_shapley` passed!
```

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def deep_exact_shapley(model: nn.Sequential, x: t.Tensor, background: t.Tensor) -> t.Tensor:
#     """(N, D) exact interventional Shapley values of a network, from all 2**D coalitions."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def deep_exact_shapley(model: nn.Sequential, x: t.Tensor, background: t.Tensor) -> t.Tensor:
    """(N, D) exact interventional Shapley values of a network, from all 2**D coalitions."""
    predict = lambda rows: model(t.as_tensor(rows)).squeeze(-1).detach().numpy()
    game = interventional_game(predict, x.numpy(), background.numpy(), coalition_masks(x.shape[1]))
    return t.tensor(exact_shapley(game))
# END SOLUTION


# HIDE
if MAIN:
    tests.test_deep_exact_shapley(deep_exact_shapley)
# END HIDE



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

toy_net = tests._tiny_relu()
toy_point, toy_ref = t.tensor([[1.0, 1.0]], dtype=t.float64), t.zeros(1, 2, dtype=t.float64)
print("Rescale (one reference):", background_deepshap(toy_net, toy_point, toy_ref).squeeze().tolist())
print("exact Shapley:          ", deep_exact_shapley(toy_net, toy_point, toy_ref).squeeze().tolist())



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Rescale (one reference): [0.6666666666666666, 0.3333333333333333]
exact Shapley:           [0.5, 0.5]</pre>

</details>

## DeepSHAP on concrete networks

Three networks with two hidden layers of 32 ReLU units, trained with full-batch Adam on different seeds, a fourth trained on shuffled strengths (the no-signal control), and a ridge model. Each network takes raw ingredient amounts and returns MPa (the standardisation is folded into its first and last layers), so every credit below is in MPa.
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

started = time.perf_counter()
mlps = [utils.fit_mlp(train, seed=seed) for seed in range(3)]
shuffled_mlp = utils.fit_mlp(train, seed=0, shuffled=True)
ridge = utils.fit_ridge(train)
x_t, background_t = t.tensor(x_held), t.tensor(background)


def net_predict(net: nn.Sequential) -> Callable:
    """The network as a numpy function of rows, for interventional_game."""
    return lambda rows: net(t.as_tensor(rows)).squeeze(-1).numpy()


nets = {"MLP seed 0": mlps[0], "MLP seed 1": mlps[1], "MLP seed 2": mlps[2], "MLP, shuffled strengths": shuffled_mlp, "ridge": ridge}
net_games, net_exact = {}, {}
for name, net in nets.items():
    net_games[name], net_exact[name] = game_and_credits(net_predict(net))
    rmse = np.sqrt(np.mean((net_predict(net)(x_held) - y_held) ** 2))
    print(f"{name}: held-out RMSE {rmse:.1f} MPa")
print(f"fitting five models and their exact references: {time.perf_counter() - started:.1f} s")



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">MLP seed 0: held-out RMSE 7.2 MPa
MLP seed 1: held-out RMSE 6.6 MPa
MLP seed 2: held-out RMSE 6.3 MPa
MLP, shuffled strengths: held-out RMSE 25.9 MPa
ridge: held-out RMSE 10.6 MPa
fitting five models and their exact references: 5.2 s</pre>

</details>

Now your DeepSHAP on MLP seed 0 against its exact reference, using the 64-row background.
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

deep0 = background_deepshap(mlps[0], x_t, background_t).numpy()
base0 = net_games["MLP seed 0"][:, 0]
prediction0 = net_predict(mlps[0])(x_held)
error0 = np.abs(deep0 - net_exact["MLP seed 0"])
print(f"DeepSHAP, MLP seed 0: completeness residual {np.abs(base0 + deep0.sum(1) - prediction0).max():.1e}")
print(f"mean |error| {error0.mean():.2f} MPa, max {error0.max():.2f} MPa; typical credit mean |exact| = {np.abs(net_exact['MLP seed 0']).mean():.2f} MPa")



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">DeepSHAP, MLP seed 0: completeness residual 7.1e-14
mean |error| 1.39 MPa, max 9.85 MPa; typical credit mean |exact| = 4.91 MPa</pre>

</details>

**Make a prediction first:** on the toy, one reference gave (2/3, 1/3) against exact (1/2, 1/2). Averaging over 64 references smooths many such splits. Compared with using a single reference row, will the mean error against exact shrink a lot, shrink a little, or not shrink at all? (Each error is measured against exact Shapley on the *same* background.)
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def deepshap_gap(net: nn.Sequential, rows: np.ndarray) -> float:
    """Mean |DeepSHAP - exact| over the 272 mixes and 8 features, for a background of `rows`."""
    exact = exact_shapley(interventional_game(net_predict(net), x_held, rows, masks))
    return float(np.abs(background_deepshap(net, x_t, t.tensor(rows)).numpy() - exact).mean())


sweep_names = ["MLP seed 0", "MLP seed 1", "MLP seed 2", "MLP, shuffled strengths"]
one_row = [np.mean([deepshap_gap(nets[name], background[i : i + 1]) for i in range(5)]) for name in sweep_names]
full = [deepshap_gap(nets[name], background) for name in sweep_names]
for name, small, big in zip(sweep_names, one_row, full, strict=True):
    print(f"{name}: one reference {small:.2f} MPa, 64 references {big:.2f} MPa")
utils.plot_background_sweep(sweep_names, one_row, full, path=assets_dir / "deepshap_background_sweep.png")
plt.show()



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/deepshap_background_sweep.png" width="640">
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">MLP seed 0: one reference 3.27 MPa, 64 references 1.39 MPa
MLP seed 1: one reference 3.09 MPa, 64 references 1.36 MPa
MLP seed 2: one reference 3.38 MPa, 64 references 1.60 MPa
MLP, shuffled strengths: one reference 13.57 MPa, 64 references 4.90 MPa</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

With one reference row, DeepSHAP's mean error is 3.3 MPa on MLP seed 0; with 64 it is 1.4 MPa, less than half but nowhere near zero, against a typical credit of 4.9 MPa. The other two seeds behave the same way (3.1 to 1.4 and 3.4 to 1.6).
Averaging smooths out the individual secant splits but doesn't turn the rule into Shapley, and `shap.DeepExplainer` agrees with your code to 1e-14 MPa, so the remaining gap isn't a bug. The network fitted to shuffled strengths memorised noise: its function is rougher, its credits are as large as the real network's (mean 4.4 MPa), and DeepSHAP's error on it is more than three times larger (4.9 MPa).

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

explainer = shap.DeepExplainer(mlps[0], background_t)
library_deep = np.asarray(explainer.shap_values(x_t, check_additivity=False)).reshape(deep0.shape)
print(f"shap.DeepExplainer vs your DeepSHAP: max difference {np.abs(library_deep - deep0).max():.1e} MPa")



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">shap.DeepExplainer vs your DeepSHAP: max difference 1.4e-14 MPa</pre>

</details>

The library's `DeepExplainer` is the same rule averaged over the same background, so it should match yours to rounding error, and it does. That makes it a check on your code and says nothing about whether the rule is Shapley.

## Summary of 2️⃣

Rescale pushes multipliers back through a network using secant slopes, and gives credits that add up exactly to `f(x) - f(reference)`. DeepSHAP averages that over a background, so it is complete against the background's mean prediction (to 1e-13 MPa here).
That is a rule, not a game: on the toy it said (2/3, 1/3) where Shapley says (1/2, 1/2), and on a concrete network it stays about 1.4 MPa from exact Shapley on average even with 64 references. The library's `DeepExplainer` reproduces your numbers, so the gap belongs to the rule.
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Expected Gradients
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Gradients along a path

A third way to explain a network ignores layers and asks for gradients. **Integrated gradients** takes a straight path from a baseline `b` to the input `x`, and integrates the gradient along it:

$$\phi_i = (x_i - b_i)\int_0^1 \frac{\partial f}{\partial z_i}\big(b + \alpha (x - b)\big)\,d\alpha.$$

By the fundamental theorem of calculus the credits add up to `f(x) - f(b)`: complete for one baseline. **Expected gradients** replaces the single baseline by a background: draw a background row `b` and a fraction `alpha` uniformly at random, take the gradient at that point of the path, multiply by `(x - b)`, and average over many draws.
This is what `shap` calls `GradientExplainer`. Notice what it is not: a coalition average. It never builds a game, so there is no reason for it to equal Shapley, and no reason for it to equal DeepSHAP either.
The toy from the opening: `f(z) = ReLU(z)` at x = 1 against a baseline of -1. The path is `z = -1 + 2α`. The gradient is 0 for α < 1/2 and 1 after, so a single draw gives `(x - b) * grad` = 0 or 2, and the mean over draws is 1 = f(1) - f(-1).
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - points on the path

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `interpolate_paths(x, baseline, alpha, noise=None)`: the point `baseline + alpha * (x - baseline)`, where `alpha` has the shape of `x` without its last axis, and an optional `noise` of the shape of the points is added afterwards. (`shap`'s `GradientExplainer` adds Gaussian noise to the points; we keep that option so you can try it.)

<details><summary>Expected output</summary>

```text
All tests in `test_interpolate_paths` passed!
```

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def interpolate_paths(x: t.Tensor, baseline: t.Tensor, alpha: t.Tensor, noise: t.Tensor | None = None) -> t.Tensor:
#     """Points baseline + alpha * (x - baseline) (+ noise). `alpha` has the shape of `x` without its last axis."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def interpolate_paths(x: t.Tensor, baseline: t.Tensor, alpha: t.Tensor, noise: t.Tensor | None = None) -> t.Tensor:
    """Points baseline + alpha * (x - baseline) (+ noise). `alpha` has the shape of `x` without its last axis."""
    points = baseline + alpha[..., None] * (x - baseline)
    return points if noise is None else points + noise
# END SOLUTION


# HIDE
if MAIN:
    tests.test_interpolate_paths(interpolate_paths)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - gradient contributions

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Implement `expected_gradient_samples(model, x, baselines, alphas, noise=None)`. `x` has shape `(N, D)`, `baselines` `(N, K, D)` (K sampled baselines per query), `alphas` `(N, K)`, and `noise` is `None` or `(N, K, D)`. For each of the `N * K` pairs, take the points from `interpolate_paths`, compute the gradient of the model's output with respect to those points, and multiply by `(x - baseline)`. Return the `(N, K, D)` contributions, one per draw, *before* averaging.

<details><summary>Hint</summary>

Reshape the points to `(N * K, D)` and call `.requires_grad_(True)`. The rows are independent, so `model(points).sum()` has the right gradient for every row: `t.autograd.grad(output, points)[0]`. Reshape the gradient back to `(N, K, D)`, and multiply by `x[:, None, :] - baselines`. The model's own parameters don't need gradients. Wrap the forward pass in `with t.enable_grad():` so it also works if you've turned gradients off.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_expected_gradient_samples` passed!
```

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def expected_gradient_samples(model: nn.Module, x: t.Tensor, baselines: t.Tensor, alphas: t.Tensor, noise: t.Tensor | None = None) -> t.Tensor:
#     """(N, K, D) contributions (x - baseline) * gradient of the model at the path point, one per draw."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def expected_gradient_samples(model: nn.Module, x: t.Tensor, baselines: t.Tensor, alphas: t.Tensor, noise: t.Tensor | None = None) -> t.Tensor:
    """(N, K, D) contributions (x - baseline) * gradient of the model at the path point, one per draw."""
    n, k, d = baselines.shape
    points = interpolate_paths(x[:, None, :], baselines, alphas, noise).reshape(n * k, d).requires_grad_(True)
    with t.enable_grad():
        (gradient,) = t.autograd.grad(model(points).sum(), points)
    return (x[:, None, :] - baselines) * gradient.reshape(n, k, d)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_expected_gradient_samples(expected_gradient_samples)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - expected gradients

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `expected_gradients(model, x, background, num_samples, seed=0, noise_std=0.0)`. For each query draw `num_samples` background rows uniformly *with replacement* and `num_samples` fractions `alpha ~ U[0, 1]` from a seeded `t.Generator`, optionally draw Gaussian noise with standard deviation `noise_std` for each point, and average `expected_gradient_samples` over the draws. Return `(N, D)`.

<details><summary>Hint</summary>

`generator = t.Generator().manual_seed(seed)`. `t.randint(len(background), (N, K), generator=generator)` indexes `background` to give `(N, K, D)` baselines; `t.rand(N, K, generator=generator, dtype=t.float64)` gives the alphas; `t.randn(N, K, D, generator=generator, dtype=t.float64) * noise_std` the noise (use `None` when `noise_std` is 0).

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_expected_gradients` passed!
```

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def expected_gradients(model: nn.Module, x: t.Tensor, background: t.Tensor, num_samples: int, seed: int = 0, noise_std: float = 0.0) -> t.Tensor:
#     """(N, D) expected-gradients credits from `num_samples` random (baseline, alpha) draws per query."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def expected_gradients(model: nn.Module, x: t.Tensor, background: t.Tensor, num_samples: int, seed: int = 0, noise_std: float = 0.0) -> t.Tensor:
    """(N, D) expected-gradients credits from `num_samples` random (baseline, alpha) draws per query."""
    generator = t.Generator().manual_seed(seed)
    n, d = x.shape
    index = t.randint(len(background), (n, num_samples), generator=generator)
    alphas = t.rand(n, num_samples, generator=generator, dtype=t.float64)
    noise = noise_std * t.randn(n, num_samples, d, generator=generator, dtype=t.float64) if noise_std else None
    return expected_gradient_samples(model, x, background[index], alphas, noise).mean(1)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_expected_gradients(expected_gradients)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One more tool, given to you: the **deterministic** version. Instead of random draws, use every background row and Gauss-Legendre quadrature nodes along each path. For a linear model it is exact, which makes it a clean control.
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def eg_quadrature(model: nn.Module, x: t.Tensor, background: t.Tensor, num_nodes: int) -> t.Tensor:
    """Expected gradients with no sampling: every background row, `num_nodes` Gauss-Legendre points on every path."""
    nodes, weights = np.polynomial.legendre.leggauss(num_nodes)
    alphas, weights = t.tensor((nodes + 1) / 2), t.tensor(weights / 2)
    total = t.zeros_like(x)
    for row in background:
        samples = expected_gradient_samples(model, x, row.expand(len(x), num_nodes, -1), alphas.expand(len(x), num_nodes))
        total += (samples * weights[None, :, None]).sum(1)
    return total / len(background)



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** on MLP seed 0, with 16 samples per mix, what is the median (over mixes) of the mean absolute credit error against exact Shapley: about 0.3 MPa, 3 MPa or 30 MPa? Then with 256 samples? And will the ridge model's error (a model where the gradient is constant) behave like the MLP's?
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ks = [4, 16, 64, 256]
exact0 = net_exact["MLP seed 0"]


def eg_median_error(net: nn.Sequential, exact: np.ndarray, k: int, seed: int) -> float:
    """Median over mixes of the mean absolute credit error of Expected Gradients with k samples."""
    credits = expected_gradients(net, x_t, background_t, k, seed=seed).numpy()
    return float(np.median(np.abs(credits - exact).mean(1)))


def eg_median_residual(net: nn.Sequential, base: np.ndarray, k: int, seed: int) -> float:
    """Median over mixes of |base + sum of credits - prediction|: how far k samples are from complete."""
    credits = expected_gradients(net, x_t, background_t, k, seed=seed).numpy()
    return float(np.median(np.abs(base + credits.sum(1) - net_predict(net)(x_held))))


started = time.perf_counter()
mlp_errors = [[eg_median_error(mlps[0], exact0, k, seed) for seed in range(5)] for k in ks]
ridge_errors = [[eg_median_error(ridge, net_exact["ridge"], k, seed) for seed in range(5)] for k in ks]
for k, mlp_row, ridge_row in zip(ks, mlp_errors, ridge_errors, strict=True):
    residual = np.median([eg_median_residual(mlps[0], net_games["MLP seed 0"][:, 0], k, seed) for seed in range(5)])
    print(f"K = {k:>3}: MLP median error {np.median(mlp_row):.2f} MPa (seeds {min(mlp_row):.2f} to {max(mlp_row):.2f}), ridge {np.median(ridge_row):.2f} MPa; MLP median completeness residual {residual:.2f} MPa")
print(f"{time.perf_counter() - started:.1f} s")
utils.plot_eg_sweep(ks, mlp_errors, ridge_errors, path=assets_dir / "expected_gradients_sweep.png")
plt.show()



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/expected_gradients_sweep.png" width="620">
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">K =   4: MLP median error 4.74 MPa (seeds 4.62 to 4.95), ridge 2.12 MPa; MLP median completeness residual 10.37 MPa
K =  16: MLP median error 2.78 MPa (seeds 2.68 to 2.93), ridge 1.04 MPa; MLP median completeness residual 5.79 MPa
K =  64: MLP median error 1.78 MPa (seeds 1.77 to 1.84), ridge 0.51 MPa; MLP median completeness residual 2.79 MPa
K = 256: MLP median error 1.39 MPa (seeds 1.36 to 1.40), ridge 0.26 MPa; MLP median completeness residual 1.53 MPa
0.2 s</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The MLP's error falls from 4.7 MPa at K = 4 to 1.4 MPa at K = 256, but the ridge control falls faster, and along a straight line on these axes: 2.1, 1.0, 0.5, 0.26 MPa, a factor of two for every four times the samples, the 1/√K of pure sampling noise. The MLP's curve bends away from that line: each step buys less than the last.
So part of the MLP's error is sampling noise, and part is not. The completeness residual (how far the credits plus base are from the prediction) is a different story: for the MLP its median falls steadily, from 10.4 MPa at K = 4 to 1.5 MPa at K = 256. Expected gradients is complete in expectation over its draws, not for any one of them.

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

import copy

net32 = copy.deepcopy(mlps[0]).float()
library_grad = np.asarray(shap.GradientExplainer(net32, background_t.float()).shap_values(x_t.float(), nsamples=200)).reshape(deep0.shape)
ours_200 = expected_gradients(mlps[0], x_t, background_t, 200, seed=0).numpy()
print(f"200 samples, error against exact: shap.GradientExplainer {np.abs(library_grad - exact0).mean():.2f} MPa, yours {np.abs(ours_200 - exact0).mean():.2f} MPa")



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">200 samples, error against exact: shap.GradientExplainer 1.55 MPa, yours 1.53 MPa</pre>

</details>

The library is a random estimator too, so it can't match yours draw for draw. But it lands as far from exact Shapley as yours does, which is the evidence that it estimates the same thing.

## Summary of 3️⃣

Integrated gradients is a path integral that is exactly complete for one baseline. Expected gradients averages it over random baselines and path points, so it is complete only on average: with 64 draws a mix's credits and base can miss the prediction by 17 MPa at worst, and the median miss falls steadily with K.
Its error against exact Shapley falls like 1/√K on a linear model, and bends away from that on the MLP. `shap.GradientExplainer` lands as far from exact Shapley as your estimator does.
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Complete but different
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Ranking features by credit

All three methods give each feature a credit, and all are complete. A natural question is whether they at least *agree about which features matter*. Rank a mix's features by the size of their credit, then switch features from the background to the mix in that order, one at a time, and watch how far the model's prediction moves. An ordering that finds the influential features first moves it fast; a random ordering moves it slowly.
You don't need new model runs for this: the exact interventional game already holds `v(S)` for every coalition `S`. If `S_k` is the set of the `k` top-ranked features, the curve is `|v(S_k) - v(∅)|`, averaged over mixes.
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - ranked replacement curves

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Implement `ranked_replacement_curves(game, attributions)`. `game` has shape `(N, 2**D)` (coalition values, bit `j` set means feature `j` is switched to the mix) and `attributions` has shape `(N, D)`. For each row, sort the features by `|attribution|`, largest first, and let `S_k` be the first `k`. Return the length `D + 1` curve whose entry `k` is `|v(S_k) - v(∅)|` averaged over the rows. Every ordering starts at 0 and ends at the same value, `mean |v(all) - v(∅)|`.

<details><summary>Hint</summary>

`order = np.argsort(-np.abs(attributions), axis=1, kind="stable")`. Keep a running integer bitmask per row, `mask |= 1 << order[:, k]`, and look up `game[np.arange(N), mask]`.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_ranked_replacement_curves` passed!
```

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def ranked_replacement_curves(game: np.ndarray, attributions: np.ndarray) -> np.ndarray:
#     """(D+1,) curve: mean over rows of |v(top-k features by |attribution|) - v(empty)|, k = 0 .. D."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def ranked_replacement_curves(game: np.ndarray, attributions: np.ndarray) -> np.ndarray:
    """(D+1,) curve: mean over rows of |v(top-k features by |attribution|) - v(empty)|, k = 0 .. D."""
    n, d = attributions.shape
    order = np.argsort(-np.abs(attributions), axis=1, kind="stable")
    rows = np.arange(n)
    mask = np.zeros(n, dtype=int)
    curve = np.zeros(d + 1)
    for k in range(d):
        mask = mask | (1 << order[:, k])
        curve[k + 1] = np.abs(game[rows, mask] - game[:, 0]).mean()
    return curve
# END SOLUTION


# HIDE
if MAIN:
    tests.test_ranked_replacement_curves(ranked_replacement_curves)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature result

Everything so far goes into one figure, drawn from your own implementations, for the 272 held-out mixes.
**Top row:** each method's credit against the exact interventional Shapley credit, one dot per mix and feature. TreeSHAP is on the forest, DeepSHAP and Expected Gradients (64 samples) on MLP seed 0. On the same axes: Saabas, a forest and an MLP fitted to shuffled strengths (they have no signal, so their credits should be small), and the ridge model, which every method should explain exactly.
**Bottom row:** one mix explained by every method (a waterfall of per-feature credits), and the replacement curves of the three orderings against 100 random orderings.

**Make a prediction first:** will the dots lie on the diagonal (same numbers) or scatter around it (complete but different)? Which of the three methods will scatter least, and will the ridge model's dots sit on the line? And will the three methods' *orderings* of the features move the prediction as quickly as the exact ordering does?
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

started = time.perf_counter()
game0, exact0 = net_games["MLP seed 0"], net_exact["MLP seed 0"]
deep = {name: background_deepshap(net, x_t, background_t).numpy() for name, net in nets.items()}
grad = {name: expected_gradients(nets[name], x_t, background_t, 64, seed=0).numpy() for name in ["MLP seed 0", "MLP, shuffled strengths"]}
grad["ridge"] = eg_quadrature(ridge, x_t, background_t, 8).numpy()


def completeness(base: np.ndarray, credits: np.ndarray, prediction: np.ndarray) -> float:
    """Largest gap between base + sum of credits and the prediction."""
    return float(np.abs(base + credits.sum(1) - prediction).max())


predictions = {name: net_predict(net)(x_held) for name, net in nets.items()}
table = [
    ("TreeSHAP, path-dependent (forest)", completeness(forest_base, forest_path, forest_prediction), forest_path, forest_exact),
    ("Saabas (forest; control)", completeness(forest_base, forest_saabas, forest_prediction), forest_saabas, forest_exact),
    ("DeepSHAP (MLP seed 0)", completeness(game0[:, 0], deep["MLP seed 0"], predictions["MLP seed 0"]), deep["MLP seed 0"], exact0),
    ("Expected Gradients, 64 samples (MLP seed 0)", completeness(game0[:, 0], grad["MLP seed 0"], predictions["MLP seed 0"]), grad["MLP seed 0"], exact0),
    ("TreeSHAP (forest, shuffled strengths; control)", completeness(shuffled_base, shuffled_path, shuffled_prediction), shuffled_path, shuffled_exact),
    ("DeepSHAP (MLP, shuffled strengths; control)", completeness(net_games["MLP, shuffled strengths"][:, 0], deep["MLP, shuffled strengths"], predictions["MLP, shuffled strengths"]), deep["MLP, shuffled strengths"], net_exact["MLP, shuffled strengths"]),
    ("Expected Gradients, 64 (MLP, shuffled; control)", completeness(net_games["MLP, shuffled strengths"][:, 0], grad["MLP, shuffled strengths"], predictions["MLP, shuffled strengths"]), grad["MLP, shuffled strengths"], net_exact["MLP, shuffled strengths"]),
    ("DeepSHAP (ridge; control)", completeness(net_games["ridge"][:, 0], deep["ridge"], predictions["ridge"]), deep["ridge"], net_exact["ridge"]),
    ("Expected Gradients, quadrature (ridge; control)", completeness(net_games["ridge"][:, 0], grad["ridge"], predictions["ridge"]), grad["ridge"], net_exact["ridge"]),
]
print(f"{'method':<50}{'completeness':>14}{'max |error|':>13}{'mean |error|':>14}{'mean |exact|':>14}")
for name, residual, credits, exact in table:
    print(f"{name:<50}{residual:>11.1e} MPa{np.abs(credits - exact).max():>9.2f} MPa{np.abs(credits - exact).mean():>10.2f} MPa{np.abs(exact).mean():>10.2f} MPa")



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">method                                              completeness  max |error|  mean |error|  mean |exact|
TreeSHAP, path-dependent (forest)                     2.8e-14 MPa     1.77 MPa      0.33 MPa      2.69 MPa
Saabas (forest; control)                              2.8e-14 MPa     7.74 MPa      0.75 MPa      2.69 MPa
DeepSHAP (MLP seed 0)                                 7.1e-14 MPa     9.85 MPa      1.39 MPa      4.91 MPa
Expected Gradients, 64 samples (MLP seed 0)           1.7e+01 MPa    14.39 MPa      1.89 MPa      4.91 MPa
TreeSHAP (forest, shuffled strengths; control)        2.8e-14 MPa     0.47 MPa      0.10 MPa      0.68 MPa
DeepSHAP (MLP, shuffled strengths; control)           9.9e-14 MPa    48.70 MPa      4.90 MPa      4.43 MPa
Expected Gradients, 64 (MLP, shuffled; control)       3.7e+01 MPa    58.34 MPa      5.70 MPa      4.43 MPa
DeepSHAP (ridge; control)                             2.8e-14 MPa     0.00 MPa      0.00 MPa      4.32 MPa
Expected Gradients, quadrature (ridge; control)       2.8e-14 MPa     0.00 MPa      0.00 MPa      4.32 MPa</pre>

</details>

Every row is complete (Expected Gradients only up to its sampling error), and the ridge rows match exact Shapley to rounding error: the control behaves. Now the figure.
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def panel_note(credits: np.ndarray, exact: np.ndarray, residual: float) -> str:
    return f"max |error| {np.abs(credits - exact).max():.1f} MPa\nmean |error| {np.abs(credits - exact).mean():.2f} MPa\ncompleteness {residual:.0e} MPa"


tree_panel = (
    [
        ("forest, path-dependent TreeSHAP", forest_exact, forest_path, utils.TREE, 0.5),
        ("Saabas (control)", forest_exact, forest_saabas, utils.GRAD, 0.35),
        ("forest fitted to shuffled strengths (control)", shuffled_exact, shuffled_path, utils.CONTROL, 0.6),
    ],
    panel_note(forest_path, forest_exact, table[0][1]),
)
deep_panel = (
    [
        ("MLP seed 0", exact0, deep["MLP seed 0"], utils.DEEP, 0.5),
        ("MLP fitted to shuffled strengths (control)", net_exact["MLP, shuffled strengths"], deep["MLP, shuffled strengths"], utils.CONTROL, 0.6),
        ("ridge (control)", net_exact["ridge"], deep["ridge"], "#222222", 0.8),
    ],
    panel_note(deep["MLP seed 0"], exact0, table[2][1]),
)
grad_panel = (
    [
        ("MLP seed 0, 64 samples", exact0, grad["MLP seed 0"], utils.GRAD, 0.5),
        ("MLP fitted to shuffled strengths (control)", net_exact["MLP, shuffled strengths"], grad["MLP, shuffled strengths"], utils.CONTROL, 0.6),
        ("ridge, quadrature (control)", net_exact["ridge"], grad["ridge"], "#222222", 0.8),
    ],
    panel_note(grad["MLP seed 0"], exact0, table[3][1]),
)

# one mix, explained by every method: the mix whose largest DeepSHAP error is the median over mixes
worst_per_mix = np.abs(deep["MLP seed 0"] - exact0).max(1)
mix = int(np.argsort(worst_per_mix)[len(worst_per_mix) // 2])
forest_row = (
    f"mix {mix}, forest: base {forest_base[mix]:.1f} MPa, prediction {forest_prediction[mix]:.1f} MPa",
    [("exact", forest_exact[mix], utils.EXACT), ("TreeSHAP", forest_path[mix], utils.TREE), ("Saabas", forest_saabas[mix], utils.GRAD)],
)
mlp_row = (
    f"mix {mix}, MLP seed 0: base {game0[mix, 0]:.1f} MPa, prediction {predictions['MLP seed 0'][mix]:.1f} MPa",
    [("exact", exact0[mix], utils.EXACT), ("DeepSHAP", deep["MLP seed 0"][mix], utils.DEEP), ("Expected Gradients", grad["MLP seed 0"][mix], utils.GRAD)],
)
rng = np.random.default_rng(0)
random_curves = np.array([ranked_replacement_curves(game0, rng.normal(size=exact0.shape)) for _ in range(100)])
curves = [
    ("exact Shapley order", ranked_replacement_curves(game0, exact0), utils.EXACT),
    ("DeepSHAP order", ranked_replacement_curves(game0, deep["MLP seed 0"]), utils.DEEP),
    ("Expected Gradients order", ranked_replacement_curves(game0, grad["MLP seed 0"]), utils.GRAD),
]
utils.plot_signature(tree_panel, deep_panel, grad_panel, forest_row, mlp_row, (curves, random_curves), path=assets_dir / "complete_but_different.png")
plt.show()
print(f"mix {mix}: " + ", ".join(f"{name} {value:g}" for name, value in zip(utils.FEATURES, x_held[mix], strict=True)))
print(f"{'':<14}{'exact':>8}{'DeepSHAP':>10}{'EG, K=64':>10}")
for name, a, b, c in zip(utils.FEATURES, exact0[mix], deep["MLP seed 0"][mix], grad["MLP seed 0"][mix], strict=True):
    print(f"{name:<14}{a:>8.2f}{b:>10.2f}{c:>10.2f}")
for name, curve, _ in curves:
    print(f"{name}: first two features move the prediction by {curve[2]:.2f} MPa, all eight by {curve[-1]:.2f} MPa")
print(f"random orders: first two move it by {random_curves[:, 2].mean():.2f} MPa (10-90%: {np.percentile(random_curves[:, 2], 10):.2f} to {np.percentile(random_curves[:, 2], 90):.2f})")
print(f"{time.perf_counter() - started:.1f} s")



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/complete_but_different.png" width="1100">
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">mix 52: cement 446, slag 24, fly ash 79, water 162, superplast. 11.6, coarse agg. 967, fine agg. 712, age 3
                 exact  DeepSHAP  EG, K=64
cement           24.23     25.49     31.34
slag             -6.41     -5.73     -6.55
fly ash           1.79     -0.37     -0.06
water             3.45      5.09      9.10
superplast.      -4.15     -1.10     -5.88
coarse agg.      -0.76     -0.86     -2.11
fine agg.        -3.65     -6.28     -6.65
age             -22.13    -23.86    -22.37
exact Shapley order: first two features move the prediction by 10.43 MPa, all eight by 12.86 MPa
DeepSHAP order: first two features move the prediction by 10.71 MPa, all eight by 12.86 MPa
Expected Gradients order: first two features move the prediction by 11.16 MPa, all eight by 12.86 MPa
random orders: first two move it by 7.19 MPa (10-90%: 6.80 to 7.56)
0.8 s</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

**Top row: complete, but not equal.** TreeSHAP's dots hug the diagonal (mean error 0.33 MPa, at worst 1.8), DeepSHAP's spread around it (1.39 MPa, 9.8 at worst) and Expected Gradients' spread further (1.89 MPa, 14.4 at worst). TreeSHAP and DeepSHAP add up to the prediction to rounding error (completeness 3e-14 and 7e-14 MPa). Expected Gradients, with 64 draws, doesn't even do that: at worst a mix is 17 MPa off, because it is complete only on average.
The controls say what the gap is not. On the ridge model (black dots) DeepSHAP and Expected Gradients with quadrature sit exactly on the diagonal, so nothing is wrong with the code or the reference; the gap comes from the network's nonlinearity. Saabas, in orange on the left, is complete and further off than TreeSHAP. The models fitted to shuffled strengths are the rougher functions: for the forest the credits shrink (mean 0.68 MPa) and so does the error (0.10), but the shuffled MLP memorised noise, and both DeepSHAP and Expected Gradients are much further from exact on it (4.9 and 5.7 MPa mean, against 1.4 and 1.9).
**Bottom left and middle: one mix.** The bars are the steps of the waterfall that takes mix 52 from the base value to its prediction. All three methods give the age a large negative credit and the cement a large positive one, but not the same one: for the cement, exact Shapley says +24.2 MPa, DeepSHAP +25.5 and Expected Gradients +31.3; for the water, +3.5, +5.1 and +9.1; and for the fly ash DeepSHAP says -0.4 where exact Shapley says +1.8. **Bottom right: the orderings.** After switching just two features from the background to the mix, the exact ordering has moved the prediction by 10.4 MPa, DeepSHAP's by 10.7 and Expected Gradients' by 11.2, against 7.2 MPa for random orders (10 to 90 percent: 6.8 to 7.6). The three methods disagree about how much each feature gets, but largely agree about which features matter. The exact order isn't even the one that moves the prediction fastest.

</details>
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - change the mix and the background

Pick a held-out mix with `PLAY_MIX` (0 to 271) and a background size with `PLAY_BACKGROUND_SIZE` (up to 64; background rows are the first training rows drawn by `PLAY_SEED`). The cell recomputes the exact reference for MLP seed 0 on that background, and prints each method's credits and error for that mix.
Before you run it, predict which method will move the most when you shrink the background: DeepSHAP, or Expected Gradients (64 samples)?
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_MIX = mix
PLAY_BACKGROUND_SIZE = 16
PLAY_SEED = 1

play_background = utils.background_rows(train, PLAY_BACKGROUND_SIZE, PLAY_SEED)
play_game = interventional_game(net_predict(mlps[0]), x_held[PLAY_MIX : PLAY_MIX + 1], play_background, masks)
play_exact = exact_shapley(play_game)[0]
play_x, play_bg = x_t[PLAY_MIX : PLAY_MIX + 1], t.tensor(play_background)
play_deep = background_deepshap(mlps[0], play_x, play_bg).numpy()[0]
play_grad = expected_gradients(mlps[0], play_x, play_bg, 64, seed=0).numpy()[0]
print(f"mix {PLAY_MIX}, background of {PLAY_BACKGROUND_SIZE} rows (seed {PLAY_SEED}); credits in MPa")
print(f"{'':<14}{'exact':>8}{'DeepSHAP':>10}{'EG, K=64':>10}")
for name, a, b, c in zip(utils.FEATURES, play_exact, play_deep, play_grad, strict=True):
    print(f"{name:<14}{a:>8.2f}{b:>10.2f}{c:>10.2f}")
print(f"largest error: DeepSHAP {np.abs(play_deep - play_exact).max():.2f} MPa, Expected Gradients {np.abs(play_grad - play_exact).max():.2f} MPa")



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">mix 52, background of 16 rows (seed 1); credits in MPa
                 exact  DeepSHAP  EG, K=64
cement           20.26     23.06     29.54
slag             -4.55     -5.04     -5.44
fly ash           2.87      3.65      3.07
water             5.15      6.74      6.25
superplast.      -4.02     -3.03     -4.29
coarse agg.      -1.77     -1.54     -2.14
fine agg.        -4.27     -6.55     -8.68
age             -23.01    -26.63    -28.43
largest error: DeepSHAP 3.62 MPa, Expected Gradients 9.29 MPa</pre>

</details>

## Summary of 4️⃣

TreeSHAP and DeepSHAP are complete to rounding error and Expected Gradients is complete on average, yet each is a different number from exact interventional Shapley: up to 1.8, 9.8 and 14.4 MPa per feature per mix. On a ridge model all of them are exact, which is why we believe the gap is the methods' and not ours.
Their rankings of the features move the prediction nearly as fast as the exact ranking does, and much faster than random ones, so the disagreement is mostly about sizes, not about which features matter.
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
You've built TreeSHAP, DeepSHAP and Expected Gradients, compared them with exact Shapley on concrete models, and drawn the figure where all three are complete and different. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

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

**Scoring.** The right interval earns full points and a neighbouring interval earns half; a ranking earns one point for each pair of runs you order correctly. There are 14 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson. In your runs, on the 272 held-out mixes with a 64-row background:

- path-dependent TreeSHAP on the depth-6 forest was off from exact interventional Shapley by 0.33 MPa on average;
- DeepSHAP on MLP seed 0 was off by 1.39 MPa on average;
- Expected Gradients on MLP seed 0 with 4, 16, 64 and 256 samples per mix had a median error of 4.7, 2.8, 1.8 and 1.4 MPa.
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A model it should explain exactly &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In the signature figure, DeepSHAP on the ridge model matched exact Shapley, and on MLP seed 0 it did not.

**This question changes.** The background shrinks to 4 rows. Both DeepSHAP and the exact reference use the same 4 rows.

```diff
- background_deepshap(ridge, x_t, background_t)
+ background_deepshap(ridge, x_t, background_t[:4])
```

**Does DeepSHAP still equal exact Shapley on the ridge model (to rounding error)?** Answer `yes` or `no`.
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. A 16-row background &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 you measured DeepSHAP's mean error against exact Shapley on MLP seed 0 with 64 background rows, and with a single one.

**This question changes.** The background: 16 rows, drawn with seed 0. The exact reference uses the same 16 rows.

```diff
- background_deepshap(mlps[0], x_t, background_t)
+ background_deepshap(mlps[0], x_t, t.tensor(utils.background_rows(train, 16, seed=0)))
```

**What is the mean |DeepSHAP - exact| over the 272 mixes and 8 features?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.8 MPa | 0.8 to 1.2 MPa | 1.2 to 1.7 MPa | 1.7 to 2.5 MPa | 2.5 MPa or more |
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Many more samples &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you measured the median-over-mixes error of Expected Gradients on MLP seed 0 for K = 4, 16, 64 and 256 samples.

**This question changes.** The number of samples: 2,048.

```diff
- expected_gradients(mlps[0], x_t, background_t, 256, seed=0)
+ expected_gradients(mlps[0], x_t, background_t, 2048, seed=0)
```

**What is the median over mixes of the mean absolute error against exact Shapley?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 MPa | 0.3 to 0.6 MPa | 0.6 to 0.9 MPa | 0.9 to 1.15 MPa | 1.15 MPa or more |
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Another network &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In the signature figure you drew the replacement curves of three orderings for MLP seed 0.

**This question changes.** The network: MLP seed 1, which you haven't drawn.

```diff
- ranked_replacement_curves(game0, exact0)  # and deep["MLP seed 0"], grad["MLP seed 0"]
+ ranked_replacement_curves(net_games["MLP seed 1"], net_exact["MLP seed 1"])  # and DeepSHAP, Expected Gradients (64 samples, seed 0)
```

**Where the curve has switched two features (k = 2), how much has each ordering moved the prediction?** Rank A = exact Shapley's ordering, B = DeepSHAP's ordering and C = Expected Gradients' ordering from lowest to highest, using `=` when two are within 0.4 MPa of each other.
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A much deeper forest &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 1 you measured how far path-dependent TreeSHAP is from the exact interventional reference on a depth-6 forest.

**This question changes.** The forest's maximum depth: 12 (all other settings, including 8 samples per leaf, stay). The exact reference is recomputed for the new forest.

```diff
- utils.fit_tree_models(train)["forest"]
+ utils.fit_tree_models(train, depth=12)["forest"]
```

**What is the mean |path-dependent TreeSHAP - exact interventional Shapley|?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.6 MPa | 0.6 to 1.0 MPa | 1.0 to 1.5 MPa | 1.5 to 2.5 MPa | 2.5 MPa or more |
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
    "Q1": "",  # "yes" or "no"
    "Q2": "",  # "a" to "e"
    "Q3": "",
    "Q4": "",  # e.g. "C < B = A", from lowest to highest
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
    "Q1": Word("yes", points=2, choices=("yes", "no")),
    "Q2": Interval("c", points=3),
    "Q3": Interval("e", points=3),
    "Q4": Ranking("C = B < A"),
    "Q5": Interval("a", points=3),
})
quiz.score(my_answers)



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a model it should explain exactly</summary>

On the ridge model with 4 background rows, DeepSHAP's largest error against exact Shapley is **5.3e-14 MPa** over all 272 mixes and 8 features: it still equals exact Shapley (the live answer).

**Answer: yes.**

**The mental model.** The ridge model has no ReLU, so there is no secant slope to get wrong: Rescale's multipliers are the weights, and the credit is `w_i * (x_i - mean of the background's feature i)`. That is also exactly the Shapley value of a linear model on any background, however small. In the signature figure the ridge dots sat on the diagonal for this reason, and 4 rows are as good as 64.

If you chose no, you carried over the MLP's background dependence (3.3 MPa with one row) to a model that has nothing nonlinear for the background to expose.
</details>

<details>
<summary>Reveal - Q2: a 16-row background</summary>

With a 16-row background DeepSHAP's mean error is **1.43 MPa** (seeds 0, 1, 2: 1.43, 1.47, 1.57), against 1.39 for 64 rows and 3.27 for one row.

**Answer: c.**

**The mental model.** The gap belongs to the Rescale rule, not to a shortage of references. A handful of references already average over the variation in secant slopes; after that the error is nearly flat. Part 2 showed that 64 references only halve the one-row error, and 16 gets almost all of that halving.

If you chose d, you interpolated on a log scale between one row and 64 and expected the error to fall steadily. If you chose a or b, you expected a big enough background to make DeepSHAP close to exact.
</details>

<details>
<summary>Reveal - Q3: many more samples</summary>

With 2,048 samples the median-over-mixes error is **1.25 MPa** (seeds 0, 1, 2: 1.25, 1.28, 1.25), against 1.39 at K = 256. The deterministic limit, every background row with 64 quadrature nodes along each path, is **1.22 MPa**.

**Answer: e.**

**The mental model.** Sampling noise falls like 1/√K, which is what the ridge control did (0.26 MPa at K = 256, and 0.09 at 2,048). The MLP's error did not: most of it is the difference between what expected gradients estimates and what Shapley defines. Eight times the samples buy 0.14 MPa. The error approaches the limit of the estimator, not zero.

If you chose a to c, you extrapolated the ridge's straight line. If you chose d, you saw the bend but expected it to carry on.
</details>

<details>
<summary>Reveal - Q4: another network</summary>

On MLP seed 1, after the first two features of each ordering are switched, the prediction has moved by **11.46 MPa** for the exact ordering (A), **10.87** for DeepSHAP's (B) and **10.80** for Expected Gradients' (C; seeds 0, 1, 2: 10.80, 10.59, 10.88). Random orders move it by 7.29.

**Answer: C = B < A.**

**The mental model.** All three orderings do far better than random ones (7.3), which is the "ranks agree" finding from the signature figure. Among the three, the exact order is best here by about 0.6 MPa, and DeepSHAP and Expected Gradients tie within 0.4. On MLP seed 0 the order was the opposite way round: the exact ordering was slightly *behind* (10.4 against 10.7 and 11.2). Which ordering moves the prediction fastest differs between networks, and by much less than the gap to random orders.

If you put A lowest, you carried MLP seed 0's pattern to a different network. If you put A equal to the others, you expected the three orderings to be interchangeable.
</details>

<details>
<summary>Reveal - Q5: a much deeper forest</summary>

With a depth-12 forest the mean error is **0.346 MPa** (seeds 0, 1, 2: 0.346, 0.354, 0.383), against 0.328 at depth 6.

**Answer: a.**

**The mental model.** Each leaf must hold at least 8 of the 758 training rows, so the trees can't grow much deeper: 92 nodes per tree on average at depth 12, against 64 at depth 6. Even if they could, the gap between the path-dependent and the interventional game comes from the correlation between features that cover weighting keeps and a background ignores, not from the depth of the tree.

If you chose b to e, you expected a deeper tree to make the two games diverge.
</details>
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q1 and Q2 take a second. Re-run Q2 with a background of 4 rows and then 8, using `utils.background_rows(train, size, seed=0)`, and predict each before you print it. Then try `background_rows(..., seed=1)` and see how much of the answer is the choice of rows.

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
# Q1: ridge, 4-row background
four = background[:4]
q1_error = float(np.abs(background_deepshap(ridge, x_t, t.tensor(four)).numpy() - exact_shapley(interventional_game(net_predict(ridge), x_held, four, masks))).max())
q1_value = "yes" if q1_error < 1e-8 else "no"
# Q2: 16-row backgrounds, seeds 0-2 (seed 0 is the key)
q2_values = [deepshap_gap(mlps[0], utils.background_rows(train, 16, seed=seed)) for seed in range(3)]
# Q3: EG with 2048 samples, seeds 0-2
q3_values = [eg_median_error(mlps[0], exact0, 2048, seed) for seed in range(3)]
q3_ridge = eg_median_error(ridge, net_exact["ridge"], 2048, 0)
q3_limit = float(np.median(np.abs(eg_quadrature(mlps[0], x_t, background_t, 64).numpy() - exact0).mean(1)))
# Q4: first-two-feature replacement on MLP seed 1
game1, exact1 = net_games["MLP seed 1"], net_exact["MLP seed 1"]
deep1 = background_deepshap(mlps[1], x_t, background_t).numpy()
q4_exact = ranked_replacement_curves(game1, exact1)[2]
q4_deep = ranked_replacement_curves(game1, deep1)[2]
q4_eg_seeds = [ranked_replacement_curves(game1, expected_gradients(mlps[1], x_t, background_t, 64, seed=seed).numpy())[2] for seed in range(3)]
q4_values = {"A": float(q4_exact), "B": float(q4_deep), "C": float(q4_eg_seeds[0])}
q4_random = float(np.mean([ranked_replacement_curves(game1, np.random.default_rng(seed).normal(size=exact1.shape))[2] for seed in range(20)]))
# Q5: depth-12 forests, seeds 0-2
q5_values, q5_nodes = [], []
for seed in range(3):
    deep_forest = utils.fit_tree_models(train, depth=12, seed=seed)["forest"]
    deep_game = interventional_game(deep_forest.predict, x_held, background, masks)
    _, deep_path = ensemble_shap(utils.ensemble_to_dict(deep_forest), x_held)
    q5_values.append(float(np.abs(deep_path - exact_shapley(deep_game)).mean()))
    q5_nodes.append(float(np.mean([len(tree["left"]) for tree in utils.ensemble_to_dict(deep_forest)["trees"]])))
print(f"Q1: DeepSHAP on the ridge with 4 background rows, max error {q1_error:.1e} MPa -> {q1_value}")
print(f"Q2: 16-row backgrounds (seeds 0-2): {[round(v, 3) for v in q2_values]}")
print(f"Q3: 2048 samples (seeds 0-2): {[round(v, 3) for v in q3_values]}; ridge {q3_ridge:.2f}; deterministic limit (64 quadrature nodes, all 64 rows) {q3_limit:.2f}")
print(f"Q4: first-two replacement on MLP seed 1: exact {q4_exact:.2f}, DeepSHAP {q4_deep:.2f}, Expected Gradients (seeds 0-2) {[round(v, 2) for v in q4_eg_seeds]}, random orders {q4_random:.2f}")
depth6_nodes = np.mean([len(tree["left"]) for tree in ensembles["forest"]["trees"]])
print(f"Q5: depth-12 forests (seeds 0-2): {[round(v, 3) for v in q5_values]}; mean nodes per tree {[round(n) for n in q5_nodes]} against {depth6_nodes:.0f} at depth 6")
print(f"key runs took {time.perf_counter() - started:.1f} s")
utils.plot_quiz_runs(
    [
        ("Q1: DeepSHAP error, 4-row background", {"ridge": q1_error, "MLP seed 0 (64 rows)": float(error0.mean())}),
        ("Q2: DeepSHAP error vs background", {"64 rows": full[0], "16 rows (seed 0)": q2_values[0], "1 row": one_row[0]}),
        ("Q3: EG median error vs samples", {"K=256": float(np.median(mlp_errors[-1])), "K=2048": q3_values[0]}),
        ("Q4: k=2 replacement, MLP seed 1", {"exact": q4_exact, "DeepSHAP": q4_deep, "EG": q4_eg_seeds[0], "random": q4_random}),
        ("Q5: TreeSHAP error, forest depth", {"depth 6": float(np.abs(forest_path - forest_exact).mean()), "depth 12": q5_values[0]}),
    ],
    path=assets_dir / "quiz_runs.png",
)
plt.show()
# The written key must match what these runs produced.
EDGES = {"Q2": [0.8, 1.2, 1.7, 2.5], "Q3": [0.3, 0.6, 0.9, 1.15], "Q5": [0.6, 1.0, 1.5, 2.5]}
measured = {"Q2": q2_values[0], "Q3": q3_values[0], "Q5": q5_values[0]}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert quiz.questions["Q1"].key == q1_value, f"Q1: the key says {quiz.questions['Q1'].key}, the run says {q1_value}"
ranking = Ranking.from_values(q4_values, eps=0.4)
assert quiz.questions["Q4"].grade(ranking.key_text)[0] == quiz.questions["Q4"].out_of, f"Q4: the key says {quiz.questions['Q4'].key_text}, the runs say {ranking.key_text}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1200">
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

One panel per question. **Q1:** DeepSHAP's error on the ridge with a 4-row background (zero, so no bar) beside its mean error on MLP seed 0 with 64 rows. **Q2:** the error with 64 rows, 16 rows and one row: the first two are almost the same. **Q3:** the median error of expected gradients with 256 and 2,048 samples: eight times the samples, only a little lower.
**Q4:** the replacement after two features on MLP seed 1, for the exact, DeepSHAP and Expected Gradients orderings and for random ones. **Q5:** TreeSHAP's error on the depth-6 and depth-12 forests: almost the same.

</details>

## What this quiz tested

- **A linear model has no nonlinearity to expose** (Q1): every method is exact on the ridge model, whatever the background.
- **DeepSHAP's gap is the rule's, not the background's** (Q2): 16 references are nearly as good as 64, and neither is exact.
- **Expected Gradients' error has a floor** (Q3): more samples remove the noise but not the difference between the estimator's limit and Shapley.
- **Orderings agree more than values do** (Q4): all three beat random orders by a wide margin, and their order among themselves changes from network to network.
- **The path-dependent gap is about the game, not the depth** (Q5): a deeper forest doesn't widen it, because it can't grow much deeper.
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
## Bonus: groups that hide a cancellation

Rescale gives a ReLU one secant slope from the total change in its input. If two groups of inputs push the unit in opposite directions, their changes cancel inside that secant before any credit is assigned. DeepLIFT's RevealCancel rule keeps the positive and negative groups apart and gives each a two-player Shapley allocation through the activation.
For a reference pre-activation `z0`, a positive change `p >= 0` and a negative change `n <= 0`, and an activation `g`:

$$C_p = \tfrac12[g(z_0+p) - g(z_0)] + \tfrac12[g(z_0+n+p) - g(z_0+n)], \qquad C_n = \tfrac12[g(z_0+n) - g(z_0)] + \tfrac12[g(z_0+p+n) - g(z_0+p)].$$
'''



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - RevealCancel for one unit

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `reveal_cancel_groups(activation, reference, positive, negative)`, which returns the two group credits `(C_p, C_n)` through `activation` (any function of one tensor). For ReLU with reference 0, `p = 2` and `n = -1` the credits are 1.5 and -0.5: each group's two-player Shapley share of the change from 0 to `ReLU(1) = 1`. The two credits always add up to `g(z0 + p + n) - g(z0)`. A plain Rescale secant would give `2 * 1/1` and `-1 * 1/1`, that is 2 and -1.

<details><summary>Hint</summary>

You need four activations: `g(z0)`, `g(z0 + p)`, `g(z0 + n)` and `g(z0 + p + n)`. Each group gets half of its marginal when it arrives first and half when it arrives second.

</details>
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def reveal_cancel_groups(activation: Callable, reference: t.Tensor, positive: t.Tensor, negative: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
#     """Two-player Shapley credits (positive group, negative group) through one activation."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def reveal_cancel_groups(activation: Callable, reference: t.Tensor, positive: t.Tensor, negative: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """Two-player Shapley credits (positive group, negative group) through one activation."""
    base = activation(reference)
    positive_first = activation(reference + positive)
    negative_first = activation(reference + negative)
    together = activation(reference + positive + negative)
    credit_positive = 0.5 * (positive_first - base + together - negative_first)
    credit_negative = 0.5 * (negative_first - base + together - positive_first)
    return credit_positive, credit_negative
# END SOLUTION


# HIDE
if MAIN:
    tests.test_reveal_cancel_groups(reveal_cancel_groups)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

```text
All tests in `test_reveal_cancel_groups` passed!
```

</details>

## Bonus: conditional against interventional

Everything above used the **interventional** game: a missing feature is filled in from a background row, whatever its other features are. In concrete, cement and water are correlated, so a hybrid with high cement and a water amount from another recipe may be a mix nobody would make, and the model is asked about it anyway. The **conditional** game fills in the missing features from rows that agree with the known ones. Path-dependent TreeSHAP is sometimes described as a rough version of that, which would be one reason it differs from the interventional answer; you can test that story here.
Pick one mix and compute the conditional game with the 64 nearest training rows (in standardised ingredient space) to the coalition's known features, and compare the credits. When do you trust each, and what question does each answer?

## Bonus: the float32 threshold story

In Part 1 the library's interventional `TreeExplainer` was up to 0.38 MPa from your reference. Which mixes does it disagree on most, and what do they have in common?
'''



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

library_gap = np.abs(library_int - forest_exact).max(1)
worst = np.argsort(-library_gap)[:3]
print("largest disagreement on mixes", worst.tolist(), "- their superplasticizer:", x_held[worst, 4].tolist())
threshold = 10.099999904632568  # one split of one tree in the forest, on superplasticizer
query = np.float32(10.1)
print(f"query as float32 {float(query)!r}; threshold in float64 {threshold!r}; threshold narrowed to float32 {float(np.float32(threshold))!r}")
print("scikit-learn (float32 query against the float64 threshold) goes left:", float(query) <= threshold)
print("library (threshold narrowed to float32) goes left:", bool(query <= np.float32(threshold)))



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">largest disagreement on mixes [7, 9, 49] - their superplasticizer: [10.1, 10.1, 11.6]
query as float32 10.100000381469727; threshold in float64 10.099999904632568; threshold narrowed to float32 10.100000381469727
scikit-learn (float32 query against the float64 threshold) goes left: False
library (threshold narrowed to float32) goes left: True</pre>

</details>

A scikit-learn tree stores its thresholds in float64 and rounds the *query* to float32; the split here sits exactly halfway between two float32 numbers, and narrowing it to float32 rounds it up to the query's own value. A mix at exactly 10.1 therefore goes right in scikit-learn and left in the library. The lesson: when your brute-force reference and a library disagree, one of them routes some row differently from the model, and only an oracle built on the model itself can say which.

## What this lesson doesn't show

- **One dataset, small models.** Eight inputs, 758 training rows, networks of 32 units and trees of depth 6. Everything here is exact only because there are 256 coalitions; with 800 inputs the reference doesn't exist, and the gap between methods can't be measured this way.
- **Exact Shapley is itself a choice.** It is exact for the interventional game with this 64-row background, and every error in this lesson is measured against that. The conditional game, a different background or a different baseline each give a different "truth".
- **Complete is not correct.** Two of the methods add up to the prediction to rounding error, which is the property people check, and the third does on average. They still differ from exact Shapley by between an eighth and over a third of a typical credit on average, and by more on single features. The controls say this isn't a bug: on the ridge model they are exact.
- **Ranks agree more than values.** The replacement curves show that the three orderings find influential features about as fast as the exact one. We didn't test whether the differences in size matter for a use that depends on them, for example comparing the size of two features' credits.
- **Expected Gradients' floor.** The error at large K flattens at a level set by what the method estimates, not by its sampling. We haven't shown how that level changes with the model's smoothness, the background or the noise `shap` adds to the path points.
- **Not tested here:** other tree libraries, other activations than ReLU, attention layers, and methods that are exact for them.

## Reading links

- [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874): SHAP, and DeepSHAP as a composition of DeepLIFT rules.
- [Consistent Individualized Feature Attribution for Tree Ensembles](https://arxiv.org/abs/1802.03888): TreeSHAP, and why Saabas' method is not consistent.
- [Learning Important Features Through Propagating Activation Differences](https://arxiv.org/abs/1704.02685): DeepLIFT, with the Rescale and RevealCancel rules.
- [Improving performance of deep learning models with axiomatic attribution priors and expected gradients](https://arxiv.org/abs/1906.10670): expected gradients.
- [Axiomatic Attribution for Deep Networks](https://arxiv.org/abs/1703.01365): integrated gradients.
'''
