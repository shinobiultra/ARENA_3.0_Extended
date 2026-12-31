# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Find the circle", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "What does a picture hide?", "icon": "2-circle-fill", "subtitle": "(12%)"},
    {"title": "Move a point, keep the rest", "icon": "3-circle-fill", "subtitle": "(18%)"},
    {"title": "Weekdays and months in Mistral", "icon": "4-circle-fill", "subtitle": "(25%)"},
    {"title": "Optional: pictures of noise", "icon": "5-circle-fill", "subtitle": "(12%)"},
    {"title": "Optional: turn the calendar", "icon": "6-circle-fill", "subtitle": "(5%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(8%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [11.1] PCA, SVD, and Geometry Controls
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
> Two days from Monday is ...

You said Wednesday. Mistral-7B says so too. To get there, it has to know that the days come in a ring: after Sunday comes Monday again.

In 2024, Engels et al. found something striking. If you look at Mistral's activations at the word "Monday", "Tuesday" and so on, in the right two directions, the seven days
lie **on a circle**, in the right order. The twelve months do too.

So here's an idea. Take the activation at "Monday" and slide it along the circle to where Wednesday is. Leave everything else alone. The prompt still says Monday. **Will
the model now answer Friday?**

Write down what you think, in per cent: on how many prompts will this work?

Three things could happen, and each would tell you something else:

- It works. Then the place on the circle can change the answer. (Whether the model really needs a *circle* for that is another question.)
- It doesn't work, but copying the *whole* activation from a Wednesday prompt does. Then the model reads the day from somewhere else too.
- Not even that works. Then we're looking at the wrong word or at the wrong layer.

Before we can try it, we need a few tools: a way to find the circle, a way to check that it isn't just a pretty picture, and a way to move a point without breaking anything else.
You'll build each one on seven points where you know the answer, and then take them to Mistral.

**In this section you will:**

- Find a circle with PCA, and test whether the days on it are in the right *order*.
- Measure what a flat picture hides, and what it makes up.
- Move an activation along the circle with the smallest possible change.
- Do it in Mistral-7B on 579 prompts, next to copying everything, wiping everything and three kinds of random edits.

**Parts 1️⃣ to 4️⃣ are the lesson.** Part 5️⃣ (t-SNE and UMAP) and Part 6️⃣ (every angle in between) can wait until you need them. If you skip them, leave out question 3 of the quiz and play for 12 of the 16 points. No later
lesson in this chapter builds on them.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.3.1] Linear Probes.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Are PCA, t-SNE or permutation tests new to you? The [0.7 Foundations Toolkit](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds each of them in
a short part: Part 2 (PCA), Part 3 (t-SNE and UMAP) and Part 5 (permutation tests). We link to the right part whenever you need one.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Find the circle

You'll write PCA, watch a circle disappear behind the wording of the prompts, bring it back, and test whether the days are in the right order.

> ##### Learning Objectives
>
> - Implement PCA with the SVD, and use a fit from training data on new data
> - Explain why the largest direction needn't be the interesting one
> - Tell apart "the seven days are different" and "the seven days are in calendar order"

### 2️⃣ What does a picture hide?

You'll score how many neighbours a flat picture makes up and how many it loses, and lay two pictures over each other.

> ##### Learning Objectives
>
> - Implement trustworthiness and continuity
> - Compare two pictures that differ only by a rotation or a flip

### 3️⃣ Move a point, keep the rest

You'll work out the smallest change that puts an activation at a chosen place on the circle, and write the hook that puts it into a model.

> ##### Learning Objectives
>
> - Derive and implement the smallest edit that sets a fitted coordinate
> - Compare it with copying a part from another prompt, and with wiping everything else
> - Replace the activation at the right token of each prompt

### 4️⃣ Weekdays and months in Mistral

You'll find the circle in Mistral-7B, move the days and the months on it, and compare that with eight other edits. This part holds the main result.

> ##### Learning Objectives
>
> - Write one scorer that is fair to every edit
> - Compare how well a circle can be *read* with how well it can be *used*
> - Say which control rules out which other explanation

### 5️⃣ Optional: pictures of noise

You'll let t-SNE draw pure noise, score the picture, and then see how t-SNE and UMAP do on the calendar.

> ##### Learning Objectives
>
> - Know what t-SNE and UMAP keep, and what their sizes and gaps mean
> - Use noise and shuffled labels as controls for a picture

### 6️⃣ Optional: turn the calendar

You'll ask for every angle and radius, also between two days, and watch the answer of a single prompt.

> ##### Learning Objectives
>
> - Compare a smooth change of the coordinate with the jumps of the answer

### 🎯 Held-out Quiz

We ran five more experiments and didn't show you the results. You predict them, then you see what happened.

> ##### Learning Objectives
>
> - Use what you measured to predict a new result, and name the measurement you rely on
> - Find the part of your picture that was off

### ☆ Bonus

What we learned, what we didn't show, and where to go from here.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Parts 1 to 3 and the t-SNE exercise run on a CPU in seconds.

Parts 4 to 6 and the quiz run Mistral-7B. They need an NVIDIA GPU with 16 GB. On an RTX 5090 Laptop GPU, a full run with the quiz took about 5 minutes and used at most 13.6 GiB of its memory. The first run downloads
Mistral (about 14.5 GB).

The times at the exercises are a rough guide. Try each one yourself first. If you're stuck, open the hint, and then the solution.
'''

# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"



# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython import get_ipython
from IPython.display import display
from jaxtyping import Float
from sklearn.manifold import TSNE
from typing import Callable
from torch import Tensor

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

# FILTERS: ~python
root_dir = next(
    p
    for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "chapter11_representation_geometry").exists()
)
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter11_representation_geometry.exercises.part1_pca_svd_geometry_controls import (
    tests,
    utils,
)

if MAIN:
    t.set_num_threads(4)
    plt.style.use("seaborn-v0_8-whitegrid")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Find the circle
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## PCA: in which directions do the activations differ most?

An activation in Mistral has 4,096 numbers. If there's a circle in there, we need a way to look at it from the right side. **PCA** gives us a first try: it finds the direction in which the points differ most, then
the next one at a right angle to it, and so on.

Put one activation in each row of $X$ and subtract the mean $\bar x$ of all rows. The singular value decomposition (SVD) writes the result as $X-\bar x=U S V^\top$. The columns of $V$ are the directions we want. The first
$k$ of them give each point $k$ coordinates: $Z=(X-\bar x)V_k$.

How much of the picture do we see? Direction $i$ holds the fraction $S_i^2/\sum_jS_j^2$ of the total variance. Divide by the sum over **all** directions, not only over the ones you keep. Otherwise a flat picture
always seems to show everything.

When new activations come in, use the mean and the directions from the training data again. And don't worry if your picture is mirrored: the sign of each direction is arbitrary.

Go deeper: [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds PCA step by step.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 1 — write PCA

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Write `fit_pca(x, components)`. It returns three things: the mean of the rows (shape `[d]`), the first `components` directions as columns (shape `[d, k]`), and the fraction of the total variance that each of them holds (shape `[k]`).

If all rows are the same, there's no variance to divide by. Raise a `ValueError` with the word “Constant” in its message.

<details><summary>Hint</summary>

`t.linalg.svd(..., full_matrices=False)` returns `U, S, Vh`. Look at their shapes. Which of them has directions in activation space, with `d` numbers each? Are they its rows or its columns?

</details>

<details><summary>Expected output</summary>

In the test, the two directions hold 90% and 10% of the variance. A new point that lies far out in a third direction lands at `[0, 0]`: your fit has never seen that direction.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_pca(x: t.Tensor, components: int):
#     """Return training mean, orthonormal column basis and total-variance fractions."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_pca(x: t.Tensor, components: int):
    """Return training mean, orthonormal column basis and total-variance fractions."""
    if x.ndim != 2 or x.shape[0] < 2 or not 1 <= components <= min(x.shape):
        raise ValueError("PCA needs at least two rows and a feasible component count.")
    mean = x.mean(0)
    _, singular, vh = t.linalg.svd(x - mean, full_matrices=False)
    energy = singular.square()
    if energy.sum() <= 0:
        raise ValueError("Constant observations have no explained-variance ratio.")
    return mean, vh[:components].T, energy[:components] / energy.sum()
# END SOLUTION
# HIDE
if MAIN:



    tests.test_pca_fits_only_training_and_preserves_total_variance(fit_pca)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A circle behind the wording

Let's plant a circle ourselves. Weekday number $a$ sits at $(\cos(2\pi a/7),\sin(2\pi a/7))$. Monday is at angle zero, and Sunday is Monday's neighbour on the other side.

In a real model, the activation at "Monday" also depends on the rest of the prompt. "Two days from Monday is" and "Let's do some math. Two days from Monday is" give different activations at the same word. We copy that: each of our
three prompt wordings (**templates**) pushes all its seven days into some other direction, by a lot. Then we rotate everything, so that no single number shows us the circle.

What will PCA find? It looks for the largest differences. It doesn't know which differences *you* care about.

There's a simple repair. If each template has every weekday exactly once, subtract the template's own mean. Then the push is gone. But be careful: this uses all seven days of that template. If your new batch has three Mondays
and no Sunday, you subtract something else, and the circle bends.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>A note for later: why the solution picks a special least-squares solver</summary>

In Exercise 3, the solution uses `t.linalg.lstsq` with the driver `gelsd`. It also works when some columns are copies of each other, and it gives exactly the same result every time. This matters in Part 4. Mistral runs in half precision, so
a tiny
difference in our fit could round the other way and change an answer.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 2 — onto the circle and back

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Write three short functions.

- `circular_coordinates(labels, period)` puts each label at its place on the circle.
- `angular_predictions(coordinates, period)` goes back: which label has the nearest angle? How far the point is from the centre doesn't matter. A point exactly at the centre has no angle, so return `-1` for it.
- `center_template_grid(grid)` gets the shape `[templates, classes, width]` and subtracts each template's own mean.

<details><summary>Hint</summary>

Which weekday is nearest when your angle comes out just *below* zero? Your function should say Monday, not −0 and not 7. For the third function, ask yourself which axis runs over the days.

</details>

<details><summary>Expected output</summary>

If you move every point nine times further out, the predictions stay the same. An angle just below zero gives label 0. If a template is missing some days, subtracting its mean doesn't bring back the exact circle.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def circular_coordinates(labels: t.Tensor, period: int):
#     """Monday and January have phase zero; adjacent classes differ by 2π/period."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def circular_coordinates(labels: t.Tensor, period: int):
    """Monday and January have phase zero; adjacent classes differ by 2π/period."""
    if period < 3:
        raise ValueError('A circular family needs at least three distinct classes.')
    angle = labels * (2 * t.pi / period)
    return t.stack((angle.cos(), angle.sin()), -1)
# END SOLUTION


# EXERCISE
# def angular_predictions(coordinates: t.Tensor, period: int):
#     """Nearest unit-circle class by angle; an exactly zero vector abstains as -1."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def angular_predictions(coordinates: t.Tensor, period: int):
    """Nearest unit-circle class by angle; an exactly zero vector abstains as -1."""
    if coordinates.shape[-1] != 2 or period < 3:
        raise ValueError('Use two coordinates and period >= 3.')
    angle = t.atan2(coordinates[..., 1], coordinates[..., 0])
    prediction = t.round(angle * period / (2 * t.pi)).long().remainder(period)
    return t.where(coordinates.square().sum(-1) > 0, prediction, -1)
# END SOLUTION


# EXERCISE
# def center_template_grid(grid: t.Tensor):
#     """Subtract each template's complete class-balanced batch mean.

# This uses all examples in that batch. On a held-out template it is an explicit
# transductive operation, not a preprocessing transform fitted on training data.
# """
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def center_template_grid(grid: t.Tensor):
    """Subtract each template's complete class-balanced batch mean.

This uses all examples in that batch. On a held-out template it is an explicit
transductive operation, not a preprocessing transform fitted on training data.
"""
    if grid.ndim != 3 or grid.shape[1] < 2:
        raise ValueError('Expected [templates, classes, width] with at least two classes.')
    return grid - grid.mean(1, keepdim=True)
# END SOLUTION
# HIDE
if MAIN:


    tests.test_angles_wrap_around_and_zero_abstains(circular_coordinates, angular_predictions)
    tests.test_template_centering_is_explicitly_transductive(circular_coordinates, center_template_grid)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now look at the circle through PCA. We fit on templates 0 and 1 and use the same fit for template 2.

**Make a prediction first:** what will the picture on the left (nothing subtracted) look like? How many of its two axes will be about the weekday?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    generator = t.Generator().manual_seed(1101)
    rotation = t.linalg.qr(t.randn(8, 8, generator=generator, dtype=t.float64)).Q
    calendar = circular_coordinates(t.arange(7, dtype=t.float64), 7)
    residual = t.cat((calendar, t.zeros(7, 6, dtype=t.float64)), dim=1) @ rotation.T
    offsets = (
        t.tensor(
            [
                [0.0, 0.0, 7.0, -4.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -5.0, 8.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 11.0, 6.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=t.float64,
        )
        @ rotation.T
    )
    grid = residual[None] + offsets[:, None]
    centered = center_template_grid(grid)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, values, title in zip(
        axes,
        [grid, centered],
        ["Template offsets dominate", "Balanced template centering"],
        strict=True,
    ):
        mean, basis, variance = fit_pca(values[:2].flatten(0, 1), 2)
        projected = (values - mean) @ basis
        for i, marker in enumerate(["o", "s", "X"]):
            ax.scatter(
                projected[i, :, 0],
                projected[i, :, 1],
                c=np.arange(7),
                cmap="tab10",
                vmin=0,
                vmax=9,
                marker=marker,
                s=65,
                edgecolor="black",
                label="held-out batch" if i == 2 else f"train template {i}",
            )
        ax.set(title=title, xlabel=f"PC1 ({variance[0]:.0%})", ylabel=f"PC2 ({variance[1]:.0%})")
        ax.legend(fontsize=8)
    axes[1].set_aspect("equal", adjustable="box")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/geometry_template_offsets.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Where did the circle go in the left picture?

<details><summary>Answer</summary>

PCA spent its first axis on the wording. It holds 99% of the variance and only separates the three templates. The second axis holds 1% and shows one coordinate of the circle. You can't see a circle in one coordinate.

On the right, we subtracted each template's mean first. Now both axes hold 50%, the seven days form a ring, and the new template lands exactly on the old ones.

The circle was there all the time, and it was perfect. It was only small next to something we didn't care about. So if PCA doesn't show you a structure, that doesn't mean it isn't there.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Ask for the circle directly

PCA doesn't know what we're looking for. A **probe** does. We give it the activations *and* the right place on the circle for each of them, and it learns a linear map from one to the other.

With centred inputs $Z$ and centred targets $Y$, ridge regression finds the weights $W$ with the smallest $\|ZW-Y\|_F^2+\lambda\|W\|_F^2$. The first term asks for a good fit, the second for small weights. The mean of the
targets is handled separately, so that it doesn't get shrunk.

A probe with many inputs can fit almost anything. So we test it on prompts it hasn't seen. But think about *what* is new: a new sentence with "Monday" in it is easier than a day the probe has never seen. In Part 4 we'll do both.

To score it we use $R^2=1-\mathrm{SSE}/\mathrm{SST}$. That's 1 for a perfect fit and 0 if you always guess the mean. It can also be negative. Then the probe is worse than guessing the mean, and you want to know that.

Go deeper: [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) covers least squares, ridge and probes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 3 — train and score the probe

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`fit_ridge_coordinates(x, targets, ridge)` returns the mean of the inputs, the weights, and the mean of the targets. With `ridge=0` use `t.linalg.lstsq` with `driver="gelsd"`, which also copes with columns that depend on each other. With a
positive ridge solve $(Z^\top Z+\lambda I)W=Z^\top Y$.

`coordinate_r2(targets, predictions)` returns one $R^2$ for both coordinates together: add up the squared errors over everything.

<details><summary>Hint</summary>

Centre `x` and `targets` first, then forget about the constant until the end. A prediction is `(x - mean) @ weights + bias`.

</details>

<details><summary>Expected output</summary>

For the points $x=\pm1$ on the line $y = 3x + 7$ and a ridge of 2, the slope shrinks to 1.5 and the constant stays 7. Always guessing the mean gives an $R^2$ of 0.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_ridge_coordinates(x: t.Tensor, targets: t.Tensor, ridge: float = 0.0):
#     """Affine least squares; intercept is not penalized, penalty is ridge * ||W||²."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_ridge_coordinates(x: t.Tensor, targets: t.Tensor, ridge: float = 0.0):
    """Affine least squares; intercept is not penalized, penalty is ridge * ||W||²."""
    if x.ndim != 2 or targets.ndim != 2 or x.shape[0] != targets.shape[0] or ridge < 0:
        raise ValueError("Use paired observation matrices and nonnegative ridge.")
    mean, bias = x.mean(0), targets.mean(0)
    centered, values = x - mean, targets - bias
    if ridge == 0:
        weights = t.linalg.lstsq(
            centered, values, driver="gelsd" if x.device.type == "cpu" else "gels"
        ).solution
    else:
        weights = t.linalg.solve(
            centered.T @ centered + ridge * t.eye(x.shape[1], device=x.device, dtype=x.dtype),
            centered.T @ values,
        )
    return mean, weights, bias
# END SOLUTION



# EXERCISE
# def coordinate_r2(targets: t.Tensor, predictions: t.Tensor):
#     """Joint coordinate R², relative to the observed target mean; may be negative."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def coordinate_r2(targets: t.Tensor, predictions: t.Tensor):
    """Joint coordinate R², relative to the observed target mean; may be negative."""
    if targets.shape != predictions.shape:
        raise ValueError("Prediction and target inventories must match.")
    denominator = (targets - targets.mean(0)).square().sum()
    if denominator <= 0:
        raise ValueError("R² is undefined when targets have no variation.")
    return 1 - (targets - predictions).square().sum() / denominator
# END SOLUTION
# HIDE
if MAIN:



    tests.test_ridge_has_unpenalized_intercept_and_known_shrinkage(fit_ridge_coordinates, coordinate_r2)
    tests.test_least_squares_repeated_fits_and_rank_deficiency(fit_ridge_coordinates)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Seven different points aren't a calendar yet

Imagine that Mistral keeps the seven days at seven random places. A classifier could still tell them apart perfectly. A circle has to promise more: that Tuesday lies *next to* Monday, and Thursday far away.

So we compare distances. Take the average activation of each day and measure all 21 distances between two days. Do the same for seven points on a perfect circle. Then compute the correlation between the two lists. If it's near 1, the days
are arranged
like a calendar.

How high is high? We need to know what we'd get by luck. So we shuffle the *names* of the days, many times, and compute the same score. The points stay where they are, and a classifier would still tell them apart. Only the order is gone.
This is a
**permutation test**. Its p-value is `(1 + number of shuffles that score at least as high) / (1 + number of shuffles)`.

Go deeper: [0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds a permutation test.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 4 — different, or in order?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

- `knn_predictions` is the classifier: each query takes the most common label among its `k` nearest training points. If two labels get the same number of votes, take the smaller one.
- `cyclic_distance_agreement` is the correlation between the pairwise distances of your class points and those of a perfect circle. Use each pair once.
- `cyclic_permutation_test` computes that score for the real order and for each row of `permutations`, and returns `(observed, null, probability)`. If a row doesn't contain every class exactly once, raise a `ValueError` with the word
  “permute” in it. Count a shuffle as a tie if it's less than `1e-7` below the real score.

<details><summary>Hint</summary>

`t.pdist(points)` gives you each pairwise distance once. For a correlation, subtract the mean from both lists before you multiply them. Shuffling the names means `class_points[order]`.

</details>

'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def knn_predictions(train: t.Tensor, labels: t.Tensor, test: t.Tensor, k: int=3):
#     """Euclidean kNN; deterministic nearest-row and lowest-label tie breaking."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def knn_predictions(train: t.Tensor, labels: t.Tensor, test: t.Tensor, k: int = 3):
    """Euclidean kNN; deterministic nearest-row and lowest-label tie breaking."""
    if not 1 <= k <= len(train) or labels.shape != (len(train),):
        raise ValueError('Use one label per training row and a valid neighbor count.')
    classes, encoded = labels.unique(sorted=True, return_inverse=True)
    neighbors = t.cdist(test, train).argsort(dim=-1, stable=True)[:, :k]
    votes = t.nn.functional.one_hot(encoded[neighbors], len(classes)).sum(1)
    return classes[votes.argmax(-1)]
# END SOLUTION


# EXERCISE
# def cyclic_distance_agreement(class_points: t.Tensor):
#     """Correlation of pair distances with chronological circle chord distances.

# Class identities, not individual prompt rows, are the permutation unit. A high
# score can support periodic order; ID classification alone cannot.
# """
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def cyclic_distance_agreement(class_points: t.Tensor):
    """Correlation of pair distances with chronological circle chord distances.

Class identities, not individual prompt rows, are the permutation unit. A high
score can support periodic order; ID classification alone cannot.
"""
    count = class_points.shape[0]
    if count < 4:
        raise ValueError('Use at least four ordered class centroids.')
    target = circular_coordinates(t.arange(count, device=class_points.device, dtype=class_points.dtype), count)
    observed, expected = t.pdist(class_points), t.pdist(target)
    a, b = observed - observed.mean(), expected - expected.mean()
    denominator = a.norm() * b.norm()
    if denominator <= 0:
        raise ValueError('Distance agreement is undefined for a constant distance pattern.')
    return (a @ b) / denominator
# END SOLUTION


# EXERCISE
# def cyclic_permutation_test(class_points: t.Tensor, permutations: t.Tensor):
#     """One-sided Monte Carlo null including the observed arrangement via +1."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def cyclic_permutation_test(class_points: t.Tensor, permutations: t.Tensor):
    """One-sided Monte Carlo null including the observed arrangement via +1."""
    count = class_points.shape[0]
    if permutations.ndim != 2 or permutations.shape[1] != count or not len(permutations):
        raise ValueError('Each null must permute every class exactly once.')
    expected = t.arange(count, device=permutations.device).expand_as(permutations)
    if not t.equal(permutations.sort(-1).values, expected):
        raise ValueError('Each null must permute every class exactly once.')
    observed = cyclic_distance_agreement(class_points)
    null = t.stack([cyclic_distance_agreement(class_points[order]) for order in permutations])
    probability = (1 + (null >= observed - 1e-7).sum()) / (1 + len(null))
    return observed, null, probability
# END SOLUTION
# HIDE
if MAIN:


    tests.test_calendar_order_null_is_distinct_from_class_identification(circular_coordinates, cyclic_distance_agreement, knn_predictions, cyclic_permutation_test)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** we shuffle the names on our perfect ring 256 times. How many of the shuffles will score as high as the real order? Before you say "none", think about walking around the ring the other way.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    orders = t.stack([t.randperm(7, generator=generator) for _ in range(256)])
    observed, null, probability = cyclic_permutation_test(residual, orders)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].scatter(calendar[:, 0], calendar[:, 1], c=np.arange(7), cmap="tab10", vmin=0, vmax=9, s=80)
    for i, day in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
        axes[0].annotate(day, calendar[i], xytext=(6, 5), textcoords="offset points")
    axes[0].set(
        title="Known chronological order",
        aspect="equal",
        xlabel="cosine coordinate",
        ylabel="sine coordinate",
    )
    axes[1].hist(null.numpy(), bins=20, color="#8a9eb2", label="Class-order permutations")
    axes[1].axvline(float(observed), color="#bf4c28", linewidth=2, label="Chronological order")
    axes[1].set(
        title=f"Identity survives every permutation; order does not\np = {float(probability):.4f}",
        xlabel="Correlation with chronological chord distances",
        ylabel="Null arrangements",
    )
    axes[1].legend(fontsize=8)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/geometry_calendar_order_null.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One of the 256 shuffles scores a perfect 1.0. How can a shuffled calendar be perfect?

<details><summary>Answer</summary>

It's the same ring, walked the other way or started on another day. Every distance is the same as before, so our score can't tell the difference. That's fine: we ask whether the days form a ring, not in which direction it turns.

The other shuffles mostly score between −0.45 and 0.7. With one tie, $p=(1+1)/(1+256)=0.0078$.

Notice what *didn't* change in all 256 shuffles: the seven points are still seven different points. A classifier would be right every time. If someone shows you a classifier with 100% accuracy and calls it a circle, ask about the order.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- PCA shows the directions in which the training activations differ most. It's a view, not a finding. A perfect circle can hide behind something larger.
- The wording of a prompt can move the points more than the weekday does. Subtract each template's mean, with every day in it once, before you look for a circle.
- "I can tell the seven days apart" is one claim. "They lie in calendar order" is another. A probe or a classifier tests the first. Shuffling the names of the days tests the second.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ What does a picture hide?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Made-up neighbours and lost neighbours

This part builds two tools for judging pictures. You'll only need them in Part 5. If you're short of time, copy the two solutions and go on to Part 3.

We've been looking at flat pictures of points that live in many dimensions. Something has to go wrong when you squeeze 4,096 numbers into two. But what exactly?

Think of a shadow on a wall. Two people can stand far apart, one behind the other, and their shadows touch. The picture has *made up* a neighbour. Some methods do the opposite: they tear two neighbours apart.

There's a score for each mistake, both between 0 and 1:

- **Trustworthiness** goes down when the picture makes up neighbours.
- **Continuity** goes down when the picture loses real ones.

For each point, sort all the others by distance and give them ranks: 1 for the nearest, 2 for the next, and so on. Look at the $k$ nearest in the *picture*. If one of them has rank $r>k$ in the original space, it's made up, and it costs
$r-k$. A neighbour
from the other end of the cloud costs a lot, one that was just outside costs little. Add up all costs, multiply by $\frac{2}{nk(2n-3k-1)}$, and subtract from 1. For continuity, swap the two spaces.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 5 — score a picture

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Write `neighborhood_scores(high, low, k)`. Row $i$ of `high` and row $i$ of `low` are the same point, before and after. Return `(trustworthiness, continuity)`. The formula only works for $k<n/2$, so raise a `ValueError` for larger `k`.

<details><summary>Hint</summary>

Who is the nearest neighbour of every point if you don't take care? Set the diagonal of the distances to infinity. `argsort` tells you *who* comes at place 1, 2, 3. You need the reverse: *which place* each point has. `scatter_` can turn one
into the other.

</details>

<details><summary>Expected output</summary>

Your scores match scikit-learn's. A picture that changes nothing scores `(1, 1)`.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def neighborhood_scores(high: t.Tensor, low: t.Tensor, k: int = 5):
#     """Trustworthiness (intrusions) and continuity (missing true neighbors)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def neighborhood_scores(high: t.Tensor, low: t.Tensor, k: int = 5):
    """Trustworthiness (intrusions) and continuity (missing true neighbors)."""
    count = len(high)
    if len(low) != count or not 1 <= k < count / 2:
        raise ValueError("Use aligned rows and 1 <= k < n/2.")

    def ranks(points):
        distances = t.cdist(points, points)
        distances.fill_diagonal_(float("inf"))
        order = distances.argsort(dim=-1, stable=True)
        rank = t.empty_like(order)
        rank.scatter_(1, order, t.arange(1, count + 1, device=points.device).expand(count, -1))
        return rank

    original, projected = ranks(high), ranks(low)
    intrusion = t.where(projected <= k, (original - k).clamp_min(0), 0).sum()
    missing = t.where(original <= k, (projected - k).clamp_min(0), 0).sum()
    factor = 2 / (count * k * (2 * count - 3 * k - 1))
    return 1 - factor * intrusion, 1 - factor * missing
# END SOLUTION
# HIDE
if MAIN:



    tests.test_neighborhood_ranks_match_independent_library_and_duality(neighborhood_scores)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is it a different picture, or only turned?

You run the same method twice, and the second picture looks different. Is the method unstable? Maybe the picture is only turned, shifted or mirrored. None of that changes who is next to whom.

So before you compare two pictures, lay one over the other as well as you can. **Procrustes** finds the rotation (or flip) that does this best. Centre both sets of points, write `X.T @ Y = U S Vh`, and the answer is `R = U @ Vh`. In [11.2]
you'll
take this apart and see why it works. Here it's just a tool, and it isn't allowed to stretch anything.

Find the rotation on training points, then use it on new ones. With enough freedom you can always lay two sets of old points over each other.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 6 — lay one picture over another

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write `fit_procrustes(source, target)`. Return the mean of `source`, the mean of `target` and the matrix `R`. Don't rescale: if one circle is larger than the other, we want to see it.

<details><summary>Hint</summary>

A new point goes over with `(x - source_mean) @ R + target_mean`. If your picture turns the wrong way, look at the order in `U @ Vh`.

</details>

<details><summary>Expected output</summary>

The test mirrors and shifts a few points, and your function finds its way back, also for a point it hasn't seen.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_procrustes(source: t.Tensor, target: t.Tensor):
#     """Fit centered row-vector orthogonal alignment; reflections are permitted."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_procrustes(source: t.Tensor, target: t.Tensor):
    """Fit centered row-vector orthogonal alignment; reflections are permitted."""
    if source.shape != target.shape or source.ndim != 2:
        raise ValueError("Align the same observations in equal-dimensional spaces.")
    source_mean, target_mean = source.mean(0), target.mean(0)
    u, _, vh = t.linalg.svd((source - source_mean).T @ (target - target_mean))
    return source_mean, target_mean, u @ vh
# END SOLUTION
# HIDE
if MAIN:



    tests.test_procrustes_recovers_rotation_reflection_and_translation(fit_procrustes)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- A flat picture can make up neighbours that aren't close in the full space (low trustworthiness), or pull real neighbours apart (low continuity). Measure both.
- Two pictures of the same points can differ only by a turn or a flip. Find it with Procrustes on training points, then compare them on new ones.
- You'll need both tools for the t-SNE pictures in Part 5. For the question from the start, whether the model *uses* the circle, no picture can help. For that we have to change something.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Move a point, keep the rest
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The smallest push

The probe tells us where an activation lies on the circle. Now we turn it around: *where should I put the activation so that the probe reads Wednesday?*

There are many answers, because the probe only looks at two numbers out of thousands. We take the one that changes as little as possible. Say the probe reads $f(h)=(h-\mu)BW+b$: subtract the mean, go to the PCA coordinates with $B$,
multiply by the weights
$W$, add $b$. Then the smallest change that moves the reading to $y$ is

$$\delta=(y-f(h))W^+B^\top.$$

$W^+$ is the pseudoinverse, which undoes $W$ as well as possible. Check it: put $h+\delta$ into $f$. What do you get? And what happens to a direction that the probe doesn't look at?

Be careful with what this shows. *The probe* will read Wednesday afterwards, always. We built it that way. Whether *the model* says something else is a different question, and only the model can answer it.

For comparison, we'll also copy a part from another prompt. The prompt we change is the **receiver**, the other one is the **donor**. (In [11.3] they're called *base* and *source*.) If the columns of $Q$ are the directions to copy, then
$h'=h+(h_\mathrm{donor}-h)QQ^\top$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 7 — move a point, or copy a part

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

- `replace_coordinates` is the smallest push from above.
- `replace_subspace` copies the donor's part along the columns of `basis` and keeps the rest of the receiver.

Both formulas need directions of length one at right angles. If `basis` isn't like that, raise a `ValueError` with the word “orthonormal”. If the probe can't move its two coordinates independently, no push can reach every target. Then raise
one with the word “controllable”.

<details><summary>Hint</summary>

Follow the shapes. The reading is off by something of shape `[n, 2]`. You want a change of shape `[n, d]`. `t.linalg.pinv(weights)` has shape `[2, k]` and `basis.T` has shape `[k, d]`.

</details>

<details><summary>Expected output</summary>

After the push, the probe reads exactly what you asked for, and nothing outside the directions it looks at has changed. After the copy, the receiver has the donor's numbers along `basis` and its own everywhere else.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def replace_coordinates(activations: t.Tensor, mean: t.Tensor, basis: t.Tensor, weights: t.Tensor, bias: t.Tensor, target: t.Tensor):
#     """Minimum-L2 change satisfying the fitted PCA-coordinate probe.

# The PCA basis must have orthonormal columns, and the probe must have full
# column rank. Nothing outside the probe's column space is changed. Satisfying
# this equation alone does not establish the model uses these coordinates.
# """
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def replace_coordinates(activations: t.Tensor, mean: t.Tensor, basis: t.Tensor,
                        weights: t.Tensor, bias: t.Tensor, target: t.Tensor):
    """Minimum-L2 change satisfying the fitted PCA-coordinate probe.

The PCA basis must have orthonormal columns, and the probe must have full
column rank. Nothing outside the probe's column space is changed. Satisfying
this equation alone does not establish the model uses these coordinates.
"""
    if basis.ndim != 2 or weights.ndim != 2 or basis.shape[1] != weights.shape[0]:
        raise ValueError('Basis [width,k] and weights [k,coordinates] must align.')
    if not t.allclose(basis.T @ basis, t.eye(basis.shape[1], device=basis.device, dtype=basis.dtype), atol=1e-5, rtol=1e-5):
        raise ValueError('Minimum-norm coordinates require an orthonormal PCA basis.')
    if t.linalg.matrix_rank(weights) != weights.shape[1]:
        raise ValueError('Every requested coordinate must be independently controllable.')
    prediction = (activations - mean) @ basis @ weights + bias
    correction = (target - prediction) @ t.linalg.pinv(weights) @ basis.T
    return activations + correction
# END SOLUTION


# EXERCISE
# def replace_subspace(activations: t.Tensor, donor: t.Tensor, basis: t.Tensor):
#     """Copy only donor coordinates in an orthonormal column basis."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def replace_subspace(activations: t.Tensor, donor: t.Tensor, basis: t.Tensor):
    """Copy only donor coordinates in an orthonormal column basis."""
    if not t.allclose(basis.T @ basis, t.eye(basis.shape[1], device=basis.device, dtype=basis.dtype), atol=1e-5, rtol=1e-5):
        raise ValueError('A donor subspace needs an orthonormal column basis.')
    return activations + (donor - activations) @ basis @ basis.T
# END SOLUTION
# HIDE
if MAIN:


    tests.test_minimum_norm_coordinate_edit_matches_constraint_solution(replace_coordinates)
    tests.test_donor_subspace_does_not_copy_complement(replace_subspace)
    tests.test_exact_ring_plane_changes_answer_and_preserves_nuisance(circular_coordinates, fit_pca, fit_ridge_coordinates, replace_coordinates, replace_subspace)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Try it on the planted circle, where we know what the model does: it answers with the weekday nearest to the point. To see whether we break anything, each receiver also carries the number **19** in a direction that has nothing to do with the
weekday. Its donor has a 0 there, and is
three days ahead.

We make two edits. The first pushes the point three days along the circle. The second copies two directions from the donor that are at a right angle to the circle.

**Make a prediction first:** which edit changes the weekday? Which one changes the 19?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    mean, basis, _ = fit_pca(residual, 2)
    probe_mean, weights, bias = fit_ridge_coordinates((residual - mean) @ basis, calendar)
    bias = bias - probe_mean @ weights
    receiver = residual + 19 * rotation[:, 2]
    desired = circular_coordinates((t.arange(7, dtype=t.float64) + 3) % 7, 7)
    patched = replace_coordinates(receiver, mean, basis, weights, bias, desired)
    wrong_plane = replace_subspace(receiver, residual.roll(-3, 0), rotation[:, 2:4])


    # This exact model reads calendar phase in one head and an unrelated scalar in another.
    def calendar_logits(h):
        return (h @ rotation[:, :2]) @ calendar.T


    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for ax, h, title in zip(
        axes,
        [receiver, patched, wrong_plane],
        ["Original residual", "Discovered calendar plane: +3 days", "Orthogonal rank-two control"],
        strict=True,
    ):
        image = ax.imshow(calendar_logits(h).numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
        ax.grid(False)
        ax.set(
            title=title, xlabel="Answer class", ylabel="Original day", xticks=range(7), yticks=range(7)
        )
        for i, answer in enumerate(calendar_logits(h).argmax(-1)):
            ax.text(int(answer), i, "×", ha="center", va="center", fontsize=16, color="white")
    fig.colorbar(image, ax=axes, shrink=0.8, label="Exact-model answer logit")
    plt.show()
    print(
        "Unrelated coordinate after the calendar edit:",
        (patched @ rotation[:, 2]).round(decimals=6).tolist(),
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/geometry_plane_intervention.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The second edit is our control, and yet it changes something. Is it a bad control?

<details><summary>Answer</summary>

No, it does its job. The push along the circle moves all seven answers by three days and leaves the 19 alone. The other two directions replace the 19 by the donor's 0 and leaves all seven answers alone.

So the answer didn't change just because *something* was changed. It changed because the circle was. If we had copied the whole donor, both would have changed, and we couldn't tell which part mattered.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself: turn the answer

Change the angle and the radius below. Before you run it: at which angle does the answer switch from one day to the next? What happens at radius 0? And does a larger radius change the *answer*, or only how sure the model is?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    PLAY_ANGLE_DEGREES = 100
    PLAY_RADIUS = 1.0
    phase = t.tensor(PLAY_ANGLE_DEGREES * np.pi / 180, dtype=t.float64)
    target = PLAY_RADIUS * t.stack((phase.cos(), phase.sin()))
    played = replace_coordinates(receiver[:1], mean, basis, weights, bias, target)
    probabilities = calendar_logits(played).softmax(-1)[0]
    plt.figure(figsize=(8, 3.3))
    positions = np.arange(7)
    plt.bar(
        positions - 0.22,
        calendar_logits(receiver[:1]).softmax(-1)[0].numpy(),
        width=0.22,
        label="Original",
        color="#8a9eb2",
    )
    plt.bar(positions, probabilities.numpy(), width=0.22, label="Coordinate edit", color="#bf4c28")
    plt.bar(
        positions + 0.22,
        calendar_logits(wrong_plane[:1]).softmax(-1)[0].numpy(),
        width=0.22,
        label="Orthogonal-plane control",
        color="#487d9b",
    )
    plt.legend(fontsize=8)
    plt.xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    plt.ylabel("Exact-model answer probability")
    plt.title(
        f"Angle {PLAY_ANGLE_DEGREES}° | radius {PLAY_RADIUS} | unrelated coordinate {float(played @ rotation[:, 2]):.2f}"
    )
    plt.tight_layout()
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/geometry_angle_play.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Into a real model

In Mistral we want to change the activation at the word "Monday", before one particular block, and let the model run on.

There's a trap. "Monday" isn't at the same place in every prompt: the wordings have different lengths, and shorter prompts get filled up with padding. If you replace token number 7 everywhere, you change the wrong word in most prompts and
won't even
notice. So we carry one position per prompt.

We make the change with a **hook**: a function that PyTorch calls just before the block runs. It gets the block's input, and may return a changed one. Always remove a hook when you're done, even if the run crashes. Otherwise your next
"unchanged" run is still changed.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 8 — replace one word's activation

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

- `gather_token_positions(hidden, positions, attention_mask)` returns one vector per prompt, the one at its position. If a position points at padding, raise a `ValueError` with the word “padding”.
- `forward_with_residual_replacement(model, block, encoded, positions, replacement)` runs the model once, with these vectors replaced at the input of `block`, and returns the logits. `replacement` may be on another device or have another
  precision than the model, so convert it first.

<details><summary>Hint</summary>

`hidden[t.arange(len(hidden)), positions]` picks one vector per row. Work on a clone inside the hook. Run the model inside `try`, and remove the hook inside `finally`.

</details>

<details><summary>Expected output</summary>

Only the chosen words change, with padding on either side. No hook is left behind, not even after an error.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def gather_token_positions(hidden: t.Tensor, positions: t.Tensor, attention_mask: t.Tensor):
#     """Read one explicitly aligned real token per row; reject padding positions."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def gather_token_positions(hidden: t.Tensor, positions: t.Tensor, attention_mask: t.Tensor):
    """Read one explicitly aligned real token per row; reject padding positions."""
    batch, length = hidden.shape[:2]
    if positions.shape != (batch,) or attention_mask.shape != (batch, length):
        raise ValueError('Supply one position per row and the matching padding mask.')
    if (positions < 0).any() or (positions >= length).any():
        raise ValueError('Selected token position is outside the sequence.')
    row = t.arange(batch, device=hidden.device)
    if not attention_mask[row, positions].bool().all():
        raise ValueError('Never treat padding as a semantic token.')
    return hidden[row, positions]
# END SOLUTION


# EXERCISE
# def forward_with_residual_replacement(model, block, encoded, positions, replacement):
#     """Replace the input residual to one native decoder block for one forward pass.

# `positions` names the semantic token independently in every padded row. The
# hook always gets removed, even if the model raises; caller controls inference
# and model mode. Returning logits keeps scoring choices visible to the learner.
# """
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def forward_with_residual_replacement(model, block, encoded, positions, replacement):
    """Replace the input residual to one native decoder block for one forward pass.

`positions` names the semantic token independently in every padded row. The
hook always gets removed, even if the model raises; caller controls inference
and model mode. Returning logits keeps scoring choices visible to the learner.
"""
    def hook(module, args):
        hidden = args[0]
        current = gather_token_positions(hidden, positions, encoded['attention_mask'])
        if current.shape != replacement.shape:
            raise ValueError('Replacement must match [batch, residual width].')
        modified = hidden.clone()
        modified[t.arange(len(hidden), device=hidden.device), positions] = replacement.to(hidden)
        return (modified, *args[1:])
    handle = block.register_forward_pre_hook(hook)
    try:
        return model(**encoded, use_cache=False).logits
    finally:
        handle.remove()
# END SOLUTION
# HIDE
if MAIN:


    tests.test_semantic_positions_respect_both_padding_sides_and_cleanup_hooks(forward_with_residual_replacement)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Keep the rest, or wipe it?

Our push keeps everything outside the circle. That sounds clean. But what if Mistral also writes "Monday" somewhere *outside* the circle? Then the model sees two days at once: Wednesday on the circle, and Monday in the rest.

Engels et al. do something else. They set the point on the circle and **wipe the rest**: every other direction is set to its average over the training prompts. Then no Monday is left. But everything else that this word carried is gone, too.

Both are reasonable, and they answer different questions. The first asks: "is the circle enough to change the answer, against everything else that's there?" The second asks: "is the circle enough, if nothing else speaks?" We'll run both.
And we need one more control: wipe
*everything* and put nothing in.

One detail decides whether you can reproduce the paper. Take a single number $h$ with the average 10, and a probe that reads $2(h-10)+1$. We want it to read 5.

- **Our way** uses the probe as it is: $2(h-10)+1=5$, so $h=12$.
- **The paper's way** leaves out the average and the constant: $2h=5$, so $h=2.5$.

Those are very different edits. For all numbers at once, our way is $h'=\mu+(y-b)W^+B^\top$. For the paper's way, split the weights with a QR decomposition, $W=qr$, and let $Q=Bq$. Then

$$h'=\mu-\mu QQ^\top+y\, r^{-1}Q^\top.$$

You find it in [the authors' code](https://github.com/JoshEngels/MultiDimensionalFeatures/blob/ff8c7eee8f13d78805f590ced6f3fc2227dd1daa/intervention/circle_finding_utils.py).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 9 — wipe the rest, in two ways

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Write `mean_ablate_coordinates` (our way) and `author_raw_circle_replacement` (the paper's way). Neither needs the receiver: after wiping, only the average and the point on the circle are left. For the first one you can reuse an earlier
exercise.

<details><summary>Hint</summary>

Our way is your smallest push, with the average as the receiver. For the paper's way, follow the shapes: `target` is `[n, 2]`, the inverse of `r` is `[2, 2]` and `Q.T` is `[2, d]`.

</details>

<details><summary>Expected output</summary>

The test uses four numbers with the averages `[10, 20, 30, 40]`. The first is the example above. Our way gives `[12, 23, 30, 40]` and the paper's way `[2.5, 7/3, 30, 40]`. The last two numbers aren't on the circle, so both leave them at
their average.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def mean_ablate_coordinates(mean: t.Tensor, basis: t.Tensor, weights: t.Tensor, bias: t.Tensor, target: t.Tensor):
#     """Set fitted coordinates; replace the entire complement by its training mean.

# Unlike replace_coordinates, this deliberately discards receiver information
# outside the fitted plane. Compare against mean ablation alone and a pure edit.
# """
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def mean_ablate_coordinates(mean: t.Tensor, basis: t.Tensor, weights: t.Tensor,
                           bias: t.Tensor, target: t.Tensor):
    """Set fitted coordinates; replace the entire complement by its training mean.

Unlike replace_coordinates, this deliberately discards receiver information
outside the fitted plane. Compare against mean ablation alone and a pure edit.
"""
    receiver = mean.expand(*target.shape[:-1], mean.shape[-1])
    return replace_coordinates(receiver, mean, basis, weights, bias, target)
# END SOLUTION


# EXERCISE
# def author_raw_circle_replacement(mean: t.Tensor, basis: t.Tensor, weights: t.Tensor, target: t.Tensor):
#     """Literal row-vector QR formula in the paper authors' intervention code.

# Reference: JoshEngels/MultiDimensionalFeatures, commit ff8c7eee8f13d78805f590ced6f3fc2227dd1daa,
# intervention/circle_finding_utils.py: patch_in_subspace_activations (MIT).
# This sets raw plane coordinates and mean-ablates the complement. It is not
# the affine centered-coordinate constraint used in mean_ablate_coordinates.
# """
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def author_raw_circle_replacement(mean: t.Tensor, basis: t.Tensor,
                                  weights: t.Tensor, target: t.Tensor):
    """Literal row-vector QR formula in the paper authors' intervention code.

Reference: JoshEngels/MultiDimensionalFeatures, commit ff8c7eee8f13d78805f590ced6f3fc2227dd1daa,
intervention/circle_finding_utils.py: patch_in_subspace_activations (MIT).
This sets raw plane coordinates and mean-ablates the complement. It is not
the affine centered-coordinate constraint used in mean_ablate_coordinates.
"""
    if t.linalg.matrix_rank(weights) != weights.shape[1]:
        raise ValueError('The circular probe needs independent coordinate columns.')
    q, r = t.linalg.qr(weights, mode='reduced')
    plane = basis @ q
    return mean + target @ t.linalg.inv(r) @ plane.T - mean @ plane @ plane.T
# END SOLUTION
# HIDE
if MAIN:


    tests.test_mean_ablation_and_literal_author_coordinates_answer_different_questions(mean_ablate_coordinates, author_raw_circle_replacement, replace_coordinates)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 10 — read the activations of every layer

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

This is the reading half of Exercise 8. If you've written such hooks before, read the solution and go on.

Write `capture_residual_positions(model, boundaries, encoded, positions)`. `boundaries` is a list of modules. Run the model once and store the input of each of them at the chosen word. Return the logits and a tensor of shape `[batch, boundaries, width]`,
on the **CPU in float32**. Mistral
runs in half precision, and the SVD needs more.

<details><summary>Hint</summary>

Every hook must know its own number. If you define it inside a loop, all hooks may end up with the last one. A small function that *makes* the hook avoids this. Remove all of them in `finally`.

</details>

<details><summary>Expected output</summary>

You get each module's own input. Reading doesn't change the logits, and no hook is left behind.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def capture_residual_positions(model, boundaries, encoded, positions):
#     """Capture one semantic position at each supplied native residual boundary."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def capture_residual_positions(model, boundaries, encoded, positions):
    """Capture one semantic position at each supplied native residual boundary."""
    saved = {}
    handles = []

    def make_hook(index):
        def hook(module, args):
            saved[index] = (
                gather_token_positions(args[0], positions, encoded["attention_mask"])
                .detach()
                .float()
                .cpu()
            )

        return hook

    try:
        for index, boundary in enumerate(boundaries):
            handles.append(boundary.register_forward_pre_hook(make_hook(index)))
        logits = model(**encoded, use_cache=False).logits
        if set(saved) != set(range(len(boundaries))):
            raise ValueError("Not every requested residual boundary ran.")
        return logits, t.stack([saved[i] for i in range(len(boundaries))], dim=1)
    finally:
        for handle in handles:
            handle.remove()
# END SOLUTION
# HIDE
if MAIN:



    tests.test_native_capture_preserves_baseline_and_cleans_up_on_failure(capture_residual_positions)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- "Move Monday to Wednesday" can mean different edits: push the point along the circle by the smallest step, copy a part from a Wednesday prompt, or set the circle and wipe the rest. They answer different questions, so say which one you
  ran.
- After the push, the *probe* always reads Wednesday, because we built it that way. Only the model's answer tells you whether the model cares.
- In a real model, change the word itself, wherever it sits in the prompt, and remove every hook when you're done.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Weekdays and months in Mistral
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## First, can Mistral do this at all?

Now the real thing: Mistral-7B, the model from the paper. We give it prompts like `Two days from Monday is` and look at the next word.

There are three sets of prompts:

- **Training** prompts are for fitting the PCA and the probe. They all start with "Let's do some days of the week math."
- **Development** prompts have the same wording, but ask for more days. We use them to look around, for example to compare layers.
- **Final** prompts have three wordings that we never fit on: "Consider the weekdays. …", "Let us work out the day. … after …" and "Calendar arithmetic: …". There are 579 of them, 147 about weekdays and 432 about months. Every result we
  report comes from here. If we
  also picked the layer here, the best of 33 layers would look good by luck alone.

And there are two ways to be right. Does the right day beat the other six days? And does it beat *every* word that Mistral knows? If the model would rather say "the" than any weekday, the first score doesn't notice. So we keep both.

<details><summary>Can the second score ever be higher than the first?</summary>

It sounds impossible, but it can happen with a tie. Say Thursday and Friday have exactly the same logit. Each of our two scores takes the first of the two in its own list. Among the seven days that's Thursday. In Mistral's vocabulary it's
the word with the smaller
number, and that may be Friday. In half precision, ties aren't rare.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 11 — find the word, score the answer

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

- `positions_from_spans(offset_mapping, attention_mask, spans)` finds the token of the starting word in each prompt. `spans` says at which characters the word starts and ends, and `offset_mapping` says the same for each token. Return one
  position per prompt.
If the word was split into several tokens, or none fits, we'd edit the wrong place. So raise a `ValueError` with “exactly one” if not exactly one real token overlaps the word, and one with “whole semantic” if that token doesn't cover all of
  it.
- `score_calendar_logits(logits, original_ids, desired_ids, calendar_ids)` scores each prompt in both ways. It returns a dict with one value per prompt under each key:
    - `restricted_token_ids` and `top_token_ids`: the best calendar word, and the best word of all, both as vocabulary numbers;
    - `desired_restricted_correct` and `desired_full_correct`: is that the word we asked for?
    - `original_restricted_correct` and `original_full_correct`: is it the answer to the unchanged prompt?
    - `desired_minus_original_logit`: how far the wanted word is ahead of the original answer.

    If there isn't exactly one answer per prompt, raise a `ValueError` with “Every model row”.

<details><summary>Hint</summary>

When do two intervals overlap? The first starts before the second ends, *and* ends after the second starts.

For the second function: the best calendar word comes out as a number from 0 to 6. How do you turn it into a vocabulary number?

</details>

<details><summary>Expected output</summary>

Three prompts with different padding give the positions `[2, 1, 1]`. In the second test, both answers are right among the calendar words, but only one of them beats the whole vocabulary.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def positions_from_spans(offset_mapping: t.Tensor, attention_mask: t.Tensor, spans: t.Tensor):
#     """Locate a whole, single-token semantic span using actual tokenizer offsets."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def positions_from_spans(offset_mapping: t.Tensor, attention_mask: t.Tensor, spans: t.Tensor):
    """Locate a whole, single-token semantic span using actual tokenizer offsets."""
    left, right = offset_mapping.unbind(-1)
    overlaps = (left < spans[:, 1, None]) & (right > spans[:, 0, None]) & attention_mask.bool()
    if not overlaps.sum(-1).eq(1).all():
        raise ValueError("Each semantic word must overlap exactly one real token.")
    positions = overlaps.long().argmax(-1)
    row = t.arange(len(spans), device=spans.device)
    if ((left[row, positions] > spans[:, 0]) | (right[row, positions] < spans[:, 1])).any():
        raise ValueError("The selected token does not contain the whole semantic word.")
    return positions
# END SOLUTION



# EXERCISE
# def score_calendar_logits(
#     logits: t.Tensor, original_ids: t.Tensor, desired_ids: t.Tensor, calendar_ids: t.Tensor
# ):
#     """Keep full-vocabulary correctness separate from the restricted-choice task."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def score_calendar_logits(
    logits: t.Tensor, original_ids: t.Tensor, desired_ids: t.Tensor, calendar_ids: t.Tensor
):
    """Keep full-vocabulary correctness separate from the restricted-choice task."""
    if (
        logits.ndim != 2
        or original_ids.shape != (len(logits),)
        or desired_ids.shape != (len(logits),)
    ):
        raise ValueError("Every model row needs an original and a desired answer token.")
    if not t.isfinite(logits).all():
        raise ValueError("Nonfinite model logits cannot support an answer claim.")
    row = t.arange(len(logits), device=logits.device)
    top = logits.argmax(-1)
    restricted = calendar_ids[logits[:, calendar_ids].argmax(-1)]
    return {
        "top_token_ids": top,
        "restricted_token_ids": restricted,
        "original_full_correct": top.eq(original_ids),
        "desired_full_correct": top.eq(desired_ids),
        "original_restricted_correct": restricted.eq(original_ids),
        "desired_restricted_correct": restricted.eq(desired_ids),
        "desired_minus_original_logit": logits[row, desired_ids] - logits[row, original_ids],
    }
# END SOLUTION
# HIDE
if MAIN:



    tests.test_token_offsets_do_not_assume_identical_prompt_lengths(positions_from_spans)
    tests.test_restricted_calendar_success_does_not_hide_full_vocabulary_failure(score_calendar_logits)
# END HIDE



# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Run every prompt once

The model takes about 13.6 GiB of GPU memory. We run each prompt once and keep the activation of the starting word ("Monday") before *every* block, together with the answer. Everything below reuses these.

`learner` collects the functions you wrote, so that the helpers in `utils.py` can call them. The helpers only do the looping over prompts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

learner = SimpleNamespace(
    positions_from_spans=positions_from_spans, capture_residual_positions=capture_residual_positions,
    forward_with_residual_replacement=forward_with_residual_replacement, score_calendar_logits=score_calendar_logits,
    fit_pca=fit_pca, circular_coordinates=circular_coordinates, fit_ridge_coordinates=fit_ridge_coordinates,
    coordinate_r2=coordinate_r2, angular_predictions=angular_predictions, cyclic_permutation_test=cyclic_permutation_test,
    replace_coordinates=replace_coordinates, replace_subspace=replace_subspace, mean_ablate_coordinates=mean_ablate_coordinates,
    author_raw_circle_replacement=author_raw_circle_replacement, knn_predictions=knn_predictions,
    neighborhood_scores=neighborhood_scores, fit_procrustes=fit_procrustes,
)
tokenizer, model = utils.load_mistral()
data = utils.capture_calendar_data(model, tokenizer, learner)
for family, entry in data.items():
    sizes = {split: len(rows) for split, rows in entry.rows.items()}
    print(f"{family}: prompts {sizes}, residuals {tuple(entry.acts['final'].shape)} (prompts, block inputs, width)")
print("example prompt:", repr(data["weekday"].rows["final"][0]["prompt"]))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
How good is Mistral without any edit? The table uses your `score_calendar_logits`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rows = []
for family, entry in data.items():
    for split in ("train", "development", "final"):
        answer = entry.choice_ids[t.tensor([row["answer"] for row in entry.rows[split]])]
        scores = score_calendar_logits(entry.logits[split], answer, answer, entry.choice_ids)
        rows.append({
            "family": family, "split": split, "prompts": len(answer),
            "calendar_accuracy": float(scores["desired_restricted_correct"].float().mean()),
            "full_vocabulary_accuracy": float(scores["desired_full_correct"].float().mean()),
        })
display(pd.DataFrame(rows).round(3))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Should we throw out the prompts that Mistral gets wrong?

<details><summary>Answer</summary>

It's tempting. On the final prompts Mistral gets 63% of the weekdays and 80% of the months right. On the training prompts it was 95% of the weekdays, and with longer durations (the development prompts) only 39%.

But we want to know how often an edit gives the answer we ask for. If we drop prompts after looking at the results, we can make any edit look better than it is. So all 579 stay in, for every edit.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One scorer for every edit

We'll compare nine edits. To be fair, they all have to go through the same scorer.

Every prompt gets a donor: the same prompt, with the starting day moved by two. "One day from **Monday** is" gets "One day from **Wednesday** is". The answer we ask for is the donor's right answer, Thursday. An edit is a function that takes
the activations of the
receivers and of the donors, and returns changed ones. Copying everything returns the donors. The push along the circle doesn't look at the donor's activation at all, only at the day we want.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 12 — did the edit work?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Write `intervention_success(edit_fn, pairs, model)`.

1. Get the changed activations from `edit_fn(pairs.receivers, pairs.donors)`. If their shape isn't the receivers' shape, raise a `ValueError` with the word “shape”.
2. Run `model(edited)`. It returns the logits of the calendar words (shape `[n, classes]`) and the best token of the whole vocabulary (shape `[n]`).
3. Return a dict with four numbers:
    - `desired`: on what share of the prompts does the wanted word `pairs.desired` beat the other calendar words?
    - `desired_full`: on what share does it beat all words? Its vocabulary number is `pairs.calendar_ids[pairs.desired]`.
    - `margin`: the logit of the wanted word minus the logit of the original answer `pairs.original`, averaged.
    - `n`: the number of prompts.

<details><summary>Hint</summary>

`logits[t.arange(n), pairs.desired]` picks one logit per prompt. Don't leave out any prompt.

</details>

<details><summary>Expected output</summary>

The test uses a pretend model whose activations *are* the logits. Copying everything works on every prompt, doing nothing on none, and an edit of half the prompts on half of them. In one case the wanted day wins among the days but loses to
another word.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def intervention_success(edit_fn: Callable, pairs: SimpleNamespace, model: Callable) -> dict:
    """Edit every receiver, run the model on the edits and score the answer we asked for.

    `model(edited)` returns (calendar logits `[n, classes]`, top token ids `[n]`).
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    edited = edit_fn(pairs.receivers, pairs.donors)
    if edited.shape != pairs.receivers.shape:
        raise ValueError(f"the edit must keep the receivers' shape {tuple(pairs.receivers.shape)}, got shape {tuple(edited.shape)}")
    calendar_logits, top_ids = model(edited)
    rows = t.arange(len(edited))
    margin = calendar_logits[rows, pairs.desired] - calendar_logits[rows, pairs.original]
    return {
        "desired": float(calendar_logits.argmax(-1).eq(pairs.desired).float().mean()),
        "desired_full": float(top_ids.eq(pairs.calendar_ids[pairs.desired]).float().mean()),
        "margin": float(margin.mean()),
        "n": len(edited),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_intervention_success(intervention_success)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

learner.intervention_success = intervention_success


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is there a circle, and at which layer?

Now look for the circle, with the PCA and the probe from Part 1. The probe gets the first five PCA directions as its input. We fit both on the training prompts and then apply them to the final prompts, at all 33 places: before each of the
32 blocks, and before the last normalisation.

You'll get two figures. In the first, the left column is plain PCA. It has never heard of weekdays; we only coloured the points afterwards. The right column is the probe, which was *told* to make a circle.

The second figure has one row for weekdays and one for months, and shows for each layer:

- **left**: how well the probe reads the place on the circle on new wordings ($R^2$);
- **middle**: whether the classes are in calendar order in the PCA picture. The dashed line is what 95% of 512 shuffled orders stay below;
- **right**: how often five edits give the wanted answer on the development prompts.

The dotted vertical line is the layer we'll use: 16 for weekdays and 10 for months.

**Make a prediction first:** will plain PCA show a circle for the weekdays, for the months, or for both? And will the layer where the probe reads best also be the one where the edits work best?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sweep = utils.layer_sweep(data, learner, model, tokenizer)
utils.plot_projections(data, learner)
utils.plot_layer_sweep(sweep)
chosen = {family: utils.best_layer(points) for family, points in sweep.items()}
print("layer inputs chosen by the development rule:", chosen, "| layers used below:", utils.LAYERS)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/geometry_mistral_projections.png" width="1000">
<img src="media/geometry_mistral_layer_sweep.png" width="1000">
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rows = []
for family, entry in data.items():
    period, layer = len(entry.names), utils.LAYERS[family]
    point = sweep[family][layer]
    final_y = entry.labels["final"]
    # Leave one class out: fit without it, then decode the new-wordings prompts of that class.
    correct = 0
    for held_out in range(period):
        keep = entry.labels["train"].ne(held_out)
        probe = utils.fit_probe(learner, entry.acts["train"][keep, layer], entry.labels["train"][keep], period)
        rows_out = final_y.eq(held_out)
        predicted = (entry.acts["final"][rows_out, layer] - probe.mean) @ probe.basis @ probe.weights + probe.bias
        correct += int(angular_predictions(predicted, period).eq(held_out).sum())
    rows.append({
        "family": family, "layer_input": layer, "new_wording_R2": point["r2"],
        "new_wording_angle_accuracy": point["angle_accuracy"], "unseen_class_angle_accuracy": correct / len(final_y),
    })
decoding = pd.DataFrame(rows).round(3)
display(decoding)
for family, points in sweep.items():
    layer = utils.LAYERS[family]
    p95 = float(np.quantile(points[layer]["order_null"], 0.95))
    stops = max(p["boundary"] for p in points if p["desired"]["full_donor"] > 0.05)
    best = utils.best_layer(points)
    print(f"{family}: lowest R² over all layers {min(p['r2'] for p in points):.2f}; order score at layer {layer} {points[layer]['order_agreement']:.2f} against a 95th percentile of {p95:.2f}; "
          f"last layer where the full donor still works on development prompts: {stops}; "
          f"paper's edit on development prompts at layer {best}: {points[best]['desired']['author_raw_mean_ablated']:.3f}, at layer {layer}: {points[layer]['desired']['author_raw_mean_ablated']:.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Look at the first figure. In which of the two left pictures would you have found the circle without colours? Then look at the second one, right column, after layer 20. What does that tell you?

<details><summary>Answer</summary>

**The months** are the surprise. Plain PCA puts all twelve in a ring, in calendar order, and nobody asked it to. The order score is 0.88, far above the 0.24 that shuffled orders reach.

**The weekdays** at layer 16 don't look like that. PCA separates the days more by height, and the order score (0.56) is only just above the shuffled ones (0.50). Look at the middle column, though: from layer 6 to 13 the weekdays are clearly
in order, and at layer 9 the score is 0.87. By layer 16 that has mostly faded. The probe still finds a circle there, and reads the right day on 84% of the new wordings (97% for months). But the probe was told
to look for one.

There's a stricter test. We leave out one day, train the probe on the other six, and ask it for the missing one. It's right on 48% (months: 82%). So part of what the probe knows is "this is what Monday looks like", and not "Monday is
between Sunday and Tuesday".

**The right column** is about something else. After layer 20, no edit works any more, not even copying everything. But the probe can still read the day, on weekdays almost as well as ever. (For months it gets worse, but it still works.) The
information is still at that word, only the model doesn't come back for it. By then it has already moved what it needs to the end of
the prompt. *You can read it* doesn't mean *the model reads it*. So the best layer for reading isn't the best one for editing, either: weekdays are easiest to read at layer 0.

One more thing, to be honest about our layers. We took both from an earlier version of this experiment. For months, layer 10 is also the best one here. For weekdays, this figure would pick layer 11, with 11 of 28 development prompts against
10 of 28 at layer 16. That's one prompt, so we didn't change it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Now move Monday to Wednesday

This is the experiment from the start of the lesson. Take the activation at the starting word, push it along the circle to where the day two steps later is, and let Mistral finish the sentence.

First run the two ends of the scale yourself, on weekdays: change **only the circle**, and copy **everything** from the donor.

**Make a prediction first:** the probe reads the right day on 84% of these prompts. On what share will the push along the circle give the wanted answer? And on what share will copying everything do it? Look at the number that you wrote down
at the start.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

entry, layer = data["weekday"], utils.LAYERS["weekday"]
probe = utils.fit_probe(learner, entry.acts["train"][:, layer], entry.labels["train"], 7)
pairs = utils.make_pairs(entry, layer, shift=2)
run = utils.model_runner(model, tokenizer, learner, entry.rows["final"], entry.choice_ids, layer)
edits = utils.make_edits(learner, probe, pairs.donor_start, 7)
for name in ("baseline", "pure_coordinate", "full_donor"):
    result = intervention_success(edits[name], pairs, run)
    print(f"{utils.LABELS[name]:22s} requested answer on {result['desired']:.1%} of {result['n']} prompts (whole vocabulary: {result['desired_full']:.1%})")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Is 22% a success or a failure?

<details><summary>Answer</summary>

Both, a little. Without any edit, Mistral gives this answer on 1.4% of the prompts. So two numbers out of 4,096 really do something. But copying everything gives 63%. The circle alone gets about a third of that.

And copying everything isn't perfect either. Mistral gets only 63% of these sums right by itself, so we can't expect much more than that.

</details>

So where is the rest? Remember the two possibilities from Part 3. Maybe the word also says "Monday" somewhere *outside* the circle, and that speaks against our Wednesday. If so, wiping the rest should help. We run everything we have, on
weekdays and on months:

| Edit | What it does |
|---|---|
| **Original** | nothing |
| **Mean only** | wipes everything, puts nothing in |
| **Pure coordinate edit** | pushes along the circle, keeps the rest |
| **Centered plane + mean** | sets the circle our way, wipes the rest |
| **Paper's plane + mean** | sets the circle the paper's way, wipes the rest |
| **Five-PC donor** | copies the donor's part in the five PCA directions |
| **Full donor residual** | copies everything |
| **Random rank-two donor** | copies the donor's part in two random directions |
| **Equal-norm random edit** | adds noise, as large as the change that the *paper's* edit makes |
| **Permuted calendar order** | like the paper's edit, but with a probe that learned the days in a shuffled order |

The last three are drawn 32 times each. The very last one is the hardest to beat. It also wipes the rest, and it also puts something about the wanted day in. Only the *order* of the days around the circle is wrong.

**Make a prediction first:** will wiping the rest help on weekdays, on months, or on both? And how close will the shuffled order come to the real one?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

summary = utils.run_controls(data, learner, model, tokenizer)
decode_rate = {row.family: row.new_wording_angle_accuracy for row in decoding.itertuples()}
utils.plot_signature(summary, decode_rate)
planned = summary[summary.draw.eq(-1)].set_index(["family", "condition"])
display(planned[["n", "desired", "desired_full", "margin"]].round(3))
null_means = summary[summary.draw.ge(0)].groupby(["family", "condition"])[["desired"]].agg(["mean", "max"]).round(3)
display(null_means)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/geometry_signature.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Compare the pure edit with the two edits that wipe the rest. Then look at the shuffled order. What do you believe about the circle now?

<details><summary>Answer</summary>

**Wiping helps, and a lot.** On months the push alone gives the wanted answer on 6% of the prompts, less than wiping everything (9%). With the rest wiped, the same point on the circle gives 50%, and the paper's version 52%. On weekdays it
goes from 22% to 45% and 47%.

So the circle can change the answer. But as long as the rest of the activation is there, it mostly loses. The word says "January" in more than one place.

**The random edits do almost nothing**: at most 3% on weekdays. So it isn't enough to disturb the model.

**The shuffled order** is the uncomfortable one. On weekdays it gets 30% on average, and 45% in the best of 32 tries. The paper's edit gets 47%. So a large part of the success doesn't need the days to be in the right order. It needs
*something* that says which day it is, and a clean background. On months it's
clearer: 19% on average, 29% at best, against 52%.

**Nothing reaches the full donor**: 63% on weekdays and 79% on months. Whatever else the model uses, it isn't in these two numbers.

</details>

The bars say how often an edit fails, but not how. Here are the first three final prompts of each kind, under five of the edits.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

examples = utils.example_answers(data, learner, model, tokenizer)
utils.plot_examples(examples, data)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/geometry_mistral_actual_answers.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In the second weekday prompt, every edit gives the wanted answer. Would you count that as a success for the circle?

<details><summary>Answer</summary>

Better not. Look at the first prompt, "One day from Monday is". We ask for Thursday, and both circle edits say **Friday**. In the second we ask for Friday, and they say Friday. In the third we ask for Saturday, and they say Friday.

And what does Mistral say when we wipe everything and put nothing in? **Friday.** So on these three prompts we didn't move the day. We erased it, or disturbed it, and the model said its favourite.

Now you see why "wipe everything" has to be in the table. It gets 12% on weekdays without knowing which day we want.

The months fail in another way. The pure edit changes nothing. The paper's edit moves the answer in the right direction but one month short: March instead of April, April instead of May. Copying everything is right in all three.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- Yes, there's a circle. For months even plain PCA finds it, in calendar order. The weekdays are in order around layer 9. At layer 16, where we edit, you need a probe to see them.
- The probe reads the right day on 84% of new wordings, but pushing the activation along the circle gives the wanted answer on 22%. For months it's 97% against 6%. **Reading and using are two different things.**
- The push works much better when everything else is wiped. So the word carries the day in more places than on the circle.
- Compare with the right things. Some "successes" are only the model's favourite day, and a circle with the days in the wrong order gets surprisingly far.
- Copying the whole activation still works best.

This is the end of the main path. You can go to the quiz now (leave out question 3), or first look at two more pictures.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Optional: pictures of noise
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
PCA can only turn the cloud and look at it from one side. **t-SNE** and **UMAP** may bend it. They try to keep each point's *neighbours* next to it, and they don't care much about anything else. That gives beautiful pictures with islands.
You'll see them in many papers. What can you believe?

## Sizes and gaps

t-SNE gives every point its own ruler, so that each has about `perplexity` neighbours within reach. In a tight group the ruler is short, in a loose one it's long. What does that do to the picture?

We make three groups in 50 dimensions. A and C are loose, B is ten times tighter. C is four times further from B than A is.

Go deeper: [0.7 Foundations Toolkit, Part 3](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

x3, y3 = utils.three_clusters()
picture = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(x3)
size_data, gap_data = utils.cluster_stats(x3, y3)
size_tsne, gap_tsne = utils.cluster_stats(picture, y3)
print(f"in the data:           radius A/B = {size_data:.2f}, gap(B, C) / gap(A, B) = {gap_data:.2f}")
print(f"t-SNE (perplexity 30): radius A/B = {size_tsne:.2f}, gap(B, C) / gap(A, B) = {gap_tsne:.2f}")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
for ax, points, title in zip(axes, [x3[:, :2], picture], ["The data (first two coordinates)", "t-SNE, perplexity 30"], strict=True):
    for i, name in enumerate("ABC"):
        ax.scatter(*points[y3 == i].T, s=10, label=f"cluster {name}")
    ax.set(title=title, xlabel="coordinate 1", ylabel="coordinate 2")
    ax.legend(fontsize=8)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/geometry_tsne_sizes.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">in the data:           radius A/B = 9.96, gap(B, C) / gap(A, B) = 4.02
t-SNE (perplexity 30): radius A/B = 1.05, gap(B, C) / gap(A, B) = 2.29</pre>

</details>

In the picture, A is about as large as B (1.05), but in the data it's ten times larger. And the long gap is only 2.3 times the short one, not 4. So don't read the size of an island, and be careful with the distance between two of them. What
you can read is who's next to whom.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the hard test. We give t-SNE **pure noise**: 300 random points in 50 dimensions. There are no groups in it. What will it draw?

You don't have to judge it by eye. You have `neighborhood_scores` from Part 2.

**Make a prediction first:** a picture with the points scattered at random has a trustworthiness of about 0.5, a perfect one has 1. Where will t-SNE's picture of noise be? Will it be above or below PCA's picture of the same noise?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 13 — let t-SNE draw noise

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `make_tsne_lie(noise, perplexities, seed)`. It returns a dict with the key `"pca"` and one key per perplexity.
Each value is a dict with `embedding` (the 2-D picture, shape `[n, 2]`), `trust` and `continuity` (your `neighborhood_scores(noise, picture, 5)`). The `"pca"` picture is your `fit_pca` with two components applied to the noise.
For each perplexity, the picture is `TSNE(n_components=2, perplexity=..., init="pca", random_state=seed)` on `noise.numpy()`, converted back to a float32 tensor.

<details><summary>Hint</summary>

Your `fit_pca` gives you the mean and the directions. How do you get from there to two numbers per point? In `neighborhood_scores`, the full space comes first and the picture second.

</details>

<details><summary>Expected output</summary>

Your scores match scikit-learn's, and your pictures match its t-SNE with the same settings.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_tsne_lie(noise: Float[Tensor, "n d"], perplexities: tuple = (5, 30, 100), seed: int = 0) -> dict:
    """Draw noise with PCA and with t-SNE at each perplexity, and score every picture's neighbourhoods."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mean, basis, _ = fit_pca(noise, 2)
    pictures = {"pca": (noise - mean) @ basis}
    for perplexity in perplexities:
        tsne = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed)
        pictures[perplexity] = t.tensor(tsne.fit_transform(noise.numpy()), dtype=t.float32)
    result = {}
    for key, picture in pictures.items():
        trust, continuity = neighborhood_scores(noise, picture, 5)
        result[key] = {"embedding": picture, "trust": trust, "continuity": continuity}
    return result
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_make_tsne_lie(make_tsne_lie)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The top row shows the noise, drawn by PCA and by t-SNE. Below are the scores, together with two things to compare with: the three groups from above, and a picture with the points scattered at random.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

noise = t.randn(300, 50, generator=t.Generator().manual_seed(0))
lie = make_tsne_lie(noise, (5, 30, 100))
structured = make_tsne_lie(t.tensor(x3, dtype=t.float32), (5, 30, 100))
random_picture = t.randn(300, 2, generator=t.Generator().manual_seed(1))
random_trust = float(neighborhood_scores(noise, random_picture, 5)[0])
fig = plt.figure(figsize=(16, 8), constrained_layout=True)
grid = fig.add_gridspec(2, 4)
for i, key in enumerate(lie):
    ax = fig.add_subplot(grid[0, i])
    ax.scatter(*lie[key]["embedding"].T, s=8, color="#37688c")
    ax.set(title=("PCA" if key == "pca" else f"t-SNE, perplexity {key}") + f"\ntrustworthiness {float(lie[key]['trust']):.2f}", xlabel="coordinate 1", ylabel="coordinate 2")
ax = fig.add_subplot(grid[1, :])
width = 0.35
for offset, (label, scores, color) in enumerate([("noise (no structure)", lie, "#b64e32"), ("three clusters (structure)", structured, "#438579")]):
    ax.bar(np.arange(4) + (offset - 0.5) * width, [float(scores[key]["trust"]) for key in lie], width, label=label, color=color)
ax.axhline(random_trust, color="black", linestyle=":", label="a random picture of the noise")
ax.set_xticks(range(4), ["PCA"] + [f"t-SNE, perplexity {p}" for p in (5, 30, 100)])
ax.set(ylabel="Trustworthiness (k=5)", ylim=(0, 1.3), title="The same score on the same axes: noise against structure")
ax.legend(fontsize=9, loc="upper left")
plt.show()
print({str(key): (round(float(row["trust"]), 3), round(float(row["continuity"]), 3)) for key, row in lie.items()})
print("three clusters:", {str(key): (round(float(row["trust"]), 3), round(float(row["continuity"]), 3)) for key, row in structured.items()})
print("random picture trustworthiness:", round(random_trust, 3))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/geometry_tsne_lie.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
How can a picture of noise score 0.80?

<details><summary>Answer</summary>

Even in noise, every point has a *nearest* neighbour. It isn't much nearer than the others, and it means nothing, but t-SNE works hard to keep it. So it scores 0.76, 0.80 and 0.67, above PCA's 0.61 and far above the 0.50 of a random
picture.

PCA's picture of the three *real* groups gets 0.85. If you only knew the two numbers 0.80 and 0.85, you'd think both show about the same amount of structure. Compare like with like: with the same method (t-SNE, perplexity 30), noise gets
0.80 and the groups get 0.93.

So a good score doesn't prove that there are groups. You need to know what the same method does with noise.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Now the calendar

What do t-SNE and UMAP make of Mistral's weekdays and months? We run both with three settings and five seeds each, once on the activations and once on noise of the same size. That's 120 pictures.

For each picture we ask: can your nearest-neighbour classifier name the day of a *new* prompt? How trustworthy is it? And do two seeds give the same picture, once you've turned one over the other? As a control, the classifier also runs with
shuffled training labels.

There's one difference in how they work. UMAP can put new points into a finished picture. scikit-learn's t-SNE can't. It needs all points at once.

**Make a prediction first:** which of the two will name the new weekdays better? And does the difference between them matter for that?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

projection_records = utils.projection_sweep(data, learner)
assert len(projection_records) == 120, "every family, control, reducer, setting and seed is kept"
utils.plot_projection_sweep(projection_records)
frame = pd.DataFrame(projection_records)
umap_weekday = frame[frame.family.eq("weekday") & frame.reducer.eq("umap") & frame.control.eq("real")]
print(f"weekday UMAP identity accuracy over 15 fits: {umap_weekday.knn_accuracy.min():.2f} to {umap_weekday.knn_accuracy.max():.2f}; aligned error over all fits: {frame.aligned_error.min():.2f} to {frame.aligned_error.max():.2f}")
display(frame.groupby(["family", "reducer", "control"])[["knn_accuracy", "shuffled_label_accuracy", "trustworthiness", "continuity"]].mean().round(3))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/geometry_projection_stability.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Is t-SNE the better method for weekdays?

<details><summary>Answer</summary>

It names 99% of the new weekdays, and UMAP 49% (between 33% and 75%, depending on the setting and the seed). But t-SNE has seen the new prompts while it made the picture. It only had to put similar prompts together. UMAP had to place
prompts that it had never seen, with a new wording. The two numbers
answer different questions.

For months both are near 100%, as you'd expect after the ring in Part 4.

On noise and with shuffled labels, the average is near what guessing gives (1 in 7 or 1 in 12). But look at the spread: single runs can be far off.

</details>

## Try it yourself: change the picture, not the data

Change `projection_seed` (0 to 4) and `projection_setting` (0 to 2). The cell shows pictures from the run above, so it's fast. Look at the activations and the noise side by side. Do the prettiest islands belong to the best scores?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

projection_seed = 0
projection_setting = 1
utils.plot_projection_gallery(projection_records, data, seed=projection_seed, setting_index=projection_setting)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/geometry_projection_gallery.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Something to try next</summary>

Find two settings with different pictures and similar scores. Which two groups moved apart? Then ask yourself whether you'd have told a story about that gap.

</details>

## Summary of 5️⃣

- t-SNE and UMAP keep neighbours. They don't keep sizes, and gaps only roughly.
- Noise can get a high neighbour score, because even noise has nearest neighbours. Always run the same method on noise.
- Ask whether the new points were there when the picture was made. If they were, a good score on them is easier to get.
- And no picture tells you whether the model uses what you see. For that we needed Part 4.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 6️⃣ Optional: turn the calendar
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
So far we've only asked for whole days. But a circle has points in between. What does Mistral say halfway between Tuesday and Wednesday? And what happens in the middle of the circle, or far outside?

We take one prompt of each kind, "One day from Monday is" and "One month from January is", and ask for every angle and seven radii. The colour shows which day or month wins. There are three edits: the push that keeps the rest, the paper's
edit that wipes it, and random noise as large as
the paper's change.

If Mistral simply read the angle, then at radius 1 you'd see seven equally wide stripes, each one day after the day you asked for.

**Make a prediction first:** what will you see instead? Think of the three weekday prompts in Part 4.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

angle_records = utils.angle_play(data, learner, model, tokenizer)
utils.plot_angle_play(angle_records)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/geometry_mistral_angle_radius.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Look at the row for radius 1 in the first weekday picture. Which days can you get at all?

<details><summary>Answer</summary>

Only three: Tuesday, Friday and Saturday. If you ask for Monday, Tuesday or Sunday, the model keeps its own answer, Tuesday. Around Wednesday and Thursday you get Friday. There's no point on the unit circle where it says Thursday.

With the rest wiped (middle), more days appear, but the stripes aren't equally wide. Friday and Monday take up two thirds of the circle, and Thursday only comes back as a thin stripe if you push further out.

At radius 0 every angle is the same point, so the bottom row has a single colour. It has to. (In the middle picture it's Monday, but “mean only” says Friday. The paper's way sets the two raw numbers to 0, and not to their average.) Noise of
the same size (right) never changes the answer.

So the angle that the probe reads goes round smoothly, and the answer jumps. It isn't a clock hand that you can turn.

</details>

## Try it yourself: one prompt, your edit

Choose weekdays or months, a starting day, how many days to add, where to push it, and the radius. The cell runs Mistral again with your functions. It prints the best word of all, and draws the probabilities *among the calendar words only*.
A high bar can still belong to an unlikely word.

First say which answer you want. Then try a prompt where Mistral is wrong without any edit.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

play_family = "weekday"  # 'weekday' or 'month'
play_start = 0  # Monday / January
play_offset = 1
play_shift = 2
play_radius = 1.0

entry = data[play_family]
period, layer = len(entry.names), utils.LAYERS[play_family]
index = next(
    i for i, row in enumerate(entry.rows["final"])
    if row["template_index"] == 0 and row["start"] == play_start and row["offset"] == play_offset
)
source = entry.rows["final"][index]
probe = utils.fit_probe(learner, entry.acts["train"][:, layer], entry.labels["train"], period)
receiver = entry.acts["final"][index : index + 1, layer]
target = play_radius * circular_coordinates(t.tensor([(play_start + play_shift) % period], dtype=t.float32), period)
changes = {
    "baseline": receiver,
    "pure_coordinate": replace_coordinates(receiver, probe.mean, probe.basis, probe.weights, probe.bias, target),
    "author_raw_mean_ablated": author_raw_circle_replacement(probe.mean, probe.basis, probe.weights, target),
    "mean_only": probe.mean[None],
}
run_one = utils.model_runner(model, tokenizer, learner, [source], entry.choice_ids, layer)
fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
for ax, (condition, replacement) in zip(axes, changes.items(), strict=True):
    logits, top = run_one(replacement)
    ax.bar(range(period), logits[0].softmax(-1).numpy(), color=utils.COLORS[condition])
    ax.set_xticks(range(period), utils.SHORT[play_family], rotation=45, ha="right")
    ax.set(ylim=(0, 1.02), ylabel="Calendar-only probability", title=f"{utils.LABELS[condition]}\nTop token over the whole vocabulary: {tokenizer.decode(int(top[0]))!r}")
desired = entry.names[(play_start + play_offset + play_shift) % period]
fig.suptitle(f"{source['prompt']} | requested shift {play_shift:+d}, radius {play_radius:g} | desired answer: {desired}")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/geometry_mistral_single_play.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 6️⃣

- The place on the circle changes smoothly, but the answer jumps, and some days never come up. The model doesn't simply read off the angle.
- When you see an answer after an edit, check what the model says when everything is wiped. Friday was often just Friday.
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
You've found a circle, pushed activations along it, and seen what t-SNE does with noise. We ran five more experiments and haven't shown you the results. Now predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a
failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one setting beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** Choose one letter from a to e for each question. The right interval earns all the points for that question. Any other interval earns zero.
Your reasons are for you to check against the reveals. There are 16 points in total. Your score stays in this notebook.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**What you already know.** The push to 100° made the planted model answer Wednesday (class 2). The days in calendar order have a distance agreement of 1. In Mistral, moving the day by two gives the wanted answer on 22% of the prompts with
the pure edit, 47% with the paper's edit and 63% with the full
donor. For months, the paper's edit gives 52%. If you did Part 5: t-SNE's pictures of noise had a trustworthiness of 0.76, 0.80 and 0.67 at the perplexities 5, 30 and 100. PCA's had 0.61, and a random picture 0.50. If you skipped it, leave
out Q3.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A different angle &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 3 you pushed the planted model's point to an angle of 100° at radius 1 and read off the weekday.

**This question changes** the angle.

```diff
- PLAY_ANGLE_DEGREES = 100
+ PLAY_ANGLE_DEGREES = 155
```

**Which class (0 = Monday, ..., 6 = Sunday) does the planted model answer?**

| a | b | c | d | e |
|---|---|---|---|---|
| 0 to 2 (Mon–Wed) | 3 (Thu) | 4 (Fri) | 5 (Sat) | 6 (Sun) |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Another calendar order &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 1, our planted ring had a `cyclic_distance_agreement` of 1.

**This question changes** the order of the names. The seven points stay where they are, but we go through them in steps of two: Monday, Wednesday, Friday, Sunday, Tuesday, Thursday, Saturday.

```diff
- agreement = cyclic_distance_agreement(calendar)
+ agreement = cyclic_distance_agreement(calendar[[0, 2, 4, 6, 1, 3, 5]])
```

**What is the new distance agreement?**

| a | b | c | d | e |
|---|---|---|---|---|
| below -0.75 | -0.75 to -0.25 | -0.25 to 0.25 | 0.25 to 0.75 | 0.75 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. A smaller perplexity &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 5 you scored t-SNE's pictures of 300 random points in 50 dimensions, at the perplexities 5, 30 and 100.

**This question changes** the perplexity to 2, lower than anything you ran. We do it five times, each time with new noise.

```diff
- lie = make_tsne_lie(noise, (5, 30, 100))
+ draw = t.randn(300, 50, generator=t.Generator().manual_seed(seed))
+ lie = make_tsne_lie(draw, (2,), seed=seed)
```

**What is the trustworthiness (`k = 5`) of the perplexity-2 picture?** Predict the median of the five runs. (The seeds are 3 to 7. Each run uses its seed for the noise and for t-SNE, so both change together.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.50 | 0.50 to 0.60 | 0.60 to 0.70 | 0.70 to 0.80 | 0.80 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A bigger shift on weekdays &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** You moved the starting weekday by two, at layer 16, and counted how often the wanted day won among the seven:

| Edit | Share of the 147 prompts |
|---|---:|
| **A** Pure coordinate edit | 22.4% |
| **B** Paper's plane + mean | 46.9% |
| **C** Full donor residual | 62.6% |

So B was 24.5 points ahead of A.

**This question changes** the shift: three days instead of two.

```diff
- pairs = utils.make_pairs(entry, layer, shift=2)
+ pairs = utils.make_pairs(entry, layer, shift=3)
```

**By how many points does A catch up with B?** This is about the gap between them, not about A alone. Take B's old lead over A (24.5 points) and subtract its new lead. If the new lead is 30.5, the result is −6: A has fallen further behind.

| a | b | c | d | e |
|---|---|---|---|---|
| below −15 | −15 to −5 | −5 to 5 | 5 to 15 | 15 or more |

In your reason, also say in which order A, B and C will be. Only the letter counts for the score.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Opposite sides of the year &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** In Part 4 you moved the starting *month* by two, at layer 10. The paper's edit, which sets the circle and wipes the rest, gave the wanted answer on 52% of the prompts.

**This question changes** the shift to six months. That's the other side of the circle, as far as you can go.

```diff
- pairs = utils.make_pairs(entry, layer, shift=2)
+ pairs = utils.make_pairs(entry, layer, shift=6)
```

**On what share of the prompts does the wanted month now win among the twelve?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.20 | 0.20 to 0.40 | 0.40 to 0.60 | 0.60 to 0.80 | 0.80 or more |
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

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",  # "a" to "e" for the gain in percentage points
    "Q5": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",  # Include your predicted order of A, B and C at shift +3.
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

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz({
    "Q1": Interval("b", points=2),
    "Q2": Interval("b", points=2),
    "Q3": Interval("d", points=4),
    "Q4": Interval("e", points=3),
    "Q5": Interval("c", points=5),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a different angle</summary>

**Answer: b.** The planted model says Thursday (class 3).

**A good mental model.** The model takes the day with the nearest angle. Thursday is at $3\times 360°/7 = 154.3°$, less than one degree away from 155°. At 100° the nearest was Wednesday, at 102.9°.

If you chose a, you stayed with the old answer. If you chose c, d or e, check where you started to count: Monday is at 0°, so Thursday is number 3.
</details>

<details>
<summary>Reveal - Q2: another calendar order</summary>

**Answer: b.** The agreement is **−0.50**. In steps of three it's −0.50 too.

**A good mental model.** Two days that are next to each other on the new list are two steps apart on the circle. Two apart become three apart (four steps one way are three steps the other way). And three apart become *one* step: they're
neighbours. So the pairs that should be far apart are now close, and the correlation turns negative.

If you chose c, you expected "no order", so no correlation. But this order isn't random. It's systematically wrong. If you chose a, try listing the days backwards: that's a perfect +1, because walking the other way round doesn't change any
distance. If you chose d or e, remember that the points didn't move. Only
the names did.
</details>

<details>
<summary>Reveal - Q3: a smaller perplexity</summary>

**Answer: d.** The five runs gave **0.740, 0.746, 0.754, 0.749 and 0.757**, with a median of 0.749.

**A good mental model.** t-SNE keeps some of the nearest neighbours even in noise. In Part 5, perplexity 5 gave 0.76. Perplexity 2 cares about even fewer neighbours, but the score still looks at five, so it doesn't get better. It also
doesn't fall to the level of a random picture.

If you chose a, b or c, you may have thought that noise has no neighbours to keep. If you chose e, you may have thought that caring about fewer neighbours means keeping them better. With other versions of the libraries the numbers can move
a little.
</details>

<details>
<summary>Reveal - Q4: a bigger shift on weekdays</summary>

**Answer: e.** A catches up by **17.7 points**.

| Edit | Two days | Three days |
|---|---:|---:|
| **A** Pure coordinate edit | 22.4% | 41.5% |
| **B** Paper's plane + mean | 46.9% | 48.3% |
| **C** Full donor residual | 62.6% | 64.6% |

B's lead shrinks from 24.5 to 6.8 points. The order stays A, B, C.

**A good mental model.** The three edits don't have to react to a new target in the same way. A keeps the rest of the activation, which still says "Monday". The further you go on the circle, the bigger the push. A bigger push has a better
chance against the rest. B has wiped the rest, so it has nothing to push against, and hardly
changes. That fits the numbers, but we haven't tested it here. (After Q5 there's an experiment that comes closer.)

If you chose c, you expected the picture from Part 4 to repeat. If you chose a or b, you expected that a bigger step is harder for A.
</details>

<details>
<summary>Reveal - Q5: opposite sides of the year</summary>

**Answer: c.** The paper's edit gives the wanted month on **51.9%** of the prompts. At two months it was 52.1%.

**A good mental model.** The paper's edit sets a point on the circle and wipes everything else. It doesn't know where the month was before. So for this edit, "six months further" isn't a longer way. It's only another point. And since we use
every starting month with every number of months, both shifts even ask for the same points in the same sentences. What's left is the little that the words after the month have already read from it before layer 10.

If you chose a or b, you thought of a long way to go. If you chose d or e, you may have thought of Q4, where a bigger step helped the *pure* edit.

And it does here, too, much more. **The pure edit goes from 6% to 71.5%.** At six months, the edit that keeps the rest beats the one that wipes it.

That turns our result from Part 4 around. There, wiping the rest helped a lot. Is that only true for small steps? We looked at it separately, with the same target on the circle each time, once with the rest kept and once wiped:

| Shift | Rest kept | Rest wiped | Wiping |
|---|---:|---:|---:|
| Two months | 27 of 432 | 217 of 432 | helps on 190 more |
| Six months | 309 of 432 | 221 of 432 | hurts on 88 |

So "wiping helps" isn't a law. It depends on how far you push. We found this after we'd seen the results, on the same prompts, so treat it as a hint and test it on new wordings. The Bonus shows how.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself: check one answer

Q2 takes a second and needs no Mistral.

```python
calendar = circular_coordinates(t.arange(7, dtype=t.float32), 7)
for order in ([0, 2, 4, 6, 1, 3, 5], [0, 3, 6, 2, 5, 1, 4]):
    print(order, float(cyclic_distance_agreement(calendar[order])))
```

## The runs behind this quiz

The next cell runs all five experiments again, checks the key and draws the figure. You don't have to run it. It's there so that you can check every number above.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right
import time

def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]

started = time.perf_counter()
# Q1: the exact toy model, edited to 155 degrees
phase = t.tensor(155 * np.pi / 180, dtype=t.float64)
toy_mean, toy_basis, _ = fit_pca(residual, 2)
toy_z_mean, toy_weights, toy_bias = fit_ridge_coordinates((residual - toy_mean) @ toy_basis, calendar)
toy_bias = toy_bias - toy_z_mean @ toy_weights
toy_player = replace_coordinates(residual[:1] + 19 * rotation[:, 2], toy_mean, toy_basis, toy_weights, toy_bias, t.stack((phase.cos(), phase.sin())))
q1_logits = calendar_logits(toy_player)[0]
q1_value = float(q1_logits.argmax())
print(f"Q1: at 155 degrees the exact model answers class {int(q1_value)} ({['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][int(q1_value)]}); logits {[round(float(v), 2) for v in q1_logits]}")
# Q2: the same seven points in a different order
q2_orders = {"every other day": [0, 2, 4, 6, 1, 3, 5], "every third day": [0, 3, 6, 2, 5, 1, 4]}
q2_values = {name: float(cyclic_distance_agreement(calendar[order])) for name, order in q2_orders.items()}
q2_value = q2_values["every other day"]
print("Q2: distance agreement of the reordered ring:", {k: round(v, 3) for k, v in q2_values.items()})
# Q3: t-SNE on noise at perplexity 2, five noise draws
q3_trust = []
for seed in (3, 4, 5, 6, 7):
    draw = t.randn(300, 50, generator=t.Generator().manual_seed(seed))
    q3_trust.append(float(make_tsne_lie(draw, (2,), seed=seed)[2]["trust"]))
q3_value = float(np.median(q3_trust))
print(f"Q3: trustworthiness at perplexity 2 over noise seeds 3 to 7: {[round(v, 3) for v in q3_trust]}; median {q3_value:.3f} (Part 5, perplexities 5, 30, 100: {[round(float(lie[p]['trust']), 3) for p in (5, 30, 100)]})")
# Q4 and Q5: shifted pairs on Mistral
def shifted_rates(family: str, shift: int, conditions: tuple) -> dict:
    entry, layer = data[family], utils.LAYERS[family]
    period = len(entry.names)
    probe = utils.fit_probe(learner, entry.acts["train"][:, layer], entry.labels["train"], period)
    pairs = utils.make_pairs(entry, layer, shift)
    run = utils.model_runner(model, tokenizer, learner, entry.rows["final"], entry.choice_ids, layer)
    edits = utils.make_edits(learner, probe, pairs.donor_start, period)
    return {name: intervention_success(edits[name], pairs, run)["desired"] for name in conditions}

q4_values = dict(zip("ABC", shifted_rates("weekday", 3, ("pure_coordinate", "author_raw_mean_ablated", "full_donor")).values()))
print(
    "Q4: weekday shift +3, requested-answer share:",
    {k: round(v, 3) for k, v in q4_values.items()},
    "(shift +2 in Part 4: pure, paper's, donor =",
    [round(float(planned.loc[("weekday", c), "desired"]), 3) for c in ("pure_coordinate", "author_raw_mean_ablated", "full_donor")],
    ")",
)
q5_all = shifted_rates("month", 6, ("pure_coordinate", "author_raw_mean_ablated", "full_donor"))
q5_value = q5_all["author_raw_mean_ablated"]
print("Q5: month shift +6:", {k: round(v, 3) for k, v in q5_all.items()}, f"(the paper's plane plus mean at shift +2 in Part 4: {float(planned.loc[('month', 'author_raw_mean_ablated'), 'desired']):.3f})")
print(f"key runs took {time.perf_counter() - started:.0f} s")
utils.plot_quiz_runs(
    q1=q1_logits.numpy(), q2={"chronological": 1.0, **q2_values}, q3={"perplexity 2 (median)": q3_value, **{f"perplexity {p}": float(lie[p]["trust"]) for p in (5, 30, 100)}},
    q4={"shift +2": [float(planned.loc[("weekday", c), "desired"]) for c in ("pure_coordinate", "author_raw_mean_ablated", "full_donor")], "shift +3": list(q4_values.values())},
    q5={"shift +2": float(planned.loc[("month", "author_raw_mean_ablated"), "desired"]), "shift +6": q5_value},
)
# The written key must match what these runs produced.
lead_at_two = planned.loc[("weekday", "author_raw_mean_ablated"), "desired"] - planned.loc[("weekday", "pure_coordinate"), "desired"]
lead_at_three = q4_values["B"] - q4_values["A"]
q4_gain = 100 * (lead_at_two - lead_at_three)
EDGES = {
    "Q1": [2.5, 3.5, 4.5, 5.5],
    "Q2": [-0.75, -0.25, 0.25, 0.75],
    "Q3": [0.5, 0.6, 0.7, 0.8],
    "Q4": [-15, -5, 5, 15],
    "Q5": [0.2, 0.4, 0.6, 0.8],
}
measured = {"Q1": q1_value, "Q2": q2_value, "Q3": q3_value, "Q4": q4_gain, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
q4_order = Ranking.from_values(q4_values, eps=0.03).key_text
assert q4_order == "A < B < C", f"Q4: the reveal says A < B < C, the runs say {q4_order}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
if t.cuda.is_available():
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")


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

There's one panel per question. **Q1:** the planted model's score for each day at 155°. **Q2:** the agreement of the real order (1) and of two others (−0.5). **Q3:** t-SNE on noise at perplexity 2, next to the three from Part 5. **Q4:**
compare the first two blue bars (two days) with the first two orange bars (three
days). The step between them gets much smaller. **Q5:** the paper's edit for two and for six months.

</details>

## What this quiz tested

- **The nearest angle wins** in our planted model (Q1).
- **Different isn't the same as in order** (Q2): same points, other names, opposite score.
- **Noise doesn't score zero** (Q3), so compare with noise at the same setting.
- **Two edits can react differently to a new target** (Q4), even if their order stays the same.
- **An edit that wipes the rest doesn't know how far it goes** (Q5). One that keeps the rest does.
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
## What have we learned?

We started with a question: if you slide Monday along the circle to Wednesday, will Mistral answer as if you'd said Wednesday?

Sometimes. For a step of two it mostly doesn't, unless you also wipe the rest of the activation. For months and a step of six it mostly does, even without wiping. Copying everything is always better than the circle alone. So these directions
can carry part of the date into the answer, but not all of it. And we can't say that the model needs them to be a *circle*: on weekdays, days in the wrong order
get 30% on average and 45% at best, against 47% for the right order.

And you can now take apart a claim like "the model has a circle of weekdays". Can you *see* it, without telling the method what to look for? Are the days in *order*, or only different? Can you *read* it on new sentences? Does the *answer*
follow when you change it? And does it follow more than with a circle in the wrong order?

## What this lesson doesn't show

- **Other tasks or models.** We used two kinds of sums, with new wordings, in one model.
- **That the circle is how the model calculates.** We changed one word at one layer. There may be other places and other directions. Copying everything does better, so something is missing.
- **When exactly wiping helps.** We only looked at a few step sizes, and at two of them closely.
- **Whether the paper is right.** We repeated one of its edits on new sentences. The paper has more experiments than that.

## The same average, the same prompts?

This is about Q5. The paper's edit worked on 225 of 432 prompts at two months, and on 224 at six. That looks as if nothing had changed. But are they the *same* prompts? What's the smallest number of prompts that must have changed, and
what's the largest number that could have?

<details><summary>Check your answer</summary>

If `b` prompts worked both times, then `225 + 224 − 2b` of them changed. `b` can be anything from 17 (because 225 + 224 is 17 more than 432) to 224. So between **1 and 415** prompts changed.

We ran it again and looked. **134** worked both times, 91 only at two months, 90 only at six, and 117 never. So **181** of 432 changed, and the average didn't show it.

Does that contradict the Reveal of Q5? We compared prompts with the same *starting* month, and those ask for different months at the two shifts. What do you expect if you pair the prompts that ask for the same month in the same sentence? We
haven't run that one.

You can run it yourself. It needs Mistral and takes two edits. The trick is to keep one true or false per prompt instead of averaging.

```python
def month_hits(shift):
    entry = data["month"]
    layer = utils.LAYERS["month"]
    probe = utils.fit_probe(learner, entry.acts["train"][:, layer], entry.labels["train"], 12)
    pairs = utils.make_pairs(entry, layer, shift)
    edits = utils.make_edits(learner, probe, pairs.donor_start, 12)
    run = utils.model_runner(model, tokenizer, learner, entry.rows["final"], entry.choice_ids, layer)
    edited = edits["author_raw_mean_ablated"](pairs.receivers, pairs.donors)
    calendar_logits, top_ids = run(edited)
    return calendar_logits.argmax(-1) == pairs.desired

hit_two, hit_six = month_hits(2), month_hits(6)
print("Both", int((hit_two & hit_six).sum()), "Switched", int((hit_two != hit_six).sum()))
```

One of the prompts at six months has a tie: April and May have exactly the same logit, and we wanted May. Among the twelve months the first one wins, April. In the whole vocabulary May wins, because its number is smaller. Here you see how
the second score can be higher than the first.

</details>

## Does wiping help?

In the Reveal of Q5, wiping the rest helped at two months and hurt at six. To be sure that it's the *wiping*, we need all four combinations: move the point on the circle or leave it, and keep the rest or wipe it. What would you expect if
you wipe the rest and *don't* move the point?

<details><summary>All four combinations</summary>

| Shift | Nothing | Only wipe | Only move | Move and wipe |
|---|---:|---:|---:|---:|
| Two months | 8 | 15 | 27 | 217 |
| Six months | 0 | 0 | 309 | 221 |

Each number is how often the wanted month won, out of 432. Wiping alone does almost nothing (8 to 15, and 0 to 0). It only matters together with the move. At two months it adds 190, or 183 more than it adds without the move. At six months
it takes away 88.

To wipe without moving, first read where the point is: `(r - probe.mean) @ probe.basis @ probe.weights + probe.bias`. Then give that to `mean_ablate_coordinates`. Don't use "mean only" from Part 4, because that wipes the circle too.

The last column uses *our* way of setting the point, and Q5 used the paper's. That's why it says 221 and not 224.

We tried this on the same prompts that gave us the idea. Before you believe it, write new sentences and test it there.

</details>

## Where to go from here

1. **How far do you have to push?** Run the pure edit and the paper's edit for every step from 1 to 11 months, and draw both curves. Where do they cross? This is the experiment we'd do next.
2. Find out which *answers* come up when an edit fails. Is it the model's favourite, the old answer, or a neighbour of the wanted one?
3. Do the circle and the full donor fail on the same prompts?

## Reading

- [Engels et al., Not All Language Model Features Are One-Dimensionally Linear](https://arxiv.org/abs/2405.14860v3) and [the authors' implementation](https://github.com/JoshEngels/MultiDimensionalFeatures)
- [Gurnee and Tegmark, Language Models Represent Space and Time](https://arxiv.org/abs/2310.02207v3): a broader study of entity coordinates. This lesson doesn't reproduce its space and time experiments.
- [Make it SING](https://arxiv.org/abs/2603.14610v2): null-space semantics, and why judging them needs a VLM judge.
- [UMAP's new-data transformation](https://umap-learn.readthedocs.io/en/latest/transform.html) and [scikit-learn t-SNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html): UMAP transforms new points and
  scikit-learn's t-SNE can't, so the two answer different questions.
'''
