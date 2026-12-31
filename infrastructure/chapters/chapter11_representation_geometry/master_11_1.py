# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Find a useful view", "icon": "1-circle-fill", "subtitle": "(12%)"},
    {"title": "Check what the picture preserves", "icon": "2-circle-fill", "subtitle": "(12%)"},
    {"title": "Change the model, then read its answer", "icon": "3-circle-fill", "subtitle": "(15%)"},
    {"title": "Calendar geometry in Mistral", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "Does a nonlinear view preserve structure?", "icon": "5-circle-fill", "subtitle": "(18%)"},
    {"title": "Turn the calendar continuously", "icon": "6-circle-fill", "subtitle": "(10%)"},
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
“Two days from Monday is …” Suppose we could read the weekday from a point on a circle in a language model's hidden state.
If we moved Monday's point to Wednesday's, would the model now answer Friday? Would we have to copy the whole hidden state from a Wednesday prompt?
Or could we read the day at a layer where neither edit changes the answer?

We study two things: a **toy** where we plant a calendar circle in a residual stream ourselves, so every answer is known, and **Mistral-7B-v0.1** on weekday and month arithmetic, the model of Engels et al.'s paper on circular features.
The toy lets us debug the method. It doesn't tell us what a pretrained model must do.
Along the way you'll also meet the tools that make such claims checkable: PCA and SVD, probes, neighbourhood scores, and what t-SNE and UMAP do and don't preserve.
In this section you will:

- look for a circle with PCA and compare chronological order with weekday identification,
- measure what a 2-D picture keeps and loses using noise as a control,
- edit activations inside the circle, outside it and with a donor,
- compare weekday and month edits on new wordings against a baseline, random planes and permuted calendar orders.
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
If PCA, t-SNE or permutation tests are new to you, the short parts of the [0.7 Foundations Toolkit](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) build them:
Part 2 (PCA and effective rank), Part 3 (t-SNE and UMAP) and Part 5 (permutation nulls). Each place in this lesson that needs one links to it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Find a useful view

You'll fit PCA from the SVD on training activations, plant a calendar circle in a toy residual stream, and test whether a picture shows order or only identity.

> ##### Learning Objectives
>
> - Implement centered PCA from SVD and fit transformations on training data
> - Explain when removing a prompt-template mean uses the evaluation batch
> - Compare word identity with chronological order using different controls

### 2️⃣ Check what the picture preserves

You'll measure which neighbours a 2-D picture invents or loses, and align two pictures without mistaking a rotation for a different geometry.

> ##### Learning Objectives
>
> - Implement trustworthiness and continuity
> - Align representations with an orthogonal map and say what it can't repair

### 3️⃣ Change the model, then read its answer

You'll derive the smallest edit that sets a fitted coordinate, check it on the toy, and put it into a real decoder's residual stream with hooks.

> ##### Learning Objectives
>
> - Derive the smallest activation edit that changes a fitted coordinate
> - Implement mean ablation (two conventions) and donor-subspace replacement
> - Implement a native residual-stream replacement at an aligned token position

### 4️⃣ Calendar geometry in Mistral

You'll run Mistral 7B on weekday and month arithmetic, find the circle, and edit it, with every control on the same axes. This part holds the signature result.

> ##### Learning Objectives
>
> - Align the starting word's token and score calendar-only against full-vocabulary answers
> - Implement the success rate of an intervention family and compare it with controls
> - Compare decoding with causal effect on new prompt wordings

### 5️⃣ Does a nonlinear view preserve structure?

You'll compare t-SNE on noise and on three clusters, then score UMAP and t-SNE pictures of the calendar with your own metrics.

> ##### Learning Objectives
>
> - Understand what t-SNE and UMAP preserve, and what their sizes and gaps mean
> - Implement a control that makes t-SNE lie, scored by neighbourhood metrics
> - Compare nonlinear views across seeds and settings, against noise and shuffled labels

### 6️⃣ Turn the calendar continuously

You'll turn the requested angle and radius off the grid and inspect one real intervention token by token.

> ##### Learning Objectives
>
> - Sweep angles and radii and compare coordinate edits, mean ablation and a random direction
> - Explain why decoding does not imply causal sufficiency

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened.

> ##### Learning Objectives
>
> - Predict what happens to a geometry measurement when you change the edit, the order, the perplexity or the shift
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Read what we learned and what this lesson doesn't show, and pick a further investigation.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Parts 1 to 3 and the t-SNE exercise run on a CPU in seconds.
Parts 4 to 6 and the quiz run Mistral 7B and need a CUDA GPU with 16 GB: a full run, quiz included, took 4 minutes 42 seconds (about 5 minutes) on an NVIDIA RTX 5090 Laptop GPU, with a peak of 13.6 GiB of GPU memory, so a GPU with 16 GB is enough.
The first run downloads the pinned Mistral checkpoint (about 14.5 GB). Treat the difficulty ratings and time estimates as relative: try each exercise yourself, use the help when stuck, and read the solution when you would learn more by moving on.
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
# 1️⃣ Find a useful view
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## PCA: which directions contain variation?

Let $X\in\mathbb R^{n\times d}$ contain one activation per row. After subtracting
the training mean, write $X-\bar x=U S V^\top$. The columns of $V$ are orthogonal
directions in activation space. Projecting onto the first $k$ columns gives
$Z=(X-\bar x)V_k$, with shape `[examples, k]`.

The variance along PC $i$ is $S_i^2/(n-1)$. Its fraction of **all** training
variance is $S_i^2/\sum_jS_j^2$; don't normalize using only retained components.
A plot can show little of the original variance even when its axes look tidy.

For a new activation, reuse the training mean and basis. Fitting another PCA
to the new points answers a different question. Component signs are arbitrary;
compare the subspace or pairwise distances when checking two correct answers.

The exponential of the entropy of these variance fractions is the *effective rank* from 0.7 Part 2: the same fractions, summarised as the number of directions the spread really uses.

Go deeper: [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds PCA from the SVD and measures spread.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 1 — Fit PCA on training activations

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Return the mean `[d]`, basis `[d, k]` and variance fractions `[k]`. Use reduced SVD. The test includes a huge direction found only in held-out data: your fitted basis must ignore
it. If all rows are identical, the variance fractions are undefined. Raise `ValueError` with “Constant” in the message.

<details><summary>Help — where should I start?</summary>

The right singular vectors are the rows of `Vh`. Transpose the first `k` rows. A common bug is returning columns of `U`, which live in example space.

</details>

<details><summary>Expected output</summary>

The two retained components explain 90% and 10%; a held-out vector entirely in the third coordinate projects to `[0, 0]`.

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
## A calendar hidden by prompt wording

Represent weekday $a$ by $(\cos(2\pi a/7),\sin(2\pi a/7))$. Monday is phase zero;
Sunday sits next to Monday across the angle boundary. Add a large offset for
each prompt template, then rotate the entire representation. Raw PCA can spend
its first components explaining these template offsets instead of weekdays.

If every template includes each class exactly once, subtracting that template's
mean removes its offset. But this is a **batch assumption**. Applying it to a
held-out template uses that batch's examples. If the batch contains Monday
three times and no Sunday, the subtraction also changes the calendar signal.
We'll call this *transductive template centering*, and keep ordinary
train-fitted centering as a separate comparison.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Why use an explicit least-squares solver?</summary>

Later we will cast activation edits to BF16. Tiny fitting differences can land
on opposite sides of a rounding boundary and change a winning token. We use
the CPU SVD least-squares driver (`gelsd`) and test repeatability on identical
inputs, including a rank-deficient design. This still solves the same minimum-norm
least-squares problem; it does not change the target coordinates.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 2 — Represent a circle and remove a template offset

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement phase coordinates, nearest-angle decoding and class-balanced template centering. Use `-1` to abstain when both coordinates are exactly zero: the zero vector has no angle.

<details><summary>Help — where should I start?</summary>

Use `atan2(y, x)`, divide by the phase spacing, round, and wrap modulo the period. Subtract along the class axis of `[templates, classes, width]`, not across templates.

</details>

<details><summary>Expected output</summary>

Multiplying every radius by nine leaves all predictions unchanged. A tiny negative angle still decodes to Monday. An incomplete template batch does not recover the original
coordinates exactly.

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
Three prompt templates each add a large offset to the same seven calendar points. We fit PCA on templates 0 and 1 and project template 2 with that same fit.

**Make a prediction first:** how many of the first two PCs will be available to show the calendar on the raw grid and after balanced per-template centering?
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
<details><summary>Help - how should I interpret this?</summary>

On the raw grid the first PC explains 99% of the variance and it is the template offset: the three templates sit in three separate columns, and the calendar is spread only along PC2, which holds 1%.
One coordinate of the circle is all that survives, so the picture can't show a circle.
After balanced per-template centering the first two PCs explain 50% each, the seven days sit on a circle in calendar order, and the held-out batch lands exactly on the training templates' points.
That works because every batch contains each day exactly once, which is the batch assumption.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A coordinate probe is a supervised claim

We can fit a map from activation coordinates to the known calendar phase.
With centered inputs $Z$ and targets $Y$, ridge regression solves
$\min_W\|ZW-Y\|_F^2+\lambda\|W\|_F^2$. Fit the intercept separately so that a
large constant target offset isn't shrunk towards zero.

A low training error is unsurprising when the probe has many dimensions. Use
unseen examples, and distinguish unseen prompt templates from unseen entities:
a probe which has seen Monday under one template has still seen Monday.
$R^2=1-\mathrm{SSE}/\mathrm{SST}$ compares coordinate predictions with the
constant-mean predictor. Negative values are meaningful failures, not values
to clip out of the chart.

Go deeper: [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) covers least squares, ridge and probes.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 3 — Fit and evaluate an affine coordinate probe

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Return the input mean, weights and target mean. For zero ridge use least squares. The CPU test includes linearly dependent columns and expects a repeatable minimum-norm solution. An SVD-based driver such as `gelsd` handles this case.
For positive ridge solve the regularized normal equations. Then implement joint-coordinate R².

<details><summary>Help — where should I start?</summary>

Predictions are `(x - mean) @ weights + bias`. Do not regularize a column of ones. For the test with `x = [-1, 1]`, the design energy is 2.

</details>

<details><summary>Expected output</summary>

For `y = 3x + 7` and ridge 2, the slope becomes 1.5 while the intercept stays 7. The mean-only predictor has R² zero.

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
## Identity is not circular order

Imagine seven isolated points, one per weekday. A classifier can identify all
seven perfectly without their distances reflecting the calendar. Relabeling a
ring preserves separability too: the points are still distinct, but Tuesday
might now lie opposite Monday.

We'll compare all pairwise class-centroid distances with distances around the
chronological unit circle. Permute **class names** as a unit across templates,
not individual rows. This preserves the easy identity problem while removing
the proposed chronological organization. Rotations and reflections of a real
ring can still tie with the original arrangement; those ties belong in the null.

The permutation p-value `(1 + null scores >= observed) / (1 + number of nulls)`
never becomes zero just because a finite simulation missed a rare arrangement.

Go deeper: [0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds the permutation null.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 4 — Separate label prediction from circular structure

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement Euclidean kNN, breaking distance ties by training row and vote ties by lowest label. For the distance correlation use each off-diagonal pair once.
Return `(observed, null, probability)` for the permutation test. Every row must permute all class indices once. Raise `ValueError` with “permute” for invalid orders. Count scores within `1e-7` below the observation as ties.

<details><summary>Help — where should I start?</summary>

`torch.pdist` returns the upper triangle without the diagonal. Center each distance vector before their normalized dot product. For kNN ties, sort labels and choose the smallest
class.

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
**Make a prediction first:** how many of 256 random class orders will match the planted ring's chronological-distance correlation? Consider turning the ring over before you decide.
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
<details><summary>Help - how should I interpret this?</summary>

The planted ring's agreement with the chronological circle is 1.0.
The 256 random class orders mostly score between -0.45 and 0.7, and one of them also reaches 1.0, so p = (1 + 1) / (1 + 256) = 0.0078: that arrangement is the ring walked the other way, which keeps every distance.
Any permutation leaves seven distinct points, so a classifier that identifies the weekday stays perfect; only the order statistic notices that the calendar has been scrambled.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

A training-fitted PCA is a view of variation. Balanced template centering and class-order permutations test different claims from lexical class identification.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Check what the picture preserves
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Neighborhoods can be invented or lost

A projected point can acquire a neighbor that was distant in the original
space. *Trustworthiness* penalizes these intrusions by their original ranks.
It can also lose an originally close neighbor. *Continuity* asks the reverse
question. Both range from 0 to 1 in their usual valid regime; identity views
score 1. A projection can fail these checks while still making attractive
clusters.

For each point, exclude itself, rank all other points starting at one, and find
its first `k` neighbors. For trustworthiness, sum `(original_rank - k)` only for
neighbors introduced in the projection. Normalize the total penalty by
`2 / (n * k * (2*n - 3*k - 1))`. Swap the two spaces for continuity.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 5 — Measure neighborhood errors

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement both rank-based scores for aligned high- and low-dimensional observations. Restrict `k < n/2`. Neither function may read labels.

<details><summary>Help — where should I start?</summary>

Set the diagonal distance to infinity before sorting. Build inverse ranks with `scatter_`. A common bug includes each point as its own nearest neighbor, inflating both scores.

</details>

<details><summary>Expected output</summary>

The random-fixture results agree with scikit-learn trustworthiness in both directions. The identity mapping scores `(1, 1)`.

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
## The axes are not the result

Two equally good projections may be rotated, translated or reflected. Before
calling this instability, align the same observations with an orthogonal map.
For centered row-vector matrices `X` and `Y`, write `X.T @ Y = U S Vh`; the
least-squares orthogonal alignment is `R = U @ Vh`.

This preserves distances and permits reflections. It cannot repair a distorted
neighborhood. Fit the alignment on shared training observations, then inspect
new observations; matching two training pictures alone proves little.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 6 — Align representations with Procrustes

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return the two training means and orthogonal row-vector transform. Keep scale fixed so that an incorrect radius remains observable.

<details><summary>Help — where should I start?</summary>

Transform a new source point using `(x - source_mean) @ R + target_mean`. Reversing `U` and `Vh` rotates in the wrong direction.

</details>

<details><summary>Expected output</summary>

The test recovers a reflection plus a large translation and applies it correctly to a new point.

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

Trustworthiness and continuity measure opposite neighborhood errors. Fit Procrustes on training correspondences before comparing held-out alignment.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Change the model, then read its answer
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From decoding to an intervention

Suppose the probe is $f(h)=(h-\mu)BW+b$, where the PCA basis $B$ has orthonormal
columns. We want $f(h+\delta)=y_\mathrm{target}$ while changing as little as
possible. If $W$ has independent columns, the minimum-norm edit is

$$\delta=(y_\mathrm{target}-f(h))W^+B^\top.$$

Its component outside the probe's column space is zero. Verify this algebra,
then ask what the model does with the changed residual. The constraint makes
the probe report the desired coordinate by construction; it does **not** make
the model's answer change by construction.

As a control, copying a donor's coordinates in an orthonormal subspace $Q$ gives
$h'=h+(h_\mathrm{donor}-h)QQ^\top$. Copying the entire residual is a useful upper
comparison but also replaces nuisance information.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 7 — Change a coordinate without replacing the whole residual

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement the minimum-norm probe edit and donor subspace replacement. Reject a basis without orthonormal columns and a probe that can't control both coordinates. Raise `ValueError` with “orthonormal” or “controllable” respectively.

<details><summary>Help — where should I start?</summary>

For weights `[k, 2]`, the pseudoinverse has shape `[2, k]`. Multiply the coordinate error by that inverse and by `basis.T`. Never invert a non-square weight matrix.

</details>

<details><summary>Expected output</summary>

The edited probe reaches its requested coordinates. Next we'll check what happens to two different outputs of the model.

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
The receiver carries an unrelated scalar of 19. The donor is three days ahead and has scalar zero. We'll request a **+3 day** shift in the fitted calendar plane.
The control copies only an orthogonal two-dimensional plane containing the scalar.

**Make a prediction first:** which of the two edits will change the weekday, the unrelated scalar, or both?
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
Why does a successful control change one output?

<details><summary>Answer</summary>

The fitted-plane edit shifts all seven answers by three days and preserves 19. The orthogonal donor control leaves all seven answers unchanged.
It copies the donor's scalar, so `wrong_plane @ rotation[:, 2]` is zero up to rounding. Copying the whole donor would change both outputs.

If a verified calendar-only edit left the answers unchanged, that would count against the proposed control of the answer.
If it changed the unrelated scalar, we'd first have to fix the edit. We wouldn't yet know whether the model uses that plane.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try It Yourself — turn the answer around the circle

Change the angle and radius below. Before running, predict when the answer
changes, what happens at radius zero, and whether doubling the radius changes
confidence or identity. Then try replacing the whole donor residual and inspect
the unrelated coordinate. Keep the orthogonal-plane control in view.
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
## Put the edit into a native model

A hook must modify the semantic token you intended, not the same array index in
every prompt. Left padding, right padding and different tokenized lengths can
all change that index. Carry an explicit position for every row and check it
against the attention mask.

For a decoder block, its input is the residual before that block performs its
attention and MLP writes. A forward pre-hook can clone this tensor, replace one
position per row, and return the modified input. Remove the hook in `finally`:
a failed experiment must not silently alter the next baseline run.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 8 — Replace one real token at one residual boundary

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement aligned token reads and a one-forward residual replacement. Raise `ValueError` mentioning “padding” if a selected token is padding.
Before assigning a CPU replacement, match the block input's device and dtype. Return the actual logits for scoring.

<details><summary>Help — where should I start?</summary>

Use row indices together with the per-row positions. Reject padding. Register the pre-hook once, then place model execution inside `try` and hook removal inside `finally`.

</details>

<details><summary>Expected output</summary>

Only the selected tokens change. Left/right padding is respected, and no hook remains after success, bad input or a deliberate model exception.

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
## Two causal questions: change a coordinate, or isolate it?

Our first edit preserves every residual component outside the fitted plane.
A different experiment replaces those components with their training mean.
This can remove competing information, including alternate ways of identifying
the original day. It tests the plane under a changed background, and may also
damage unrelated behavior. Include **mean ablation alone** as a control.

For our affine probe, apply the coordinate edit to a receiver equal to the
training mean. Then the result is $h'=\mu+(y-b)W^+B^\top$. The orthogonal
complement is now the mean's complement, not the original prompt's.

The [paper authors' implementation](https://github.com/JoshEngels/MultiDimensionalFeatures/blob/ff8c7eee8f13d78805f590ced6f3fc2227dd1daa/intervention/circle_finding_utils.py)
uses a related raw-coordinate construction. Write the QR decomposition of the
probe weights as $W=qr$, and let $Q=Bq$. Its intervention is

$$h'=\mu-\mu QQ^\top+y r^{-1}Q^\top.$$

This sets raw plane coordinates; our earlier probe was defined relative to the
training mean and an intercept. These formulas are different when that mean
has a component in the plane. We'll keep both definitions visible and measure
their actual behavior, alongside the pure edit and full-donor replacement.
No-op and mean-only controls help diagnose what each formula changes.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 9 — Implement both mean-ablation conventions

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement the affine-centered coordinate clamp and the literal author QR formula. The first can reuse your minimum-norm edit with a receiver equal to the training mean; the second
uses the raw-coordinate equation above.

<details><summary>Help — keep the coordinate convention explicit</summary>

Keep row-vector order straight: `target @ inverse(r) @ Q.T`. Do not subtract a residual-width mean from a two-dimensional target. Inspect the units of every term.

</details>

<details><summary>Expected output</summary>

The independent four-dimensional example gives `[12, 23, 30, 40]` for the affine-centered convention and `[2.5, 7/3, 30, 40]` for the raw convention. Each satisfies its own
constraint. Both reset the complement to its mean.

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
### Exercise 10 — Capture the model at named residual boundaries

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Register temporary pre-hooks at the supplied boundaries, gather the selected semantic token and return the actual logits and a detached **CPU float32** tensor `[batch, boundaries, width]`.
Mistral's activations are BF16. The CPU SVD we'll use next needs the conversion. Capture the input to final normalization, since the output is a different representation.

<details><summary>Help — keep the coordinate convention explicit</summary>

Build one hook closure per boundary index, or every hook may write to the same key. Remove every handle in `finally`, even if position validation fails halfway through the model.

</details>

<details><summary>Expected output</summary>

Captured vectors equal the selected baseline vectors, model logits remain unchanged, and no hook survives either success or a bad padding position.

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

Minimum-norm coordinate edits, donor subspace replacement and both mean-ablation conventions answer different causal questions. Native hooks must respect semantic positions and
always be removed.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Calendar geometry in Mistral
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Start by reading the model's actual answers

Our real task is modular arithmetic in ordinary language: `Two days from Monday is` should predict Wednesday. We use the public Mistral-7B-v0.1 checkpoint from the circular-feature paper (Engels et al.), in bfloat16 on the GPU.

There are three kinds of prompt, and keeping them apart is most of the discipline in this part:

- **Training** prompts fit the PCA and the probes. They all use one wording: "Let's do some days of the week math. Two days from Monday is".
- **Development** prompts use the training wording with longer durations. The helper supplies development choices in `utils.LAYERS` (16 for weekdays, 10 for months).
  We'll compare them to the earliest maximisers in this run. The final comparison keeps the supplied layers even if the sweep now peaks elsewhere.
- **Final** prompts are three new wordings ("Consider the weekdays. ...", "Let us work out the day. ... after ...", "Calendar arithmetic: ..."), 579 prompts in all. We only ever *report* on these. If we chose the layer on the final prompts, the best of 33 layers would look good by construction.

There are two accuracy questions to keep apart. Which calendar word has the highest logit? And which token wins over the **whole vocabulary**? If the model prefers `the` over every weekday, a correct calendar-only answer must not hide that failure. We record both.

The prompt also decides where the starting word's token sits. We find it with the tokenizer's character offsets, not a hard-coded index: a different duration, wording or amount of padding moves it.

<details><summary>Why can the full-vocabulary accuracy be slightly higher than the calendar-only one?</summary>

Imagine logits `[3, 3, 1]` and calendar token IDs `[1, 0]`. The full argmax picks token 0, the first maximum in vocabulary order. Restricting to calendar order picks token 1.
A unique full-vocabulary winner in the calendar must also win the restricted comparison. For a discrepancy like this, inspect tied rows before attributing it to a particular precision.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 11 — Align the word and score both vocabularies

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement whole-word span alignment and paired logit scoring. Check that each
semantic span overlaps exactly one non-padding token and that the token covers
the entire word. Raise `ValueError` mentioning “exactly one” or “whole semantic” for these failures. Return one position per row.

For `score_calendar_logits`, return one value per row under each key. We use `desired_restricted_correct` and `desired_full_correct` (booleans) and `desired_minus_original_logit` (a difference in raw logits).
Keep the winners as vocabulary IDs under `restricted_token_ids` and `top_token_ids` and include `original_restricted_correct` and `original_full_correct` for the original answer.
Raise `ValueError` mentioning “Every model row” if either answer vector doesn't have one ID per row.

<details><summary>Help — don't lose the original vocabulary</summary>

For scoring, find the full argmax before restricting logits to calendar tokens.
Index the original and requested-answer logits using one token ID per row.
For token spans, a token overlaps a word when its left boundary is before the
word's end and its right boundary is after the word's beginning.

</details>

<details><summary>Expected output</summary>

Two differently padded prompts select positions `[2, 1]`. In the score test,
both rows are correct among calendar words, but only one wins over the full
vocabulary. Both requested-minus-original logit margins equal 1.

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
## Load the model and read every prompt once

The checkpoint takes about 13.6 GiB of GPU memory in bfloat16, and about 14.5 GB to download the first time (the revision is pinned, so every run reads the same weights).
We run every prompt once and keep the starting word's residual at **every** block input, plus the answer logits. Everything that follows reuses these tensors.

`learner` collects the functions you wrote, so the helpers in `utils.py` can call them. The code that loops over prompts is plumbing; the methods are yours.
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
Now read the unmodified model. The table scores each prompt exactly once with your `score_calendar_logits`, separating the best calendar word from the best token in the whole vocabulary.
A completion such as a newline isn't a correct weekday just because the right weekday has the largest *calendar-only* logit.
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
<details><summary>Help - how should I interpret this?</summary>

On the new wordings Mistral gets 63% of weekday sums right among calendar words (64% over the whole vocabulary) and 80% of month sums (79%).
It is much worse on the 28 development weekday prompts (39%), which use longer durations, than on the training prompts (95%).
The model can represent the weekday well and still get the arithmetic wrong, so we keep every prompt in every comparison: dropping the wrong ones after an edit would make the edit look more reliable than it is.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Scoring an edit

Every comparison in this part is the same experiment: take the starting word's residual from each of many prompts (the **receivers**), change it somehow, run the rest of the model, and count how often the answer is the one we asked for.
Different edits are different **intervention families**, and we need one scorer for all of them.

We pair every prompt with a **donor**: the same prompt with its starting word moved by two days or months, which really does have the "desired" answer. We say which edit to make as a function of the receivers and donors. A full-donor edit returns the donors; a coordinate edit ignores them.

Two things matter more than they look. Every prompt stays in the denominator, whether or not the unmodified model got it right (dropping the failures after the fact would make an edit look more reliable than it is).
And a desired calendar word that wins *among calendar words* can still lose to another token over the whole vocabulary, so we count both.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 12 — Implement `intervention_success`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `intervention_success(edit_fn, pairs, model)`.
It calls `edit_fn(pairs.receivers, pairs.donors)` to get the edited residuals, runs `model(edited)`, which returns the logits over the calendar words (shape `[n, classes]`) and the top token id over the whole vocabulary (shape `[n]`), and returns a dict with four entries:
`desired` (the share of rows whose calendar-only winner is `pairs.desired`), `desired_full` (the share whose top token is the desired word's token id, `pairs.calendar_ids[pairs.desired]`), `margin` (the mean of the desired logit minus the original-answer logit) and `n`.
Raise a `ValueError` mentioning the shape if the edit changes the residuals' shape.

<details><summary>Help — where should I start?</summary>

`pairs` has `receivers`, `donors` `[n, width]`, and `original`, `desired` `[n]` class indices. Index the logits with `logits[rows, pairs.desired]`. Don't filter rows: every one counts.

</details>

<details><summary>Expected output</summary>

The test uses a fake one-layer model whose residual coordinates are the calendar logits. A full-donor edit succeeds on every row, no edit on none, and a half edit on half. It also checks that a calendar-only win can hide a full-vocabulary failure.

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
## Does the geometry generalize to a new prompt?

We fit the PCA and the circular probe on **training** prompts and apply them, unchanged, to the new wordings. The left pictures are unsupervised PCA, coloured by weekday or month *after* fitting.
The right pictures are the supervised probe's predicted cosine and sine. A good right-hand picture measures *linear decodability*: it doesn't show that the model spontaneously organizes the calendar as a circle.

The middle column tests circular order on **training** class centroids in the first two PCs. Its band comes from 512 random class orders.
The cutoff is pointwise. Crossing it at a layer chosen after scanning all 33 boundaries would be exploratory.

The right column measures how often the edits give the shifted answer on **development** prompts. There's no permutation cutoff for these success rates.

**Make a prediction first:** which family will decode better on the new wordings, weekdays or months? And will the layer with the best R² also be the layer where editing works best?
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
<details><summary>Help - how should I interpret this?</summary>

At the layers we use, the probe's coordinate R² on the new wordings is 0.837 for weekdays and 0.972 for months, and the nearest-angle accuracy is the same.
When one calendar word is left out of the probe's training, the angle accuracy for that word falls to 0.483 and 0.824, so a split containing every identity is a much easier test.
The left-hand panel of the layer sweep shows that decoding stays high at every layer (the lowest R² over all layers is 0.77 for weekdays and 0.65 for months).
The circular-order test agrees for months at layer 10 (0.88 against a 95th percentile of 0.24 for random orders) but for weekdays at layer 16 the order score (about 0.56) sits only just above its null band (about 0.50).
In the right column, even full-donor success on development prompts falls to about zero after layer 19 or 20 while decoding stays high.
A decoder can still recover the weekday at a site where replacing that token's residual has little effect on the answer.
For months the paper's edit peaks at layer 10, the layer we use. For weekdays the development maximum is 11 of 28 at layer 11.
The fixed layer 16 gets 10 of 28. That's a one-prompt gap. Keep track of which layer the next table describes.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature result: can the coordinate change the answer?

For the main comparison we move the starting word by two calendar positions and ask for the answer that moves with it. Before the full comparison, try the two ends yourself on weekdays: edit **only the circle**, and copy the **whole residual** from the donor. Both use your `intervention_success`.

**Make a prediction first:** on weekdays, what share of prompts gives the requested answer when you set only the two circle coordinates, and what share when you copy the donor's whole residual? How far apart will they be?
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
<details><summary>Help - how should I interpret this?</summary>

The unmodified model gives the requested answer on 1.4% of prompts. Setting only the two circle coordinates gives it on 22.4%, and copying the donor's whole residual on 62.6% (63.9% over the whole vocabulary): the two ends are about 40 points apart.
The circle edit is worth sixteen times the baseline but about a third of what the donor gives. These two fitted coordinates don't reproduce the full donor's effect.
The full-vocabulary rate edges above the restricted rate here. Recall how the two argmax calls break ties.

</details>

Now the full comparison. `run_controls` applies every edit to both families and draws each random control 32 times. The conditions:

- **Original** is the unmodified model, the baseline for the requested answer.
- **Mean only** replaces the residual with the training mean: it removes the prompt's own information without inserting a coordinate.
- **Pure coordinate edit** preserves everything outside the fitted plane.
- **Centered plane + mean** and **Paper's plane + mean** set the coordinates and reset everything else to the mean (your Exercise 9 functions; the second is the paper's own method).
- **Five-PC donor** and **Full donor residual** copy the donor's five-dimensional PCA subspace, or its whole residual.
- The three random controls are a random rank-two donor plane, an equal-norm random edit, and a probe fitted after permuting the calendar order (consistently in training and in the edit).

**Make a prediction first:** which comes closer to the paper's weekday edit, the five-PC donor or the best of 32 permuted orders?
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
<details><summary>Help - how should I interpret this?</summary>

On weekdays the circle decodes with 0.84 accuracy, but the pure coordinate edit gives the requested answer on 22%, only twice what mean-only gives (12%) and a third of the full donor (63%).
Resetting everything outside the plane to the mean raises it to 45% (centered) and 47% (the paper's plane plus mean), and a five-PC donor gives 42%.
The random controls stay near the baseline: a random rank-two donor plane (1.3%, at most 1.4%) and an equal-norm random edit (2.1%, at most 3.4%).
The permuted-order control is the sobering one: a probe fitted after shuffling the calendar order, with the same mean ablation, gives 30% on average and up to 45% for the best of 32 draws, close to the paper's 47%.
So on weekdays the paper's edit beats the average permutation by 17 percentage points, but the best of 32 by only two.
Both conditions reset the complement and insert coordinates. How often would we get the requested answer if we reset only the complement and kept the original coordinates?
On months the circle decodes with 0.97 accuracy, and the pure edit gives the requested answer on only 6%, below mean-only's 9%.
The paper's plane plus mean gives 52%, the full donor 79%, and the permuted order 19% on average (at most 29%). Months show a clearer effect of the true calendar order, but still a gap of about 27 points to the full donor.

</details>

The numbers hide how the answers fail. Here are the first three new prompts of each family under five conditions, including the wrong ones.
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
<details><summary>Help - how should I interpret this?</summary>

On the first weekday prompt the requested answer is Thursday, but both circle edits produce Friday, which is also what mean-only produces; only the full donor gives Thursday.
On the third, every condition including the full donor says Friday instead of Saturday.
On months the pure edit leaves the original answer in place (February, March, April), the paper's plane plus mean gives a neighbouring month (March for April, April for May, May for June), and the full donor is right in all three.
Mean-only gives an unrelated month (July, August, September). A change in the answer isn't automatically the requested change.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

We read the unmodified model, found a circle that decodes the calendar on new wordings, and edited it.
Decoding the coordinate and changing the answer with it are different claims: the pure edit moves the answer rarely, mean ablation does much of the work, and a full donor does the most.
Every number came from prompts we kept whether or not the model got them right.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Does a nonlinear view preserve structure?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Parts 1 to 4 used PCA, which keeps the directions of largest variance. **t-SNE** and **UMAP** draw a 2-D picture in a different way: they try to keep each point's *neighbours* close, and nothing else.

## What t-SNE keeps, and what it throws away

t-SNE gives every point its own length scale, chosen so that each point has about `perplexity` effective neighbours. So a loose cluster and a tight one are drawn the same size, and the gap between two clusters says little about how far apart they are.
It also has no `transform`: scikit-learn's version can't place a new point without refitting everything, so any score computed on "held-out" points that were part of the fit is *transductive*. UMAP can transform new points. The trap in both:
**islands appear in noise**.

Here are three clusters in 50 dimensions. A and C are loose, B is ten times tighter, and C sits four times further from B than A does. Next to them is what t-SNE draws.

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

The three blobs come out nearly the same size: the ratio of A's radius to B's is 1.05, against 9.96 in the data. The gaps shrink too: gap(B, C) over gap(A, B) is 2.29, against 4.02. t-SNE hasn't failed. It keeps who is next to whom and throws away sizes and, in part, gaps.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now make t-SNE lie. If the picture is all you have, a plot of **pure noise** can look organised, and can even score well.
The defence is a score that doesn't depend on how the picture looks: your `neighborhood_scores` from Part 2 ask how many of each point's true neighbours the picture kept (continuity) and invented (trustworthiness).

**Make a prediction first:** 300 points of 50-dimensional Gaussian noise have no clusters at all. t-SNE at perplexity 5, 30 and 100 will draw a picture of them. What will the trustworthiness (`k = 5`) be: near 1, near 0.5 (a random picture), or in between? And PCA's?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 13 — Implement `make_tsne_lie`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `make_tsne_lie(noise, perplexities, seed)`. It returns a dict with the key `"pca"` and one key per perplexity.
Each value is a dict with `embedding` (the 2-D picture, shape `[n, 2]`), `trust` and `continuity` (your `neighborhood_scores(noise, picture, 5)`). The `"pca"` picture is your `fit_pca` with two components applied to the noise.
For each perplexity, the picture is `TSNE(n_components=2, perplexity=..., init="pca", random_state=seed)` on `noise.numpy()`, converted back to a float32 tensor.

<details><summary>Help — where should I start?</summary>

`fit_pca` returns the mean and a basis `[d, k]`: the picture is `(noise - mean) @ basis`. Pass `high` first and `low` second to `neighborhood_scores`; trustworthiness is the score for neighbours the picture *invented*. A common bug is swapping them.

</details>

<details><summary>Expected output</summary>

The test checks every score against scikit-learn's trustworthiness, the PCA picture against an SVD, that the same seed gives the same picture, and that noise is far from a perfect score.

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
Now the figure. The top row is the noise as PCA and as t-SNE draw it. Below it are the scores, with two controls on the same axes: the three clusters from above, which *do* have neighbourhood structure, and a **random picture** (points scattered at random), which has none.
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
Why can noise get a high score with no planted clusters?

<details><summary>Answer</summary>

At these perplexities the pictures of noise are roundish discs with no obvious clusters, and PCA's picture is a Gaussian blob, so the pictures don't give the game away. The scores do.
Trustworthiness is 0.61 for PCA and 0.76, 0.80 and 0.67 for t-SNE at perplexities 5, 30 and 100, well above the random picture's 0.50: t-SNE finds some neighbourhood structure even in noise, because a finite sample always has nearest neighbours and t-SNE is built to keep them.
The noise score of 0.80 at perplexity 30 falls **0.05 below** PCA's 0.85 on three clusters. But that comparison changes two things.
Hold the method fixed at t-SNE with perplexity 30 and you get about 0.80 on noise against 0.93 on the clusters.
A high score alone doesn't establish clusters. That's why we'll repeat each calendar fit on independent noise.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Read the sweep, then run it

You can now read these pictures.
The sweep below calls your classifier, trustworthiness, continuity and Procrustes alignment on the calendar activations of Part 4, for **UMAP** (fit on training points, transform the new ones) and **t-SNE** (fit on everything, so transductive), at three settings and five seeds each.
Every fit is repeated on **independent noise** with the same norms, and every classifier is repeated with **shuffled training labels**.
For seed comparisons, the orthogonal alignment is fitted on training points and applied to the new ones: it removes rotations and reflections, not scale or nonlinear distortion.

That is 120 fits, and none of the scores is a universal measure of a good picture.

**Make a prediction first:** which of UMAP and t-SNE will identify new weekdays better, which family will be easier, and where will the noise and shuffled-label controls land?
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
<details><summary>Help - how should I interpret this?</summary>

UMAP's weekday identity accuracy on new prompts averages 0.49 and varies from about 0.33 to 0.75 across settings and seeds, while t-SNE's is 0.99.
That isn't a better picture: t-SNE saw the new, unlabelled points while it was fitted, so its accuracy answers a different question than UMAP's. Months are easy for both (0.99 to 1.00).
Averaging over seeds and settings, identity scores on independent noise (0.08 to 0.15) and with shuffled training labels sit near chance (1/7 for weekdays and 1/12 for months).
Individual runs can stray far from this. Look at the spread of the shuffled weekday scores.
On noise the mean trustworthiness is around 0.50 and mean continuity ranges from 0.36 to 0.54. On real data trustworthiness is higher for months (0.90 UMAP, 0.99 t-SNE) than for weekdays (0.78 and 0.96).
The largest aligned error, 1.84 standard deviations, belongs to UMAP on independent month noise. On real activations the largest error is about 1.3.

</details>

## Try it yourself - change the picture without changing the data

Change `projection_seed` from 0 to 4 and `projection_setting` from 0 to 2. The cell redraws coordinates saved by the sweep, so it doesn't fit another model. Compare the real and independent-noise views side by side. Do the most attractive islands give the best identity accuracy?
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

Choose two settings whose pictures look different but whose neighbour scores are similar. Which pairs of points changed their apparent distance? Then explain why a global distance reading isn't warranted by a neighbourhood objective.

</details>

## Summary of 5️⃣

t-SNE and UMAP keep neighbours, not sizes or gaps, and they draw islands in noise. Judge a picture by neighbourhood scores against noise and shuffled-label controls, across seeds and settings, and remember that t-SNE is transductive.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 6️⃣ Turn the calendar continuously
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Our training targets lie on the unit circle. What happens between the weekday angles, at radius zero, or outside the training radius?
We take the first new prompt of each family and sweep the requested angle and radius for the pure edit, the paper's plane plus mean, and an equal-norm random direction (fixed across the grid; its magnitude tracks the actual edit).

The colour is the winning *calendar* word, even when another token wins the whole vocabulary: the top token of the original and mean-only runs is printed above each panel.
At radius zero every requested angle is the same coordinate, so each zero-radius row should be constant. At radius one, a clean calendar computation would advance the input by the prompt's offset. We don't assume this holds at radius two.

**Make a prediction first:** for the pure edit and for the paper's plane plus mean, which angles and radii give a clean, correct answer, and where does the picture break?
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
<details><summary>Help - how should I interpret this?</summary>

The random direction never changes the answer: its panels are one colour, the original answer. At radius 0 each row is constant, as it must be, because every angle asks for the same coordinate.
The first sampled radius where the pure edit changes a winner is 0.5. We sampled 0.25 just before it, so we can't locate the threshold more precisely from this grid.
For the paper's plane plus mean, neighbouring angles often give the same word and some words never win. At radius 2, check which words win against the requested answers before concluding that a larger edit helps.
A fitted phase and the model's answer are different things.

</details>

## Try it yourself - inspect one real intervention

Choose a family, a starting class and an offset below, then a requested shift and radius. The cell runs the model afresh with your intervention functions and shows the actual winning token as well as the probabilities **renormalized over calendar words**.
A high bar doesn't mean a high full-vocabulary probability.

First predict the desired calendar answer. Try an example where the original model is wrong: changing its representation needn't repair its arithmetic. If you change the word or the template, the source span moves too, and your alignment will check the position.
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

The continuous sweep and the single-prompt play show the gap between a fitted phase and the model's actual answer. Compare every edit with its controls before you interpret the coordinate.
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
You've found a circle, edited it, and looked at what t-SNE does to noise. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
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

**The baseline.** Every question changes one call from this lesson.
In your runs: the toy edit to 100° made the exact model answer class 2 (Wednesday), the chronological ring has distance agreement 1, t-SNE of 50-dimensional noise at perplexities 5, 30 and 100 has a trustworthiness of 0.67 to 0.80 (PCA's:
0.61, a random picture's: 0.50), and on Mistral, shifting the weekday start by two gives the requested answer on 22% of prompts with the pure edit, 47% with the paper's plane plus mean and 63% with the full donor (months, plane plus mean: 52%).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A different angle &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 3's Try it, you edited the exact toy model's calendar plane to an angle of 100° at radius 1 and read which weekday it answered.

**This question changes.** The angle.

```diff
- PLAY_ANGLE_DEGREES = 100
+ PLAY_ANGLE_DEGREES = 155
```

**Which class (0 = Monday, ..., 6 = Sunday) does the exact model answer?**

| a | b | c | d | e |
|---|---|---|---|---|
| 0 to 2 (Mon–Wed) | 3 (Thu) | 4 (Fri) | 5 (Sat) | 6 (Sun) |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Another calendar order &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 1, the planted weekday ring had a `cyclic_distance_agreement` of 1: its pairwise distances match the chronological circle's.

**This question changes.** The order of the classes: we list them by every other day (Monday, Wednesday, Friday, Sunday, Tuesday, Thursday, Saturday) and keep the same seven points.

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

**From the lesson.** In Part 5 you scored t-SNE pictures of 300 points of 50-dimensional noise at perplexities 5, 30 and 100.

**This question changes.** The perplexity: 2, below anything you ran.

```diff
- lie = make_tsne_lie(noise, (5, 30, 100))
+ draw = t.randn(300, 50, generator=t.Generator().manual_seed(seed))
+ lie = make_tsne_lie(draw, (2,), seed=seed)
```

**What is the trustworthiness (`k = 5`) of the perplexity-2 picture?** Use seeds 3 through 7, matching the noise and t-SNE seeds in each run. Predict the median across those five runs.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.50 | 0.50 to 0.60 | 0.60 to 0.70 | 0.70 to 0.80 | 0.80 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A bigger shift on weekdays &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At layer input 16, you shifted the starting weekday by two. How often did the requested day win among the seven weekdays?

| Edit | Share of the 147 prompts |
|---|---:|
| **A** Pure coordinate edit | 22.4% |
| **B** The paper's plane plus mean | 46.9% |
| **C** Full donor residual | 62.6% |

B led A by 24.5 percentage points.

**This question changes.** Shift the starting weekday by three days.

```diff
- pairs = utils.make_pairs(entry, layer, shift=2)
+ pairs = utils.make_pairs(entry, layer, shift=3)
```

**How many percentage points does A gain on B when you change the shift?** Subtract B's new lead over A from its old lead.
For example, if the lead grows from 24.5 to 30.5 points, A gains −6 points.

| a | b | c | d | e |
|---|---|---|---|---|
| below −15 | −15 to −5 | −5 to 5 | 5 to 15 | 15 or more |

In your reason, also predict the order of A, B and C at the new shift, from lowest to highest. Use `=` for a gap of at most 3 percentage points.
Only the interval counts towards your score.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Opposite sides of the year &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** In Part 4 the paper's plane plus mean, at layer input 10 on months, gave the requested answer on 52% of prompts for a shift of two months.

**This question changes.** The shift: six months, the opposite point of the circle.

```diff
- pairs = utils.make_pairs(entry, layer, shift=2)
+ pairs = utils.make_pairs(entry, layer, shift=6)
```

**On what share of prompts does the paper's plane plus mean give the requested month the highest logit among the twelve month names?** Break ties in calendar order, as in Part 4.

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

The exact model's answer logits at 155° are **-0.91, -0.23, 0.61, 1.00, 0.63, -0.21 and -0.90** for classes 0 to 6, so it answers class 3 (Thursday).

**Answer: b.**

**The mental model.** The exact model reads the calendar plane by comparing the edited coordinates with each class's point on the circle, so the logit of class k is the cosine of the angle between them.
Class 3 sits at 3 x 360° / 7 = 154.3°, within a degree of 155°, so it wins by a wide margin. This is the Part 3 result for 100° (class 2, at 102.9°) at a new angle.

If you chose a, the old answer, Wednesday, is already a full step behind the new angle. If you chose c, d or e, check where you started counting. Monday is at 0° and Friday is at 205.7°.
</details>

<details>
<summary>Reveal - Q2: another calendar order</summary>

The new distance agreement is **-0.50**, for both of the orders we tried (every other day and every third day).

**Answer: b.**

**The mental model.** Listing the classes by every other day swaps which pairs are neighbours: pairs that were one step apart on the calendar are now two steps apart on the circle, those two apart are now three apart, and those three apart are now one.
The three groups of seven distances keep their sizes but change places, and the correlation of the chord lengths 0.87, 1.56, 1.95 with the same lengths in the order 1.56, 1.95, 0.87 is -0.5.
The seven points are the same and a classifier still tells them apart, which is the Part 1 point: identity isn't order.

If you chose a, try reversing the calendar around the ring. Every pairwise distance stays the same, so even a complete reversal would score +1. If you chose c, you expected the distances to be uncorrelated. The new order systematically puts neighbours far apart. If you chose d or e, you expected the circle to survive.
</details>

<details>
<summary>Reveal - Q3: a smaller perplexity</summary>

In the saved run, trustworthiness at perplexity 2 was **0.740, 0.746, 0.754, 0.749 and 0.757** over noise seeds 3 to 7 (median 0.749). In Part 5, at perplexities 5, 30 and 100, it was 0.757, 0.796 and 0.669.

**Answer: d.**

**The mental model.** Part 5's pictures of noise were not near the random picture's 0.50: t-SNE keeps some neighbours even when the data has no structure, so every setting we ran fell between 0.67 and 0.80.
The median at 2 is close to the Part 5 score at 5. The noise draws also changed, so rerun both settings on each of the same five draws before attributing a difference to perplexity. The five scores shown here span 0.017 and all fall in the same interval. Exact scores can change with the numerical libraries even when the seeds match. When you rerun it, compare the interval first, then the spread.

If you chose a, b or c, you expected a picture of noise to be near the random picture's 0.50 (or the PCA picture's 0.61), but t-SNE's objective makes it better than that.
If you chose e, you expected fewer or less severe intrusions into the five nearest neighbours. Trustworthiness penalizes a new neighbour according to its original rank. Replacing the fifth neighbour with the sixth costs much less than replacing it with the hundredth, even though both swaps change one neighbour.
</details>

<details>
<summary>Reveal - Q4: a bigger shift on weekdays</summary>

For a shift of three, the share of prompts giving the requested answer is **0.415 for the pure coordinate edit, 0.483 for the paper's plane plus mean and 0.646 for the full donor** (at a shift of two: 0.224, 0.469 and 0.626).

**Answer: e.** B's lead over A falls from 24.5 to 6.8 percentage points. A gains **17.7 points** on B.
The order stays **A < B < C**. The gaps are 6.8 and 16.3 points, both wider than the 3-point tolerance.

**The mental model.** In Part 4, A kept the rest of the original residual while B reset it to the training mean. A change in the requested
weekday could affect the two edits differently. Here A goes from 22.4% to 41.5% and B barely moves. We haven't isolated why A improves so much.
Copying the full donor still gives the highest success rate.

If you chose c because you expected the same ordering, compare the gaps. A nearly catches B without overtaking it.
If you chose a or b, you expected the larger shift to put A further behind.
</details>

<details>
<summary>Reveal - Q5: opposite sides of the year</summary>

At a shift of six months the paper's plane plus mean gives the requested answer on **0.519** of prompts (0.521 at a shift of two). For reference the same run gives the pure coordinate edit at 0.715 (0.062 at a shift of two) and the full donor at 0.801.

**Answer: c.**

**The mental model.** The paper's plane plus mean sets the circle coordinates and resets everything else to the training mean.
Part 4 measured a shift of two months. The edit succeeded on about half the prompts. At six months, the aggregate
barely changes. Does it still work on the same prompts? To tell, pair the outcomes by source prompt and count how
many switch from success to failure and how many switch back.

If you chose a or b, you expected the largest possible rotation to break the edit. If you chose d or e, you expected a bigger jump to be easier. Only the pure edit improved substantially between these two shifts.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q2 is the cheapest: it takes no model at all.

```python
calendar = circular_coordinates(t.arange(7, dtype=t.float32), 7)
for order in ([0, 2, 4, 6, 1, 3, 5], [0, 3, 6, 2, 5, 1, 4]):
    print(order, float(cyclic_distance_agreement(calendar[order])))
```

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reruns all the key runs and draws the figure below. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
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

One panel per question. **Q1:** the exact model's answer logits at 155°, highest for class 3. **Q2:** the distance agreement of the chronological ring (1) and of the two reorderings (-0.5 each).
**Q3:** trustworthiness of t-SNE on noise at perplexity 2 (the median over five draws, 0.749) next to the three perplexities from Part 5.
**Q4:** compare the first two blue bars (shift +2), then the first two orange bars (shift +3). The gap between the pure edit and the paper's plane plus mean shrinks by 17.7 percentage points. The full donor stays ahead of both.
**Q5:** the paper's plane plus mean on months at shifts of two and six: about 0.52 for both.

</details>

## What this quiz tested

- **Circle edits follow the coordinates** (Q1): the exact model answers the class nearest the requested angle.
- **Identity is not order** (Q2): the same points in a different order have a very different distance agreement.
- **A score on noise is not zero** (Q3): t-SNE keeps some neighbours of pure noise, so a neighbourhood score needs a noise control at the same settings.
- **The order can hide a change** (Q4). The full donor stays ahead of both circle edits, yet the pure edit closes most of its gap to the paper's plane plus mean.
- **Similar averages can hide different successes** (Q5). The plane plus mean edit has nearly the same success rate at two and six months.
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

The toy let us verify the algebra: recover a calendar plane, change its answer, and keep an independent variable fixed. The Mistral experiment then asked separate empirical questions, and each needed its own control.
A classifier can recognize calendar words without keeping their order. A supervised circular probe can decode coordinates that an edit can't use. A large answer change can partly be mean ablation, which also erases what the prompt said.
And a nonlinear picture of noise can look as good as a picture of a calendar.

## What this lesson doesn't show

- **New tasks, models or languages.** We tested new prompt wordings of two arithmetic tasks on one model. Every calendar class appears in training; the leave-one-class-out column is the stricter test of an unseen identity, and it is lower.
- **That the circle is the mechanism.** We edit one token at a fixed layer (16 for weekdays, 10 for months). Other positions, other features and multi-layer interactions can matter, and a full donor does better.
- **When does resetting the complement help?** At a shift of two, keeping the same centered target and resetting the complement raised successes from 33 to 66 of 147 weekday prompts and from 27 to 217 of 432 month prompts. At six months the pure edit beat the paper's edit, which also changes the coordinate convention. To isolate the reset, keep the target fixed.
- **How good the paper's own mechanism claim is.** We reproduce its edit on new wordings, not its whole argument.
- **That any one picture is right.** The nonlinear views are scored against noise and shuffled labels over 120 fits, not proven faithful to the activations.

## What changed when the average barely moved?

Try this after Q5. The paper's edit succeeded on 225 of 432 prompts at two months and 224 at six. What's the smallest number of prompts that could have changed success status? What's the largest? Make a prediction before looking at the overlap.

<details><summary>Check the bounds and the paired outcomes</summary>

If `b` prompts succeeded at both shifts, the number of switches is `225 + 224 − 2b`. The overlap can be as small as `225 + 224 − 432 = 17` or as large as 224. That leaves **1 to 415** switches.

An exploratory replay on these same final prompts at layer input 10 found **134** successes at both shifts. That gives 91 successes only at two, 90 only at six and 117 at neither. **181** prompts changed success status. The requested month itself changes between shifts. This table tells us whether the model hit each target, not which wrong word it produced.

For an optional GPU replay after the quiz, keep the same training probe and the same final row order. This reruns two edits. Return one Boolean per prompt before averaging.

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

One row in the six-month replay asked for May. April and May tied for the highest logit. Calendar order picked April. The full vocabulary picked May because its token ID (2246) precedes April's (3999). Which answer would you record under each metric?

</details>

Now isolate the effect of resetting the complement. On one copy of each receiver keep its fitted coordinates. On another set the shifted target. For each copy, either keep the complement or replace it with its training mean. In which shift would you expect the reset to help more?

<details><summary>Compare the four conditions</summary>

Use the probe fitted on training prompts. The receiver's original fitted coordinates are `(r - probe.mean) @ probe.basis @ probe.weights + probe.bias`. Pass those to `mean_ablate_coordinates` for the reset-only condition. Using `mean_only` from Part 4 would erase the coordinates too.

| Requested shift | Original | Reset only | Shift only | Shift and reset |
|---|---:|---:|---:|---:|
| Two months | 8 | 15 | 27 | 217 |
| Six months | 0 | 0 | 309 | 221 |

Each entry counts the requested month winning among twelve names on the same 432 prompts.
With the target set, resetting the complement gained 190 successes at two months and lost 88 at six.
Subtract the reset effect with the original coordinates and you get `(217 − 27) − (15 − 8) = 183` and `(221 − 309) − (0 − 0) = −88`.
Divide each by 432 to get the interaction in success rates, about +42.4 and −20.4 percentage points.

The last column uses the centered target. Q5 used the paper's raw coordinates. This follow-up reuses the prompts that suggested the question. Test your explanation on fresh wordings before generalizing it.

</details>

## Further investigations

1. Find a layer where coordinate decoding is strong and edits are weak. Explain how the information may already have moved to other positions.
2. Compare errors by offset and template, keeping the original denominators. Does the full donor fail on the same prompts as the circle?
3. Repeat the study with a class-disjoint split or a different model. Use development prompts for choices and keep the final prompts untouched.

## Reading

- [Engels et al., Not All Language Model Features Are One-Dimensionally Linear](https://arxiv.org/abs/2405.14860v3) and [the authors' implementation](https://github.com/JoshEngels/MultiDimensionalFeatures)
- [Gurnee and Tegmark, Language Models Represent Space and Time](https://arxiv.org/abs/2310.02207v3): a broader study of entity coordinates. This lesson doesn't reproduce its space and time experiments.
- [Make it SING](https://arxiv.org/abs/2603.14610v2): null-space semantics, and why judging them needs a VLM judge.
- [UMAP's new-data transformation](https://umap-learn.readthedocs.io/en/latest/transform.html) and [scikit-learn t-SNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html): UMAP transforms new points and scikit-learn's t-SNE can't, so the two answer different questions.
'''


