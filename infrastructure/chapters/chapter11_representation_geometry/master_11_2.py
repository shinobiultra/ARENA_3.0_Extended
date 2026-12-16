# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Find common coordinates", "icon": "1-circle-fill", "subtitle": "(25%)"},
    {"title": "Ask what alignment preserves", "icon": "2-circle-fill", "subtitle": "(30%)"},
    {"title": "Carry a real model's state to another layer", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [11.2] CCA, SVCCA, and Representation Alignment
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
GPT-2 completes "When Mary and John went to the store, John gave a book to" with " Mary". Swap the two names and it says " John". Can we make that change ourselves, by editing the model's state in the middle of the network, using only a map between layers that we learned from data?
That is this lesson's question. We learn a map from GPT-2's layer-6 state to its layer-10 state with CCA, carry the *difference* between the two name orders across the map, and add it at layer 10.
A rank-16 CCA map brings the model's output distribution most of the way to the one the true layer-10 donor gives: 0.35 nats of KL, against 0.61 for doing nothing.
The true donor, copied in at layer 10, makes the model say the other name on 60 of 96 prompts. How often do you think the CCA map does?
We study two things: **toy views** whose shared structure we planted ourselves, so every answer is known, and **GPT-2 small** on indirect-object prompts, the model and task of the original ARENA transformer chapter.
The toys let us debug the method and see how it fools us. They don't tell us what GPT-2 does.
In this section you will:

- whiten two views and find their canonical correlations, and see how SVCCA's variance cut can throw away the feature that matters;
- fit Procrustes, ridge and CCA maps and see what each preserves;
- carry GPT-2's layer-6 state to layer 10 with each map, and ask whether the model then names the other person;
- compare against the unchanged run, same-norm random edits and a shuffled-pair fit (the signature figure).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.4.1] Indirect Object Identification, [11.1] PCA, SVD and Geometry Controls.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Covariance, whitening and CKA are new to some readers: the [0.7 Foundations Toolkit](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds them in Part 2 (covariance, whitening, PCA, effective rank), and the lesson links there where it first needs each.
Parts 1 and 2 are the core of this lesson; Part 3, which runs on GPT-2, is optional and says so in its first line.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Find common coordinates

You'll whiten two views of the same examples, find the directions along which they agree, and see why a perfect score on training rows can mean nothing.

> ##### Learning Objectives
>
> - Implement whitening and CCA, and understand that CCA is a singular-value decomposition of the whitened cross-covariance
> - Understand why fitted directions must stay fixed on new examples
> - Compare a paired fit with a shuffled-pair fit and with independent views

### 2️⃣ Ask what alignment preserves

You'll compare CCA with a rotation-only fit, turn a CCA fit into a rule for carrying a difference from one view to the other, and watch a variance cut discard the one feature a task uses.

> ##### Learning Objectives
>
> - Compare affine-invariant CCA with orthogonal Procrustes
> - Implement a rank-limited canonical regression map and a ridge baseline
> - Implement the KL divergence between full output distributions
> - Predict when a variance cutoff removes the direction that matters

### 3️⃣ Carry a real model's state to another layer

An optional part. You'll write the hook that puts a transported difference into GPT-2's layer-10 input, run it for every map and control, and ask whether the model then says the other name.

> ##### Learning Objectives
>
> - Implement a forward hook that edits one position, and the rate at which the whole-vocabulary winner is the requested name
> - Compare coordinate agreement, reproduction of a donor's output distribution and the name the model says
> - Compare every map with the unchanged run, same-norm random edits and a shuffled-pair fit

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened.

> ##### Learning Objectives
>
> - Predict what a change in sample size, layer pair, rank, variance cutoff or name exposure does to a CCA result
> - Name the lesson result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Align GPT-2 and Pythia-160m without being told which sentence is which, then read what this lesson doesn't show.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

This lesson runs on a CPU: A full run, quiz and Bonus included, took 2 minutes 35 seconds on a 24-core CPU, with no GPU used. The toys take seconds; Part 3 runs GPT-2 small (about 0.5 GB of weights) on four CPU threads and the Bonus adds Pythia-160m (about 0.3 GB).
The first run downloads both checkpoints, and the revisions are pinned, so every run reads the same weights. Treat the difficulty ratings and time estimates as relative: try each exercise yourself, use the hints when stuck, and read the solution when you would learn more by moving on.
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
import torch as t
from IPython import get_ipython
from scipy.optimize import linear_sum_assignment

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
from chapter11_representation_geometry.exercises.part2_cca_svcca_alignment import (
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
# 1️⃣ Find common coordinates
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Whitening gives each retained direction one unit of variance

Two views of the same examples (two layers of one model, say) can differ in scale and in axes for reasons that have nothing to do with what they know.
Whitening is the first step in comparing them fairly: rotate to the directions of spread, then divide each direction by its own standard deviation, so every retained direction ends up with variance 1.
A toy to hold on to: a feature with variance 100 and one with variance 1 become two features with variance 1, and their correlation is untouched.
The trap is the other end: a direction with almost no variance gets stretched just as much, so whitening can blow up noise, which is why we keep only the numerical rank.

Go deeper: [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds covariance and whitening step by step. (19.1 builds CKA, the kernel cousin of what you do here.)

Let $X\in\mathbb R^{n\times d_x}$ contain one representation per example.
Subtract the **training** mean and write $X_c=U S V^\top$. On the nonzero
singular directions, define

$$W_X=V S^{-1}\sqrt{n-1},\qquad Q_X=X_cW_X.$$

Then $Q_X^\top Q_X/(n-1)=I$. Whitening removes differences in variance scale;
it does not add information. If one feature duplicates another, keep only the
numerical rank. A constant view has no identifiable coordinate to align.

SVCCA adds a variance cutoff before CCA. To retain a fraction $v$ of variation,
keep the smallest $r$ such that $\sum_{i\le r}S_i^2/\sum_jS_j^2\ge v$.
That criterion knows nothing about which feature matters to the model's output.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - whiten a training representation

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Return the training mean `[d]`, the retained PCA basis `[d, r]`, the whitening map `[d, r]`, the variance fractions of every nonzero direction, and the retained and numerical ranks, in the dictionary the stub shows.
Apply the optional variance cutoff first, then the optional rank cap.

<details><summary>Hint - the rank cutoff</summary>

A singular value counts as nonzero only above `max(x.shape) * eps * largest_singular_value`: the threshold has to scale with the data, or a duplicated feature leaves a tiny, noisy direction that whitening then stretches to variance 1.
The right singular vectors are the rows of `Vh`. Divide the retained columns by their singular values, then multiply by `sqrt(n - 1)`. Never divide by a discarded singular value.

</details>

<details><summary>Expected behaviour</summary>

The whitened training covariance is the identity. A duplicated direction is removed. A 99% cutoff drops the deliberately tiny third direction of the test's example.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def svd_whitener(x: t.Tensor, variance_fraction: float = 1.0, max_rank: int | None = None) -> dict:
#     """Training-only centred coordinates with identity covariance on the retained rank."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def svd_whitener(x: t.Tensor, variance_fraction: float = 1.0, max_rank: int | None = None) -> dict:
    """Training-only centred coordinates with identity covariance on the retained rank."""
    if x.ndim != 2 or len(x) < 3 or not x.is_floating_point() or not t.isfinite(x).all():
        raise ValueError("Use a finite floating [examples, features] matrix with at least three rows.")
    if not 0 < variance_fraction <= 1 or (max_rank is not None and max_rank < 1):
        raise ValueError("Keep a positive fraction of variance and a positive maximum rank.")
    mean = x.mean(0)
    centered = x - mean
    _, singular, vh = t.linalg.svd(centered, full_matrices=False)
    tolerance = max(x.shape) * t.finfo(x.dtype).eps * singular[0]
    rank = int((singular > tolerance).sum())
    if rank == 0:
        raise ValueError("A constant representation has no identifiable canonical coordinate.")
    fractions = singular[:rank].square() / singular[:rank].square().sum()
    retained = min(
        rank,
        int(t.searchsorted(fractions.cumsum(0), t.tensor(variance_fraction, device=x.device, dtype=x.dtype)).item()) + 1,
    )
    if max_rank is not None:
        retained = min(retained, max_rank)
    basis = vh[:retained].T
    whitening = basis * ((len(x) - 1) ** 0.5 / singular[:retained])
    return {
        "mean": mean,
        "basis": basis,
        "whitening": whitening,
        "variance_fractions": fractions,
        "retained_rank": retained,
        "numerical_rank": rank,
    }
# END SOLUTION
# HIDE
if MAIN:
    tests.test_whitening_covariance_rank_and_training_only_fit(svd_whitener)
    tests.test_svcca_variance_cutoff_can_remove_a_low_variance_feature(svd_whitener)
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
## CCA: maximize paired correlation after whitening

Canonical correlation analysis asks a plain question of two views of the same examples: which combination of view X's features and which combination of view Y's features move together most?
Then, among the combinations that are uncorrelated with the first pair, which pair moves together most? And so on. The answers are the **canonical directions**, and how well each pair agrees is its **canonical correlation**.

Whiten both views using the same **paired example rows**. Their cross-covariance
is $C=Q_X^\top Q_Y/(n-1)$. Take $C=L\,\mathrm{diag}(\rho)\,R^\top$.
The canonical maps are $A=W_XL$ and $B=W_YR$.

The training canonical coordinates $Z_X=X_cA$ and $Z_Y=Y_cB$ each have identity
covariance, and their cross-covariance is diagonal with entries $\rho_i$.
These are the canonical correlations. Each direction pair has a joint sign
ambiguity; tied correlations also allow rotations within a tied subspace.

The maps are learned from paired training rows. On new rows, apply those same
maps and compute **signed** correlations. Refitting directions or taking absolute
values on the test set could hide a failed transfer.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - fit and evaluate canonical coordinates

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 30 minutes on this exercise.
> ```

Implement three functions. `fit_cca` whitens both views with your `svd_whitener` and aligns them; `variance_fraction=1` uses every numerical-rank direction, and a smaller fraction gives the SVCCA preprocessing step. `max_rank` is an optional training-only cap.
Return the two maps `[d_x, k]` and `[d_y, k]`, the correlations `[k]`, and the target loadings `Z_y.T @ Y_centered / (n - 1)` with shape `[k, d_y]`, which the transport rule later needs.
`paired_column_correlations` is the signed Pearson correlation of matching columns; a constant column gives NaN, not a misleading success score.
`heldout_correlations` applies a fitted CCA to new rows without refitting anything.

<details><summary>Hint - which matrix gets the SVD</summary>

Not the raw cross-covariance of `x` and `y`: whiten both views first, then take the ordinary SVD of `Q_x.T @ Q_y / (n - 1)`. The singular values are the correlations, and the canonical maps are the whitening maps times the left and right singular vectors.
Held-out evaluation subtracts the *fitted training* means; its Pearson statistic may centre the resulting coordinates over the evaluation rows, but it never finds a new direction.

</details>

<details><summary>Expected behaviour</summary>

The known correlations are exactly 0.95, 0.60 and 0.10, even after invertible mixing and translations. Reversing the held-out target reverses their signs.
Independent wide training views can still score 1.0: keep reading before treating that last result as a successful alignment.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_cca(
#     x: t.Tensor,
#     y: t.Tensor,
#     components: int | None = None,
#     variance_fraction: float = 1.0,
#     max_rank: int | None = None,
# ) -> dict:
#     """Whiten each training view, then align by SVD of the cross-covariance."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_cca(
    x: t.Tensor,
    y: t.Tensor,
    components: int | None = None,
    variance_fraction: float = 1.0,
    max_rank: int | None = None,
) -> dict:
    """Whiten each training view, then align by SVD of the cross-covariance."""
    if len(x) != len(y) or x.dtype != y.dtype or x.device != y.device:
        raise ValueError("CCA needs paired rows with matching dtype and device.")
    left = svd_whitener(x, variance_fraction, max_rank)
    right = svd_whitener(y, variance_fraction, max_rank)
    qx = (x - left["mean"]) @ left["whitening"]
    qy = (y - right["mean"]) @ right["whitening"]
    u, correlations, vh = t.linalg.svd(qx.T @ qy / (len(x) - 1), full_matrices=False)
    available = len(correlations)
    count = available if components is None else components
    if not 1 <= count <= available:
        raise ValueError("Canonical component count must fit both retained ranks.")
    x_map = left["whitening"] @ u[:, :count]
    y_map = right["whitening"] @ vh[:count].T
    canonical_y = (y - right["mean"]) @ y_map
    # Unit-variance canonical targets have this least-squares loading back to Y.
    y_loading = canonical_y.T @ (y - right["mean"]) / (len(x) - 1)
    return {
        "left": left,
        "right": right,
        "x_map": x_map,
        "y_map": y_map,
        "correlations": correlations[:count],
        "y_loading": y_loading,
        "train_rows": len(x),
    }
# END SOLUTION


# EXERCISE
# def paired_column_correlations(x: t.Tensor, y: t.Tensor) -> t.Tensor:
#     """Signed Pearson correlation of each pair of matching columns; NaN for a constant column."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def paired_column_correlations(x: t.Tensor, y: t.Tensor) -> t.Tensor:
    """Signed Pearson correlation of each pair of matching columns; NaN for a constant column."""
    if x.ndim != 2 or x.shape != y.shape or len(x) < 3:
        raise ValueError("Use equally sized paired coordinate matrices.")
    xc = x - x.mean(0)
    yc = y - y.mean(0)
    denominator = xc.square().sum(0).sqrt() * yc.square().sum(0).sqrt()
    return t.where(denominator > 0, (xc * yc).sum(0) / denominator, t.full_like(denominator, t.nan))
# END SOLUTION


# EXERCISE
# def heldout_correlations(x: t.Tensor, y: t.Tensor, fit: dict) -> t.Tensor:
#     """Apply both fitted maps to new rows and return the signed correlation of each canonical pair."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def heldout_correlations(x: t.Tensor, y: t.Tensor, fit: dict) -> t.Tensor:
    """Apply both fitted maps to new rows and return the signed correlation of each canonical pair."""
    return paired_column_correlations((x - fit["left"]["mean"]) @ fit["x_map"], (y - fit["right"]["mean"]) @ fit["y_map"])
# END SOLUTION
# HIDE
if MAIN:
    tests.test_canonical_correlations_match_known_oracle_under_affine_maps(fit_cca, heldout_correlations)
    tests.test_heldout_direction_is_fixed_and_negative_correlation_is_visible(fit_cca, heldout_correlations, paired_column_correlations)
    tests.test_independent_high_width_views_overfit_training_and_fail_heldout(fit_cca, heldout_correlations)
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
## A visible counterexample: identical score, different evidence

The two synthetic systems below share three latent variables through noisy,
invertibly mixed observations. Their training correlations are known. The
row-permutation control preserves each view's marginal distribution but destroys
the pairing, and the independent-view control removes the shared source altogether. New examples are generated independently from the same mechanism.
We plot the three spectra on training rows and on 1000 new rows, with the known population correlations on the same axes.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    generator = t.Generator().manual_seed(811)
    rho = t.tensor([0.95, 0.60, 0.10], dtype=t.float64)
    a = t.tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]], dtype=t.float64)
    b = t.tensor([[1.0, 0.0, 2.0], [1.0, 2.0, 0.0], [0.0, 1.0, 3.0]], dtype=t.float64)

    def paired_sample(rows):
        shared = t.randn(rows, 3, generator=generator, dtype=t.float64)
        noise = t.randn(rows, 3, generator=generator, dtype=t.float64)
        return shared @ a + 7, (shared * rho + noise * t.sqrt(1 - rho.square())) @ b - 13

    train_x, train_y = paired_sample(500)
    new_x, new_y = paired_sample(1000)
    paired_fit = fit_cca(train_x, train_y)
    permutation = t.randperm(len(train_y), generator=generator)
    shuffled_fit = fit_cca(train_x, train_y[permutation])
    independent_train_y = t.randn(len(train_x), 3, generator=generator, dtype=t.float64) @ b - 13
    independent_new_y = t.randn(len(new_x), 3, generator=generator, dtype=t.float64) @ b - 13
    independent_fit = fit_cca(train_x, independent_train_y)
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for fit, new_view, label, color in [
        (paired_fit, new_y, "Paired examples", "#37688c"),
        (shuffled_fit, new_y, "Shuffled correspondence", "#b64e32"),
        (independent_fit, independent_new_y, "Independent views", "#438579"),
    ]:
        ax.plot(range(1, 4), fit["correlations"], "o--", color=color, alpha=0.6, label=label + ": train")
        ax.plot(range(1, 4), heldout_correlations(new_x, new_view, fit), "s-", color=color, label=label + ": new rows")
        print(f"{label:24} train {[round(float(c), 2) for c in fit['correlations']]}  new rows {[round(float(c), 2) for c in heldout_correlations(new_x, new_view, fit)]}")
    ax.plot(range(1, 4), rho, "k:", label="Known population correlations")
    ax.axhline(0, color="#777", linewidth=0.7)
    ax.set(
        xlabel="Canonical pair",
        ylabel="Signed correlation",
        xticks=[1, 2, 3],
        ylim=(-1.05, 1.05),
        title="Shared structure must survive new paired examples",
    )
    ax.legend(fontsize=8)
    plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/alignment_known_correlations.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The paired fit recovers 0.95, 0.64 and 0.09 on its training rows and 0.95, 0.59 and 0.08 on 1000 new rows, close to the known 0.95, 0.60 and 0.10: the shared structure is real and it transfers.
The shuffled-correspondence fit reaches only 0.16, 0.08 and 0.03 on its own training rows. On new, correctly paired rows its fixed directions give -0.37 and -0.48: it aligned arbitrary mixtures, and the signs flip. That is why we show the whole range from -1 to 1 and never take absolute values.
The independent-view control removes the shared source itself and stays near zero (0.09, 0.07, 0.01 on training rows; 0.03, -0.01, 0.00 on new rows). A shuffled pairing and independent views are different failures, not one null.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

CCA whitens each training view, then aligns them with one SVD of the whitened cross-covariance. Fit on training rows, evaluate the same signed directions on new paired examples, and keep two controls apart: a shuffled correspondence and independent views are different failures.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Ask what alignment preserves
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - make independent noise look perfectly aligned

Change `training_examples` or the feature widths. When both centred views
span the full `(n - 1)`-dimensional example space, their canonical training
correlations are all one, even though the views were generated independently.
We have fitted the sample's row space, not discovered a shared latent feature.
The new-row curves expose the difference. All five seeds stay in the plot.

**Make a prediction first:** with 24 independent training examples and views of width 4, 16 and 64 (the second view is three features wider), how many of the first three canonical correlations are exactly 1 on the training rows, and what does the same fit score on 500 new rows?

<details><summary>Help - why can the first three correlations reach one before the vertical line?</summary>

Two centred sample subspaces of ranks $r_x,r_y$ in an $(n-1)$-dimensional
space intersect in at least $r_x+r_y-(n-1)$ dimensions. A shared sample-space
direction gives canonical correlation one, even when the features were generated
independently. At width 16 here, the two ranks are 16 and 19, so at least twelve
training canonical correlations are already one. The figure averages only the
first three. The vertical line marks when each view can span the whole centred
sample space, a stronger condition than needing three intersecting directions.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    training_examples = 24
    widths = [4, 8, 16, 24, 40, 64]
    noise_results = []
    for seed in range(5):
        gen = t.Generator().manual_seed(820 + seed)
        for width in widths:
            x = t.randn(training_examples, width, generator=gen, dtype=t.float64)
            y = t.randn(training_examples, width + 3, generator=gen, dtype=t.float64)
            fitted = fit_cca(x, y, components=min(3, width, training_examples - 1))
            new_x = t.randn(500, width, generator=gen, dtype=t.float64)
            new_y = t.randn(500, width + 3, generator=gen, dtype=t.float64)
            noise_results.append(
                {
                    "seed": seed,
                    "width": width,
                    "train": float(fitted["correlations"].mean()),
                    "new": float(heldout_correlations(new_x, new_y, fitted).mean()),
                }
            )
    for width in widths:
        group = [row for row in noise_results if row["width"] == width]
        print(f"width {width:2}: mean of first three correlations, training {np.mean([r['train'] for r in group]):.3f}, new rows {np.mean([r['new'] for r in group]):+.3f}")
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for seed in range(5):
        rows = [row for row in noise_results if row["seed"] == seed]
        ax.plot(widths, [row["train"] for row in rows], color="#37688c", alpha=0.45, label="Training: independent views" if seed == 0 else None)
        ax.plot(widths, [row["new"] for row in rows], color="#b64e32", alpha=0.45, label="New rows: same fixed maps" if seed == 0 else None)
    ax.axvline(training_examples - 1, color="#777", linestyle=":", label="Centred sample dimension")
    ax.axhline(0, color="#777", linewidth=0.7)
    ax.set(
        xlabel="Feature width of first view",
        ylabel="Mean of first three canonical correlations",
        ylim=(-0.2, 1.05),
        title="High training correlation can be a sample-size artifact",
    )
    ax.legend(fontsize=8)
    plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/alignment_noise_overfit.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

With 24 training examples, the mean of the first three training correlations is 0.63 at width 4 and 0.89 at width 8, and it is exactly 1.00 from width 16 on, although every pair of views is independent noise.
On 500 new rows the same fixed maps score between -0.001 and +0.017 at every width.
The training score therefore says nothing about shared structure here: two subspaces of ranks 16 and 19 inside a 23-dimensional sample space must overlap in at least 12 directions, and every shared direction has correlation exactly 1.
The dotted line at width 23 marks when a view can span the whole sample space; the first three correlations reach 1 well before it.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - fit an orthogonal alignment

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

CCA may stretch and mix features however it likes. Procrustes is the rigid alternative: only a rotation (or reflection) and a shift, so lengths and angles survive.
Fit an orthogonal row-vector transform $Q$ minimizing

$$\lVert X_{\mathrm{centered}}Q-Y_{\mathrm{centered}}\rVert_F^2.$$

Return both training means and `Q`. The feature widths must match.
Reflections are allowed; axis-dependent scaling is not. (A PCA step can give two layers of different width equal retained widths.)

<details><summary>Hint - the optimizer</summary>

Take the SVD of `X_centered.T @ Y_centered`. The optimizer is `U @ Vh`.
A common bug is to multiply by singular values: that would change the length-preserving constraint into another model.

</details>

<details><summary>Expected behaviour</summary>

A rotated, reflected and translated copy is reconstructed. A stretched axis remains a visible error, although CCA can give that same pair perfect correlations.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_procrustes(x: t.Tensor, y: t.Tensor) -> dict:
#     """Translation and an orthogonal map minimizing the paired squared error on the training rows."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_procrustes(x: t.Tensor, y: t.Tensor) -> dict:
    """Translation and an orthogonal map minimizing the paired squared error on the training rows."""
    if x.ndim != 2 or x.shape != y.shape or len(x) < 3:
        raise ValueError("Procrustes needs paired matrices of equal feature width.")
    mean_x = x.mean(0)
    mean_y = y.mean(0)
    u, _, vh = t.linalg.svd((x - mean_x).T @ (y - mean_y), full_matrices=False)
    return {"mean_x": mean_x, "mean_y": mean_y, "rotation": u @ vh}
# END SOLUTION
# HIDE
if MAIN:
    tests.test_procrustes_preserves_lengths_and_cannot_undo_anisotropic_scaling(fit_procrustes)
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
Do the two methods agree? On a rotated copy they must. On a *stretched* copy (the second view is the first with its three axes scaled by 1, 3 and 8) CCA is allowed to undo the stretch and Procrustes is not.

**Make a prediction first:** on 500 new rows of the stretched copy, will Procrustes predict the second view as well as CCA scores its correlations?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    gen = t.Generator().manual_seed(840)
    base = t.randn(700, 3, generator=gen, dtype=t.float64)
    stretch = t.tensor([1.0, 3.0, 8.0], dtype=t.float64)
    turn = t.linalg.qr(t.randn(3, 3, generator=gen, dtype=t.float64)).Q
    copies = {"Rotated copy": base @ turn + 11, "Stretched copy": (base * stretch) @ turn + 11}
    print(f"{'':16}{'CCA correlations on new rows':>34}{'Procrustes R² on new rows':>28}")
    for label, copy in copies.items():
        fit_x, fit_y, new_x, new_y = base[:200], copy[:200], base[200:], copy[200:]
        cca = fit_cca(fit_x, fit_y)
        rigid = fit_procrustes(fit_x, fit_y)
        predicted = (new_x - rigid["mean_x"]) @ rigid["rotation"] + rigid["mean_y"]
        r2 = 1 - (new_y - predicted).square().sum() / (new_y - new_y.mean(0)).square().sum()
        print(f"{label:16}{str([round(float(c), 3) for c in heldout_correlations(new_x, new_y, cca)]):>34}{float(r2):>28.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

On the rotated copy both methods are perfect: CCA's correlations are 1.0, 1.0 and 1.0 and Procrustes' R² is 1.000.
On the stretched copy CCA still scores 1.0 on all three directions, because it may rescale each direction, while Procrustes' R² drops to 0.259: a rotation cannot undo a stretch by 1, 3 and 8.
Neither is wrong. They answer different questions: is there a linear relationship, and is the geometry the same up to a rigid motion?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Specify a transport rule before calling an alignment causal

CCA gives coordinates, not a unique intervention. We will use a particular
linear prediction rule. With unit-covariance target canonical coordinates,
fit target loadings $D_Y=Z_Y^\top Y_c/(n-1)$. The fitted cross-covariance predicts
$Z_Y$ from $Z_X$ through $\mathrm{diag}(\rho)$. Transport a source difference as

$$\Delta y=(\Delta x A_k)\,\mathrm{diag}(\rho_{1:k})\,D_{Y,1:k}.$$

This is canonical regression with a chosen truncation rank. We can test it on
new paired examples, then ask whether replacing a target activation using that
predicted difference reproduces a real donor intervention. The latter is an
additional empirical test, not a property of a large canonical correlation.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - transport a difference and fit a baseline

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this exercise.
> ```

Implement the canonical difference map above, allowing rank zero as an exact no-op. Also implement ridge regression as a baseline: its intercept is unpenalized, and it uses the dual solve, which avoids a large `[features, features]` matrix when training examples are scarce.
Both fits use training rows only.

<details><summary>Hint - why rank 0 must be a no-op</summary>

A difference has no intercept: apply only the fitted linear maps, and use the first `k` canonical pairs (the first `k` columns of the source map, the first `k` correlations, the first `k` rows of the target loading).
With `k = 0` every one of those slices is empty and the product is a matrix of zeros: no change to the target.
For ridge, solve `(Xc @ Xc.T + λI) @ Z = Yc`, then return `Xc.T @ Z`. At zero ridge use a rank-aware least-squares solver.

</details>

<details><summary>Expected behaviour</summary>

On an exact linear pair, transported changes equal the known target changes. A target coordinate fixed at 19 does not move. The ridge baseline matches an independent primal normal-equation oracle.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def cca_difference_transport(delta_x: t.Tensor, fit: dict, components: int | None = None) -> t.Tensor:
#     """Predict a target difference from a source difference through a truncated canonical regression map."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def cca_difference_transport(delta_x: t.Tensor, fit: dict, components: int | None = None) -> t.Tensor:
    """Predict a target difference from a source difference through a truncated canonical regression map.

    This is a specified linear transport rule, not a causal conclusion from CCA.
    """
    count = len(fit["correlations"]) if components is None else components
    if not 0 <= count <= len(fit["correlations"]):
        raise ValueError("Transport rank must fit the learned coordinates.")
    return ((delta_x @ fit["x_map"][:, :count]) * fit["correlations"][:count]) @ fit["y_loading"][:count]
# END SOLUTION


# EXERCISE
# def fit_ridge_transport(x: t.Tensor, y: t.Tensor, ridge: float = 1e-3) -> dict:
#     """Linear prediction of y from x with an unpenalized intercept, learned from the training rows."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_ridge_transport(x: t.Tensor, y: t.Tensor, ridge: float = 1e-3) -> dict:
    """Linear prediction of y from x with an unpenalized intercept, learned from the training rows."""
    if len(x) != len(y) or ridge < 0:
        raise ValueError("Use paired training rows and a nonnegative ridge.")
    mx = x.mean(0)
    my = y.mean(0)
    xc = x - mx
    yc = y - my
    if ridge == 0:
        weights = t.linalg.lstsq(xc, yc, driver="gelsd" if x.device.type == "cpu" else "gels").solution
    else:
        # Dual form avoids a feature-by-feature matrix when examples are scarce.
        weights = xc.T @ t.linalg.solve(xc @ xc.T + ridge * t.eye(len(x), device=x.device, dtype=x.dtype), yc)
    return {"mean_x": mx, "mean_y": my, "weights": weights}
# END SOLUTION
# HIDE
if MAIN:
    tests.test_canonical_transport_equals_exact_linear_map_and_zero_rank_noop(fit_cca, cca_difference_transport)
    tests.test_ridge_transport_matches_primal_oracle_and_unpenalized_intercept(fit_ridge_transport)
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
### Exercise - compare complete output distributions

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return per-example `KL(target || actual)` from aligned `[examples, vocabulary]` logits. The target will be a measured native donor intervention. Use every vocabulary token and compute log probabilities stably.
(Go deeper: [0.7 Foundations Toolkit, Part 1](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds KL from entropy and cross-entropy.)

<details><summary>Hint - the direction and the stable form</summary>

Use `log_softmax`. Weight `log_p - log_q` by `exp(log_p)`, then sum across the vocabulary. KL is directional; swapping the arguments changes the question.

</details>

<details><summary>Expected behaviour</summary>

The explicit categorical-distribution oracle matches exactly. Identical logits give zero, and reversing the KL arguments gives a different result.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def distribution_kl(target_logits: t.Tensor, actual_logits: t.Tensor) -> t.Tensor:
#     """Per-example KL(target || actual) over the whole vocabulary."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def distribution_kl(target_logits: t.Tensor, actual_logits: t.Tensor) -> t.Tensor:
    """Per-example KL(target || actual) over the whole vocabulary."""
    if target_logits.shape != actual_logits.shape or target_logits.ndim != 2:
        raise ValueError("Use aligned [examples, vocabulary] logits.")
    logp = target_logits.log_softmax(-1)
    logq = actual_logits.log_softmax(-1)
    return (logp.exp() * (logp - logq)).sum(-1)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_distribution_kl_uses_full_vocabulary_and_correct_orientation(distribution_kl)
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
## Try it yourself - preserve almost all variance and lose the task

The third latent coordinate is tiny but controls the output below. Change its
scale or the retained variance fraction. We fit alignment using paired training
states, change that source coordinate and read the target system's output.
The full-rank map should transfer the task change; a variance cutoff can remove
it completely. The unedited target and the zero-rank map are explicit controls.

**Make a prediction first:** with 99% of the variance retained, what output probability does the variance-cut transport give, compared with the full-rank map and the unedited target?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    causal_scale = 0.01
    retained_variance = 0.99
    gen = t.Generator().manual_seed(831)
    latent = t.randn(200, 3, generator=gen, dtype=t.float64)
    scales = t.tensor([10.0, 2.0, causal_scale], dtype=t.float64)
    source = latent * scales
    rotation = t.linalg.qr(t.randn(3, 3, generator=gen, dtype=t.float64)).Q
    target = source @ rotation
    full_fit = fit_cca(source, target)
    truncated_fit = fit_cca(source, target, variance_fraction=retained_variance)
    receiver = t.tensor([[0.2, -0.3, -1.0]], dtype=t.float64) * scales
    donor = receiver.clone()
    donor[:, 2] = causal_scale
    original_target = receiver @ rotation
    true_donor_target = donor @ rotation
    changes = {
        "Unchanged": t.zeros_like(original_target),
        "Full CCA": cca_difference_transport(donor - receiver, full_fit),
        "Variance cutoff": cca_difference_transport(donor - receiver, truncated_fit),
        "Zero rank": cca_difference_transport(donor - receiver, full_fit, 0),
        "Actual donor": true_donor_target - original_target,
    }

    def target_output(state):
        return ((state @ rotation.T)[:, 2] / causal_scale).sigmoid()

    values = [float(target_output(original_target + change)[0]) for change in changes.values()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].bar(range(1, 4), full_fit["left"]["variance_fractions"], color=["#37688c", "#37688c", "#b64e32"])
    axes[0].set(
        xlabel="Principal component",
        ylabel="Fraction of input variance",
        yscale="log",
        xticks=[1, 2, 3],
        title="The output uses the smallest-variance direction",
    )
    axes[1].bar(range(len(values)), values, color=["#999", "#37688c", "#b64e32", "#999", "#438579"])
    axes[1].set_xticks(range(len(values)), changes.keys(), rotation=25, ha="right")
    axes[1].set(
        ylabel="Target output probability",
        ylim=(0, 1),
        title="A high retained-variance fraction can discard the causal change",
    )
    plt.show()
    print("Output probability by condition:", {name: round(value, 3) for name, value in zip(changes, values)})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/alignment_variance_causal_failure.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The third latent coordinate holds a tiny share of the input variance (the red bar, on a log scale), yet the target's output depends on it alone.
The full-rank CCA transport moves the output probability from 0.269 to 0.731, exactly what the actual donor gives. With a 99% variance cutoff it stays at 0.269, the same as the unedited target and the zero-rank map: the cutoff removed the only direction the task uses.
"Keeps 99% of the variance" is a statement about spread, not about what the output reads.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

Perfect training correlations can come from sample-space overlap. A rigid Procrustes map cannot undo a stretch that CCA absorbs. A retained-variance cutoff can discard the only task-relevant direction; transporting a difference requires an explicit map and an independent output metric.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Carry a real model's state to another layer
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*This part is optional: Parts 1 and 2 are the core of the lesson, and the lessons that build on it need only those. Part 3 is the longest, and it is where the methods meet a real model.*

## Who receives the book?

Consider these paired prompts:

> When Mary and John went to the store, John gave a book to **Mary**.
>
> When John and Mary went to the store, Mary gave a book to **John**.

The names occur in both prompts; their roles differ. This is a small version of
the indirect-object task in the original ARENA transformer chapter and
[Wang et al.](https://arxiv.org/abs/2211.00593). We use its paired prompts,
without assuming that GPT-2 answers every one correctly and without reproducing its full
circuit analysis.

Let $x$ be a residual activation at the **last prompt position** of a source
layer, and $y$ the activation at the same position of a later layer. Fit an
alignment on paired $x,y$ from ordinary training prompts. For a new recipient
prompt $r$ and its role-reversed donor $d$, compare:

$$y'_r=y_r+(x_d-x_r)M \quad\text{with}\quad y'_r=y_d.$$

Both replacements run inside the recipient prompt. The first transports a
source difference through our learned map $M$. The second inserts the actual target
activation of the donor. Earlier positions keep their recipient activations. Therefore, even
the actual donor need not reproduce the donor prompt's full output.

## Fit on training prompts, choose ranks on development prompts, report on final ones

There are 72 training prompts, 48 development prompts and 96 final prompts.
Templates are disjoint. Training and development use twelve names; final uses sixteen.
The final set contains 66 prompts with training names and 30 including new names.
The two orientations of each name pair stay in the same split. These templated,
related examples are not 96 independent natural-language tasks.

We compare residual inputs at layers 2→6, 4→8 and 6→10 (zero indexed). CCA first
retains at most 32 training principal components in each view to limit the sample-dimension problem.
SVCCA retains 99% of training variance. Each then transports 2, 4, 8 or 16 canonical
coordinates, limited by available rank. Procrustes uses equal-rank training PCA
coordinates; ridge uses a fixed 0.1 penalty. All methods use the same prompt pairs.

Each method's rank is chosen on the development prompts, by smallest KL to the actual donor, and we show every rank on the final prompts.
The random controls match the chosen CCA edit's norm, with 16 draws.
A shuffled CCA fit keeps the real activation distributions but breaks the training
correspondence. It may learn incidental common structure; it is not independent noise.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokenizer, model = utils.load_gpt2()
for split in ["train", "development", "final"]:
    examples = utils.paired_rows(split)
    print(f"{split}: {len(examples)} prompts; first example: {examples[0]['prompt']}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Provided code: capture one position and put a replacement back

`utils.capture_rows` runs the prompts once and keeps the residual state at the last position, where the model predicts the answer, at every block input.
`utils.replace_hook` is a forward pre-hook that puts a given activation in place of that position's input: this is how we insert the actual donor's layer-10 state. Read both.
The supplied tokenizer code uses left padding and builds position ids from the attention mask, so padding never shifts a prompt's positions; each hook is removed in a `finally` block, even if a forward pass fails.
No CCA, whitening or fitted alignment is hidden in them. A no-op check in the study puts every prompt's own activation back and requires identical logits.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - write the transport hook

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

`utils.replace_hook` puts an activation *in place of* the input. Yours does something different: it takes a mapped **difference** and *adds* it. Write `transport_hook(mapping, delta)`, which returns a forward pre-hook for a block.
For each row, the hook adds `delta[row] @ mapping` to the block's input at the last position (the prediction position), leaves every other position alone, and leaves the original input tensor unchanged.

<details><summary>Hint - what a pre-hook receives and returns</summary>

A forward pre-hook is called as `hook(module, args)` and may return a new tuple of arguments. `args[0]` is the `[batch, position, width]` input.
Clone it before you edit it: it is the very tensor the previous block produced, and other code (a capture hook, for one) may be holding it. Return `(changed, *args[1:])`.
The mapping is applied to the row vector as `delta @ mapping`, and the sum has to be cast back to the input's dtype.

</details>

<details><summary>Expected behaviour</summary>

On a fake two-block model whose blocks act on each position separately: the last position becomes its own state plus `delta @ mapping`, earlier positions match the unedited run exactly, a zero difference is an exact no-op, and the input tensor a capture hook saw is untouched.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def transport_hook(mapping: t.Tensor, delta: t.Tensor):
#     """A forward pre-hook adding `delta @ mapping` to a block's input at the last position of each row."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def transport_hook(mapping: t.Tensor, delta: t.Tensor):
    """A forward pre-hook adding `delta @ mapping` to a block's input at the last position of each row."""
    edit = delta @ mapping

    def hook(module, args):
        changed = args[0].clone()
        changed[:, -1] += edit.to(changed)
        return (changed, *args[1:])

    return hook
# END SOLUTION
# HIDE
if MAIN:
    tests.test_transport_hook_adds_the_mapped_difference_at_the_last_position(transport_hook)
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
### Exercise - the rate of the requested name

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `name_change_rate(logits, name_ids)`: the share of rows whose **whole-vocabulary** winner is that row's requested name. Ranking only the two names would call a row a success when a third token such as " the" wins overall, and we won't.
We call it with each row's donor name to get "the other name wins", and with the recipient's name to get how often the original answer is right.

<details><summary>Hint - one id per row</summary>

`logits.argmax(-1)` is each row's winner over every token. Compare it with `name_ids` row by row and average. Return a Python `float`, and raise `ValueError` unless there is exactly one id per row.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def name_change_rate(logits: t.Tensor, name_ids: t.Tensor) -> float:
#     """Share of rows whose whole-vocabulary winner is the row's own requested name token."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def name_change_rate(logits: t.Tensor, name_ids: t.Tensor) -> float:
    """Share of rows whose whole-vocabulary winner is the row's own requested name token."""
    if logits.ndim != 2 or name_ids.shape != (len(logits),):
        raise ValueError("Use [rows, vocabulary] logits and exactly one name id per row.")
    return float(logits.argmax(-1).eq(name_ids.to(logits.device)).float().mean())
# END SOLUTION
# HIDE
if MAIN:
    tests.test_name_change_rate_uses_the_whole_vocabulary(name_change_rate)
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
## Run the actual donor and transported interventions

`learner` collects the functions you wrote, so the helpers in `utils.py` can call them. The loop over layer pairs, maps and prompts is plumbing; the methods are yours.
The study first fits every candidate on the training prompts and picks each method's rank on the development prompts. Only then does it open the final prompts and test every candidate, the actual donor, the unchanged run and 16 same-norm random edits.
Every prompt stays in, including the ones where even the actual donor fails. The study takes about two minutes on a CPU.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

learner = SimpleNamespace(
    svd_whitener=svd_whitener, fit_cca=fit_cca, paired_column_correlations=paired_column_correlations,
    heldout_correlations=heldout_correlations, fit_procrustes=fit_procrustes,
    cca_difference_transport=cca_difference_transport, fit_ridge_transport=fit_ridge_transport,
    distribution_kl=distribution_kl, transport_hook=transport_hook, name_change_rate=name_change_rate,
)
study = utils.run_study(model, tokenizer, learner)
print("Ranks chosen on the development prompts (CCA):", {key: pair.selected["cca"] for key, pair in study.pairs.items()})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Do the fitted coordinates still agree?

Each solid curve below evaluates the **same** training maps on the final prompts.
Dashed curves show training correlations. Canonical pairs are ordered by training
correlation; we do not reorder their final values or flip their signs.

The line at zero helps tell a strong positive correspondence from a direction that fails on new examples.
Training PCA and canonical rank are separate choices: the CCA input cap is 32, while the transported ranks vary below.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for key, pair in study.pairs.items():
    for method in ("cca_rank16", "svcca_rank16", "shuffled_cca_rank4"):
        train, final = pair.correlations[method]
        print(f"{key:8}{method:20} pairs {len(train):2}  training {train[0]:.2f}..{train[-1]:.2f}  final first {final[0]:+.2f} last {final[-1]:+.2f} min {final.min():+.2f}  negative: {int((final < 0).sum())}")
utils.plot_correlations(study)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/alignment_real_correlations.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Training correlations are close to one (CCA's sixteen pairs at 6 → 10 run from 1.00 down to 0.98), but the same fixed directions on the final prompts vary widely: at 6 → 10 the first pair scores +0.09, the last +0.45, and 3 of 16 are negative (the lowest is -0.65).
At 2 → 6, 5 of 16 are negative, and at 4 → 8, 6 of 16.
SVCCA's 99% cutoff leaves only 8, 9 and 8 canonical pairs at 2 → 6, 4 → 8 and 6 → 10; requesting rank 16 does not create missing directions.
A shuffled-pair fit is not noise either: it trains to 0.96 to 0.99 on four pairs, and at 6 → 10 its four final correlations all stay positive (the lowest is +0.24), while at 2 → 6 one of them is -0.25.
Nearly equal canonical correlations can also make individual axes poorly identified, so a drop in one fixed pair is not proof that all shared information disappeared. The intervention curves ask a separate, behavioural question about the particular map we fitted.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature result - can the alignment transport the donor's change?

The top row asks how close each map gets to the actual donor's output distribution (lower `KL(actual donor || transported)` is better), on the same axes as the controls:
the unchanged run shows how much there was to reproduce at each layer, and each gray point is a complete same-norm random edit averaged over the same 96 prompts, not a confidence interval. Ridge is a predictive baseline.
The bottom row asks a different question of the same edits: does the model then say the *other* name? Don't compare a tiny absolute KL at an early layer with a later one without looking at the unchanged reference: a near-zero baseline means the donor changed very little to begin with.

**Make a prediction first:** at 6 → 10, out of the 96 final prompts, in how many does rank-16 CCA make the model's whole-vocabulary winner the other name, compared with ridge and with the actual donor's 60?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_signature(study)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/alignment_real_transport_curves.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

**Top row.** At 2 → 6 there is almost nothing to reproduce: the unchanged run is already 0.000 nats from the actual donor, and every map stays there (the shuffled fit makes it worse, as the first panel shows).
At 4 → 8 the unchanged run is 0.033 nats away; rank-16 CCA brings it to 0.012 and ridge to 0.008, and the same-norm random edits average 0.035.
At 6 → 10, where the donor changes the output most, the unchanged run is 0.609 nats away.
Rank-16 CCA gets to 0.348 (rank 4 0.513, rank 8 0.402), ridge to 0.324, SVCCA to 0.515 and Procrustes only to 0.597; the shuffled-pair fit at its chosen rank gets 0.587 and the random edits 0.611, no better than doing nothing.
**Bottom row.** Unchanged, the model says the other name on 27 of 96 prompts at 6 → 10 (the original answer is right on 67%). Rank-16 CCA gets 31, ridge 46 and the actual donor 60; same-norm random edits average 26.6 (largest 29).
**What the two rows say together.** Coordinate agreement (the correlation figure above), reproduction of the donor's output distribution (top) and the name the model says (bottom) are three different questions.
CCA transport answers the second partly (0.348 against 0.609) and the third hardly at all (31 against 27 unchanged and 60 for the actual donor).
The top row can't show that: a small KL to a donor can coexist with the wrong name, so the whole-vocabulary winner needs its own measurement.
Ridge, a plain linear regression with no canonical structure, beats CCA on both. That is a result, not a bug: our CCA transport keeps 16 directions chosen by correlation, and the downstream computation need not read those.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A fixed gallery, including failures

These are predetermined prompt indices from the first final template: four early
prompts and four near the seen/new-name boundary. They are not selected for
success. The cell prints both prompts of each pair. The heatmap shows the actual winning
next token under each condition; green marks agreement with the actual
donor's winning token, even when that token is itself an incorrect name.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

gallery_indices = (0, 1, 2, 3, 22, 23, 24, 25)
final_rows = study.rows["final"]
for i in gallery_indices:
    print(f"{i:02d} recipient: {final_rows[i]['prompt']}")
    print(f"   donor:     {final_rows[study.donors['final'][i]]['prompt']}")
pair = study.pairs["6_to_10"]
for condition in ("baseline", "cca_rank16", "ridge_0.1", "native_donor"):
    print(f"{condition:12} winners:", [tokenizer.decode(int(pair.conditions[condition].top[i])) for i in gallery_indices])
utils.plot_gallery(study, tokenizer, "6_to_10", gallery_indices)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/alignment_real_token_gallery.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

In row 00 the actual donor changes Mary to John, and every fitted map still predicts Mary. In row 03 (Tom → John) the actual donor itself keeps Tom, so its green agreement with the other columns is not a role reversal.
In rows 22 to 24 the actual donor leaves the answer unchanged (Alice, Anne, Anne), so "agreement" there means agreeing on an answer that never moved. Only row 25 (Paul → Anne) is a change the donor makes and the maps could follow, and all of them still say Paul.
On these eight prompts no fitted map changes an answer that the actual donor changes. Both kinds of failure matter: the maps' and the donor's.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does a change in names expose a weak map?

The final templates are new for both groups below. Only the right panel also
contains names absent from training. This isolates one additional distribution
change, although the groups are small and share templates and name pairs. Each gray
dot is one same-norm random draw averaged inside that group. Treat the difference
as a description, not a confidence interval or a causal estimate of "new-name difficulty".
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for group_name, group in (("training names", study.seen), ("new names", ~study.seen)):
    pair = study.pairs["6_to_10"]
    print(f"{group_name:15}({int(group.sum())} prompts) mean KL:", {c: round(float(pair.conditions[c].kl[group].mean()), 3) for c in ("baseline", "cca_rank16", "ridge_0.1", "shuffled_cca_rank4", "native_donor")},
          "other name wins:", {c: round(float(pair.conditions[c].name_rate_seen if group_name == "training names" else pair.conditions[c].name_rate_unseen), 3) for c in ("baseline", "cca_rank16", "ridge_0.1", "native_donor")})
utils.plot_by_name_exposure(study, "6_to_10")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/alignment_real_name_generalization.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

On the 66 prompts with training names, the unchanged run is 0.699 nats from the actual donor, rank-16 CCA 0.367 and ridge 0.306; the other name wins on 31.8% of prompts unchanged, 36.4% with CCA, 62.1% with ridge and 68.2% with the actual donor.
On the 30 prompts with new names the unchanged run is 0.411 nats away, CCA 0.306 and ridge 0.362; the other name wins on 20.0% unchanged, 23.3% with CCA, 16.7% with ridge and 50.0% with the actual donor.
Ridge lowers the KL by 0.39 nats on training names but only 0.05 on new names, and on new names its other-name rate ends up below the unchanged one. CCA lowers the KL in both groups (by 0.33 and 0.11 nats) and nudges the other-name rate up a little in both.
The groups are small and share templates, so this is a description, not an estimate of how much new names hurt.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - turn the transport rank and inspect a real distribution

Choose a final prompt, a layer pair and a rank (zero is allowed). This cell performs
new native model interventions with the fit from the study, and your hook.
The displayed vocabulary is the union of each condition's top four
tokens plus both names. The probabilities are still from the full vocabulary,
so the displayed bars need not sum to one.

Try a prompt with a new name, then set the rank to zero and see which bars it matches. Increase the rank again and check whether a higher-rank map actually moves probability toward the actual donor.
Every run includes a random edit with the same norm as your proposed edit.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

play_row = 0
play_pair = "6_to_10"
play_rank = 8
played = utils.play_row(model, tokenizer, study, learner, play_row, play_pair, play_rank)
print("Recipient:", played["rows"][0]["prompt"])
print("Donor:    ", played["rows"][1]["prompt"])
for label, logits in played["logits"].items():
    names = [tokenizer.encode(" " + n, add_special_tokens=False)[0] for n in (played["rows"][0]["recipient"], played["rows"][0]["subject"])]
    probs = logits[0].softmax(-1)
    print(f"{label:17} winner: {tokenizer.decode(int(logits[0].argmax()))!r:9} P({played['rows'][0]['recipient']}) {float(probs[names[0]]):.3f}  P({played['rows'][0]['subject']}) {float(probs[names[1]]):.3f}")
utils.plot_play(tokenizer, played, f"Fresh intervention: {play_pair.replace('_to_', ' → ')}, canonical rank {play_rank}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/alignment_real_play.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

For prompt 00 (recipient Mary, donor John) at 6 → 10 and rank 8: unchanged, P(Mary) is 0.755 and P(John) 0.037. The transported edit moves them to 0.562 and 0.117, so probability shifts toward John while Mary still wins.
The same-norm random edit barely moves them (0.723 and 0.045). The actual donor flips the winner: P(Mary) 0.119 and P(John) 0.415.
That is the whole of Part 3 in one prompt: partial movement in the right direction, far from the donor, and clearly more than a random edit of the same size.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Interpreting the result

At 6 → 10 the unchanged reference is 0.609 nats from the actual donor. Rank-16 CCA lowers this to 0.348, ridge to 0.324, while the shuffled-pair fit stays at 0.587 and same-norm random edits at 0.611. That is partial reproduction, not interchangeable behaviour.
CCA agrees with the donor's winning token on 46 of 96 prompts (41 unchanged, 62 for ridge). The other name wins on 31 of 96 CCA prompts, 46 of 96 ridge prompts and 60 of 96 actual-donor prompts, against 27 unchanged. Even the actual donor is not an all-correct oracle.

Return to the question at the start. Can a map learned from data make GPT-2 say the other name? Only partly, and ridge does it better than CCA. Common coordinates make some comparisons possible but do not certify interchangeable computations.
Distinguish three observations in your own words: held-out coordinate correlation, KL reproduction of an actual local donor, and the model's winning name. Use one failed prompt from the fixed gallery to explain why those answers can disagree.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for key, pair in study.pairs.items():
    selected = pair.selected
    native_top = pair.conditions["native_donor"].top
    print(f"{key.replace('_to_', ' -> ')}: {'condition':24}{'KL to donor':>12}{'other name wins':>17}{'winner = donor winner':>23}")
    for condition in ["baseline", "cca_rank4", "cca_rank8", selected["cca"], selected["svcca"], selected["procrustes"], f"ridge_{utils.RIDGE}", selected["shuffled_cca"], "native_donor"]:
        c = pair.conditions[condition]
        print(f"        {condition:24}{float(c.kl.mean()):>12.3f}{c.name_rate * len(c.kl):>14.0f}/96{int(c.top.eq(native_top).sum()):>20}/96")
    random_rates = utils.random_values(study, key, "name_rate")
    print(f"        {'16 same-norm random edits':24}{np.mean(utils.random_values(study, key, 'kl')):>12.3f}{np.mean(random_rates) * 96:>12.1f}/96 on average (largest {max(random_rates) * 96:.0f})")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - a useful negative result</summary>

If CCA has strong held-out correlations and fails the name change, the numerical
CCA test has not necessarily failed. Its objective is paired linear correlation.
Our separate canonical regression map and its truncation need not preserve the
directions that the downstream computation uses. Compare ridge, same-rank Procrustes,
the shuffled-pair fit and the actual donor before deciding what failed.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

Coordinate correlation, KL to the actual donor and the name the model says are three different questions, and a map can pass one and fail another. Keep every failed prompt, and compare each map with the unchanged run, same-norm random edits and a shuffled-pair fit.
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
You've whitened views, fit CCA, and carried GPT-2's state across layers. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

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

**Scoring.** The right interval earns full points and a neighbouring interval earns half; a ranking earns one point for each pair of runs you order correctly. There are 16 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson. Questions 2 to 5 use Part 3's GPT-2 setting.
In your runs: independent views of width 16 and 19 on 24 examples had 12 canonical correlations of exactly 1; at 6 → 10, rank-16 CCA gave a KL of 0.348 to the actual donor (0.609 unchanged) and made the other name win on 31 of 96 prompts (27 unchanged, 46 ridge, 60 for the actual donor);
SVCCA at 99% kept 8 canonical pairs; and on the 30 new-name prompts ridge's KL was 0.362 (0.411 unchanged).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. More examples &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2's Try it, two independent views of width 16 and 19 on 24 training examples gave many canonical correlations of exactly 1 on the training rows.

**This question changes.** The number of training examples.

```diff
- training_examples = 24
+ training_examples = 48
```

**How many of the 16 canonical correlations on the training rows are above 0.99?** (Quiz runs use the five noise seeds of the Part 2 figure; the answer is their median.)

| a | b | c | d | e |
|---|---|---|---|---|
| 0 | 1 to 3 | 4 to 7 | 8 to 11 | 12 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. A different layer pair &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you carried layer-6 states to layer 10 and counted the prompts on which the model then said the other name.

**This question changes.** The layer pair.

```diff
- LAYER_PAIRS = [(2, 6), (4, 8), (6, 10)]   # you read 6 -> 10
+ LAYER_PAIRS = [(2, 6), (4, 8), (6, 10)]   # now read 4 -> 8
```

**On how many of the 96 final prompts is the whole-vocabulary winner the other name after rank-16 CCA transport?**

| a | b | c | d | e |
|---|---|---|---|---|
| 0 to 19 | 20 to 26 | 27 to 33 | 34 to 49 | 50 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. A higher rank &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 the CCA input was capped at 32 principal components, so you swept ranks 2 to 16.

**This question changes.** The cap, so that a rank of 64 exists.

```diff
- cca = fit_cca(x, y, max_rank=32)
+ cca = fit_cca(x, y, max_rank=64)
```

**At 6 → 10, rank the mean KL to the actual donor of CCA transport at rank 4, 16 and 64**, lowest first, writing runs as e.g. `C < B = A`, with `=` for two within 0.03 nats of each other. The runs are **A** rank 4, **B** rank 16 and **C** rank 64.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A harsher variance cut &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** SVCCA kept 99% of the training variance and left only a handful of canonical pairs at 6 → 10.

**This question changes.** The variance retained.

```diff
- svcca = fit_cca(x, y, variance_fraction=0.99)
+ svcca = fit_cca(x, y, variance_fraction=0.90)
```

**How many canonical pairs does the 90% fit keep at 6 → 10?**

| a | b | c | d | e |
|---|---|---|---|---|
| 1 | 2 | 3 | 4 or 5 | 6 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Names the fit never saw &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 3 you compared KL on the prompts with training names and on the 30 prompts with names the fit never saw.

**This question changes.** The metric and the map: the name-change rate of ridge, on the 30 new-name prompts only.

```diff
- values = [mean_kl(study, key, c, group) for c in conditions]
+ values = [study.pairs[key].conditions["ridge_0.1"].name_rate_unseen]
```

**What share of the 30 new-name prompts does ridge turn to the other name at 6 → 10?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.30 | 0.30 to 0.50 | 0.50 to 0.70 | above 0.70 |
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
    "Q2": Interval("c", points=3),
    "Q3": Ranking("C < B < A"),
    "Q4": Interval("b", points=4),
    "Q5": Interval("b", points=4),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: more examples</summary>

With 48 examples, **none** of the 16 canonical correlations is above 0.99, for every one of the five seeds (with 24 examples it was 12, for every seed). The largest correlation is 0.94 to 0.97.

**Answer: a.**

**The mental model.** Part 2's rule: two subspaces of ranks 16 and 19 in an (n - 1)-dimensional sample space overlap in at least 16 + 19 - (n - 1) directions, and each shared direction has correlation exactly 1.
At n = 24 that bound is 12, which is what you saw. At n = 48 it is 16 + 19 - 47 = -12: no overlap is forced, and independent noise only gets partway to 1.

If you chose c to e, you carried Part 2's 12 over to a case with twice the examples. If you chose b, you expected a few lucky directions, but the best correlation is 0.97, below the 0.99 threshold.
</details>

<details>
<summary>Reveal - Q2: a different layer pair</summary>

At 4 → 8, rank-16 CCA makes the other name win on **30** of 96 prompts. The unchanged run gives 27, ridge 29 and the actual donor 32. (The KL to the donor does fall, from 0.033 to 0.012 nats.)

**Answer: c.**

**The mental model.** The Part 3 signature figure showed that an edit can bring the output distribution closer without changing the winner.
At 4 → 8 the actual donor itself changes the name on only 32 of 96 prompts, five more than doing nothing, so no map can do much better than that range, whereas at 6 → 10 the donor reaches 60.
What a map can add is bounded by what the actual donor does at that layer.

If you chose d or e, you expected 6 → 10's behaviour at an earlier layer. If you chose a or b, you expected the edit to push the model away from the other name; random edits at this layer leave 27.5 on average.
</details>

<details>
<summary>Reveal - Q3: a higher rank</summary>

With the cap raised to 64, the mean KL to the actual donor at 6 → 10 is **0.637 for rank 4, 0.540 for rank 16 and 0.349 for rank 64**. (With the cap at 32, rank 16 gave 0.348.)

**Answer: C < B < A**: rank 64 is closest to the donor, then rank 16, then rank 4.

**The mental model.** The Part 3 curves fell as the rank rose: more canonical directions carry more of the donor's difference. Rank 64 on 72 training prompts is nearly all the directions there are, so the map is close to ordinary least squares, which is also how ridge did well.
We haven't isolated why rank 64 lands exactly where cap 32 and rank 16 did.

A caution about the first two values: with 64 directions fitted on 72 prompts nearly every canonical correlation is 1, so which directions come first is arbitrary and A and B shift with the number of CPU threads (we saw 0.59 to 0.64 and 0.48 to 0.55 across 1, 4, 8 and 16 threads).
Their order and the large lead of C did not change, so the ranking is safe even though those two values aren't.
If you chose a tie between A and B, you expected a lower rank to cost little, as it does at ranks 8 and 16 under the cap of 32.
</details>

<details>
<summary>Reveal - Q4: a harsher variance cut</summary>

At 90% variance SVCCA keeps **2** canonical pairs at 6 → 10 (at 99% it kept 8).

**Answer: b.**

**The mental model.** The spectrum falls steeply: the first couple of directions already hold 90% of the variance, and the last six of the eight 99% directions hold the remaining nine points.
This is Part 2's warning made concrete: a variance cut keeps whatever is large, and with 2 pairs most of what the donor changes is gone (SVCCA reached only 0.515 nats at 99%).

If you chose c to e, you expected a gentler fall from 99% to 90%. If you chose a, one direction holds 90%, but the second is also above the line.
</details>

<details>
<summary>Reveal - Q5: names the fit never saw</summary>

Ridge makes the other name win on **5 of the 30** new-name prompts, a share of **0.167** (on the training-name prompts it was 0.621, and unchanged it is 0.200 on new names).

**Answer: b.**

**The mental model.** Ridge's lead in Part 3 came from names it was fitted on: its KL gain was large on training names and small on new ones. The map fitted a regression on twelve names, and the sixteen-name prompts hold names whose layer-6 states it never saw.
So its new-name rate falls to the level of doing nothing, or below.

If you chose c to e, you expected ridge's 46 of 96 to carry over to every prompt. If you chose a, you expected a map to actively push the model away from the other name, but 0.167 is close to the unchanged 0.200.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q1 is the cheapest: it needs no model.

```python
for seed in range(5):
    gen = t.Generator().manual_seed(820 + seed)
    x = t.randn(48, 16, generator=gen, dtype=t.float64)
    y = t.randn(48, 19, generator=gen, dtype=t.float64)
    print(seed, int((fit_cca(x, y)["correlations"] > 0.99).sum()))
```

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reruns all the key runs and draws the figure below. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
It needs the `study` from Part 3.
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
# Q1: independent views, 48 training examples, five noise seeds
q1_by_size, q1_largest = {}, []
for examples in (24, 48):
    q1_by_size[examples] = []
    for seed in range(5):
        gen = t.Generator().manual_seed(820 + seed)
        x = t.randn(examples, 16, generator=gen, dtype=t.float64)
        y = t.randn(examples, 19, generator=gen, dtype=t.float64)
        correlations = fit_cca(x, y)["correlations"]
        q1_by_size[examples].append(int((correlations > 0.99).sum()))
        if examples == 48:
            q1_largest.append(float(correlations[0]))
q1_counts = q1_by_size[48]
q1_value = float(np.median(q1_counts))
print(f"Q1: correlations above 0.99 over seeds 0-4: with 24 examples {q1_by_size[24]}, with 48 examples {q1_counts}; median {q1_value:.0f}; largest correlation with 48 examples {[round(v, 2) for v in q1_largest]}")
# Q2: the 4 -> 8 pair, rank-16 CCA
q2_pair = study.pairs["4_to_8"]
q2_value = round(q2_pair.conditions["cca_rank16"].name_rate * 96)
print(f"Q2: 4 -> 8 KL to the actual donor: unchanged {float(q2_pair.conditions['baseline'].kl.mean()):.3f}, rank-16 CCA {float(q2_pair.conditions['cca_rank16'].kl.mean()):.3f}")
print(
    f"Q2: 4 -> 8, rank-16 CCA says the other name on {q2_value}/96 prompts "
    f"(ridge {round(q2_pair.conditions['ridge_0.1'].name_rate * 96)}, "
    f"actual donor {round(q2_pair.conditions['native_donor'].name_rate * 96)}, "
    f"unchanged {round(q2_pair.conditions['baseline'].name_rate * 96)})"
)
# Q3: a cap of 64 so rank 64 exists, at 6 -> 10
pair = study.pairs["6_to_10"]
final_batches = utils.encode_rows(tokenizer, study.rows["final"])
final_acts = study.captured["final"].activations
x64 = study.captured["train"].activations[:, pair.source_layer].double()
y64 = study.captured["train"].activations[:, pair.target_layer].double()
fit64 = fit_cca(x64, y64, max_rank=64)
delta64 = final_acts[study.donors["final"], pair.source_layer].double() - final_acts[:, pair.source_layer].double()
eye = t.eye(x64.shape[1], dtype=x64.dtype)
q3_values = {}
for label, rank in zip("ABC", (4, 16, 64)):
    logits = utils.transported_logits(model, final_batches, pair.target_layer, cca_difference_transport(eye, fit64, rank), delta64, learner)
    q3_values[label] = float(distribution_kl(pair.native_logits, logits).mean())
print("Q3: mean KL to the actual donor with a cap of 64, ranks 4, 16, 64:", {k: round(v, 3) for k, v in q3_values.items()}, f"(cap 32, rank 16 in Part 3: {float(pair.conditions['cca_rank16'].kl.mean()):.3f})")
# Q4: SVCCA at 90% variance
q4_value = len(fit_cca(x64, y64, variance_fraction=0.90)["correlations"])
print(f"Q4: SVCCA keeps {q4_value} canonical pairs at 90% variance (at 99%: {len(fit_cca(x64, y64, variance_fraction=0.99)['correlations'])})")
# Q5: ridge on the 30 new-name prompts
q5_value = pair.conditions["ridge_0.1"].name_rate_unseen
print(f"Q5: ridge turns {q5_value * 30:.0f}/30 new-name prompts to the other name (share {q5_value:.3f}); on training names {pair.conditions['ridge_0.1'].name_rate_seen:.3f}")
print(f"key runs took {time.perf_counter() - started:.0f} s")
utils.plot_quiz_runs({f'{n} examples': float(np.median(c)) for n, c in q1_by_size.items()}, {"4 → 8": q2_value, "6 → 10": round(pair.conditions["cca_rank16"].name_rate * 96)}, q3_values, q4_value, q5_value)
# The written key must match what these runs produced.
EDGES = {"Q1": [0.5, 3.5, 7.5, 11.5], "Q2": [19.5, 26.5, 33.5, 49.5], "Q4": [1.5, 2.5, 3.5, 5.5], "Q5": [0.1, 0.3, 0.5, 0.7]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert Ranking.from_values(q3_values, eps=0.03).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3_values, eps=0.03).key_text}"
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

One panel per question. **Q1:** the median count of canonical correlations above 0.99 for independent views of width 16 and 19, at 24 examples (12) and 48 (0). **Q2:** rank-16 CCA's count of prompts with the other name at 4 → 8 (30) and at 6 → 10 (31).
**Q3:** the mean KL to the actual donor for ranks 4, 16 and 64 under a cap of 64. **Q4:** the canonical pairs SVCCA keeps at 90% variance (2). **Q5:** ridge's share of new-name prompts turned to the other name (0.167).

</details>

## What this quiz tested

- **A perfect training score can be a sample-size artifact** (Q1): the overlap bound decides how many correlations are exactly 1.
- **Moving the output distribution and changing the name are different** (Q2): the actual donor's own effect bounds what a map can add at that layer.
- **Rank buys closeness to the donor** (Q3): the closest map at rank 64 is almost a plain regression.
- **A variance cut keeps what is large** (Q4): 90% of the variance fits in two directions.
- **A fitted map carries what it was fitted on** (Q5): ridge's gain does not reach names it never saw.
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
## Bonus exercise - align two models that were never paired

Everything so far had a pairing: row $i$ of one view is row $i$ of the other, because both come from the same prompt in the same model. Here are two different models, GPT-2 small and Pythia-160m, both 768 wide, reading the same 400 text snippets.
We hide which snippet is which and ask whether one orthogonal map can find them anyway.
This is the question behind the shared-geometry claims of [Shared Geometry As A Rosetta Stone](https://arxiv.org/abs/2610.09411): if two encoders have one shared geometry, a rotation should line them up without any labels.

The method is **Wasserstein-Procrustes**: alternate between (1) matching each row of one view to a row of the other *one to one*, under the current rotation, and (2) refitting the best rotation (your `fit_procrustes`) to the matched rows.
We work in the top 24 principal components of per-dimension standardized states, since 768 dimensions with 400 rows would let any matching fit perfectly. The alternation can get stuck, so we start from many random sign patterns and keep the run with the lowest matching cost.

We score the **retrieval** of the true pairs: for each snippet, is its true partner the nearest row after the map? A **shuffled-pair null** scores the same map against randomly permuted partners, and a supervised Procrustes fit (which is told the pairs) is the ceiling.

'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - Wasserstein-Procrustes

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 30 minutes on this exercise.
> ```

Implement three functions. `match_rows(a, b)` returns, for each row of `a`, the index of its partner in `b` under an optimal **one-to-one** matching of squared distances (a permutation: no row of `b` is used twice).
`wasserstein_procrustes(x, y, start, steps)` alternates `match_rows(x @ R, y)` and the Procrustes fit to the matched rows, for at most `steps` rounds or until the rotation stops changing, and returns `R`.
`retrieval_accuracy(x, y, rotation, true_match)` is the share of rows `i` whose nearest row of `y` to `x[i] @ rotation` is `true_match[i]`.

<details><summary>Hint - the matching and the alternation</summary>

`scipy.optimize.linear_sum_assignment` solves the one-to-one matching for you (it takes a cost matrix; use `t.cdist(...).pow(2)`). Nearest neighbours would let two rows claim the same partner.
Match with the current rotation, then rotate with `fit_procrustes(x, y[match])["rotation"]` (the data are already centred, so its means are harmless).

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def match_rows(a: t.Tensor, b: t.Tensor) -> t.Tensor:
#     """For each row of a, the index of its partner in b under an optimal one-to-one matching."""
#     raise NotImplementedError()
#
#
# def wasserstein_procrustes(x: t.Tensor, y: t.Tensor, start: t.Tensor, steps: int = 30) -> t.Tensor:
#     """Alternate a one-to-one matching with a Procrustes fit, starting from the rotation `start`."""
#     raise NotImplementedError()
#
#
# def retrieval_accuracy(x: t.Tensor, y: t.Tensor, rotation: t.Tensor, true_match: t.Tensor) -> float:
#     """Share of rows whose nearest row of y after the rotation is their true partner."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def match_rows(a: t.Tensor, b: t.Tensor) -> t.Tensor:
    """For each row of a, the index of its partner in b under an optimal one-to-one matching."""
    rows, columns = linear_sum_assignment(t.cdist(a, b).pow(2).cpu().numpy())
    return t.as_tensor(columns[np.argsort(rows)])


def wasserstein_procrustes(x: t.Tensor, y: t.Tensor, start: t.Tensor, steps: int = 30) -> t.Tensor:
    """Alternate a one-to-one matching with a Procrustes fit, starting from the rotation `start`."""
    rotation = start
    for _ in range(steps):
        matched = match_rows(x @ rotation, y)
        new = fit_procrustes(x, y[matched])["rotation"]
        if (new - rotation).abs().max() < 1e-9:
            return new
        rotation = new
    return rotation


def retrieval_accuracy(x: t.Tensor, y: t.Tensor, rotation: t.Tensor, true_match: t.Tensor) -> float:
    """Share of rows whose nearest row of y after the rotation is their true partner."""
    return float((t.cdist(x @ rotation, y).argmin(1) == true_match).float().mean())
# END SOLUTION
# HIDE
if MAIN:
    tests.test_wasserstein_procrustes_recovers_a_hidden_rotation_and_pairing(match_rows, wasserstein_procrustes, retrieval_accuracy)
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
Now run it on the two models. The first cell reads both models' states (about 30 seconds on a CPU); the second runs 100 restarts and keeps the lowest-cost one.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

import re
from datasets import load_dataset

snippets = []
for row in load_dataset("NeelNanda/pile-10k", revision=utils.PILE_REVISION, split="train"):
    text = re.sub(r"\s+", " ", row["text"]).strip()
    if len(text) >= 200 and text.isascii():
        snippets.append(text[:160].rsplit(" ", 1)[0])
    if len(snippets) == 400:
        break
states = {name: utils.sentence_states(model_id, revision, snippets, layer=8) for name, (model_id, revision) in {"GPT-2": (utils.MODEL_ID, utils.REVISION), "Pythia-160m": (utils.PYTHIA_ID, utils.PYTHIA_REVISION)}.items()}


def prepared(states_: t.Tensor, k: int = 24) -> t.Tensor:
    """Standardize each dimension, keep the top k principal components, give the rows unit root-mean-square norm."""
    z = states_ - states_.mean(0)
    z = z / z.std(0).clamp_min(1e-6)
    top = t.linalg.svd(z, full_matrices=False)[2][:k].T
    c = z @ top
    return c / c.norm(dim=1).pow(2).mean().sqrt()


gpt2_rows, pythia_rows = prepared(states["GPT-2"]), prepared(states["Pythia-160m"])
identity = t.arange(len(snippets))
print(f"{len(snippets)} snippets, e.g. {snippets[1][:70]!r}; both views reduced to {gpt2_rows.shape[1]} dimensions")


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

generator = t.Generator().manual_seed(0)
runs = []
for restart in range(100):
    start = t.diag((t.randint(0, 2, (gpt2_rows.shape[1],), generator=generator) * 2 - 1).double())
    rotation = wasserstein_procrustes(gpt2_rows, pythia_rows, start, steps=25)
    cost = float(t.cdist(gpt2_rows @ rotation, pythia_rows[match_rows(gpt2_rows @ rotation, pythia_rows)]).diagonal().pow(2).mean())
    runs.append((cost, retrieval_accuracy(gpt2_rows, pythia_rows, rotation, identity), rotation))
runs.sort(key=lambda run: run[0])
best_cost, best_retrieval, best_rotation = runs[0]
supervised = fit_procrustes(gpt2_rows, pythia_rows)["rotation"]
null = [retrieval_accuracy(gpt2_rows, pythia_rows, best_rotation, t.randperm(len(snippets), generator=generator)) for _ in range(200)]
chance = 1 / len(snippets)
print(f"Lowest-cost restart: matching cost {best_cost:.3f}, retrieval {best_retrieval:.3f}")
print(f"Retrieval of the 5 lowest-cost restarts: {[round(run[1], 3) for run in runs[:5]]}; of all 100: median {np.median([run[1] for run in runs]):.3f}")
print(f"Shuffled-pair null (200 permutations): mean {np.mean(null):.4f}, largest {max(null):.4f}; chance is {chance:.4f}")
print(f"Supervised Procrustes, told the pairs: retrieval {retrieval_accuracy(gpt2_rows, pythia_rows, supervised, identity):.3f}")
fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
ax.scatter([run[0] for run in runs], [run[1] for run in runs], s=14, color="#37688c", label="100 random restarts")
ax.axhline(retrieval_accuracy(gpt2_rows, pythia_rows, supervised, identity), color="#438579", linestyle="--", label="Supervised Procrustes (told the pairs)")
ax.axhline(max(null), color="#b64e32", linestyle=":", label="Shuffled-pair null (largest of 200)")
ax.axhline(chance, color="#777", linewidth=0.7, label="Chance")
ax.set(xlabel="Matching cost of the restart's final rotation", ylabel="Retrieval of the true pairs", title="Aligning GPT-2 to Pythia-160m without the pairing")
ax.legend(fontsize=8)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/alignment_rosetta.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The lowest-cost restart retrieves the true partner for **6.8%** of the 400 snippets. Chance is 0.25%, and the shuffled-pair null (the same rotation scored against randomly permuted partners) peaks at 1.25%, so the match is real, but a supervised Procrustes fit that is told the pairs retrieves 73.8%.
The restarts disagree: the five lowest-cost ones retrieve 6.8%, 1.8%, 4.0%, 2.0% and 1.0%, and the median over all 100 is 0.7%. Matching cost picks a good run here but doesn't rank the rest, and one restart reaches 8.7% at a higher cost.
So two models trained separately do share enough geometry for an orthogonal map to find a little of the pairing without labels, but this simple alternation finds much less than the geometry contains. Better initialization, more restarts, a better layer or more snippets are the open questions.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

- **Maps between different models.** Parts 1 to 3 align layers of *one* model, where the later layer is computed from the earlier one, so some agreement is guaranteed. The Bonus above is the only place two models meet, on a different task and with a modest result.
- **Prompts beyond templates.** The 96 final prompts come from three templates and sixteen names, in role-reversed pairs, so they are related, not independent. A name-change rate on them is a description of this family, not of indirect-object tasks in general.
- **That the transport rule is what CCA means.** Canonical regression is one explicit way to turn an alignment into an edit. Other rules from the same fit would give other edits.
- **A confidence interval.** The gray points are random draws on the same prompts, not an estimate of how the result would vary across new prompts.

## Further investigations

1. Before running anything, state which failure you expect. Then use the synthetic low-variance task to find the exact variance cutoff where the output change disappears.
2. Separate sign instability from actual loss of held-out correlation: which canonical pairs flip sign on the final prompts, and does it matter for the edit?
3. Compare two prompts with similar coordinate scores but different donor effects. What differs?
4. Repeat the Bonus with a different layer of each model, or with the whitened rather than standardized views, and see where retrieval rises or collapses. Keep a fresh evaluation set if your exploration starts choosing layers to improve the result.

## Reading

- [Raghu et al., SVCCA](https://arxiv.org/abs/1706.05806v2) and [the authors' code](https://github.com/google/svcca): variance reduction followed by canonical comparison.
- [Kornblith et al., Similarity of Neural Network Representations Revisited](https://arxiv.org/abs/1905.00414v4): CKA, and the sample-dimension failure of invertible-transform-invariant similarity measures.
- [Wang et al., Interpretability in the Wild](https://arxiv.org/abs/2211.00593): GPT-2's indirect-object task and causal circuit analysis. Our exercise borrows the task structure and studies a different question.
- [Shared Geometry As A Rosetta Stone](https://arxiv.org/abs/2610.09411): the shared-geometry claim behind the Bonus.
'''
