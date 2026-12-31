# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Find common coordinates", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Ask what alignment preserves", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Carry a real model's state to another layer", "icon": "3-circle-fill", "subtitle": "(40%)"},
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
GPT-2 completes "When Mary and John went to the store, John gave a book to" with " Mary". Swap the two names, and it says " John".

Stop both runs at layer 6, at the last word "to", and subtract one state from the other. That difference is a list of 768 numbers. Now bring it to layer 10 of Mary's sentence. There are two carriers:

- **GPT-2's own layers.** Add the difference at layer 6, and let layers 6 to 9 do their work.
- **A map that you fit.** Learn from 72 sentences how layer-6 states and layer-10 states go together, send the difference through that map, and add the result at layer 10.

With which carrier will GPT-2 more often say " John"?

- **(a)** With its own layers. The map is only an approximation of them.
- **(b)** With both about equally. A map that fits well does what the layers do.
- **(c)** With the map. It was made for exactly this trip, and the layers have other work to do.

Write your answer down. You'll measure it in Part 3.

The maps come from a family of methods that people use to compare layers, models and even brains: CCA, SVCCA, Procrustes and ridge regression. We first build them on **toy views** where we planted the shared structure ourselves, so that we know every answer and can see how the methods fool us. Then we use them on **GPT-2 small**.

In this section you will:

- whiten two views of the same examples and find the directions in which they agree (CCA);
- test what a variance cut (SVCCA), a rotation (Procrustes) and a ridge regression keep, and what they lose;
- write a hook that adds a carried difference to GPT-2's state, and count how often the answer changes;
- write the comparison of the two carriers with its random control, and run it for every source layer;
- list the other explanations of your result and test them.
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
Later lessons build on Parts 1 and 2 only. Part 3 is where the question above gets its answer.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Find common coordinates

You'll whiten two views of the same examples, find the directions in which they agree, and test the fitted directions on new examples.

> ##### Learning Objectives
>
> - Implement whitening and CCA, and understand that CCA is a singular-value decomposition of the whitened cross-covariance
> - Understand why fitted directions must stay fixed on new examples
> - Compare a paired fit with a fit on wrongly paired rows and with independent views

### 2️⃣ Ask what alignment preserves

You'll compare CCA with a fit that may only rotate, turn a CCA fit into a rule for carrying a difference from one view to the other, and test what a variance cut does to a task.

> ##### Learning Objectives
>
> - Implement orthogonal Procrustes, and compare it with CCA on a rotated and on a stretched copy
> - Implement a map that carries a difference through the first few canonical pairs, and a ridge baseline
> - Implement the KL divergence between full output distributions
> - Predict what a variance cut does to the output of a task

### 3️⃣ Carry a real model's state to another layer

You'll carry a difference between two sentences from GPT-2's layer 6 to its layer 10, once through your maps and once through the model's own layers. Then you'll try to break your own explanation of what you see.

> ##### Learning Objectives
>
> - Implement a forward hook that adds a carried difference at one position
> - Implement the comparison of two carriers, with a random control of the same length for every sentence
> - Measure where in the network the last position starts to matter
> - Understand what a good map between two layers does and doesn't tell you, and test the rival explanations

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened.

> ##### Learning Objectives
>
> - Predict what happens with more examples, another target layer, a stronger ridge penalty, unknown names and another word order
> - Name the lesson result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Align GPT-2 and Pythia-160m without being told which sentence is which, then read what this lesson doesn't show.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The lesson runs on a CPU, and uses a graphics card if there is one (about 1 GB of its memory is enough). On a laptop graphics card the whole notebook runs in about 2 minutes. On a CPU, plan about 15 minutes. The toys take seconds. Part 3 loads GPT-2 small (about 0.5 GB of weights), and the Bonus adds Pythia-160m (about 0.3 GB). The first run downloads both, at fixed revisions.
Treat the difficulty ratings and time estimates as relative: try each exercise yourself, use the hints when stuck, and read the solution when you would learn more by moving on.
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
from tqdm.auto import tqdm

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
## A first look

Before we build anything, look at the two sentences. The next cell loads GPT-2 small, prints its three best next words for each sentence, and compares the two states of the last word "to" at the input of layers 0, 6 and 10.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokenizer, model = utils.load_gpt2()
two = utils.prepare(
    model, tokenizer, utils.make_rows(utils.TRAIN_TEMPLATES[:1], [("Mary", "John")], "first look")
)
for row, logits in zip(two.rows, two.logits):
    best = logits.softmax(-1).topk(3)
    print(
        f"{row['prompt']} ...",
        ", ".join(
            f"{tokenizer.decode(int(i))!r} {float(p):.2f}"
            for p, i in zip(best.values, best.indices)
        ),
    )
print("\nThe state of the last word:")
for layer in (0, 6, 10):
    one, other = two.states[:, layer, -1]
    print(f"   layer {layer:2}: length of the state {one.norm():6.1f}, length of the difference {(one - other).norm():5.1f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">When Mary and John went to the store, John gave a book to ... ' Mary' 0.54, ' them' 0.15, ' the' 0.06
When John and Mary went to the store, Mary gave a book to ... ' John' 0.55, ' them' 0.10, ' the' 0.07

The state of the last word:
   layer  0: length of the state    4.5, length of the difference   0.0
   layer  6: length of the state   72.8, length of the difference   2.6
   layer 10: length of the state  169.8, length of the difference  53.9</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
At layer 0 the two states are the same: it is the same word at the same position. At layer 6 they differ a little, at layer 10 a lot. So somewhere between layer 6 and layer 10, a faint difference seems to grow into a big one.

How does that happen? Keep the question in mind while you build your tools.
'''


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
A toy to hold on to: two uncorrelated features, one with variance 100 and one with variance 1, become two features with variance 1. How well each of them agrees with some other quantity doesn't change.
The trap is the other end: a direction with almost no variance gets stretched just as much, so whitening can blow up noise, which is why we keep only the numerical rank.

Go deeper: [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds covariance and whitening step by step. (19.1 builds CKA, the kernel cousin of what you do here.)

Let $X\in\mathbb R^{n\times d_x}$ contain one representation per example.
Subtract the **training** mean and write $X_c=U S V^\top$. On the nonzero
singular directions, define

$$W_X=V S^{-1}\sqrt{n-1},\qquad Q_X=X_cW_X.$$

Then $Q_X^\top Q_X/(n-1)=I$. Whitening removes differences in variance scale;
it does not add information. If one feature duplicates another, keep only the
numerical rank. A constant view has no identifiable coordinate to align.

SVCCA adds a variance cut before CCA. To keep a fraction $v$ of the variance,
take the smallest $r$ such that $\sum_{i\le r}S_i^2/\sum_jS_j^2\ge v$.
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

Return the training mean `[d]`, the retained PCA basis `[d, r]`, the whitening map `[d, r]`, the variance fractions of every nonzero direction, and the retained and numerical ranks. The stub lists the keys of the dictionary. A constant matrix has nothing to whiten: raise a `ValueError`.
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
#     """Training-only centred coordinates with identity covariance on the retained rank.
#     Return a dict with the keys mean, basis, whitening, variance_fractions, retained_rank and numerical_rank.
#     """
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def svd_whitener(x: t.Tensor, variance_fraction: float = 1.0, max_rank: int | None = None) -> dict:
    """Training-only centred coordinates with identity covariance on the retained rank.
    Return a dict with the keys mean, basis, whitening, variance_fractions, retained_rank and numerical_rank.
    """
    if x.ndim != 2 or len(x) < 3 or not x.is_floating_point() or not t.isfinite(x).all():
        raise ValueError(
            "Use a finite floating [examples, features] matrix with at least three rows."
        )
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
        int(
            t.searchsorted(
                fractions.cumsum(0), t.tensor(variance_fraction, device=x.device, dtype=x.dtype)
            ).item()
        )
        + 1,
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
The third test fits two wide, independent views on few examples. Look at what it asserts: we come back to it in Part 2.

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
#     """Whiten each training view, then align by SVD of the cross-covariance.
#     Return a dict with the keys left and right (the two svd_whitener results), x_map, y_map, correlations and y_loading.
#     """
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
    """Whiten each training view, then align by SVD of the cross-covariance.
    Return a dict with the keys left and right (the two svd_whitener results), x_map, y_map, correlations and y_loading.
    """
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
    return paired_column_correlations(
        (x - fit["left"]["mean"]) @ fit["x_map"], (y - fit["right"]["mean"]) @ fit["y_map"]
    )


# END SOLUTION
# HIDE
if MAIN:
    tests.test_canonical_correlations_match_known_oracle_under_affine_maps(
        fit_cca, heldout_correlations
    )
    tests.test_heldout_direction_is_fixed_and_negative_correlation_is_visible(
        fit_cca, heldout_correlations, paired_column_correlations
    )
    tests.test_independent_high_width_views_overfit_training_and_fail_heldout(
        fit_cca, heldout_correlations
    )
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
## Three fits, and what they do on new rows

Each example below has three hidden numbers, called `shared` in the code. View X is a mixture of these numbers. View Y is another mixture of the same numbers plus noise, so we know the true correlations: 0.95, 0.60 and 0.10.
Note how the views are made. X isn't computed from Y, and Y isn't computed from X. Both come from `shared`.

We fit CCA three times:

- on **paired rows**, as it should be;
- on **shuffled rows**: the same two views, but each row of X now stands next to the wrong row of Y;
- on **independent views**, where Y has nothing to do with X.

Then we test the fitted directions on 1000 new rows. For the shuffled fit, the new rows are paired correctly.

**Make a prediction first:** the shuffled fit has learned nothing true. What will its correlations be on new, correctly paired rows: close to 0, positive or negative?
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
        ax.plot(
            range(1, 4), fit["correlations"], "o--", color=color, alpha=0.6, label=label + ": train"
        )
        ax.plot(
            range(1, 4),
            heldout_correlations(new_x, new_view, fit),
            "s-",
            color=color,
            label=label + ": new rows",
        )
        print(
            f"{label:24} train {[round(float(c), 2) for c in fit['correlations']]}  new rows {[round(float(c), 2) for c in heldout_correlations(new_x, new_view, fit)]}"
        )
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
**Question:** the shuffled fit and the independent views both have nothing true to find. Why does only one of them end up near zero on new rows?

<details><summary>Answer</summary>

The paired fit gives 0.95, 0.64 and 0.09 on its training rows and 0.95, 0.59 and 0.08 on 1000 new rows, close to the true 0.95, 0.60 and 0.10. This structure is real, and it carries over.

The shuffled fit gets 0.16, 0.08 and 0.03 on its own rows, and -0.37, -0.48 and -0.04 on new rows. It picked arbitrary mixtures of X and of Y. But X and Y really are related, so two arbitrary mixtures of them usually have *some* correlation, with either sign. That's why we keep the sign and never take absolute values.

With independent views there is no relation to stumble on: 0.03, -0.01 and 0.00 on new rows. So "wrong pairs" and "nothing shared" are two different controls.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- Whitening gives every direction the same spread, so that a loud feature doesn't drown a quiet one. CCA is then one SVD: it finds the pairs of directions in which the two views agree most.
- A fitted direction is a claim about new data. Keep it fixed, keep its sign, and test it on rows it hasn't seen.
- Two views can agree although neither was made from the other. Here both came from `shared`.

You can now find what two views share. Next: can a fit look perfect when there is nothing to share?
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

The next cell makes two views of pure, independent noise, fits CCA on 24 examples and tests the same directions on 500 new rows. It does this for several widths and five seeds.
Run it, then change `training_examples` or `widths` and see when the picture breaks.

**Make a prediction first:** the views have 4, 16 or 64 features (the second view always has three more). What is the mean of the first three training correlations at each of these widths? And what does the same fit score on the new rows?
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
        print(
            f"width {width:2}: mean of first three correlations, training {np.mean([r['train'] for r in group]):.3f}, new rows {np.mean([r['new'] for r in group]):+.3f}"
        )
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for seed in range(5):
        rows = [row for row in noise_results if row["seed"] == seed]
        ax.plot(
            widths,
            [row["train"] for row in rows],
            color="#37688c",
            alpha=0.45,
            label="Training: independent views" if seed == 0 else None,
        )
        ax.plot(
            widths,
            [row["new"] for row in rows],
            color="#b64e32",
            alpha=0.45,
            label="New rows: same fixed maps" if seed == 0 else None,
        )
    ax.axvline(training_examples - 1, color="#777", linestyle=":", label="Centred sample dimension")
    ax.axhline(0, color="#777", linewidth=0.7)
    ax.set(
        xlabel="Feature width of first view",
        ylabel="Mean of first three canonical correlations",
        ylim=(-0.2, 1.05),
        title="CCA on independent noise, 24 training examples",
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
**Question:** the views are pure noise. Why is the training correlation not just high but *exactly* 1 from width 16 on?

<details><summary>Answer</summary>

Think of each feature as a list of 24 numbers, one per example. After centring, such a list lives in a space of 23 dimensions. The 16 features of the first view span 16 of these dimensions, the 19 features of the second view span 19.
But 16 + 19 = 35, and there are only 23. So the two spans must share at least 35 - 23 = 12 dimensions, whatever the numbers are. A shared dimension is a combination of X-features that equals a combination of Y-features on all 24 examples: correlation 1.

In general, two views of ranks $r_x$ and $r_y$ share at least $r_x+r_y-(n-1)$ dimensions of the sample space. The dotted line at 23 is where one view alone can fill the whole space. We plot only the first three correlations, and they reach 1 well before that.

On 500 new rows the same directions score between -0.001 and +0.017. The training score was about the number of examples, not about the views. In Part 3 we have 72 sentences and 768 features, so we'll have to cut the views down before we use CCA.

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
#     """Translation and an orthogonal map minimizing the paired squared error on the training rows.
#     Return a dict with the keys mean_x, mean_y and rotation.
#     """
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_procrustes(x: t.Tensor, y: t.Tensor) -> dict:
    """Translation and an orthogonal map minimizing the paired squared error on the training rows.
    Return a dict with the keys mean_x, mean_y and rotation.
    """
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

**Make a prediction first:** on 500 new rows of the stretched copy, what will CCA's three correlations be, and what share of the second view's variance will Procrustes explain (its R²)?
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
        print(
            f"{label:16}{str([round(float(c), 3) for c in heldout_correlations(new_x, new_y, cca)]):>34}{float(r2):>28.3f}"
        )


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** is one of the two methods wrong about the stretched copy?

<details><summary>Answer</summary>

No, they answer different questions. CCA asks: is there a linear relation? There is, so it scores 1.0, 1.0 and 1.0. Procrustes asks: is the second view the same shape, only turned and moved? It isn't, and R² drops from 1.000 to 0.259.

Keep one thing in mind for Part 3: a rotation can't make a short difference longer.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From coordinates to a map

CCA tells us which directions of X and Y go together. We want more: given a difference between two rows of X, which difference should we expect in Y? That takes three steps.

1. Write the difference in X's canonical coordinates: $\Delta x\,A_k$, using the first $k$ pairs.
2. Predict Y's canonical coordinates. A pair with correlation $\rho_i$ predicts its partner best when we multiply by $\rho_i$. (With $\rho_i=0$ we should predict nothing.)
3. Go back from canonical coordinates to Y's own features. The loadings $D_Y=Z_Y^\top Y_c/(n-1)$ from your `fit_cca` do that.

Together:

$$\Delta y=(\Delta x\, A_k)\,\mathrm{diag}(\rho_{1:k})\,D_{Y,1:k}.$$

With all pairs, this is ordinary least-squares regression. With fewer pairs, it is a regression that may only use the best-matched directions. It is a rule for *predicting* Y. Whether it also makes a good *edit* is a separate question, and only an experiment can answer it.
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
Both fits use training rows only. With a penalty of exactly 0, use a least-squares solver that can handle missing rank, such as `t.linalg.lstsq` with `driver="gelsd"`.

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
def cca_difference_transport(
    delta_x: t.Tensor, fit: dict, components: int | None = None
) -> t.Tensor:
    """Predict a target difference from a source difference through a truncated canonical regression map.

    This is a specified linear transport rule, not a causal conclusion from CCA.
    """
    count = len(fit["correlations"]) if components is None else components
    if not 0 <= count <= len(fit["correlations"]):
        raise ValueError("Transport rank must fit the learned coordinates.")
    return ((delta_x @ fit["x_map"][:, :count]) * fit["correlations"][:count]) @ fit["y_loading"][
        :count
    ]


# END SOLUTION


# EXERCISE
# def fit_ridge_transport(x: t.Tensor, y: t.Tensor, ridge: float = 1e-3) -> dict:
#     """Linear prediction of y from x with an unpenalized intercept, learned from the training rows.
#     Return a dict with the keys mean_x, mean_y and weights.
#     """
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_ridge_transport(x: t.Tensor, y: t.Tensor, ridge: float = 1e-3) -> dict:
    """Linear prediction of y from x with an unpenalized intercept, learned from the training rows.
    Return a dict with the keys mean_x, mean_y and weights.
    """
    if len(x) != len(y) or ridge < 0:
        raise ValueError("Use paired training rows and a nonnegative ridge.")
    mx = x.mean(0)
    my = y.mean(0)
    xc = x - mx
    yc = y - my
    if ridge == 0:
        weights = t.linalg.lstsq(
            xc, yc, driver="gelsd" if x.device.type == "cpu" else "gels"
        ).solution
    else:
        # Dual form avoids a feature-by-feature matrix when examples are scarce.
        weights = xc.T @ t.linalg.solve(
            xc @ xc.T + ridge * t.eye(len(x), device=x.device, dtype=x.dtype), yc
        )
    return {"mean_x": mx, "mean_y": my, "weights": weights}


# END SOLUTION
# HIDE
if MAIN:
    tests.test_canonical_transport_equals_exact_linear_map_and_zero_rank_noop(
        fit_cca, cca_difference_transport
    )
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
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

How far is an edited run's output from the output we wanted? Return `KL(target || actual)` for each row of two `[examples, vocabulary]` logit matrices. Use every vocabulary token, and compute the log probabilities in a stable way.
(Go deeper: [0.7 Foundations Toolkit, Part 1](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds KL from entropy and cross-entropy.)

<details><summary>Hint - the direction and the stable form</summary>

Which PyTorch function turns logits into log probabilities without computing the probabilities first? And which of the two distributions gives the weights of the sum? Swapping the arguments changes the answer.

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
## Try it yourself - what does a variance cut do to a task?

Here is a toy with a task. The source has three coordinates with very different spreads: 10, 2 and 0.01. The target is a rotated copy of the source. The task's output is a probability that depends on the third coordinate only.

We take two rows, a **receiver** and a **donor**, that differ only in this third coordinate. We carry their difference to the target with your CCA map, once with every direction and once with SVCCA's 99% variance cut, and read the output. The real donor, no edit, and a map of rank 0 stand next to them.

**Make a prediction first:** without an edit the output is 0.27, and with the real donor it is 0.73. What does it become with the full map, and with the map that keeps 99% of the variance?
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
    axes[0].bar(
        range(1, 4), full_fit["left"]["variance_fractions"], color=["#37688c", "#37688c", "#b64e32"]
    )
    axes[0].set(
        xlabel="Principal component",
        ylabel="Fraction of input variance",
        yscale="log",
        xticks=[1, 2, 3],
        title="Variance of the source's three directions",
    )
    axes[1].bar(range(len(values)), values, color=["#999", "#37688c", "#b64e32", "#999", "#438579"])
    axes[1].set_xticks(range(len(values)), changes.keys(), rotation=25, ha="right")
    axes[1].set(
        ylabel="Target output probability",
        ylim=(0, 1),
        title="Output after each edit",
    )
    plt.show()
    print(
        "Output probability by condition:",
        {name: round(value, 3) for name, value in zip(changes, values)},
    )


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
**Question:** the cut threw away less than 1% of the variance. Why does it cost the whole effect? Set `causal_scale` to 0.5, then to 2, and see when the effect comes back.

<details><summary>Answer</summary>

The full map moves the output from 0.269 to 0.731, exactly like the real donor. With the 99% cut it stays at 0.269, as with no edit at all. The third direction holds a tiny share of the variance (the red bar; the axis is logarithmic), so the cut removes it first. But it is the only direction the output reads.

"Keeps 99% of the variance" is a statement about spread. It says nothing about what the rest of the network uses. In a real network you don't know in advance which directions are small but important.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- With few examples and many features, CCA finds correlations of exactly 1 in the training rows, whatever the data are. Count dimensions before you celebrate, and test on new rows.
- Procrustes may only rotate. If one view is a stretched copy of the other, CCA finds the match and Procrustes can't.
- SVCCA keeps the directions with the most variance. The direction that decides the task can be a small one, and then the cut throws it away.
- A good alignment score doesn't tell you that an edit works. For that, carry a difference across the map and look at the output.

That last test is what we do next, in a real network.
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
*Later lessons need only Parts 1 and 2. The question at the top of this page gets its answer here.*

## Which name repeats?

> When Mary and John went to the store, John gave a book to **Mary**
>
> When John and Mary went to the store, Mary gave a book to **John**

Both sentences hold the same two names. What differs is **which name repeats**, and GPT-2 answers with the name that doesn't. (The order of the two names differs too. Keep that in mind for the quiz.)
This is the indirect-object task from [1.4.1] and [Wang et al.](https://arxiv.org/abs/2211.00593). We call the second sentence the **donor** of the first, and the other way round.
For each sentence, the **original name** is the right answer, the name that doesn't repeat. The **other name** is the one that repeats. In the donor the roles are swapped, so there the other name is right.

We only touch the last position, the word "to", because that's where GPT-2 has to produce the name. "Layer 6" means the state that enters block 6, counting from 0. Let $x$ be the last position's state at layer 6, and $y$ the same position's state at layer 10.
You'll fit a map $M$ from $x$ to $y$ on 72 training sentences. Then you take a new sentence, subtract its $x$ from its donor's $x$, carry the difference across, and add it at layer 10:

$$y' = y + (x_{\text{donor}} - x)\,M.$$

Is that a good edit? For comparison we also put the donor's real layer-10 state in, at the same position. We call that the **donor at layer 10**. It is a reference, not a perfect score: all the earlier words still come from the original sentence.

Before you change anything, check that the model does the task at all. If it didn't, a changed answer would mean nothing. The next cell counts how often GPT-2 says the right name.

We test on sentences that no map was fitted on, in three groups:

| Group | Sentences | Names | Pairs |
|---|---|---|---|
| familiar pairs | 72 | in the training set | in the training set |
| new pairs | 72 | in the training set | never together in training |
| new names | 48 | not in the training set | new |
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train = utils.prepare(
    model,
    tokenizer,
    utils.make_rows(utils.TRAIN_TEMPLATES, utils.ring(utils.FAMILIAR_NAMES), "training"),
)
familiar = utils.prepare(
    model,
    tokenizer,
    utils.make_rows(utils.CHECK_TEMPLATES, utils.ring(utils.FAMILIAR_NAMES), "familiar pairs")
    + utils.make_rows(utils.CHECK_TEMPLATES, utils.ring(utils.FAMILIAR_NAMES, step=5), "new pairs"),
)
unfamiliar = utils.prepare(
    model,
    tokenizer,
    utils.make_rows(utils.CHECK_TEMPLATES, utils.ring(utils.NEW_NAMES), "new names"),
)
for prompts in (train, familiar, unfamiliar):
    for group in dict.fromkeys(prompts.group):
        rows = np.flatnonzero(prompts.group == group)
        right = int((prompts.logits.argmax(-1) == prompts.original_ids)[rows].sum())
        print(f"{group}: {len(rows)} sentences, and GPT-2 says the right name on {right} of them")
        print(f"    {prompts.rows[rows[0]]['prompt']} ...")
        print(f"    its donor: {prompts.rows[prompts.donors[rows[0]]]['prompt']} ...")
print("states:", tuple(familiar.states.shape), "= [sentence, layer, position, width]")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Provided code

`utils.prepare` runs the sentences once and keeps the state at every block input and every position.
`utils.run_with_hook(model, batches, layer, make_hook)` runs them again with a hook on the input of one block, and returns the answer logits. `utils.replace_hook(state)` is such a hook: it puts `state` in place of the last position's input. We use it for the donor at layer 10. Read both, they are short.
Everything that decides a result is yours to write.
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
> You should spend up to 15 minutes on this exercise.
> ```

`utils.replace_hook` puts a state *in place of* the input. Yours takes a **difference**, carries it across a map and *adds* it. Write `transport_hook(mapping, delta)`, which returns a forward pre-hook for a block.
For each row, the hook adds `delta[row] @ mapping` to the block's input at the last position. It leaves every other position alone, and it doesn't change the input tensor it was given.

<details><summary>Hint - what a pre-hook receives and returns</summary>

A forward pre-hook is called as `hook(module, args)` and may return a new tuple of arguments. `args[0]` is the `[batch, position, width]` input. What must come back in the tuple, besides your changed input?
The input tensor is the very one the previous block produced, and other code may be holding it. How do you edit it without changing theirs?
The sum has to be cast back to the input's dtype.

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
### Exercise - did the answer change?

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

You need two measurements, a strict one and a sensitive one.

- `name_change_rate(logits, name_ids)` is the share of rows whose winner over the **whole vocabulary** is that row's name. If " the" beats both names, that's no success. Return a `float`, and raise a `ValueError` unless there is exactly one id per row.
- `name_score(logits, other_ids, original_ids)` is, for each row, the logit of the other name minus the logit of the original name. This is the logit difference from [1.4.1]. It moves even when no winner changes.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def name_change_rate(logits: t.Tensor, name_ids: t.Tensor) -> float:
#     """Share of rows whose whole-vocabulary winner is the row's own requested name token."""
#     raise NotImplementedError()


# def name_score(logits: t.Tensor, other_ids: t.Tensor, original_ids: t.Tensor) -> t.Tensor:
#     """For each row, the logit of the other name minus the logit of the original name."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def name_change_rate(logits: t.Tensor, name_ids: t.Tensor) -> float:
    """Share of rows whose whole-vocabulary winner is the row's own requested name token."""
    if logits.ndim != 2 or name_ids.shape != (len(logits),):
        raise ValueError("Use [rows, vocabulary] logits and exactly one name id per row.")
    return float(logits.argmax(-1).eq(name_ids.to(logits.device)).float().mean())


def name_score(logits: t.Tensor, other_ids: t.Tensor, original_ids: t.Tensor) -> t.Tensor:
    """For each row, the logit of the other name minus the logit of the original name."""
    rows = t.arange(len(logits))
    return logits[rows, other_ids] - logits[rows, original_ids]
# END SOLUTION
# HIDE
if MAIN:
    tests.test_name_change_rate_uses_the_whole_vocabulary(name_change_rate)
    tests.test_name_score_is_other_minus_original(name_score)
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
## First look: can a map change GPT-2's answer?

We fit your four maps from layer 6 to layer 10 on the 72 training sentences: ridge, CCA with 16 pairs (after a cap of 32 principal components in each view, because of the sample-size trap in Part 2), SVCCA with its 99% variance cut, and Procrustes.
A fifth map is ridge fitted with the layer-10 rows in the wrong order. We also draw random edits that are exactly as long as ridge's.

One sentence first, then all 144 sentences with familiar names.

**Make a prediction first:** you know from Part 2 what a rotation can't do and what a variance cut can lose. Which of the four maps do you expect to change the most answers, and which the fewest?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

learner = SimpleNamespace(
    svd_whitener=svd_whitener,
    fit_cca=fit_cca,
    fit_procrustes=fit_procrustes,
    cca_difference_transport=cca_difference_transport,
    fit_ridge_transport=fit_ridge_transport,
    transport_hook=transport_hook,
    distribution_kl=distribution_kl,
    name_change_rate=name_change_rate,
    name_score=name_score,
)
SOURCE, TARGET = 6, 10
# the last position's states, [sentence, layer, width]
last_train, last = train.states[:, :, -1].double(), familiar.states[:, :, -1].double()
as_it_is = t.eye(768, dtype=t.float64)  # the map that changes nothing


def difference_at(layer, prompts=familiar):
    """The donor's state minus the sentence's own state, at the last position."""
    states = prompts.states[:, layer, -1].double()
    return states[prompts.donors] - states


def add_at(layer, edit, prompts=familiar):
    """Answer logits when your hook adds `edit` (one row per sentence) at the last position of `layer`."""

    def make_hook(start, stop):
        return transport_hook(as_it_is, edit[start:stop])

    return utils.run_with_hook(model, prompts.batches, layer, make_hook)


def donor_at(layer, prompts=familiar):
    """Answer logits when the last position holds the donor's state at `layer`."""
    states = prompts.states[prompts.donors, layer, -1]
    return utils.run_with_hook(
        model, prompts.batches, layer, lambda start, stop: utils.replace_hook(states[start:stop])
    )


def wins(logits, prompts=familiar):
    """On how many sentences the other name wins."""
    return round(len(prompts.rows) * name_change_rate(logits, prompts.other_ids))


maps = utils.fit_maps(learner, last_train[:, SOURCE], last_train[:, TARGET])
difference, donor_change = difference_at(SOURCE), difference_at(TARGET)
edits = {name: difference @ mapping for name, mapping in maps.items()}
edits["random, ridge's size"] = utils.same_size_noise(edits["ridge"], seed=0)
donor_logits = donor_at(TARGET)
runs = {"unchanged": familiar.logits}
runs |= {name: add_at(TARGET, edit) for name, edit in edits.items()}
runs["donor at layer 10"] = donor_logits
sizes = {name: float(edit.norm(dim=-1).mean()) for name, edit in edits.items()}
sizes |= {"unchanged": 0.0, "donor at layer 10": float(donor_change.norm(dim=-1).mean())}

random_wins = [
    wins(add_at(TARGET, utils.same_size_noise(edits["ridge"], seed))) for seed in (1, 2, 3)
]
spread = last_train[:, SOURCE] - last_train[:, SOURCE].mean(0)
swap = (last_train[train.donors, SOURCE] - last_train[:, SOURCE]) / 2
utils.print_one_sentence(tokenizer, runs, familiar)
print("\nThe first sentence whose answer the ridge map changes:")
changed = runs["ridge"].argmax(-1) == familiar.other_ids
utils.print_one_sentence(tokenizer, runs, familiar, int(changed.int().argmax()))
print(f"\nThe difference at layer 6 has length {float(difference.norm(dim=-1).mean()):.1f}.")
print(f"A training state is {float(spread.norm(dim=-1).mean()):.1f} away from the mean state.")
print(f"Swapping the names makes up {float(swap.square().sum() / spread.square().sum()):.1%} of the variance.")
utils.print_maps(runs, sizes, familiar, donor_logits, learner)
print("   three more random draws:", random_wins, "wins")
utils.plot_maps(runs, sizes, familiar, learner)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/alignment_real_maps.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** two of your four maps hardly change any answer. Look at the lengths of their edits. Which two facts from Part 2 are at work?

<details><summary>Answer</summary>

**A rotation keeps lengths, and a variance cut removes quiet directions.** The difference between a sentence and its donor is faint at layer 6: its length is 2.3, while a training state is about 18 away from the mean. Swapping the names makes up only 0.5% of the variance.
For Procrustes we first cut both layers to 16 principal components. That already shortens the difference to 1.5, and a rotation can't make it longer again. SVCCA's cut at 99% drops most of the quiet directions, and its edit is four times shorter than ridge's. This is the toy from Part 2 again, now in a real network.

Ridge and CCA may stretch. Ridge makes an edit of length 43. The other name now wins on 27 sentences instead of 0, and the name score rises from -3.54 to -1.02, about two thirds of the donor's effect. CCA with its 16 pairs raises it to -2.36, and wins 3 sentences. Random edits of ridge's length win none, and neither does ridge fitted on wrong rows.

</details>

The ridge map takes a faint difference at layer 6 and turns it into an edit that changes GPT-2's answer. So it is tempting to say: *the map has learned what GPT-2's layers 6 to 9 do.*

How would you check that?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The other carrier

There is a second way to bring the difference from layer 6 to layer 10, and you don't have to fit anything. Add it at layer 6, and let GPT-2's own blocks 6, 7, 8 and 9 carry it.

```
the map            difference at layer 6  ──►  M  ─────────────────────►  add at layer 10  ──►  blocks 10, 11  ──►  answer
GPT-2's layers     difference at layer 6  ──►  add at layer 6  ──►  blocks 6, 7, 8, 9  ──►  blocks 10, 11  ──►  answer
```

If the map imitates these blocks, the two routes should give similar answers, with the real blocks a little better. This is the control that the first table was missing.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compare the two carriers

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Write the whole comparison for one source layer. `compare_carriers` receives

- `run(layer, make_hook)`: runs all sentences with a hook on the input of block `layer`, and returns the logits. `make_hook(start, stop)` must return the hook for sentences `start` to `stop`;
- `states`, the last position's states `[sentence, layer, width]`, and `donors`, the index of each sentence's donor;
- `mapping` `[width, width]`, `source_layer`, `target_layer`, and a random `generator`.

Return a dictionary with three sets of logits:

1. `"own layers"`: the difference is added at the source layer, as it is;
2. `"map"`: the difference is carried by `mapping` and added at the target layer;
3. `"random"`: a random direction for every sentence, exactly as long as *that sentence's* mapped edit, added at the target layer.

<details><summary>Hint - one hook is enough</summary>

`transport_hook` can do all three. Which mapping leaves a difference as it is?

</details>

<details><summary>Hint - the length of the random edit</summary>

A Gaussian vector has its own length. What do you have to divide by first? And should there be one length for the whole batch, or one per row?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def compare_carriers(
#     run,
#     states: t.Tensor,
#     donors: t.Tensor,
#     mapping: t.Tensor,
#     source_layer: int,
#     target_layer: int,
#     generator: t.Generator,
# ) -> dict[str, t.Tensor]:
#     """Answer logits for the difference carried by the model's own layers, by the map, and for a random edit."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def compare_carriers(
    run,
    states: t.Tensor,
    donors: t.Tensor,
    mapping: t.Tensor,
    source_layer: int,
    target_layer: int,
    generator: t.Generator,
) -> dict[str, t.Tensor]:
    """Answer logits for the difference carried by the model's own layers, by the map, and for a random edit."""
    difference = states[donors, source_layer] - states[:, source_layer]
    edit = difference @ mapping
    noise = t.randn(edit.shape, generator=generator, dtype=edit.dtype)
    noise = noise / noise.norm(dim=-1, keepdim=True) * edit.norm(dim=-1, keepdim=True)
    as_it_is = t.eye(states.shape[-1], dtype=states.dtype)
    keep = lambda start, stop: transport_hook(as_it_is, difference[start:stop])
    carry = lambda start, stop: transport_hook(mapping, difference[start:stop])
    push = lambda start, stop: transport_hook(as_it_is, noise[start:stop])
    return {
        "own layers": run(source_layer, keep),
        "map": run(target_layer, carry),
        "random": run(target_layer, push),
    }


# END SOLUTION
# HIDE
if MAIN:
    tests.test_compare_carriers_uses_the_right_layer_direction_and_length(compare_carriers)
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
## Signature result: two carriers, eleven source layers

Now run your comparison for every source layer from 0 to 9, always with layer 10 as the target. At each source layer we fit a new ridge map and a new CCA map. At layer 10 itself there is nothing left to carry, so adding the difference there gives the donor at layer 10.

**Make a prediction first:** sketch two curves over the source layer 0 to 10, one for GPT-2's own layers and one for the ridge map. The height is the number of sentences (of 144) where the other name wins. Where do the curves start, where do they end, and which one is higher in between? (At layer 0, what is the difference between the two states of the last word "to"?)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def run_familiar(layer, make_hook):
    return utils.run_with_hook(model, familiar.batches, layer, make_hook)


def change(logits, prompts=familiar):
    """The change of the name score against no edit, one number per sentence."""
    ids = prompts.other_ids, prompts.original_ids
    return name_score(logits, *ids) - name_score(prompts.logits, *ids)


sweep = []
for source in tqdm(range(TARGET), desc="source layer"):
    x, y = last_train[:, source], last_train[:, TARGET]
    ridge_map = fit_ridge_transport(x, y, utils.RIDGE)["weights"]
    generator = t.Generator().manual_seed(source)
    logits = compare_carriers(
        run_familiar, last, familiar.donors, ridge_map, source, TARGET, generator
    )
    logits = {"own": logits["own layers"], "ridge": logits["map"], "random": logits["random"]}
    # at layer 0 the last word's state is the same in every sentence of one length: CCA has almost nothing to fit
    if source > 0:
        logits["cca"] = add_at(TARGET, difference_at(source) @ utils.fit_cca_map(learner, x, y))
    for carrier, values in logits.items():
        sweep.append(
            {"source": source, "carrier": carrier, "wins": wins(values), "change": change(values)}
        )
sweep.append(
    {"source": TARGET, "carrier": "own", "wins": wins(donor_logits), "change": change(donor_logits)}
)
utils.print_sweep(sweep, familiar)
utils.plot_two_carriers(sweep, familiar, learner)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/alignment_two_carriers.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">source layer             GPT-2's own layers                    ridge map                      CCA map                       random
0                 0 wins +0.00 (+0.00, +0.00)    0 wins +0.00 (+0.00, +0.00)                            -                 0 wins +0.00
1                 0 wins -0.00 (-0.00, -0.00)   18 wins +1.86 (+1.39, +2.31)                18 wins +2.03                 0 wins +0.08
2                 0 wins -0.00 (-0.00, +0.00)   24 wins +2.21 (+1.74, +2.67)                15 wins +1.81                 0 wins +0.05
3                 0 wins -0.00 (-0.01, +0.00)   32 wins +2.60 (+2.07, +3.13)                16 wins +1.83                 0 wins +0.07
4                 0 wins -0.00 (-0.00, +0.00)   33 wins +2.47 (+1.98, +2.96)                11 wins +1.45                 1 wins +0.08
5                 0 wins -0.00 (-0.01, +0.00)   24 wins +2.34 (+1.88, +2.77)                 1 wins +1.21                 0 wins +0.01
6                 0 wins +0.00 (-0.00, +0.01)   27 wins +2.52 (+2.05, +2.98)                 3 wins +1.17                 1 wins +0.07
7                 0 wins +0.02 (+0.01, +0.04)   36 wins +2.78 (+2.28, +3.27)                 3 wins +1.27                 0 wins +0.12
8                 0 wins +0.78 (+0.61, +0.95)   53 wins +3.27 (+2.72, +3.82)                20 wins +1.88                 0 wins +0.10
9                13 wins +1.84 (+1.45, +2.21)   59 wins +3.39 (+2.83, +3.91)                19 wins +1.94                 0 wins +0.10
10               83 wins +3.80 (+3.15, +4.39)                            -                            -                            -
The second number is the mean change of the name score, with a 95% interval over name pairs.</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Mind the sizes. The figure compares the two carriers as they are, not at the same length. From layer 6, the map's edit is about 19 times as long as the difference that GPT-2's own layers get (42.7 against 2.3). We come back to this below.

**Question:** the map was fitted to connect layer 6 with layer 10. The real connection between them is blocks 6 to 9. Where do your two curves differ, and how can that be?

<details><summary>Answer</summary>

The two curves part at source layer 1 and stay apart. The map doesn't do what the layers do.

Follow the red line. Up to source layer 7, GPT-2's own layers do nothing with the difference: the other name never wins, and the name score moves by 0.02 at most. Only at layers 8 and 9 does the last position's state begin to matter. At layer 10 it holds the whole effect of the donor.

Now the green line. From source layer 1 on, the ridge map raises the name score by 1.9 to 3.4, and the other name wins on 18 to 59 sentences. The CCA map raises it by 1.2 to 2.0. Random edits of ridge's length win 0 or 1. At layer 0 both carriers do nothing, because there the difference is zero: the last word is "to" in both sentences.

So the map found something in the layer-6 state that GPT-2 doesn't use for its answer: a faint trace of the names in the sentence. Layer 10 holds the answer to that same sentence. Both come from the same words, and so one predicts the other. That is how X and Y were related in Part 1. A good fit can't tell this apart from "layer 6 feeds layer 10". Your second carrier can.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## So where does layer 10 get the name?

**Question:** you know what happens when only the *last* position of a sentence gets its donor's layer-6 state. Now do the opposite: give the sentence its donor's layer-6 states at *every position except the last*. On how many of the 144 sentences does the other name win? You can work this out without running anything.

<details><summary>Hint</summary>

Take Mary's sentence and John's sentence. In the first experiment, the network holds Mary's earlier words and John's last word. What does it hold in the second experiment, if you start from John's sentence?

</details>

<details><summary>Answer</summary>

On 142 sentences, exactly as often as GPT-2 gives the right name with no edit.

Each run is a mix: the earlier words of one sentence, the last word of the other. You already know what such a mix says. With Mary's earlier words and John's last word, GPT-2 still says Mary: the answer follows the earlier words. So when John's sentence gets Mary's earlier words, GPT-2 says Mary.

So whatever layer 10 knows about the names, it collected after layer 6 from the *earlier* positions. In [1.4.1] you met the attention heads that do this, in layers 7 to 9 (S-inhibition heads and name movers). Your map never looked at those positions.

This isn't new evidence for our story. It is the same experiment, seen from the other sentence, and the two numbers must agree.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

donor_states = familiar.states[familiar.donors, SOURCE]


def earlier_positions_hook(start, stop):
    def hook(module, args):
        changed = args[0].clone()
        changed[:, :-1] = donor_states[start:stop, :-1].to(changed)
        return (changed, *args[1:])

    return hook


earlier_logits = run_familiar(SOURCE, earlier_positions_hook)
original_rate = name_change_rate(familiar.logits, familiar.original_ids)
print(f"GPT-2 gives the original name, nothing changed:            {round(144 * original_rate)}/144")
print(f"GPT-2 gives the other name, earlier positions from donor:  {wins(earlier_logits)}/144")

# What arrives at layer 10? Compare each carrier's change of the last position's state there with the donor's.
with_own_layers = utils.state_after_hook(
    model,
    familiar.batches,
    SOURCE,
    lambda start, stop: transport_hook(as_it_is, difference[start:stop]),
    TARGET,
)
arrived = {
    "GPT-2's own layers": with_own_layers - last[:, TARGET],
    "ridge map": edits["ridge"],
    "donor at layer 10": donor_change,
}
print("\nChange of the last position's state at layer 10:")
for name, moved in arrived.items():
    share = ((moved * donor_change).sum(-1) / donor_change.square().sum(-1)).mean()
    print(f"   {name:20} length {moved.norm(dim=-1).mean():5.1f}, share of the donor's change {share:.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">GPT-2 gives the original name, nothing changed:            142/144
GPT-2 gives the other name, earlier positions from donor:  142/144

Change of the last position's state at layer 10:
   GPT-2's own layers   length   2.4, share of the donor's change 0.00
   ridge map            length  42.7, share of the donor's change 0.66
   donor at layer 10    length  56.0, share of the donor's change 1.00</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The last three lines ask the same question without looking at any answer. The *share* says how much of the donor's change is contained in a change: 1 is all of it, 0 is none.

GPT-2's own layers deliver a change of length 2.4, about as small as what we put in (2.3), and its share is 0.00. The map delivers a change of length 43 that contains two thirds of the donor's.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try to break it

So here is our explanation. Layer 6 and layer 10 both know something about the same sentence. That is why a map can predict one from the other. But layer 10 doesn't get its knowledge *from* layer 6's last position.

Before you believe that, try to break it. Here are four other stories about the map's success:

1. **Too quiet.** GPT-2's layers would use the difference at layer 6, if only it were as large as the map's edit.
2. **Any push.** Any edit of that length at layer 10 upsets the answer.
3. **Names in general.** The map writes something like "say another name", whatever pair the difference comes from.
4. **A list of pairs.** The map has memorised the twelve training pairs, and that's all.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - four rivals, four experiments

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise. It needs no code.
> ```

For each story, write down one experiment, what the story predicts, and what our explanation predicts. A good experiment is one where the two predictions differ. Then compare with ours.

<details><summary>Solution</summary>

| Story | Experiment | The story predicts | We predict |
|---|---|---|---|
| Too quiet | Multiply the layer-6 difference until it is as long as the map's edit, and add it at layer 6. Next to it, random edits of the same length at layer 6 | the other name wins about as often as with the map, and random edits don't do that | no more than random edits do |
| Any push | Random edits of the same length at layer 10 | about as often as with the map | as often as with no edit |
| Names in general | Carry the difference of *another* pair through the same map, in the same kind of sentence, at the same length | about as often as with the map | as often as with no edit |
| A list of pairs | Look at the new pairs alone: familiar names that never met in training | no change on new pairs | the map works on new pairs too |

None of these can prove our explanation. Each one can only remove a rival.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You've already run the second experiment. The next cell runs the other three.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

edit = edits["ridge"]
length = edit.norm(dim=-1, keepdim=True)
# 1. the layer-6 difference as long as the map's edit, and random edits of that length, at layer 6
loud = difference / difference.norm(dim=-1, keepdim=True) * length
random_early = [add_at(SOURCE, utils.same_size_noise(edit, seed)) for seed in range(4)]
# 3. another pair's edit: same kind of sentence, same order, no name in common, same length
borrowed = edit[utils.another_pair(familiar.rows)]
borrowed = borrowed / borrowed.norm(dim=-1, keepdim=True) * length
rivals = {
    "unchanged": familiar.logits,
    "own layers": add_at(SOURCE, difference),
    "own layers, turned up": add_at(SOURCE, loud),
    "random at layer 6": random_early[0],
    "random at layer 10": runs["random, ridge's size"],
    "another pair's edit": add_at(TARGET, borrowed),
    "map": runs["ridge"],
    "donor at layer 10": donor_logits,
}
# 4. the same map, one group at a time, and on names that no training sentence held
difference_new = difference_at(SOURCE, unfamiliar)
edit_new = difference_new @ maps["ridge"]
rivals_new = {
    "unchanged": unfamiliar.logits,
    "own layers": add_at(SOURCE, difference_new, unfamiliar),
    "random at layer 10": add_at(TARGET, utils.same_size_noise(edit_new, 0), unfamiliar),
    "map": add_at(TARGET, edit_new, unfamiliar),
    "donor at layer 10": donor_at(TARGET, unfamiliar),
}
times = float((length[:, 0] / difference.norm(dim=-1)).mean())
print(f"The layer-6 difference was turned up {times:.0f} times.")
utils.print_groups(rivals, familiar, learner)
utils.print_groups(rivals_new, unfamiliar, learner)

# "Too quiet": does the turned-up difference do more than random edits of its length, at the same place?
turned_up = change(rivals["own layers, turned up"])
at_random = t.stack([change(logits) for logits in random_early])
gap = turned_up - at_random.mean(0)
low, high = utils.pair_interval(gap, familiar.rows)
print("\nAdded at layer 6, all 144 sentences, change of the name score (and wins of the other name):")
print(f"   turned-up difference     {turned_up.mean():+.2f} ({wins(rivals['own layers, turned up'])})")
for one_change, logits in zip(at_random, random_early):
    print(f"   random edit, same length {one_change.mean():+.2f} ({wins(logits)})")
print(f"   turned-up minus random   {gap.mean():+.2f}, 95% interval over name pairs ({low:+.2f}, {high:+.2f})")
utils.plot_rivals(rivals, familiar, rivals_new, unfamiliar, learner)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/alignment_rivals.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">The layer-6 difference was turned up 19 times.
                              wins:  other  original    probability:  other  original   name score  KL from donor at 10
familiar pairs (72 sentences)
   unchanged                             0        72                   0.03      0.63        -3.46                 0.89
   own layers                            0        72                   0.03      0.63        -3.46                 0.89
   own layers, turned up                 3        61                   0.06      0.44        -2.19                 0.66
   random at layer 6                     2        64                   0.07      0.45        -2.22                 0.60
   random at layer 10                    0        72                   0.03      0.57        -3.39                 0.86
   another pair's edit                   1        68                   0.03      0.53        -3.53                 0.97
   map                                  21        48                   0.15      0.32        -0.76                 0.13
   donor at layer 10                    45        26                   0.26      0.21        +0.25                 0.00
new pairs (72 sentences)
   unchanged                             0        70                   0.02      0.62        -3.62                 0.92
   own layers                            0        70                   0.02      0.62        -3.62                 0.92
   own layers, turned up                 0        62                   0.05      0.44        -2.35                 0.63
   random at layer 6                     2        65                   0.05      0.44        -2.43                 0.61
   random at layer 10                    0        68                   0.02      0.55        -3.51                 0.87
   another pair's edit                   0        68                   0.03      0.53        -3.75                 1.04
   map                                   6        61                   0.10      0.35        -1.29                 0.21
   donor at layer 10                    38        30                   0.24      0.18        +0.27                 0.00
                              wins:  other  original    probability:  other  original   name score  KL from donor at 10
new names (48 sentences)
   unchanged                             0        48                   0.02      0.68        -4.22                 1.33
   own layers                            0        48                   0.02      0.69        -4.21                 1.32
   random at layer 10                    0        47                   0.01      0.61        -4.09                 1.28
   map                                   0        46                   0.03      0.49        -3.06                 0.82
   donor at layer 10                    37         8                   0.28      0.15        +0.72                 0.00

Added at layer 6, all 144 sentences, change of the name score (and wins of the other name):
   turned-up difference     +1.27 (3)
   random edit, same length +1.21 (4)
   random edit, same length +1.18 (5)
   random edit, same length +1.16 (2)
   random edit, same length +1.15 (1)
   turned-up minus random   +0.09, 95% interval over name pairs (-0.04, +0.22)</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** which of the four stories survive? And look at the new names: compare the name score, the two probabilities and the number of wins. What did the map do there?

<details><summary>Answer</summary>

- **Too quiet** is out, and the random edits are what decides it. Turned up 19 times, the difference does raise the name score at layer 6, by 1.27. That looks like a success until you see that random edits of this length raise it by 1.15 to 1.21. The gap is +0.09, with an interval from -0.04 to +0.22. Any big push at layer 6 makes GPT-2 less sure of the original name.
- **Any push** is out. Random edits of the same length at layer 10 win no sentence.
- **Names in general** is out. The edit made for another pair wins 1 sentence, and the name score doesn't rise.
- **A list of pairs** is out, but look at both measurements. On pairs that never met in training, the map raises the name score by 2.3, nearly as much as on familiar pairs (2.7). But the other name wins only 6 times, against 21. The map works on new pairs, and it works better on pairs that it has seen.

On the **new names** the map does something in between. The name score rises by 1.2, and the KL from the donor falls from 1.33 to 0.82. A random edit hardly moves either. But the other name never wins, and with the donor it wins 37 times.
The probabilities show why: the original name drops from 0.68 to 0.49, and the other name hardly gains, from 0.02 to 0.03. The map takes something away from the original name, but it doesn't write the other one.

So "closer to the donor's output" and "says the other name" are different things, and you need both measurements.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a map that never sees layer 6

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

If layer 6 only tells the map which sentence it is looking at, then we can throw layer 6 away and *tell* the map instead.

Write `name_table(rows, names)`. Each row of the table describes one sentence with zeros and ones: the first `len(names)` columns say which name is the original one (`row["original"]`), the last `len(names)` columns say which one is the other name (`row["other"]`). A name that isn't in `names` gets no 1 at all.
Then your own ridge regression can fit a map from this table to layer 10, exactly as it did from layer 6.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def name_table(rows: list[dict], names: list[str]) -> t.Tensor:
#     """`[sentence, 2 * names]` zeros and ones (float64): which name is the original one, then which one is the other."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def name_table(rows: list[dict], names: list[str]) -> t.Tensor:
    """`[sentence, 2 * names]` zeros and ones (float64): which name is the original one, then which one is the other."""
    original = t.tensor([[row["original"] == name for name in names] for row in rows])
    other = t.tensor([[row["other"] == name for name in names] for row in rows])
    return t.cat([original, other], dim=1).double()


# END SOLUTION
# HIDE
if MAIN:
    tests.test_name_table_marks_both_names_and_ignores_strangers(name_table)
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
**Make a prediction first:** the table has 24 columns of zeros and ones. Layer 6 has 768 numbers from a trained network. On the 72 *new pairs*, does the table's map change more answers than the layer-6 map, about as many, or fewer?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

names = list(utils.FAMILIAR_NAMES)
table_fit = fit_ridge_transport(name_table(train.rows, names), last_train[:, TARGET], utils.RIDGE)
table_map = table_fit["weights"]
table = name_table(familiar.rows, names)
print("sentence 0:", familiar.rows[0]["prompt"], "...")
print("   its row of the table:", table[0].int().tolist())
table_logits = add_at(TARGET, (table[familiar.donors] - table) @ table_map)
compared = {
    "unchanged": familiar.logits,
    "own layers": rivals["own layers"],
    "map from layer 6": runs["ridge"],
    "map from the name table": table_logits,
    "donor at layer 10": donor_logits,
}
utils.print_groups(compared, familiar, learner)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">sentence 0: After Mary and John went to the cafe, John gave a cup to ...
   its row of the table: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                              wins:  other  original    probability:  other  original   name score  KL from donor at 10
familiar pairs (72 sentences)
   unchanged                             0        72                   0.03      0.63        -3.46                 0.89
   own layers                            0        72                   0.03      0.63        -3.46                 0.89
   map from layer 6                     21        48                   0.15      0.32        -0.76                 0.13
   map from the name table              28        41                   0.21      0.27        -0.11                 0.06
   donor at layer 10                    45        26                   0.26      0.21        +0.25                 0.00
new pairs (72 sentences)
   unchanged                             0        70                   0.02      0.62        -3.62                 0.92
   own layers                            0        70                   0.02      0.62        -3.62                 0.92
   map from layer 6                      6        61                   0.10      0.35        -1.29                 0.21
   map from the name table              26        42                   0.17      0.28        -0.41                 0.10
   donor at layer 10                    38        30                   0.24      0.18        +0.27                 0.00</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** what does this say about the sentence "the map has learned what layers 6 to 9 do"?

<details><summary>Answer</summary>

It is wrong. A table that only says who is who, with no network state in it, does the map's job better than layer 6 does: the other name wins 28 times instead of 21 on familiar pairs, and 26 times instead of 6 on new pairs. The output is also closer to the donor's (a KL of 0.06 instead of 0.13, and 0.10 instead of 0.21).

Anything that tells the map which sentence it is looking at will do. So what the map learned is mostly how layer 10 goes together with *the names in the sentence*. The right sentence is: "layer 6 and layer 10 both carry information about the names". That is what a good alignment between two layers shows.

But don't conclude that layer 6 holds nothing more than who is who among twelve names. On the new names, the layer-6 map still raised the name score by 1.2.

**And what does the map write at layer 10?** We checked this separately, outside this notebook. GPT-2 has an output direction for every name, its row of the unembedding matrix. Add "other name minus original name" in these directions at layer 10, with the length of the map's edit and no fit at all, and the other name wins on 132 of the 144 sentences.
Now split the map's edit. The part along the output directions of the twelve names is only 26% of its squared length, but it raises the name score by 2.2 and wins 15 sentences. The rest raises it by 0.4 and wins none. So the simplest reading is: the map reads who is who at layer 6, and writes the names' output directions.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does it hold for other names?

Twelve names are few. The next cell repeats the comparison at layer 6 with five other random sets of twelve names, each with its own training sentences and its own maps, and tests on new pairs only.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

columns = ["unchanged", "own layers", "random", "map", "name table", "donor at layer 10"]
print("Other name wins (of 72), and the change of the name score:")
print(f"{'':27}" + "".join(f"{column:>19}" for column in columns))
for draw in range(5):
    twelve = np.random.default_rng(draw).choice(utils.MORE_NAMES, 12, replace=False).tolist()
    fit_rows = utils.make_rows(utils.TRAIN_TEMPLATES, utils.ring(twelve), "training")
    check_rows = utils.make_rows(utils.CHECK_TEMPLATES, utils.ring(twelve, step=5), "new pairs")
    fit_on = utils.prepare(model, tokenizer, fit_rows)
    check = utils.prepare(model, tokenizer, check_rows)
    x, y = fit_on.states[:, SOURCE, -1].double(), fit_on.states[:, TARGET, -1].double()

    logits = compare_carriers(
        lambda layer, make_hook: utils.run_with_hook(model, check.batches, layer, make_hook),
        check.states[:, :, -1].double(),
        check.donors,
        fit_ridge_transport(x, y, utils.RIDGE)["weights"],
        SOURCE,
        TARGET,
        t.Generator().manual_seed(draw),
    )
    from_table = fit_ridge_transport(name_table(fit_rows, twelve), y, utils.RIDGE)["weights"]
    table = name_table(check_rows, twelve)
    logits["name table"] = add_at(TARGET, (table[check.donors] - table) @ from_table, check)
    logits["donor at layer 10"] = donor_at(TARGET, check)
    logits["unchanged"] = check.logits
    cells = [f"{wins(logits[c], check)} ({change(logits[c], check).mean():+.2f})" for c in columns]
    print(f"{', '.join(twelve[:3]) + ' ...':27}" + "".join(f"{cell:>19}" for cell in cells))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Other name wins (of 72), and the change of the name score:
                                     unchanged         own layers             random                map         name table  donor at layer 10
Bob, Laura, Eric ...                 0 (+0.00)          0 (-0.01)          2 (+0.03)          6 (+2.10)         22 (+2.89)         30 (+3.34)
Brian, Eric, Kim ...                 0 (+0.00)          0 (-0.01)          0 (+0.05)          6 (+2.19)         22 (+3.08)         27 (+3.48)
Maria, Sam, Luke ...                 0 (+0.00)          0 (-0.01)          0 (-0.02)          6 (+2.16)         23 (+3.22)         33 (+3.65)
Kim, Henry, Ryan ...                 0 (+0.00)          0 (-0.02)          0 (+0.10)          6 (+2.10)         21 (+2.93)         22 (+3.34)
Chris, Sam, Elizabeth ...            0 (+0.00)          0 (-0.00)          1 (+0.03)          7 (+1.57)         22 (+2.45)         27 (+2.55)</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** what stays the same in all five sets, and what doesn't?

<details><summary>Answer</summary>

GPT-2's own layers never change an answer at source layer 6, and the name score moves by 0.02 at most. The map raises it by 1.6 to 2.2, the name table by more than the map, and the donor by more than the table. That order holds in every set.

The donor's wins vary most, from 22 to 33 of 72. The map wins only 6 or 7 on these new pairs, the table 21 to 23. If you quote one number from this lesson, say which names and which measurement it's for.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - your own pair of names

Pick two names, a source layer and a volume. The names may be new to the map. The volume multiplies the difference at the source layer before GPT-2's own layers carry it.

Some things to try: a source layer of 9, where the last position has begun to collect the name. Two names that were not in the training set. A volume of 30. And a sentence that *starts* with the first name (delete "After"): look at what GPT-2 says without any edit. At the very start a name is another token, without a space in front.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

play_names = ("Mary", "James")  # each must be a single token, such as Paul, Kate, Adam or Rose
play_sentence = "After {a} and {b} went to the cafe, {b} gave a cup to"
play_source = 6
play_volume = 1.0

played = utils.prepare(
    model, tokenizer, utils.make_rows([play_sentence], [play_names], "play")
)
play_difference = difference_at(play_source, played)
play_fit = fit_ridge_transport(last_train[:, play_source], last_train[:, TARGET], utils.RIDGE)
play_runs = {
    "unchanged": played.logits,
    "own layers": add_at(play_source, play_volume * play_difference, played),
    "map": add_at(TARGET, play_difference @ play_fit["weights"], played),
    "donor at layer 10": donor_at(TARGET, played),
}
print(played.rows[0]["prompt"], "...")
utils.plot_play(tokenizer, play_runs, played, f"Source layer {play_source}, volume {play_volume:g}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/alignment_real_play.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What you can claim, and why

Cover the right column first. Which experiment would you name for each claim?

| Claim | The experiment behind it |
|---|---|
| The last position's state at layer 6 holds a trace of the names. (We didn't separate which name, or their order.) | A map fitted on it raises the name score on new sentences and new pairs. Random edits don't. |
| GPT-2 doesn't use this trace for its answer. | You added the difference at layer 6. No answer changed, and the name score moved by 0.00. Turned up 19 times, it did no more than random edits. |
| Layer 10 gets the names after layer 6, from the earlier positions. | Swapping the last position's state at layer 6 changes nothing, so the names must arrive later, and only other positions can send them. |
| The map predicts layer 10. It doesn't imitate layers 6 to 9. | Where these layers change nothing at all, the map changes a lot. And for familiar names, a table of who is who does its job better than layer 6. |
| The map works best for its twelve names. | On new names the name score rises about half as much, and the other name never wins. With the donor it wins on 37 of 48 sentences. |

What you *can't* claim: that this is how it works for other tasks, other models or longer texts. We looked at one kind of sentence in one small model.

## Summary of 3️⃣

- You can predict layer 10 from layer 6 and still be wrong about how the network gets there. Two layers agree when one feeds the other. They also agree when both have seen the same sentence. CCA, ridge and every other fitted map look the same in both cases.
- There is a cheap check. Put the difference into the network itself, at the layer it came from, and see whether anything happens.
- Our map had a simple way to work: read who is who, and write the names' output directions. (We tested the writing separately, outside this notebook.) It didn't need to know what layers 6 to 9 do.
- This goes for every map you fit on states: a probe, a tuned lens ([7.1] fits one), a layer of one network plugged into another. What a map can read is not yet what the network uses.

**What we leave open.** We carried *everything* that differs at one position. We didn't ask in which place GPT-2 does use the information about which name repeats, or which direction there holds it. [11.3] takes up the same variable, *which name repeats*. It doesn't fit a map that predicts. It searches for a direction by making the edit inside GPT-2 and looking at the answer.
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
You've whitened views, fitted maps, and carried a difference through GPT-2 in two ways. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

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

**Scoring.** The right interval earns full points and any other interval earns nothing; a ranking earns one point for each pair of runs you order correctly. There are 13 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Questions 2 to 5 carry a difference from GPT-2's layer 6 with a ridge map. "Change" means the mean change of the name score, the logit of the other name minus the logit of the original name, compared with no edit.
In your runs, on the 144 sentences with familiar names, the map from layer 6 to layer 10 changed the name score by +2.52, and the donor at layer 10 by +3.80.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. More examples &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2, two views of independent noise with 16 and 19 features and 24 training examples had at least twelve training correlations of exactly 1.

**This question changes.** The number of training examples.

```diff
- training_examples = 24
+ training_examples = 48
```

**How many of the 16 canonical correlations on the training rows are above 0.99?** (We used the five noise seeds of the Part 2 figure. The answer is their median.)

| a | b | c | d | e |
|---|---|---|---|---|
| 0 | 1 to 3 | 4 to 7 | 8 to 11 | 12 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. A map to layer 8 &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** You fitted a ridge map from layer 6 to layer 10 on the 72 training sentences and added the carried difference at layer 10 of the 144 sentences with familiar names.

**This question changes.** The target layer: the map is fitted to layer 8, and the difference is added at layer 8.

```diff
- SOURCE, TARGET = 6, 10
+ SOURCE, TARGET = 6, 8
```

**What is the change of the name score?** (Numbers you may want to look up: the signature table.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.9 | 0.9 to 1.5 | 1.5 to 2.1 | 2.1 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. A stronger penalty &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** All ridge maps used a penalty of 0.1. SVCCA's variance cut at 99% removed most of the effect.

**This question changes.** The penalty. For scale: over the 72 training sentences, the squared distances of the layer-6 states from their mean add up to about 23,000. Swapping the names accounts for about 110 of that, spread over some 16 directions.

```diff
- ridge_map = fit_ridge_transport(x, y, 0.1)["weights"]
+ ridge_map = fit_ridge_transport(x, y, penalty)["weights"]
```

**Rank the change of the name score** for **A** penalty 0.1, **B** penalty 10 and **C** penalty 1000, lowest first. Write it as e.g. `C < B = A`, with `=` for two within 0.2 of each other.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. The name table meets strangers &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** The map from the name table worked on the new pairs.

**This question changes.** The sentences: now the 48 with new names, which are not among the table's twelve.

```diff
- table = name_table(familiar.rows, names)
+ table = name_table(unfamiliar.rows, names)
```

**What is the change of the name score?** On these sentences the ridge map from layer 6 gave +1.16. On the new pairs, the name table gave +3.21.

| a | b | c | d | e |
|---|---|---|---|---|
| below -1 | -1 to -0.2 | -0.2 to 0.2 | 0.2 to 2 | 2 or more |

'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. The answer moves to second place &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In every sentence so far, the original name came *first* and the name that repeats came second.

**This question changes.** The order of the two names at the start. "When **Mary and John** visited the garden, John gave a flower to" becomes "When **John and Mary** visited the garden, John gave a flower to". The answer is still Mary, and John still repeats. We test 72 such sentences, the new pairs, with the same ridge map from layer 6 to layer 10.

```diff
- "When {a} and {b} visited the garden, {b} gave a flower to"
+ "When {b} and {a} visited the garden, {b} gave a flower to"
```

GPT-2 is as sure of itself here: without an edit it never says the other name, and the name score is -3.60 instead of -3.62. For comparison, with the original name in first place, the map changed the score of the new pairs by +2.33, and the donor at layer 10 by +3.89. In the new order the donor gives +4.78.

**What is the change of the name score with the map?**

| a | b | c | d | e |
|---|---|---|---|---|
| below -1.5 (towards the wrong name) | -1.5 to -0.5 | -0.5 to 0.5 | 0.5 to 2 | 2 or more |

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
from quiz import Interval, Quiz, Ranking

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
    "Q2": Interval("b", points=3),
    "Q3": Ranking("C < B < A"),
    "Q4": Interval("c", points=2),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: more examples</summary>

With 48 examples, **none** of the 16 correlations is above 0.99, for every one of the five seeds. (With 24 examples it was 12, for every seed.) The largest correlation is 0.94 to 0.97.

**Answer: a.**

**The mental model.** Two views of ranks 16 and 19 share at least 16 + 19 - (n - 1) dimensions of the sample space. With 24 examples that is 12. With 48 examples it is -12: nothing is forced to agree. The best directions still reach 0.97 by luck, so the fit isn't safe yet, but it is no longer exactly 1.

If you chose c to e, you carried Part 2's 12 over to a case with twice the examples. If you chose b, you expected a few lucky directions to pass 0.99.
</details>

<details>
<summary>Reveal - Q2: a map to layer 8</summary>

The change is **+0.59** (95% interval over name pairs +0.45 to +0.73). The donor's own state at layer 8 gives +0.78.

**Answer: b.**

**The mental model.** The map writes what the *target* layer knows about the sentence. The signature figure shows how much that is: put the donor's state in at layer 8, and the name score moves by 0.78. The last position has only begun to collect the names there. A map fitted to predict layer 8 learned to write what layer 8 holds, however much it can read at layer 6.

If you chose e, you took the +2.52 to be a property of the trace at layer 6. If you chose a, you may have thought of GPT-2's own layers, which do nothing from layer 6. But this is the map.
</details>

<details>
<summary>Reveal - Q3: a stronger penalty</summary>

The changes are **+2.52** for a penalty of 0.1, **+0.95** for 10 and **+0.03** for 1000. The edits have lengths 42.7, 17.6 and 1.3.

**Answer: C < B < A.**

**The mental model.** A penalty of 10 looks tiny next to 23,000. But ridge shrinks each direction on its own, and it shrinks the quiet ones first. The names account for 110, spread over some 16 directions:
6 or 7 for each. A penalty of 10 is larger than that. It is the same trap as SVCCA's cut: the penalty is judged by the spread of the data, and the spread doesn't know what matters.

If you wrote `B = A`, you compared the penalty with the total and not with the directions that do the work.
</details>

<details>
<summary>Reveal - Q4: the name table meets strangers</summary>

The change is **0.00**. No logit changes at all.

**Answer: c.**

**The mental model.** A name that isn't among the twelve gets no 1. The row of the sentence and the row of its donor are both all zeros, so the difference is zero, and so is the edit. The layer-6 map had a state to read, and it raised the score by 1.16. So layer 6 holds more than the table does. A table can only repeat what it was told.

If you chose e, you gave the table a rule ("the one that doesn't repeat") that it never had. If you chose d, you expected it to do what the layer-6 map does on new names.
</details>

<details>
<summary>Reveal - Q5: the answer moves to second place</summary>

The change is **+1.16** (95% interval over name pairs +0.65 to +1.69), half of the +2.33 in the old order, and the other name never wins. The map from the name table gives +3.52 and wins 30 of 72. The donor at layer 10 gives +4.78 and wins 61.

**Answer: d.**

**The mental model.** In training, two facts always came together: the original name came first, *and* it was the one that didn't repeat. A map can't know which of them you care about. If the trace at layer 6 held only "who came first", the map would now push towards the wrong name (a or b).
If it held only "who repeats", the change of order should cost little (e). It lands in between, so the trace seems to mix the two. The table is told directly who is who, and loses nothing.

If you chose e, you trusted the map outside the sentences it was fitted on. If you chose c, you expected it to fail completely.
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

Every number in the reveals comes from the next cell. It reruns the key runs, draws the figure below, and ends by checking that the key above matches what the runs produced. You don't need to run it. It needs the variables of Part 3.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right


def show(label, values, prompts=familiar):
    low, high = utils.pair_interval(values, prompts.rows)
    print(f"{label:58} change {values.mean():+.2f}, 95% interval over name pairs ({low:+.2f}, {high:+.2f})")
    return float(values.mean())


# Q1: independent views, five noise seeds
q1 = {}
for examples in (24, 48):
    q1[examples], largest = [], []
    for seed in range(5):
        gen = t.Generator().manual_seed(820 + seed)
        correlations = fit_cca(
            t.randn(examples, 16, generator=gen, dtype=t.float64),
            t.randn(examples, 19, generator=gen, dtype=t.float64),
        )["correlations"]
        q1[examples].append(int((correlations > 0.99).sum()))
        largest.append(round(float(correlations[0]), 2))
    print(f"Q1: {examples} examples, correlations above 0.99 for five seeds {q1[examples]}, largest {largest}")
# Q2: a ridge map from layer 6 to layer 8
q2 = {}
for target in (8, TARGET):
    fit = fit_ridge_transport(last_train[:, SOURCE], last_train[:, target], utils.RIDGE)
    logits = add_at(target, difference @ fit["weights"])
    q2[f"6 → {target}"] = show(f"Q2: ridge map 6 -> {target}", change(logits))
    show(f"    the donor at layer {target}", change(donor_at(target)))
# Q3: three penalties
q3, penalties = {}, (utils.RIDGE, 10, 1000)
for label, penalty in zip("ABC", penalties):
    fit = fit_ridge_transport(last_train[:, SOURCE], last_train[:, TARGET], penalty)
    edit = difference @ fit["weights"]
    text = f"Q3: {label}, penalty {penalty:g}, length of the edit {edit.norm(dim=-1).mean():.1f}"
    q3[label] = show(text, change(add_at(TARGET, edit)))
print(f"Q3: the squared distances of the training states from their mean add up to {spread.square().sum():.0f}")
swap_parts = t.linalg.svdvals(swap).square()
directions = int((swap_parts.cumsum(0) / swap_parts.sum() < 0.9).sum()) + 1
print(f"Q3: the name swaps account for {swap_parts.sum():.0f} of it; {directions} directions hold 90% of that")
# Q4: the name table on names it doesn't hold
strangers = name_table(unfamiliar.rows, names)
stranger_logits = add_at(TARGET, (strangers[unfamiliar.donors] - strangers) @ table_map, unfamiliar)
q4 = {
    "map from layer 6": show("Q4: map from layer 6, new names", change(rivals_new["map"], unfamiliar), unfamiliar),
    "name table": show("Q4: name table, new names", change(stranger_logits, unfamiliar), unfamiliar),
}
largest = (stranger_logits - unfamiliar.logits).abs().max()
print(f"Q4: ones in the table: {strangers.sum():.0f}; largest change of any logit {largest:.3f}")
# Q5: the original name comes second
templates = [text.replace("{a} and {b}", "{b} and {a}") for text in utils.CHECK_TEMPLATES]
second_rows = utils.make_rows(templates, utils.ring(names, step=5), "second place")
second = utils.prepare(model, tokenizer, second_rows)
print("Q5:", second.rows[0]["prompt"], "...")
is_new_pair = t.tensor(familiar.group == "new pairs")
first_scores = name_score(familiar.logits, familiar.other_ids, familiar.original_ids)[is_new_pair]
second_scores = name_score(second.logits, second.other_ids, second.original_ids)
for label in ("ridge", "donor at layer 10"):
    print(f"    original name first, {label}: change {change(runs[label])[is_new_pair].mean():+.2f}")
print(f"    original name first, name table: change {change(table_logits)[is_new_pair].mean():+.2f}")
print(f"    no edit: other name wins {wins(second.logits, second)}/72, name score {second_scores.mean():+.2f}")
print(f"    (with the original name in first place the name score is {first_scores.mean():+.2f})")
table = name_table(second_rows, names)
second_runs = {
    "Ridge map from layer 6": add_at(TARGET, difference_at(SOURCE, second) @ maps["ridge"], second),
    "Name table": add_at(TARGET, (table[second.donors] - table) @ table_map, second),
    "Donor at layer 10": donor_at(TARGET, second),
}
q5 = {
    label: show(f"Q5: {label}, other name wins {wins(logits, second)}/72", change(logits, second), second)
    for label, logits in second_runs.items()
}
utils.plot_quiz_runs(
    {f"{examples} examples": float(np.median(counts)) for examples, counts in q1.items()},
    q2,
    {f"{k}: penalty {p:g}": v for (k, v), p in zip(q3.items(), penalties)},
    q4,
    q5,
)
# The written key must match what these runs produced.
EDGES = {
    "Q1": [0.5, 3.5, 7.5, 11.5],
    "Q2": [0.1, 0.9, 1.5, 2.1],
    "Q4": [-1.0, -0.2, 0.2, 2.0],
    "Q5": [-1.5, -0.5, 0.5, 2.0],
}
measured = {
    "Q1": float(np.median(q1[48])),
    "Q2": q2["6 → 8"],
    "Q4": q4["name table"],
    "Q5": q5["Ridge map from layer 6"],
}
for name, value in measured.items():
    letter = "abcde"[bisect_right(EDGES[name], value)]
    assert quiz.questions[name].key == letter, (
        f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    )
assert Ranking.from_values(q3, eps=0.2).key_text == quiz.questions["Q3"].key_text, (
    f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3, eps=0.2).key_text}"
)
print(
    "The key matches the runs:",
    {name: question.key_text for name, question in quiz.questions.items()},
)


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

One panel per question. **Q1:** how many correlations are above 0.99 for independent views, with 24 examples (12) and with 48 (0). **Q2:** the change of the name score with a ridge map from layer 6 to layer 8 (+0.59) and to layer 10 (+2.52).
**Q3:** the change for the three penalties (+2.52, +0.95, +0.03). **Q4:** the change on new names, with the map from layer 6 (+1.16) and with the name table (0.00). **Q5:** the change in sentences with the answer in second place, for the ridge map (+1.16), the name table (+3.52) and the donor at layer 10 (+4.78).

</details>

## What this quiz tested

- **A perfect training score can come from too few examples** (Q1). Count dimensions.
- **A map writes what its target layer knows** (Q2), whatever it reads at the source.
- **Penalties and variance cuts silence the quiet directions first** (Q3), and the quiet ones may be the ones that matter.
- **A map has no rule for what it never saw** (Q4).
- **A fit can't separate two facts that always came together in its training data** (Q5). [11.3] uses sentences in which either the first or the second name repeats, and can.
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

So far we always knew the pairs: row $i$ of one view belongs to row $i$ of the other. Here are two different models, GPT-2 small and Pythia-160m, both 768 wide, reading the same 400 text snippets. Neither feeds the other. If their states match, it's because both read the same text.
We hide which snippet is which and ask whether one orthogonal map can find the pairs anyway.
This is the question behind the shared-geometry claims of [Shared Geometry As A Rosetta Stone](https://arxiv.org/abs/2610.09411): if two encoders have one shared geometry, a rotation should line them up without any labels.

The method is **Wasserstein-Procrustes**: alternate between (1) matching each row of one view to a row of the other *one to one*, under the current rotation, and (2) refitting the best rotation (your `fit_procrustes`) to the matched rows.
We work in the top 24 principal components of per-dimension standardized states, since 768 dimensions with 400 rows would let any matching fit perfectly. The alternation can get stuck, so we start from many random sign patterns and keep the run with the lowest matching cost.

We score the **retrieval** of the true pairs: for each snippet, is its true partner the nearest row after the map? A **shuffled-pair null** scores the same map against randomly permuted partners. A Procrustes fit that is told the pairs shows what a rotation could reach.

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


# def wasserstein_procrustes(x: t.Tensor, y: t.Tensor, start: t.Tensor, steps: int = 30) -> t.Tensor:
#     """Alternate a one-to-one matching with a Procrustes fit, starting from the rotation `start`."""
#     raise NotImplementedError()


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
    tests.test_wasserstein_procrustes_recovers_a_hidden_rotation_and_pairing(
        match_rows, wasserstein_procrustes, retrieval_accuracy
    )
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
states = {
    name: utils.sentence_states(model_id, revision, snippets, layer=8)
    for name, (model_id, revision) in {
        "GPT-2": (utils.MODEL_ID, utils.REVISION),
        "Pythia-160m": (utils.PYTHIA_ID, utils.PYTHIA_REVISION),
    }.items()
}


def prepared(states_: t.Tensor, k: int = 24) -> t.Tensor:
    """Standardize each dimension, keep the top k principal components, give the rows unit root-mean-square norm."""
    z = states_ - states_.mean(0)
    z = z / z.std(0).clamp_min(1e-6)
    top = t.linalg.svd(z, full_matrices=False)[2][:k].T
    c = z @ top
    return c / c.norm(dim=1).pow(2).mean().sqrt()


gpt2_rows, pythia_rows = prepared(states["GPT-2"]), prepared(states["Pythia-160m"])
identity = t.arange(len(snippets))
print(
    f"{len(snippets)} snippets, e.g. {snippets[1][:70]!r}; both views reduced to {gpt2_rows.shape[1]} dimensions"
)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

generator = t.Generator().manual_seed(0)
runs = []
for restart in range(100):
    start = t.diag((t.randint(0, 2, (gpt2_rows.shape[1],), generator=generator) * 2 - 1).double())
    rotation = wasserstein_procrustes(gpt2_rows, pythia_rows, start, steps=25)
    cost = float(
        t.cdist(gpt2_rows @ rotation, pythia_rows[match_rows(gpt2_rows @ rotation, pythia_rows)])
        .diagonal()
        .pow(2)
        .mean()
    )
    runs.append((cost, retrieval_accuracy(gpt2_rows, pythia_rows, rotation, identity), rotation))
runs.sort(key=lambda run: run[0])
best_cost, best_retrieval, best_rotation = runs[0]
supervised = fit_procrustes(gpt2_rows, pythia_rows)["rotation"]
null = [
    retrieval_accuracy(
        gpt2_rows, pythia_rows, best_rotation, t.randperm(len(snippets), generator=generator)
    )
    for _ in range(200)
]
chance = 1 / len(snippets)
print(f"Lowest-cost restart: matching cost {best_cost:.3f}, retrieval {best_retrieval:.3f}")
print(
    f"Retrieval of the 5 lowest-cost restarts: {[round(run[1], 3) for run in runs[:5]]}; of all 100: median {np.median([run[1] for run in runs]):.3f}"
)
print(
    f"Shuffled-pair null (200 permutations): mean {np.mean(null):.4f}, largest {max(null):.4f}; chance is {chance:.4f}"
)
print(
    f"Supervised Procrustes, told the pairs: retrieval {retrieval_accuracy(gpt2_rows, pythia_rows, supervised, identity):.3f}"
)
fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
ax.scatter(
    [run[0] for run in runs],
    [run[1] for run in runs],
    s=14,
    color="#37688c",
    label="100 random restarts",
)
ax.axhline(
    retrieval_accuracy(gpt2_rows, pythia_rows, supervised, identity),
    color="#438579",
    linestyle="--",
    label="Supervised Procrustes (told the pairs)",
)
ax.axhline(max(null), color="#b64e32", linestyle=":", label="Shuffled-pair null (largest of 200)")
ax.axhline(chance, color="#777", linewidth=0.7, label="Chance")
ax.set(
    xlabel="Matching cost of the restart's final rotation",
    ylabel="Retrieval of the true pairs",
    title="Aligning GPT-2 to Pythia-160m without the pairing",
)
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

- **Other kinds of text.** All our sentences come from six templates, three for fitting and three for testing. The intervals resample name pairs and the five name sets change the names, but the templates and the task stay the same.
- **That GPT-2 never uses the last position early on.** We tested one variable, the two names. For other questions, the last position's state at layer 6 may matter a lot.
- **That fitted maps are useless.** If you want to *read* what a layer knows, a map that finds a faint trace is a good tool. The mistake is to take it for a model of what the network does.
- **The only way to turn CCA into an edit.** Our rule is a regression on the first pairs. Another rule from the same fit would give other edits. How many pairs you keep matters, too.

## Further investigations

1. What exactly is the trace at layer 6: who comes first, who repeats, or both? Fit the map on sentences in which the two facts don't go together, and test it on both kinds. (The quiz has a first result.)
2. At which *earlier* position does GPT-2 hold the information that layer 10 later uses? Change `earlier_positions_hook` so that it swaps one position at a time.
3. Is there a map that does imitate layers 6 to 9? Fit one on pairs (random change at layer 6, resulting change at layer 10) instead of on pairs of states, and send the same difference through it.
4. Repeat the comparison of the two carriers in Pythia-160m. `utils.block_list` already knows its layers.
5. Repeat the Bonus with a different layer of each model, or with whitened views, and see where retrieval rises or collapses. Keep fresh snippets aside if you start choosing layers to improve the result.

## Reading

- [Raghu et al., SVCCA](https://arxiv.org/abs/1706.05806v2) and [the authors' code](https://github.com/google/svcca): variance reduction followed by canonical comparison.
- [Kornblith et al., Similarity of Neural Network Representations Revisited](https://arxiv.org/abs/1905.00414v4): CKA, and the sample-dimension failure of invertible-transform-invariant similarity measures.
- [Wang et al., Interpretability in the Wild](https://arxiv.org/abs/2211.00593): GPT-2's indirect-object task, and the heads that carry the names to the last position.
- [Bansal et al., Revisiting Model Stitching to Compare Neural Representations](https://arxiv.org/abs/2106.07682): connect the bottom of one network to the top of another with a fitted layer.
- [Belrose et al., Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112): a fitted map from every layer to the last one, with a test of whether the lens reads the features that the model uses.
- [Ravichander et al., Probing the Probing Paradigm](https://arxiv.org/abs/2005.00719): probes find information that a model doesn't need for its task.
- [Shared Geometry As A Rosetta Stone](https://arxiv.org/abs/2610.09411): the shared-geometry claim behind the Bonus.
'''
