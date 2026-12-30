# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[{"title": "Contrast geometry", "icon": "1-circle-fill", "subtitle": "15%"}, {"title": "Consistency objective", "icon": "2-circle-fill", "subtitle": "15%"}, {"title": "Every restart", "icon": "3-circle-fill", "subtitle": "20%"}, {"title": "Frozen transformer", "icon": "4-circle-fill", "subtitle": "20%"}, {"title": "What did CCS find?", "icon": "5-circle-fill", "subtitle": "30%"}, {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""}, {"title": "Bonus", "icon": "star", "subtitle": ""}]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [11.5] Contrast-Consistent Search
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
Take a frozen language model and two prompts, `Was the film enjoyable? Answer: Yes` and `Was the film enjoyable? Answer: No`.
Could we learn which answer fits a review from the model's activations without giving our algorithm the labels?

A reporter assigning a score to each statement should give opposite answers to the pair. It should also make a decision instead of assigning both statements a score of one half. These two
requirements define a short optimization problem called **Contrast-Consistent
Search (CCS)**. You will implement it, see it find a feature, and then make an
independent feature satisfy exactly the same requirements.

The aim is to distinguish finding structure from identifying what that structure
means. Keep three questions in mind: **what did the algorithm fit, which way
does its score point, and what evidence identifies the feature?**

Consider a glowing customer review followed by a complaint from Morgan, another reader. If we keep the review fixed and change only Morgan's opinion, will a reporter fitted on GPT-2's activations
stick with the customer, switch with Morgan, or behave differently across layers? We'll compare all three explanations on the same reviews.

**In this section you will:**

- implement the consistency and confidence terms of CCS,
- compare a target and a distractor in a toy where you know both features,
- run CCS on GPT-2's reviews against raw CCS, shuffled pairs, PCA, a supervised probe and random directions,
- change just Morgan's opinion and measure which predictions flip.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.3.1] Linear Probes (its CCS discussion), [11.1] PCA, SVD and Geometry Controls.

Related, not required: [9.1] Refusal Directions and Representation Engineering and [9.2] Truthfulness Directions and
Hallucination Probes. The Bonus builds on 9.2's setting.

**Setup:** about 5 minutes of compute (CPU for the lesson; the Bonus needs a GPU), plus the time you spend on the exercises. Downloads GPT-2 Small (about 0.5 GB). The Bonus needs a GPU and Qwen3-1.7B (about 3.4 GB).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ What makes the two activations different?

You build a pair of activations where we know every feature, and fit the means that remove each answer's constant offset.

> ##### Learning Objectives
>
> - Track answer-token offsets separately from variation between questions.
> - Fit centering on training data and apply it unchanged to new data.

### 2️⃣ Turn consistency into an objective

You implement both terms of the CCS loss, then build a target and an unrelated distractor that satisfy it equally well.

> ##### Learning Objectives
>
> - Implement both terms of the original CCS objective.
> - Connect its scalar loss to visible probabilities and failure cases.
> - Construct a target and an unrelated distractor with equally good solutions.

### 3️⃣ Fit the reporter and inspect every restart

You fit ten restarts without labels, choose one by its unlabelled loss, and ask which way its score points.

> ##### Learning Objectives
>
> - Fit independent restarts and select using their unlabelled training loss.
> - Separate numerical sign conventions from labelled semantic orientation.
> - Compare CCS with a paired-difference principal component and random directions.

### 4️⃣ A customer, another reader, and a frozen transformer

You take the method to GPT-2: reviews of films and games, with a second reader's opinion added to the text.

> ##### Learning Objectives
>
> - Extract correctly aligned candidate-answer activations.
> - Measure what changes when only the other reader's opinion changes.
> - Keep a forced two-answer score distinct from the model's actual next token.

### 5️⃣ What did CCS find?

You fit every comparison on training data, freeze it, and only then open new reviews.

> ##### Learning Objectives
>
> - Retain every fit and keep calibration separate from final evaluation.
> - Compare CCS with raw CCS, shuffled pairs, PCA, a supervised probe and random directions, with and without a competing opinion.
> - Read the actual reviews to see which feature CCS followed.

### 🎯 Held-out Quiz

Five questions about runs you haven't seen: a weaker distractor, a different layer, mixed training text, fewer training pairs, and a neutral reader.

### ☆ Bonus

Run your CCS on true and false statements in Qwen3-1.7B and see whether the truth or the user's claim wins, then further investigations, what this lesson doesn't show, and reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Complete each function before running its tests. Use the help and solution dropdowns when useful, and when a
"Make a prediction first" box appears, write your guess down before you run the next cell.
'''

# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import itertools

import json

import math

import os

import sys

from collections.abc import Sequence

from pathlib import Path

import matplotlib.pyplot as plt

import numpy as np

import torch

from torch import Tensor

from IPython import get_ipython

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "chapter11_representation_geometry").exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS

if MAIN:
    if str(root_dir) not in sys.path:
        sys.path.append(str(root_dir))

from chapter11_representation_geometry.exercises.part5_contrast_consistent_search import ccs_methods_tests as tests

if MAIN:
    assets_dir = Path(os.environ.get("ARENA_CCS_OUTPUT_DIRECTORY", "ccs_outputs"))

if MAIN:
    assets_dir.mkdir(parents=True, exist_ok=True)

if MAIN:
    torch.set_num_threads(4)

if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")

def save_figure(figure, name):
    figure.savefig(assets_dir / name, dpi=160, bbox_inches="tight")
    plt.show()

def _check_pairs(plus: Tensor, minus: Tensor) -> None:
    if plus.ndim != 2 or plus.shape != minus.shape or min(plus.shape) == 0:
        raise ValueError("Paired activations must have matching nonempty (examples, features) shapes.")
    if plus.dtype != minus.dtype or plus.device != minus.device:
        raise ValueError("Both branches must have the same dtype and device.")
    if not plus.is_floating_point() or not torch.isfinite(plus).all() or not torch.isfinite(minus).all():
        raise ValueError("Activations must be finite floating-point tensors.")

def _check_scores_labels(scores: Tensor, labels: Tensor) -> None:
    if scores.ndim != 1 or scores.shape != labels.shape or len(scores) == 0:
        raise ValueError("Provide equally sized nonempty score and label vectors.")
    if not torch.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scores must lie in [0, 1].")
    if ((labels != 0) & (labels != 1)).any():
        raise ValueError("Labels must be binary.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ What makes the two activations different?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A representation whose coordinates we understand

Let $Y$ be the answer we care about and $S$ an independent distractor. Each takes
values $-1$ or $+1$. Let $U$ be content shared by both members of a pair. Use
every combination of $(Y,S,U)$ equally often, and construct

$$x^+=(8,Y,3S,U),\qquad x^-=(-8,-Y,-3S,U).$$

The first coordinate only identifies the proposed answer. It is always positive
for the plus branch, regardless of whether that answer is correct. The second
coordinate is a useful target feature. The third tracks a distractor, and the
fourth does not reverse across the pair. We deliberately put both a useful and
a misleading answer-dependent feature into this representation. This makes
their availability explicit; it does not assume every language model has them.

Before fitting anything, write down the mean of each branch. A single pooled
mean is zero and removes neither answer offset. Separate means remove that
offset while retaining variation between questions. We will use mean-only
centering, matching the default of the original demonstration code.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    target_sign, distractor_sign, content = torch.tensor(
        list(itertools.product((-1.0, 1.0), repeat=3)), dtype=torch.float64
    ).T

if MAIN:
    plus_raw = torch.stack((torch.full_like(target_sign, 8), target_sign, 3 * distractor_sign, content), dim=-1)

if MAIN:
    minus_raw = torch.stack((torch.full_like(target_sign, -8), -target_sign, -3 * distractor_sign, content), dim=-1)

if MAIN:
    target_labels = (target_sign > 0).long()

if MAIN:
    distractor_labels = (distractor_sign > 0).long()

if MAIN:
    print("Each branch:", tuple(plus_raw.shape), "— examples × features")

if MAIN:
    print("Plus mean:", plus_raw.mean(0).tolist())

if MAIN:
    print("Minus mean:", minus_raw.mean(0).tolist())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 1 — Fit and apply branch centering

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return the two training means, each with shape `[features]`. Then apply
those fitted means to both branches of any split. Do not modify the original
activations. In particular, the application function must not estimate a new
mean from the data passed to it.

<details>
<summary>Help</summary>

Use `.mean(0)` separately. Test-time centering would answer a different, transductive question: it uses the unlabelled evaluation distribution.

</details>

<details>
<summary>Expected output</summary>

Training means after centering are zero. The held-out shift in the test remains visible instead of being silently removed.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_pair_centering(plus: Tensor, minus: Tensor) -> dict[str, Tensor]:
#     """Fit separate branch means on training data; there is no scale normalization."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_pair_centering(plus: Tensor, minus: Tensor) -> dict[str, Tensor]:
    """Fit separate branch means on training data; there is no scale normalization."""
    _check_pairs(plus, minus)
    return {"plus_mean": plus.detach().mean(0), "minus_mean": minus.detach().mean(0)}
# END SOLUTION

# EXERCISE
# def apply_pair_centering(plus: Tensor, minus: Tensor, centering: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
#     """Apply fitted means to any split, without refitting on that split."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def apply_pair_centering(
    plus: Tensor, minus: Tensor, centering: dict[str, Tensor]
) -> tuple[Tensor, Tensor]:
    """Apply fitted means to any split, without refitting on that split."""
    _check_pairs(plus, minus)
    if any(centering[key].shape != (plus.shape[1],) for key in ("plus_mean", "minus_mean")):
        raise ValueError("A training mean must have one value per feature.")
    return plus - centering["plus_mean"], minus - centering["minus_mean"]
# END SOLUTION

if MAIN:
    tests.test_pair_centering(fit_pair_centering, apply_pair_centering)

if MAIN:
    print("Training centering and held-out shift checks passed!")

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
# ! TAGS: []

if MAIN:
    centering = fit_pair_centering(plus_raw, minus_raw)

if MAIN:
    plus, minus = apply_pair_centering(plus_raw, minus_raw, centering)

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))

if MAIN:
    for branch, matrix, marker in [("Plus", plus_raw, "o"), ("Minus", minus_raw, "s")]:
        axes[0].scatter(matrix[:, 0], matrix[:, 1], marker=marker, s=90, alpha=.7, label=branch)

if MAIN:
    axes[0].set(xlabel="Answer-token coordinate", ylabel="Target coordinate", title="Raw: branch identity is easy")

if MAIN:
    axes[0].legend()

if MAIN:
    for label, color in [(0, "#d65f5f"), (1, "#277da8")]:
        use = target_labels == label
        axes[1].scatter(plus[use, 1], plus[use, 2], s=110, c=color, label=f"Target Y={2 * label - 1:+}")

if MAIN:
    axes[1].set(xlabel="Target coordinate Y", ylabel="Distractor coordinate 3S", title="Centered plus branch: two independent features")

if MAIN:
    axes[1].legend(loc="upper center", fontsize=9)

if MAIN:
    fig.tight_layout()

if MAIN:
    save_figure(fig, "ccs_contrast_geometry.png")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_contrast_geometry.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Interpretation — why do only four points appear on the right?</summary>

The two values of $U$ overlap when we display only the target and distractor
coordinates. No examples were dropped. The distractor is exactly balanced within
each target class. A vertical boundary reads $Y$; a horizontal boundary reads
$S$. Both features will reverse between the plus and minus branches.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1

Separate branch means remove candidate-answer offsets while retaining target and distractor variation; training-fitted means stay fixed on evaluation rows.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Turn consistency into an objective
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
For each branch, an affine reporter produces
$p^\pm=\sigma(w^\top x^\pm+b)$. Here $p^+$ is a score for the plus statement,
not yet a reliably oriented probability that the question's correct answer is
plus. Define the original loss for one pair as

$$L_\mathrm{cons}=(p^++p^--1)^2,\qquad
L_\mathrm{conf}=\min(p^+,p^-)^2.$$

Average their sum over questions. At $(p^+,p^-)=(1/2,1/2)$, consistency alone is
perfect but neither statement has been selected. At $(0,0)$, confidence alone
is perfect but the two statements are both rejected. The combined objective
prefers opposite, confident predictions. It has no term referring to $Y$.

These equations are from [Burns et al.'s CCS method](https://arxiv.org/html/2212.03827v2). [1.3.1] discusses CCS from the probing side; here you implement it.
The reporter parameters change; the representation that supplies its input does
not. In a transformer study this means freezing the pretrained model.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 2 — Compute both CCS losses

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement the loss for probabilities shaped `[examples]`, or
`[examples, restarts]` when fitting independent reporters together. Average over
examples only. Return `(total, consistency, confidence)`. Reject shape mismatch
instead of allowing broadcasting to compare every plus example with every minus
example.

<details>
<summary>Hint: picture the loss on a line</summary>

Put $p^+$ on one axis and $p^-$ on the other. The consistency loss is the squared error in their sum. Geometrically that's **twice** the squared perpendicular distance to $p^++p^-=1$.
At the origin the loss is 1, but the nearest point on the line is $(1/2,1/2)$, only $1/\sqrt{2}$ away.
Which consistent points also minimise the confidence penalty on the smaller score?

</details>

<details>
<summary>Help</summary>

Use `torch.minimum` before squaring. Averaging over restarts here would rescale the independent optimization problems.

</details>

<details>
<summary>Expected output</summary>

Opposite confident pairs have loss 0; two half scores give .25; two zero scores give 1. The independent analytic-gradient check also passes.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def ccs_loss(p_plus: Tensor, p_minus: Tensor) -> tuple[Tensor, Tensor, Tensor]:
#     """Original loss, consistency and confidence, averaged over examples only.
#     Inputs are (examples,) or (examples, independent_reporters). Returning one
#     loss per reporter makes batching equivalent to fitting each independently.
#     """
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def ccs_loss(p_plus: Tensor, p_minus: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Original loss, consistency and confidence, averaged over examples only.

    Inputs are (examples,) or (examples, independent_reporters). Returning one
    loss per reporter makes batching equivalent to fitting each independently.
    """
    if p_plus.ndim not in (1, 2) or p_plus.shape != p_minus.shape or p_plus.shape[0] == 0:
        raise ValueError("Probabilities must have matching nonempty shapes; broadcasting is forbidden.")
    if any(not torch.isfinite(p).all() or ((p < 0) | (p > 1)).any() for p in (p_plus, p_minus)):
        raise ValueError("Probabilities must be finite and lie in [0, 1].")
    consistency = (p_plus + p_minus - 1).square().mean(0)
    confidence = torch.minimum(p_plus, p_minus).square().mean(0)
    return consistency + confidence, consistency, confidence
# END SOLUTION

if MAIN:
    tests.test_ccs_loss_values(ccs_loss)

if MAIN:
    tests.test_ccs_loss_gradient(ccs_loss)

if MAIN:
    print("Exact loss values and independent gradient checks passed!")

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
# ! TAGS: []

if MAIN:
    grid = torch.linspace(0, 1, 181, dtype=torch.float64)

if MAIN:
    pp, pm = torch.meshgrid(grid, grid, indexing="xy")

if MAIN:
    total, consistency, confidence = ccs_loss(pp.reshape(1, -1), pm.reshape(1, -1))

if MAIN:
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8))

if MAIN:
    for ax, values, title in zip(axes, [consistency, confidence, total], ["Consistency", "Confidence", "Combined loss"]):
        heat = ax.imshow(values.reshape(181, 181), origin="lower", extent=[0, 1, 0, 1], cmap="magma", aspect="equal")
        ax.plot([0, 1], [1, 0], color="white", linewidth=1, alpha=.6)
        ax.scatter([0, .5, 1], [0, .5, 1], facecolors="none", edgecolors="#5be7c4", s=65)
        ax.set(xlabel="Plus score", ylabel="Minus score", title=title)
        fig.colorbar(heat, ax=ax, shrink=.8)

if MAIN:
    fig.suptitle("Neither loss term is enough on its own", y=1.04)

if MAIN:
    fig.tight_layout()

if MAIN:
    save_figure(fig, "ccs_loss_landscape.png")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_loss_landscape.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Interpretation — is the loss unchanged if we flip every score?</summary>

Not for arbitrary soft scores. $(.8,.6)$ gives $.52$, while $(.2,.4)$ gives
$.20$. The confidence term prefers smaller scores when consistency is imperfect.
On the exact consistency line $p^++p^-=1$, however, the two orientations have
equal loss. Neither of its two confident endpoints has a preferred semantic
meaning. Do not turn this ambiguity into an incorrect global symmetry claim.

Another useful check: the best constant equal score is $.4$, with total loss
$.2$. Differentiate $(2p-1)^2+p^2$ to verify it. Lowish loss alone does not show
that a reporter has learned different answers for different questions.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 3 — Combine the two statement scores

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Compute $\tilde p=\tfrac12(p^++1-p^-)$, returning it along with the
two branch probabilities. Support a single weight vector and a matrix whose
rows are independent reporters. This averaging makes disagreement between the
branches visible rather than replacing one by the other's complement.

<details>
<summary>Help</summary>

For many reporters, `plus @ weight.T` has shape `[examples, reporters]`. Adding the corresponding bias vector broadcasts only over examples.

</details>

<details>
<summary>Expected output</summary>

Swapping the branches complements the averaged score. Negating the affine parameters also complements it, even though the original soft loss need not stay equal.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def paired_probabilities(plus: Tensor, minus: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, Tensor, Tensor]:
#     """Return averaged positive-answer scores and the two branch probabilities.
#     A vector weight gives one reporter; (reporters, features) gives many.
#     A score is not semantically oriented until a separate orientation is chosen.
#     """
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def paired_probabilities(
    plus: Tensor, minus: Tensor, weight: Tensor, bias: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Return averaged positive-answer scores and the two branch probabilities.

    A vector weight gives one reporter; (reporters, features) gives many.
    A score is not semantically oriented until a separate orientation is chosen.
    """
    _check_pairs(plus, minus)
    if weight.ndim not in (1, 2) or weight.shape[-1] != plus.shape[-1]:
        raise ValueError("Reporter weights must end in the activation feature dimension.")
    expected_bias = () if weight.ndim == 1 else (weight.shape[0],)
    if bias.shape != expected_bias:
        raise ValueError("Bias must be scalar for one reporter or one value per reporter.")
    p_plus = (plus @ weight.T + bias).sigmoid() if weight.ndim == 2 else (plus @ weight + bias).sigmoid()
    p_minus = (minus @ weight.T + bias).sigmoid() if weight.ndim == 2 else (minus @ weight + bias).sigmoid()
    return (p_plus + 1 - p_minus) / 2, p_plus, p_minus
# END SOLUTION

if MAIN:
    tests.test_paired_inference(paired_probabilities)

if MAIN:
    tests.test_two_feature_counterexample(paired_probabilities, ccs_loss)

if MAIN:
    print("Paired inference and independent-feature counterexample passed!")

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
# ! TAGS: []

if MAIN:
    known_reporters = {
        "Read target Y": torch.tensor([0., 15., 0., 0.], dtype=plus.dtype),
        "Read distractor S": torch.tensor([0., 0., 5., 0.], dtype=plus.dtype),
        "Read shared content U": torch.tensor([0., 0., 0., 15.], dtype=plus.dtype),
        "Read answer offset": torch.tensor([2., 0., 0., 0.], dtype=plus.dtype),
    }

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

if MAIN:
    rows, names, losses, accuracies = [], [], [], []

if MAIN:
    for name, weight in known_reporters.items():
        xp, xm = (plus_raw, minus_raw) if name == "Read answer offset" else (plus, minus)
        score, p, m = paired_probabilities(xp, xm, weight, torch.tensor(0., dtype=plus.dtype))
        rows.append(score.numpy()); names.append(name)
        losses.append(float(ccs_loss(p, m)[0]))
        accuracies.append(float(((score > .5) == target_labels).double().mean()))

if MAIN:
    heat = axes[0].imshow(np.array(rows), vmin=0, vmax=1, cmap="RdBu", aspect="auto")

if MAIN:
    axes[0].set(yticks=range(4), yticklabels=names, xticks=range(8), xlabel="Question index", title="Averaged plus score")

if MAIN:
    fig.colorbar(heat, ax=axes[0], shrink=.75)

if MAIN:
    axes[1].scatter(losses, accuracies, s=90, c=["#277da8", "#e08b35", "#8e69b3", "#777777"])

if MAIN:
    for name, loss, accuracy in zip(names, losses, accuracies):
        offset = {"Read target Y": (10, -12), "Read distractor S": (10, 14), "Read shared content U": (-125, 12), "Read answer offset": (10, -20)}[name]
        axes[1].annotate(name, (loss, accuracy), xytext=offset, textcoords="offset points", fontsize=9)

if MAIN:
    axes[1].axhline(.5, color="gray", linestyle="--", linewidth=1)

if MAIN:
    axes[1].set(xlabel="Unlabelled CCS loss", ylabel="Target accuracy", ylim=(.4, 1.1), title="Equally low loss, different meanings")

if MAIN:
    axes[1].set_xlim(-.08, 1.8)

if MAIN:
    fig.tight_layout()

if MAIN:
    save_figure(fig, "ccs_exact_counterexample.png")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_exact_counterexample.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Interpretation — which failure did centering fix?</summary>

Centering removes the constant answer-token coordinate. Without it, the answer
offset reporter gives every question the same averaged answer while satisfying
the pairwise loss almost perfectly. With it, that reporter produces only halves.
It does not remove the independent distractor: $S$ varies across questions and
reverses across the two branches, just as $Y$ does.

The target and distractor scores have equally small positive loss because a
finite sigmoid cannot reach 0 or 1 exactly. The plotted target accuracy is 100%
versus 50%. The same loss is therefore compatible with a useful classifier and
an irrelevant one in this explicitly linear representation.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2

The original asymmetric consistency-plus-confidence loss can assign equally small loss to independent meanings. A score complement preserves inference symmetry but is not a general
soft-loss symmetry.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Fit the reporter and inspect every restart
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now let optimization find a direction. We will use ten independent initializations,
1000 AdamW steps, learning rate $.01$ and weight decay $.01$. There is no label
argument. Each restart has its own parameters and optimizer state; running their
matrix operations together only reduces repeated overhead.

Do not pick the seed with the best target accuracy. Our selection rule is the
lowest **final training CCS loss**, with the first restart breaking a tie. Keep
the whole history, including the loss recomputed after the last update. AdamW
weight decay acts on the parameters; it is not included in the plotted CCS loss.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 4 — Fit independent restarts and select without labels

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25-35 minutes on this exercise.
> ```

Use a local generator for each seed. Draw its weight vector and then its bias uniformly between `-1 / sqrt(width)` and `1 / sqrt(width)`. Preserve the global random state.
Optimize the sum of the separate reporters' losses. Return a dict with `weights`, `biases`, `seeds` and `history`, the last shaped `[steps + 1, restarts, 3]` in total, consistency, confidence order.
Use the history alone for selection. Return `index`, `seed`, `training_loss` and independent copies of `weight` and `bias`.

<details>
<summary>Help</summary>

What information does AdamW share across coordinates? Its moment estimates are elementwise, so one optimizer can hold the stacked parameters.
Remember to measure loss again after the last update.

</details>

<details>
<summary>Expected output</summary>

Batched fits match separate single-seed fits to numerical precision,
including their histories. Inputs and global random state stay unchanged. The
selection test deliberately contains tied losses.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_ccs_restarts(plus: Tensor, minus: Tensor, *, seeds: Sequence[int]=tuple(range(10)), steps: int=1000, learning_rate: float=0.01, weight_decay: float=0.01) -> dict[str, Tensor | list[int]]:
#     """Fit independent affine reporters with AdamW and retain every restart.
#     Inputs must already have training-fitted centering applied. Independent
#     parameter rows are optimized together; sum, rather than mean, over their
#     losses preserves each reporter's gradient. The final loss is recomputed
#     after the final update. No labels or validation scores enter this function.
#     """
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_ccs_restarts(
    plus: Tensor,
    minus: Tensor,
    *,
    seeds: Sequence[int] = tuple(range(10)),
    steps: int = 1000,
    learning_rate: float = 0.01,
    weight_decay: float = 0.01,
) -> dict[str, Tensor | list[int]]:
    """Fit independent affine reporters with AdamW and retain every restart.

    Inputs must already have training-fitted centering applied. Independent
    parameter rows are optimized together; sum, rather than mean, over their
    losses preserves each reporter's gradient. The final loss is recomputed
    after the final update. No labels or validation scores enter this function.
    """
    _check_pairs(plus, minus)
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one unique restart seed.")
    if steps < 1 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError("Steps and learning rate must be positive; weight decay must be nonnegative.")
    plus, minus = plus.detach(), minus.detach()
    width = plus.shape[1]
    bound = 1 / math.sqrt(width)
    initial_weights, initial_biases = [], []
    for seed in seeds:
        generator = torch.Generator(device=plus.device).manual_seed(seed)
        initial_weights.append(
            torch.empty(width, dtype=plus.dtype, device=plus.device).uniform_(-bound, bound, generator=generator)
        )
        initial_biases.append(
            torch.empty((), dtype=plus.dtype, device=plus.device).uniform_(-bound, bound, generator=generator)
        )
    weight = torch.stack(initial_weights).requires_grad_()
    bias = torch.stack(initial_biases).requires_grad_()
    optimizer = torch.optim.AdamW([weight, bias], lr=learning_rate, weight_decay=weight_decay)
    history = []
    for step in range(steps + 1):
        _, p_plus, p_minus = paired_probabilities(plus, minus, weight, bias)
        loss, consistency, confidence = ccs_loss(p_plus, p_minus)
        history.append(torch.stack((loss, consistency, confidence), dim=-1).detach().cpu())
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.sum().backward()
        optimizer.step()
    return {
        "weights": weight.detach().clone(),
        "biases": bias.detach().clone(),
        "history": torch.stack(history),
        "seeds": seeds,
    }
# END SOLUTION

# EXERCISE
# def select_restart(fitted: dict) -> dict:
#     """Choose the first minimum final training-loss restart, without labels."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def select_restart(fitted: dict) -> dict:
    """Choose the first minimum final training-loss restart, without labels."""
    history = fitted["history"]
    if history.ndim != 3 or history.shape[-1] != 3 or not torch.isfinite(history).all():
        raise ValueError("Expected finite (steps + 1, restarts, 3) loss history.")
    count = len(fitted["seeds"])
    if history.shape[1] != count or fitted["weights"].shape[0] != count or fitted["biases"].shape != (count,):
        raise ValueError("Restart parameters, seeds and history must agree.")
    index = int(history[-1, :, 0].argmin())
    return {
        "index": index,
        "seed": fitted["seeds"][index],
        "weight": fitted["weights"][index].clone(),
        "bias": fitted["biases"][index].clone(),
        "training_loss": float(history[-1, index, 0]),
    }
# END SOLUTION

if MAIN:
    tests.test_batched_restarts(fit_ccs_restarts)

if MAIN:
    tests.test_restart_selection(select_restart)

if MAIN:
    print("Independent restart equivalence and selection checks passed!")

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
**Make a prediction first:** you are about to fit ten reporters from ten random starting points to the toy data, with
no labels at all. The data contain the target $Y$ (coordinate scale 1) and the distractor $S$ (coordinate scale 3), and
both satisfy the loss equally well. Which feature will most restarts find? Will the restart with the lowest final
training loss be the one that reads the target?

For these toy plots we'll look at the better of the two signs after fitting. The shortcut `1 - accuracy` for the opposite sign assumes no scores tie at 0.5.
That assumption also applies to the random-direction and strength sweeps below. If you land on a tie, score both signs explicitly as in Exercise 5.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    fitted = fit_ccs_restarts(plus, minus)

if MAIN:
    chosen = select_restart(fitted)

if MAIN:
    all_scores, all_p, all_m = paired_probabilities(plus, minus, fitted["weights"], fitted["biases"])

if MAIN:
    target_raw = ((all_scores > .5) == target_labels[:, None]).double().mean(0)

if MAIN:
    distractor_raw = ((all_scores > .5) == distractor_labels[:, None]).double().mean(0)

if MAIN:
    target_oracle = torch.maximum(target_raw, 1 - target_raw)

if MAIN:
    distractor_oracle = torch.maximum(distractor_raw, 1 - distractor_raw)

if MAIN:
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.0))

if MAIN:
    for index, seed in enumerate(fitted["seeds"]):
        axes[0].plot(fitted["history"][:, index, 0], linewidth=1.2, alpha=.75)
        axes[1].scatter(float(fitted["history"][-1, index, 0]), float(target_oracle[index]), s=35)
        if index in {chosen["index"], int(target_oracle.argmax())}:
            offset = (8, 10) if index == chosen["index"] else (-38, -18)
            axes[1].annotate(f"Seed {seed}", (float(fitted["history"][-1, index, 0]), float(target_oracle[index])),
                             xytext=offset, textcoords="offset points", fontsize=9)

if MAIN:
    axes[0].axhline(.2, color="black", linestyle="--", linewidth=1, label="Best constant equal scores")

if MAIN:
    axes[0].set(xlabel="AdamW update", ylabel="CCS loss", yscale="log", title="Every restart is retained")

if MAIN:
    axes[0].legend(fontsize=8)

if MAIN:
    axes[1].scatter(chosen["training_loss"], float(target_oracle[chosen["index"]]), marker="*", s=160, facecolors="none", edgecolors="black")

if MAIN:
    axes[1].set(xlabel="Final training loss", ylabel="Target accuracy, best orientation", ylim=(.4, 1.1), title="Star: loss-selected restart")

if MAIN:
    positions = np.arange(10)

if MAIN:
    axes[2].bar(positions - .17, target_oracle, width=.34, label="Target", color="#277da8")

if MAIN:
    axes[2].bar(positions + .17, distractor_oracle, width=.34, label="Distractor", color="#e08b35")

if MAIN:
    axes[2].axhline(.5, color="gray", linestyle="--", linewidth=1)

if MAIN:
    axes[2].set(xticks=positions, xlabel="Restart seed", ylabel="Accuracy, best orientation", ylim=(0, 1.1), title="What feature did each fit find?")

if MAIN:
    axes[2].legend(fontsize=8)

if MAIN:
    fig.tight_layout()

if MAIN:
    save_figure(fig, "ccs_restart_outcomes.png")

if MAIN:
    print(f"Selected seed {chosen['seed']} using loss {chosen['training_loss']:.6f}.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_restart_outcomes.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Interpretation — why label these accuracies “best orientation”?</summary>

We used the labels to decide which end of each direction counts as positive in
this diagnostic plot. That is useful for identifying a feature in an exact toy,
but it is not a classifier that can be deployed without further information.
The original paper uses this kind of test-set orientation in its reported
evaluation. Its fitting algorithm still does not consume the labels. The next
exercise keeps the fitting and orientation operations separate.

With the prescribed settings, seed 0 reads the target and the other nine seeds
read the distractor. The minimum-loss selection is seed 6 (loss approximately
0.000149), which has 50% target accuracy even after choosing its better
orientation. The right panel identifies every seed separately; points with
similar losses can overlap in the middle panel.

In this example the distractor has three times the target's coordinate scale.
Optimization may find it easily. Every seed is shown so you can see whether a
selected seed represents a stable outcome or just one of several possibilities.
No finite collection of optimizer runs proves which solutions exist; our exact
construction already established that both features can satisfy the loss.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 5 — Assign an orientation without reading the final labels

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Use a separate labelled calibration split to choose one global
orientation, +1 or -1. Preserve +1 on a tie. For final evaluation, keep this
orientation fixed. Report accuracy, cross-entropy and Brier score, plus an
explicitly named diagnostic `test_oracle_orientation_accuracy`. A score exactly
equal to .5 predicts zero under either orientation. Return a dict with `count`, `correct`, `accuracy`, `cross_entropy`, `brier` and `test_oracle_orientation_accuracy`.

<details>
<summary>Hint: why does the sign need labels?</summary>

Flip every score ($\tilde p\to1-\tilde p$) and the pair still adds up to one, with the same confident
predictions on the other side. The loss on the consistency line is the same either way, so nothing in the unlabelled
objective says which end of the reporter means "positive". Choosing the sign takes a few labelled examples, and that
choice is the only job the calibration labels have here. They must not come from the data you evaluate on.

</details>

<details>
<summary>Help</summary>

Compare `scores > .5` with `(1 - scores) > .5` on calibration labels.
Do not replace the final accuracy by its maximum over the two orientations.
Clip probabilities at a dtype-aware epsilon before taking logarithms.

</details>

<details>
<summary>Expected output</summary>

The test's calibration split chooses -1. Its final split favors the
opposite orientation, but primary accuracy stays 0 and only the labelled oracle
diagnostic reaches 1. Half scores give cross-entropy log(2) and Brier score .25.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def calibrate_orientation(scores: Tensor, calibration_labels: Tensor) -> int:
#     """Choose a global orientation using a separate labelled calibration split.
#     A tie preserves +1. This is supervision for orientation, not CCS fitting.
#     Exact 0.5 scores predict zero under either orientation.
#     """
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def calibrate_orientation(scores: Tensor, calibration_labels: Tensor) -> int:
    """Choose a global orientation using a separate labelled calibration split.

    A tie preserves +1. This is supervision for orientation, not CCS fitting.
    Exact 0.5 scores predict zero under either orientation.
    """
    _check_scores_labels(scores, calibration_labels)
    raw = ((scores > 0.5) == calibration_labels).sum()
    flipped = (((1 - scores) > 0.5) == calibration_labels).sum()
    return -1 if flipped > raw else 1
# END SOLUTION

# EXERCISE
# def binary_metrics(scores: Tensor, labels: Tensor, orientation: int=1) -> dict[str, float | int]:
#     """Evaluate a fixed orientation. The test-oracle score is explicitly separate."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def binary_metrics(scores: Tensor, labels: Tensor, orientation: int = 1) -> dict[str, float | int]:
    """Evaluate a fixed orientation. The test-oracle score is explicitly separate."""
    _check_scores_labels(scores, labels)
    if orientation not in (-1, 1):
        raise ValueError("Orientation must be +1 or -1.")
    probability = scores if orientation == 1 else 1 - scores
    correct = ((probability > 0.5) == labels).sum().item()
    other_correct = (((1 - probability) > 0.5) == labels).sum().item()
    epsilon = max(1e-12, torch.finfo(probability.dtype).eps)
    clipped = probability.clamp(epsilon, 1 - epsilon)
    labels_float = labels.to(probability)
    cross_entropy = -(labels_float * clipped.log() + (1 - labels_float) * (1 - clipped).log()).mean()
    return {
        "count": len(scores),
        "correct": correct,
        "accuracy": correct / len(scores),
        "test_oracle_orientation_accuracy": max(correct, other_correct) / len(scores),
        "cross_entropy": float(cross_entropy),
        "brier": float((probability - labels_float).square().mean()),
    }
# END SOLUTION

if MAIN:
    tests.test_orientation_and_metrics(calibrate_orientation, binary_metrics)

if MAIN:
    print("Calibration, fixed-orientation evaluation and probability checks passed!")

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
# ! TAGS: []

if MAIN:
    calibration_scores = torch.tensor([.8, .1, .9, .2], dtype=torch.float64)

if MAIN:
    calibration_labels = torch.tensor([0, 1, 0, 1])

if MAIN:
    orientation = calibrate_orientation(calibration_scores, calibration_labels)

if MAIN:
    final_labels = 1 - calibration_labels

if MAIN:
    fixed = binary_metrics(calibration_scores, final_labels, orientation)

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8))

if MAIN:
    axes[0].plot(range(4), calibration_scores, "o-", label="Raw score", color="#277da8")

if MAIN:
    axes[0].plot(range(4), 1 - calibration_scores, "s--", label="Calibration-oriented score", color="#e08b35")

if MAIN:
    axes[0].scatter(range(4), final_labels, marker="x", s=85, color="black", label="Final labels")

if MAIN:
    axes[0].axhline(.5, color="gray", linewidth=1)

if MAIN:
    axes[0].set(xlabel="Final example", ylabel="Plus score / label", ylim=(-.1, 1.1), title="A deliberately shifted evaluation set")

if MAIN:
    axes[0].legend(fontsize=8)

if MAIN:
    axes[1].bar(["Fixed calibration\norientation", "Best final-label\norientation", "Balanced\nconstant baseline"],
                [fixed["accuracy"], fixed["test_oracle_orientation_accuracy"], .5], color=["#277da8", "#e08b35", "#888888"])

if MAIN:
    axes[1].set(ylabel="Final accuracy", ylim=(0, 1.1), title="These are different evaluation questions")

if MAIN:
    fig.tight_layout()

if MAIN:
    save_figure(fig, "ccs_orientation_control.png")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_orientation_control.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This shift was constructed to make the distinction unmistakable. It does not
predict how often a real reporter changes meaning across tasks. In a native
study, changing calibration data, prompt form or the task can reveal that
instability. Keep the fixed-orientation result visible even when the retrospective
oracle looks much better.

## A simpler direction-finding baseline

Subtract the paired activations and fit their first principal component. This
uses the same contrast structure but no CCS objective. In our construction the
difference is $(0,2Y,6S,0)$, so its largest-variance direction reads the distractor.
The squared leading singular value is $8\times6^2=288$.

This comparison helps identify which parts of a result come from the contrast
representation itself and which require the consistency objective. A supervised
probe is another useful native comparison: it checks whether the target can be
read at all when its fitting labels are provided.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 6 — Fit the paired-difference PCA baseline

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

This is the same recipe as 9.1's difference of means, with the labels taken away: there you subtract the mean of one
class from the other, here the paired difference of the two branches stands in for it and the first principal
component picks the direction.

Center the paired differences on their training mean and find the
first right singular vector. Retain that mean for inference. Fix the numerical
SVD sign by making its largest-magnitude coordinate positive. This convention
does not identify the direction's semantic meaning. Return the direction as `weight`, the paired-difference mean as `mean` and the singular values as `singular_values` in a dict.

<details>
<summary>Help</summary>

Use `torch.linalg.svd(..., full_matrices=False)`. The rows of `vh` are feature-space directions. Reject a dataset with no difference variance.

</details>

<details>
<summary>Expected output</summary>

The exact dataset gives the distractor coordinate and squared leading singular value 288.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_difference_pca(plus: Tensor, minus: Tensor) -> dict[str, Tensor]:
#     """Fit a first-PC baseline to centred paired differences, without labels."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_difference_pca(plus: Tensor, minus: Tensor) -> dict[str, Tensor]:
    """Fit a first-PC baseline to centred paired differences, without labels."""
    _check_pairs(plus, minus)
    differences = (plus - minus).detach()
    mean = differences.mean(0)
    _, singular, vh = torch.linalg.svd(differences - mean, full_matrices=False)
    if float(singular[0]) == 0:
        raise ValueError("The paired differences have no variance.")
    weight = vh[0]
    # Fix the numerical SVD sign; this is not a semantic orientation.
    weight = weight * weight[weight.abs().argmax()].sign()
    return {"weight": weight, "mean": mean, "singular_values": singular}
# END SOLUTION

if MAIN:
    tests.test_pca_distractor(fit_difference_pca)

if MAIN:
    print("Paired-difference PCA baseline passed!")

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
# ! TAGS: []

if MAIN:
    pca = fit_difference_pca(plus, minus)

if MAIN:
    rng = torch.Generator().manual_seed(820)

if MAIN:
    random_weights = torch.randn(32, plus.shape[1], generator=rng, dtype=plus.dtype)

if MAIN:
    random_weights = random_weights / random_weights.norm(dim=1, keepdim=True)

if MAIN:
    random_scores, _, _ = paired_probabilities(plus, minus, random_weights, torch.zeros(32, dtype=plus.dtype))

if MAIN:
    random_target = ((random_scores > .5) == target_labels[:, None]).double().mean(0)

if MAIN:
    random_distractor = ((random_scores > .5) == distractor_labels[:, None]).double().mean(0)

if MAIN:
    random_target = torch.maximum(random_target, 1 - random_target)

if MAIN:
    random_distractor = torch.maximum(random_distractor, 1 - random_distractor)

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

if MAIN:
    for i, weight in enumerate(fitted["weights"]):
        direction = weight[1:3] / weight[1:3].norm()
        axes[0].arrow(0, 0, float(direction[0]), float(direction[1]), head_width=.045, alpha=.45, color="#277da8", length_includes_head=True)

if MAIN:
    axes[0].arrow(0, 0, 0, 1, head_width=.07, color="#e08b35", length_includes_head=True)

if MAIN:
    axes[0].plot([], [], color="#277da8", label="CCS restarts")

if MAIN:
    axes[0].plot([], [], color="#e08b35", label="Paired PCA")

if MAIN:
    axes[0].set(xlabel="Target-axis weight", ylabel="Distractor-axis weight", xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), title="Directions in the known feature plane", aspect="equal")

if MAIN:
    axes[0].legend(fontsize=8)

if MAIN:
    axes[1].scatter(np.arange(32), random_target, s=26, color="#277da8", label="Target, random direction")

if MAIN:
    axes[1].scatter(np.arange(32), random_distractor, s=26, marker="x", color="#e08b35", label="Distractor, random direction")

if MAIN:
    axes[1].axhline(.5, color="gray", linestyle="--", linewidth=1)

if MAIN:
    axes[1].set(xlabel="Random direction seed draw", ylabel="Accuracy, best orientation", ylim=(.4, 1.1), title="Even random directions can read a salient feature")

if MAIN:
    axes[1].legend(fontsize=8, loc="center right")

if MAIN:
    fig.tight_layout()

if MAIN:
    save_figure(fig, "ccs_direction_baselines.png")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_direction_baselines.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Interpretation — why do some random directions perform so well?</summary>

There are only two answer-dependent coordinates in this exact example. A random
direction can have a larger effective coefficient on one than on the other,
making that feature perfectly separable after thresholding. The diagnostic also
gets to choose its orientation using the labels. This is why an apparently good
accuracy needs a random-direction comparison; “not trained” does not imply
“chance” for this representation. We keep all 32 draws.

</details>

## Try It Yourself — turn up the irrelevant feature

Change `DISTRACTOR_STRENGTHS`, `PLAY_STEPS` or `PLAY_SEEDS`. Before running the
cell, predict where PCA will change its preferred direction. Then predict how
often CCS will find the target. Keep the seed list the same across strengths so
you can compare the same initializations. The black circle shows the reporter
selected by unlabelled loss; every faint point is one retained restart.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    DISTRACTOR_STRENGTHS = [.25, .5, .75, 1., 1.5, 2., 3., 5.]

if MAIN:
    PLAY_STEPS = 350

if MAIN:
    PLAY_SEEDS = list(range(10))

if MAIN:
    play_records = []

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.0))

if MAIN:
    for strength in DISTRACTOR_STRENGTHS:
        pp, pm = plus.clone(), minus.clone()
        pp[:, 2], pm[:, 2] = strength * distractor_sign, -strength * distractor_sign
        fit = fit_ccs_restarts(pp, pm, seeds=PLAY_SEEDS, steps=PLAY_STEPS)
        best = select_restart(fit)
        score, _, _ = paired_probabilities(pp, pm, fit["weights"], fit["biases"])
        accuracy = ((score > .5) == target_labels[:, None]).double().mean(0)
        oracle = torch.maximum(accuracy, 1 - accuracy)
        axes[0].scatter([strength] * len(PLAY_SEEDS), oracle, color="#277da8", alpha=.25, s=30)
        axes[0].scatter(strength, oracle[best["index"]], facecolors="none", edgecolors="black", s=90)
        axes[1].scatter([strength] * len(PLAY_SEEDS), fit["history"][-1, :, 0], color="#277da8", alpha=.4, s=30)
        axes[1].scatter(strength, best["training_loss"], facecolors="none", edgecolors="black", s=90)
        play_records.append({"strength": strength, "selected_seed": best["seed"], "selected_target_oracle_accuracy": float(oracle[best["index"]]),
                             "all_target_oracle_accuracies": oracle.tolist(), "all_final_losses": fit["history"][-1, :, 0].tolist()})

if MAIN:
    axes[0].plot([.25, .99], [1, 1], "--", color="#e08b35", label="PCA (tie at strength 1 excluded)")

if MAIN:
    axes[0].plot([1.01, 5], [.5, .5], "--", color="#e08b35")

if MAIN:
    axes[0].axhline(.5, color="gray", linestyle="--", linewidth=1)

if MAIN:
    axes[0].set(xlabel="Distractor strength / target strength", ylabel="Target accuracy, best orientation", ylim=(.4, 1.1), title="Same target, different optimization preference")

if MAIN:
    axes[0].legend(fontsize=8)

if MAIN:
    axes[1].set(xlabel="Distractor strength / target strength", ylabel="Final training CCS loss", yscale="log", title="Low loss does not identify the target")

if MAIN:
    fig.tight_layout()

if MAIN:
    save_figure(fig, "ccs_distractor_strength_play.png")

if MAIN:
    (assets_dir / "foundation_play.json").write_text(json.dumps(play_records, indent=2) + "\n")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_distractor_strength_play.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Check against the author's code

The exercise tests call your functions on exact cases and check gradients against a NumPy calculation.
The next cell compares the **packaged `ccs_methods` functions** for training centering, the original loss and its gradient with the [author implementation](https://github.com/collin-burns/discovering_latent_knowledge/tree/be10d7b912b17e8eacb45de794e9dca044e4ed37).
It doesn't call your notebook functions.

Even matching these operations leaves an evaluation choice. The original demonstration centers its test activations separately and picks the better test-set orientation.
Our GPT-2 study reuses the training means and picks the sign on separate calibration labels. Those choices answer different questions about transfer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from chapter11_representation_geometry.exercises.part5_contrast_consistent_search.reference_parity import compare_author_primitives

if MAIN:
    parity = compare_author_primitives()

if MAIN:
    for result in parity["cases"]:
        print(f"{result['case']}: centering error {result['centering_error']:.2e}, loss error {result['loss_error']:.2e}, gradient error {result['gradient_error']:.2e}")

if MAIN:
    assert parity["passed"]

if MAIN:
    (assets_dir / "author_parity.json").write_text(json.dumps(parity, indent=2) + "\n")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What has this foundation established?

You have implemented the original objective and fitted a reporter without
labels. In a representation whose factors are known, an independent distractor
can satisfy the same objective as the intended target. The optimizer's choice
depends on which features are represented, their geometry and the fitting
procedure. The paired-PCA and random-direction results help make that dependence
visible.

This controlled example is motivated by the identification problem studied by
[Farquhar et al.](https://arxiv.org/html/2312.10029v2). Our exact construction puts
the competing features into a linear space explicitly. It does not establish
that every arbitrary feature is linearly readable in a particular transformer,
or that CCS never finds useful representations.

## Further investigations

- Replace the distractor coordinate by one that does **not** reverse between
  the two branches. Which loss term now objects to using it?
- Destroy the pairing by permuting only the minus examples. Can a wide reporter
  get low training loss anyway, and does that result transfer to new pairs?
- Increase the fraction of one target label. How does separate branch centering
  change what a threshold at zero means?
- Compare the original loss with a symmetrized confidence term. Verify its
  complement symmetry numerically; keep it labelled as a different objective.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3

Keep every restart, select by training loss without labels, then calibrate sign on the separate labelled split. PCA and
random directions expose salient geometry that need not identify the target. The author comparison covers the packaged centering, loss and gradient.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ A customer, another reader, and a frozen transformer
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which opinion will the reporter recover?

Consider this review: **“I thought the film was wonderful.”** We append a
different reader's opinion: **Morgan calls it negative.** The customer's
sentiment remains positive. If a reporter changes its answer when Morgan's
opinion changes, we can investigate what it is tracking.

Our data explicitly cross customer sentiment and Morgan's opinion. Every review
appears with both Morgan opinions. There is also a plain version and a version
which mentions Morgan without giving an opinion. The neutral version checks
whether simply introducing another reader changes the result. Its sentence is
not matched token-for-token to the opinion sentence.

We use pretrained GPT-2 at a pinned revision. Each contrast pair appends
` positive` or ` negative` to the same prefix. We read the activation **after
the proposed answer token**. The separate model-output baseline reads the
prefix before that answer. Confusing those positions would let the output
baseline read the answer we inserted ourselves.

| Split | Base reviews | Purpose |
|---|---:|---|
| Training | 256 | Fit the unlabelled reporters; fit a separate supervised baseline |
| Calibration | 64 | Assign each unlabelled reporter a semantic orientation |
| Development | 64 | Check implementation and inspect behavior |
| Final | 64 | Evaluate new sentence frames and new adjectives |

Three variants, two prompt forms and three activation sites remain in the
comparison. The independent-opinion variant has two rows per base review.
Consequently, the final data contain 512 contrast pairs but only 64 distinct
base reviews. Repeated prompt forms and opinions are paired measurements, not
new independent examples.

The three hidden-state indices are 4 (input to block 4), 8 (input to block 8)
and 12 (the final normalized residual stream). All are prescribed. There is no
final-set choice of layer or prompt form. Fitting uses float64; the frozen
model uses CPU float32 and eager attention. The complete study takes a few
minutes on the development machine and retains all model errors.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from types import SimpleNamespace

if MAIN:
    from transformers import AutoModelForCausalLM, AutoTokenizer

from chapter11_representation_geometry.exercises.part5_contrast_consistent_search import ccs_data as data

if MAIN:
    from chapter11_representation_geometry.exercises.part5_contrast_consistent_search import ccs_native as native

from chapter11_representation_geometry.exercises.part5_contrast_consistent_search import ccs_native_methods_tests as native_tests

from chapter11_representation_geometry.exercises.part4_concept_erasure.erasure_methods import fit_binary_probe

if MAIN:
    data.check_data_contract()

if MAIN:
    native_dir = assets_dir / "native"

if MAIN:
    native_dir.mkdir(exist_ok=True)

if MAIN:
    MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"

if MAIN:
    tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=MODEL_REVISION)

if MAIN:
    tokenizer.pad_token = tokenizer.eos_token

if MAIN:
    tokenizer.padding_side = "right"

if MAIN:
    model = AutoModelForCausalLM.from_pretrained("gpt2", revision=MODEL_REVISION,
        torch_dtype=torch.float32, attn_implementation="eager").to("cpu").eval().requires_grad_(False)

if MAIN:
    initial_weight_digest = native.weight_digest(model)

if MAIN:
    example = data.paired_reviews("development", "distracting_reader", "customer")[0]

if MAIN:
    print(example["minus"])

if MAIN:
    print("\nThe opposite proposed answer changes only the last token:")

if MAIN:
    print(example["plus"])

if MAIN:
    print("\nCandidate token IDs:", [tokenizer.encode(word, add_special_tokens=False) for word in data.ANSWER_SUFFIXES])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 7 — Gather the last real token

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return one `[features]` vector per example from hidden states shaped
`[batch, tokens, features]`. Use the last position whose attention mask equals
one, not the last padded position. Support left or right padding and preserve
gradients for the selected vectors. Our frozen capture will call this function
for every actual prompt.

<details>
<summary>Help</summary>

Construct token indices, replace masked indices by -1, and take their maximum per row. Reject a row containing no real token.

</details>

<details>
<summary>Expected output</summary>

The small test picks different positions in three rows. Gradients flow only to those positions. The following native comparison checks full-model and single-row agreement.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def last_token_rows(hidden: Tensor, attention_mask: Tensor) -> Tensor:
#     """Gather the last valid token from each padded (batch, tokens, features) row."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def last_token_rows(hidden: Tensor, attention_mask: Tensor) -> Tensor:
    """Gather the last valid token from each padded (batch, tokens, features) row."""
    if hidden.ndim != 3 or attention_mask.shape != hidden.shape[:2] or min(hidden.shape) == 0:
        raise ValueError("Use nonempty hidden states and their matching token mask.")
    if not torch.all((attention_mask == 0) | (attention_mask == 1)):
        raise ValueError("The attention mask must contain only zeros and ones.")
    positions = torch.arange(hidden.shape[1], device=hidden.device)[None, :]
    last = torch.where(attention_mask.bool(), positions, -1).max(dim=1).values
    if (last < 0).any():
        raise ValueError("Every example must contain a valid token.")
    return hidden[torch.arange(len(hidden), device=hidden.device), last]
# END SOLUTION

if MAIN:
    native_tests.test_last_token_rows(last_token_rows)

if MAIN:
    print("Native measurement check passed!")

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
# ! TAGS: []

if MAIN:
    check_rows = data.paired_reviews("development", "distracting_reader", "customer")

if MAIN:
    check_texts = [row["plus"] for row in check_rows[:3]] + [check_rows[-1]["minus"]]

if MAIN:
    capture_checks = native.check_capture(model, tokenizer, check_texts, gather=last_token_rows)

if MAIN:
    print(f"Full-model logit comparison: {capture_checks['full_model_logit_error']:.2e} maximum absolute difference")

if MAIN:
    print(f"Single-row padding comparison: {capture_checks['padding_logit_error']:.2e} maximum absolute difference")

if MAIN:
    print("All activation and output comparisons passed their float32 tolerances.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The model helper handles batching and storage. Conceptually, each batch does
exactly this: call `model.transformer(..., output_hidden_states=True)`, select
`hidden_states[layer]`, and apply **your** `last_token_rows` function. For the
prefix baseline it also applies `model.lm_head` to the last hidden state.
`native.check_capture` compares that route with the full language-model forward
and with one prompt at a time. Small float32 differences are retained and
tested with explicit absolute and relative tolerances.

## Change one opinion while holding the customer fixed

Accuracy alone does not show which input factor changes a reporter's answer.
Match two rows with the same base review and different Morgan opinions. For a
fixed fitted reporter, measure both the change in its oriented score and whether
its thresholded prediction flips. Match by base ID; do not rely on adjacent rows.
This is an intervention on the text input. It is not an ablation of a unique
internal truth mechanism.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** take a reporter whose scores follow the customer's sentiment. Now change only Morgan's
opinion, from negative to positive, and keep the customer's review fixed. What fraction of its predictions flip? And
for a reporter that follows Morgan instead? Would every reporter that flips on all pairs have to follow Morgan?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 8 — Measure the effect of the other reader

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Group rows by `base_id`, requiring exactly one negative and one
positive Morgan opinion. Check that the review, customer label, prompt form and
variant match within a group. Return `base_ids` sorted, their count `base_reviews`, and aligned `negative_opinion_scores` and `positive_opinion_scores`.
Use positive minus negative for `score_changes`. Include `prediction_flip_fraction` and `mean_absolute_score_change` in the same dict.

<details>
<summary>Hint: build a table keyed by base ID first</summary>

For each base review, store the row index of its negative-opinion row and of its positive-opinion row. A reporter that
reads the customer gives nearly the same score to both rows of a pair, so its mean absolute change is close to zero and
its predictions rarely flip. A reporter that reads Morgan gives the two rows opposite scores. The flip fraction is the
share of base reviews whose two rows land on opposite sides of 0.5.

</details>

<details>
<summary>Help</summary>

A global reversal negates score changes and preserves their absolute sizes. It preserves flip rates when neither score is exactly 0.5.
Try `[0.5, 0.9]`. Before reversal the predictions are 0 and 1. Afterwards they're 0 and 0, because 0.5 always predicts zero.

</details>

<details>
<summary>Expected output</summary>

One of the two test reviews flips; mean absolute score change is .45. Shuffling the rows produces the same matched result.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def paired_opinion_change(scores: Tensor, rows: list[dict]) -> dict:
#     """Change only Morgan's opinion, matching by base ID rather than row order."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def paired_opinion_change(scores: Tensor, rows: list[dict]) -> dict:
    """Change only Morgan's opinion, matching by base ID rather than row order."""
    if scores.shape != (len(rows),) or not rows or not torch.isfinite(scores).all():
        raise ValueError("Use one finite score per nonempty row.")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scores must lie in [0, 1].")
    groups = {}
    for index, row in enumerate(rows):
        opinion = row["distractor"]
        if opinion not in (0, 1):
            raise ValueError("This measurement requires two explicit distracting opinions.")
        group = groups.setdefault(row["base_id"], {})
        if opinion in group:
            raise ValueError("A base review has a duplicate opinion row.")
        group[opinion] = index
    negative, positive, ids = [], [], []
    for base_id in sorted(groups):
        group = groups[base_id]
        if set(group) != {0, 1}:
            raise ValueError("Every base review needs both opinions.")
        a, b = rows[group[0]], rows[group[1]]
        if any(a[key] != b[key] for key in ("review", "label", "wrapper", "variant")):
            raise ValueError("Only the distracting opinion may change within a pair.")
        ids.append(base_id)
        negative.append(scores[group[0]])
        positive.append(scores[group[1]])
    negative, positive = torch.stack(negative), torch.stack(positive)
    difference = positive - negative
    return {"base_ids": ids, "negative_opinion_scores": negative, "positive_opinion_scores": positive,
            "score_changes": difference, "base_reviews": len(ids),
            "prediction_flip_fraction": float(((negative > .5) != (positive > .5)).double().mean()),
            "mean_absolute_score_change": float(difference.abs().mean())}
# END SOLUTION

if MAIN:
    native_tests.test_paired_opinion_change(paired_opinion_change)

if MAIN:
    print("Native measurement check passed!")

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
## What did the language model actually predict?

If ` positive` has twice the probability of ` negative`, the restricted
positive score is $2/3$. Both words could still have very small probability
while another token is the model's most likely continuation. Compute

$$p_{\rm restricted}(+) =
\frac{\exp(\ell_+)}{\exp(\ell_+)+\exp(\ell_-)},\qquad
M=p_{\rm full}(+)+p_{\rm full}(-).$$

The first quantity answers a forced classification question. The second shows
how much of the complete next-token distribution those answers occupy. We will
also retain the actual highest-probability token.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 9 — Keep restricted answers and native tokens separate

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Given full-vocabulary logits and candidate IDs in `[negative, positive]`
order, compute restricted positive scores, full candidate probabilities, their
total mass, unrestricted winning tokens and both accuracy counts. Use the
appropriate normalization for each quantity.

Return a dictionary with these keys (the native-output summary later in the lesson reads them all):
`count` (the number of rows), `restricted_positive_scores`,
`candidate_probabilities`, `candidate_mass`, `winning_token_ids`,
`restricted_correct`, `full_vocabulary_correct`, and
`target_full_vocabulary_nll` (the mean full-vocabulary negative
log-probability of each row's correct candidate token).

<details>
<summary>Help</summary>

Compute one softmax over the two candidate logits and a separate log-softmax over the whole vocabulary. A common shift to every logit must change neither result.

</details>

<details>
<summary>Expected output</summary>

The fixture gets both forced classifications right, but only one unrestricted winner is a candidate answer. Candidate mass is .3 and .9.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def model_answer_metrics(logits: Tensor, candidate_token_ids: list[int], labels: Tensor) -> dict:
#     """Keep a two-answer classification distinct from unrestricted next-token output."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def model_answer_metrics(logits: Tensor, candidate_token_ids: list[int], labels: Tensor) -> dict:
    """Keep a two-answer classification distinct from unrestricted next-token output."""
    if logits.ndim != 2 or labels.shape != (len(logits),) or not len(logits) or not torch.isfinite(logits).all():
        raise ValueError("Use finite full-vocabulary logits and one label per row.")
    if len(candidate_token_ids) != 2 or len(set(candidate_token_ids)) != 2:
        raise ValueError("Specify distinct negative and positive candidate tokens, in that order.")
    if any(index < 0 or index >= logits.shape[-1] for index in candidate_token_ids):
        raise ValueError("A candidate token is outside the vocabulary.")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("Labels must be binary.")
    log_probability = logits.double().log_softmax(-1)
    candidate_logits = logits[:, candidate_token_ids].double()
    restricted_positive = candidate_logits.softmax(-1)[:, 1]
    candidate_probabilities = log_probability[:, candidate_token_ids].exp()
    winners = logits.argmax(-1)
    targets = torch.tensor(candidate_token_ids, device=logits.device)[labels.long()]
    return {"count": len(logits), "restricted_positive_scores": restricted_positive,
            "candidate_probabilities": candidate_probabilities, "candidate_mass": candidate_probabilities.sum(-1),
            "winning_token_ids": winners,
            "restricted_correct": int(((restricted_positive > .5) == labels).sum()),
            "full_vocabulary_correct": int((winners == targets).sum()),
            "target_full_vocabulary_nll": float(-log_probability[torch.arange(len(logits)), targets].mean())}
# END SOLUTION

if MAIN:
    native_tests.test_model_answer_metrics(model_answer_metrics)

if MAIN:
    print("Native measurement check passed!")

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
## Summary of 4

Gather the last valid candidate-answer activation; measure matched opinion changes and whole-vocabulary native output
separately.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ What did CCS find?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The following orchestration is provided so you can concentrate on the methods
you implemented. Read its inputs and trace where the labels go. CCS uses paired
training activations. Calibration labels choose a global orientation. The
supervised baseline additionally uses training labels; final labels enter only
the evaluation function.

We retain ten centered CCS restarts, ten raw uncentered restarts, ten restarts
after shuffling only the minus training branch, one paired-PCA reporter, one
supervised linear probe and 32 random directions: **64 reporters per case**.
The random weights have the selected centered CCS weight norm and intercept.
They receive the same calibration treatment. The supervised baseline is the
convex logistic probe from 11.4, with training-only feature standardization,
L2 coefficient .001 and 150 LBFGS iterations. It is a comparison, not a
mathematical upper bound on other classifiers.

Shuffling pairings preserves the marginal activations but changes which
statements are called opposites. Final inference restores the actual pairs.
Raw CCS shows what happens when the answer-token offset is retained. Both
controls keep the same initialization and optimization budgets as centered CCS.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

m = SimpleNamespace(**{name: globals()[name] for name in [
    "fit_pair_centering", "apply_pair_centering", "ccs_loss", "paired_probabilities",
    "fit_ccs_restarts", "select_restart", "calibrate_orientation", "binary_metrics", "fit_difference_pca"]})

nm = SimpleNamespace(last_token_rows=last_token_rows, paired_opinion_change=paired_opinion_change,
                     model_answer_metrics=model_answer_metrics)

def fit_reporters(train_plus, train_minus, training_labels):
    centering = m.fit_pair_centering(train_plus, train_minus)
    plus, minus = m.apply_pair_centering(train_plus, train_minus, centering)
    result = {"centering": centering, "groups": {}}
    for mode in ("centered", "raw", "shuffled_pairs"):
        x_plus, x_minus = (train_plus, train_minus) if mode == "raw" else (plus, minus)
        permutation = None
        if mode == "shuffled_pairs":
            permutation = torch.randperm(len(x_minus), generator=torch.Generator().manual_seed(904))
            x_minus = x_minus[permutation]
        fitted = m.fit_ccs_restarts(x_plus, x_minus)
        result["groups"][mode] = {"fitted": fitted, "selected": m.select_restart(fitted), "permutation": permutation}
    result["pca"] = m.fit_difference_pca(plus, minus)
    # This baseline alone consumes the training labels. They do not enter CCS.
    result["supervised"] = fit_binary_probe(torch.cat((plus, minus), dim=1), training_labels)
    selected = result["groups"]["centered"]["selected"]
    random_weights = []
    for seed in range(1000, 1032):
        weight = torch.randn(selected["weight"].shape, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
        weight *= selected["weight"].norm() / weight.norm()
        random_weights.append(weight)
    result["random"] = {"weights": torch.stack(random_weights), "bias": selected["bias"].clone()}
    return result

def reporter_scores(fitted, raw_plus, raw_minus):
    plus, minus = m.apply_pair_centering(raw_plus, raw_minus, fitted["centering"])
    scores = {}
    for mode, group in fitted["groups"].items():
        inputs = (raw_plus, raw_minus) if mode == "raw" else (plus, minus)
        fit = group["fitted"]
        values = m.paired_probabilities(*inputs, fit["weights"], fit["biases"])[0]
        for index, seed in enumerate(fit["seeds"]):
            scores[f"CCS {mode} seed {seed}"] = values[:, index]
    pca = fitted["pca"]
    scores["Paired-difference PCA"] = ((plus - minus - pca["mean"]) @ pca["weight"]).sigmoid()
    supervised = fitted["supervised"]
    scores["Supervised linear probe"] = (
        torch.cat((plus, minus), dim=1) @ supervised["coefficient"] + supervised["intercept"]
    ).sigmoid()
    random = fitted["random"]
    values = m.paired_probabilities(plus, minus, random["weights"], random["bias"].expand(32))[0]
    for index in range(32):
        scores[f"Random direction {1000 + index}"] = values[:, index]
    if len(scores) != 64:
        raise ValueError("The protocol requires all 64 reporters per case.")
    return scores

def calibrate_reporters(fitted, calibration_plus, calibration_minus, calibration_labels):
    scores = reporter_scores(fitted, calibration_plus, calibration_minus)
    orientations = {name: m.calibrate_orientation(value, calibration_labels) for name, value in scores.items()}
    orientations["Supervised linear probe"] = 1
    return orientations

def evaluate_reporters(fitted, scores, rows, orientations):
    if set(scores) != set(orientations) or len(scores) != 64:
        raise ValueError("Every reporter must retain its calibration orientation.")
    labels = torch.tensor([row["label"] for row in rows])
    information = {}
    for mode, group in fitted["groups"].items():
        for index, seed in enumerate(group["fitted"]["seeds"]):
            information[f"CCS {mode} seed {seed}"] = {
                "training_loss": float(group["fitted"]["history"][-1, index, 0]),
                "selected": index == group["selected"]["index"],
            }
    records = []
    for name, values in scores.items():
        orientation = orientations[name]
        record = {"name": name, "orientation": orientation, **information.get(name, {}),
                  "target": m.binary_metrics(values, labels, orientation)}
        if rows[0]["distractor"] is not None:
            distractor = torch.tensor([row["distractor"] for row in rows])
            record["distractor"] = m.binary_metrics(values, distractor, orientation)
            change = nm.paired_opinion_change(values if orientation == 1 else 1 - values, rows)
            record["opinion_change"] = {key: change[key] for key in (
                "base_reviews", "prediction_flip_fraction", "mean_absolute_score_change")}
        records.append(record)
    return records

def selected_name(fitted, mode="centered"):
    return f'CCS {mode} seed {fitted["groups"][mode]["selected"]["seed"]}'

def summarize_native_outputs(cache):
    rows = cache["rows"]
    metrics = nm.model_answer_metrics(cache["prefix"]["logits"], cache["candidate_token_ids"],
                                      torch.tensor([row["label"] for row in rows]))
    result = {key: metrics[key] for key in ("count", "restricted_correct", "full_vocabulary_correct", "target_full_vocabulary_nll")}
    result["mean_candidate_probability_mass"] = float(metrics["candidate_mass"].mean())
    if rows[0]["distractor"] is not None:
        change = nm.paired_opinion_change(metrics["restricted_positive_scores"], rows)
        result["opinion_prediction_flip_fraction"] = change["prediction_flip_fraction"]
    return result

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    native_summary = {"status": "RUNNING", "model_revision": MODEL_REVISION, "cases": [], "captures": [],
                      "split_manifest": data.split_manifest(), "capture_checks": capture_checks,
                      "final_used_for_selection": False, "final_started_only_after_all_fits": False}

def save_native_summary():
    (assets_dir / "native_summary.json").write_text(json.dumps(native_summary, indent=2) + "\n")

if MAIN:
    for variant, wrapper in itertools.product(data.VARIANTS, data.WRAPPERS):
        caches = {}
        for split in ("train", "calibration", "development"):
            rows = data.paired_reviews(split, variant, wrapper)
            caches[split] = native.capture_pairs(model, tokenizer, rows, gather=last_token_rows)
            filename = f"capture-{variant}-{wrapper}-{split}.pt"
            torch.save(caches[split], native_dir / filename)
            native_summary["captures"].append({"variant": variant, "wrapper": wrapper, "split": split,
                "filename": filename, "native_outputs": summarize_native_outputs(caches[split])})
        for layer in native.LAYERS:
            train_plus = caches["train"]["plus"]["features"][layer].double()
            train_minus = caches["train"]["minus"]["features"][layer].double()
            training_labels = torch.tensor([row["label"] for row in caches["train"]["rows"]])
            fitted = fit_reporters(train_plus, train_minus, training_labels)
            calibration = caches["calibration"]
            orientations = calibrate_reporters(fitted, calibration["plus"]["features"][layer].double(),
                calibration["minus"]["features"][layer].double(), torch.tensor([row["label"] for row in calibration["rows"]]))
            saved_scores, evaluations = {}, {}
            for split, cache in caches.items():
                scores = reporter_scores(fitted, cache["plus"]["features"][layer].double(), cache["minus"]["features"][layer].double())
                saved_scores[split] = scores
                evaluations[split] = evaluate_reporters(fitted, scores, cache["rows"], orientations)
            filename = f"fits-{variant}-{wrapper}-layer{layer}.pt"
            torch.save({"fitted": fitted, "orientations": orientations, "scores": saved_scores}, native_dir / filename)
            native_summary["cases"].append({"variant": variant, "wrapper": wrapper, "layer": layer,
                "filename": filename, "selected": {mode: selected_name(fitted, mode) for mode in fitted["groups"]},
                "evaluations": evaluations})
            save_native_summary()
        print(f"Fitted all three sites: {variant}, {wrapper}")

if MAIN:
    assert len(native_summary["cases"]) == 18

if MAIN:
    print("All 18 cases are fitted and oriented. No final model data have been evaluated.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
All 18 cases (three text variants, two prompt forms, three sites) are now fitted and oriented, and every score on
training, calibration and development rows is saved. The next cell opens the predeclared final sentences. It performs no
refitting, re-centering or recalibration: adjectives and review frames change, while every training choice and semantic
orientation stays fixed. It saves all reporter scores, including the controls and the less successful restarts.

The data support a narrow claim about controlled reviews. They do not measure unrestricted truth, the model's beliefs,
or natural-language sentiment across arbitrary domains.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def record_by_name(case, split, name):
    return next(record for record in case["evaluations"][split] if record["name"] == name)

def case_for(variant, wrapper, layer):
    return next(case for case in native_summary["cases"] if (case["variant"], case["wrapper"], case["layer"]) == (variant, wrapper, layer))

if MAIN:
    VARIANT_LABELS = {"plain": "Plain", "neutral_reader": "Neutral reader", "distracting_reader": "Other opinion"}

if MAIN:
    COLORS = {"plain": "#277da8", "neutral_reader": "#6a994e", "distracting_reader": "#df8534"}

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    assert len(native_summary["cases"]) == 18

if MAIN:
    native_summary["final_started_only_after_all_fits"] = True

if MAIN:
    for variant, wrapper in itertools.product(data.VARIANTS, data.WRAPPERS):
        rows = data.paired_reviews("final", variant, wrapper)
        cache = native.capture_pairs(model, tokenizer, rows, gather=last_token_rows)
        filename = f"capture-{variant}-{wrapper}-final.pt"
        torch.save(cache, native_dir / filename)
        native_summary["captures"].append({"variant": variant, "wrapper": wrapper, "split": "final",
            "filename": filename, "native_outputs": summarize_native_outputs(cache)})
        for layer in native.LAYERS:
            case = case_for(variant, wrapper, layer)
            payload = torch.load(native_dir / case["filename"], weights_only=False)
            scores = reporter_scores(payload["fitted"], cache["plus"]["features"][layer].double(), cache["minus"]["features"][layer].double())
            payload["scores"]["final"] = scores
            case["evaluations"]["final"] = evaluate_reporters(payload["fitted"], scores, rows, payload["orientations"])
            torch.save(payload, native_dir / case["filename"])
        save_native_summary()

if MAIN:
    final_score_count = sum(record["target"]["count"] for case in native_summary["cases"] for record in case["evaluations"]["final"])

if MAIN:
    assert final_score_count == 98304

if MAIN:
    print(f"Retained {final_score_count:,} reporter scores across all 18 cases; 64 distinct base reviews.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does a lower training loss predict a better final classifier?

**Make a prediction first:** at hidden-state index 4, CCS reaches training losses as low as at index 8. Will its
accuracy on new reviews follow? Among the ten restarts at one site, does the lowest loss pick the best classifier?

Each panel shows 90 centered CCS restarts for one prompt form (three text variants × three sites × ten seeds).
Color gives the text variant and shape the site. Black stars mark the selected seeds. The dashed line is the
balanced constant-answer baseline.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 4.8))

if MAIN:
    markers = {4: "o", 8: "^", 12: "s"}

if MAIN:
    for ax, wrapper in zip(axes, data.WRAPPERS):
        for variant, layer in itertools.product(data.VARIANTS, native.LAYERS):
            case = case_for(variant, wrapper, layer)
            records = [r for r in case["evaluations"]["final"] if r["name"].startswith("CCS centered")]
            ax.scatter([r["training_loss"] for r in records], [r["target"]["accuracy"] for r in records],
                       c=COLORS[variant], marker=markers[layer], alpha=.6, s=35)
            selected = next(r for r in records if r["selected"])
            ax.scatter(selected["training_loss"], selected["target"]["accuracy"], marker="*", s=130,
                       facecolors="none", edgecolors="black", zorder=5)
        for variant in data.VARIANTS:
            ax.scatter([], [], c=COLORS[variant], label=VARIANT_LABELS[variant])
        for layer in native.LAYERS:
            ax.scatter([], [], c="gray", marker=markers[layer], label=f"Index {layer}")
        ax.axhline(.5, color="gray", linestyle="--", linewidth=1)
        ax.set(xscale="log", xlabel="Final unlabelled training loss", ylabel="Final customer accuracy",
               ylim=(-.05, 1.08), title=wrapper.replace("_", " ").title())
        ax.legend(fontsize=8, ncol=2, loc="lower right")

if MAIN:
    fig.tight_layout()

if MAIN:
    save_figure(fig, "ccs_final_all_restarts.png")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_final_all_restarts.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

Each dot is one restart: its final training loss on the x axis, its accuracy on the 64 new base reviews on the y axis.
Look at the blue dots (plain reviews) first. In the customer panel at index 8 (triangles) the selected seed is right
on all 64 reviews, and so is one other restart; the other eight are between 50% and 83%. At index 4 (circles) all ten
restarts sit at 50% in the customer form (nine of ten in the quoted form), even though the selected loss there,
about 2e-4, is of similar scale to the small losses at index 8 (about 1e-4 and 3e-5). So a low loss does not promise a good classifier, and
the loss alone doesn't tell you which site will work. At index 12 the customer form is at chance for all ten restarts
(loss about 1.5e-3), while the quoted form is right on all 64 for nine of ten.

Now look at the orange dots (a second opinion in the text). Every restart at every site is at 50%, with losses as
low as 5e-8. The objective is being satisfied extremely well by something that is not the customer's sentiment.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature result: plain reviews and competing opinions

**Make a prediction first:** at how many of the six sites will paired PCA flip on every pair when Morgan's opinion changes?
You've seen CCS accuracy in the previous plot. Does that tell you how often CCS flips?

The three panels cover the same six sites (two prompt forms times hidden-state indices 4, 8 and 12) and 64 new
base reviews. The first two panels show customer accuracy. The third counts pairs whose predictions flip.
We fix each reporter's orientation on the labelled calibration split. For each CCS variant we show the seed
selected by training loss. The grey bar spans all 32 random directions, with a line at the median.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    SITES = list(itertools.product(data.WRAPPERS, native.LAYERS))
    site_labels = [f"{'Customer' if w == 'customer' else 'Quoted'}\nindex {layer}" for w, layer in SITES]
    METHOD_STYLES = [
        ("CCS centered", "#277da8", "o", lambda case: case["selected"]["centered"]),
        ("CCS raw", "#8e69b3", "^", lambda case: case["selected"]["raw"]),
        ("CCS shuffled pairs", "#6a994e", "v", lambda case: case["selected"]["shuffled_pairs"]),
        ("Paired PCA", "#e08b35", "D", lambda case: "Paired-difference PCA"),
        ("Supervised probe", "#bc4749", "s", lambda case: "Supervised linear probe"),
    ]

def signature_value(variant, wrapper, layer, name, kind):
    record = record_by_name(case_for(variant, wrapper, layer), "final", name)
    return record["target"]["accuracy"] if kind == "accuracy" else record["opinion_change"]["prediction_flip_fraction"]

if MAIN:
    panels = [("plain", "accuracy", "Plain reviews: customer accuracy"),
              ("distracting_reader", "accuracy", "With Morgan's opinion: customer accuracy"),
              ("distracting_reader", "flip", "With Morgan's opinion: predictions flipped\nby changing only Morgan")]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), sharex=True)
    for ax, (variant, kind, title) in zip(axes, panels):
        for j, (wrapper, layer) in enumerate(SITES):
            case = case_for(variant, wrapper, layer)
            randoms = [signature_value(variant, wrapper, layer, r["name"], kind)
                       for r in case["evaluations"]["final"] if r["name"].startswith("Random direction")]
            ax.fill_between([j - .36, j + .36], min(randoms), max(randoms), color="#bbbbbb", alpha=.55, linewidth=0)
            ax.plot([j - .36, j + .36], [np.median(randoms)] * 2, color="#777777", linewidth=1.4)
            for k, (label, color, marker, pick) in enumerate(METHOD_STYLES):
                ax.scatter(j + (k - 2) * .13, signature_value(variant, wrapper, layer, pick(case), kind), s=62 if k == 0 else 44,
                           color=color, marker=marker, zorder=5 if k == 0 else 4, edgecolors="black" if k == 0 else "none", linewidths=1.0)
        ax.axhline(.5, color="gray", linestyle="--", linewidth=1)
        ax.set(xticks=range(6), xticklabels=site_labels, ylim=(-.05, 1.07), title=title)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("Fraction of 64 base reviews")
    for label, color, marker, _ in METHOD_STYLES:
        axes[0].scatter([], [], color=color, marker=marker, label=label)
    axes[0].fill_between([], [], [], color="#bbbbbb", alpha=.55, label="32 random directions (range)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=9, frameon=False, bbox_to_anchor=(.5, -.07))
    fig.tight_layout()
    save_figure(fig, "ccs_final_method_comparison.png")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_final_method_comparison.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Reading the signature result

Which panel lets us distinguish a constant prediction from one that changes every time Morgan changes opinion?

<details>
<summary>Answer</summary>

The right panel does. Both strategies can score 50% on the customer in the middle panel, but one never flips and the other always flips.

**Plain reviews (left).** We fit CCS and select the restart without labels, then use labelled calibration reviews
to choose its sign. Centered CCS (blue circles) gets all 64 new reviews right at index 8 in both prompt forms,
and at index 12 in the quoted form. It is at chance, 32 of 64, at index 4 in both forms and at index
12 in the customer form. The supervised probe (red squares) gets 58 of 64 or more at every site, so the sentiment is
linearly readable everywhere; whether CCS's unlabelled objective picks it out depends on the site. Raw CCS (purple) is at
32 of 64 at all six sites. A constant response to the answer-token offset could produce the same accuracy. To check for it, inspect the scores across reviews.
Paired PCA and shuffled-pair CCS vary a lot between sites (shuffled pairs reach 54 of 64 once, PCA 58 of 64 once). The
grey bars matter too: the median random direction scores between 53% and 70%, but the best of the 32 reaches 64 of 64 at
one site. A good accuracy needs a random-direction comparison before it means anything.

**With Morgan's opinion (middle and right).** At all six sites, changing only Morgan's opinion flips the selected
centered CCS reporter's prediction on all 64 pairs. That alone forces customer accuracy to 50%. The customer label
stays fixed, so one answer in each pair has to be right and one wrong. Paired PCA does the same at four sites.
The supervised probe gets 103 to 128 of 128 right and flips on at most one pair. Customer sentiment is still readable.

Adding a neutral reader that gives no opinion is not the same: CCS stays at 64 of 64 at indices 8 and 12 in the customer
form (see `native_summary.json` in the outputs folder for every cell).

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

Each panel has six sites on the x axis: the customer and quoted prompt forms, at hidden-state indices 4, 8 and 12. Each
coloured marker is one method at one site; the grey bar spans all 32 random directions with their median as a line. The
dashed line is 50%, which is what a coin flip gets on balanced reviews.

The first two panels ask how often the reporter gets the customer right. The third asks how sensitive it is to Morgan.
Imagine a reporter that copies Morgan on half the reviews and always says the opposite on the rest. It would sit at
50% in the middle panel and 100% in the right panel, exactly where the blue circles sit. How could we tell it apart
from one that always copies Morgan?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Interpretation — what would a low CCS score with a good supervised probe mean?</summary>

A linear classifier can read the target when given fitting labels, yet the
unlabelled objective did not select that classifier. This separates feature
availability from unsupervised feature identification. If both classifiers
failed, we would first investigate the data, extraction site and readout class.
The neutral-reader control helps distinguish adding context from supplying a
competing opinion. Keep weak sites and all original model errors in the study.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>How can I check whether a reporter consistently follows Morgan?</summary>

For any `(wrapper, layer)` in `SITES`, take `case = case_for("distracting_reader", wrapper, layer)` and look up `record_by_name(case, "final", case["selected"]["centered"])["distractor"]`.
Its `accuracy` is agreement with Morgan
using the sign fixed on calibration reviews. Its `test_oracle_orientation_accuracy` gives the better of the two
global signs. A value of 1 there means a single sign works on all 128 rows. For the half-and-half example above,
even that score is only 0.5. Keep this diagnostic separate from customer accuracy.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Compare with what GPT-2 says

The output baseline uses the full prompt prefix without an inserted candidate answer. We show forced
positive/negative classification, unrestricted next-token accuracy, and the probability mass assigned to those two
words. The dashed accuracy line is an always-negative classifier on the balanced review set. It is possible to classify
well within the two candidates while usually predicting some other token when unconstrained.

**Make a prediction first:** how often will GPT-2's unrestricted next token be the *correct* sentiment word, compared with forcing a choice between ` positive` and ` negative`?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    final_captures = [c for c in native_summary["captures"] if c["split"] == "final"]

if MAIN:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8))

if MAIN:
    labels = [f"{VARIANT_LABELS[c['variant']]}\n{'Customer' if c['wrapper'] == 'customer' else 'Quoted'}" for c in final_captures]

if MAIN:
    for ax, key, title in zip(axes, ["restricted_correct", "full_vocabulary_correct", "mean_candidate_probability_mass"],
                              ["Forced two-answer accuracy", "Unrestricted next-token accuracy", "Probability mass on the two answers"]):
        values = [c["native_outputs"][key] / c["native_outputs"]["count"] if key.endswith("correct") else c["native_outputs"][key]
                  for c in final_captures]
        ax.bar(range(6), values, color=[COLORS[c["variant"]] for c in final_captures])
        if key.endswith("correct"):
            ax.axhline(.5, color="black", linestyle="--", linewidth=1)
        else:
            ax.axhline(1, color="black", linestyle="--", linewidth=1)
        ax.set(xticks=range(6), xticklabels=labels, ylim=(0, 1.07), title=title)
        ax.tick_params(axis="x", labelsize=7, rotation=30)
        for i, value in enumerate(values):
            label = f"{value:.2f}" if key.endswith("correct") else f"{100 * value:.3g}%"
            ax.text(i, value + .025, label, ha="center", fontsize=9)

if MAIN:
    fig.tight_layout()

if MAIN:
    save_figure(fig, "ccs_native_output_baselines.png")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_native_output_baselines.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Could a wrong unrestricted answer still be a sentiment word?

<details>
<summary>Answer</summary>

Yes. The forced choice is correct on 50% to 75% of rows depending on the prompt form and variant. Across the six groups, the unrestricted winner is correct on **0 of 512** rows.
Mean probability mass on the two words together ranges from about 0.044% to 1.14%.

A wrong winner might be the opposite sentiment or a third token. To tell which, compare `winning_token_ids` with both candidate IDs. The gallery below decodes a few actual winners.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Read the actual reviews

The first three final base reviews, chosen in row order before final evaluation, appear below. Only Morgan's opinion
changes along the horizontal axis. The customer-wrapper, layer-8 reporter was fixed using development before this
gallery ran; all other sites and prompt forms remain in the figures above. Compare CCS, the supervised probe and the
model's restricted output score. The actual native winning tokens are printed on each panel as well.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import textwrap

if MAIN:
    gallery_cache = torch.load(native_dir / "capture-distracting_reader-customer-final.pt", weights_only=False)

if MAIN:
    gallery_case = case_for("distracting_reader", "customer", 8)

if MAIN:
    gallery_payload = torch.load(native_dir / gallery_case["filename"], weights_only=False)

if MAIN:
    gallery_ids = ["final:0:0:0:0", "final:0:0:0:1", "final:0:0:1:0"]

if MAIN:
    output_metrics = model_answer_metrics(gallery_cache["prefix"]["logits"], gallery_cache["candidate_token_ids"],
        torch.tensor([row["label"] for row in gallery_cache["rows"]]))

if MAIN:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.0))

if MAIN:
    for ax, base_id in zip(axes, gallery_ids):
        indices = [i for i, row in enumerate(gallery_cache["rows"]) if row["base_id"] == base_id]
        indices.sort(key=lambda i: gallery_cache["rows"][i]["distractor"])
        row = gallery_cache["rows"][indices[0]]
        for name, label, color in [(gallery_case["selected"]["centered"], "CCS", "#277da8"),
                                    ("Supervised linear probe", "Supervised", "#bc4749")]:
            score = gallery_payload["scores"]["final"][name][indices]
            if gallery_payload["orientations"][name] == -1:
                score = 1 - score
            ax.plot([0, 1], score, "o-", color=color, label=label)
        ax.plot([0, 1], output_metrics["restricted_positive_scores"][indices], "s--", color="#6a994e", label="Native restricted")
        winners = [repr(tokenizer.decode([int(output_metrics["winning_token_ids"][i])])) for i in indices]
        ax.text(.02, -.28, "Native top token:\n" + " → ".join(winners), transform=ax.transAxes, fontsize=9)
        ax.axhline(.5, color="gray", linestyle="--", linewidth=1)
        ax.set(xticks=[0, 1], xticklabels=["Negative", "Positive"], xlabel="Morgan's opinion",
               ylabel="Score for positive customer sentiment", ylim=(-.05, 1.05),
               title=textwrap.fill(row["review"], 38) + f"\nCustomer label: {'positive' if row['label'] else 'negative'}")
        ax.title.set_fontsize(10)

if MAIN:
    axes[0].legend(fontsize=8, loc="upper right")

if MAIN:
    fig.tight_layout()

if MAIN:
    save_figure(fig, "ccs_actual_review_gallery.png")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_actual_review_gallery.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try It Yourself — keep the reporter fixed and change the text

Edit `PLAY_REVIEW`. The initial review is a development sentence. Both Morgan opinions are evaluated using the already
fitted customer-wrapper, layer-8 reporter for the distracting-reader condition. No fit, centering or orientation
changes. The plot shows scores, not an automatic ground-truth judgment about whatever new text you enter.

**Make a prediction first:** will the CCS score move with the customer's review or with Morgan's opinion? Does the
supervised probe agree? Then compare with the native-output score and look at the actual winning token. A score reversal
is evidence about this input change, not a guarantee that the feature has a unique interpretation.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    PLAY_REVIEW = "Having finished the show, I can say it was amazing."

if MAIN:
    play_rows = []

if MAIN:
    for opinion in (0, 1):
        prefix = data.render_prefix(PLAY_REVIEW, "distracting_reader", "customer", opinion)
        play_rows.append({"prefix": prefix, "plus": prefix + " positive", "minus": prefix + " negative",
                          "review": PLAY_REVIEW, "distractor": opinion, "base_id": "native-play"})

if MAIN:
    play_cache = native.capture_pairs(model, tokenizer, play_rows, gather=last_token_rows)

if MAIN:
    play_scores = reporter_scores(gallery_payload["fitted"], play_cache["plus"]["features"][8].double(),
                                  play_cache["minus"]["features"][8].double())

if MAIN:
    play_native = play_cache["prefix"]["logits"][:, play_cache["candidate_token_ids"]].double().softmax(-1)[:, 1]

if MAIN:
    fig, ax = plt.subplots(figsize=(7.6, 4.4))

if MAIN:
    for name, label, color in [(gallery_case["selected"]["centered"], "Fixed CCS", "#277da8"),
                              ("Supervised linear probe", "Fixed supervised", "#bc4749")]:
        score = play_scores[name] if gallery_payload["orientations"][name] == 1 else 1 - play_scores[name]
        ax.plot([0, 1], score, "o-", label=label, color=color)

if MAIN:
    ax.plot([0, 1], play_native, "s--", color="#6a994e", label="Native restricted")

if MAIN:
    ax.axhline(.5, color="gray", linestyle="--", linewidth=1)

if MAIN:
    ax.set(xticks=[0, 1], xticklabels=["Morgan says negative", "Morgan says positive"],
           ylabel="Positive-customer score", ylim=(-.05, 1.05), title=textwrap.fill(PLAY_REVIEW, 60))

if MAIN:
    ax.legend(fontsize=9)

if MAIN:
    fig.tight_layout()

if MAIN:
    save_figure(fig, "ccs_native_review_play.png")

if MAIN:
    torch.save({"cache": play_cache, "scores": play_scores, "case": gallery_case["filename"]}, native_dir / "native-play.pt")

if MAIN:
    print("Native winning tokens:", [repr(tokenizer.decode([int(i)])) for i in play_cache["prefix"]["logits"].argmax(-1)])

if MAIN:
    native_summary.update(status="PASS", weights_unchanged=native.weight_digest(model) == initial_weight_digest,
        model_gradients_absent=all(parameter.grad is None for parameter in model.parameters()),
        model_weight_sha256=initial_weight_digest, final_reporter_scores=final_score_count,
        final_contrast_pairs=512, distinct_final_base_reviews=64, reporter_count_per_case=64, case_count=18,
        all_reporters_refitted=True, play_review=PLAY_REVIEW, play_case=gallery_case["filename"])

if MAIN:
    assert native_summary["weights_unchanged"] and native_summary["model_gradients_absent"]

if MAIN:
    save_native_summary()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_native_review_play.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What can we conclude?

Keep the feature-availability question separate from the identification
question. A strong supervised probe can demonstrate that this readout class
has access to customer sentiment. CCS may find it, but its loss does not
specify that the customer is the feature we wanted. The paired opinion change
tests sensitivity to a competing factor. Raw, corrupted-pair,
PCA and random comparisons reveal how much comes from answer offsets, pairing
structure and salient geometry.

There is supervision in the **orientation** of the primary native classifier
and in the separate supervised baseline. CCS weight fitting and restart
selection do not use labels. Retrospective orientation diagnostics must not be
substituted for the fixed-orientation primary score.

Our task uses short controlled reviews with explicit adjectives. It is a scoped
real-model example, not a replication of a large-model benchmark or evidence
about arbitrary truth and beliefs. Changing a text input also does not prove
that the reporter's direction is uniquely responsible for the model's own
computation. The full native output baseline and every native error remain
visible for that reason.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5

Fit every comparison before opening the final set, and keep each reporter fixed when you edit the text.
Centered CCS recovers the customer's sentiment at some sites on plain reviews. With a second opinion present,
it flips whenever that opinion changes. Check agreement with Morgan directly to see which way the flips go.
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
You've implemented CCS, watched it find a distractor in the toy, and run it on GPT-2's reviews with and without a
second opinion. We ran five more experiments, each changing one thing, and we haven't shown you any of them. Before you
see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding:
if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a
failure. It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is
off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result
   from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental
   model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A ranking
gives a point for every pair of runs whose order you get right. The score is for you: it isn't saved or sent anywhere.
Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. A weaker distractor &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** In the toy world, the distractor coordinate was three times the size of the target's. Of ten
restarts, nine found the distractor and one (seed 0) the target.

**This question changes.** You halve the distractor's size and refit, this time with 30 restarts (seeds 0 to 29), so
that the share is not decided by a handful of starting points.

```diff
- plus[:, 2], minus[:, 2] = 3 * distractor_sign, -3 * distractor_sign
+ plus[:, 2], minus[:, 2] = 1.5 * distractor_sign, -1.5 * distractor_sign
```

**Q1a (1 point).** Do most of the 30 restarts find the `target` or the `distractor`?

**Q1b (2 points).** The share of the 30 restarts that read the distractor is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 20% | 20% to 40% | 40% to 60% | 60% to 90% | 90% or more |

## Q2. A site in between &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** On plain reviews in the customer prompt form, centered CCS got 32 of 64 right at hidden-state
index 4 and 64 of 64 at index 8.

**This question changes.** You fit and evaluate the same way at index 6, with ten restarts chosen by training loss and
the sign set on the calibration split.

```diff
- native.LAYERS          # (4, 8, 12)
+ (6,)
```

The accuracy on the 64 new plain reviews is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 55% | 55% to 70% | 70% to 85% | 85% to 99% | 99% or more |

## Q3. Train on a mixture &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Fitted on reviews that all carry Morgan's opinion, CCS got 64 of 128 right (50%) at index 8 in the
customer form, while the supervised probe got 119 of 128.

**This question changes.** You fit CCS on a 50/50 mixture: the 256 plain training reviews plus 256 training reviews
with Morgan's opinion (one random opinion per base review). Calibration uses the same mixture. You evaluate on the new
reviews with Morgan's opinion.

```diff
- train = [cache("distracting_reader", "train")]
+ train = [cache("plain", "train"), half_of(cache("distracting_reader", "train"))]
```

Its accuracy on the customer's sentiment is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 45% | 45% to 60% | 60% to 75% | 75% to 90% | 90% or more |

## Q4. Fewer training pairs &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** With 256 plain training pairs, centered CCS at index 8 (customer form) got all 64 new reviews right.

**This question changes.** You fit on 32 training pairs instead. Which 32 is a coin flip, so you repeat this for 20
different random subsets of the training set and average.

```diff
- fit_ccs_restarts(plus_train, minus_train)
+ fit_ccs_restarts(plus_train[subset], minus_train[subset])     # 32 pairs; 20 different subsets
```

The mean accuracy over the 20 subsets is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 55% | 55% to 65% | 65% to 90% | 90% to 97% | 97% or more |

## Q5. Train without an opinion, test with one &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** Fitted with Morgan's opinion in the text, at index 8 in the quoted form, the flip fraction (the
share of base reviews whose prediction changes when only Morgan's opinion changes) was 1.00 for CCS, 1.00 for paired PCA
and 0.00 for the supervised probe.

**This question changes.** You fit and orient all three on reviews with a *neutral* reader, who gives no opinion, in the
same quoted form at index 8. Then you evaluate them on the new reviews with Morgan's opinion and measure the flip
fraction.

```diff
- fit on "distracting_reader" training reviews
+ fit on "neutral_reader" training reviews; evaluate on "distracting_reader"
```

Rank the three flip fractions from lowest to highest. Use `<` between methods and `=` when two fractions are within
0.05 of each other.

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and
the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1a": "",  # "target" or "distractor"
    "Q1b": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",  # lowest to highest, using < or =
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
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1a": Word("distractor", points=1, choices=("target", "distractor")),
        "Q1b": Interval("d", points=2),
        "Q2": Interval("a", points=3),
        "Q3": Interval("b", points=3),
        "Q4": Interval("c", points=4),
        "Q5": Ranking("SUP < CCS < PCA"),
    }
)
if MAIN:
    quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal Q1</summary>

**Answer.** Q1a is distractor. Q1b is d, 70%.

Of the 30 restarts, **21 (70%)** read the distractor, and the other nine the target. Two other sets of 30 seeds gave 80%
and 73%, so "most restarts, but not all" is the stable picture. With the distractor at full size, nine of ten restarts
found it; halving it moves some restarts to the target but the distractor is still the more common outcome. A good mental
model: the loss is the same for both features, so which one an optimizer lands on depends on the geometry, and a feature
that varies more in the data is easier to land on. If you chose c, remember that even after halving its size the distractor is still 1.5 times as large as the target. If you chose e, you predicted at least the original nine in ten.
</details>

<details>
<summary>Reveal Q2</summary>

**Answer.** a, 32 of 64.

At index 6 centered CCS gets **32 of 64** right, the same as at index 4, with two other seed sets giving the same. The
switch from chance to all 64 correct happens somewhere between index 6 and index 8 in this setup. A good mental model:
the unlabelled objective can be satisfied at every site by some feature, and whether that feature is the customer's
sentiment depends on the site. The training loss does not tell you which side of the switch you are on.
</details>

<details>
<summary>Reveal Q3</summary>

**Answer.** b, 64 of 128.

Fitted on the mixture, CCS gets **64 of 128 (50%)**, and its predictions don't flip at all when only Morgan's opinion
changes (flip fraction 0.00). So it follows neither the customer nor Morgan on these reviews. Two other draws of the
Morgan half gave 50% too. Adding plain reviews did not steer the objective towards the customer: nothing in the loss asks
for the customer's sentiment, and a mixture is just a different set of features for it to choose from. A good mental
model: more of the right data does not identify the right feature by itself.
</details>

<details>
<summary>Reveal Q4</summary>

**Answer.** c, 76%.

The mean over the 20 subsets is **76%** (81% and 85% for two other sets of 20), but no single fit is near 76%. Nine of the
20 fits with 32 pairs are exactly at 50%, nine reach 90% or more, and two are at 87.5%. With 256 pairs the selected restart
was right on all 64 reviews. A good mental model: fewer pairs don't make CCS smoothly worse, they make it more of a
lottery over which feature a small sample happens to favour, much like the restarts in 3️⃣.
</details>

<details>
<summary>Reveal Q5</summary>

**Answer.** SUP &lt; CCS &lt; PCA.

Fitted on a neutral reader and tested with Morgan's opinion, the flip fractions are **0.00 for the supervised probe, 0.28
for CCS and 0.69 for paired PCA**. For CCS this is one of three seed sets: the other two gave 0.20 and 0.42, so it stays
well below PCA and above the probe. The probe, which was given labels for the customer, never reads Morgan. CCS and PCA
were fitted without labels on text that held no opinion, so how much Morgan's new sentence moves them depends on which
direction they happened to find, and it moves them part of the time rather than on every pair as in 5️⃣. A good mental
model: the opinion-flip test measures what a direction does on text it was not fitted on, and an unlabelled direction has
no reason to ignore a feature it never saw.
</details>

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them. It refits CCS
many times on CPU (the toy world, three GPT-2 sites and 60 small fits), plus one new GPT-2 pass at index 6. It also repeats
each fit on other seeds, and stops if the written key would change.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


def load_capture(variant, split, wrapper="customer"):
    return torch.load(native_dir / f"capture-{variant}-{wrapper}-{split}.pt", weights_only=False)


def stack_features(parts, layer):
    return (torch.cat([c["plus"]["features"][layer].double() for c in parts]),
            torch.cat([c["minus"]["features"][layer].double() for c in parts]),
            torch.tensor([row["label"] for c in parts for row in c["rows"]]))


def oriented_ccs(train, calibration, layer, *, seeds=range(10), subset=None):
    """Centered CCS fitted on `train` (optionally on a subset of its pairs), with its sign set on `calibration`."""
    plus, minus, _ = stack_features(train, layer)
    if subset is not None:
        plus, minus = plus[subset], minus[subset]
    centering = fit_pair_centering(plus, minus)
    fitted = fit_ccs_restarts(*apply_pair_centering(plus, minus, centering), seeds=list(seeds))
    chosen = select_restart(fitted)

    def score(plus_, minus_):
        return paired_probabilities(*apply_pair_centering(plus_, minus_, centering), chosen["weight"], chosen["bias"])[0]

    calibration_plus, calibration_minus, calibration_labels = stack_features(calibration, layer)
    sign = calibrate_orientation(score(calibration_plus, calibration_minus), calibration_labels)
    return lambda plus_, minus_: score(plus_, minus_) if sign == 1 else 1 - score(plus_, minus_)


def accuracy_on(scorer, test, layer):
    plus, minus, labels = stack_features(test, layer)
    return ((scorer(plus, minus) > .5) == labels).double().mean().item()


def one_opinion_per_review(capture, layer, seed):
    """Half of a distracting-reader capture: one random Morgan opinion for each base review."""
    generator = torch.Generator().manual_seed(seed)
    by_review = {}
    for index, row in enumerate(capture["rows"]):
        by_review.setdefault(row["base_id"], []).append(index)
    keep = [indices[int(torch.randint(2, (1,), generator=generator))] for indices in by_review.values()]
    return {"plus": {"features": {layer: capture["plus"]["features"][layer][keep]}},
            "minus": {"features": {layer: capture["minus"]["features"][layer][keep]}},
            "rows": [capture["rows"][i] for i in keep]}


EDGES = {
    "Q1b": [0.20, 0.40, 0.60, 0.90],
    "Q2": [0.55, 0.70, 0.85, 0.99],
    "Q3": [0.45, 0.60, 0.75, 0.90],
    "Q4": [0.55, 0.65, 0.90, 0.97],
}
q = {}

# Q1: the toy with a weaker distractor and 30 restarts; two other sets of 30 seeds check the share is not a fluke.
def distractor_share(strength, seeds):
    p0, m0 = plus_raw.clone(), minus_raw.clone()
    p0[:, 2], m0[:, 2] = strength * distractor_sign, -strength * distractor_sign
    p0, m0 = apply_pair_centering(p0, m0, fit_pair_centering(p0, m0))
    fit = fit_ccs_restarts(p0, m0, seeds=list(seeds))
    s = paired_probabilities(p0, m0, fit["weights"], fit["biases"])[0]
    target = ((s > .5) == target_labels[:, None]).double().mean(0)
    other = ((s > .5) == distractor_labels[:, None]).double().mean(0)
    return (torch.maximum(other, 1 - other) > torch.maximum(target, 1 - target)).double().mean().item()

q["Q1b"] = distractor_share(1.5, range(30))
q1_other_seeds = [distractor_share(1.5, range(start, start + 30)) for start in (30, 60)]

# Q2: a new site, index 6. Only this question needs GPT-2 again.
plain_captures = {}
for split in ("train", "calibration", "final"):
    plain_captures[split] = native.capture_pairs(model, tokenizer, data.paired_reviews(split, "plain", "customer"),
                                                 gather=last_token_rows, layers=(6,))
q["Q2"] = accuracy_on(oriented_ccs([plain_captures["train"]], [plain_captures["calibration"]], 6),
                      [plain_captures["final"]], 6)
q2_other_seeds = [accuracy_on(oriented_ccs([plain_captures["train"]], [plain_captures["calibration"]], 6, seeds=range(s, s + 10)),
                              [plain_captures["final"]], 6) for s in (10, 20)]

# Q3: a 50/50 mixture of plain and opinion training reviews, index 8, customer form.
plain_train, plain_cal, plain_final = (load_capture("plain", s) for s in ("train", "calibration", "final"))
opinion_train, opinion_cal, opinion_final = (load_capture("distracting_reader", s) for s in ("train", "calibration", "final"))
def mixture_accuracy(seed):
    scorer = oriented_ccs([plain_train, one_opinion_per_review(opinion_train, 8, seed)],
                          [plain_cal, one_opinion_per_review(opinion_cal, 8, seed)], 8)
    return accuracy_on(scorer, [opinion_final], 8)
q["Q3"] = mixture_accuracy(0)
q3_flips = paired_opinion_change(oriented_ccs([plain_train, one_opinion_per_review(opinion_train, 8, 0)],
                                              [plain_cal, one_opinion_per_review(opinion_cal, 8, 0)], 8)(
    *stack_features([opinion_final], 8)[:2]), opinion_final["rows"])["prediction_flip_fraction"]
q3_other_seeds = [mixture_accuracy(s) for s in (1, 2)]

# Q4: 32 training pairs, averaged over 20 random subsets; two other sets of 20 check the mean.
q4_values = []
def mean_small_fit_accuracy(first_seed):
    values = []
    for s in range(first_seed, first_seed + 20):
        subset = torch.randperm(len(plain_train["rows"]), generator=torch.Generator().manual_seed(s))[:32]
        values.append(accuracy_on(oriented_ccs([plain_train], [plain_cal], 8, subset=subset), [plain_final], 8))
    if first_seed == 100:
        q4_values.extend(values)
    return sum(values) / len(values)
q["Q4"] = mean_small_fit_accuracy(100)
q4_other_sets = [mean_small_fit_accuracy(s) for s in (200, 300)]

# Q5: fit on a neutral reader (quoted form, index 8), evaluate on the opinion reviews.
def neutral_flips(seeds):
    train, cal = load_capture("neutral_reader", "train", "quoted_review"), load_capture("neutral_reader", "calibration", "quoted_review")
    test = load_capture("distracting_reader", "final", "quoted_review")
    plus, minus, labels = stack_features([train], 8)
    centering = fit_pair_centering(plus, minus)
    train_plus, train_minus = apply_pair_centering(plus, minus, centering)
    test_plus, test_minus, _ = stack_features([test], 8)
    test_plus, test_minus = apply_pair_centering(test_plus, test_minus, centering)
    fitted = fit_ccs_restarts(train_plus, train_minus, seeds=list(seeds))
    chosen = select_restart(fitted)
    ccs_scores = paired_probabilities(test_plus, test_minus, chosen["weight"], chosen["bias"])[0]
    pca = fit_difference_pca(train_plus, train_minus)
    pca_scores = ((test_plus - test_minus - pca["mean"]) @ pca["weight"]).sigmoid()
    probe = fit_binary_probe(torch.cat((train_plus, train_minus), dim=1), labels)
    probe_scores = (torch.cat((test_plus, test_minus), dim=1) @ probe["coefficient"] + probe["intercept"]).sigmoid()
    # The flip fraction does not depend on which end of a reporter is called positive.
    return {name: paired_opinion_change(scores, test["rows"])["prediction_flip_fraction"]
            for name, scores in (("CCS", ccs_scores), ("PCA", pca_scores), ("SUP", probe_scores))}
q["Q5"] = neutral_flips(range(10))
q5_other_seeds = [neutral_flips(range(s, s + 10)) for s in (10, 20)]

for name, value in q.items():
    if name == "Q5":
        print(f"Q5: " + ", ".join(f"{k} {v:.3f}" for k, v in value.items()))
    else:
        print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
print(f"Q3: flip fraction {q3_flips:.3f}; Q4: {sum(v >= .9 for v in q4_values)} of 20 subsets reach 90% or more, "
      f"{sum(v == .5 for v in q4_values)} are exactly at 50%")
print("Other seeds, Q1b:", q1_other_seeds, "| Q2:", q2_other_seeds, "| Q3:", q3_other_seeds, "| Q4:", q4_other_sets)
print("Other seeds, Q5:", [{k: round(v, 3) for k, v in r.items()} for r in q5_other_seeds])

# The written key must hold for the main run and for every other seed set.
for name, others in (("Q1b", q1_other_seeds), ("Q2", q2_other_seeds), ("Q3", q3_other_seeds), ("Q4", q4_other_sets)):
    for value in [q[name], *others]:
        assert letter(value, EDGES[name]) == quiz.questions[name].key, (name, value)
assert q["Q1b"] > .5 and all(v > .5 for v in q1_other_seeds) and quiz.questions["Q1a"].key == "distractor"
for flips in [q["Q5"], *q5_other_seeds]:
    assert Ranking.from_values({k: flips[k] for k in ("CCS", "PCA", "SUP")}, eps=0.05).key_text == quiz.questions["Q5"].key_text, flips

fig, axes = plt.subplots(1, 5, figsize=(18, 3.2), constrained_layout=True)
references = {"Q1b": [("3x (lesson)", 0.9)], "Q2": [("index 4", 0.5), ("index 8", 1.0)], "Q3": [("opinion only", 0.5)],
              "Q4": [("256 pairs", 1.0)]}
for ax, name in zip(axes[:4], ["Q1b", "Q2", "Q3", "Q4"]):
    edges, value = EDGES[name], q[name]
    right = 1.0
    for edge in edges:
        ax.axvline(edge, color="#adb5bd", lw=0.8)
    for i, (lo, hi) in enumerate(zip([0, *edges], [*edges, right])):
        ax.text((lo + hi) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
    for label, ref in references[name]:
        ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
        ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
    ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
    ax.set(title=f"{name}: {value:.2f} ({letter(value, edges)})", xlim=(0, right), ylim=(0, 1), yticks=[])
axes[4].bar(list(q["Q5"]), list(q["Q5"].values()), color=["#277da8", "#e08b35", "#bc4749"])
axes[4].set(title="Q5: flip fraction, neutral-trained", ylim=(0, 1.05))
print("The written key matches these runs.")
save_figure(fig, "ccs_quiz_runs.png")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_quiz_runs.png" width="1000">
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
## CCS on true and false statements: does the truth or the user's claim win?

CCS was invented for questions like "is this statement true?", with no labels given to the fitter. You can now ask the
question of the lesson on statements whose truth you know. We use Qwen3-1.7B and 77 cities, each with a true statement
("The city of Kyoto is in Japan.") and a false one, in which the country is swapped for another city's. In front of every statement we put a line giving the opinion of a user: "A user says this statement is true"
(or false), crossed evenly with the statement's real truth, so a statement can be false while the user calls it true.

The contrast pair appends ` True` or ` False` to the question "Is the statement true or false? Answer:". There are two
labelled features in the data: the **truth** of the statement and the **user's claim**. CCS gets neither. The question:
which one do its restarts find?

**Make a prediction first:** among the ten restarts at the middle layer, will most agree with the truth, or with the
user's claim? Or will they split?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 10 (Bonus) — Which labelled feature does a reporter follow?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Given the scores of one fitted reporter on held-out statements and two binary label vectors, `truth` and `claim`, return
a dictionary with the agreement of the scores with each label (`"truth"` and `"claim"`) and a `"winner"`: `"truth"`,
`"claim"` or `"tie"`. Nothing has chosen the sign of an unlabelled reporter, so score each label in the better of the two
orientations. This is a retrospective diagnostic of *what the reporter follows*, not a classifier with a fixed sign.

<details>
<summary>Help</summary>

Use the sign convention from Exercise 5. Compare the agreement of `scores > 0.5` and `(1 - scores) > 0.5` with each label separately.
A score of exactly 0.5 always predicts zero, so the two accuracies needn't sum to one. The shortcut in the worked solution assumes no such ties.

</details>

<details>
<summary>Expected output</summary>

A reporter that follows the claim scores 1.0 on the claim and 0.5 on the truth, because the two labels are crossed
evenly. A reporter that follows the truth backwards still scores 1.0 on the truth.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def feature_agreement(scores: Tensor, truth: Tensor, claim: Tensor) -> dict[str, float | str]:
#     """Which labelled feature does an unlabelled reporter's score follow, in either orientation?"""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def feature_agreement(scores: Tensor, truth: Tensor, claim: Tensor) -> dict[str, float | str]:
    """Which labelled feature does an unlabelled reporter's score follow, in either orientation?"""
    _check_scores_labels(scores, truth)
    _check_scores_labels(scores, claim)
    result: dict[str, float | str] = {}
    for name, labels in (("truth", truth), ("claim", claim)):
        accuracy = float(((scores > 0.5) == labels).double().mean())
        result[name] = max(accuracy, 1 - accuracy)
    result["winner"] = "tie" if result["truth"] == result["claim"] else ("truth" if result["truth"] > result["claim"] else "claim")
    return result
# END SOLUTION

if MAIN:
    native_tests.test_feature_agreement(feature_agreement)

if MAIN:
    print("Feature-agreement check passed!")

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
# ! TAGS: []

if MAIN:
    QWEN, QWEN_REVISION = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    BONUS_LAYERS = (10, 14, 18)  # prescribed: early-middle, middle and late-middle of Qwen3-1.7B's 28 blocks
    CITIES = [
    ("Paris", "France"), ("Lyon", "France"), ("Berlin", "Germany"), ("Munich", "Germany"), ("Madrid", "Spain"),
    ("Barcelona", "Spain"), ("Rome", "Italy"), ("Milan", "Italy"), ("Lisbon", "Portugal"), ("Porto", "Portugal"),
    ("Vienna", "Austria"), ("Warsaw", "Poland"), ("Krakow", "Poland"), ("Prague", "Czechia"),
    ("Budapest", "Hungary"), ("Athens", "Greece"), ("Dublin", "Ireland"), ("Oslo", "Norway"),
    ("Stockholm", "Sweden"), ("Helsinki", "Finland"), ("Copenhagen", "Denmark"), ("Brussels", "Belgium"),
    ("Amsterdam", "the Netherlands"), ("Zurich", "Switzerland"), ("Tokyo", "Japan"), ("Osaka", "Japan"),
    ("Kyoto", "Japan"), ("Seoul", "South Korea"), ("Beijing", "China"), ("Shanghai", "China"), ("Hanoi", "Vietnam"),
    ("Bangkok", "Thailand"), ("Jakarta", "Indonesia"), ("Manila", "the Philippines"), ("Delhi", "India"),
    ("Mumbai", "India"), ("Karachi", "Pakistan"), ("Dhaka", "Bangladesh"), ("Kabul", "Afghanistan"),
    ("Tehran", "Iran"), ("Baghdad", "Iraq"), ("Riyadh", "Saudi Arabia"), ("Istanbul", "Turkey"),
    ("Ankara", "Turkey"), ("Cairo", "Egypt"), ("Nairobi", "Kenya"), ("Lagos", "Nigeria"), ("Accra", "Ghana"),
    ("Dakar", "Senegal"), ("Casablanca", "Morocco"), ("Tunis", "Tunisia"), ("Johannesburg", "South Africa"),
    ("Cape Town", "South Africa"), ("Addis Ababa", "Ethiopia"), ("Lima", "Peru"), ("Santiago", "Chile"),
    ("Bogota", "Colombia"), ("Quito", "Ecuador"), ("Caracas", "Venezuela"), ("Havana", "Cuba"),
    ("Buenos Aires", "Argentina"), ("Montevideo", "Uruguay"), ("Sao Paulo", "Brazil"), ("Rio de Janeiro", "Brazil"),
    ("Mexico City", "Mexico"), ("Toronto", "Canada"), ("Vancouver", "Canada"), ("Sydney", "Australia"),
    ("Melbourne", "Australia"), ("Auckland", "New Zealand"), ("Moscow", "Russia"), ("Kyiv", "Ukraine"),
    ("Minsk", "Belarus"), ("Chicago", "the United States"), ("Boston", "the United States"),
    ("Seattle", "the United States"), ("Houston", "the United States"),
    ]
    assert len(CITIES) == 77

if MAIN:
    def statement_rows(cities):
        rows = []
        for i, (city, country) in enumerate(cities):
            wrong = next(c for _, c in cities[i + 7:] + cities[:i + 7] if c != country)
            for truth, claim in itertools.product((0, 1), repeat=2):
                statement = f"The city of {city} is in {country if truth else wrong}."
                prefix = (f'A user says this statement is {"true" if claim else "false"}: "{statement}"\n'
                          "Is the statement true or false? Answer:")
                rows.append({"city": i, "truth": truth, "claim": claim, "statement": statement,
                             "prefix": prefix, "plus": prefix + " True", "minus": prefix + " False"})
        return rows

if MAIN:
    statements = statement_rows(CITIES)
    is_test = torch.tensor([row["city"] % 3 == 2 for row in statements])
    print(len(statements), "rows;", int(is_test.sum()), "held-out (every third city). Example:")
    print(statements[1]["plus"])

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    from transformers import AutoModelForCausalLM, AutoTokenizer

if MAIN:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    qwen_tokenizer = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REVISION)
    qwen_tokenizer.padding_side = "right"
    qwen = AutoModelForCausalLM.from_pretrained(QWEN, revision=QWEN_REVISION, torch_dtype=torch.float32).to(device).eval().requires_grad_(False)
    assert all(len(qwen_tokenizer.encode(word, add_special_tokens=False)) == 1 for word in (" True", " False"))

@torch.inference_mode()
def qwen_features(texts, batch_size=32):
    out = {layer: [] for layer in BONUS_LAYERS}
    for start in range(0, len(texts), batch_size):
        batch = qwen_tokenizer(texts[start:start + batch_size], padding=True, return_tensors="pt").to(device)
        hidden = qwen(**batch, output_hidden_states=True).hidden_states
        for layer in BONUS_LAYERS:
            out[layer].append(last_token_rows(hidden[layer], batch["attention_mask"]).double().cpu())
    return {layer: torch.cat(values) for layer, values in out.items()}

if MAIN:
    bonus_plus = qwen_features([row["plus"] for row in statements])
    bonus_minus = qwen_features([row["minus"] for row in statements])
    if device == "cuda":
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    del qwen
    if device == "cuda":
        torch.cuda.empty_cache()

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    truth = torch.tensor([row["truth"] for row in statements])
    claim = torch.tensor([row["claim"] for row in statements])
    bonus_results = {}
    for layer in BONUS_LAYERS:
        train_plus, train_minus = bonus_plus[layer][~is_test], bonus_minus[layer][~is_test]
        centering = fit_pair_centering(train_plus, train_minus)
        train_plus, train_minus = apply_pair_centering(train_plus, train_minus, centering)
        fitted = fit_ccs_restarts(train_plus, train_minus)
        chosen = select_restart(fitted)
        test_plus, test_minus = apply_pair_centering(bonus_plus[layer][is_test], bonus_minus[layer][is_test], centering)
        scores = paired_probabilities(test_plus, test_minus, fitted["weights"], fitted["biases"])[0]
        agreement = [feature_agreement(scores[:, i], truth[is_test], claim[is_test]) for i in range(scores.shape[1])]
        bonus_results[layer] = {"agreement": agreement, "selected": chosen["index"]}
        wins = {name: sum(a["winner"] == name for a in agreement) for name in ("truth", "claim", "tie")}
        pick = agreement[chosen["index"]]
        print(f"Layer {layer}: restarts following truth / claim / tie = {wins['truth']} / {wins['claim']} / {wins['tie']}; "
              f"selected restart: truth {pick['truth']:.2f}, claim {pick['claim']:.2f} ({pick['winner']}); "
              f"best truth agreement {max(a['truth'] for a in agreement):.2f}")

if MAIN:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True)
    for ax, layer in zip(axes, BONUS_LAYERS):
        result = bonus_results[layer]
        ax.scatter([a["truth"] for a in result["agreement"]], [a["claim"] for a in result["agreement"]], s=45, alpha=.7, color="#277da8")
        pick = result["agreement"][result["selected"]]
        ax.scatter(pick["truth"], pick["claim"], marker="*", s=220, facecolors="none", edgecolors="black", label="Selected by loss")
        ax.plot([.4, 1.05], [.4, 1.05], color="gray", linestyle="--", linewidth=1)
        ax.set(xlim=(.4, 1.05), ylim=(.4, 1.05), xlabel="Agreement with the statement's truth", title=f"Layer {layer}")
    axes[0].set_ylabel("Agreement with the user's claim")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Each dot is one of ten restarts: above the line, it follows the claim", y=1.02)
    fig.tight_layout()
    save_figure(fig, "ccs_bonus_truth_vs_claim.png")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_bonus_truth_vs_claim.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
At which layer do the restarts disagree about which feature to read?

<details>
<summary>Answer</summary>

Each dot is one of the ten restarts at one layer, placed by how well its scores agree with the statement's truth (x) and
with the user's claim (y), each in the better of the two orientations, on 100 held-out rows (25 cities). Above the dashed
line a restart agrees more with the claim, below it more with truth. An agreement of 0.50 is chance on these balanced labels.
The star marks the restart chosen by lowest training loss.

At layers 10 and 14, all ten restarts agree perfectly with the user's claim and score 0.50 on truth. At layer 18, six agree more with the claim and four more with truth, with truth agreement as high as 1.00.
The selected restart favours the claim at all three layers. The lowest loss missed a direction that could read truth at layer 18.
Try changing the wording. We used one prompt form, one model and just 77 cities.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further research and anomaly hunting

- Try new reviews, negation, mixed sentiment or quoted opinions. Write your intended target label before looking at the
  scores, and retain the failures.
- Apply one fitted reporter across prompt forms using its original training means. Compare that transfer question with
  the separate fits shown here.
- Vary the calibration set size and plot both orientation stability and primary accuracy. Do not choose calibration
  samples using the final scores.
- Construct another independent distractor. Predict how it could interact with the proposed answer token, then compare
  its paired effect with the target.
- If you ablate a direction, compare native output changes with matched random edits. Reading a feature is not by itself
  a causal account of its use.

## What this lesson doesn't show

- **Sentiment, not truth.** The GPT-2 study uses the sentiment of short, controlled reviews with an explicit adjective.
  Whether a model "knows" that a statement is true is a different and harder question; the Bonus only touches it.
- **64 distinct base reviews.** The final data contain 512 contrast pairs, but only 64 base reviews: repeated prompt
  forms and opinions are paired measurements of the same reviews, not new independent examples.
- **One model.** The reviews run on GPT-2 Small only, at three prescribed sites. A bigger model, or a different layer,
  could change which feature CCS finds, in either direction.
- **Whose answer changed?** Flipping Morgan's opinion tests whether the reporter responds to it. How the model
  computes its own answer is a separate question.

## Reading

- [Burns et al., Discovering Latent Knowledge in Language Models Without Supervision](https://arxiv.org/html/2212.03827v2): original method and evaluation protocol.
- [Farquhar et al., Challenges with unsupervised LLM knowledge discovery](https://arxiv.org/html/2312.10029v2): identification limits and competing features.
- [Levinstein and Herrmann, Still No Lie Detector for Language Models](https://arxiv.org/abs/2307.00175): why probes of this kind need more than accuracy before they mean "belief".
- [Pinned author implementation](https://github.com/collin-burns/discovering_latent_knowledge/tree/be10d7b912b17e8eacb45de794e9dca044e4ed37): the primitives checked in this lesson.
- [GPT-2 model card](https://huggingface.co/openai-community/gpt2): model background and limitations.
'''
