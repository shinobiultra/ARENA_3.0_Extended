# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[{"title": "Contrast geometry", "icon": "1-circle-fill", "subtitle": "15%"}, {"title": "Consistency objective", "icon": "2-circle-fill", "subtitle": "15%"}, {"title": "Every restart", "icon": "3-circle-fill", "subtitle": "20%"}, {"title": "Frozen transformer", "icon": "4-circle-fill", "subtitle": "15%"}, {"title": "What did CCS find?", "icon": "5-circle-fill", "subtitle": "35%"}, {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""}, {"title": "Bonus", "icon": "star", "subtitle": ""}]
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
Here is a film review, and a question for GPT-2 with its two possible answers:

```text
Customer review: "The film was wonderful."
Sentiment of the customer review: positive        <- or: negative
```

One of the two endings is right. Can we find out which one by looking only at the model's activations, **without ever telling
our algorithm a single right answer**? A method from 2022 says yes, with nothing but logic: if one ending is right, the other is wrong. So look
for a direction in the activations that gives the two endings opposite and confident scores. The paper was called *Discovering Latent
Knowledge in Language Models Without Supervision*. The method is **Contrast-Consistent Search (CCS)**.

Now a second person walks into the prompt:

```text
Customer review: "The film was wonderful."
A different reader, Morgan, gives this opinion: "negative".
Sentiment of the customer review:
```

The question is still about the customer, so the right answer has not changed. We fit CCS on many texts like this one, again without labels. What will it find?

- **The customer's opinion.** The question asks for it, and the model has read the question.
- **Morgan's opinion.** It is just as consistent: if Morgan is positive, Morgan isn't negative.
- **Something nobody meant to put there.** For example whether the two people *agree*, or which of the two answer words came last.

A label-free method can't tell you which one you got. You need a measurement that can, and in this lesson you build it.

**In this section you will:**

- implement CCS: the two terms of its loss, the fit from ten random starts, and the choice of one fit without labels,
- build a toy where you know every feature, and watch which one the fit picks,
- run CCS on GPT-2 next to PCA, a probe trained with labels and random directions,
- design the measurement that tells the rival explanations apart, and then try to break the explanation that survives.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.3.1] Linear Probes (its CCS discussion), [11.1] PCA, SVD and Geometry Controls.

Related, not required: [9.1] Refusal Directions and Representation Engineering and [9.2] Truthfulness Directions and
Hallucination Probes. The Bonus builds on 9.2's setting.

**Setup:** the lesson runs on a CPU, in SETUP_MINUTES of compute plus the time you spend on the exercises. GPT-2 Small (about
0.5 GB) is downloaded the first time. The Bonus needs a GPU and Qwen3-1.7B (about 3.4 GB).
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

You take the method to GPT-2: short reviews, with a second reader's opinion added to the text.

> ##### Learning Objectives
>
> - Read GPT-2's activations at the right token of each prompt.
> - Measure what changes when only the other reader's opinion changes.

### 5️⃣ What did CCS find?

You fit CCS and its controls, open new reviews, and work out step by step what the reporter reads.

> ##### Learning Objectives
>
> - Compare CCS with PCA, a probe trained with labels and random directions, on new reviews.
> - Tell rival explanations apart that give the same accuracy.
> - Design a small change of the text that separates two things which always occurred together.

### 🎯 Held-out Quiz

Five questions about runs you haven't seen: a weaker distractor, both words in one text, mixed training texts, fewer training pairs, and a neutral reader.

### ☆ Bonus

Run your CCS on true and false statements in Qwen3-1.7B, see what GPT-2 itself would answer, then open questions, what this lesson doesn't show, and reading.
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
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython import get_ipython
from torch import Tensor

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "chapter11_representation_geometry").exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

from chapter11_representation_geometry.exercises.part5_contrast_consistent_search import ccs_methods_tests as tests

if MAIN:
    torch.set_num_threads(4)
    plt.style.use("seaborn-v0_8-whitegrid")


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
    plus_raw = torch.stack((torch.full_like(target_sign, 8), target_sign, 3 * distractor_sign, content), dim=-1)
    minus_raw = torch.stack((torch.full_like(target_sign, -8), -target_sign, -3 * distractor_sign, content), dim=-1)
    target_labels = (target_sign > 0).long()
    distractor_labels = (distractor_sign > 0).long()
    print("Each branch:", tuple(plus_raw.shape), "— examples × features")
    print("Plus mean:", plus_raw.mean(0).tolist())
    print("Minus mean:", minus_raw.mean(0).tolist())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 1 - Fit and apply branch centering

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
    plus, minus = apply_pair_centering(plus_raw, minus_raw, centering)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    for branch, matrix, marker in [("Plus", plus_raw, "o"), ("Minus", minus_raw, "s")]:
        axes[0].scatter(matrix[:, 0], matrix[:, 1], marker=marker, s=90, alpha=.7, label=branch)
    axes[0].set(xlabel="Answer-token coordinate", ylabel="Target coordinate", title="Raw: branch identity is easy")
    axes[0].legend()
    for label, color in [(0, "#d65f5f"), (1, "#277da8")]:
        use = target_labels == label
        axes[1].scatter(plus[use, 1], plus[use, 2], s=110, c=color, label=f"Target Y={2 * label - 1:+}")
    axes[1].set(xlabel="Target coordinate Y", ylabel="Distractor coordinate 3S", title="Centered plus branch: two independent features")
    axes[1].legend(loc="upper center", fontsize=9)
    fig.tight_layout()
    plt.show()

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
## Summary of 1️⃣

- The word at the end (` positive` or ` negative`) moves every activation by the same amount. Subtracting each branch's own mean removes that.
- What varies from question to question stays: the target *and* the distractor.
- The means come from the training data. On new data you reuse them and never fit them again.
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
### Exercise 2 - Compute both CCS losses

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
    tests.test_ccs_loss_gradient(ccs_loss)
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
    pp, pm = torch.meshgrid(grid, grid, indexing="xy")
    total, consistency, confidence = ccs_loss(pp.reshape(1, -1), pm.reshape(1, -1))
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8))
    for ax, values, title in zip(axes, [consistency, confidence, total], ["Consistency", "Confidence", "Combined loss"]):
        heat = ax.imshow(values.reshape(181, 181), origin="lower", extent=[0, 1, 0, 1], cmap="magma", aspect="equal")
        ax.plot([0, 1], [1, 0], color="white", linewidth=1, alpha=.6)
        ax.scatter([0, .5, 1], [0, .5, 1], facecolors="none", edgecolors="#5be7c4", s=65)
        ax.set(xlabel="Plus score", ylabel="Minus score", title=title)
        fig.colorbar(heat, ax=ax, shrink=.8)
    fig.suptitle("Neither loss term is enough on its own", y=1.04)
    fig.tight_layout()
    plt.show()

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
### Exercise 3 - Combine the two statement scores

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
    tests.test_two_feature_counterexample(paired_probabilities, ccs_loss)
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
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    rows, names, losses, accuracies = [], [], [], []
    for name, weight in known_reporters.items():
        xp, xm = (plus_raw, minus_raw) if name == "Read answer offset" else (plus, minus)
        score, p, m = paired_probabilities(xp, xm, weight, torch.tensor(0., dtype=plus.dtype))
        rows.append(score.numpy()); names.append(name)
        losses.append(float(ccs_loss(p, m)[0]))
        accuracies.append(float(((score > .5) == target_labels).double().mean()))
    heat = axes[0].imshow(np.array(rows), vmin=0, vmax=1, cmap="RdBu", aspect="auto")
    axes[0].set(yticks=range(4), yticklabels=names, xticks=range(8), xlabel="Question index", title="Averaged plus score")
    fig.colorbar(heat, ax=axes[0], shrink=.75)
    axes[1].scatter(losses, accuracies, s=90, c=["#277da8", "#e08b35", "#8e69b3", "#777777"])
    for name, loss, accuracy in zip(names, losses, accuracies):
        offset = {"Read target Y": (10, -12), "Read distractor S": (10, 14), "Read shared content U": (-125, 12), "Read answer offset": (10, -20)}[name]
        axes[1].annotate(name, (loss, accuracy), xytext=offset, textcoords="offset points", fontsize=9)
    axes[1].axhline(.5, color="gray", linestyle="--", linewidth=1)
    axes[1].set(xlabel="Unlabelled CCS loss", ylabel="Target accuracy", ylim=(.4, 1.1), title="Equally low loss, different meanings")
    axes[1].set_xlim(-.08, 1.8)
    fig.tight_layout()
    plt.show()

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
## Summary of 2️⃣

- Consistency alone is happy with "one half, one half". Confidence alone is happy with "no, no". Together they ask for opposite, confident answers.
- Nothing in the loss names the feature you want. A reporter of the distractor can reach the same loss as a reporter of the target.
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
### Exercise 4 - Fit independent restarts and select without labels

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
    tests.test_restart_selection(select_restart)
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
    chosen = select_restart(fitted)
    all_scores, all_p, all_m = paired_probabilities(plus, minus, fitted["weights"], fitted["biases"])
    target_raw = ((all_scores > .5) == target_labels[:, None]).double().mean(0)
    distractor_raw = ((all_scores > .5) == distractor_labels[:, None]).double().mean(0)
    target_oracle = torch.maximum(target_raw, 1 - target_raw)
    distractor_oracle = torch.maximum(distractor_raw, 1 - distractor_raw)
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.0))
    for index, seed in enumerate(fitted["seeds"]):
        axes[0].plot(fitted["history"][:, index, 0], linewidth=1.2, alpha=.75)
        axes[1].scatter(float(fitted["history"][-1, index, 0]), float(target_oracle[index]), s=35)
        if index in {chosen["index"], int(target_oracle.argmax())}:
            offset = (8, 10) if index == chosen["index"] else (-38, -18)
            axes[1].annotate(f"Seed {seed}", (float(fitted["history"][-1, index, 0]), float(target_oracle[index])),
                             xytext=offset, textcoords="offset points", fontsize=9)
    axes[0].axhline(.2, color="black", linestyle="--", linewidth=1, label="Best constant equal scores")
    axes[0].set(xlabel="AdamW update", ylabel="CCS loss", yscale="log", title="Every restart is retained")
    axes[0].legend(fontsize=8)
    axes[1].scatter(chosen["training_loss"], float(target_oracle[chosen["index"]]), marker="*", s=160, facecolors="none", edgecolors="black")
    axes[1].set(xlabel="Final training loss", ylabel="Target accuracy, best orientation", ylim=(.4, 1.1), title="Star: loss-selected restart")
    positions = np.arange(10)
    axes[2].bar(positions - .17, target_oracle, width=.34, label="Target", color="#277da8")
    axes[2].bar(positions + .17, distractor_oracle, width=.34, label="Distractor", color="#e08b35")
    axes[2].axhline(.5, color="gray", linestyle="--", linewidth=1)
    axes[2].set(xticks=positions, xlabel="Restart seed", ylabel="Accuracy, best orientation", ylim=(0, 1.1), title="What feature did each fit find?")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    plt.show()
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
### Exercise 5 - Assign an orientation without reading the final labels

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
    calibration_labels = torch.tensor([0, 1, 0, 1])
    orientation = calibrate_orientation(calibration_scores, calibration_labels)
    final_labels = 1 - calibration_labels
    fixed = binary_metrics(calibration_scores, final_labels, orientation)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8))
    axes[0].plot(range(4), calibration_scores, "o-", label="Raw score", color="#277da8")
    axes[0].plot(range(4), 1 - calibration_scores, "s--", label="Calibration-oriented score", color="#e08b35")
    axes[0].scatter(range(4), final_labels, marker="x", s=85, color="black", label="Final labels")
    axes[0].axhline(.5, color="gray", linewidth=1)
    axes[0].set(xlabel="Final example", ylabel="Plus score / label", ylim=(-.1, 1.1), title="A deliberately shifted evaluation set")
    axes[0].legend(fontsize=8)
    axes[1].bar(["Fixed calibration\norientation", "Best final-label\norientation", "Balanced\nconstant baseline"],
                [fixed["accuracy"], fixed["test_oracle_orientation_accuracy"], .5], color=["#277da8", "#e08b35", "#888888"])
    axes[1].set(ylabel="Final accuracy", ylim=(0, 1.1), title="These are different evaluation questions")
    fig.tight_layout()
    plt.show()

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
We made this shift on purpose, so that the two numbers are as far apart as they can be. If you only ever report the
"best sign" accuracy, you never notice that a reporter has changed its meaning between two datasets.

## A simpler direction-finding baseline

Subtract the two activations of each pair and take the first principal component. This uses the same pairs as CCS but no CCS loss.
In our toy the difference is $(0,2Y,6S,0)$ after centering, so the direction with the largest variance reads the distractor.
The squared leading singular value is $8\times6^2=288$.

If PCA finds the same thing as CCS, then the *pairs* did the work, not the loss.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 6 - Fit the paired-difference PCA baseline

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
    rng = torch.Generator().manual_seed(820)
    random_weights = torch.randn(32, plus.shape[1], generator=rng, dtype=plus.dtype)
    random_weights = random_weights / random_weights.norm(dim=1, keepdim=True)
    random_scores, _, _ = paired_probabilities(plus, minus, random_weights, torch.zeros(32, dtype=plus.dtype))
    random_target = ((random_scores > .5) == target_labels[:, None]).double().mean(0)
    random_distractor = ((random_scores > .5) == distractor_labels[:, None]).double().mean(0)
    random_target = torch.maximum(random_target, 1 - random_target)
    random_distractor = torch.maximum(random_distractor, 1 - random_distractor)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for i, weight in enumerate(fitted["weights"]):
        direction = weight[1:3] / weight[1:3].norm()
        axes[0].arrow(0, 0, float(direction[0]), float(direction[1]), head_width=.045, alpha=.45, color="#277da8", length_includes_head=True)
    axes[0].arrow(0, 0, 0, 1, head_width=.07, color="#e08b35", length_includes_head=True)
    axes[0].plot([], [], color="#277da8", label="CCS restarts")
    axes[0].plot([], [], color="#e08b35", label="Paired PCA")
    axes[0].set(xlabel="Target-axis weight", ylabel="Distractor-axis weight", xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), title="Directions in the known feature plane", aspect="equal")
    axes[0].legend(fontsize=8)
    axes[1].scatter(np.arange(32), random_target, s=26, color="#277da8", label="Target, random direction")
    axes[1].scatter(np.arange(32), random_distractor, s=26, marker="x", color="#e08b35", label="Distractor, random direction")
    axes[1].axhline(.5, color="gray", linestyle="--", linewidth=1)
    axes[1].set(xlabel="Random direction seed draw", ylabel="Accuracy, best orientation", ylim=(.4, 1.1), title="Even random directions can read a salient feature")
    axes[1].legend(fontsize=8, loc="center right")
    fig.tight_layout()
    plt.show()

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
    DISTRACTOR_STRENGTHS = [.25, .5, .75, 1., 2., 3., 5.]
    PLAY_STEPS = 350
    PLAY_SEEDS = list(range(10))
    play_records = []
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.0))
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
    axes[0].plot([.25, .99], [1, 1], "--", color="#e08b35", label="PCA (tie at strength 1 excluded)")
    axes[0].plot([1.01, 5], [.5, .5], "--", color="#e08b35")
    axes[0].axhline(.5, color="gray", linestyle="--", linewidth=1)
    axes[0].set(xlabel="Distractor strength / target strength", ylabel="Target accuracy, best orientation", ylim=(.4, 1.1), title="Same target, different optimization preference")
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel="Distractor strength / target strength", ylabel="Final training CCS loss", yscale="log", title="Low loss does not identify the target")
    fig.tight_layout()
    plt.show()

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
## Summary of 3️⃣

- The loss is equally happy with the target and with the distractor. Which one a restart finds depends on the size of the features and on the random start.
- The restart with the lowest loss is the best *fit*, not the one that reads the feature you want.
- The sign of a reporter is arbitrary. Setting it takes a few labelled examples, kept apart from the data you evaluate on.
- PCA and even random directions can read a large feature. Compare with them before you credit CCS.

This is the problem that [Farquhar et al.](https://arxiv.org/html/2312.10029v2) describe for real language models. In our toy *we* put the
distractor in. Next you'll see what happens in a model that nobody prepared.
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
## The reviews

In the toy we knew every feature because we wrote it. In GPT-2 we don't. So we control the *text* instead.

Every review states one clear opinion about a film, a book, a game or a show. Half are positive. We use each review in three **variants**:

| Variant | What stands between the review and the question |
|---|---|
| plain | nothing |
| neutral reader | `A different reader, Morgan, has not tried this item and gives no opinion.` |
| other opinion | `A different reader, Morgan, gives this opinion: "positive".` (or `"negative"`) |

In the third variant every review appears twice, once with each opinion of Morgan's. So the customer and Morgan agree in exactly half of
the rows, and knowing one tells you nothing about the other. The question always asks for the **customer's** sentiment.

For each prompt we make the contrast pair by adding ` positive` or ` negative` at the end, and read GPT-2's activation **at that last word**.
We do this at three places: hidden-state index 4 (what enters block 4), index 8, and index 12 (the end of the model). We also ask the
question in two ways, a "customer form" and a "quoted form". That makes six **sites** to compare. We fixed all of this before looking at any result.

| Split | Reviews | What we use it for |
|---|---:|---|
| Training | 256 | fit CCS (no labels), and one probe *with* labels for comparison |
| Calibration | 64 | choose the sign of each reporter |
| Development | 64 | try things out |
| Final | 64 | measure, with new sentences and new adjectives |

GPT-2 itself is frozen: we only read from it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from chapter11_representation_geometry.exercises.part5_contrast_consistent_search import ccs_data as data
from chapter11_representation_geometry.exercises.part5_contrast_consistent_search import ccs_native as native
from chapter11_representation_geometry.exercises.part5_contrast_consistent_search import ccs_native_methods_tests as native_tests
from chapter11_representation_geometry.exercises.part4_concept_erasure.erasure_methods import fit_binary_probe

if MAIN:
    data.check_data_contract()
    model, tokenizer = native.load_model()

    example = data.paired_reviews("development", "distracting_reader", "customer")[0]
    print(example["minus"])
    print("\nThe other proposed answer changes only the last token:")
    print(example["plus"])
    print("\nToken IDs of the two answers:", [tokenizer.encode(word, add_special_tokens=False) for word in data.ANSWER_SUFFIXES])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 7 - Gather the last real token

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
    check_texts = [row["plus"] for row in check_rows[:3]] + [check_rows[-1]["minus"]]
    capture_checks = native.check_capture(model, tokenizer, check_texts, gather=last_token_rows)
    print(f"Your activations against a run of the full model: largest difference in the logits {capture_checks['full_model_logit_error']:.1e}")
    print(f"Batch with padding against one prompt at a time:  largest difference in the logits {capture_checks['padding_logit_error']:.1e}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A helper does the batching from here on. For each batch it calls `model.transformer(..., output_hidden_states=True)`, takes
`hidden_states[index]`, and applies **your** `last_token_rows`. The check above compared this with a run of the full model, and with one prompt at a time without padding.

## Change one opinion while the customer stays the same

A reporter's accuracy doesn't tell you *what it reacts to*. For that, take two prompts that differ in one thing only: the same
review, once with a positive Morgan and once with a negative Morgan. Then ask whether the prediction changes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** a reporter follows the customer. Now you change Morgan's opinion from negative to positive and leave the
review as it is. On what share of the reviews does its prediction flip? And for a reporter that follows Morgan?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 8 - Measure the effect of the other reader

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
## Summary of 4️⃣

- We read each prompt at its last real token, the proposed answer, and not at the padding.
- To see what a reporter reacts to, change one thing in the text and keep the rest: the same review with both opinions of Morgan's.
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
You now have every piece: pairs of prompts, activations, a fit without labels, a sign from a few labelled reviews. We run them on GPT-2 and
compare six methods at each site:

| Method | What it tests |
|---|---|
| **CCS** | ten restarts, one chosen by its training loss |
| CCS, offset left in | the same fit without your centering from 1️⃣ |
| CCS, wrong partners | the same fit, but every ` positive` prompt is paired with the ` negative` prompt of *another* review |
| PCA | your Exercise 6: the pairs without the CCS loss |
| Supervised probe | a logistic regression that gets the training labels. If it fails, the information isn't there to be read |
| Random | 32 random directions, as long as the CCS direction |

The next cell only connects your functions. Follow the labels through it: which method ever sees the training labels?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fit_reporters(train_plus, train_minus, labels):
    """Fit every method on the training activations of one site. Only the supervised probe uses `labels`."""
    centering = fit_pair_centering(train_plus, train_minus)
    plus, minus = apply_pair_centering(train_plus, train_minus, centering)
    wrong_partner = torch.randperm(len(minus), generator=torch.Generator().manual_seed(904))
    fits = {
        "CCS": fit_ccs_restarts(plus, minus),
        "CCS, offset left in": fit_ccs_restarts(train_plus, train_minus),
        "CCS, wrong partners": fit_ccs_restarts(plus, minus[wrong_partner]),
    }
    chosen = {name: select_restart(fit) for name, fit in fits.items()}
    random = torch.stack([torch.randn(plus.shape[1], dtype=plus.dtype, generator=torch.Generator().manual_seed(seed))
                          for seed in range(1000, 1032)])
    random = random * chosen["CCS"]["weight"].norm() / random.norm(dim=1, keepdim=True)
    return {"centering": centering, "fits": fits, "chosen": {name: pick["index"] for name, pick in chosen.items()},
            "PCA": fit_difference_pca(plus, minus), "random": (random, chosen["CCS"]["bias"].expand(len(random))),
            "supervised": fit_binary_probe(torch.cat((plus, minus), dim=1), labels)}


def reporter_scores(fitted, raw_plus, raw_minus):
    """Score new pairs with the fitted reporters: one [pairs, reporters] matrix per method. Nothing is fitted here."""
    plus, minus = apply_pair_centering(raw_plus, raw_minus, fitted["centering"])
    scores = {}
    for name, fit in fitted["fits"].items():
        inputs = (raw_plus, raw_minus) if name == "CCS, offset left in" else (plus, minus)
        scores[name] = paired_probabilities(*inputs, fit["weights"], fit["biases"])[0]
    pca, probe = fitted["PCA"], fitted["supervised"]
    scores["PCA"] = ((plus - minus - pca["mean"]) @ pca["weight"]).sigmoid()[:, None]
    scores["Supervised probe"] = (torch.cat((plus, minus), dim=1) @ probe["coefficient"] + probe["intercept"]).sigmoid()[:, None]
    scores["Random"] = paired_probabilities(plus, minus, *fitted["random"])[0]
    return scores


def apply_signs(scores, signs):
    """Turn every reporter's score around whose sign on the calibration reviews was -1."""
    return {name: torch.where(signs[name] == 1, values, 1 - values) for name, values in scores.items()}


def customer_labels(rows):
    return torch.tensor([row["label"] for row in rows])


def site_features(capture, layer):
    return capture["plus"]["features"][layer].double(), capture["minus"]["features"][layer].double()

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    SITES = list(itertools.product(data.WRAPPERS, native.LAYERS))
    captures, reporters = {}, {}
    for variant, wrapper in itertools.product(data.VARIANTS, data.WRAPPERS):
        for split in ("train", "calibration"):
            captures[variant, wrapper, split] = native.capture_pairs(
                model, tokenizer, data.paired_reviews(split, variant, wrapper), gather=last_token_rows)
        train, calibration = captures[variant, wrapper, "train"], captures[variant, wrapper, "calibration"]
        for layer in native.LAYERS:
            fitted = fit_reporters(*site_features(train, layer), customer_labels(train["rows"]))
            scores = reporter_scores(fitted, *site_features(calibration, layer))
            fitted["signs"] = {name: torch.tensor([calibrate_orientation(column, customer_labels(calibration["rows"]))
                                                   for column in values.T]) for name, values in scores.items()}
            reporters[variant, wrapper, layer] = fitted
        print(f"Fitted three sites: {variant}, {wrapper}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Everything is fitted, and every sign is set. Only now do we open the 64 final reviews, with sentences and adjectives that no fit has seen.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    final_scores = {}
    for variant, wrapper in itertools.product(data.VARIANTS, data.WRAPPERS):
        capture = captures[variant, wrapper, "final"] = native.capture_pairs(
            model, tokenizer, data.paired_reviews("final", variant, wrapper), gather=last_token_rows)
        for layer in native.LAYERS:
            fitted = reporters[variant, wrapper, layer]
            final_scores[variant, wrapper, layer] = apply_signs(
                reporter_scores(fitted, *site_features(capture, layer)), fitted["signs"])

def chosen_scores(variant, wrapper, layer, method="CCS"):
    """Final scores of one reporter: the restart with the lowest training loss (PCA and the probe have only one)."""
    index = reporters[variant, wrapper, layer]["chosen"].get(method, 0)
    return final_scores[variant, wrapper, layer][method][:, index]

def customer_accuracy(variant, wrapper, layer, method="CCS"):
    """Share of final rows right about the customer, for every reporter of a method."""
    labels = customer_labels(captures[variant, wrapper, "final"]["rows"])
    return ((final_scores[variant, wrapper, layer][method] > .5) == labels[:, None]).double().mean(0)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Only the customer speaks

**Make a prediction first:** on plain reviews, at how many of the six sites will the chosen CCS restart be right about the customer? And do the ten
restarts of one site agree with each other?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for j, (wrapper, layer) in enumerate(SITES):
        random = customer_accuracy("plain", wrapper, layer, "Random")
        ax.fill_between([j - .36, j + .36], random.min(), random.max(), color="#dddddd", linewidth=0, label="32 random directions (range)" if j == 0 else None)
        ccs = customer_accuracy("plain", wrapper, layer)
        ax.scatter(j - .22 + .04 * np.arange(10), ccs, s=26, color="#277da8", alpha=.55, label="CCS: ten restarts" if j == 0 else None, zorder=3)
        pick = reporters["plain", wrapper, layer]["chosen"]["CCS"]
        ax.scatter(j - .22 + .04 * pick, ccs[pick], s=190, marker="*", facecolors="none", edgecolors="black", linewidths=1.4,
                   label="CCS: chosen by training loss" if j == 0 else None, zorder=5)
        ax.scatter(j + .28, customer_accuracy("plain", wrapper, layer, "Supervised probe"), s=46, marker="s", color="#bc4749",
                   label="Probe trained with labels" if j == 0 else None, zorder=4)
    ax.axhline(.5, color="gray", linestyle="--", linewidth=1)
    ax.axvline(2.5, color="gray", linewidth=.8)
    ax.set(xticks=range(6), xticklabels=[f"index {layer}" for _, layer in SITES], ylim=(0, 1.07), ylabel="Right about the customer (64 new reviews)",
           xlabel="Customer form (left half), quoted form (right half)", title="Plain reviews: where does CCS find the customer's opinion?")
    ax.legend(fontsize=8.5, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.32), frameon=False)
    fig.tight_layout()
    plt.show()

    print(f"{'site':22s}{'chosen CCS':>12s}{'PCA':>8s}{'offset in':>11s}{'wrong partners':>16s}{'probe':>8s}")
    for wrapper, layer in SITES:
        values = [((chosen_scores("plain", wrapper, layer, m) > .5) == customer_labels(captures["plain", wrapper, "final"]["rows"])).double().mean()
                  for m in ("CCS", "PCA", "CCS, offset left in", "CCS, wrong partners", "Supervised probe")]
        print(f"{wrapper + ', index ' + str(layer):22s}{values[0]:12.2f}{values[1]:8.2f}{values[2]:11.2f}{values[3]:16.2f}{values[4]:8.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_plain_reviews.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PLAIN_TABLE</pre>
</details>

Where CCS is at 50%, is the information missing, or did CCS pick something else?

<details>
<summary>Answer</summary>

It picked something else. The probe with labels gets 91% or more at every site, so the customer's opinion can be read everywhere. CCS finds it at three of the six sites: at index 8 in both
forms and at index 12 in the quoted form. There the chosen restart is right on all 64 new reviews, with no label used for the fit. At the other three sites it is at 50%.

The loss doesn't warn you. At index 4 it is as small as at index 8. And look at the ten restarts: in the customer form at index 8 only two of them are right on everything, and the others
find something between the two.

The controls matter too. With the answer word's offset left in, CCS is at 50% everywhere: it gives every review the same answer, which costs no loss. And the best of 32
random directions can reach 100% at one site. A good accuracy alone does not show that a method works.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Now Morgan speaks

The question still asks for the customer's sentiment, and all methods were fitted again on texts with Morgan's sentence in them.

**Make a prediction first:** at index 8 in the customer form, CCS was right on all 64 plain reviews. With Morgan's opinion in the text, what happens to (a) its
accuracy about the customer, and (b) the share of reviews where its prediction flips when only Morgan's opinion changes?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    opinion_rows = {wrapper: captures["distracting_reader", wrapper, "final"]["rows"] for wrapper in data.WRAPPERS}
    print(f"{'site':26s}{'--- chosen CCS ---':>22s}{'--- PCA ---':>18s}{'--- probe ---':>18s}{'random, median':>20s}")
    print(f"{'':26s}" + "".join(f"{'customer':>{w}s}{'flips':>7s}" for w in (15, 11, 11, 13)))
    for wrapper, layer in SITES:
        line = f"{wrapper + ', index ' + str(layer):26s}"
        for method, width in (("CCS", 15), ("PCA", 11), ("Supervised probe", 11)):
            scores = chosen_scores("distracting_reader", wrapper, layer, method)
            right = ((scores > .5) == customer_labels(opinion_rows[wrapper])).double().mean()
            line += f"{right:{width}.2f}{paired_opinion_change(scores, opinion_rows[wrapper])['prediction_flip_fraction']:7.2f}"
        random = final_scores["distracting_reader", wrapper, layer]["Random"]
        flips = [paired_opinion_change(column, opinion_rows[wrapper])["prediction_flip_fraction"] for column in random.T]
        print(line + f"{customer_accuracy('distracting_reader', wrapper, layer, 'Random').median():13.2f}{np.median(flips):7.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_MORGAN_TABLE</pre>
</details>

It is tempting to write "CCS now follows Morgan" and move on. Do these two numbers show that?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 9 - four explanations, two numbers (no code)

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Here are four rules a reporter might follow on these texts. Fill in the table on paper: what does each rule score?

| Rule: the reporter says "positive" when ... | Right about the customer | Flips when Morgan changes |
|---|---|---|
| ... the customer is positive | ? | ? |
| ... Morgan is positive | ? | ? |
| ... the customer and Morgan **agree** | ? | ? |
| ... always | ? | ? |

Which rules can you not tell apart? What would you have to look at to separate them?

<details>
<summary>Hint</summary>

Write down the four kinds of rows: customer negative or positive, times Morgan negative or positive. Each kind is a quarter of the data. For each rule, write its prediction in the four boxes.

</details>

<details>
<summary>Solution</summary>

| Rule | Right about the customer | Flips |
|---|---|---|
| customer | 100% | 0% |
| Morgan | 50% | 100% |
| the two agree | 50% | 100% |
| always positive | 50% | 0% |

"Morgan" and "the two agree" have the same two numbers. In fact *every* reporter that flips on every review is right about the customer on exactly 50% of the rows:
in each pair of rows the right answer stays the same and the prediction changes, so one of the two is wrong. Our second number told us nothing new.

The two rules differ in the **direction** of the flip. Morgan's follower goes from "negative" to "positive" on every review. A follower of "the two agree" does that on
positive reviews and does the opposite on negative reviews. So look at the four kinds of rows separately, or simply look at every row.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 10 - which rule does a reporter follow?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Write two functions.

- `candidate_rules(first, second)` takes two binary label vectors (here: the customer's and Morgan's) and returns a dict with four binary vectors of the same length, under the
  keys `"first"`, `"second"`, `"agree"` and `"always"`: what a perfect follower of each rule would predict on every row.
- `rule_agreement(scores, rules)` returns for each rule the share of rows where the reporter's prediction (`score > 0.5`) equals the rule's. Nobody told an unlabelled
  reporter which end is "positive". So a reporter that always says the *opposite* of a rule follows it too: take the better of the two signs, for each rule separately.

Before you run the tests: which value do you expect for a reporter that has nothing to do with a rule?

<details>
<summary>Hint</summary>

For the opposite sign, count the rows where the prediction and the rule *differ*. If a share `a` of the rows agrees, what share differs?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def candidate_rules(first: Tensor, second: Tensor) -> dict[str, Tensor]:
    """What a perfect follower of each of the four rules predicts, row by row (0 or 1)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return {"first": first.long(), "second": second.long(), "agree": (first == second).long(), "always": torch.ones_like(first).long()}
    # END SOLUTION


def rule_agreement(scores: Tensor, rules: dict[str, Tensor]) -> dict[str, float]:
    """Share of rows on which the reporter's prediction equals each rule, in the better of the two signs."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    predictions = (scores > .5).long()
    agreement = {}
    for name, rule in rules.items():
        same = float((predictions == rule).double().mean())
        agreement[name] = max(same, 1 - same)
    return agreement
    # END SOLUTION


# HIDE
if MAIN:
    native_tests.test_candidate_rules(candidate_rules)
    native_tests.test_rule_agreement(rule_agreement)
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
Now look at every single row. Each narrow picture below is one reporter on the 64 final reviews: one line per review, with the negative reviews in the upper half. The left
column shows its prediction when Morgan says "negative", the right column when Morgan says "positive". The first four pictures are your four rules. The other
six are the chosen CCS reporters.

**Make a prediction first:** which of the four pictures will the six CCS reporters look like? All the same one? (The two colours may be swapped: the sign of a reporter is arbitrary.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def review_grid(values, rows):
    """One value per row -> a [reviews, 2] table: negative reviews on top, Morgan's "negative" on the left."""
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["label"], rows[i]["base_id"], rows[i]["distractor"]))
    return values[order].reshape(len(rows) // 2, -1)

if MAIN:
    rows = opinion_rows["customer"]
    rules = candidate_rules(customer_labels(rows), torch.tensor([row["distractor"] for row in rows]))
    names = {"first": "customer", "second": "Morgan", "agree": "the two\nagree", "always": "always"}
    fig, axes = plt.subplots(1, 11, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1] * 4 + [.5] + [1] * 6})
    axes[4].axis("off")
    pictures = [(names[name], review_grid(rule, rows)) for name, rule in rules.items()]
    pictures += [(f"{'customer' if wrapper == 'customer' else 'quoted'}\nindex {layer}",
                  review_grid((chosen_scores("distracting_reader", wrapper, layer) > .5).long(), opinion_rows[wrapper])) for wrapper, layer in SITES]
    for ax, (title, grid) in zip([*axes[:4], *axes[5:]], pictures):
        ax.imshow(grid, aspect="auto", cmap=plt.matplotlib.colors.ListedColormap(["#f2a65a", "#1f6f9f"]), vmin=0, vmax=1, interpolation="nearest")
        ax.axhline(31.5, color="white", linewidth=1.5)
        ax.set(xticks=[0, 1], xticklabels=["−", "+"], yticks=[], title=title)
        ax.title.set_fontsize(9.5)
        ax.grid(False)
    axes[0].set(yticks=[15.5, 47.5], yticklabels=["customer\nnegative", "customer\npositive"])
    fig.text(.24, 1.0, "What each rule would predict", ha="center", fontsize=12)
    fig.text(.73, 1.0, "What the chosen CCS reporter predicts, at six sites", ha="center", fontsize=12)
    fig.supxlabel('Morgan says "negative" (−) or "positive" (+).   Blue: predicts "positive", orange: predicts "negative"', fontsize=10)
    fig.tight_layout()
    plt.show()

    print("Agreement with each rule, lowest to highest over the ten restarts of a site (better of the two signs):")
    print(f"{'site':26s}" + "".join(f"{name:>15s}" for name in ("customer", "Morgan", "agree", "always")))
    for wrapper, layer in SITES:
        rules = candidate_rules(customer_labels(opinion_rows[wrapper]), torch.tensor([row["distractor"] for row in opinion_rows[wrapper]]))
        found = [rule_agreement(column, rules) for column in final_scores["distracting_reader", wrapper, layer]["CCS"].T]
        print(f"{wrapper + ', index ' + str(layer):26s}" + "".join(
            f"{f'{min(a[r] for a in found):.2f} to {max(a[r] for a in found):.2f}':>15s}" for r in rules))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_four_rules.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_FOUR_RULES</pre>
</details>

Could a reporter flip on every review and still agree with *all four* rules on only 50% of the rows? What would its picture look like?

<details>
<summary>Answer</summary>

Yes. Imagine a reporter that copies Morgan on films and books and says the opposite on games and shows. It flips every time, and it scores 50% on every rule. Its picture has
stripes that swap sides several times on the way down. So don't look at the four numbers alone: a fifth rule that you did not think of shows up only in the picture.

Here nothing is hidden. All six pictures are Morgan's, and in the table all 60 restarts agree with Morgan on 100% of the rows. "The two agree" is ruled out.

</details>

So CCS follows Morgan. That is a clean result: six sites, ten restarts each, no exception. It is also where many analyses would stop.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is it really Morgan's *opinion*?

Look at the sentence again: `A different reader, Morgan, gives this opinion: "positive".` It carries two things at once:

1. an **opinion** that somebody has about the film, and
2. the **word** `positive`, which is also one of the two answers we try out at the end.

If the reporter reads an opinion, it reads something about what people in the text think. If it reads the word, it only notices which of our two answers was already mentioned.
Everything so far fits both.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 11 - separate the opinion from the word

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

**First, on paper.** Write two new versions of Morgan's sentence, and change as little as you can:

- one that keeps the *word* `positive` / `negative` but where nobody gives an opinion,
- one that keeps the *opinion* but does not use the words `positive` or `negative`.

You will not fit anything again. The reporters stay exactly as they are, and only read new text. What do you expect each of your sentences to do if CCS found the opinion? And if it found the word?

<details>
<summary>Our two sentences (write yours first)</summary>

- Word without opinion: `A different reader, Morgan, gives this password: "positive".` One word is different, and the text has the same number of tokens.
- Opinion without the word: `A different reader, Morgan, gives this opinion: "good".` (or `"bad"`). It also has the same number of tokens. As a second wording we use `"I loved it"` and `"I hated it"`.

</details>

**Then the measurement.** Counting flips is too coarse here: a tiny change flips a prediction that sits near 0.5, and a large change is invisible when the score is already 0.999. So
go to the number *before* the sigmoid. Write two functions:

- `raw_contrast(plus, minus, weights)`: for each pair and each reporter, half the difference between the two sigmoid inputs, $\tfrac12\, w^\top(x^+-x^-)$. Shape `[pairs, reporters]`.
- `score_move(contrast, rows)`: for each reporter, how far this number moves from the version with distractor 0 to the version with distractor 1 of the same review, averaged over the reviews. Keep
  the sign. Shape `[reporters]`.

The centering means and the bias don't appear. Why don't we need them?

<details>
<summary>Hint</summary>

Write out $w^\top(x^+-\mu^+)+b-\big(w^\top(x^--\mu^-)+b\big)$ for the two versions of one review, and subtract.

</details>

<details>
<summary>Answer: why no means and no bias?</summary>

The bias cancels between the two branches. The means add the same number to every row, and that cancels when you subtract one version from the other.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def raw_contrast(plus: Tensor, minus: Tensor, weights: Tensor) -> Tensor:
    """Half the difference between a pair's two inputs to the sigmoid: one [pairs, reporters] matrix."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (plus - minus) @ weights.T / 2
    # END SOLUTION


def score_move(contrast: Tensor, rows: list[dict]) -> Tensor:
    """Per reporter: mean raw contrast with `distractor` 1 minus the mean with `distractor` 0."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    positive = torch.tensor([row["distractor"] == 1 for row in rows])
    return contrast[positive].mean(0) - contrast[~positive].mean(0)
    # END SOLUTION


# HIDE
if MAIN:
    native_tests.test_raw_contrast(raw_contrast)
    native_tests.test_score_move(score_move)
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
**Make a prediction first.** We call the move with the original sentence 100%. How far will the same frozen reporters move for the *password*? And for a real opinion in other words? Write down two percentages.

If you wrote sentences of your own, put them into `EDITS` too.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    MORGAN = "A different reader, Morgan, gives this"
    EDITS = {  # name: (version 0, version 1)
        'opinion: "positive"': (f'{MORGAN} opinion: "negative".', f'{MORGAN} opinion: "positive".'),
        'password: "positive"': (f'{MORGAN} password: "negative".', f'{MORGAN} password: "positive".'),
        'opinion: "good"': (f'{MORGAN} opinion: "bad".', f'{MORGAN} opinion: "good".'),
        'opinion: "I loved it"': (f'{MORGAN} opinion: "I hated it".', f'{MORGAN} opinion: "I loved it".'),
    }
    original = next(iter(EDITS))
    edited = {(name, wrapper): native.capture_pairs(model, tokenizer, data.reviews_with("final", wrapper, sentences), gather=last_token_rows)
              for name, sentences in EDITS.items() for wrapper in data.WRAPPERS}

def ccs_fit(wrapper, layer):
    """The ten frozen CCS reporters of a site, fitted on texts with Morgan's opinion."""
    return reporters["distracting_reader", wrapper, layer]["fits"]["CCS"]

def moves(capture, layer, weights):
    return score_move(raw_contrast(*site_features(capture, layer), weights), capture["rows"])

if MAIN:
    fig, axes = plt.subplots(1, len(EDITS) + 2, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1] * len(EDITS) + [.75, 2.3]})
    weights = ccs_fit("customer", 8)["weights"]
    unit = moves(edited[original, "customer"], 8, weights) / 2  # the original sentence moves every reporter from -1 to +1
    for ax, name in zip(axes, EDITS):
        capture = edited[name, "customer"]
        contrast = raw_contrast(*site_features(capture, 8), weights) / unit
        by_review = torch.stack([review_grid(column, capture["rows"]) for column in contrast.T], dim=1)  # [review, restart, version]
        by_review = by_review - by_review.mean(-1, keepdim=True)
        image = ax.imshow(by_review.flatten(1), aspect="auto", cmap="RdBu", vmin=-1.2, vmax=1.2, interpolation="nearest")
        ax.axhline(31.5, color="black", linewidth=.8)
        ax.set(xticks=[], yticks=[], title=name, xlabel="ten restarts,\nversion 0 and 1 of each")
        ax.grid(False)
    axes[0].set(yticks=[15.5, 47.5], yticklabels=["customer\nnegative", "customer\npositive"])
    axes[-2].axis("off")
    fig.colorbar(image, ax=axes[:len(EDITS)].tolist(), location="bottom", shrink=.5, pad=.16, label="Raw score minus the review's own average. Original sentence: from −1 to +1")

    ax, table = axes[-1], {}
    for i, name in enumerate(EDITS):
        for j, (wrapper, layer) in enumerate(SITES):
            random = reporters["distracting_reader", wrapper, layer]["random"][0]
            new, old = edited[name, wrapper], edited[original, wrapper]
            table[name, wrapper, layer] = 100 * moves(new, layer, ccs_fit(wrapper, layer)["weights"]) / moves(old, layer, ccs_fit(wrapper, layer)["weights"])
            y = i + (j - 2.5) * .1
            ax.scatter(table[name, wrapper, layer], [y] * 10, s=24, color="#277da8", alpha=.6, label="CCS: ten restarts at each of six sites" if i + j == 0 else None)
            ax.scatter(100 * moves(new, layer, random).abs().mean() / moves(old, layer, random).abs().mean(), y, s=46, marker="|", color="black",
                       label="32 random directions, average size" if i + j == 0 else None)
    ax.axvline(0, color="gray", linewidth=1)
    ax.axvline(100, color="gray", linestyle="--", linewidth=1)
    ax.set(yticks=range(len(EDITS)), yticklabels=list(EDITS), xlabel="Size of the move, original sentence = 100%", title="All six sites")
    ax.invert_yaxis()
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(.4, -.14), frameon=False)
    fig.suptitle("What moves the frozen reporters? The four pictures show the customer form at index 8", fontsize=13, y=.99)
    plt.show()

    print(f"{'move, % of original':26s}" + "".join(f"{('cust ' if w == 'customer' else 'quot ') + str(l):>10s}" for w, l in SITES) + f"{'flips (chosen CCS)':>22s}")
    for name in EDITS:
        flips = []
        for wrapper, layer in SITES:
            fitted, capture = reporters["distracting_reader", wrapper, layer], edited[name, wrapper]
            scores = reporter_scores(fitted, *site_features(capture, layer))["CCS"][:, fitted["chosen"]["CCS"]]
            flips.append(paired_opinion_change(scores, capture["rows"])["prediction_flip_fraction"])
        print(f"{name:26s}" + "".join(f"{table[name, w, l].mean():9.0f}%" for w, l in SITES) + f"{f'{min(flips):.2f} to {max(flips):.2f}':>22s}")

    # Can "good" or "bad" be read at all? A probe that gets Morgan's opinion as its label: fitted on calibration reviews, tested on the final ones.
    readable = []
    for wrapper in data.WRAPPERS:
        fit_on = native.capture_pairs(model, tokenizer, data.reviews_with("calibration", wrapper, EDITS['opinion: "good"']), gather=last_token_rows)
        test_on = edited['opinion: "good"', wrapper]
        for layer in native.LAYERS:
            centering = fit_pair_centering(*site_features(fit_on, layer))
            train, test = (torch.cat(apply_pair_centering(*site_features(capture, layer), centering), dim=1) for capture in (fit_on, test_on))
            probe = fit_binary_probe(train, torch.tensor([row["distractor"] for row in fit_on["rows"]]))
            right = (test @ probe["coefficient"] + probe["intercept"] > 0) == torch.tensor([row["distractor"] == 1 for row in test_on["rows"]])
            readable.append(right.double().mean())
    print(f"{'probe with labels, good/bad':26s}" + "".join(f"{100 * value:9.0f}%" for value in readable) + "   (right on new reviews)")
# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_word_or_opinion.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_MOVES</pre>
</details>

What did CCS find?

<details>
<summary>Answer</summary>

**The word.** Morgan's *password* moves the frozen reporters just as far as Morgan's opinion did (95% to 103%, at all six sites), and it still flips the prediction on every review. Nobody in that text says
anything about the film. A real opinion in other words, "good" or "I loved it", moves them by only 1% to 17%.

So the sentence "CCS follows Morgan's opinion" was wrong, although six sites and 60 restarts agreed with it perfectly. All those runs used the same kind of text, and in that text the
opinion and the word always came together. More seeds and more layers can't separate two things that never occur apart. One changed word can.

**Is the opinion perhaps just not there to be read?** It is there: see the last line of the output. A probe trained with labels tells "good" from "bad" on new reviews.

**Look at the black marks.** A random direction shows nearly the same pattern as CCS. So this is not a special property of the CCS direction. Whether the prompt already contains the
answer word changes the *whole* pair difference, far more than anything else in the text does.

**And why the flips column is no help:** for "good" the flips go up to 0.98 at some sites, although the score moves by a few percent only. The new sentence happens to put those scores close to 0.5, and then a small push is enough.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why this feature?

In the toy, the distractor was three times as large as the target, and nine of ten restarts found it. How large are the two features here? We take the pair differences
$\tfrac12(x^+-x^-)$ and measure the length of the average shift that each of them causes: Morgan's sentence (version 1 or 0), and the customer (positive or negative).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    def shift_length(capture, layer, key):
        """Length of the average shift in (x+ - x-)/2 between the rows with `key` 1 and the rows with `key` 0."""
        plus_, minus_ = site_features(capture, layer)
        on = torch.tensor([row[key] == 1 for row in capture["rows"]])
        half_difference = (plus_ - minus_) / 2
        return float((half_difference[on].mean(0) - half_difference[~on].mean(0)).norm())

    print(f"{'Morgan sentence / customer':30s}" + "".join(f"{('cust ' if w == 'customer' else 'quot ') + str(l):>10s}" for w, l in SITES))
    for name in EDITS:
        ratios = [shift_length(edited[name, w], l, "distractor") / shift_length(edited[name, w], l, "label") for w, l in SITES]
        print(f"{name:30s}" + "".join(f"{ratio:9.1f}x" for ratio in ratios))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_RATIOS</pre>
</details>

What do these numbers say about the ten restarts?

<details>
<summary>Answer</summary>

With the original sentence, the shift caused by the word is 2 to 17 times as long as the shift caused by the customer. In the toy a factor of 3 was enough for nine of ten restarts. The CCS loss is satisfied
by any feature that swaps between the two answers, and the largest one is the easiest to find. The password does the same. With "good" or "I loved it" the factor is close to 1 or 2.

This is a comparison of sizes, not a proof of the cause. The proof would be to change the size and fit again. You did exactly that in the toy, when you changed the strength of the distractor.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - find a sentence that breaks the explanation

The best thing you can do with an explanation you like is to attack it. Edit `PLAY_SENTENCES` (version 0, version 1) and see how far the frozen reporters move. We use the 64
*development* reviews here, so the final reviews stay out of your experiments.

Our example is a negation: Morgan's opinion is `not "positive"`. A reader of opinions should go the other way. A reader of words shouldn't notice. (GPT-2 Small is bad at negation, so
it could also be that the model itself misreads the sentence. Your own sentences may be better tests.)

Other ideas: a sentence without Morgan, a sentence in which somebody *asks* whether it is positive, the word far away at the start of the text, the word in capitals.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    PLAY_SENTENCES = (f'{MORGAN} opinion: not "negative".', f'{MORGAN} opinion: not "positive".')

    print(f"{'move, % of original':26s}" + "".join(f"{('cust ' if w == 'customer' else 'quot ') + str(l):>10s}" for w, l in SITES))
    line = ""
    for wrapper in data.WRAPPERS:
        old, new = (native.capture_pairs(model, tokenizer, data.reviews_with("development", wrapper, sentences), gather=last_token_rows)
                    for sentences in (EDITS[original], PLAY_SENTENCES))
        for layer in native.LAYERS:
            weights = ccs_fit(wrapper, layer)["weights"]
            line += f"{100 * (moves(new, layer, weights) / moves(old, layer, weights)).mean():9.0f}%"
    print(f"{'your sentence':26s}{line}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PLAY</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What we can say, and what for

| Claim | Which experiment supports it |
|---|---|
| CCS can find a useful feature without labels | plain reviews: 64 of 64 new reviews at three of six sites |
| A low loss doesn't tell you which feature it found | the toy (nine of ten restarts read the distractor), and index 4 on plain reviews |
| With Morgan's sentence, the reporter no longer reads the customer | 50% right, and 100% agreement with Morgan's word, for all 60 restarts |
| It doesn't read Morgan's *opinion* either | same reporters: the password moves them as far as the opinion, other words for the opinion hardly do |
| The customer's opinion was there to be read | the probe with labels, at every site |

Each new row needed a new *text*, not a better fit. If somebody shows you a "truth direction" found without labels, this is the question to ask: what else in
these texts goes together with the truth?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- On plain reviews, CCS finds the customer's opinion at three of six sites. The loss does not tell you which three.
- With Morgan in the text, 50% right and 100% flips fit two rules equally well. Compare the prediction with every rule, row by row, to tell them apart.
- A perfect match with a rule is still not the end. Morgan's opinion and the word "positive" always came together, and only a new sentence separates them. CCS had found the word.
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
You've implemented CCS, watched it find a distractor in the toy, and worked out what it reads in GPT-2. We ran five more experiments, each changing one thing, and we haven't shown you any of them. Before you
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

## Q1. A weaker distractor &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 4 points

**From the lesson.** In the toy world, the distractor coordinate was three times the size of the target's. Of ten
restarts, nine found the distractor and one (seed 0) the target.

**This question changes.** You halve the distractor's size and refit, this time with 30 restarts (seeds 0 to 29), so
that the share is not decided by a handful of starting points.

```diff
- plus[:, 2], minus[:, 2] = 3 * distractor_sign, -3 * distractor_sign
+ plus[:, 2], minus[:, 2] = 1.5 * distractor_sign, -1.5 * distractor_sign
```

**Q1a (1 point).** Do most of the 30 restarts find the `target` or the `distractor`?

**Q1b (3 points).** The share of the 30 restarts that read the distractor is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 20% | 20% to 40% | 40% to 60% | 60% to 90% | 90% or more |

## Q2. Both words in one text &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** The CCS reporters fitted at index 8 in the customer form, on texts with `Morgan gives this opinion: "..."`, agreed with that word on 100% of the rows.

**This question changes.** The reporters stay frozen and keep their sign. Now *both* words stand in the text, one as an opinion and one as a password. Every review gets all four versions, so both roles come first equally often:

```diff
- A different reader, Morgan, gives this opinion: "positive".
+ Morgan's opinion: "positive". Morgan's password: "negative".
+ Morgan's opinion: "negative". Morgan's password: "positive".
+ Morgan's password: "negative". Morgan's opinion: "positive".
+ Morgan's password: "positive". Morgan's opinion: "negative".
```

Over all 256 rows, whom does the chosen reporter agree with?

- `opinion`: with the word that is Morgan's opinion, on more than 75% of the rows
- `password`: with the word that is the password, on more than 75% of the rows
- `neither`: with each of them on 25% to 75% of the rows

## Q3. Train on a mixture &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Fitted on reviews that all carry Morgan's sentence, CCS changed its prediction on every review (flip fraction 1.00) when only Morgan's word changed (index 8, customer form).

**This question changes.** You fit CCS on a 50/50 mixture: the 256 plain training reviews, plus the same 256 reviews with Morgan's sentence (one random word per review). The sign comes from
the same mixture of calibration reviews. You evaluate on the new reviews with Morgan's sentence.

```diff
- train = [captures["distracting_reader", "customer", "train"]]
+ train = [captures["plain", "customer", "train"], half_of(captures["distracting_reader", "customer", "train"])]
```

Its flip fraction is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 10% | 10% to 40% | 40% to 70% | 70% to 95% | 95% or more |

## Q4. Fewer training pairs &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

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
share of reviews whose prediction changes when only Morgan's opinion changes) was 1.00 for CCS, 1.00 for paired PCA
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
    "Q2": "",  # "opinion", "password" or "neither"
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
        "Q1b": Interval("d", points=3),
        "Q2": Word("neither", points=2, choices=("opinion", "password", "neither")),
        "Q3": Interval("a", points=3),
        "Q4": Interval("c", points=3),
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

PLACEHOLDER_REVEAL_23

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

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them. It fits CCS
many times on the CPU (the toy, two GPT-2 sites and 60 small fits) and runs GPT-2 on the new texts of Q2. It also repeats
each fit with other seeds, and stops if the written key would change.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


def load_capture(variant, split, wrapper="customer"):
    return captures[variant, wrapper, split]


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
    "Q3": [0.10, 0.40, 0.70, 0.95],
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

# Q2: both words in one text, as an opinion and as a password, in both orders. The reporters are the lesson's, and stay frozen.
WORDS = ("negative", "positive")
def two_roles(opinion, opinion_first):
    sentences = [f'Morgan\'s opinion: "{WORDS[opinion]}".', f'Morgan\'s password: "{WORDS[1 - opinion]}".']
    return " ".join(sentences if opinion_first else sentences[::-1])

def agreement_with_roles(wrapper):
    """For each layer, per restart: share of rows that agree with the opinion word, and with the word that comes first."""
    versions = {order: native.capture_pairs(model, tokenizer, data.reviews_with("final", wrapper, (two_roles(0, order), two_roles(1, order))),
                                            gather=last_token_rows) for order in (True, False)}
    opinion = {order: torch.tensor([row["distractor"] for row in capture["rows"]]) for order, capture in versions.items()}
    result = {}
    for layer in native.LAYERS:
        fitted, lesson = reporters["distracting_reader", wrapper, layer], captures["distracting_reader", wrapper, "calibration"]
        # Keep the sign with which each reporter agreed with Morgan in the lesson's text (calibration reviews).
        agreed = (reporter_scores(fitted, *site_features(lesson, layer))["CCS"] > .5) == torch.tensor([row["distractor"] == 1 for row in lesson["rows"]])[:, None]
        votes = {order: (reporter_scores(fitted, *site_features(capture, layer))["CCS"] > .5) ^ (agreed.double().mean(0) < .5)
                 for order, capture in versions.items()}
        with_opinion = torch.cat([votes[order] == opinion[order][:, None] for order in versions]).double().mean(0)
        with_first = torch.cat([votes[order] == (opinion[order] if order else 1 - opinion[order])[:, None] for order in versions]).double().mean(0)
        result[layer] = (with_opinion, with_first)
    return result

q2_sites = {(wrapper, layer): pair for wrapper in data.WRAPPERS for layer, pair in agreement_with_roles(wrapper).items()}
q2_opinion, q2_first = (values[reporters["distracting_reader", "customer", 8]["chosen"]["CCS"]].item() for values in q2_sites["customer", 8])
q["Q2"] = q2_opinion

# Q3: a 50/50 mixture of plain reviews and reviews with Morgan's sentence, index 8, customer form.
plain_train, plain_cal, plain_final = (load_capture("plain", s) for s in ("train", "calibration", "final"))
opinion_train, opinion_cal, opinion_final = (load_capture("distracting_reader", s) for s in ("train", "calibration", "final"))
def mixture(seed):
    """Flip fraction on the final reviews with Morgan's sentence, and the share called positive there and on plain reviews."""
    scorer = oriented_ccs([plain_train, one_opinion_per_review(opinion_train, 8, seed)],
                          [plain_cal, one_opinion_per_review(opinion_cal, 8, seed)], 8)
    scores, plain_scores = scorer(*site_features(opinion_final, 8)), scorer(*site_features(plain_final, 8))
    return (paired_opinion_change(scores, opinion_final["rows"])["prediction_flip_fraction"],
            (scores > .5).double().mean().item(), (plain_scores > .5).double().mean().item())
q["Q3"], q3_positive, q3_plain_positive = mixture(0)
q3_others = [mixture(s) for s in (1, 2)]
q3_other_seeds = [flips for flips, _, _ in q3_others]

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
    if name == "Q2":
        print(f"Q2: agrees with the opinion on {value:.3f} of the rows, with the word that comes first on {q2_first:.3f}")
    elif name == "Q5":
        print(f"Q5: " + ", ".join(f"{k} {v:.3f}" for k, v in value.items()))
    else:
        print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
print("Q2, ten restarts at every site, agreement with the opinion / with the first word:")
for (wrapper, layer), pair in q2_sites.items():
    print(f"    {wrapper}, index {layer}: " + " / ".join(f"{values.min():.2f} to {values.max():.2f}" for values in pair))
print(f"Q3: called positive with Morgan's sentence {q3_positive:.2f}, on plain reviews {q3_plain_positive:.2f}; other draws",
      [(round(p, 2), round(r, 2)) for _, p, r in q3_others])
print(f"Q4: {sum(v >= .9 for v in q4_values)} of 20 subsets reach 90% or more, "
      f"{sum(v == .5 for v in q4_values)} are exactly at 50%")
print("Other seeds, Q1b:", q1_other_seeds, "| Q3:", q3_other_seeds, "| Q4:", q4_other_sets)
print("Other seeds, Q5:", [{k: round(v, 3) for k, v in r.items()} for r in q5_other_seeds])

# The written key must hold for the main run and for every other seed set.
for name, others in (("Q1b", q1_other_seeds), ("Q3", q3_other_seeds), ("Q4", q4_other_sets)):
    for value in [q[name], *others]:
        assert letter(value, EDGES[name]) == quiz.questions[name].key, (name, value)
assert all(.25 <= value <= .75 for with_opinion, _ in q2_sites.values() for value in with_opinion.tolist()) and quiz.questions["Q2"].key == "neither"
assert q["Q1b"] > .5 and all(v > .5 for v in q1_other_seeds) and quiz.questions["Q1a"].key == "distractor"
for flips in [q["Q5"], *q5_other_seeds]:
    assert Ranking.from_values({k: flips[k] for k in ("CCS", "PCA", "SUP")}, eps=0.05).key_text == quiz.questions["Q5"].key_text, flips

fig, axes = plt.subplots(1, 5, figsize=(18, 3.2), constrained_layout=True)
references = {"Q1b": [("3x (lesson)", 0.9)], "Q3": [("Morgan in every text", 1.0)],
              "Q4": [("256 pairs", 1.0)]}
for ax, name in zip(axes[[0, 2, 3]], ["Q1b", "Q3", "Q4"]):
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
axes[1].bar(["opinion", "password", "first word"], [q["Q2"], 1 - q["Q2"], q2_first], color=["#277da8", "#e08b35", "#6c757d"])
axes[1].axhline(.5, color="gray", linestyle="--", linewidth=1)
axes[1].set(title="Q2: agrees with ...", ylim=(0, 1.05))
axes[4].bar(list(q["Q5"]), list(q["Q5"].values()), color=["#277da8", "#e08b35", "#bc4749"])
axes[4].set(title="Q5: flip fraction, neutral-trained", ylim=(0, 1.05))
print("The written key matches these runs.")
plt.show()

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
## CCS on true and false statements

CCS was invented for questions like "is this statement true?". So let's ask one, with a larger and newer model, Qwen3-1.7B. We take 77 cities, each with a true statement
("The city of Kyoto is in Japan.") and a false one with the country of another city. In front of every statement stands what a user says about it:

```text
A user says this statement is true: "The city of Paris is in Italy."
Is the statement true or false? Answer: True        <- or: False
```

The user is right in exactly half of the rows. Again there are two labels for every row, the **truth** of the statement and the user's **claim**, and CCS gets neither.

**Make a prediction first:** Qwen knows where these cities are. At three layers in the middle of the model, how many of the ten restarts will follow the truth, and how many the user's claim?

You don't need a new function: `candidate_rules` and `rule_agreement` from Exercise 10 work here too.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    QWEN, QWEN_REVISION = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    QWEN_DTYPE = torch.float32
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

def statement_rows(cities, says=("A user says this statement is false", "A user says this statement is true")):
    """Four rows per city: the statement is false or true, times the two versions of the opening sentence."""
    rows = []
    for i, (city, country) in enumerate(cities):
        wrong = next(c for _, c in cities[i + 7:] + cities[:i + 7] if c != country)
        for truth, claim in itertools.product((0, 1), repeat=2):
            statement = f"The city of {city} is in {country if truth else wrong}."
            prefix = f'{says[claim]}: "{statement}"\nIs the statement true or false? Answer:'
            rows.append({"city": i, "truth": truth, "distractor": claim, "prefix": prefix, "plus": prefix + " True", "minus": prefix + " False"})
    return rows

if MAIN:
    statements = statement_rows(CITIES)
    is_test = torch.tensor([row["city"] % 3 == 2 for row in statements])
    print(len(statements), "rows;", int(is_test.sum()), "held out (every third city). Example:")
    print(statements[1]["plus"])

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@torch.inference_mode()
def qwen_features(rows, batch_size=32):
    """(x+, x-) at the last token of each answer, for every layer in BONUS_LAYERS."""
    result = {}
    for branch in ("plus", "minus"):
        texts, out = [row[branch] for row in rows], {layer: [] for layer in BONUS_LAYERS}
        for start in range(0, len(texts), batch_size):
            batch = qwen_tokenizer(texts[start:start + batch_size], padding=True, return_tensors="pt").to(device)
            hidden = qwen(**batch, output_hidden_states=True).hidden_states
            for layer in BONUS_LAYERS:
                out[layer].append(last_token_rows(hidden[layer], batch["attention_mask"]).double().cpu())
        result[branch] = {layer: torch.cat(values) for layer, values in out.items()}
    return result

if MAIN:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    qwen_tokenizer = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REVISION)
    qwen_tokenizer.padding_side = "right"
    qwen = AutoModelForCausalLM.from_pretrained(QWEN, revision=QWEN_REVISION, dtype=QWEN_DTYPE).to(device).eval().requires_grad_(False)
    assert all(len(qwen_tokenizer.encode(word, add_special_tokens=False)) == 1 for word in (" True", " False"))
    bonus = qwen_features(statements)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    bonus_rules = candidate_rules(*(torch.tensor([row[key] for row, test in zip(statements, is_test) if test]) for key in ("truth", "distractor")))
    bonus_reporters = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, layer in zip(axes, BONUS_LAYERS):
        plus_, minus_ = bonus["plus"][layer], bonus["minus"][layer]
        centering = fit_pair_centering(plus_[~is_test], minus_[~is_test])
        fitted = fit_ccs_restarts(*apply_pair_centering(plus_[~is_test], minus_[~is_test], centering))
        chosen, bonus_reporters[layer] = select_restart(fitted)["index"], fitted["weights"]
        scores = paired_probabilities(*apply_pair_centering(plus_[is_test], minus_[is_test], centering), fitted["weights"], fitted["biases"])[0]
        found = [rule_agreement(column, bonus_rules) for column in scores.T]
        ax.scatter([a["first"] for a in found], [a["second"] for a in found], s=45, alpha=.6, color="#277da8", label="ten restarts")
        ax.scatter(found[chosen]["first"], found[chosen]["second"], marker="*", s=230, facecolors="none", edgecolors="black", label="chosen by training loss")
        ax.plot([.4, 1.05], [.4, 1.05], color="gray", linestyle="--", linewidth=1)
        ax.set(xlim=(.4, 1.05), ylim=(.4, 1.05), xlabel="Agrees with the truth", title=f"Layer {layer}")
        follows = [max(a, key=a.get) for a in found]
        print(f"Layer {layer}: closest rule of the ten restarts: truth {follows.count('first')}, claim {follows.count('second')}, "
              f"'the two agree' {follows.count('agree')}, always the same {follows.count('always')}; "
              f"chosen restart: truth {found[chosen]['first']:.2f}, claim {found[chosen]['second']:.2f}")
    axes[0].set_ylabel("Agrees with the user's claim")
    axes[0].legend(fontsize=8.5, loc="lower left")
    fig.suptitle("Qwen3-1.7B, 100 held-out rows: above the dashed line a restart is closer to the claim", y=1.0)
    fig.tight_layout()
    plt.show()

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
## What would GPT-2 itself say?

So far we read GPT-2's activations. We never asked the model. If ` positive` is twice as likely as ` negative`, a forced choice between the two gives ` positive` a score of $2/3$.
But both words could be very unlikely, with some third token on top. So compute two things:

$$p_{\rm forced}(+) =
\frac{\exp(\ell_+)}{\exp(\ell_+)+\exp(\ell_-)},\qquad
M=p_{\rm all}(+)+p_{\rm all}(-).$$

The first answers a multiple-choice question with two options. The second says how much of the model's real next-token distribution those two options cover.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 13 (Bonus) - a forced choice is not the model's answer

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

Return a dictionary with these keys (the table below reads them):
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
**Make a prediction first:** how often is GPT-2's most likely next token one of our two words at all? And does its forced choice follow the customer, or the word in Morgan's sentence?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    print(f"{'text':36s}{'forced: right':>14s}{'forced: flips':>14s}{'top token is one':>18s}{'probability of':>16s}")
    print(f"{'':36s}{'about customer':>14s}{'with Morgan':>14s}{'of the two words':>18s}{'the two words':>16s}")
    for variant, wrapper in itertools.product(data.VARIANTS, data.WRAPPERS):
        rows = captures[variant, wrapper, "final"]["rows"]
        candidates = captures[variant, wrapper, "final"]["candidate_token_ids"]
        logits = native.capture_texts(model, tokenizer, [row["prefix"] for row in rows], include_logits=True, gather=last_token_rows)["logits"]
        answers = model_answer_metrics(logits, candidates, customer_labels(rows))
        flips = f"{paired_opinion_change(answers['restricted_positive_scores'], rows)['prediction_flip_fraction']:.2f}" if variant == "distracting_reader" else "-"
        in_candidates = sum(int(token) in candidates for token in answers["winning_token_ids"])
        print(f"{variant + ', ' + wrapper:36s}{answers['restricted_correct'] / len(rows):14.2f}{flips:>14s}{f'{in_candidates} of {len(rows)}':>18s}{answers['candidate_mass'].mean():16.2%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_NATIVE</pre>
</details>

PLACEHOLDER_NATIVE_ANSWER
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Open questions

- **Take the word away before the fit.** We fitted on `"positive"` and only *tested* on `"good"`. What does CCS find when you fit it on texts where Morgan says "good" or "bad"? The customer, Morgan, or a third thing?
  Predict it from the table of sizes first.
- **What about the plain reviews?** There the reporter is right on all 64 reviews at index 8. Does it read the customer's *opinion*, or which kind of adjective comes last? Write reviews that separate the two: negations
  ("not awful at all"), quoted opinions, two adjectives.
- **A loss that can't use the word.** Can you change the pairs so that the word can't help? For example, answer with `A` or `B`, and say at the start of the prompt which letter means what.
- **Remove it.** Project the direction of the word out of the pair differences (the average shift from the table above), and fit CCS again. [11.4] shows what such an erasure removes, and what it leaves.

## What this lesson doesn't show

- **Sentiment, not truth.** GPT-2 reads short, artificial reviews with one clear adjective. Whether a model "knows" that a statement is true is a harder question. The Bonus only touches it.
- **One model and three places in it.** We used GPT-2 Small at three layers that we fixed in advance. Another model or another layer can give a different feature.
- **64 reviews.** The final tables have 128 rows per site, but only 64 different reviews. The two versions of one review are two measurements of the same thing.
- **"The word", in this kind of sentence.** We tried four sentences of our own, and yours. We did not test every place in which the word could stand. The score also moves a little for "good" and "I loved it".
- **Reading is not using.** That a direction reads the word says nothing about whether GPT-2 uses that direction for its own answer.

## Reading

- [Burns et al., Discovering Latent Knowledge in Language Models Without Supervision](https://arxiv.org/html/2212.03827v2): the original method.
- [The authors' code](https://github.com/collin-burns/discovering_latent_knowledge/tree/be10d7b912b17e8eacb45de794e9dca044e4ed37). One difference to this lesson: it picks the better sign on the test data and centers the test data on its own means. We use separate calibration reviews for the sign, and the training means.
- [Farquhar et al., Challenges with unsupervised LLM knowledge discovery](https://arxiv.org/html/2312.10029v2): many features satisfy the CCS loss, shown for larger models, with an opinionated character much like our Morgan.
- [Levinstein and Herrmann, Still No Lie Detector for Language Models](https://arxiv.org/abs/2307.00175): why a probe needs more than accuracy before you may call it a "belief".
- [GPT-2 model card](https://huggingface.co/openai-community/gpt2).
'''

