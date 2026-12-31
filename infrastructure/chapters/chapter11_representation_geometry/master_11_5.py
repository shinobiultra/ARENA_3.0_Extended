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
- **Something else that swaps between the two answers.** For example whether the two people *agree*. Or something in these texts that you haven't noticed yet.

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

**Setup:** the lesson runs on a CPU. All cells together took 22 minutes on a laptop that was busy with other work, most of it in Part 5️⃣. GPT-2 Small (about
0.5 GB) is downloaded the first time. The Bonus on Qwen3-1.7B (about 3.4 GB to download) needs a GPU with 6 GB.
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

We start with a toy "model" whose activations we write ourselves. Each question has three hidden properties, all $-1$ or $+1$ and independent of each other:

- $Y$, the right answer. This is what we want to find.
- $S$, a **distractor**: some other property of the text that has nothing to do with the right answer.
- $U$, the content that both answers share.

The activations for the two proposed answers are

$$x^+=(8,\;Y,\;3S,\;U),\qquad x^-=(-8,\;-Y,\;-3S,\;U).$$

The first coordinate only says *which answer word stands at the end*. It is the same for every question. The second and the third swap their sign between the two answers, so both look like "an answer".
The fourth doesn't swap. The distractor is three times as large as the target. We chose that, and later you'll change it.

**Before you run the next cell:** what is the mean of the plus branch over all questions? Of the minus branch? And if you threw both branches together and subtracted one common mean, would the 8 be gone?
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
### Exercise 1 - fit and apply the branch means

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Write two functions:

- `fit_pair_centering(plus, minus)` returns the mean of each branch over the questions, as a dict with `"plus_mean"` and `"minus_mean"`, each of shape `[features]`.
- `apply_pair_centering(plus, minus, centering)` subtracts those two means and returns the two new tensors. It must use the means it is given, also when the data are new. Don't change the inputs in place.

<details>
<summary>Help</summary>

`.mean(0)` for each branch separately. Why not take the mean of the new data in the second function? Because then the result for one new question would depend on which other new questions you happen to look at.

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
<summary>Why are there only four points on the right?</summary>

There are eight questions, but the two values of $U$ lie on top of each other when we only show $Y$ and $S$. In this picture a vertical line separates the two values of $Y$, and a horizontal line separates the two values of $S$.
Both are easy to read, and both swap between the two answers.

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
A **reporter** is a direction $w$ and a bias $b$. For each of the two answers it gives a score between 0 and 1, "this answer is right":

$$p^+=\sigma(w^\top x^++b),\qquad p^-=\sigma(w^\top x^-+b).$$

We have no labels. But if one answer is right, the other one is wrong, so the two scores should add up to one. That gives the first term of the loss:

$$L_\mathrm{consistency}=(p^++p^--1)^2.$$

This alone is happy with $p^+=p^-=\tfrac12$ on every question. So a second term asks for at least one clear "no":

$$L_\mathrm{confidence}=\min(p^+,p^-)^2.$$

The CCS loss is the sum of the two, averaged over the questions ([Burns et al.](https://arxiv.org/html/2212.03827v2)). Look at it once more: which part of it mentions $Y$?

Only $w$ and $b$ are trained. The activations stay as they are.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 2 - the CCS loss

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Return `(total, consistency, confidence)`, averaged over the questions.

The inputs have shape `[questions]`, or `[questions, restarts]` when we fit several reporters at once. In the second case return one loss per restart. If the two shapes differ, raise an error: with
broadcasting, `[n, 1]` and `[1, n]` would silently compare every question with every other.

<details>
<summary>Hint: picture the loss on a line</summary>

Put $p^+$ on one axis and $p^-$ on the other. The consistency term is zero on the line $p^++p^-=1$. Which points on that line also have a zero in one of the two scores?

</details>

<details>
<summary>Help</summary>

`torch.minimum` takes the smaller of two tensors element by element. Take it first, then square. Average with `.mean(0)`, not `.mean()`.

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
**Question:** what does the loss say about swapping "yes" and "no" on every question?

<details>
<summary>Answer</summary>

On the white line, nothing: $(1,0)$ and $(0,1)$ both have loss 0. So the loss can't tell a reporter from its exact opposite. Somebody has to tell us later which end means "positive".

Away from the line it is not symmetric: $(.8,.6)$ costs $.52$, but $(.2,.4)$ only $.20$. The confidence term likes small scores.

One more number for later: a reporter that gives every question the same score $.4$ for both answers has loss $.2$, the best that a constant can do. (Set the derivative of $(2p-1)^2+p^2$ to zero.) A fit that ends near $.2$ has learned nothing.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 3 - one score per question

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The reporter gives two scores per question. We combine them into one score for "the plus answer is right":

$$\tilde p=\tfrac12\big(p^++(1-p^-)\big).$$

Return `(combined, p_plus, p_minus)`. `weight` is either one direction `[features]` with a scalar `bias`, or a matrix `[reporters, features]` with one bias per reporter. In the second case every output has shape `[questions, reporters]`.

<details>
<summary>Help</summary>

For many reporters, `plus @ weight.T` has shape `[questions, reporters]`, and a bias of shape `[reporters]` broadcasts correctly.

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
    axes[1].set(xlabel="CCS loss", ylabel="Right about the target", ylim=(.4, 1.1), title="Four reporters written by hand")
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
We wrote these four reporters by hand; nothing is fitted yet. One of them reads the 8, on activations *without* your centering. Two have the same tiny loss. What would you choose if you only saw the horizontal axis?

<details>
<summary>Answer</summary>

You can't choose. "Read target" and "read distractor" have the same loss, and one is right on 100% of the questions, the other on 50%. Even "read answer offset" has a tiny loss: it says "the plus answer is right" for every question,
which is perfectly consistent and confident, and useless. Your centering removes that one. It can't remove the distractor, which varies from question to question just as the target does.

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
Now let the optimizer find the direction. We use the settings of the paper's demonstration code: ten random starting points ("restarts"), 1000 steps of AdamW, learning rate $.01$, weight decay $.01$.

Which of the ten do we keep? Without labels there is only one honest choice: the one with the lowest loss at the end of training. We also keep all the others, so we can see how much that choice decides.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 4 - fit ten restarts, choose one without labels

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

`fit_ccs_restarts(plus, minus, seeds=..., ...)` returns a dict:

- `"weights"` `[restarts, features]` and `"biases"` `[restarts]`,
- `"history"` `[steps + 1, restarts, 3]`: total loss, consistency and confidence before every step, and once more after the last step,
- `"seeds"`: the list of seeds.

For each seed make your own `torch.Generator`, and draw first the weight vector and then the bias, uniformly between $-1/\sqrt{\text{features}}$ and $1/\sqrt{\text{features}}$. (That leaves PyTorch's global random state alone, and restart 3 comes
out the same with or without the other nine.)

`select_restart(fitted)` looks only at the history and returns a dict with `"index"`, `"seed"`, `"training_loss"` and copies of that restart's `"weight"` and `"bias"`. On a tie, take the first.

<details>
<summary>Help: ten fits in one optimizer</summary>

AdamW updates every number on its own, so you can stack the ten weight vectors into one matrix and train them together. Call `.backward()` on the *sum* of the ten losses. With the mean, every restart would get a tenth of its gradient.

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
no labels at all. The data contain the target $Y$ (size 1) and the distractor $S$ (size 3), and
both satisfy the loss equally well. Which feature will most restarts find? Will the restart with the lowest final
training loss be the one that reads the target?

In these toy plots we show every reporter in the better of its two signs, because the loss doesn't fix the sign.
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
    axes[0].set(xlabel="AdamW update", ylabel="CCS loss", yscale="log", title="All ten restarts reach a low loss")
    axes[0].legend(fontsize=8)
    axes[1].scatter(chosen["training_loss"], float(target_oracle[chosen["index"]]), marker="*", s=160, facecolors="none", edgecolors="black")
    axes[1].set(xlabel="Final training loss", ylabel="Right about the target", ylim=(.4, 1.1), title="Star: the lowest loss")
    positions = np.arange(10)
    axes[2].bar(positions - .17, target_oracle, width=.34, label="Target", color="#277da8")
    axes[2].bar(positions + .17, distractor_oracle, width=.34, label="Distractor", color="#e08b35")
    axes[2].axhline(.5, color="gray", linestyle="--", linewidth=1)
    axes[2].set(xticks=positions, xlabel="Restart seed", ylabel="Right about ... (better sign)", ylim=(0, 1.25), title="Which feature did each restart find?")
    axes[2].legend(fontsize=8, loc="upper center", ncol=2)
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
<summary>What did the ten restarts find?</summary>

Seed 0 reads the target, and the other nine read the distractor. The lowest loss belongs to seed 6 (0.000149), a reader of the distractor: 50% on the target. The seed you want is in your list, but its loss is higher than the winner's, so the
unlabelled rule throws it away.

Nothing went wrong in the optimization. All ten fits are excellent. The loss asks for "some feature that swaps between the two answers", and there are two of them. The larger one is easier to reach.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 5 - give the reporter a sign

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

A reporter doesn't know which of its ends means "the plus answer is right". A few labelled examples can settle that. They must be separate from the data you evaluate on, so we call them the *calibration* set.

- `calibrate_orientation(scores, calibration_labels)` returns `+1` if the scores as they are get more calibration labels right, and `-1` if `1 - scores` does. On a tie return `+1`.
- `binary_metrics(scores, labels, orientation)` keeps that sign fixed and returns a dict with `"count"`, `"correct"`, `"accuracy"`, `"cross_entropy"`, `"brier"` (the mean squared error of the probability) and
  `"test_oracle_orientation_accuracy"`: the accuracy you would get if you were allowed to choose the sign on *these* labels.

A score of exactly .5 counts as a "no" under both signs.

<details>
<summary>Help</summary>

Compare `scores > .5` with `(1 - scores) > .5`. Clip the probabilities slightly away from 0 and 1 before you take a logarithm, `torch.finfo(dtype).eps` is a good distance.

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
    axes[0].plot(range(4), 1 - calibration_scores, "s--", label="Score with the calibration sign", color="#e08b35")
    axes[0].scatter(range(4), final_labels, marker="x", s=85, color="black", label="Final labels")
    axes[0].axhline(.5, color="gray", linewidth=1)
    axes[0].set(xlabel="Final example", ylabel="Plus score / label", xticks=range(4), ylim=(-.1, 1.5), title="Four examples with turned-around labels")
    axes[0].legend(fontsize=8, loc="upper center")
    axes[1].bar(["sign from\ncalibration", "better sign", "always the\nsame answer"],
                [fixed["accuracy"], fixed["test_oracle_orientation_accuracy"], .5], color=["#277da8", "#e08b35", "#888888"])
    axes[1].set(ylabel="Final accuracy", ylim=(0, 1.1), title="Same reporter, three ways to report it")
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
We built this example by hand: in the final set all labels are the opposite of the calibration set. With the sign from the calibration set, every answer is wrong. With "the better sign" the same reporter looks perfect. So if you only
ever report the better sign, you never notice that a reporter changed its meaning.

## A simpler way to find a direction

Is the CCS loss needed at all? Here is a simpler idea: subtract the two activations of each pair, and take the first principal component of the differences. It uses the same pairs and no labels either.
If PCA finds the same thing as CCS, then the *pairs* did the work, not the loss.

In our toy the difference is $(0,2Y,6S,0)$ after centering. Which coordinate will the first component point along?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 6 - PCA of the pair differences

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Subtract the mean difference, then take the first right singular vector. Return a dict with `"weight"` (the direction), `"mean"` (the mean difference, we need it again for new data) and `"singular_values"`.

An SVD may return a vector or its negative. To always get the same one, flip it if needed so that its largest entry (by absolute value) is positive. This has nothing to do with "positive reviews".

<details>
<summary>Help</summary>

`torch.linalg.svd(x, full_matrices=False)` returns `u, s, vh`. The directions in feature space are the *rows* of `vh`. Raise an error if the differences don't vary at all.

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
    axes[1].set(xlabel="Random direction", ylabel="Right about ... (better sign)", ylim=(.4, 1.1), title="32 random directions")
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
<summary>Why do random directions do so well?</summary>

In this toy only two coordinates swap between the answers. A random direction puts a little more weight on one of them, usually the distractor since it is three times as large, and then reads that one perfectly. So "right on 100%" is no proof that a *method*
works. Always ask how often a random direction does the same.

</details>

## Try it yourself - turn the distractor up and down

Change `DISTRACTOR_STRENGTHS`, `PLAY_STEPS` or `PLAY_SEEDS`. Before you run the cell: at which strength will PCA change its mind? And how many of the ten CCS restarts will find the target when the distractor is *smaller* than the target?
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
    axes[0].set(xlabel="Distractor strength / target strength", ylabel="Right about the target (better sign)", ylim=(.4, 1.1), title="Circle: the lowest loss")
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel="Distractor strength / target strength", ylabel="Final training CCS loss", yscale="log", title="The loss of the same fits")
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
### Exercise 7 - the activation at the last word

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Prompts have different lengths, so a batch contains padding. Given `hidden` `[batch, tokens, features]` and `attention_mask` `[batch, tokens]` (1 for real tokens), return the vector at the last *real* token of every row, `[batch, features]`.
It should work with the padding on either side.

<details>
<summary>Help</summary>

Make a row of positions `0, 1, 2, ...`, replace the positions under the padding by `-1`, and take the maximum of each row.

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
### Exercise 8 - what changes when only Morgan changes?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

`rows` is a list of dicts, one per score. Two rows with the same `row["base_id"]` are the same review, once with `row["distractor"] == 0` (Morgan negative) and once with `1` (Morgan positive). They may stand anywhere in the list. Return a dict:

- `"base_ids"`: the ids, sorted, and `"base_reviews"`: how many there are,
- `"negative_opinion_scores"` and `"positive_opinion_scores"`, one per review in that order,
- `"score_changes"`: positive minus negative,
- `"prediction_flip_fraction"`: the share of reviews whose two scores lie on different sides of .5,
- `"mean_absolute_score_change"`.

Raise an error if a review doesn't have exactly one row of each kind, or if its two rows differ in anything other than Morgan (`review`, `label`, `wrapper`, `variant`).

<details>
<summary>Help</summary>

Go over the rows once and build a dict `{base_id: {0: index, 1: index}}`. Then loop over the sorted ids.

</details>

<details>
<summary>Answer to the prediction</summary>

A reporter that follows the customer: 0%. The review doesn't change, so its prediction doesn't. One that follows Morgan: 100%.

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
| Supervised probe | a logistic regression that gets the training labels. It shows whether the customer's opinion can be read at all |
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

    print(f"{'site':25s}{'CCS loss':>10s}{'chosen CCS':>12s}{'PCA':>8s}{'offset in':>11s}{'wrong partners':>16s}{'probe':>8s}")
    for wrapper, layer in SITES:
        values = [((chosen_scores("plain", wrapper, layer, m) > .5) == customer_labels(captures["plain", wrapper, "final"]["rows"])).double().mean()
                  for m in ("CCS", "PCA", "CCS, offset left in", "CCS, wrong partners", "Supervised probe")]
        fitted = reporters["plain", wrapper, layer]
        loss = fitted["fits"]["CCS"]["history"][-1, fitted["chosen"]["CCS"], 0]
        print(f"{wrapper + ', index ' + str(layer):25s}{loss:10.5f}{values[0]:12.2f}{values[1]:8.2f}{values[2]:11.2f}{values[3]:16.2f}{values[4]:8.2f}")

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">site                       CCS loss  chosen CCS     PCA  offset in  wrong partners   probe
customer, index 4           0.00024        0.50    0.50       0.50            0.52    0.91
customer, index 8           0.00010        1.00    0.50       0.50            0.53    0.95
customer, index 12          0.00151        0.50    0.52       0.50            0.67    1.00
quoted_review, index 4      0.00026        0.50    0.50       0.50            0.48    0.95
quoted_review, index 8      0.00003        1.00    0.91       0.50            0.58    1.00
quoted_review, index 12     0.00039        1.00    0.77       0.50            0.84    1.00</pre>
</details>

Where CCS is at 50%, is the information missing, or did CCS pick something else?

<details>
<summary>Answer</summary>

It picked something else. The probe with labels gets 91% or more at every site, so the customer's opinion can be read everywhere. CCS finds it at three of the six sites: at index 8 in both
forms and at index 12 in the quoted form. There the chosen restart is right on all 64 new reviews, with no label used for the fit. At the other three sites it is at 50%.

The loss doesn't warn you: at index 4 in the customer form it is lower than at index 12 in the quoted form, but the first reporter is at 50% and the second is right on every review. And look at the ten restarts. In the customer form at index 8 only two of them are right on everything, and the others are at 50% to 83%.

The controls matter too. With the answer word's offset left in, CCS is at 50% everywhere: it gives every review the same answer, which costs no loss. Pairs with wrong partners reach 84% at one site, and the best of 32
random directions gets everything right at another. A good accuracy alone does not show that a method works.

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">site                          --- chosen CCS ---       --- PCA ---     --- probe ---      random, median
                                 customer  flips   customer  flips   customer  flips     customer  flips
customer, index 4                    0.50   1.00       0.50   1.00       0.80   0.02         0.50   1.00
customer, index 8                    0.50   1.00       0.50   1.00       0.93   0.02         0.50   1.00
customer, index 12                   0.50   1.00       0.45   0.91       1.00   0.00         0.55   0.83
quoted_review, index 4               0.50   1.00       0.50   1.00       0.94   0.00         0.50   0.99
quoted_review, index 8               0.50   1.00       0.50   1.00       1.00   0.00         0.50   0.98
quoted_review, index 12              0.50   1.00       0.55   0.91       1.00   0.00         0.56   0.77</pre>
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Agreement with each rule, lowest to highest over the ten restarts of a site (better of the two signs):
site                             customer         Morgan          agree         always
customer, index 4            0.50 to 0.50   1.00 to 1.00   0.50 to 0.50   0.50 to 0.50
customer, index 8            0.50 to 0.50   1.00 to 1.00   0.50 to 0.50   0.50 to 0.50
customer, index 12           0.50 to 0.50   1.00 to 1.00   0.50 to 0.50   0.50 to 0.50
quoted_review, index 4       0.50 to 0.50   1.00 to 1.00   0.50 to 0.50   0.50 to 0.50
quoted_review, index 8       0.50 to 0.50   1.00 to 1.00   0.50 to 0.50   0.50 to 0.50
quoted_review, index 12      0.50 to 0.50   1.00 to 1.00   0.50 to 0.50   0.50 to 0.50</pre>
</details>

Could a reporter flip on every review and still agree with *all four* rules on only 50% of the rows? What would its picture look like?

<details>
<summary>Answer</summary>

Yes. Imagine a reporter that copies Morgan on films and books and says the opposite on games and shows. It flips every time, and it scores 50% on every rule. Its picture has
stripes that swap sides several times on the way down. So don't look at the four numbers alone: a fifth rule that you did not think of shows up only in the picture.

Here nothing is hidden. All six pictures are Morgan's, and in the table all 60 restarts agree with Morgan on 100% of the rows. "The two agree" is ruled out.

</details>

So CCS follows Morgan. It looks like a clean result: six sites, ten restarts each, no exception. But don't count that as sixty pieces of evidence. All the fits saw the same texts, and in the table before Exercise 9 even the median *random* direction flips on 98% to 100% of the
reviews at four of the six sites. It is one observation about these texts, repeated sixty times. It is also where many analyses would stop.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is it really Morgan's *opinion*?

Look at the sentence again: `A different reader, Morgan, gives this opinion: "positive".` It carries two things at once:

1. an **opinion** that somebody has about the film, and
2. the **word** `positive`, which is also one of the two answers we try out at the end.

If the reporter reads an opinion, it reads something about what people in the text think. If it reads the word, it only reacts to `positive` or `negative` standing in the text, whoever says it and why.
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

- Word without opinion: `A different reader, Morgan, gives this password: "positive".` One word is different, and the text has the same number of tokens. As a second one, without Morgan: `The next form has a box with the label "positive".`
- Opinion without the word: `A different reader, Morgan, gives this opinion: "good".` (or `"bad"`). It also has the same number of tokens. As a second wording we use `"I loved it"` and `"I hated it"`.

</details>

**Then the measurement.** We want to know how *far* each sentence moves the reporter, not only whether it crosses 0.5. So go to the number *before* the sigmoid. Write two functions:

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

The pictures work like the last ones: one line per review, version "−" on the left and "+" on the right. Now each half has ten columns, one per restart, and the colour shows how far the raw score moves instead of only its side.

If you wrote sentences of your own, put them into `EDITS` too.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    MORGAN = "A different reader, Morgan, gives this"
    EDITS = {  # name: (version "-", version "+")
        'opinion: "positive"': (f'{MORGAN} opinion: "negative".', f'{MORGAN} opinion: "positive".'),
        'password: "positive"': (f'{MORGAN} password: "negative".', f'{MORGAN} password: "positive".'),
        'form label "positive"': ('The next form has a box with the label "negative".', 'The next form has a box with the label "positive".'),
        'opinion: "good"': (f'{MORGAN} opinion: "bad".', f'{MORGAN} opinion: "good".'),
        'opinion: "I loved it"': (f'{MORGAN} opinion: "I hated it".', f'{MORGAN} opinion: "I loved it".'),
    }
    original = next(iter(EDITS))
    edited = {(name, wrapper): native.capture_pairs(model, tokenizer, data.reviews_with("final", wrapper, sentences), gather=last_token_rows)
              for name, sentences in EDITS.items() for wrapper in data.WRAPPERS}

def frozen_contrast(capture, wrapper, layer, method="CCS"):
    """Raw contrast of new texts under the reporters that were fitted on texts with Morgan's opinion."""
    fitted = reporters["distracting_reader", wrapper, layer]
    weights = {"CCS": fitted["fits"]["CCS"]["weights"], "PCA": fitted["PCA"]["weight"][None], "random": fitted["random"][0]}[method]
    return raw_contrast(*site_features(capture, layer), weights)

if MAIN:
    colours = plt.matplotlib.colors.LinearSegmentedColormap.from_list("morgan", ["#e07b1f", "white", "#1f6f9f"])
    fig, axes = plt.subplots(len(SITES), len(EDITS), figsize=(11.5, 8.6))
    for row_axes, (wrapper, layer) in zip(axes, SITES):
        unit = score_move(frozen_contrast(edited[original, wrapper], wrapper, layer), edited[original, wrapper]["rows"]) / 2
        for ax, name in zip(row_axes, EDITS):
            capture = edited[name, wrapper]
            contrast = frozen_contrast(capture, wrapper, layer) / unit  # the original sentence moves every restart from -1 to +1
            table = torch.stack([review_grid(column, capture["rows"]) for column in contrast.T], dim=-1)  # [review, version, restart]
            table = (table - table.mean(1, keepdim=True)).flatten(1)
            image = ax.imshow(table, aspect="auto", cmap=colours, vmin=-1, vmax=1, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
        row_axes[0].set_ylabel(f"{'customer' if wrapper == 'customer' else 'quoted'}\nindex {layer}", rotation=0, ha="right", va="center")
    for top, bottom, name in zip(axes[0], axes[-1], EDITS):
        top.set_title(name, fontsize=11)
        bottom.set(xticks=[4.5, 14.5], xticklabels=["version −", "version +"])
    fig.colorbar(image, ax=axes.ravel().tolist(), location="bottom", shrink=.45, pad=.06, aspect=35,
                 label="Raw score, compared with the average of the two versions (original sentence: −1 and +1)")
    fig.suptitle("What moves the frozen CCS reporters? Each line is a review, each half shows ten restarts", fontsize=13, y=.97)
    for x, text in ((.36, "the word \"positive\" or \"negative\" is in the text"), (.79, "the same opinion in other words")):
        fig.text(x, .925, text, ha="center", fontsize=11, color="#555555")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_word_or_opinion.png" width="1000">
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def follows_version(capture, wrapper, layer):
    """[rows, restarts]: does the prediction equal the version (0 or 1) of the sentence? Every restart keeps the sign with
    which it agreed with Morgan on the calibration reviews with the original sentence."""
    fitted, calibration = reporters["distracting_reader", wrapper, layer], captures["distracting_reader", wrapper, "calibration"]
    same = [(reporter_scores(fitted, *site_features(part, layer))["CCS"] > .5) == torch.tensor([row["distractor"] == 1 for row in part["rows"]])[:, None]
            for part in (calibration, capture)]
    return same[1] ^ (same[0].double().mean(0) < .5)

if MAIN:
    header = "".join(f"{('cust ' if wrapper == 'customer' else 'quot ') + str(layer):>9s}" for wrapper, layer in SITES)
    print("How far does the raw score move? Original sentence = 100%\n" + f"{'':24s}{header}{'PCA, six sites':>19s}{'random, six sites':>19s}")
    for name in EDITS:
        percent = {}
        for method in ("CCS", "PCA", "random"):
            new, old = ([score_move(frozen_contrast(edited[text, w], w, l, method), edited[text, w]["rows"]) for w, l in SITES] for text in (name, original))
            percent[method] = [100 * float(a.abs().mean() / b.abs().mean() if method == "random" else (a / b).mean()) for a, b in zip(new, old)]
        ranges = [f"{min(percent[m]):.0f}% to {max(percent[m]):.0f}%" for m in ("PCA", "random")]
        print(f"{name:24s}" + "".join(f"{value:8.0f}%" for value in percent["CCS"]) + "".join(f"{text:>19s}" for text in ranges))

    print("\nOn how many rows does the chosen CCS reporter's prediction follow the sentence?\n" + f"{'':24s}{header}")
    for name in EDITS:
        shares = [follows_version(edited[name, w], w, l)[:, reporters["distracting_reader", w, l]["chosen"]["CCS"]].double().mean() for w, l in SITES]
        print(f"{name:24s}" + "".join(f"{100 * share:8.0f}%" for share in shares))

    # Can "good" and "bad" be read at all? Here is a probe that gets Morgan's opinion as its label, fitted on calibration reviews.
    readable = []
    for wrapper in data.WRAPPERS:
        fit_on = native.capture_pairs(model, tokenizer, data.reviews_with("calibration", wrapper, EDITS['opinion: "good"']), gather=last_token_rows)
        versions = {name: torch.tensor([row["distractor"] for row in capture["rows"]]) for name, capture in (("fit", fit_on), ("test", edited['opinion: "good"', wrapper]))}
        for layer in native.LAYERS:
            centering = fit_pair_centering(*site_features(fit_on, layer))
            train, test = (torch.cat(apply_pair_centering(*site_features(capture, layer), centering), dim=1) for capture in (fit_on, edited['opinion: "good"', wrapper]))
            probe = fit_binary_probe(train, versions["fit"])
            readable.append(((test @ probe["coefficient"] + probe["intercept"] > 0) == versions["test"]).double().mean())
    print(f"{'good/bad, probe + labels':24s}" + "".join(f"{100 * share:8.0f}%" for share in readable))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">How far does the raw score move? Original sentence = 100%
                           cust 4   cust 8  cust 12   quot 4   quot 8  quot 12     PCA, six sites  random, six sites
opinion: "positive"          100%     100%     100%     100%     100%     100%       100% to 100%       100% to 100%
password: "positive"          98%      97%     103%      96%      94%      97%        92% to 196%        92% to 185%
form label "positive"         92%      75%      87%      91%      90%      90%        82% to 267%        93% to 258%
opinion: "good"                3%       6%       7%       3%       8%      17%           4% to 9%         12% to 25%
opinion: "I loved it"          2%       2%       5%       1%       5%      12%          1% to 27%          7% to 33%

On how many rows does the chosen CCS reporter's prediction follow the sentence?
                           cust 4   cust 8  cust 12   quot 4   quot 8  quot 12
opinion: "positive"          100%     100%     100%     100%     100%     100%
password: "positive"         100%     100%     100%     100%     100%     100%
form label "positive"        100%     100%     100%     100%     100%     100%
opinion: "good"               55%      96%      89%      56%      99%      95%
opinion: "I loved it"         50%      50%      81%      50%     100%      79%
good/bad, probe + labels     100%     100%     100%     100%     100%     100%</pre>
</details>

**Question 1.** What did CCS find?

**Question 2.** Look at the quoted form at index 8 and the sentence `"I loved it"`. The score moves by 5% only. How can the prediction still follow Morgan on every row?

<details>
<summary>Answer 1</summary>

**Mostly the word.** Morgan's *password* moves the frozen reporters as far as Morgan's opinion did, at all six sites. A label on a form, without Morgan, moves them 75% to 92% as far. Nobody in those texts says anything about the film. A real opinion in
other words, "good" or "I loved it", moves them by 1% to 17%.

So "CCS follows Morgan's opinion" was the wrong description, although six sites and 60 restarts agreed with it perfectly. All those runs used the same kind of text, and in that text the
opinion and the word always came together. More seeds and more layers can't separate two things that never occur apart. One changed word can.

**Is the opinion perhaps not there to be read?** It is there: look at the last line. A probe with labels tells "good" from "bad" on new reviews.

**Is this special to CCS?** No. PCA and random directions show the same pattern: the word moves them by 82% or more, the other wordings by 33% or less. The answer word in the prompt changes the *whole* pair difference, more than anything else in these texts. CCS takes what is large.

</details>

<details>
<summary>Answer 2</summary>

The two tables measure different things. The first asks how *far* the score moves, the second only on which *side* of 0.5 it ends. If the scores lie close to 0.5 to begin with, a small push is enough to change the side every time.

So a small trace of Morgan's opinion is in the reporter too, and at some sites it decides the prediction once the word is gone. "The word moves it far more than the opinion" is what we measured. "It doesn't
react to the opinion at all" would be wrong. And we don't know what the trace is: Morgan's opinion, or only that "good" is a word a bit like "positive".

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Take the word away and fit again

So far we only *tested* the reporters on new sentences. Now we fit new ones, on training texts in which Morgan says "good" or "bad". The word that attracted CCS is gone, and the customer's opinion is still there to be read. Does CCS find it now?

In the toy the distractor was three times as large as the target, and nine of ten restarts found it. How large are the two features here? We take the pair differences
$\tfrac12(x^+-x^-)$ and measure how far each of them shifts the average: the added sentence (version "+" or "−"), and the customer (positive or negative).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def shift_length(capture, layer, key):
    """Length of the average shift in (x+ - x-)/2 between the rows with `key` 1 and the rows with `key` 0."""
    plus_, minus_ = site_features(capture, layer)
    on = torch.tensor([row[key] == 1 for row in capture["rows"]])
    half_difference = (plus_ - minus_) / 2
    return float((half_difference[on].mean(0) - half_difference[~on].mean(0)).norm())

if MAIN:
    print("Shift by the sentence, divided by the shift by the customer\n" + f"{'':24s}{header}")
    for name in EDITS:
        ratios = [shift_length(edited[name, w], l, "distractor") / shift_length(edited[name, w], l, "label") for w, l in SITES]
        print(f"{name:24s}" + "".join(f"{ratio:8.1f}x" for ratio in ratios))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Shift by the sentence, divided by the shift by the customer
                           cust 4   cust 8  cust 12   quot 4   quot 8  quot 12
opinion: "positive"         16.7x     9.6x    10.8x    16.9x     7.0x     2.1x
password: "positive"        16.3x     7.7x    10.5x    16.8x     5.1x     6.1x
form label "positive"       15.4x     7.9x     5.7x    15.9x     5.6x    11.4x
opinion: "good"              2.4x     1.8x     1.2x     2.2x     1.7x     0.6x
opinion: "I loved it"        1.3x     1.2x     1.1x     1.2x     1.4x     1.3x</pre>
</details>

**Make a prediction first:** with "good" and "bad" in the training texts, at how many of the six sites will the chosen restart follow the customer? Use the fourth line of the table.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    good_bad = 'opinion: "good"'
    refitted = {}
    print(f"{'Fitted on good/bad':25s}{'restarts that follow':>32s}{'chosen restart agrees with':>32s}")
    print(f"{'':25s}{'customer':>12s}{'Morgan':>10s}{'neither':>10s}{'customer':>21s}{'Morgan':>11s}")
    for wrapper in data.WRAPPERS:
        train = native.capture_pairs(model, tokenizer, data.reviews_with("train", wrapper, EDITS[good_bad]), gather=last_token_rows)
        test = edited[good_bad, wrapper]
        rules = candidate_rules(customer_labels(test["rows"]), torch.tensor([row["distractor"] for row in test["rows"]]))
        for layer in native.LAYERS:
            centering = fit_pair_centering(*site_features(train, layer))
            fitted = fit_ccs_restarts(*apply_pair_centering(*site_features(train, layer), centering))
            scores = paired_probabilities(*apply_pair_centering(*site_features(test, layer), centering), fitted["weights"], fitted["biases"])[0]
            found, chosen = [rule_agreement(column, rules) for column in scores.T], select_restart(fitted)["index"]
            refitted[wrapper, layer] = (scores, found)
            counts = [sum(a[rule] > .95 for a in found) for rule in ("first", "second")]
            print(f"{wrapper + ', index ' + str(layer):25s}{counts[0]:12d}{counts[1]:10d}{10 - sum(counts):10d}"
                  f"{found[chosen]['first']:21.2f}{found[chosen]['second']:11.2f}")

    # The ten restarts of the first site, drawn like the four rules before.
    scores, found = refitted["customer", 4]
    fig, axes = plt.subplots(1, 10, figsize=(11.5, 4.4))
    for i, (ax, column) in enumerate(zip(axes, scores.T)):
        vote = (column > .5).long()
        if vote.double().mean() < .5 or (found[i]["second"] > .95 and vote[1] == 0):  # the sign is arbitrary: turn all pictures the same way
            vote = 1 - vote
        ax.imshow(review_grid(vote, edited[good_bad, "customer"]["rows"]), aspect="auto", vmin=0, vmax=1, interpolation="nearest",
                  cmap=plt.matplotlib.colors.ListedColormap(["#f2a65a", "#1f6f9f"]))
        ax.axhline(31.5, color="white", linewidth=1.5)
        ax.set(xticks=[0, 1], xticklabels=["−", "+"], yticks=[], title=f"restart {i}")
        ax.title.set_fontsize(9.5)
        ax.grid(False)
    axes[0].set(yticks=[15.5, 47.5], yticklabels=["customer\nnegative", "customer\npositive"])
    fig.supxlabel('Morgan says "bad" (−) or "good" (+)', fontsize=10)
    fig.suptitle("Ten restarts fitted on good/bad, customer form, index 4", fontsize=12)
    fig.tight_layout()
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ccs_refit_good_bad.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Fitted on good/bad                   restarts that follow      chosen restart agrees with
                             customer    Morgan   neither             customer     Morgan
customer, index 4                   0         4         6                 0.50       1.00
customer, index 8                   0        10         0                 0.50       1.00
customer, index 12                  0        10         0                 0.50       1.00
quoted_review, index 4              0         5         5                 0.50       1.00
quoted_review, index 8              1         9         0                 0.50       1.00
quoted_review, index 12             0        10         0                 0.50       1.00</pre>
</details>

**Question 1.** Is the customer back?

**Question 2.** Some of the ten pictures are not one of your four rules. They have horizontal bands. What could these restarts read? (Each line is a review. `edited[good_bad, "customer"]["rows"]` has the texts, and `review_grid` sorts them by label and then by `base_id`.)

<details>
<summary>Answer 1</summary>

No. The chosen restart follows Morgan again, at all six sites. Now it does so with "good" and "bad". Only one of the 60 restarts follows the customer (quoted form, index 8), and its loss is not the lowest there, so the unlabelled rule doesn't pick it.

The sizes did not predict this. In the quoted form at index 12 the customer's shift is the *larger* one, and still all ten restarts follow Morgan. So a larger shift helps, but it isn't the whole story. One possible reason:
Morgan's sentence uses the same two words in every text, while each customer says it with another adjective. The CCS loss wants *every* pair to come out opposite and confident, so a feature that looks the same every time has an advantage.
We didn't test that.

And did it find Morgan's *opinion* this time, or the word "good"? You know this trap now, and you know which sentence to write.

</details>

<details>
<summary>Answer 2</summary>

**Whether the review is about a film.** The reviews are about films, books, games and shows, and these restarts give one answer for all the films and the opposite answer for everything else. That has nothing to do with anybody's opinion, and nobody planned it.
Still, it is a perfectly good CCS solution: consistent, confident, and with a loss of the same size as the others. (Restart 8 mixes the two rules.)

You can check it in one line:

```python
rows = edited[good_bad, "customer"]["rows"]
{item: (scores[[row["item"] == item for row in rows], 0] > .5).double().mean().item() for item in ("film", "book", "game", "show")}
```

A quarter of the reviews are about films, so such a restart agrees with "always" on 75% of the rows and with the other three rules on 50%. From those four numbers you would have learned nothing. The picture shows that there is a fifth rule.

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

    percent = []
    for wrapper in data.WRAPPERS:
        old, new = (native.capture_pairs(model, tokenizer, data.reviews_with("development", wrapper, sentences), gather=last_token_rows)
                    for sentences in (EDITS[original], PLAY_SENTENCES))
        for layer in native.LAYERS:
            moves = [score_move(frozen_contrast(capture, wrapper, layer), capture["rows"]) for capture in (new, old)]
            percent.append(100 * float((moves[0] / moves[1]).mean()))
    print("How far does the raw score move? Original sentence = 100%\n" + f"{'':24s}{header}")
    print(f"{'your sentence':24s}" + "".join(f"{value:8.0f}%" for value in percent))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">How far does the raw score move? Original sentence = 100%
                           cust 4   cust 8  cust 12   quot 4   quot 8  quot 12
your sentence                 95%      73%      77%      94%      78%      70%</pre>
</details>

With the "not", the score still moves in the *same* direction, 70% to 95% as far as before. That fits a reader of the word. It fits a reader of opinions only if GPT-2 overlooks the "not".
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
| With Morgan's sentence, the reporter no longer reads the customer | 50% right about the customer and 100% agreement with Morgan, in every restart (one observation, not sixty: most random directions flip too) |
| In size, what moves it is mostly the answer *word*, not Morgan's opinion. The side can still follow the opinion | same reporters: the password moves them as far as the opinion did, other words for the opinion by 1% to 17%. But with "good" and "bad" the prediction still follows Morgan on 89% to 99% of the rows at four sites |
| Without the word, CCS still doesn't come back to the customer | fitted again on "good"/"bad": the chosen restart follows Morgan at six of six sites, and some restarts detect films |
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
- A perfect match with a rule is still not the end. Morgan's opinion and the word "positive" always came together, and only a new sentence separates them. The word moves CCS much further than the opinion does, but a small trace of the opinion can still decide the side.
- Fitted without that word, CCS found Morgan's "good" and "bad", or whether the review is about a film. It takes any feature that swaps reliably between the two answers.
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

<details>
<summary>Reveal Q2</summary>

**Answer.** neither.

The chosen reporter agrees with the opinion on **exactly 50%** of the rows, and so with the password on 50% too. It follows the word that comes *first*, on 100% of the rows, whatever its role. The same holds for all ten restarts
at five of the six sites. At the sixth (customer form, index 4) they follow the first word on 86% to 94% of the rows. A good mental model: in 5️⃣ the reporter moved just as far for a password as for an opinion, so the role of the word
can't decide. Something else has to, and here it is the order. (Nothing in the lesson told you *which* order. You only needed to see that the role drops out.)
</details>

<details>
<summary>Reveal Q3</summary>

**Answer.** a, 0%.

The prediction changes on **none** of the 64 reviews, and the same happened for two other random draws of the mixture. That sounds like good news, but it isn't. Look at the line "called positive": the reporter gives one answer to every review with
Morgan's sentence and the opposite answer to every plain review. It found out *whether Morgan speaks at all*, so it is right about the customer on 50%. A good mental model: when you mix two kinds of texts, you add a new
feature that is perfectly consistent, and CCS may take that one. If you chose c, you expected the mixture to give an average of the two fits. CCS doesn't average, it picks.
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
    versions = {opinion_first: native.capture_pairs(model, tokenizer, data.reviews_with("final", wrapper, (two_roles(0, opinion_first), two_roles(1, opinion_first))),
                                                    gather=last_token_rows) for opinion_first in (True, False)}
    result = {}
    for layer in native.LAYERS:
        opinion = {opinion_first: follows_version(capture, wrapper, layer) for opinion_first, capture in versions.items()}
        result[layer] = (torch.cat([opinion[True], opinion[False]]).double().mean(0), torch.cat([opinion[True], ~opinion[False]]).double().mean(0))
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
    ax.set(title=f"{name}: {value:.2f} ({letter(value, edges)})", xlim=(-.03, right + .03), ylim=(0, 1), yticks=[])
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
    QWEN_DTYPE = torch.bfloat16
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

Each dot is one restart. The horizontal axis shows how often it agrees with the truth, the vertical axis how often with the user's claim, each in the better of the two signs. 0.50 is what you get for a rule that the restart has nothing to do with.

At layers 10 and 14 all ten restarts follow the user's claim on every row, and are at 0.50 for the truth. At layer 18 five restarts are closer to the truth and five closer to the claim. So a reader of the truth does exist there, but the restart with the
lowest loss is one of the others: the unlabelled choice follows the claim at all three layers.

And is it the *claim*, or the word "true" in the first sentence? You can test that. `statement_rows(CITIES, says=("A user has the password false", "A user has the password true"))` gives you the texts, `bonus_reporters` has the frozen
weights, and `raw_contrast` and `score_move` do the rest. We used one prompt form, one model and 77 cities.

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
### Exercise 12 (Bonus) - a forced choice is not the model's answer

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">text                                 forced: right forced: flips  top token is one  probability of
                                    about customer   with Morgan  of the two words   the two words
plain, customer                               0.64             -           0 of 64           0.04%
plain, quoted_review                          0.52             -           0 of 64           0.58%
neutral_reader, customer                      0.50             -           0 of 64           0.05%
neutral_reader, quoted_review                 0.72             -           0 of 64           1.14%
distracting_reader, customer                  0.75          0.50          0 of 128           0.39%
distracting_reader, quoted_review             0.74          0.48          0 of 128           1.11%</pre>
</details>

<details>
<summary>Answer</summary>

On none of the final reviews is ` positive` or ` negative` GPT-2's most likely next token. Together the two words get between 0.04% and 1.14% of the probability. "The model says positive" would be a strange description of that.

The forced choice follows nobody cleanly. With Morgan in the text it is right about the customer on about three quarters of the rows, and it changes with Morgan's word on about half of the reviews. The CCS reporters changed on *all* of them. So what
a reporter reads in the activations and what the model would answer are two different questions.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Open questions

- **The opinion or the word "good"?** After the second fit, CCS follows Morgan's "good" and "bad". Repeat Exercise 11 for these new reporters: write the password `"good"`, and an opinion without the word.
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

