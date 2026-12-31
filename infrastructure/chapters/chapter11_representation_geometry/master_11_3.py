# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Specify the counterfactual", "icon": "1-circle-fill", "subtitle": "(10%)"},
    {"title": "Implement a distributed intervention", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "Learn and falsify an alignment", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Intervene on a GPT-2 role", "icon": "4-circle-fill", "subtitle": "(15%)"},
    {"title": "Compare predictive and causal objectives", "icon": "5-circle-fill", "subtitle": "(20%)"},
    {"title": "Test the frozen hypothesis", "icon": "6-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [11.3] Causal Abstraction and Distributed Alignment Search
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
Read these two prompts and fill in the missing names.

> When Mary and John went to the store, John gave a book to ...
>
> When Tom and James went to the store, Tom gave a book to ...

In the first prompt the second name repeats. In the second prompt the first name repeats. Suppose you can
read *which name repeats* from a direction in GPT-2 Small's residual stream. What happens if you copy just
that coordinate from the second prompt into the first? Will GPT-2 still say **Mary**, switch to **John**,
or borrow **James** from the other prompt?

We'll start with a small model where we can follow every step of the computation. Two directions both tell
us the value of the same variable. Would swapping either one change the answer? We'll use Distributed
Alignment Search (DAS) to learn which part of an activation to swap, then try it on GPT-2 with prompts like
the ones above.

**In this section you will:**

- Write down a high-level causal model and its counterfactuals.
- Implement a distributed interchange intervention in a learned rotated subspace.
- Learn an alignment by gradient descent and compare it with a probe that reads the variable perfectly.
- Test where in GPT-2 you can change which name repeats and whether the swap works on new names and templates.
- Compare DAS with the probe, the mean direction, shuffled targets, random subspaces and whole-donor replacement.

We use two models. The first is an exact two-variable model we write ourselves: a routing decision R, a side
decision S, and an unused copy of R, hidden in eight neurons by a random rotation. The second is frozen GPT-2 Small
(`gpt2` at revision `607a30d7`) on an IOI-style name-role task, with 72 training prompts, 48 development prompts
and 96 final prompts built from three templates it never sees in training.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.4.1] Indirect Object Identification, [1.3.1] Linear Probes, [11.1] PCA, SVD and Geometry Controls.

From [1.4.1] you need the IOI task and activation patching. The mean-difference direction we use as a control is
the one [9.1] Refusal Directions and Representation Engineering builds; you don't need to have done 9.1 first.

**Setup.** The full notebook took about 15 minutes on a shared machine using four CPU threads,
including the quiz runs and the Bonus. The first run downloads GPT-2 Small (about 0.5 GB). Allow about 90 minutes
to work through the exact model and 2–3 hours for GPT-2.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Specify the counterfactual

You'll write the high-level model as code: two binary variables and a joint output, and an interchange that
copies one variable from a source example into a base example.

> ##### Learning Objectives
>
> - Distinguish an observation, an intervention, and an output prediction.
> - Implement a high-level model and enumerate its interchange interventions.
> - Explain why a full donor swap can change an unrelated variable.

### 2️⃣ Implement a distributed intervention

You'll implement the rotate / swap / unrotate intervention as a projector on a thin orthonormal basis, and build
the exact model with a used feature and an unused copy.

> ##### Learning Objectives
>
> - Derive a subspace swap from rotate, replace, and unrotate.
> - Preserve the orthogonal complement and test composition of interventions.
> - Check gradients against an independent finite-difference oracle.

### 3️⃣ Learn and falsify an alignment

You'll train the subspace by gradient descent on counterfactual answers, and compare it with the unused copy, the
mean direction, shuffled targets and random subspaces.

> ##### Learning Objectives
>
> - Optimize intervention loss while keeping the neural model frozen.
> - Compare changed-variable and unchanged-variable agreement.
> - Retain all seeds, shuffled-supervision controls and random subspaces.
> - Separate correct output behavior from recovery of an exact internal coordinate.

### 4️⃣ Intervene on a GPT-2 role

You'll specify the name-role counterfactual for GPT-2 and resume the frozen transformer from a cached activation,
with gradients.

> ##### Learning Objectives
>
> - Define the intended counterfactual without copying the donor's answer.
> - Implement a differentiable continuation through native GPT-2 blocks.
> - Check cached and full-forward logits and gradients independently.

### 5️⃣ Compare predictive and causal objectives

You'll fit an observational role probe and a minibatch DAS alignment, and pick the layer, position and rank on
development prompts.

> ##### Learning Objectives
>
> - Fit an observational role probe and test its intervention separately.
> - Train a context-aware minibatch alignment with frozen model weights.
> - Select a site and rank using development prompts only.

### 6️⃣ Test the frozen hypothesis

You'll run the chosen recipe once on the 96 final prompts, against every control on the same axes.

> ##### Learning Objectives
>
> - Evaluate all seeds, random subspaces and shuffled-target controls.
> - Compare a learned subspace with replacing the whole residual vector.
> - Inspect transfer to new templates and new names.

### 🎯 Held-out Quiz

Predict what happens when the copy overlaps the used feature, when we change the rank, site or training set,
and when we score the pairs where GPT-2 itself makes an error.

> ##### Learning Objectives
>
> - Use the readout to predict which swaps change the exact model's answer.
> - Compare the GPT-2 interventions with the controls on the same pairs.
> - Explain how selecting pairs by GPT-2's mistakes can affect the ranking.

### ☆ Bonus

You'll let the optimizer choose the dimension, check whether two learned interventions commute, and use an
exact CPU example to see what a second observation tells you about the answer that came second.

> **Bonus objectives**
>
> - Compare a learned boundary with a fixed intervention rank.
> - Check whether swapping two variables in different orders gives the same answer.
> - Test which summaries of the first observation suffice to predict the second answer.

## Setup code

Run the cells below. The exact model runs in seconds. Comparing six sites in GPT-2 took about 3½ minutes
on our machine. You'll see a line as each site finishes. The final evaluation in Part 6 took about 4 minutes.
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
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython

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
from chapter11_representation_geometry.exercises.part3_causal_abstraction_das import tests, utils
from chapter11_representation_geometry.exercises.part3_causal_abstraction_das.das_native import (
    capture_native,
    full_forward_intervention,
    require_frozen,
)
from chapter11_representation_geometry.exercises.part3_causal_abstraction_das.run_native_development import weight_digest

if MAIN:
    t.set_num_threads(4)
    plt.style.use("seaborn-v0_8-whitegrid")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Specify the counterfactual
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two decisions, four possible answers

Our high-level model has two independent binary intermediate variables: a
routing decision $R$ and a side decision $S$. It reports the joint output
$Y = 2R + S$, so class 3 means $(R,S)=(1,1)$.

Take a base example $(0,1)$ and a source example $(1,0)$. Interchanging **only
$R$** produces $(1,1)$, hence output 3. Copying the entire source produces output
2. The distinction matters: an intervention that copies every answer need not
isolate the variable we intended to explain.

An interchange obtains the replacement value from another ordinary model run.
It then overrides the selected variable's normal mechanism, leaving other
mechanisms and the base input fixed. We will use all 16 base/source combinations,
including pairs whose routing decisions are already equal.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 1 — Intervene on a named high-level variable

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement the variable replacement and recompute the joint output. Inputs have shape `[examples, 2]`. The `variables` tuple may select neither, either, or both columns. Do not
modify the caller's tensors.

<details><summary>Help</summary>

Clone the base settings, then copy only selected source columns. The output is computed from the resulting settings; returning the source's output skips the central counterfactual
question.

</details>

<details><summary>Expected output</summary>

Base `[0, 1]`, source `[1, 0]`, and variable `(0,)` give `[1, 1]` and output `3`. A whole-source swap gives output `2`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def high_level_interchange(
#     base: t.Tensor, source: t.Tensor, variables: tuple[int, ...]
# ) -> t.Tensor:
#     "Replace named binary variables, preserving the rest of each base row."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def high_level_interchange(
    base: t.Tensor, source: t.Tensor, variables: tuple[int, ...]
) -> t.Tensor:
    """Replace named binary variables, preserving the rest of each base row.

    Column 0 is a routing decision; column 1 is an independent side decision.
    This returns the intervened variable setting, before evaluating the output.
    """
    if base.ndim != 2 or base.shape[1] != 2 or source.shape != base.shape:
        raise ValueError("Expected paired [examples, two binary variables] arrays.")
    if not t.all((base == 0) | (base == 1)) or not t.all((source == 0) | (source == 1)):
        raise ValueError("The high-level variables must be binary.")
    if len(set(variables)) != len(variables) or any(i not in (0, 1) for i in variables):
        raise ValueError("Choose distinct variables from (0, 1).")
    result = base.clone()
    result[:, list(variables)] = source[:, list(variables)]
    return result
# END SOLUTION



# EXERCISE
# def high_level_output(variables: t.Tensor) -> t.Tensor:
#     "Joint output class for routing and side decisions: 2 * routing + side."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def high_level_output(variables: t.Tensor) -> t.Tensor:
    """Joint output class for routing and side decisions: 2 * routing + side."""
    return (2 * variables[:, 0] + variables[:, 1]).long()
# END SOLUTION


# HIDE
if MAIN:
    tests.test_high_level_mechanisms(high_level_interchange, high_level_output)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

Specify the named variable and recompute the joint output while preserving the base variables outside the intervention.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Implement a distributed intervention
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Rotate, replace, and unrotate

Let $h_b,h_s\in\mathbb R^d$ be row-vector activations. Suppose the columns of
$Q\in\mathbb R^{d\times k}$ span the feature we want to exchange, with
$Q^\top Q=I_k$. Complete them to an orthogonal basis $[Q,Q_\perp]$.

In the rotated coordinates, replace $h_bQ$ with $h_sQ$ and preserve
$h_bQ_\perp$. Transforming back gives

$$h'_b = h_sQQ^\top + h_bQ_\perp Q_\perp^\top
       = h_b + (h_s-h_b)QQ^\top.$$

The second expression needs only a thin basis. It can represent any rank-$k$
orthogonal subspace without constructing a $d\times d$ rotation. Changing
column signs or rotating within that subspace leaves the intervention unchanged.

We will optimize an unconstrained matrix $A$ and use its reduced QR basis $Q(A)$
at every step. This is differentiable away from rank loss; it is not a claim
that QR is well-behaved when columns become dependent. The projector stays
orthogonal throughout training.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 2 — Parameterize an orthonormal subspace

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return a `[width, rank]` orthonormal basis from a full-column-rank floating matrix. Reject dependent or nonfinite columns; handle rank zero. Use reduced QR and make the diagonal of
the corresponding triangular factor nonnegative.

<details><summary>Help</summary>

For `A = Q @ R`, multiply each column of Q by the sign of the matching diagonal of R. The projection Q Q.T is sign-invariant. Do not detach Q: a later loss must differentiate
through it.

</details>

<details><summary>Expected output</summary>

`Q.T @ Q` is the identity. You will check the full intervention gradient after implementing the swap and loss.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def orthonormal_columns(raw: t.Tensor) -> t.Tensor:
#     "Differentiable reduced QR, with a defined sign convention."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def orthonormal_columns(raw: t.Tensor) -> t.Tensor:
    """Differentiable reduced QR, with a defined sign convention.

    Only the column span is used by an intervention. QR signs do not change its
    projector. The sign convention makes saved bases easier to compare; QR is
    differentiable only away from rank loss. A zero-column basis is allowed.
    """
    if raw.ndim != 2 or raw.shape[1] > raw.shape[0] or not raw.is_floating_point():
        raise ValueError("Use a floating [width, rank] matrix, with rank <= width.")
    if not t.isfinite(raw).all():
        raise ValueError("The alignment parameters must be finite.")
    if raw.shape[1] == 0:
        return raw.clone()
    if int(t.linalg.matrix_rank(raw.detach())) != raw.shape[1]:
        raise ValueError("QR alignment requires linearly independent columns.")
    q, r = t.linalg.qr(raw, mode="reduced")
    signs = t.where(r.diagonal() < 0, -1.0, 1.0)
    return q * signs
# END SOLUTION


# HIDE
if MAIN:
    tests.test_orthonormal_columns(orthonormal_columns)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 3 — Swap only the selected subspace

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement the derived row-vector formula. Validate dimensions and orthonormality. The tests compare it with an independently computed full rotation, including rank-zero and
full-rank cases.

<details><summary>Hint - draw it first</summary>

Draw the plane with $h_b$ and $h_s$ as two points, and the column $q$ of a rank-1 $Q$ as a line through the
origin. Drop each point onto the line: their shadows sit at $h_b \cdot q$ and $h_s \cdot q$. The swapped point
$h'_b$ keeps $h_b$'s position across the line and takes $h_s$'s position along it. So you start at $h_b$ and
move along $q$ by the difference of the shadows:

$$h'_b = h_b + \big((h_s - h_b)\cdot q\big)\, q.$$

With $k$ orthonormal columns, each column adds one such term, and the sum is $h_b + (h_s - h_b) Q Q^\top$. No
$d \times d$ rotation is needed.

</details>

<details><summary>Help - my swap fails the complement test</summary>

A common bug is using `Q.T @ Q` as the activation-space projector; that matrix lives in feature-coordinate space. Compute `(source-base) @ Q @ Q.T`. No-op, source-coordinate
equality and complement preservation test different failure modes.

</details>

<details><summary>Expected output</summary>

Self-swap is exactly unchanged; rank zero changes nothing; full rank recovers the complete donor. Swaps in disjoint orthogonal subspaces commute, while a second swap in the same
subspace overwrites the first.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def subspace_interchange(base: t.Tensor, source: t.Tensor, basis: t.Tensor) -> t.Tensor:
#     "Copy source coordinates in a column-orthonormal subspace."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def subspace_interchange(base: t.Tensor, source: t.Tensor, basis: t.Tensor) -> t.Tensor:
    """Copy source coordinates in a column-orthonormal subspace.

    For row vectors, h' = h + (s - h) Q Q.T. All base coordinates in the
    orthogonal complement are preserved. This is equivalent to rotate, replace
    the selected coordinates, then unrotate, without building a width^2 matrix.
    """
    if base.ndim != 2 or source.shape != base.shape:
        raise ValueError("Expected paired [examples, width] activations.")
    if basis.ndim != 2 or basis.shape[0] != base.shape[1]:
        raise ValueError("The basis must have shape [width, rank].")
    gram = basis.T @ basis
    identity = t.eye(basis.shape[1], dtype=basis.dtype, device=basis.device)
    if not t.allclose(gram, identity, atol=1e-5, rtol=1e-5):
        raise ValueError("Subspace interchange needs orthonormal columns.")
    return base + ((source - base) @ basis) @ basis.T
# END SOLUTION


# HIDE
if MAIN:
    tests.test_subspace_interchange(subspace_interchange)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The low-level model: a used feature and an unused copy

The following model is deliberately small enough to inspect. Its latent vector
starts with `[2R-1, 2S-1, 2R-1]` and then independent Gaussian nuisance values.
A fixed random orthogonal matrix hides these coordinates in eight neurons.
The readout uses the first two latent coordinates and ignores the third.

That third coordinate predicts R perfectly. Its redundancy is observational;
it has no causal path to the output. We keep it to give the causal test an
honest adversary. All 16 variable pairs occur in both splits, but the held-out
examples have new nuisance values. This tests nuisance generalization, not
unseen binary concepts.

Read the encoder and readout before running them. They are the entire neural
model: there is no hidden trained network behind this example.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_organism(width: int = 8, seed: int = 17) -> dict:
    if width < 3:
        raise ValueError("The organism needs two causal variables and one unused copy.")
    generator = t.Generator().manual_seed(seed)
    rotation = t.linalg.qr(t.randn(width, width, dtype=t.float64, generator=generator)).Q
    classes = t.tensor(list(itertools.product((-1, 1), repeat=2)), dtype=t.float64)
    return {"rotation": rotation, "readout": 2.0 * rotation[:, :2] @ classes.T}


def organism_pairs(organism: dict, repeats: int, seed: int) -> dict:
    """All 16 base/source variable pairs, each with fresh independent nuisances."""
    variables = t.tensor(list(itertools.product((0, 1), repeat=2)))
    base_variables = variables.repeat_interleave(4, 0).repeat(repeats, 1)
    source_variables = variables.repeat(4, 1).repeat(repeats, 1)
    generator = t.Generator().manual_seed(seed)
    rotation = organism["rotation"]

    def encode(values):
        latent = t.randn(len(values), rotation.shape[0], dtype=t.float64, generator=generator)
        latent[:, :2] = 2 * values - 1
        latent[:, 2] = latent[:, 0]  # Perfectly predictive; the readout ignores this column.
        return latent @ rotation.T

    return {
        "base": encode(base_variables),
        "source": encode(source_variables),
        "base_variables": base_variables,
        "source_variables": source_variables,
    }

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    organism = make_organism()
    train = organism_pairs(organism, repeats=16, seed=101)
    heldout = organism_pairs(organism, repeats=64, seed=202)
    rotation = organism["rotation"]
    readout_before = organism["readout"].clone()
    latent = heldout["base"] @ rotation
    used_probe_accuracy = float(((latent[:, 0] > 0) == heldout["base_variables"][:, 0]).double().mean())
    unused_probe_accuracy = float(
        ((latent[:, 2] > 0) == heldout["base_variables"][:, 0]).double().mean()
    )
    print(
        f"Used feature probe: {used_probe_accuracy:.0%}; unused feature probe: {unused_probe_accuracy:.0%}"
    )
    print(f"Training pairs: {len(train['base'])}; held-out pairs: {len(heldout['base'])}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

An orthogonal subspace interchange copies selected donor coordinates and preserves the base complement; a perfect probe of an unused copy is insufficient.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Learn and falsify an alignment
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Score the commuting diagram

The high-level route computes $H_{R\leftarrow R_s}(b)$. The low-level route
patches a subspace and reads the output, $L_{Q\leftarrow Q_s}(b)$. **Interchange
intervention accuracy (IIA)** is the fraction of specified pairs for which those
outputs agree. It depends on the intervention distribution and output mapping.
Finite held-out IIA is evidence on those cases; it is not a proof for every
possible intervention or an identification of unique internal coordinates.

For training, use cross entropy against the high-level counterfactual output.
Compute the normalizer over all four classes. For a language model this becomes
the full vocabulary; normalizing over two candidate names is a different loss.
Keep a separate changed-variable score. Half our pairs have the same R already,
so doing nothing earns 50% overall IIA while implementing none of the changes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 4 — Train on counterfactual answers and measure agreement

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement stable cross entropy and masked output agreement. Targets are integer output classes. Return NaN for an empty subgroup, since it provides no accuracy evidence. Now check
the entire differentiable path against finite differences.

<details><summary>Help</summary>

Use `logsumexp(logits, -1)` minus the selected target logit. For the gradient oracle, the test computes a projector independently as `A @ solve(A.T @ A, A.T)`; it does not call
your QR implementation.

</details>

<details><summary>Expected output</summary>

Extreme logits remain finite. A no-op will score 50% overall and 0% on changed-variable pairs. The full gradient agrees with independent central finite differences.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def intervention_loss(logits: t.Tensor, target: t.Tensor) -> t.Tensor:
#     "Mean full-output-space cross entropy against high-level counterfactuals."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def intervention_loss(logits: t.Tensor, target: t.Tensor) -> t.Tensor:
    """Mean full-output-space cross entropy against high-level counterfactuals."""
    if logits.ndim != 2 or target.shape != (logits.shape[0],) or not len(target):
        raise ValueError("Use nonempty [examples, classes] logits and one target per row.")
    if target.dtype != t.long:
        raise ValueError("Targets must be integer class indices (torch.long).")
    if t.any(target < 0) or t.any(target >= logits.shape[1]):
        raise ValueError("A target is outside the output vocabulary.")
    log_normalizer = t.logsumexp(logits, dim=-1)
    target_logit = logits.gather(1, target[:, None]).squeeze(1)
    return (log_normalizer - target_logit).mean()
# END SOLUTION



# EXERCISE
# def interchange_accuracy(logits: t.Tensor, target: t.Tensor, mask: t.Tensor | None = None) -> float:
#     "Output agreement on a specified intervention distribution."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def interchange_accuracy(logits: t.Tensor, target: t.Tensor, mask: t.Tensor | None = None) -> float:
    """Output agreement on a specified intervention distribution.

    An empty subgroup is undefined (NaN), not perfect agreement. Report both
    all-pair IIA and changed-variable IIA: identity pairs can inflate an average.
    """
    if logits.ndim != 2 or target.shape != (len(logits),):
        raise ValueError("Use one target for each logit row.")
    if mask is None:
        mask = t.ones_like(target, dtype=t.bool)
    if mask.shape != target.shape or mask.dtype != t.bool:
        raise ValueError("The subgroup mask must be a boolean vector of matching shape.")
    if not mask.any():
        return float("nan")
    return float((logits.argmax(-1)[mask] == target[mask]).double().mean())
# END SOLUTION


# HIDE
if MAIN:
    tests.test_intervention_loss_and_accuracy(intervention_loss, interchange_accuracy)
    tests.test_intervention_gradient(orthonormal_columns, subspace_interchange, intervention_loss)
    tests.test_unused_copy_counterexample(subspace_interchange, interchange_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output — check the metric and its gradient</summary>

```text
Loss and interchange accuracy tests passed!
Finite-difference gradient test passed!
Unused-copy counterexample tests passed!
```

</details>

<details><summary>Help — what does agreement certify?</summary>

Keep the joint-output target, the changed-variable mask and the unchanged side
decision separate. Identity pairs can inflate all-pair agreement. A finite
nonzero gradient confirms an optimization path; it does not establish that the
learned intervention implements the intended mechanism.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def evaluate_alignment(organism: dict, pairs: dict, basis: t.Tensor) -> dict:
    """Keep output agreement, coordinate errors and collateral changes distinct."""
    target_variables = high_level_interchange(
        pairs["base_variables"], pairs["source_variables"], (0,)
    )
    targets = high_level_output(target_variables)
    patched = subspace_interchange(pairs["base"], pairs["source"], basis)
    logits = patched @ organism["readout"]
    latent = patched @ organism["rotation"]
    changed = pairs["base_variables"][:, 0] != pairs["source_variables"][:, 0]
    expected = (2 * target_variables - 1).double()
    return {
        "iia": interchange_accuracy(logits, targets),
        "changed_iia": interchange_accuracy(logits, targets, changed),
        "unchanged_iia": interchange_accuracy(logits, targets, ~changed),
        "loss": float(intervention_loss(logits, targets)),
        "side_decision_accuracy": float(
            ((latent[:, 1] > 0) == target_variables[:, 1]).double().mean()
        ),
        "routing_coordinate_mae": float((latent[:, 0] - expected[:, 0]).abs().mean()),
        "side_coordinate_mae": float((latent[:, 1] - expected[:, 1]).abs().mean()),
        "unused_copy_constraint_error": float((latent[:, 0] - latent[:, 2]).abs().mean()),
        "examples": len(targets),
        "changed_examples": int(changed.sum()),
    }

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## First compare interventions you can explain exactly

For the base/source pair `(0,1) → (1,0)`, the high-level intervention requests
joint output 3. Read the actual distributions below. The full donor changes the
side decision too. The unused-copy swap leaves the output unchanged.

The mean-difference direction is a useful successful baseline here: it includes
both the used coordinate and its copy. Its success prevents us from claiming
that a trained DAS alignment is needed for this simple organism.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    bases = {
        "No-op": rotation[:, :0],
        "Known causal": rotation[:, :1],
        "Unused copy": rotation[:, 2:3],
        "Mean direction": (rotation[:, :1] + rotation[:, 2:3]) / 2**0.5,
        "Full donor": rotation,
    }
    example_index = 6  # Base (0, 1), donor (1, 0): request (1, 1), class 3.
    base = heldout["base"][example_index : example_index + 1]
    source = heldout["source"][example_index : example_index + 1]
    example_probabilities = t.stack(
        [
            (subspace_interchange(base, source, q) @ organism["readout"]).softmax(-1)[0]
            for q in bases.values()
        ]
    )
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    image = ax.imshow(example_probabilities.numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(4), ["(0,0)", "(0,1)", "(1,0)", "(1,1)" + chr(10) + "requested"])
    ax.set_yticks(range(len(bases)), list(bases))
    ax.set(
        xlabel="Joint (routing, side) output",
        title="A perfect probe can have no causal effect",
    )
    for i in range(len(bases)):
        for j in range(4):
            value = float(example_probabilities[i, j])
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.5 else "black",
            )
    fig.colorbar(image, ax=ax, label="Actual model probability")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_exact_interchanges.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Learn the intervention rather than the probe

DAS minimizes the disagreement induced by interventions. Here only the thin
alignment parameters are trainable; the encoder, readout and high-level model
stay fixed. A gradient still has to pass through the readout to the intervention.
Wrapping that continuation in `no_grad()` would sever the learning signal.

We use 300 full-batch Adam updates at learning rate .03, three initializations,
and a rank-one subspace. These are small-model development settings, not an
optimized recipe for GPT-2. The final update is returned. No held-out metric
chooses a checkpoint, and every seed is retained.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 5 — Optimize a distributed alignment

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Initialize a thin trainable matrix with a local seeded generator. At every step, construct Q, patch the training base activations, run the frozen continuation and minimize
counterfactual cross entropy. Record loss and IIA from step 0 through the final step.

<details><summary>Hint - why optimize a raw matrix and not Q itself?</summary>

If you put Q itself in the optimizer, one Adam step adds an arbitrary update to it, and its columns stop being
orthonormal; the "swap" is then no longer a projection. Instead, keep an unconstrained `raw` matrix and recompute
`Q = orthonormal_columns(raw)` at every step. QR turns *any* full-rank `raw` into orthonormal columns spanning the
same space, so whatever step Adam takes on `raw`, the Q you use is always a valid basis. Gradients flow back
through QR to `raw`.

</details>

<details><summary>Help - what belongs in the optimizer?</summary>

The optimizer should receive only the raw alignment matrix. Detach cached base/source activations, but keep autograd through Q, the swap and the model continuation. Zero the
alignment gradient before backpropagating; check it is finite and nonempty.

</details>

<details><summary>Expected output</summary>

Training intervention loss falls, a fresh-nuisance test exceeds 98% IIA, and the model readout is bitwise unchanged. The test does not require recovering a unique planted vector.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_alignment(
#     base: t.Tensor,
#     source: t.Tensor,
#     targets: t.Tensor,
#     continue_model: Callable[[t.Tensor], t.Tensor],
#     *,
#     rank: int,
#     steps: int = 200,
#     learning_rate: float = 0.03,
#     seed: int = 0,
# ) -> dict:
#     "Optimize only a subspace using frozen activations and a frozen model tail."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_alignment(
    base: t.Tensor,
    source: t.Tensor,
    targets: t.Tensor,
    continue_model: Callable[[t.Tensor], t.Tensor],
    *,
    rank: int,
    steps: int = 200,
    learning_rate: float = 0.03,
    seed: int = 0,
) -> dict:
    """Optimize only a subspace using frozen activations and a frozen model tail.

    This small full-batch implementation is used by the exact organism. For a
    transformer, the continuation also needs each base prompt's untouched token
    positions. The caller must freeze model weights but retain autograd through
    the tail; inference_mode/no_grad around that tail would break DAS training.
    The returned alignment is the final step, not a test-selected checkpoint.
    """
    if not 1 <= rank <= base.shape[-1] or steps < 1 or learning_rate <= 0:
        raise ValueError("Use a feasible positive rank, step count and learning rate.")
    base, source = base.detach(), source.detach()
    generator = t.Generator(device=base.device).manual_seed(seed)
    raw = t.nn.Parameter(
        t.randn(base.shape[1], rank, dtype=base.dtype, device=base.device, generator=generator)
    )
    optimizer = t.optim.Adam([raw], lr=learning_rate)
    history = []
    for step in range(steps + 1):
        q = orthonormal_columns(raw)
        patched = subspace_interchange(base, source, q)
        logits = continue_model(patched)
        loss = intervention_loss(logits, targets)
        if not t.isfinite(loss):
            raise ValueError("The intervention objective became nonfinite.")
        history.append(
            {
                "step": step,
                "loss": float(loss.detach()),
                "iia": interchange_accuracy(logits.detach(), targets),
            }
        )
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if raw.grad is None or not t.isfinite(raw.grad).all():
            raise ValueError("A finite gradient must reach the alignment parameters.")
        optimizer.step()
    return {"basis": q.detach().clone(), "history": history}
# END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_alignment(fit_alignment)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    target = high_level_output(
        high_level_interchange(train["base_variables"], train["source_variables"], (0,))
    )
    fits = {}
    for seed in (0, 1, 2):
        for kind in ("DAS", "Shuffled targets"):
            targets = target
            if kind == "Shuffled targets":
                permutation = t.randperm(len(target), generator=t.Generator().manual_seed(400 + seed))
                targets = target[permutation]
            fitted = fit_alignment(
                train["base"],
                train["source"],
                targets,
                lambda h: h @ organism["readout"],
                rank=1,
                steps=300,
                learning_rate=0.03,
                seed=seed,
            )
            key = f"{kind}/seed{seed}"
            fits[key] = fitted
            bases[key] = fitted["basis"]
    for draw in range(32):
        bases[f"Random/draw{draw}"] = orthonormal_columns(
            t.randn(8, 1, dtype=t.float64, generator=t.Generator().manual_seed(600 + draw))
        )
    results = {name: evaluate_alignment(organism, heldout, q) for name, q in bases.items()}
    assert t.equal(readout_before, organism["readout"]), "Only alignment parameters may change."
    print("All six fits completed; all 32 random subspaces retained; model weights unchanged.")
    for group in ("DAS", "Shuffled targets", "Random"):
        values = [r["changed_iia"] for name, r in results.items() if name.startswith(group + "/")]
        print(f"{group}: changed-R IIA mean {np.mean(values):.1%}, min {min(values):.1%}, max {max(values):.1%}")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for name, fit in fits.items():
        shuffled = name.startswith("Shuffled")
        axes[0].plot(
            [r["step"] for r in fit["history"]],
            [r["loss"] for r in fit["history"]],
            color="#8a9eb2" if shuffled else "#bf4c28",
            alpha=0.7,
            linestyle="--" if shuffled else "-",
            label=name,
        )
    axes[0].set(
        xlabel="Alignment update",
        ylabel="Training counterfactual cross entropy",
        title="Optimize the alignment, keep the model frozen",
    )
    axes[0].legend(fontsize=7)
    groups = [
        "No-op",
        "Unused copy",
        "Known causal",
        "Mean direction",
        "Full donor",
        "DAS",
        "Shuffled targets",
        "Random",
    ]
    for x, group in enumerate(groups):
        chosen = [r for name, r in results.items() if name == group or name.startswith(group + "/")]
        for offset, field, color, label in [
            (-0.16, "iia", "#8a9eb2", "All pairs"),
            (0.16, "changed_iia", "#bf4c28", "Changed R only"),
        ]:
            values = [r[field] for r in chosen]
            jitter = np.linspace(-0.06, 0.06, len(values)) if len(values) > 1 else np.zeros(1)
            axes[1].scatter(
                x + offset + jitter, values, c=color, s=20, alpha=0.65, label=label if x == 0 else None
            )
            axes[1].plot(
                [x + offset - 0.1, x + offset + 0.1], [np.mean(values)] * 2, color=color, linewidth=2
            )
    axes[1].set_xticks(range(len(groups)), groups, rotation=40, ha="right")
    axes[1].set(
        ylim=(-0.04, 1.08),
        ylabel="Held-out interchange accuracy",
        title="Identity pairs can hide failed interventions",
    )
    axes[1].legend(fontsize=8)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_learning_and_controls.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this plot?</summary>

All three learned subspaces reach 100% output agreement in this experiment, as
do the known causal subspace and the observational mean direction. The unused
copy gets 0% on changed-R pairs; random subspaces average about 6%, with the
strongest near 59%. All 32 remain visible. Shuffled supervision sometimes has
partial effects too: it is not guaranteed to do nothing.

The readout cannot distinguish every latent value that yields the same winning
class. Cross entropy can prefer an edit that pushes beyond the source's original
coordinate and raises confidence. Thus perfect answer agreement does not recover
the exact coordinate or a unique direction. Inspect the errors below rather than
concluding that a successful optimizer has uniquely identified the mechanism.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    comparison_names = [
        "Known causal",
        "Unused copy",
        "Mean direction",
        "Full donor",
        "DAS/seed0",
        "DAS/seed1",
        "DAS/seed2",
    ]
    for ax, metric, label in [
        (axes[0], "routing_coordinate_mae", "Routing coordinate mean absolute error"),
        (axes[1], "side_decision_accuracy", "Preserved base side decision"),
    ]:
        ax.bar(
            range(len(comparison_names)),
            [results[name][metric] for name in comparison_names],
            color=["#487d9b"] * 4 + ["#bf4c28"] * 3,
        )
        ax.set_xticks(range(len(comparison_names)), comparison_names, rotation=40, ha="right")
        ax.set(ylabel=label)
    axes[0].set_title("Correct classes do not imply exact coordinates")
    axes[1].set_title("Whole-donor swaps change another decision")
    axes[1].set_ylim(0, 1.05)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_coordinate_and_specificity.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which probe does DAS agree with?

We have two perfect probes of R: the used feature (the first latent coordinate, which the readout reads) and its
unused copy (the third, which it ignores). All three DAS seeds swap R correctly on every held-out pair, as do the
used feature and the mean of the two. So output agreement alone can't tell us *which* direction DAS learned.

**Make a prediction first:** where will DAS's learned direction point? Along the used feature, along the unused
copy, or somewhere else? Write down the angle you expect between DAS's direction and the unused copy, where 0° is
the copy and 90° is the used feature.

The cell below answers this, and then sweeps a rank-one swap from the unused copy (0°) to the used feature (90°)
inside the plane of the two probes, marking where each DAS seed lands.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    used, copy = rotation[:, 0], rotation[:, 2]
    das_angles = {}
    for seed in (0, 1, 2):
        q = bases[f"DAS/seed{seed}"][:, 0]
        in_plane = float(t.stack([q @ used, q @ copy]).norm())
        das_angles[seed] = math.degrees(math.atan2(abs(float(q @ used)), abs(float(q @ copy))))
        print(
            f"DAS seed {seed}: |cos| with used feature {abs(float(q @ used)):.2f}, with unused copy "
            f"{abs(float(q @ copy)):.2f}, with side feature {abs(float(q @ rotation[:, 1])):.3f}; "
            f"{in_plane:.0%} of its length in the plane of the two probes, at {das_angles[seed]:.0f}° from the copy"
        )

    def angle_basis(degrees):
        angle = math.radians(degrees)
        return (math.cos(angle) * rotation[:, 2:3] + math.sin(angle) * rotation[:, :1]).contiguous()

    sweep = list(range(0, 91, 5))
    sweep_results = [evaluate_alignment(organism, heldout, angle_basis(a)) for a in sweep]
    PLAY_ANGLE_DEGREES = 30  # try your own angle; the red marker shows it
    play_result = evaluate_alignment(organism, heldout, angle_basis(PLAY_ANGLE_DEGREES))
    print(
        f"Angle {PLAY_ANGLE_DEGREES}°: changed-R IIA {play_result['changed_iia']:.0%}, "
        f"routing coordinate error {play_result['routing_coordinate_mae']:.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for ax, metric, label in [
        (axes[0], "changed_iia", "Held-out changed-R IIA"),
        (axes[1], "routing_coordinate_mae", "Routing coordinate error"),
    ]:
        ax.plot(sweep, [r[metric] for r in sweep_results], "o-", color="#487d9b", label="Swap at this angle")
        ax.plot([PLAY_ANGLE_DEGREES], [play_result[metric]], "o", color="#bf4c28", ms=10, label="Your angle")
        for seed, angle in das_angles.items():
            ax.axvline(angle, color="#182c3a", linestyle=":", alpha=0.7, label="DAS seeds" if seed == 0 else None)
        ax.set(
            xlabel="Angle from the unused copy towards the used feature (degrees)",
            ylabel=label,
            xticks=range(0, 91, 15),
        )
    axes[0].set_ylim(-0.04, 1.08)
    axes[0].legend(fontsize=8)
    axes[0].set_title("A continuous rotation, an all-or-nothing answer")
    axes[1].set_title("Coordinate error keeps changing after IIA saturates")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_angle_play.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this plot?</summary>

DAS's direction lies almost entirely in the plane of the two probes. The fraction of its length in that plane
rounds to 100%, even though seed 0 has a small projection onto the side feature (|cos| 0.001). All three seeds
land 61–64° from the unused copy, with |cos| 0.87–0.90 with the used feature and 0.43–0.48 with the copy.
DAS agrees *mostly* with the used probe, tilted towards the copy.

The sweep shows why that is allowed. A swap along a unit direction $q$ at angle $\theta$ from the copy moves the
used coordinate by $\big((h_s - h_b)\cdot q\big)\,\sin\theta$. The source and base differ along the used feature
*and* the copy by the same amount (the copy always equals R), so $(h_s - h_b)\cdot q \propto \cos\theta + \sin\theta$,
and the readout flips once $(\cos\theta + \sin\theta)\sin\theta > \tfrac12$, i.e. above 22.5°. That is the jump
between 20° and 25° in the left panel: the basis turns smoothly, but the answer is all-or-nothing.

Above the threshold, every angle gets 100%, but the right panel shows they don't all put the used coordinate in
the same place. Only 45° (the mean direction, which moves the used coordinate by exactly the right amount) and 90°
(the used feature itself) copy it exactly. At the DAS angles the used coordinate overshoots, giving a mean
absolute error of about 0.2 across all pairs. Cross entropy rewards the extra confidence even when the winning
class stays the same. Output agreement doesn't identify a unique direction.

</details>

**Try it yourself.** Change `PLAY_ANGLE_DEGREES` and rerun. Then switch the high-level variable in the first
exercise to `(1,)` and build the corresponding intervention using `rotation[:, 1:2]`: the desired output must now
preserve the base *routing* decision. Merely changing the target labels after a routing swap is not the same
experiment.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

Use intervention-supervised fitting, preserve all seeds and compare output agreement, coordinate error and collateral changes separately.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Intervene on a GPT-2 role
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The exact model let us inspect the whole computation. We now have a less
cooperative model: GPT-2, with 12 transformer blocks and 768 residual coordinates.
We will keep its weights frozen and learn a small subspace to interchange.

Consider this pair of prompts:

> **Base:** When Mary and John went to the store, John gave a book to ...
>
> **Source:** When Tom and James went to the store, Tom gave a book to ...

The base answer is **Mary**. The source answer is **James**. Our intervention's
answer should be **John**. Why? We want to copy *which of the first two people
repeats*, preserving the base names. Copying the source's answer would solve a
different task.

Write the first two names as $A, B$, and the repeated-name role as
$R \in \{0,1\}$. Our high-level model is

$$Y(A,B,R) = \begin{cases} B & R=0 \\ A & R=1. \end{cases}$$

The high-level interchange sets $R_b \leftarrow R_s$. It predicts
$Y(A_b,B_b,R_s)$, while an ordinary source-prompt forward predicts
$Y(A_s,B_s,R_s)$. These need not agree. This distinction is what makes the
cross-name control informative.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 6 — Specify the name-role counterfactual

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `role_interchange_targets`. `base_names` contains two vocabulary token
IDs per example, in first-occurrence order. `source_roles` contains 0 or 1. Return
one target vocabulary ID per intervention. The target depends only on the base
names and the source role. Even if GPT-2 guesses Mary on the rewritten prompt
where Mary repeats, the requested answer is still John.

<details><summary>Help — which column do you select?</summary>

When source R is zero, the first base name repeats, so the answer is the second
base name: column one. When source R is one, select column zero. This is a gather
operation with column indices `1 - source_roles`.

</details>

<details><summary>Expected output</summary>

The first four test interventions return `[29, 11, 53, 37]`. Changing the source role selects the other base name while retaining the base token IDs.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def role_interchange_targets(base_names: t.Tensor, source_roles: t.Tensor) -> t.Tensor:
#     "Return the base name that does not repeat after copying the source role."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def role_interchange_targets(base_names: t.Tensor, source_roles: t.Tensor) -> t.Tensor:
    if base_names.ndim != 2 or base_names.shape[1] != 2:
        raise ValueError("Use two base name token IDs per example.")
    if source_roles.shape != (len(base_names),) or not t.all(
        (source_roles == 0) | (source_roles == 1)
    ):
        raise ValueError("Use one binary source role per example.")
    return base_names.gather(1, (1 - source_roles.long())[:, None]).squeeze(1)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_role_interchange_targets(role_interchange_targets)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The data and the frozen model

We use 72 training prompts and 48 development prompts. Every base has four
interventions: a donor with the same names or completely different names, with
each possible repeated role. The exact same-prompt case is an identity control;
we will keep it separate from changed-role accuracy. The final set has 96
prompts with new templates and name pairings. We will run it only after choosing
our layer and rank on development data.

Names must each occupy one space-prefixed GPT-2 token. A token-offset check
locates the repeated subject exactly. We use left padding and explicit position
IDs so unequal prompt lengths do not shift the model's position embeddings.
These are provided data and tokenization helpers; the interventions and fitting
methods remain yours to implement.

The checkpoint is pinned to revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` of `gpt2`, so the numbers below
are reproducible; the first run downloads it. The experiment runs
on CPU in float32; freezing weights does not remove the need for gradients
through the layers *after* an intervention.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        utils.MODEL_ID, revision=utils.REVISION
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    gpt2 = (
        AutoModelForCausalLM.from_pretrained(
            utils.MODEL_ID,
            revision=utils.REVISION,
            dtype=t.float32,
            attn_implementation="eager",
        )
        .cpu()
        .eval()
    )
    gpt2.requires_grad_(False)
    t.set_num_threads(4)
    train_rows = utils.prompt_rows("train")
    dev_rows = utils.prompt_rows("development")
    train_interventions = utils.interchange_pairs(train_rows)
    dev_interventions = utils.interchange_pairs(dev_rows)
    name_ids = utils.name_token_ids(tokenizer, train_rows)
    train_cache = capture_native(gpt2, tokenizer, train_rows)
    dev_cache = capture_native(gpt2, tokenizer, dev_rows)

    for rows, interventions in [(train_rows, train_interventions), (dev_rows, dev_interventions)]:
        names = t.tensor(
            [[name_ids[rows[p["base"]]["a"]], name_ids[rows[p["base"]]["b"]]] for p in interventions]
        )
        source_roles = t.tensor([rows[p["source"]]["role"] for p in interventions])
        expected = t.tensor([name_ids[p["target"]] for p in interventions])
        t.testing.assert_close(role_interchange_targets(names, source_roles), expected)
    print(
        "All 480 training/development counterfactuals checked; final model evaluation remains closed."
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 7 — Resume the native transformer with gradients

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-25 minutes on this exercise.
> ```

Recomputing the layers before an intervention cannot help optimize its subspace:
those layers are frozen, and the intervention occurs after them. We can cache
their output and run the remaining native blocks. The cache contains the
**complete base sequence** at each boundary and the exact native attention mask.
Copying a donor's whole sequence would erase the base computation we want to
preserve.

Implement `continue_native`. Select the requested recipient rows, clone their
cached hidden states, replace one vector per row, and run GPT-2 blocks from
`layer` onward. Finish with the final layer norm and vocabulary head. The
`subject` site is the repeated name; `end` is the last prompt token, where GPT-2
predicts the answer. Neither may point into padding.

Use `cache.hidden[layer]` for the block input and `cache.positions(mode)` for the
token positions. Select the same rows of `cache.causal_mask` and
`cache.tokens["position_ids"]` for the blocks' `attention_mask` and `position_ids`.
An index can occur twice with different replacements. Return logits of shape
`[len(indices), vocabulary size]` for the final token.

Do not wrap this function in `no_grad` or `inference_mode`. Only the cached
prefix and model weights are detached. Assignment into a cloned tensor should
keep an autograd path from the replacement to the final loss.

<details><summary>Hint - which blocks do you run?</summary>

`cache.hidden[layer]` was captured by a pre-hook on `model.transformer.h[layer]`: it is the *input* to block
`layer`, the residual stream after blocks `0 … layer-1`. So after replacing one vector, you still have to run
block `layer` itself, then every later block: `model.transformer.h[layer:]`. Starting at `h[layer + 1:]` would
skip a block. Each block needs the cached causal mask and position IDs for the selected rows.

</details>

<details><summary>Help - what must stay attached to the computation graph?</summary>

The base cache can be detached, because it is constant. `replacement` depends
on the learned basis, so it must stay attached. PyTorch records slice assignment
into the clone and propagates the tail's gradients back to the assigned values.
The model's frozen parameters can still participate in this differentiable
computation: `requires_grad=False` prevents their own gradients, not gradients
with respect to their inputs.

</details>

<details><summary>Expected output</summary>

Both continuation paths agree on logits and gradients at all three tiny-model boundaries and both token positions. You should see `Native continuation logits and gradient tests
passed!`. The next cell additionally checks the pretrained model.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def continue_native(model, cache, layer, indices, replacement, mode="subject"):
#     "Run the frozen native tail while differentiating the replaced activation."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def continue_native(model, cache, layer, indices, replacement, mode="subject"):
    """Resume native blocks after changing one residual vector in each base.

    Slice assignment into a clone is differentiable with respect to replacement.
    All other token positions retain their cached recipient activations.
    """
    require_frozen(model)
    hidden = cache.hidden[layer][indices].clone()
    if replacement.shape != (len(indices), hidden.shape[-1]):
        raise ValueError("Supply one replacement vector per selected recipient.")
    hidden[t.arange(len(indices)), cache.positions(mode)[indices]] = replacement
    for block in model.transformer.h[layer:]:
        hidden = block(
            hidden,
            None,
            cache.causal_mask[indices],
            None,
            encoder_attention_mask=None,
            use_cache=False,
            position_ids=cache.tokens["position_ids"][indices],
        )
    return model.lm_head(model.transformer.ln_f(hidden)[:, -1])
# END SOLUTION


# HIDE
if MAIN:
    tests.test_continue_native(continue_native)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Check the path on the pretrained model too

A cache is useful only if it reproduces the native computation. The next cell
compares your continuation with a full-forward intervention hook at all six
sites. It also compares actual gradients on GPT-2. Small FP32 matrix-multiply
differences are recorded; they must not grow into changed token distributions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    native_path_checks = []
    check_indices = t.tensor([0, 1, 24, 25])
    for layer in (3, 6, 9):
        for mode in ("subject", "end"):
            activation = dev_cache.activations(layer, mode)[check_indices]
            for label, replacement in [("No-op", activation), ("Whole donor", activation.flip(0))]:
                with t.no_grad():
                    own_logits = continue_native(
                        gpt2, dev_cache, layer, check_indices, replacement, mode
                    )
                    oracle_logits = full_forward_intervention(
                        gpt2, dev_cache, layer, check_indices, replacement, mode
                    )
                logit_error = float((own_logits - oracle_logits).abs().max())
                probability_error = float(
                    (own_logits.softmax(-1) - oracle_logits.softmax(-1)).abs().max()
                )
                assert logit_error < 3e-4 and probability_error < 1e-5
                native_path_checks.append(
                    dict(
                        layer=layer,
                        position=mode,
                        intervention=label,
                        max_logit_error=logit_error,
                        max_probability_error=probability_error,
                    )
                )
    replacement = dev_cache.activations(9, "end")[check_indices].flip(0).clone().requires_grad_()
    check_targets = t.tensor([name_ids[dev_rows[i]["answer"]] for i in check_indices])
    own_logits = continue_native(gpt2, dev_cache, 9, check_indices, replacement, "end")
    oracle_logits = full_forward_intervention(gpt2, dev_cache, 9, check_indices, replacement, "end")
    own_gradient = t.autograd.grad(intervention_loss(own_logits, check_targets), replacement)[0]
    oracle_gradient = t.autograd.grad(
        t.nn.functional.cross_entropy(oracle_logits, check_targets), replacement
    )[0]
    t.testing.assert_close(own_gradient, oracle_gradient, atol=1e-5, rtol=1e-4)
    assert own_gradient.norm() > 0
    print("All 12 pretrained path comparisons and the native gradient check passed.")
    print("Largest FP32 logit difference:", max(row["max_logit_error"] for row in native_path_checks))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

Copy the source role into the base names, and check the native continuation against full-forward logits and gradients.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The immediate test uses a small, explicitly random GPT-2 to check native-library
semantics quickly. It is not evidence of a learned role. The pretrained experiment
also needs native hook parity, unchanged model weights, and meaningful held-out
interventions. A gradient test by itself establishes none of those behaviors.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Compare predictive and causal objectives
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
An observational role probe uses examples `(activation, R)` and asks whether R
can be predicted. DAS uses `(base, source, counterfactual answer)` and asks
whether copying a subspace implements the requested change. The labels describe
related variables, but the learning problems are different.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 8 — Fit an observational baseline

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Fit a centered ridge regression from activations to `2 * R - 1`. Normalize its
coefficient vector to get a rank-one intervention basis. Return the unnormalized
coefficient and means too, so we can evaluate ordinary prediction accuracy.
Use the training data only.

With centered activations X, target y and n examples, the coefficient is

$$w = X^\top (XX^\top + n\lambda I)^{-1}(y - \bar y).$$

The dual form solves an n × n system instead of a 768 × 768 system. It is the
same ridge objective, not a causal constraint. A direction can be an excellent
classifier and still be an ineffective intervention.

<details><summary>Help — how do you predict on new activations?</summary>

Subtract the *training* activation mean, multiply by the unnormalized coefficient,
and add the training target mean. Threshold at zero for R. Do not refit a mean
or coefficient on the evaluation split. For an interchange, normalize the
coefficient and pass that basis to `subspace_interchange` instead.

</details>

<details><summary>Expected output</summary>

The sample-space solve agrees with an independent feature-space ridge solution, and shifting all activations leaves the coefficient unchanged. You should see `Observational probe
tests passed!`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_role_probe(activations: t.Tensor, roles: t.Tensor, ridge: float = 0.1) -> dict:
#     "Fit an observational role predictor and its normalized intervention direction."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_role_probe(activations: t.Tensor, roles: t.Tensor, ridge: float = 0.1) -> dict:
    """Observational ridge probe; its coefficient defines a rank-one edit.

    Fit only training activations to predict R in {-1, +1}. Solving in sample
    space avoids a width × width inverse. This is a predictive baseline, with
    no intervention loss. It need not identify a causally effective subspace.
    """
    if activations.ndim != 2 or roles.shape != (len(activations),) or ridge <= 0:
        raise ValueError("Use one binary role label per activation and positive ridge.")
    if not t.all((roles == 0) | (roles == 1)):
        raise ValueError("Role labels must be zero or one.")
    x_mean = activations.mean(0)
    target = roles.to(activations) * 2 - 1
    y_mean = target.mean()
    centered = activations - x_mean
    gram = centered @ centered.T
    dual = t.linalg.solve(
        gram
        + ridge
        * len(activations)
        * t.eye(len(activations), dtype=activations.dtype, device=activations.device),
        target - y_mean,
    )
    coefficient = centered.T @ dual
    if coefficient.norm() < 1e-8:
        raise ValueError("The fitted probe has no direction.")
    return dict(
        basis=(coefficient / coefficient.norm())[:, None],
        coefficient=coefficient,
        x_mean=x_mean,
        y_mean=y_mean,
    )
# END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_role_probe(fit_role_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 9 — Train a context-aware alignment

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-30 minutes on this exercise.
> ```

Adapt the exact model's optimizer to minibatches. Every intervention has a base
prompt whose *other token positions* must remain unchanged. The continuation
therefore needs both the intervention indices and replacement vectors:
`continue_model(pair_indices, replacement)`.

Use one trainable matrix with shape `[width, rank]`, initialize it with standard
deviation `1 / sqrt(width)`, and obtain an orthonormal basis with reduced QR on
every step. Shuffle the full set of intervention pairs each epoch, including the
last smaller batch. Optimize full-vocabulary cross entropy. Return a dictionary
with `basis` (the detached basis after the final update) and `history` (one
dictionary per update with the minibatch's pre-update cross entropy under
`loss`). Keep final data out of checkpoint selection.

<details><summary>Help — what belongs in the optimizer?</summary>

Only the raw alignment matrix. Cached base/source activations are constants and
GPT-2's parameters have `requires_grad=False`. The sequence is QR → subspace
interchange → frozen native continuation → cross entropy → backward → Adam.
Zero the alignment gradient before each backward pass. Check that the gradient
exists and is finite; a detached replacement can otherwise look like a training
loop while learning nothing.

A loss recorded on a changing minibatch is noisy. It is not a held-out curve.
Keep that distinction in your plot labels and evaluate all development pairs
separately after training.

</details>

<details><summary>Expected output</summary>

The first epoch visits all 64 test pairs once, including a final four-example minibatch. The fitted subspace exceeds 97% changed-role accuracy on fresh exact-model nuisances, with
the readout unchanged. You should see `Minibatch alignment tests passed!`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_minibatch_alignment(
#     base: t.Tensor,
#     source: t.Tensor,
#     targets: t.Tensor,
#     continue_model: Callable[[t.Tensor, t.Tensor], t.Tensor],
#     *,
#     rank: int,
#     steps: int = 120,
#     batch_size: int = 16,
#     learning_rate: float = 0.01,
#     seed: int = 0,
# ) -> dict:
#     "Learn an orthogonal intervention with the correct context for every recipient."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_minibatch_alignment(
    base: t.Tensor,
    source: t.Tensor,
    targets: t.Tensor,
    continue_model: Callable[[t.Tensor, t.Tensor], t.Tensor],
    *,
    rank: int,
    steps: int = 120,
    batch_size: int = 16,
    learning_rate: float = 0.01,
    seed: int = 0,
) -> dict:
    """DAS with recipient-context-aware minibatches and a thin QR basis.

    continue_model(pair_indices, replacements) resumes the frozen recipient
    computation. The only optimizer parameter is raw, a width × rank matrix.
    All pairs are visited once per shuffled epoch. Save the final iterate;
    training losses below are minibatch losses, not held-out measurements.
    """
    if base.ndim != 2 or source.shape != base.shape or targets.shape != (len(base),):
        raise ValueError("Use paired activation matrices and one target per pair.")
    if not 1 <= rank <= base.shape[1] or min(steps, batch_size) < 1 or learning_rate <= 0:
        raise ValueError("Rank, training steps, batch size and learning rate must be positive.")
    base, source = base.detach(), source.detach()
    generator = t.Generator(device=base.device).manual_seed(seed)
    raw = t.nn.Parameter(
        t.randn(base.shape[1], rank, dtype=base.dtype, device=base.device, generator=generator)
        / base.shape[1] ** 0.5
    )
    optimizer = t.optim.Adam([raw], lr=learning_rate)
    history, order, offset = [], t.empty(0, dtype=t.long), 0
    for step in range(steps):
        if offset >= len(order):
            order = t.randperm(len(base), generator=generator, device=base.device)
            offset = 0
        indices = order[offset : offset + batch_size]
        offset += batch_size
        basis = orthonormal_columns(raw)
        replacement = subspace_interchange(base[indices], source[indices], basis)
        logits = continue_model(indices, replacement)
        loss = intervention_loss(logits, targets[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not t.isfinite(loss) or raw.grad is None or not t.isfinite(raw.grad).all():
            raise ValueError("A finite intervention gradient must reach the alignment.")
        history.append(
            dict(
                step=step,
                loss=float(loss.detach()),
                gradient_norm=float(raw.grad.norm()),
                batch_size=len(indices),
                iia=float((logits.detach().argmax(-1) == targets[indices]).float().mean()),
            )
        )
        optimizer.step()
    return dict(basis=orthonormal_columns(raw).detach().clone(), history=history)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_minibatch_alignment(fit_minibatch_alignment)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Evaluate the interventions you actually asked for

The following short loop batches native forwards. It uses your interchange and
continuation functions. A whole-position donor is also evaluated: it can change
more information than the requested role. Always compare against the
counterfactual answer derived from the *base* names.

For each condition we retain all full-vocabulary logits. `native_metrics` reports
unconditional IIA first, then a separate diagnostic subset where the base and
explicit counterfactual prompts are both natively correct. The latter answers a
useful question about alignment failures, but it must not silently replace the
full denominator. Identity pairs and changed-role pairs are also separate.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    native_metrics = utils.native_metrics


def evaluate_native_pairs(cache, interventions, layer, mode, basis=None, whole_donor=False):
    activation = cache.activations(layer, mode)
    all_logits = []
    with t.no_grad():
        for start in range(0, len(interventions), 24):
            batch = interventions[start : start + 24]
            base = t.tensor([p["base"] for p in batch])
            source = t.tensor([p["source"] for p in batch])
            replacement = (
                activation[source]
                if whole_donor
                else subspace_interchange(activation[base], activation[source], basis)
            )
            all_logits.append(continue_native(gpt2, cache, layer, base, replacement, mode))
    return t.cat(all_logits)
if MAIN:
    train_base_indices = t.tensor([p["base"] for p in train_interventions])
    train_source_indices = t.tensor([p["source"] for p in train_interventions])
    train_names = t.tensor(
        [
            [name_ids[train_rows[p["base"]]["a"]], name_ids[train_rows[p["base"]]["b"]]]
            for p in train_interventions
        ]
    )
    train_roles = t.tensor([train_rows[p["source"]]["role"] for p in train_interventions])
    train_targets = role_interchange_targets(train_names, train_roles)


def train_native_alignment(layer, mode, rank, seed, steps, shuffled=False):
    activation = train_cache.activations(layer, mode)
    targets = train_targets
    if shuffled:
        permutation = t.randperm(len(targets), generator=t.Generator().manual_seed(400 + seed))
        targets = targets[permutation]

    def tail(pair_indices, replacement):
        return continue_native(
            gpt2, train_cache, layer, train_base_indices[pair_indices], replacement, mode
        )

    return fit_minibatch_alignment(
        activation[train_base_indices],
        activation[train_source_indices],
        targets,
        tail,
        rank=rank,
        seed=seed,
        steps=steps,
        batch_size=16,
        learning_rate=0.01,
    )
if MAIN:
    native_weights_before = weight_digest(gpt2)
    dev_base_indices = t.tensor([p["base"] for p in dev_interventions])
    dev_noop = native_metrics(
        dev_cache.logits[dev_base_indices], dev_interventions, dev_rows, name_ids, dev_cache.logits
    )
    print(f"Native development prompt accuracy: {dev_noop['native_prompt_accuracy']:.1%}")
    print(
        f"No intervention, changed role: {dev_noop['cross_changed']['iia']:.1%} of {dev_noop['cross_changed']['n']} pairs"
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Find where the intervention works

At the repeated subject, the model can compare its current name to earlier names. At the final token, later
blocks have information about the answer. A role can be easy to *read* before it is easy to *change*, or easy to
change at one site after its effects have already propagated away from another site.

**Make a prediction first:** which layer and position will hold the role? Of the six sites (block inputs 3, 6 and
9, at the repeated name or at the final token), where will a rank-one DAS swap change the answer most often? And
where will the ridge probe read the role best?

We compare six sites, using one dimension, seed 0 and 120 updates. The next cell
trains all six candidates on the same training pairs. This is development
selection: it does not touch the final set. Retain every candidate, including
sites at which nothing useful happens.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    site_results = []
    site_fits = {}
    site_logits = {}
    for layer in (3, 6, 9):
        for mode in ("subject", "end"):
            activation = train_cache.activations(layer, mode)
            roles = t.tensor([row["role"] for row in train_rows])
            probe = fit_role_probe(activation, roles)
            predicted_role = (
                (dev_cache.activations(layer, mode) - probe["x_mean"]) @ probe["coefficient"]
                + probe["y_mean"]
            ) > 0
            probe_accuracy = float(
                predicted_role.eq(t.tensor([r["role"] for r in dev_rows])).float().mean()
            )
            fit = train_native_alignment(layer, mode, rank=1, seed=0, steps=120)
            site_fits[layer, mode] = fit
            for method, basis, whole in [
                ("Probe", probe["basis"], False),
                ("DAS", fit["basis"], False),
                ("Whole donor", None, True),
            ]:
                logits = evaluate_native_pairs(dev_cache, dev_interventions, layer, mode, basis, whole)
                site_logits[layer, mode, method] = logits
                metrics = native_metrics(
                    logits, dev_interventions, dev_rows, name_ids, dev_cache.logits
                )
                site_results.append(
                    dict(
                        layer=layer,
                        position=mode,
                        method=method,
                        metrics=metrics,
                        probe_accuracy=probe_accuracy,
                    )
                )
            print(f"Finished block {layer} input / {mode}.")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    sites = [(layer, mode) for layer in (3, 6, 9) for mode in ("subject", "end")]
    lookup = {(r["layer"], r["position"], r["method"]): r for r in site_results}
    matrix = np.array(
        [
            [lookup[layer, mode, "Probe"]["probe_accuracy"] for layer, mode in sites],
            *[
                [
                    lookup[layer, mode, method]["metrics"]["cross_changed"]["iia"]
                    for layer, mode in sites
                ]
                for method in ("Probe", "DAS", "Whole donor")
            ],
            [dev_noop["cross_changed"]["iia"]] * len(sites),
        ]
    )
    fig, ax = plt.subplots(figsize=(10, 4.3), constrained_layout=True)
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                f"{matrix[row, col]:.0%}",
                ha="center",
                va="center",
                color="white" if matrix[row, col] > 0.55 else "#182c3a",
            )
    ax.set_xticks(range(len(sites)), [f"Block {layer}" + chr(10) + mode for layer, mode in sites])
    ax.set_yticks(
        range(5),
        [
            "Probe predicts R",
            "Probe interchange",
            "DAS interchange",
            "Whole-position donor",
            "No intervention",
        ],
    )
    ax.grid(False)
    ax.set_title(
        "Reading a role and changing a role are different tests"
        + chr(10)
        + "Development: 48 prompts for prediction; 48 changed cross-name pairs for interventions"
    )
    fig.colorbar(
        im,
        ax=ax,
        label="Accuracy",
        shrink=0.85,
    )
    plt.show()

    ranked_sites = sorted(
        [r for r in site_results if r["method"] == "DAS"],
        key=lambda r: (
            -r["metrics"]["cross_changed"]["iia"],
            -r["metrics"]["cross_changed_target_probability"],
            r["layer"],
            r["position"] != "subject",
        ),
    )
    SELECTED_LAYER, SELECTED_POSITION = ranked_sites[0]["layer"], ranked_sites[0]["position"]
    for row_label, row in zip(["Probe reads R", "Probe swap", "DAS swap", "Whole donor", "No intervention"], matrix):
        print(f"{row_label:>16}: " + "  ".join(f"{v:4.0%}" for v in row))
    print("Selected on development:", SELECTED_LAYER, SELECTED_POSITION)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_native_site_comparison.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this plot?</summary>

The repeated-subject probes can predict R perfectly on these development
prompts. Their normalized coefficient directions still perform few or no
correct cross-name role changes. Classification constrains a readout of the
activation; it does not constrain the downstream model's response to replacing
that direction.

The six-site screen favors the final token before block 9. The subject at block
6 also has a substantial role-changing effect, while the early final-token
sites are weak. This is a result on this prompt distribution and objective,
not a statement that every representation of the role lives at one location.

</details>

## Try It Yourself — change one site before changing the story

Set `PLAY_LAYER` and `PLAY_POSITION`, rerun this small training experiment, and
compare it to the whole-donor and no-intervention controls. Keep the data and
rank fixed. Which result would persuade you that a site is useful for reading
the role, changing it, or both? This play uses development data only and does
not change the frozen final-evaluation recipe.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    PLAY_LAYER, PLAY_POSITION = 6, "subject"
    play_fit = train_native_alignment(PLAY_LAYER, PLAY_POSITION, rank=1, seed=3, steps=120)
    play_logits = evaluate_native_pairs(
        dev_cache, dev_interventions, PLAY_LAYER, PLAY_POSITION, play_fit["basis"]
    )
    play_metric = native_metrics(play_logits, dev_interventions, dev_rows, name_ids, dev_cache.logits)
    whole_metric = lookup[PLAY_LAYER, PLAY_POSITION, "Whole donor"]["metrics"]
    fig, ax = plt.subplots(figsize=(6.5, 3.5), constrained_layout=True)
    ax.bar(
        ["No intervention", "Whole donor", "Your site / seed 3"],
        [
            dev_noop["cross_changed"]["iia"],
            whole_metric["cross_changed"]["iia"],
            play_metric["cross_changed"]["iia"],
        ],
        color=["#8a9eb2", "#487d9b", "#bf4c28"],
    )
    ax.set(
        ylim=(0, 1),
        ylabel="Development changed cross-name IIA",
        title=f"Block {PLAY_LAYER} input / {PLAY_POSITION}: a new training seed",
    )
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_native_site_play.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How many dimensions should we copy?

At the selected site, compare ranks 1, 2, 4 and 8 with 240 updates and seed 0.
Rank changes both the intervention's capacity and how much of the base
representation can be overwritten. A larger rank is not automatically a more
specific explanation.

Choose using unconditional cross-name, changed-role IIA. Break ties with target
probability on that same subgroup, then smaller rank. This rule is fixed before
final-model execution. It is a small development search, not a claim that the
best possible hyperparameters have been found.

**Make a prediction first:** will one dimension be enough to carry a binary variable like "which name repeats"?
Sketch the curve of changed cross-name IIA against rank (1, 2, 4, 8) before you run it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    rank_fits, rank_results, rank_logits = {}, [], {}
    for rank in (1, 2, 4, 8):
        fit = train_native_alignment(SELECTED_LAYER, SELECTED_POSITION, rank=rank, seed=0, steps=240)
        logits = evaluate_native_pairs(
            dev_cache, dev_interventions, SELECTED_LAYER, SELECTED_POSITION, fit["basis"]
        )
        metrics = native_metrics(logits, dev_interventions, dev_rows, name_ids, dev_cache.logits)
        rank_fits[rank], rank_logits[rank] = fit, logits
        rank_results.append(dict(rank=rank, metrics=metrics))
    SELECTED_RANK = sorted(
        rank_results,
        key=lambda r: (
            -r["metrics"]["cross_changed"]["iia"],
            -r["metrics"]["cross_changed_target_probability"],
            r["rank"],
        ),
    )[0]["rank"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for ax, field, label in [
        (axes[0], "iia", "Changed cross-name IIA"),
        (axes[1], "probability", "Counterfactual answer probability"),
    ]:
        values = [
            r["metrics"]["cross_changed"]["iia"]
            if field == "iia"
            else r["metrics"]["cross_changed_target_probability"]
            for r in rank_results
        ]
        baseline = (
            dev_noop["cross_changed"]["iia"]
            if field == "iia"
            else dev_noop["cross_changed_target_probability"]
        )
        ax.plot([r["rank"] for r in rank_results], values, "o-", color="#bf4c28", label="DAS / seed 0")
        ax.axhline(baseline, color="#8a9eb2", linestyle="--", label="No intervention")
        ax.set(xlabel="Subspace rank", ylabel=label, xticks=[1, 2, 4, 8], ylim=(0, 1))
        ax.legend()
    fig.suptitle("Choose the rank using development data")
    plt.show()
    for r in rank_results:
        m = r["metrics"]
        print(f"rank {r['rank']}: changed cross-name IIA {m['cross_changed']['iia']:.1%} "
              f"({round(m['cross_changed']['iia'] * m['cross_changed']['n'])}/{m['cross_changed']['n']}), "
              f"answer probability {m['cross_changed_target_probability']:.2f}")
    print("Frozen choice:", SELECTED_LAYER, SELECTED_POSITION, SELECTED_RANK)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_native_rank_selection.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this plot?</summary>

One dimension already swaps the role in 28 of the 48 development pairs (58%), so a single direction carries much
of the decision. The curve then rises with diminishing returns: 33 at rank 2, 37 at rank 4 and 38 at rank 8, while
the probability of the counterfactual answer keeps climbing (0.21 to 0.39). The selection rule picks rank 8. A
larger rank can always copy more of the source, so a rising curve alone doesn't tell you the role *needs* 8
dimensions; compare with the whole-position donor in 6️⃣, and with Boundless DAS in the Bonus.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

Select site and rank on development prompts using the intervention objective, then freeze that recipe before final evaluation.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 6️⃣ Test the frozen hypothesis
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The development search selects block 9 input, final token, rank 8. We now freeze that recipe (240 updates,
minibatch 16, learning rate 0.01) and run it once on the 96 final prompts, with new templates and new name
pairings; half the final bases contain a name that never appears in alignment training. We keep all three seeds
and put every control on the same axes:

- **no intervention**, which only gets the counterfactual answer when GPT-2 was already going to say it;
- the **role probe**: the ridge probe's direction, fit on training activations at the same site;
- the **mean direction**: mean activation with R = 1 minus mean with R = 0, the same construction as a refusal
  direction in [9.1];
- **three shuffled-target fits**: the same training, with the counterfactual answers permuted;
- **32 random rank-8 subspaces**;
- the **whole-position donor**: replace the entire 768-dimensional vector at that position with the source's;
- the **explicit counterfactual prompt**, where we rewrite the base sentence so the source's role repeats
  and let GPT-2 answer it without a patch.

We score each method against the name you computed in Exercise 6. Suppose the rewrite repeats Mary and
GPT-2 answers Mary. A patch that answers John earns a point even though it disagrees with GPT-2 on the rewrite.
A patch can therefore score higher than the rewrite.

Every native GPT-2 error stays in the score. If you change the search or the data as an exploration, treat the
final set as used: don't keep consulting it to choose another method and still call it held out.

**Make a prediction first:** the role probe reads R from these activations (you saw how well in the site screen).
Will swapping along the probe's direction swap the role? Will the mean direction do better or worse than the
probe?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    assert (SELECTED_LAYER, SELECTED_POSITION, SELECTED_RANK) == (
        utils.FINAL_LAYER,
        utils.FINAL_POSITION,
        utils.FINAL_RANK,
    ), "The development search chose a different recipe from the one the prose describes."
    final_fits, final_bases = {}, {}
    for seed in utils.FINAL_SEEDS:
        for shuffled in (False, True):
            name = ("Shuffled" if shuffled else "DAS") + f"/seed{seed}"
            fit = train_native_alignment(
                SELECTED_LAYER, SELECTED_POSITION, SELECTED_RANK, seed, utils.FINAL_STEPS, shuffled
            )
            final_fits[name] = fit
            final_bases[name] = fit["basis"]

    selected_activation = train_cache.activations(SELECTED_LAYER, SELECTED_POSITION)
    roles = t.tensor([row["role"] for row in train_rows])
    final_probe = fit_role_probe(selected_activation, roles)
    mean_direction = selected_activation[roles == 1].mean(0) - selected_activation[roles == 0].mean(0)
    final_bases["Role probe"] = final_probe["basis"]
    final_bases["Mean direction"] = (mean_direction / mean_direction.norm())[:, None]
    final_bases["No intervention"] = t.empty(768, 0)
    for seed in utils.RANDOM_SEEDS:
        final_bases[f"Random/seed{seed}"] = orthonormal_columns(
            t.randn(768, SELECTED_RANK, generator=t.Generator().manual_seed(seed))
        )

    final_rows = utils.prompt_rows("final")
    final_interventions = utils.interchange_pairs(final_rows)
    final_cache = capture_native(gpt2, tokenizer, final_rows, layers=(6, SELECTED_LAYER))
    final_logits, final_metrics = {}, {}
    for name, basis in final_bases.items():
        logits = evaluate_native_pairs(final_cache, final_interventions, SELECTED_LAYER, SELECTED_POSITION, basis)
        final_logits[name] = logits
        final_metrics[name] = native_metrics(logits, final_interventions, final_rows, name_ids, final_cache.logits)
    assert weight_digest(gpt2) == native_weights_before
    assert all(parameter.grad is None for parameter in gpt2.parameters())

    def final_count(name, subgroup="cross_changed"):
        metric = final_metrics[name][subgroup]
        return round(metric["iia"] * metric["n"]), metric["n"]

    for name in ["No intervention", "Role probe", "Mean direction", "DAS/seed0", "DAS/seed1", "DAS/seed2"]:
        k, n = final_count(name)
        print(f"{name:>16}: {k}/{n} changed cross-name pairs swapped")
    shuffled_counts = [final_count(f"Shuffled/seed{s}")[0] for s in utils.FINAL_SEEDS]
    random_counts = [final_count(f"Random/seed{s}")[0] for s in utils.RANDOM_SEEDS]
    print(f"Shuffled targets: {shuffled_counts}/96; random rank-8 subspaces: {min(random_counts)}-{max(random_counts)}/96")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret these numbers?</summary>

The role probe's direction swaps the role in **9 of 96** pairs, slightly *fewer* than doing nothing at all
(10 of 96; GPT-2 sometimes already says the counterfactual name). In the site screen the same kind of probe read R
with 100% accuracy at the repeated name and 79% at this site. Yet at every site, swapping along the probe gave the
requested answer on at most 1 of 48 changed cross-name pairs (2%). A probe learns to *separate* the classes in
the activations it was fit on. Its objective never asks whether moving along it changes what the model does next.

The mean direction (the difference of class means, the same construction as a refusal direction in [9.1]) does
much better: **54 of 96**. DAS, trained on the intervention itself, does better still: **71, 73 and 72** over three
seeds. The 32 random rank-8 subspaces get 9 to 11, and the shuffled-target fits get 22, 28 and 27: training on the
wrong answers still learns a subspace that moves the role sometimes, so it is not an inert control.

</details>

## The signature result: a learned subspace against the whole vector

DAS swaps only 8 of 768 dimensions. The bluntest alternative is to copy the source's *entire* residual vector at
that position: every dimension, including whatever else the source carries (its names, for a start).

**Make a prediction first:** will a learned 8-dimensional subspace beat replacing the whole vector? Write down
the whole-donor score you expect out of 96, next to DAS's.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    full = evaluate_native_pairs(final_cache, final_interventions, SELECTED_LAYER, SELECTED_POSITION, whole_donor=True)
    final_logits["Whole donor"] = full
    final_metrics["Whole donor"] = native_metrics(full, final_interventions, final_rows, name_ids, final_cache.logits)
    cf_indices = t.tensor([p["counterfactual"] for p in final_interventions])
    final_logits["Explicit counterfactual"] = final_cache.logits[cf_indices]
    final_metrics["Explicit counterfactual"] = native_metrics(
        final_cache.logits[cf_indices], final_interventions, final_rows, name_ids, final_cache.logits
    )
    for name in ["Whole donor", "Explicit counterfactual"]:
        k, n = final_count(name)
        print(f"{name:>23}: {k}/{n}")

    groups = [
        ("No intervention", ["No intervention"], "#8a9eb2"),
        ("Role probe", ["Role probe"], "#487d9b"),
        ("Mean direction\n(as in 9.1)", ["Mean direction"], "#487d9b"),
        ("Random rank-8\n(32 subspaces)", [f"Random/seed{s}" for s in utils.RANDOM_SEEDS], "#8a9eb2"),
        ("Shuffled targets\n(3 seeds)", [f"Shuffled/seed{s}" for s in utils.FINAL_SEEDS], "#8a9eb2"),
        ("DAS, rank 8\n(3 seeds)", [f"DAS/seed{s}" for s in utils.FINAL_SEEDS], "#bf4c28"),
        ("Whole-position\ndonor", ["Whole donor"], "#487d9b"),
    ]
    fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    hits, total = final_count("Explicit counterfactual")
    ax.axhline(hits / total, color="#182c3a", linestyle="--", linewidth=1.2,
               label=f"GPT-2 on the rewritten prompt ({hits}/{total})")
    ax.grid(False, axis="x")
    ax.legend(loc="upper left", fontsize=9, frameon=True, framealpha=1)
    for x, (label, names, color) in enumerate(groups):
        values = np.array([final_metrics[name]["cross_changed"]["iia"] for name in names])
        if len(values) > 3:
            ax.fill_between([x - 0.3, x + 0.3], values.min(), values.max(), color=color, alpha=0.3, linewidth=0)
        jitter = np.linspace(-0.12, 0.12, len(values)) if len(values) > 1 else np.zeros(1)
        ax.scatter(x + jitter, values, color=color, s=36 if len(values) <= 3 else 12, zorder=3)
        counts = [round(v * 96) for v in values]
        text = f"{min(counts)}-{max(counts)}" if len(values) > 3 else ", ".join(map(str, counts))
        ax.text(x, values.max() + 0.07, text, ha="center", fontsize=9, backgroundcolor="white")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=9)
    ax.set(
        ylim=(-0.03, 1.05),
        ylabel="Changed cross-name IIA (96 final pairs)",
        title="Swapping a learned 8-dimensional subspace transfers the name role to new templates and names",
    )
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_native_final_controls.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this plot?</summary>

Read each column as one complete method: every dot is a training seed or random subspace, never a hand-picked
prompt. The learned 8-dimensional subspace swaps the role in **71, 73 and 72** of the 96 held-out pairs, on three
templates and with names it never saw. Every cheaper control sits far below it: no intervention 10, the probe 9,
random subspaces 9 to 11, shuffled targets 22 to 28, and the mean direction 54.

The whole-position donor gets **72**, matching the mean of the three DAS runs. On these pairs, copying eight
dimensions suffices to match the aggregate score of copying all 768. The dashed line shows how often GPT-2
answers the rewritten prompt correctly (**76 of 96**). Those totals alone can't tell you whether the methods
succeeded on the same pairs.

Try checking this after the next cell defines `changed_cross` and `final_targets`. Take
`patch = final_logits["DAS/seed0"].argmax(-1)` and `rewrite = final_logits["Explicit counterfactual"].argmax(-1)`.
On the `changed_cross` rows, compare `patch == final_targets` (task success) with `patch == rewrite`
(agreement with GPT-2). Which rows count as a success on only one of those tests?

None of this shows the 8 dimensions are unique or minimal (the Bonus asks how small they can get), or that copying
them preserves everything else about the base prompt.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Inspect where the held-out result transfers

Break down the already frozen final results by template and by whether the
**base names** appeared in alignment training. This is a descriptive diagnosis;
we do not use it to refit or select another model. The 96 cross-name, changed-role
pairs share names and templates, so do not treat them as 96 independent draws
from all possible language. The orange error bars span the three seeds; they
are not statistical confidence intervals.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    changed_cross = t.tensor(
        [pair["cross_name"] and pair["changed_role"] for pair in final_interventions]
    )
    final_targets = t.tensor([name_ids[pair["target"]] for pair in final_interventions])
    base_template = t.tensor([final_rows[pair["base"]]["template"] for pair in final_interventions])
    base_seen = t.tensor(
        [final_rows[pair["base"]]["names_seen_in_training"] for pair in final_interventions]
    )
    subgroups = [
        ("Museum", changed_cross & (base_template == 0)),
        ("Restaurant", changed_cross & (base_template == 1)),
        ("Beach", changed_cross & (base_template == 2)),
        ("Base names seen", changed_cross & base_seen),
        ("Base has new name", changed_cross & ~base_seen),
    ]
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    for offset, method, color in [
        (-0.2, "No intervention", "#8a9eb2"),
        (0, "Whole donor", "#487d9b"),
        (0.2, "DAS", "#bf4c28"),
    ]:
        names = [f"DAS/seed{seed}" for seed in (0, 1, 2)] if method == "DAS" else [method]
        values = np.array(
            [
                [interchange_accuracy(final_logits[name], final_targets, mask) for _, mask in subgroups]
                for name in names
            ]
        )
        average = values.mean(0)
        print(f"{method:>16}: " + ", ".join(
            f"{label} {lo:.0%}-{hi:.0%}" if lo != hi else f"{label} {lo:.0%}"
            for (label, _), lo, hi in zip(subgroups, values.min(0), values.max(0))))
        errors = np.stack([average - values.min(0), values.max(0) - average])
        ax.errorbar(
            np.arange(len(subgroups)) + offset,
            average,
            yerr=errors,
            fmt="o",
            capsize=4,
            color=color,
            label=method,
        )
    ax.set_xticks(
        range(len(subgroups)), [label + chr(10) + f"n={int(mask.sum())}" for label, mask in subgroups]
    )
    ax.set(
        ylim=(-0.04, 1.05),
        ylabel="Final changed cross-name IIA",
        title="New templates and base names: inspect both successes and failures",
    )
    ax.legend()
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_native_generalization.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this plot?</summary>

DAS and the whole donor track each other closely in every subgroup, so the differences are about the task,
not the method. Two templates transfer well (Museum 78% for both; Beach 88% for the donor and 88–91% for DAS); the
Restaurant template is harder (56–59% for DAS, 59% for the donor). It is also the template where no intervention
already gets 31%, because GPT-2 often answers that prompt with the counterfactual name anyway.

Bases with a name never used in training are swapped slightly less often (69–71% for DAS against 79–81% for bases
with familiar names), so the subspace generalises to new names, with some loss. The error bars span the three seeds;
the pairs share names and templates, so these are not confidence intervals.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try It Yourself — change the donor's role

Choose a base row and a source row, then rerun the native intervention. Keep
track of the first two names and the repeated-name role in each prompt. The
requested answer must come from the base's names. Compare a learned subspace,
whole-position replacement and a random subspace of the same rank.

Try both a source with the same role and a source with the opposite role.
Change the donor's names too. A successful example is useful for understanding
the operation, but it does not replace the complete final evaluation above.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    PLAY_BASE_INDEX, PLAY_SOURCE_INDEX = 1, 4
    play_base, play_source = dev_rows[PLAY_BASE_INDEX], dev_rows[PLAY_SOURCE_INDEX]
    play_pair = dict(base=PLAY_BASE_INDEX, source=PLAY_SOURCE_INDEX)
    play_target = (play_base["a"], play_base["b"])[1 - play_source["role"]]
    play_distributions = {}
    for method, basis, whole in [
        ("DAS / seed 0", final_bases["DAS/seed0"], False),
        ("Whole donor", None, True),
        ("Random / seed 700", final_bases["Random/seed700"], False),
        ("No intervention", final_bases["No intervention"], False),
    ]:
        play_distributions[method] = evaluate_native_pairs(
            dev_cache, [play_pair], SELECTED_LAYER, SELECTED_POSITION, basis, whole
        )[0].softmax(-1)
    play_names = list(
        dict.fromkeys([play_base["a"], play_base["b"], play_source["a"], play_source["b"]])
    )
    fig, ax = plt.subplots(figsize=(9, 3.7), constrained_layout=True)
    for method_index, (method, probabilities) in enumerate(play_distributions.items()):
        ax.bar(
            np.arange(len(play_names)) + (method_index - 1.5) * 0.18,
            [float(probabilities[name_ids[name]]) for name in play_names],
            width=0.18,
            label=method,
        )
    ax.set_xticks(range(len(play_names)), play_names)
    ax.set(
        ylabel="Actual next-token probability", title=f"Requested role transfer answer: {play_target}"
    )
    ax.legend(fontsize=8)
    plt.show()
    print("Base:", play_base["prompt"])
    print("Source:", play_source["prompt"])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_native_pair_play.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 6️⃣

- On 96 held-out pairs with new templates and new name pairings, swapping a learned 8-dimensional subspace at the
  final token before block 9 makes GPT-2 give the counterfactual answer in 71, 73 and 72 of them (three seeds).
- The probe that reads the role swaps it in 9, no better than doing nothing (10); random subspaces get 9 to 11,
  shuffled targets 22 to 28 and the mean direction 54.
- Replacing the whole residual vector gets 72, matching the mean across the three DAS seeds. On these pairs,
  copying 8 dimensions was enough to match the aggregate score of copying all 768.
- Transfer is weakest on the Restaurant template and for bases with new names.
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
You've written a causal model, swapped subspaces in an exact model and in GPT-2, and compared DAS with a probe,
the mean direction, random subspaces, shuffled targets and the whole vector. Now predict five results we haven't
shown you. Q1 changes the encoding in the exact model. Q2–Q4 each train one alignment and score it on the **same**
96 final pairs as Part 6. Q5 takes a closer look at the results you already computed. Keep your Part 5 choice frozen.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests
understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong
answer here isn't a failure. It's the most useful thing that can happen in this lesson, because it shows you which
part of your picture is off.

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

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A
one-word question gives full points or nothing. A ranking gives one point per pair of runs you put in the right
order, where `=` means "within 0.03 of each other". There are 16 points. Your score stays on your machine.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. A copy that overlaps the used feature &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 1 + 2 points

**From the lesson.** In the exact model, the unused copy of R sits in its own direction, orthogonal to the used
feature. Swapping along the copy's direction changed R in 0% of the changed-R pairs; swapping along the used
feature changed it in 100%.

**This question changes.** In Part 3 you rotated the swap direction while keeping the activations fixed. Here
we also change how we **encode** the copy in the base and source. Turn its direction 60° towards the used feature.
The readout weights stay fixed. We reuse the same variable pairs and nuisance draws (seed 202).

```diff
- heldout = organism_pairs(organism, repeats=64, seed=202)
+ copy_direction = math.cos(math.radians(60)) * rotation[:, 2] + math.sin(math.radians(60)) * rotation[:, 0]
+ held = utils.organism_pairs(organism, repeats=64, seed=202, copy_direction=copy_direction)
```

**Q1a.** Which directions score at least 95% changed-R IIA when you swap along them? Answer `used`, `copy`,
`both` or `neither`. The joint answer must also preserve the base's S.

**Q1b.** What is the changed-R IIA for a swap along the new copy direction?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.35 | 0.35 to 0.65 | 0.65 to 0.95 | 0.95 or more |

## Q2. One dimension instead of eight &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At block 9 input, final token, rank-8 DAS gave the requested answer on 71, 73 and 72 of 96
final pairs. In the development sweep rank 1 reached 28 of 48 pairs. The mean direction got 54 of 96 on the final set.

**This question changes.** Repeat the rank-1 recipe from the development sweep (seed 0, 240 updates) and score
it on the final pairs. As in Part 6, score the requested name even if GPT-2 already gave it before the patch.

```diff
- train_native_alignment(SELECTED_LAYER, SELECTED_POSITION, SELECTED_RANK, 0, 240)   # rank 8
+ train_native_alignment(SELECTED_LAYER, SELECTED_POSITION, 1, 0, 240)
```

**What is the final changed cross-name IIA?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.20 | 0.20 to 0.40 | 0.40 to 0.60 | 0.60 to 0.70 | 0.70 or more |

## Q3. An earlier layer &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In the development site screen (rank 1, 120 updates), the final token at block 6 input
reached 0% and at block 9 input 60%. Doing nothing scored 0 of 48 on development and 10 of 96 on the final set.

**This question changes.** You train the full final recipe (rank 8, 240 updates, seed 0) at the final token of
block 6's input instead of block 9's, and evaluate on the same 96 final pairs.

```diff
- train_native_alignment(9, "end", 8, 0, 240)
+ train_native_alignment(6, "end", 8, 0, 240)
```

**What is the final changed cross-name IIA?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.20 | 0.20 to 0.35 | 0.35 to 0.60 | 0.60 or more |

## Q4. A third of the training prompts &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** Trained on 72 prompts from three templates (288 interventions), rank-8 DAS averaged 75%
on the three new templates. Part 6 also showed how much the scores varied across templates.

**This question changes.** Train on the first 24 prompts only ("When … went to the store, … gave a book to").
Keep all four interventions per base, giving 96 training pairs. The 12 training names, both roles, rank 8,
240 updates and seed 0 stay fixed.

```diff
- train_native_alignment(9, "end", 8, 0, 240)
+ first_template = t.tensor([i for i, pair in enumerate(train_interventions) if pair["base"] < 24])
+ fit_on(9, 8, 0, first_template)    # same training loop on these pairs only
```

**What is the final changed cross-name IIA across the three new templates?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.35 | 0.35 to 0.65 | 0.65 to 0.80 | 0.80 to 0.95 | 0.95 or more |

## Q5. Where GPT-2 itself is wrong &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** On all 96 final pairs, DAS (three seeds) scored 71, 73 and 72, the whole-position donor
72, and the explicit counterfactual prompt 76.

**This question changes.** Without refitting, keep the 40 pairs where GPT-2 gets the base prompt or the explicit
counterfactual prompt wrong, or both. Score every method against the same high-level answer as before.

```diff
- final_metrics[name]["cross_changed"]["iia"]
+ final_metrics[name]["native_wrong_cross_changed"]["iia"]
```

Rank **D** (DAS, averaged over three seeds), **W** (the whole-position donor) and **E** (the explicit
counterfactual prompt) on those pairs. Write the lowest score first. Use `<` between methods and `=` for scores
within 0.03 of each other.

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run
it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1a": "",  # "used", "copy", "both" or "neither"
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
        "Q1a": Word("both", points=1, choices=("used", "copy", "both", "neither")),
        "Q1b": Interval("e", points=2),
        "Q2": Interval("d", points=3),
        "Q3": Interval("b", points=3),
        "Q4": Interval("c", points=4),
        "Q5": Ranking("E < D = W"),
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

**Answers.** Q1a **both**, Q1b **e**. Each swap gets **100%** on the 512 changed-R pairs (seed 202).

**The mental model.** Part 3 asked how far the swap moves the coordinate the readout uses. Call the used
direction $u$, the new copy direction $v$ and their overlap $a=u^\top v=\sin 60^\circ$. Take a base with
routing sign $+1$ and a source with sign $-1$. Their routing contributions are $u+v$ and $-(u+v)$.

The base starts at $1+a$ along $u$. Swapping along $u$ takes it straight to $-(1+a)$. Swapping along $v$
subtracts $2(1+a)v$, so the new coordinate along $u$ is $(1+a)(1-2a)$. That's negative too. Reverse the pair
and both signs reverse. Neither swap touches S.

If you chose **used** alone, notice that the new copy contributes to the readout through its overlap with $u$.
Part 3's 22.5° threshold was for fixed activations. Here the copy swap flips the sign when $a>1/2$.
</details>

<details>
<summary>Reveal Q2</summary>

**Answer.** **d**. Rank 1 gets **59 of 96** (0.6146) at seed 0. Rank 8 got 71 at the same seed.

**The mental model.** The development sweep went from 28 of 48 at rank 1 to 38 at rank 8. One direction
already worked on many pairs. The gap persists on the final set, though it's smaller here.

If you chose c, the development score of 0.583 was a good guide. It falls just across the 0.60 edge.
Two fewer successes would put this run in c too. We're scoring the same training recipe on two different
sets of prompts, so treat that small difference cautiously.
</details>

<details>
<summary>Reveal Q3</summary>

**Answer.** **b**. At the final token entering block 6, rank 8 gets **11 of 96** (0.1146) at seed 0.

**The mental model.** Look at the position as well as the block. The development screen gave 46% at the
repeated name entering block 6 and 0% at the final token there. Even with eight dimensions and twice the
updates, the final-token intervention gets just one more answer right in total than doing nothing. This
test leaves open what other interventions could read or change at that site.

If you chose a because the development score was zero, check the baseline on the new prompts. GPT-2 already
gives the requested name on 10 of 96 pairs. The totals alone don't tell us how many individual answers changed.
</details>

<details>
<summary>Reveal Q4</summary>

**Answer.** **c**. Training on the first template gives **71 of 96** (0.7396), exactly the count for the
full training set at seed 0.

**The mental model.** Part 5's rank sweep already got many answers right with one direction. Here even one
template includes both possible roles, both name orders and donors with different names. The model still sees
the contrasts we want it to learn.

If you chose a or b, you might have expected the template differences in Part 6 to make training on several
templates essential. We've tried only one choice of training template and one seed. Matching totals can also
hide different successes and failures across pairs.
</details>

<details>
<summary>Reveal Q5</summary>

**Answer.** E &lt; D = W.

On the 40 pairs with a native error, the explicit prompt scores **0.50** (20 of 40), DAS **0.583** (mean over
seeds 0, 1 and 2) and the whole donor **0.60** (24 of 40). The last two tie within 0.03.

**The mental model.** You could work out E from Part 6. The rewrite got 76 right overall. The 56 pairs we
set aside were correct on both prompts, leaving $76-56=20$ correct rewrites. On those 20 only the base
prompt was wrong. The other methods' totals don't tell us how often they succeeded on the retained pairs.

If you predicted E would score highest, remember what the dashed line measured. DAS trains toward the *high-level*
answer. A patch can give that answer even when GPT-2 misreads the rewrite. We selected this subset using
GPT-2's own errors, so keep the full 96-pair comparison beside it.
</details>

## The key runs

The cell below checks the key and plots the results. It trains three GPT-2 alignments, compares two swaps on
the exact model and reuses the subgroup scores from Part 6 for Q5. It took just over 2 minutes on our machine.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {
    "Q1b": [0.05, 0.35, 0.65, 0.95],
    "Q2": [0.20, 0.40, 0.60, 0.70],
    "Q3": [0.05, 0.20, 0.35, 0.60],
    "Q4": [0.35, 0.65, 0.80, 0.95],
}
q, extra_seeds = {}, {}

# Q1: the copy's direction rotated 60 degrees towards the used feature
copy_direction = math.cos(math.radians(60)) * rotation[:, 2] + math.sin(math.radians(60)) * rotation[:, 0]
held = utils.organism_pairs(organism, repeats=64, seed=202, copy_direction=copy_direction)
q1 = {}
for probe_name, direction in [("used", rotation[:, :1]), ("copy", copy_direction[:, None])]:
    q1[probe_name] = evaluate_alignment(organism, held, direction)["changed_iia"]
q1a = {(True, True): "both", (True, False): "used", (False, True): "copy", (False, False): "neither"}[
    (q1["used"] >= 0.95, q1["copy"] >= 0.95)
]
q["Q1b"] = q1["copy"]


def final_pairs_iia(layer, basis, subgroup="cross_changed"):
    logits = evaluate_native_pairs(final_cache, final_interventions, layer, "end", basis)
    return native_metrics(logits, final_interventions, final_rows, name_ids, final_cache.logits)[subgroup]["iia"]


def fit_on(layer, rank, seed, keep=None):
    """The final recipe's training, at any block input, on any subset of the training interventions."""
    keep = t.arange(len(train_targets)) if keep is None else keep
    base_rows, source_rows = train_base_indices[keep], train_source_indices[keep]
    activation = train_cache.activations(layer, "end")

    def tail(pair_indices, replacement):
        return continue_native(gpt2, train_cache, layer, base_rows[pair_indices], replacement, "end")

    return fit_minibatch_alignment(activation[base_rows], activation[source_rows], train_targets[keep], tail,
                                   rank=rank, seed=seed, steps=240, batch_size=16, learning_rate=0.01)


first_template = t.tensor([i for i, pair in enumerate(train_interventions) if pair["base"] < 24])
for name, layer, rank, keep in [("Q2", 9, 1, None), ("Q3", 6, 8, None), ("Q4", 9, 8, first_template)]:
    q[name] = final_pairs_iia(layer, fit_on(layer, rank, 0, keep)["basis"])

q5 = {
    "D": float(np.mean([final_metrics[f"DAS/seed{s}"]["native_wrong_cross_changed"]["iia"] for s in utils.FINAL_SEEDS])),
    "W": final_metrics["Whole donor"]["native_wrong_cross_changed"]["iia"],
    "E": final_metrics["Explicit counterfactual"]["native_wrong_cross_changed"]["iia"],
}

print(f"Q1a: used-feature swap {q1['used']:.0%}, copy swap {q1['copy']:.0%} -> {q1a}")
assert q1a == quiz.questions["Q1a"].key, "Q1a"
for name, value in q.items():
    print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
    assert letter(value, EDGES[name]) == quiz.questions[name].key, name
q5_order = Ranking.from_values(q5, eps=0.03)
print("Q5:", {k: round(float(v), 3) for k, v in q5.items()}, "->", q5_order.key_text)
assert q5_order.grade(quiz.questions["Q5"].key_text)[0] == q5_order.out_of, "Q5"

das_mean = np.mean([final_metrics[f"DAS/seed{s}"]["cross_changed"]["iia"] for s in utils.FINAL_SEEDS])
REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
    "Q1b": [("orthogonal copy", results["Unused copy"]["changed_iia"])],
    "Q2": [("rank 8", das_mean)],
    "Q3": [("block 9", das_mean)],
    "Q4": [("72 prompts", das_mean)],
}
fig, axes = plt.subplots(1, 5, figsize=(17, 3.0), constrained_layout=True)
for ax, (name, value) in zip(axes, q.items()):
    edges = EDGES[name]
    bounds = [0, *edges, 1]
    for edge in edges:
        ax.axvline(edge, ymin=0.32, color="#adb5bd", lw=0.8)
    for i in range(5):
        ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
    for label, ref in REFERENCE.get(name, []):
        ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
        ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="left" if ref == 0 else "center", fontsize=8,
                    color="#6c757d")
    ax.plot([value], [0.6], "o", color="#c1121f", ms=9, markeredgecolor="white")
    ax.set(title=f"{name}: {value:.2f} ({letter(value, edges)})", xlim=(-0.05, 1.05), ylim=(0, 1), yticks=[], xlabel="IIA")
ax = axes[4]
for x, (label, value) in enumerate(sorted(q5.items(), key=lambda item: item[1])):
    ax.bar(x, value, color="#bf4c28" if label == "D" else "#487d9b")
    ax.text(x, value + 0.02, f"{value:.2f}", ha="center", fontsize=9)
ax.set_xticks(range(3), [label for label, _ in sorted(q5.items(), key=lambda item: item[1])])
ax.set(ylim=(0, 1), ylabel="IIA", title=f"Q5 ({len(q5)} methods, {final_metrics['DAS/seed0']['native_wrong_cross_changed']['n']} pairs)")
print("The written key matches these runs.")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_quiz_runs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

In the first four panels, find the red dot on the horizontal IIA axis. The lines separate answer intervals.
The grey diamond marks the original orthogonal copy in Q1b and the mean of Part 6's three DAS seeds in Q2–Q4.
In Q4 almost identical scores sit one above the other. In Q5 read the bar heights on the vertical axis.
The small gap between D and W counts as a tie.

</details>

## What this quiz tested

- **Geometry.** Changing how the copy is encoded changes how far a patch moves the readout.
- **Rank and site.** One direction can work at one site while eight barely beat doing nothing at another.
- **Transfer.** A single training template can contain both sides of the comparison you need.
- **Scoring.** Selecting pairs by the model's mistakes can change the ranking of methods.

## Try it yourself - reproduce one result

Reproduce Q5 from Part 6 without training again. Would each DAS seed separately tie the whole donor within 0.03?

```python
subset = "native_wrong_cross_changed"
for method in ["Explicit counterfactual", "Whole donor", "DAS/seed0", "DAS/seed1", "DAS/seed2"]:
    print(method, final_count(method, subset))
```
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
## Boundless DAS: let the optimizer choose the dimension

In 5️⃣ we picked the rank by hand from a short list (1, 2, 4, 8), using development data. **Boundless DAS**
([Wu, Geiger, Icard, Potts & Goodman, 2023](https://arxiv.org/abs/2305.08809)) learns the dimension too. It
learns a full $d \times d$ rotation $R$ and a soft boundary $b$: coordinate $i$ of the rotated space is swapped
with weight

$$m_i = \sigma\!\left(\frac{b - i - \tfrac12}{T}\right),$$

so the first $\approx b$ rotated coordinates are swapped and the rest are kept. The temperature $T$ starts large
(every coordinate partly swapped, so gradients reach $b$) and is annealed towards zero, where the mask becomes a
hard choice of $\lfloor b \rceil$ dimensions. A penalty on $b$ stops the optimizer from simply swapping
everything, which, as the whole-position donor showed, also works.

The intervention is the same rotate / swap / unrotate as before, with a soft mask:

$$h'_b = h_b + \big(((h_s - h_b) R) \odot m\big) R^\top.$$

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `boundary_mask` and `fit_boundless_alignment`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 30-40 minutes on this exercise.
> ```

Implement the mask, then the training loop. Use
`t.nn.utils.parametrizations.orthogonal(t.nn.Linear(width, width, bias=False))` for the rotation: its `.weight`
is always an orthogonal matrix, whatever step the optimizer takes (the same idea as QR in Exercise 5, for a full
square matrix). Use the same minibatch schedule as `fit_minibatch_alignment`, anneal the temperature geometrically
from `temperature_start` to `temperature_end` over the run, and minimise
`intervention_loss + size_penalty * boundary / width`. Return the final rotation, the final boundary and the
history of boundary values.

<details><summary>Hint - the two learning rates</summary>

The rotation's parameters and the boundary live on very different scales: a step of 0.001 is meaningful for a
rotation, but a boundary measured in dimensions needs steps closer to 0.5. Give Adam two parameter groups, one per
learning rate.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def boundary_mask(boundary: t.Tensor, width: int, temperature: float) -> t.Tensor:
#     "Soft weight sigmoid((boundary - i - 0.5) / temperature) for each rotated coordinate i."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def boundary_mask(boundary: t.Tensor, width: int, temperature: float) -> t.Tensor:
    """Soft weight sigmoid((boundary - i - 0.5) / temperature) for each rotated coordinate i."""
    positions = t.arange(width, dtype=boundary.dtype, device=boundary.device)
    return t.sigmoid((boundary - positions - 0.5) / temperature)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_boundary_mask(boundary_mask)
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
# ! TAGS: []

# EXERCISE
# def fit_boundless_alignment(
#     base: t.Tensor,
#     source: t.Tensor,
#     targets: t.Tensor,
#     continue_model: Callable[[t.Tensor, t.Tensor], t.Tensor],
#     *,
#     steps: int = 240,
#     batch_size: int = 16,
#     rotation_learning_rate: float = 1e-3,
#     boundary_learning_rate: float = 0.5,
#     boundary_init: float = 64.0,
#     temperature_start: float = 50.0,
#     temperature_end: float = 0.1,
#     size_penalty: float = 10.0,
#     seed: int = 0,
# ) -> dict:
#     "Learn a full rotation and a soft boundary on how many rotated coordinates to swap."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_boundless_alignment(
    base: t.Tensor,
    source: t.Tensor,
    targets: t.Tensor,
    continue_model: Callable[[t.Tensor, t.Tensor], t.Tensor],
    *,
    steps: int = 240,
    batch_size: int = 16,
    rotation_learning_rate: float = 1e-3,
    boundary_learning_rate: float = 0.5,
    boundary_init: float = 64.0,
    temperature_start: float = 50.0,
    temperature_end: float = 0.1,
    size_penalty: float = 10.0,
    seed: int = 0,
) -> dict:
    """Learn a full rotation and a soft boundary on how many rotated coordinates to swap."""
    width = base.shape[1]
    base, source = base.detach(), source.detach()
    generator = t.Generator().manual_seed(seed)
    with t.random.fork_rng():
        t.manual_seed(seed)
        rotation = t.nn.utils.parametrizations.orthogonal(t.nn.Linear(width, width, bias=False, dtype=base.dtype))
    boundary = t.nn.Parameter(t.tensor(float(boundary_init), dtype=base.dtype))
    optimizer = t.optim.Adam(
        [
            {"params": rotation.parameters(), "lr": rotation_learning_rate},
            {"params": [boundary], "lr": boundary_learning_rate},
        ]
    )
    temperatures = t.logspace(math.log10(temperature_start), math.log10(temperature_end), steps).tolist()
    history, order, offset = [], t.empty(0, dtype=t.long), 0
    for step in range(steps):
        if offset >= len(order):
            order = t.randperm(len(base), generator=generator)
            offset = 0
        indices = order[offset : offset + batch_size]
        offset += batch_size
        rotation_matrix = rotation.weight
        mask = boundary_mask(boundary, width, temperatures[step])
        swapped = (((source[indices] - base[indices]) @ rotation_matrix) * mask) @ rotation_matrix.T
        logits = continue_model(indices, base[indices] + swapped)
        loss = intervention_loss(logits, targets[indices]) + size_penalty * boundary / width
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with t.no_grad():
            boundary.clamp_(0.0, float(width))
        history.append(dict(step=step, loss=float(loss.detach()), boundary=float(boundary.detach()),
                            temperature=temperatures[step]))
    return dict(
        rotation=rotation.weight.detach().clone(),
        boundary=float(boundary.detach()),
        temperature=temperatures[-1],
        history=history,
    )
# END SOLUTION

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The cell below trains Boundless DAS at the same site as before (block 9 input, final token), on the same training
pairs, and evaluates it on the 96 final changed cross-name pairs with the final hard mask. The final set is no
longer untouched, so treat this as an exploration, not a second held-out result. Before you run it, guess the
dimension it will choose.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    activation = train_cache.activations(SELECTED_LAYER, SELECTED_POSITION)

    def boundless_tail(pair_indices, replacement):
        return continue_native(
            gpt2, train_cache, SELECTED_LAYER, train_base_indices[pair_indices], replacement, SELECTED_POSITION
        )

    boundless = fit_boundless_alignment(
        activation[train_base_indices], activation[train_source_indices], train_targets, boundless_tail, seed=0
    )
    chosen_dimension = int((boundary_mask(t.tensor(boundless["boundary"]), 768, boundless["temperature"]) > 0.5).sum())
    # In float32 the parametrised rotation is only approximately orthogonal: re-orthonormalise the chosen columns
    boundless_basis = orthonormal_columns(boundless["rotation"][:, :chosen_dimension])
    boundless_logits = evaluate_native_pairs(
        final_cache, final_interventions, SELECTED_LAYER, SELECTED_POSITION, boundless_basis
    )
    boundless_metric = native_metrics(boundless_logits, final_interventions, final_rows, name_ids, final_cache.logits)
    k, n = round(boundless_metric["cross_changed"]["iia"] * 96), 96
    print(f"Boundless DAS chose {chosen_dimension} dimensions (boundary {boundless['boundary']:.2f}); {k}/{n} final pairs swapped")
    fig, ax = plt.subplots(figsize=(7, 3.2), constrained_layout=True)
    ax.plot([h["boundary"] for h in boundless["history"]], color="#bf4c28")
    ax.set(xlabel="Update", ylabel="Learned boundary (dimensions)", yscale="log",
           title="Boundless DAS shrinks the swapped subspace as the temperature falls")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In our run, Boundless DAS chose **10 dimensions** (final boundary 9.99) and swapped the role in **71 of 96** final
pairs, matching rank 8 at seed 0 (71, 73 and 72 over three seeds). The plot shows the boundary falling from
its starting value of 64 as the temperature cools, and then settling. So the optimizer, asked to trade accuracy
against size, lands near the rank we chose by hand. The chosen dimension depends on `size_penalty`: it is the
answer to "how small can the subspace get at this price?", not a property of GPT-2 alone.

Things to try: raise or lower `size_penalty` and plot final IIA against the chosen dimension; start the boundary
at 8 instead of 64; or compare the chosen subspace with the rank-8 DAS subspace (the cosines of the principal
angles between them, from the singular values of $Q_1^\top Q_2$).

[A Mechanistic Understanding of Pronoun Fidelity in LLMs](https://arxiv.org/abs/2606.16407v1) uses Boundless DAS
on OLMo-2-1B and reports three causal subspaces for pronoun use; it is a good next read on what the method finds in
a larger model.

## Do two learned interventions commute?

In Exercise 3 the test checked that swaps in two *orthogonal* subspaces commute: swapping R from one source and S
from another gives the same activation in either order. Learned subspaces are not forced to be orthogonal. Back on
the exact model, learn a rank-one alignment for R (as in 3️⃣) and a separate one for S (targets from
`high_level_interchange(..., (1,))`), then apply both, in both orders, with two different sources.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `commutation_check`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Return the largest absolute difference between the two orders' activations, the fraction of examples whose
readout answer is the same in both orders, and the fraction where the "R first" order matches the high-level
double interchange (R from `source_r`, S from `source_s`).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def commutation_check(
#     base: t.Tensor,
#     source_r: t.Tensor,
#     source_s: t.Tensor,
#     basis_r: t.Tensor,
#     basis_s: t.Tensor,
#     readout: t.Tensor,
#     targets: t.Tensor,
# ) -> dict:
#     "Compare swapping R then S with swapping S then R."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def commutation_check(
    base: t.Tensor,
    source_r: t.Tensor,
    source_s: t.Tensor,
    basis_r: t.Tensor,
    basis_s: t.Tensor,
    readout: t.Tensor,
    targets: t.Tensor,
) -> dict:
    """Compare swapping R then S with swapping S then R."""
    r_first = subspace_interchange(subspace_interchange(base, source_r, basis_r), source_s, basis_s)
    s_first = subspace_interchange(subspace_interchange(base, source_s, basis_s), source_r, basis_r)
    r_answers, s_answers = (r_first @ readout).argmax(-1), (s_first @ readout).argmax(-1)
    return dict(
        max_activation_gap=float((r_first - s_first).abs().max()),
        same_answer=float((r_answers == s_answers).double().mean()),
        r_first_iia=float((r_answers == targets).double().mean()),
        overlap=float((basis_r.T @ basis_s).abs().max()),
    )
# END SOLUTION


# HIDE
if MAIN:
    tests.test_commutation_check(commutation_check)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    side_targets = high_level_output(
        high_level_interchange(train["base_variables"], train["source_variables"], (1,))
    )
    side_fit = fit_alignment(
        train["base"], train["source"], side_targets, lambda h: h @ organism["readout"], rank=1, steps=300, seed=0
    )
    second = utils.organism_pairs(organism, repeats=64, seed=303)  # a second set of sources, for S
    shuffle = t.randperm(len(second["source"]), generator=t.Generator().manual_seed(7))
    source_s, source_s_variables = second["source"][shuffle], second["source_variables"][shuffle]
    double_targets = high_level_output(t.stack([heldout["source_variables"][:, 0], source_s_variables[:, 1]], -1))
    for label, basis_r, basis_s in [
        ("Known coordinates", rotation[:, :1], rotation[:, 1:2]),
        ("Learned DAS (seed 0)", bases["DAS/seed0"], side_fit["basis"]),
    ]:
        report = commutation_check(
            heldout["base"], heldout["source"], source_s, basis_r, basis_s, organism["readout"], double_targets
        )
        print(
            f"{label:>22}: |cos| between the subspaces {report['overlap']:.3f}, largest activation gap "
            f"{report['max_activation_gap']:.3f}, same answer in both orders {report['same_answer']:.1%}, "
            f"IIA {report['r_first_iia']:.1%}"
        )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
With the known coordinates, the two subspaces are exactly orthogonal and the two orders give identical activations.
The learned R and S subspaces are nearly, but not exactly, orthogonal (|cos| 0.003 between them), so the two orders
differ slightly (largest activation gap 0.007), but never enough to change an answer: both orders agree on 100% of
the pairs, and both implement the double interchange in 100% of them. On a real model, a large gap or a changed
answer would tell you the two "variables" share directions, and that interventions on one leak into the other.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can you use the answer that came second?

Imagine you rank three possible answers after seeing a clue. Two clues both leave A in front, with probability
0.60, a lead of 0.30 and the same entropy. One leaves B second and the other leaves C second. A new observation
is three times as likely under B or C as under A. Think of giving each of those two candidates three copies of
its current votes. They can both gain ground against A, while the balance between them stays the same.

Each row gives two histories in A, B, C order. Given the class, the new observation is independent of the first
clue, so we use the same likelihood weights for both histories. Any common positive scaling gives the same update.

| Pair | First history | Second history | Likelihood weights |
|---|---|---|---|
| Either rival | (0.60, 0.30, 0.10) | (0.60, 0.10, 0.30) | (1, 3, 3) |
| Evidence for B | (0.60, 0.35, 0.05) | (0.60, 0.05, 0.35) | (1, 3, 1) |
| Same ordering | (0.66, 0.24, 0.10) | (0.66, 0.20, 0.14) | (1, 3, 1) |

**Make a prediction first:** Where will B overtake A? Can a reader that keeps only the bit "B was second"
distinguish the two histories in the last row?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `update_belief`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

You can run these cells after Setup on CPU. Take a tuple of exact probabilities and one nonnegative likelihood
weight per class. Your function should work for any number of classes. Multiply each probability by its
corresponding weight and divide by the total mass. A zero weight rules out just that class.
Reject mismatched lengths, a prior that doesn't sum to one, and negative inputs with a `ValueError`.
Raise `ValueError` when the total mass is zero. The observation is impossible under that prior, so the
conditional distribution is undefined. For positive total mass, keep any equal maxima exactly tied.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from fractions import Fraction


def update_belief(prior: tuple[Fraction, ...], likelihood: tuple[int | Fraction, ...]) -> tuple[Fraction, ...]:
    """Return exact probabilities after conditioning on one observation."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if len(prior) != len(likelihood) or sum(prior) != 1:
        raise ValueError("Give one weight per class and a prior that sums to one.")
    if any(value < 0 for value in (*prior, *likelihood)):
        raise ValueError("Probabilities and weights must be nonnegative.")
    mass = tuple(Fraction(p) * weight for p, weight in zip(prior, likelihood))
    total = sum(mass)
    if total == 0:
        raise ValueError("The conditioning event is impossible under the prior.")
    return tuple(value / total for value in mass)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_update_belief(update_belief)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The denominator is the sum of the **products**. A zero in one product just removes that class from contention.
Use `Fraction` arithmetic throughout so the display can distinguish an exact tie from a very small margin.
</details>

Compare four readers. The first gets the full state. The second keeps A and its confidence, splitting the
remaining mass evenly. The third stores "B was second" and uses the corresponding template from the
"Evidence for B" row. The fourth sees all three probabilities from the first output. The answer shown to
the user in each case is A.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    def belief_winners(posterior):
        return "=".join(label for label, p in zip("ABC", posterior) if p == max(posterior))

    def winning_pair(priors, weights):
        return " / ".join(belief_winners(update_belief(p, weights)) for p in priors)

    pairs = [
        ("Either rival", ((60, 30, 10), (60, 10, 30)), (1, 3, 3)),
        ("Evidence for B", ((60, 35, 5), (60, 5, 35)), (1, 3, 1)),
        ("Same ordering", ((66, 24, 10), (66, 20, 14)), (1, 3, 1)),
    ]
    b_second = tuple(Fraction(percent, 100) for percent in (60, 35, 5))
    c_second = (b_second[0], b_second[2], b_second[1])
    print(f"{'Pair':16} {'Full state':11} {'A + confidence':16} {'Rank bit':9} Full output")
    for name, percentages, weights in pairs:
        priors = [tuple(Fraction(p, 100) for p in row) for row in percentages]
        pooled = [(a, (1 - a) / 2, (1 - a) / 2) for a, _, _ in priors]
        rank_only = [b_second if b > c else c_second for _, b, c in priors]
        full_output = priors  # The toy emits its full pre-update probabilities.
        print(
            f"{name:16} {winning_pair(priors, weights):11} {winning_pair(pooled, weights):16} "
            f"{winning_pair(rank_only, weights):9} {winning_pair(full_output, weights)}"
        )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

FILTERS: ~streamlit
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">
END FILTERS
FILTERS: streamlit
```text
END FILTERS
Pair             Full state  A + confidence   Rank bit  Full output
Either rival     B / C       A=B=C / A=B=C    B / C     B / C
Evidence for B   B / A       A=B / A=B        B / A     B / A
Same ordering    B / A       A / A            B / B     B / A
FILTERS: streamlit
```
END FILTERS
FILTERS: ~streamlit
</pre>
END FILTERS
</details>

<details>
<summary>Help - how should I interpret this?</summary>

If you got A twice from the full state in the first row, check the products. The original probabilities
of 0.60 and 0.30 contribute masses of 0.60 and 0.90. Pooling does give three equal
products of 0.60. All three labels maximize that posterior, and any fixed tie-break returns the same
label for both histories. Any reader given only A, its confidence and the common observation must use the
same prediction rule in both histories, so its expected agreement on the equally weighted pair is at most 50%.

The rank bit gets the first two pairs right. In the last pair both histories send the same bit, even though
B's mass crosses the threshold of $0.66/3 = 0.22$. If you predicted B twice there, compare $3 \times 0.24$
with $3 \times 0.20$. Exact equality at the threshold would tie A and B.
</details>

### Swap the alternatives

The first pair comes from prior (0.60, 0.20, 0.20) and two complementary cues with likelihood weights
(2, 3, 1) and (2, 1, 3). A reader can save just the cue and compute the probabilities when asked. Compare it
with a swap of B and C in an explicit state. The state also holds an irrelevant style bit, stored as
either (0.20, 0) or (0, 0.20). Switching style moves the state by the same Euclidean distance as swapping B and C.

**Make a prediction first:** Which edit will reverse the preference between B and C under the shared
observation while keeping the original answer A?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cue_prior = (Fraction(3, 5), Fraction(1, 5), Fraction(1, 5))
    cue_weights = ((2, 3, 1), (2, 1, 3))
    shared_weights = (1, 3, 3)
    style = Fraction(1, 5)
    base = (update_belief(cue_prior, cue_weights[0]), (style, 0))
    donor = (update_belief(cue_prior, cue_weights[0]), (0, style))
    a, b, c = base[0]
    edits = {
        "Original": base,
        "Same-belief donor": (donor[0], base[1]),
        "Style sham": (base[0], donor[1]),
        "Swap B and C": ((a, c, b), base[1]),
    }
    print(f"{'Edit':19} Before  After  B:C odds after")
    for label, (belief, _style) in edits.items():
        after = update_belief(belief, shared_weights)  # The reader uses only the belief coordinates.
        print(f"{label:19} {belief_winners(belief):7} {belief_winners(after):6} {after[1] / after[2]}")
    def read_from_cue(cue):
        belief = update_belief(cue_prior, cue)
        return belief_winners(update_belief(belief, shared_weights))

    print("Cue reconstruction ", " / ".join(read_from_cue(cue) for cue in cue_weights))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

FILTERS: ~streamlit
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">
END FILTERS
FILTERS: streamlit
```text
END FILTERS
Edit                Before  After  B:C odds after
Original            A       B      3
Same-belief donor   A       B      3
Style sham          A       B      3
Swap B and C        A       C      1/3
Cue reconstruction  B / C
FILTERS: streamlit
```
END FILTERS
FILTERS: ~streamlit
</pre>
END FILTERS
</details>

<details>
<summary>Help - how should I interpret the swap?</summary>

Every first answer stays A. Only the rival swap changes the second answer from B to C and takes B:C odds
from 3 to 1/3. The matched style edit leaves the odds at 3. This establishes what the belief coordinates do
for this reader. The cue reader gets the same B / C even though it only needs to carry the cue to the next
step. The full-output reader also has everything it needs. In a transformer, access to the first clue
through the prefix or KV cache permits the same reconstruction. A successful patch under those conditions
leaves posterior storage, reconstruction and access through other paths open.
</details>

**Try it yourself.** Change the second pair's likelihood weights to (1, 1, 3). Predict which history now
selects C before you run the cell. Think of A as a chair, B as a stool and C as a bench. For an image
model, you could hold its first answer fixed at chair and vary a local clue for stool versus bench. Compare
an activation reader against the full candidate output scores and a reader with the original clue. If you
restrict access to history, check that the model still solves an easy case through the remaining path.

<details>
<summary>Help - which history now selects C?</summary>

The winners become A / C. In the second history, C reaches a mass of $3 \times 0.35 = 1.05$ and overtakes A
at 0.60. In the first history it only reaches 0.15. If you still got B / A, check which class received the extra weight.
</details>

**Recall without the table.**

- Later this week, find the B mass that ties a leader at 0.66 when B gets triple weight.
- In two weeks, give two priors with the same leader, confidence and ordering whose winners differ after one shared observation.
- In eight weeks, pick a patching result. Name two routes to the follow-up answer besides a stored posterior and say which input you would withhold to test each one.

The useful distinction is between information that a reader can use and the form in which the model
carries it between observations. A new observation can expose differences that the initial answer hides.

## What this lesson doesn't show

- **One templated task.** Every GPT-2 number is interchange accuracy on one IOI-style name-role task, with short
  templates and 16 single-token names. The three final templates are new, but they share the task's grammar, and
  the 96 final pairs share names and templates, so they are not 96 independent samples of language.
- **No unique or minimal abstraction.** A high IIA says the subspace *can* implement the high-level variable on
  these inputs. It doesn't say the subspace is the only one, the smallest one, or where the model "stores" the
  role: in the exact model, the three DAS seeds, the known coordinate and the mean direction all reach 100%.
- **Output agreement only.** We check the answer token, not every intermediate variable the high-level model
  implies, and not arbitrary off-distribution edits. The explicit counterfactual prompt is GPT-2's own answer on
  the counterfactual sentence, not a mathematical upper bound on what an intervention can reach.
- **Training an alignment is not training the model.** Every result here keeps GPT-2 frozen; methods that train
  the network itself with an interchange objective answer a different question.

## Reading

- [Geiger et al., Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations](https://proceedings.mlr.press/v236/geiger24a.html): DAS and distributed interchange interventions. Our thin QR basis implements one orthogonal subspace rather than optimizing a full square rotation.
- [Geiger et al., Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability](https://jmlr.org/papers/v26/23-0058.html): formal alignments, intervention distributions and approximate abstraction. An empirical output score supplies only part of that argument.
- [Wu, Geiger, Icard, Potts & Goodman, Interpretability at Scale: Identifying Causal Mechanisms in Alpaca](https://arxiv.org/abs/2305.08809): Boundless DAS, the Bonus exercise above.
- [Makelov, Lange & Nanda, Is This the Subspace You Are Looking For?](https://arxiv.org/abs/2311.17030): an interpretability illusion for subspace patching; a learned subspace can change behaviour through a pathway the model doesn't normally use.
- [Wang et al., Interpretability in the Wild](https://arxiv.org/abs/2211.00593): the IOI circuit in GPT-2 Small that this lesson's name-role task is built on.
'''
