# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One world, two observers", "icon": "1-circle-fill", "subtitle": "(30%)"},
    {"title": "When the positives change", "icon": "2-circle-fill", "subtitle": "(30%)"},
    {"title": "Good views, bad views, and transfer", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(10%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [19.3] Proving and Improving the Platonic Representation Hypothesis with JEPAs
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-15-3.png" width="350">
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
Imagine two observers of a toy world. One sees a photograph of each scene, the other reads a description. Both learn by pulling the representations of related scenes together. A student gives you the two embedding tables with their axes unlabelled.
Can you line them up with a single rotation, or could the observers have learned different distinctions, even at the same optimal loss?

We'll use a ring of 24 states. We can enumerate every pair, solve for the best embedding for a joint-embedding predictive architecture (JEPA), and train small tables from scratch to try to contradict the solution. Then we'll let the observers disagree about which pairs belong together. Will a tiny change to the pairs produce a tiny change to the embedding?

That's a finite version of a question in [Balestriero and LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs*](https://arxiv.org/abs/2610.39302). Being able to line up the tables matters if you want to take an edit learned from one observer and use it in the other.

In this section you will:

- derive a spectral embedding from a JEPA's loss, then fit a rotation between two embeddings
- compare independently optimised observers against each other and the closed form
- change the positive pairs or merge states and check the paper's Eq. 3 against the measured error
- find out what happens when two views share a nuisance such as the background
- transport an edit between observers and test whether the anchor pairings matter.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [19.1] Measuring Convergence: Kernels, CKA and Mutual Neighbours, [14.1] I-JEPA from Scratch, [14.4] The JEPA Family and [0.7] Foundations Toolkit (Part 4).

Start with [the agreement measures](../../../chapter19_platonic_representation_hypothesis/exercises/part1_measuring_convergence/19.1_Measuring_Convergence_Kernels_CKA_and_Mutual_Neighbours_exercises.ipynb).
Recall what the predictor in [I-JEPA](../../../chapter14_jepa_world_models/exercises/part1_ijepa_from_scratch/14.1_I-JEPA_from_Scratch_exercises.ipynb) receives, then compare [the objectives in the JEPA family](../../../chapter14_jepa_world_models/exercises/part4_jepa_family/14.4_The_JEPA_Family_exercises.ipynb).
For the alignment fit, review [least squares](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).

In 19.1 you measured *whether* two representations agree. Here you'll ask *when they must*. The paper's argument is about an idealised population optimum. Our world is small enough to compute that optimum exactly and to tell whether a trained observer has approached it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One world, two observers

What does a JEPA with an identity predictor and a whitening constraint learn from a table of positive pairs? You'll build that embedding, the rotation between two of them, and the loss it minimises.

> ##### Learning Objectives
>
> - Understand a positive-pair kernel as a weighted graph over the states of a world
> - Implement the normalised pair operator, the spectral embedding (constant mode dropped) and weighted Procrustes
> - Derive the spectral embedding and the spectral case of Theorem 1, then check them on observers trained without the eigenvectors, with a tied world as the control
> - Distinguish a unique subspace from a unique basis

### 2️⃣ When the positives change

How much can an embedding move when the positives change? You'll implement the paper's Eq. 3, check it on the ring and 300 random worlds, and compare the effects of merging two states or dropping whitening.

> ##### Learning Objectives
>
> - Compare small changes to the pairs with the effect of merging two states
> - Implement misalignment and Eq. 3's bound, with the p-weighting and the right eigengap
> - Read a bound that holds but says nothing, and know when a bound is informative

### 3️⃣ Good views, bad views, and transfer

Two views can share useful information or a nuisance like the background. You'll measure how much of an embedding is nuisance, then use the rotation between two observers to carry an edit from one to the other, with controls.

> ##### Learning Objectives
>
> - Implement the share of an embedding explained by a label (nuisance or state)
> - Compare independent and shared nuisance at a fixed embedding dimension
> - Transport an edit between two embeddings through an anchor-fitted rotation, and score it against shuffled anchors, random edits and unrotated edits

### 🎯 Held-out Quiz

Four experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict how far embeddings move when the pairing rule or the number of kept directions changes
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Read the paper's Flickr experiment against your toy results. Which assumptions survive in a trained image or text encoder?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Everything runs on a CPU in a few seconds. There are no downloads and no GPU is used. Treat the difficulty ratings and time estimates as relative.
'''


# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython
from torch import Tensor

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "chapter19_platonic_representation_hypothesis").exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter19_platonic_representation_hypothesis.exercises.part3_prh_with_jepas import tests, utils
from chapter19_platonic_representation_hypothesis.exercises.part3_prh_with_jepas.utils import (
    EPSILONS, N_GROUPS, N_STATES, NARROW_TILT, TIED_TILT, WIDE_TILT, make_generator,
)

if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")
    run_started = time.perf_counter()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ One world, two observers
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A world, its positives, and a JEPA's best embedding

Imagine the groups A, B, C and D as four neighbourhoods around a ring, with six houses in each. Our $S=24$ **states** are the houses. A photograph and a description can be very different, but we assume that each gives away which house it came from.
This is an *injective rendering*. An unrestricted encoder for either modality can therefore implement any table of embeddings indexed by house.

What should it mean to be close? Start at house 0 in A. Pairing it with house 1 in A has weight 1. In our first world the weights for houses 6 in B, 12 in C and 18 in D are 0.075, 0 and 0.025. Each house has five neighbours of weight 1 and six of each weaker weight. The total is $5+6(0.075+0.025)=5.6$. We never pair a house with itself.

Divide the whole table by $24\cdot 5.6$ to make a probability distribution over ordered **positive pairs**. For example, $(0,6)$ now has probability $0.075/134.4$. The observers share the distribution. A pair can contain two *different* houses.
Call this $S \times S$ table $\Pi$. Its entry $\Pi[z, z']$ is the probability that a positive pair is $(z, z')$. It is symmetric, non-negative and sums to 1, and its row sums are the **marginal** $p(z) = \sum_{z'} \Pi[z, z']$, how often each state shows up.

Read $\Pi$ as a weighted graph. In our world, two states in the same group are joined strongly, neighbouring groups weakly, and the groups form a loop A - B - C - D - A. A **JEPA** trains an encoder $\Phi$ so that the two members of a positive pair get nearby embeddings,

$$\mathcal{L}(\Phi_1, \Phi_2) = \sum_{z, z'} \Pi[z, z']\,\|\Phi_1(z) - \Phi_2(z')\|^2,$$

with an identity predictor and a shared encoder for both members of a pair, so $\Phi_1 = \Phi_2 = \Phi$. Alone, that loss is minimised by embedding everything at one point. To stop that we ask for a **whitened** embedding:
$\mathbb{E}_p[\Phi] = 0$ (centred) and $\mathbb{E}_p[\Phi\Phi^\top] = I_k$ (every direction has unit spread, and no two directions are copies of each other).

We now derive the best whitened embedding in four steps. The spectral case of Theorem 1 falls out of the last one, and so does the way it can fail. The code in this lesson then checks the derivation against things that never saw it.

> **First, the one fact from linear algebra we need.** A symmetric matrix $K$ has orthonormal eigenvectors $v_i$ with eigenvalues $\mu_i$.
> The *score* $u^\top K u$ of a unit vector $u$ is a weighted average of the $\mu_i$ (the weights are $u$'s squared coordinates along the $v_i$), so the best single unit vector is the top eigenvector.
> Toy: $K = \text{diag}(0.9, 0.5, 0.1)$. The unit vector $(1, 0, 0)$ scores 0.9. The vector $(0.8, 0.6, 0)$ scores $0.64 \cdot 0.9 + 0.36 \cdot 0.5 = 0.756$. For *two* orthogonal unit vectors the best total is $0.9 + 0.5 = 1.4$, from the first two coordinate axes.
> The pair $(0.8, 0.6, 0)$ and $(-0.6, 0.8, 0)$ also totals $0.756 + 0.644 = 1.4$: it spans the same plane, just rotated inside it. A pair that leaves the plane, such as the first and third axes, totals only 1.0.
> The total for $k$ vectors is largest on a subspace spanned by $k$ top eigenvectors. Any orthonormal basis of that subspace works. A tie across the cut can give you a choice of subspaces. (That is the Ky Fan principle.) Go deeper:
> [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds eigenvectors and whitening from the covariance matrix.

**Step 1: the loss is a score.** With $\Phi_1 = \Phi_2 = \Phi$, expand the squared distance. The row sums of $\Pi$ are $p$, and so are its column sums (it is symmetric), so

$$\sum_{z,z'}\Pi[z,z']\,\|\Phi(z) - \Phi(z')\|^2 = 2\,\mathbb{E}_p\|\Phi\|^2 - 2\sum_{z,z'}\Pi[z,z']\,\Phi(z)\cdot\Phi(z') = 2k - 2\,\text{tr}\big(\Phi^\top \Pi\,\Phi\big).$$

The first term is fixed because whitening makes $\mathbb{E}_p\|\Phi\|^2 = \text{tr}\,\mathbb{E}_p[\Phi\Phi^\top] = k$. So minimising the loss is the same as *maximising* the score $\text{tr}(\Phi^\top \Pi\,\Phi)$, how much positive pairs' embeddings point the same way.

**Step 2: a change of variables.** Let $D = \text{diag}(p)$, $K = D^{-1/2}\,\Pi\,D^{-1/2}$, and $U = D^{1/2}\Phi$ (each column $u_i = \sqrt{p}\odot\Phi_i$).
Then $\Phi^\top\Pi\,\Phi = U^\top K\,U$, whitening says $U^\top U = I_k$ (the $u_i$ are orthonormal), and centring says each $u_i$ is orthogonal to the vector $\sqrt{p}$. The problem is now:
**maximise $\text{tr}(U^\top K U)$ over orthonormal $U$ whose columns are orthogonal to $\sqrt{p}$.**

**Step 3: the answer is the top eigenvectors.** $\sqrt{p}$ is itself an eigenvector, with eigenvalue 1: $K\sqrt{p} = D^{-1/2}\Pi\mathbf{1} = D^{-1/2}p = \sqrt{p}$. Why can't any eigenvalue exceed 1?
$K$ is similar to the row-stochastic matrix $D^{-1}\Pi$, whose action on a vector averages its entries and cannot increase the largest absolute entry. Sort the eigenvalues $1 = \mu_0 \ge \mu_1 \ge \dots$.
We may not use $v_0 = \sqrt{p}$, so by the fact above the best $U$ spans $v_1, \dots, v_k$, its score is $\sum_{i=1}^k\mu_i$, and the minimal loss is $2k - 2\sum_{i=1}^k \mu_i = 2\sum_{i=1}^k (1 - \mu_i)$. Undoing the change of variables,

$$\Phi(z) = \big(v_1(z), \dots, v_k(z)\big)\,/\,\sqrt{p(z)}.$$

This is the top $k$ **non-constant** eigenvectors of $K$ with the $\sqrt{p}$ taken out. Dropping the constant mode is what the centring costs.

**Step 4: where "up to a rotation" comes from.** Replacing $U$ by $UQ$ for an orthogonal $Q$ leaves the score alone ($\text{tr}(Q^\top U^\top K U Q) = \text{tr}(U^\top K U)$), so a rotation of a minimiser is a minimiser.
For $k<S-1$, the converse needs the **eigengap** $\mu_k > \mu_{k+1}$: then exactly one $k$-dimensional plane reaches the top score, the plane of $v_1, \dots, v_k$, so any two minimisers $U_1, U_2$ are two orthonormal bases of the *same* plane and $U_2 = U_1 Q$ for some orthogonal $Q$.
Dividing by $\sqrt{p}$, $\Phi_2 = \Phi_1 Q$. Throughout we'll say “rotation” for any orthogonal map, including a reflection. This gap argument is [Proposition 1](https://arxiv.org/pdf/2610.39302#page=3).
**Theorem 1** starts from uniqueness up to rotation. Since both injective renderings allow the same tables, both observers solve the same optimisation problem, so one such map relates their optima.
If instead $\mu_k = \mu_{k+1}$ (a **tie** at the cut), the tied directions can be mixed freely: with $k = 1$ and $\mu_1 = \mu_2$, every $u = \cos\theta\, v_1 + \sin\theta\, v_2$ scores the same.
The column space is unchanged by a rotation of the embedding, but two observers can pick different column spaces even with the same $\Pi$. At $k=S-1$, all non-constant directions fit and the subspace is automatically unique.

Everything below tests the claims of this derivation: the loss at the spectral embedding is $2\sum(1-\mu_i)$, a minimiser found *without* the eigenvectors matches it up to a rotation when there is a gap, and needn't when there is a tie.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - validate a positive-pair kernel

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `validate_positive_kernel(Pi)`, which checks that `Pi` is a joint distribution over positive pairs and returns its marginal `p = Pi.sum(1)`.
Raise a `ValueError` if `Pi` is not square, has non-finite or negative entries, is not symmetric, doesn't sum to 1 (to within `atol`), or if some state has zero marginal, since then $D^{-1/2}$ doesn't exist.

<details><summary>Hint</summary>

Check the shape before taking a transpose. Would a test that only rejects negative numbers reject a NaN? Use absolute tolerance for symmetry and mass, and work in float64.

</details>

<details><summary>Expected output</summary>

All tests in `test_validate_positive_kernel` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def validate_positive_kernel(Pi: Tensor, atol: float = 1e-8) -> Tensor:
    """Check that `Pi` is a joint distribution over positive pairs and return its marginal `p = Pi.sum(1)`.

    Symmetric (so row sums equal column sums), non-negative, total mass 1, and every state has positive marginal.
    Raises ValueError otherwise.
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if Pi.ndim != 2 or Pi.shape[0] != Pi.shape[1]:
        raise ValueError(f"Pi must be a square matrix, got shape {tuple(Pi.shape)}")
    Pi = Pi.double()
    if not t.isfinite(Pi).all():
        raise ValueError("Pi has non-finite entries")
    if (Pi < 0).any():
        raise ValueError("Pi has negative entries")
    if not t.allclose(Pi, Pi.T, atol=atol, rtol=0):
        raise ValueError("Pi is not symmetric: a positive pair (z, z') must be as likely as (z', z)")
    if abs(float(Pi.sum()) - 1.0) > atol:
        raise ValueError(f"Pi's entries must sum to 1, got {float(Pi.sum()):.6f}")
    p = Pi.sum(1)
    if (p <= 0).any():
        raise ValueError("some state has zero marginal probability")
    return p
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_validate_positive_kernel(validate_positive_kernel)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the normalised pair operator

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `normalized_pair_operator(Pi)`, which returns $K = D^{-1/2}\,\Pi\,D^{-1/2}$ in float64: `K[i, j] = Pi[i, j] / sqrt(p[i] * p[j])`. Call `validate_positive_kernel` first. The returned operator should be float64 even for a float32 input.

<details><summary>Hint</summary>

One factor scales rows and one scales columns. Which axis needs a singleton dimension in each case? The result is symmetric, its spectrum lies in $[-1, 1]$, and $\sqrt{p}$ is an eigenvector with eigenvalue 1.

</details>

<details><summary>Expected output</summary>

All tests in `test_normalized_pair_operator` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def normalized_pair_operator(Pi: Tensor) -> Tensor:
    """`K = D^{-1/2} Pi D^{-1/2}` with `D = diag(p)`: the normalised adjacency of the graph the positives draw."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    p = validate_positive_kernel(Pi)
    s = p.rsqrt()
    return Pi.double() * s[:, None] * s[None, :]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_normalized_pair_operator(normalized_pair_operator)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the spectral embedding

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `spectral_embedding(Pi, k)`, which returns `(Phi, mu)`, the `[S, k]` embedding $\Phi = (v_1, \dots, v_k)/\sqrt{p}$ and **all** eigenvalues of $K$ in descending order, so `mu[0]` is 1.

Drop the constant mode. Match each column `j` to `mu[j + 1]`. Different orderings can span the same subspace, but you'll need to know which direction belongs to each eigenvalue.
Take the first entry of maximum absolute value in each column and fix its sign to be positive. Signs alone can't fix a basis inside a tie. Different eigensolvers can legitimately give different bases there.
Raise a `ValueError` if `k` is not in `1..S-1`, or if the positive-pair graph is disconnected (eigenvalue 1 repeats). Here we'll treat a second eigenvalue within `1e-9` of 1 as numerically unresolved and reject that case too.

If you keep the constant mode, the embedding is not centred and uses only $k - 1$ informative directions: the test will catch it.

<details><summary>Hint</summary>

`t.linalg.eigh` returns eigenvalues in ascending order. Which axis of its eigenvector matrix should you reorder? The state weights act on the rows after you select your columns. Find a sign for each column using `argmax` on absolute values and look up the original entries.

</details>

<details><summary>Expected output</summary>

All tests in `test_spectral_embedding` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def spectral_embedding(Pi: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """The spectral JEPA solution `Phi = (v_1, ..., v_k) / sqrt(p)` and all eigenvalues of K, descending (`mu_0 = 1` first).

    The constant mode `v_0 = sqrt(p)` is dropped. Each column's sign is fixed (largest entry positive).
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    K = normalized_pair_operator(Pi)
    n = K.shape[0]
    if not 1 <= k < n:
        raise ValueError(f"need 1 <= k < {n}, got k = {k}")
    mu, V = t.linalg.eigh(K)
    mu, V = mu.flip(0), V.flip(1)  # descending
    if float(mu[1]) >= 1 - 1e-9:
        raise ValueError("cannot isolate the constant mode: check for disconnected components")
    p = Pi.double().sum(1)
    Phi = V[:, 1 : k + 1] / p.sqrt()[:, None]
    signs = t.sign(Phi.gather(0, Phi.abs().argmax(0, keepdim=True)))
    return Phi * signs, mu
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_spectral_embedding(spectral_embedding)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the rotation between two embeddings

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Two observers' embeddings might differ by a rotation. To find out, fit the best one. Implement `weighted_procrustes(Phi1, Phi2, p)`, which returns the orthogonal `[k, k]` matrix `Q` minimising $\sum_z p(z)\,\|\Phi_1(z) - Q\,\Phi_2(z)\|^2$. With rows as states, that is `Phi1 ~ Phi2 @ Q.T`.
You met orthogonal Procrustes in [19.1] and [11.2]. The only change is the weights: states that occur more often count more.

Implement `population_prediction_loss(Phi1, Phi2, Pi)` too: $\sum_{z,z'}\Pi[z,z']\,\|\Phi_1(z) - \Phi_2(z')\|^2$, the loss of the section above. Return a scalar tensor with its gradient intact. The training loop will differentiate through both inputs.

<details><summary>Hint</summary>

Scale row $z$ of both matrices by $\sqrt{p(z)}$, then it is the plain Procrustes problem: if $U\Sigma V^\top$ is the SVD of $(\sqrt{p}\,\Phi_2)^\top(\sqrt{p}\,\Phi_1)$, then $Q^\top = UV^\top$.

For the loss, which axes are the two state indices, and which one should disappear when you square and sum the differences? Converting a loss to a Python float breaks autograd.

</details>

<details><summary>Expected output</summary>

All tests in `test_weighted_procrustes` passed!
All tests in `test_population_prediction_loss` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def weighted_procrustes(Phi1: Tensor, Phi2: Tensor, p: Tensor) -> Tensor:
    """`Q` in O(k) minimising `sum_z p(z) |Phi1(z) - Q Phi2(z)|^2` (rows are states, so `Phi1 ~ Phi2 @ Q.T`)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    w = p.double().sqrt()[:, None]
    U, _, Vh = t.linalg.svd((w * Phi2.double()).T @ (w * Phi1.double()))
    return (U @ Vh).T
    # END SOLUTION


def population_prediction_loss(Phi1: Tensor, Phi2: Tensor, Pi: Tensor) -> Tensor:
    """The JEPA population loss with an identity predictor: `sum_{z,z'} Pi[z,z'] |Phi1(z) - Phi2(z')|^2`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    d2 = t.cdist(Phi1.double(), Phi2.double()).square()
    return (Pi.double() * d2).sum()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_weighted_procrustes(weighted_procrustes)
    tests.test_population_prediction_loss(population_prediction_loss)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Step 3, checked: the loss at the closed form

Our first world has a clear gap: groups A and B are joined more strongly than B and C, and C and D more than D and A, which makes the split AB | CD the world's leading non-constant mode.
The derivation predicts a number we can check directly. In particular, at the spectral embedding the loss is $2\sum_{i=1}^k(1 - \mu_i)$. This cell computes both sides with your functions, and the loss of the collapsed embedding that puts every state at one point.

**Make a prediction first:** which embedding has lower loss if you ignore the whitening constraint?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

Pi = utils.ring_world(WIDE_TILT)
p = validate_positive_kernel(Pi)
Phi1, mu = spectral_embedding(Pi, 2)
info = utils.describe_world(Pi, 1)
print(f"world: {N_STATES} states in {N_GROUPS} groups, marginal p = {float(p[0]):.4f} for every state")
print(f"top eigenvalues of K: {info['top eigenvalues']}; eigengap mu_1 - mu_2 = {info['eigengap']:.3f}")
print(f"loss at the spectral embedding: {float(population_prediction_loss(Phi1, Phi1, Pi)):.4f}; 2 * sum(1 - mu_i), i = 1..2: {float(2 * (1 - mu[1:3]).sum()):.4f}")
print(f"loss of the collapsed embedding (every state at one point): {float(population_prediction_loss(t.zeros(N_STATES, 2), t.zeros(N_STATES, 2), Pi)):.4f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">world: 24 states in 4 groups, marginal p = 0.0417 for every state
top eigenvalues of K: [1.0, 0.9464, 0.8393, 0.7857]; eigengap mu_1 - mu_2 = 0.107
loss at the spectral embedding: 0.4286; 2 * sum(1 - mu_i), i = 1..2: 0.4286
loss of the collapsed embedding (every state at one point): 0.0000</pre>

</details>

How can the formula for the minimum be right if another embedding scores lower?

<details><summary>Answer</summary>

The loss at the spectral embedding matches $2\sum(1-\mu_i)$, which is step 3 of the derivation. The collapsed embedding scores 0, *lower*.
The constant embedding violates the covariance constraint. Without that constraint a constant table wins on this connected graph. We come back to that in Part 2.
This only checks the value of the minimum. It doesn't yet check step 4, that every minimiser is a rotation of this one. For that we need observers that don't use the eigenvectors.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a rotation fitted on some states, scored on the rest

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

To test step 4 we need to say how far apart two observers are *after* the best rotation. If we fit the rotation on all the states and score the same states, a flexible fit can hide a disagreement. So we fit it on some states and score it on the others.
Implement `heldout_misalignment(Phi1, Phi2, p, fit)`. `fit` is a boolean mask over states.
Fit the rotation with `weighted_procrustes` on the `fit` states only (with their weights), and return the $p$-weighted RMS of `Phi1 - Phi2 @ Q.T` over the *other* states, dividing by the total $p$ of those states so that the number is on the same scale as before.
Raise a `ValueError` if either the fit or the scoring set is empty.

The tests compare against a NumPy oracle, and include two observers that agree on the `fit` states and nothing else: a rotation fitted on the scored states, or on every state, must fail.

<details><summary>Hint</summary>

Count how often each state contributes. You need one sum over embedding dimensions per scored state. Whose probability mass should be in the denominator?

</details>

<details><summary>Expected output</summary>

All tests in `test_heldout_misalignment` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def heldout_misalignment(Phi1: Tensor, Phi2: Tensor, p: Tensor, fit: Tensor) -> float:
    """Fit the rotation on the states where `fit` is True; return the p-weighted RMS misalignment on the other states."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    held = ~fit
    if not fit.any() or not held.any():
        raise ValueError("need some states to fit the rotation on and some to score it on")
    Q = weighted_procrustes(Phi1[fit], Phi2[fit], p[fit])
    return float(((p[held] * (Phi1[held] - Phi2[held] @ Q.T).square().sum(1)).sum() / p[held].sum()).sqrt())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_heldout_misalignment(heldout_misalignment)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Step 4, checked: observers that never saw the eigenvectors

Here is a check that can fail.
Each observer is a $24 \times 1$ table of numbers, started at random and trained by L-BFGS to minimise **your** `population_prediction_loss` under the whitening constraint (`utils.train_jepa`: whiten the table, evaluate the loss, follow its gradient).
Nothing in that loop knows about eigenvectors, and the observers differ only in their random start.
For each of three worlds we train six observers (seeds 0 to 5). We fit a sign on the even states and score the odd ones. Both halves cover every group equally. These are held out from the *sign fit* only. The observers train on the whole distribution. With $k=1$ the allowed orthogonal maps are just $+1$ and $-1$.

The table reports the first observer's loss, the worst disagreement among the 15 pairs of trained observers, and the worst of six comparisons with the closed form. Check the losses of **all six** before interpreting the disagreements. A poor optimisation run could otherwise masquerade as a second optimum.

**Make a prediction first:** at fixed positive pairs, will reducing the gap from 0.107 to 0.011 already let two trained observers disagree as much as they could at a tie?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

worlds = [("wide", WIDE_TILT), ("narrow", NARROW_TILT), ("tied", TIED_TILT)]
fit = t.arange(N_STATES) % 2 == 0  # fit the rotation on the even states, score on the odd ones
agreement = {}
print(f"{'world':<7} {'gap':>6}   {'trained loss':>12} {'2*(1 - mu_1)':>13}   {'worst pair':>10} {'worst vs closed form':>21}")
for name, tilt in worlds:
    Pi_w = utils.ring_world(tilt)
    p_w = validate_positive_kernel(Pi_w)
    observers = [utils.train_jepa(Pi_w, 1, seed, population_prediction_loss) for seed in range(6)]
    closed, mu_w = spectral_embedding(Pi_w, 1)
    pairs = [heldout_misalignment(observers[i], observers[j], p_w, fit) for i in range(6) for j in range(i + 1, 6)]
    versus_closed = [heldout_misalignment(closed, observer, p_w, fit) for observer in observers]
    agreement[f"{name} (gap {utils.describe_world(Pi_w, 1)['eigengap']:.3f})"] = {"trained": pairs, "closed form": versus_closed}
    losses = [float(population_prediction_loss(obs, obs, Pi_w)) for obs in observers]
    optimum = float(2 * (1 - mu_w[1]))
    assert max(abs(value - optimum) for value in losses) < 1e-6, "Check the loss and its gradient before comparing optima."
    loss = losses[0]
    print(f"{name:<7} {utils.describe_world(Pi_w, 1)['eigengap']:>6.3f}   {loss:>12.4f} {float(2 * (1 - mu_w[1])):>13.4f}   {max(pairs):>10.4f} {max(versus_closed):>21.4f}")
utils.plot_independent_observers(agreement)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/independent_observers.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">world      gap   trained loss  2*(1 - mu_1)   worst pair  worst vs closed form
wide     0.107         0.1071        0.1071       0.0000                0.0000
narrow   0.011         0.2036        0.2036       0.0000                0.0000
tied     0.000         0.2143        0.2143       1.2415                1.3799</pre>

In the wide and narrow worlds every dot is at 0 to four decimals. In the tied world the dots are spread out, from about 0.1 up to 1.4.

</details>

Could the worst tied pair just be a failed optimisation?

<details><summary>Answer</summary>

Every trained loss is within $10^{-6}$ of the spectral minimum. The wide and narrow pairs agree to four decimal places, but the worst tied pair differs by 1.2415 even after choosing the sign.
A small *positive* gap still picks out one line at the exact minimum. At a tie, distinct lines can attain the same score. Numerical agreement in loss is evidence, while the proof in Step 4 tells us what exact optima can do.

The tied closed form is one choice of line. Your eigensolver may pick a different one, so the 1.3799 in that column can change. Compare the trained pairs directly as well.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What Theorem 1 assumes

Here is the paper's setting and how the spectral example meets it. Each row is a place where the argument can fail.

| Assumption | What it means here | What breaks it |
|---|---|---|
| Finite world | $S$ states, so $\Pi$ is a matrix | continuous scenes (we can only sample them) |
| Injective renderings | each observation shows one state | an observer that can't tell two states apart (a lossy view) |
| Shared symmetric positives and marginal | both observers see the same $\Pi$ and the same $p$ | different data, different pairs, different sampling |
| Population minimisers | an embedding that attains the exact population minimum | finite data, finite training, optimisation error |
| Identity predictor | no predictor between the two views | a learned or action-conditioned predictor |
| Rotation-unique solution | an eigengap $\mu_k > \mu_{k+1}$, so the minimiser is unique up to rotation | a tie in the spectrum at the cut |

We'll vary the positive pairs and the information in a rendering, and compare the results across gaps. The world stays finite and the predictor stays the identity. Part 1's numerical optimisation is a check against the population minimum.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A positive-pair kernel $\Pi$ is a weighted graph over states. With a whitening constraint and an identity predictor, a JEPA's best embedding is the top non-constant eigenvectors of $K = D^{-1/2}\Pi D^{-1/2}$, divided by $\sqrt{p}$.
- It is unique up to a rotation exactly when there is an eigengap at the cut. Two observers with the same $\Pi$ then agree after a weighted Procrustes fit.
- Without the whitening, the minimiser of the loss is the collapsed embedding.
- Our six runs agree up to a sign in both gapped worlds. At a tie the same loss can hide different embeddings.
- What happens if the positives themselves change?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ When the positives change
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The paper's bound, Eq. 3

The narrow world survived six independent starts. Could two observers still disagree if they learn from *slightly different* pair tables?

A change in the table has to compete with the advantage of the last direction we kept over the first one we threw away. Picture two directions scoring 0.90 and 0.89. Reversing their order takes less than if they score 0.90 and 0.30.
Theorem 2 makes this intuition quantitative. We'll measure a root-mean-square (RMS) error after fitting a rotation on **all** states and scoring those same states. This differs from Part 1's held-out score.

Write $K_1, K_2$ for the two observers' normalised pair operators (same marginal $p$), $\Phi_1, \Phi_2$ for their $k$-dimensional spectral embeddings, and $\delta = \mu_k - \mu_{k+1}$ for the eigengap of $K_2$ just below the kept modes (indexing from $\mu_0 = 1$, as above). Then

$$\min_{Q \in O(k)} \Big(\mathbb{E}_{z\sim p}\,\big\|\Phi_1(z) - Q\,\Phi_2(z)\big\|^2\Big)^{1/2} \;\le\; \frac{2\sqrt{2}}{\delta}\,\min\Big(\sqrt{k}\,\|K_1 - K_2\|_2,\ \|K_1 - K_2\|_F\Big).$$

The left side is the **p-weighted RMS misalignment after the best rotation**, in the units of the whitened embeddings. The right side is the bound: the spectral norm $\|\cdot\|_2$ (largest singular value) and the Frobenius norm $\|\cdot\|_F$ of the difference of the two kernels, divided by the gap.
**Where it comes from.** Write $E = K_1 - K_2$. The shared $p$ lets us restrict both matrices to the same subspace perpendicular to $\sqrt p$. In this subspace $U_1$ and $U_2$ from Step 2 are top-$k$ frames for the two operators.
The Davis–Kahan result used in the paper's [Appendix A](https://arxiv.org/pdf/2610.39302#page=20) bounds the Euclidean norm of the sines of the principal angles by $2\min(\sqrt{k}\|E\|_2,\|E\|_F)/\delta$. For each angle $\theta\in[0,\pi/2]$, the corresponding distance after alignment is $2\sin(\theta/2)\le\sqrt{2}\sin\theta$. Taking the root sum of squares gives Eq. 3.

The measurement is symmetric under swapping observers. The bound can change! It takes the gap of **$K_2$**. A tie in $K_1$ is allowed. A tie at the cut in $K_2$ makes this version unavailable, though you could swap the inputs if $K_1$ has a gap.

'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - when does the ceiling tell you anything? (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Prove that the left side of Eq. 3 never exceeds $\sqrt{2k}$, even without looking at the kernels. Then try to break that claim by fitting on only some states. Take four equally likely states and two one-dimensional embeddings

$$x=(1,-1,1,-1),\qquad y=(1,-1,-1,1).$$

Check whitening. Which sign fits the first two states? What RMS do you get on the other two? Reconcile the answers with the grey line you'll see later.

<details><summary>Hint</summary>

Expand the square. Compare any orthogonal $Q$ with $-Q$. What happens to the cross term? For the example check the mean of each vector and of its square.

</details>

<details><summary>Solution</summary>

On the full population each embedding contributes $k$ to the expected squared norm. The cross term changes sign when you replace $Q$ by $-Q$, so at least one choice gives a squared error at most $2k$. Optimising can only help.

Both vectors have mean 0 and mean square 1. The first two entries choose sign $+1$. On the other two the differences are $2$ and $-2$, giving RMS $2>\sqrt{2}$. Over all four states either sign gives $\sqrt{(0+0+4+4)/4}=\sqrt{2}$. The ceiling applies to the all-state optimum. A bound above it adds no information.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - misalignment and the bound

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Implement `misalignment_and_bound(Pi1, Pi2, k)`, which returns `(error, bound)`: the left and right sides of Eq. 3 for two observers of one world.

- Validate both kernels. Eq. 3 needs the same state set and exactly the same marginal $p$. Raise a `ValueError` for a mismatch. Allow only float64 roundoff in the marginals, using relative tolerance `1e-12` and absolute tolerance `0`. Also require `1 <= k <= S - 2`, so that $\mu_{k+1}$ exists.
- Embed both with `spectral_embedding`, fit `Q` with `weighted_procrustes(Phi1, Phi2, p)`, and take the $p$-weighted RMS of `Phi1 - Phi2 @ Q.T`.
- $\delta$ is `mu2[k] - mu2[k + 1]`, from `Pi2`'s eigenvalues (with `mu2[0] = 1`). If $\delta\le 10^{-12}$, return `inf`. A true tie makes Eq. 3 unavailable and we treat gaps this small as unresolved in float64.
- The norms are of `normalized_pair_operator(Pi1) - normalized_pair_operator(Pi2)`: `t.linalg.matrix_norm(diff, 2)` and `t.linalg.matrix_norm(diff, "fro")`.

The tests use a generalised eigenproblem as an independent check, relabel the states and try 300 random worlds with 8 to 39 states and `k` from 1 to 5. We reweight entries of a dense table and restore its marginals. [Figure 2 in the paper](https://arxiv.org/pdf/2610.39302#page=4) mixes kernels and includes clustered worlds, so the two maxima needn't match.
**Why a relative tolerance?** A state with probability $10^{-10}$ in one world and $9\times10^{-10}$ in another would pass an absolute check at $10^{-9}$. But its weight grew ninefold and the factor $1/\sqrt{p}$ dropped by a factor of three. With different marginals even the constant directions $\sqrt{p}$ can differ, so the common subspace used in the proof is gone.

<details><summary>Hint</summary>

Sum squared differences over coordinates before weighting each state. How does the RMS differ from a mean over all tensor entries? Check which kernel supplies the gap if your error agrees but the bound differs.

</details>

<details><summary>Expected output</summary>

All tests in `test_misalignment_and_bound` passed!
All tests in `test_bound_on_random_worlds` passed! (largest misalignment / bound = 0.163)

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def misalignment_and_bound(Pi1: Tensor, Pi2: Tensor, k: int) -> tuple[float, float]:
    """Measured misalignment and Eq. 3's bound for two observers of one world.

    Returns `(min_Q (E_p |Phi1 - Q Phi2|^2)^{1/2}, 2 sqrt(2) / delta * min(sqrt(k) |K1 - K2|_2, |K1 - K2|_F))`, with
    `delta = mu_k - mu_{k+1}` of `K2`. Return `inf` for `delta <= 1e-12`. Raises ValueError if the kernels differ in marginal.
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    p1, p2 = validate_positive_kernel(Pi1), validate_positive_kernel(Pi2)
    if p1.shape != p2.shape:
        raise ValueError("Eq. 3 compares the same states")
    if not t.allclose(p1, p2, atol=0, rtol=1e-12):
        raise ValueError("Eq. 3 needs Pi1 and Pi2 to have the same marginal p")
    n = Pi1.shape[0]
    if not 1 <= k <= n - 2:
        raise ValueError(f"need 1 <= k <= {n - 2} so that mu_(k+1) exists, got k = {k}")
    Phi1, _ = spectral_embedding(Pi1, k)
    Phi2, mu2 = spectral_embedding(Pi2, k)
    Q = weighted_procrustes(Phi1, Phi2, p1)
    misalignment = (p1 * (Phi1 - Phi2 @ Q.T).square().sum(1)).sum().sqrt()
    delta = float(mu2[k] - mu2[k + 1])
    diff = normalized_pair_operator(Pi1) - normalized_pair_operator(Pi2)
    norm = min(math.sqrt(k) * float(t.linalg.matrix_norm(diff, 2)), float(t.linalg.matrix_norm(diff, "fro")))
    bound = 2 * math.sqrt(2) / delta * norm if delta > 1e-12 else float("inf")
    return float(misalignment), bound
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_misalignment_and_bound(misalignment_and_bound)
    tests.test_bound_on_random_worlds(misalignment_and_bound)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Nudge the positives: gap against tie

Three versions of the ring world. They differ only in how much more strongly A-B and C-D are joined than B-C and D-A, which sets the eigengap of the top non-constant mode:
**0.107** (wide), **0.011** (narrow), and **0** (tied: the two splits AB | CD and BC | DA are equally good, so the top two non-constant eigenvalues are equal).
Observer 1 uses the ring as built. For observer 2, add a symmetric perturbation whose largest absolute entry is ε, clip negative entries, then rescale to restore the shared marginal. **ε refers to the change before clipping and rescaling.** The gap printed at left describes the original ring. The bound uses the perturbed copy's gap.

We'll reuse one pattern in every row. Seed 203 was selected from 0–1499 to resemble an earlier example. Treat it as an illustration. We'll check how typical it is separately.

**Make a prediction first:** if ε shrinks from 0.001 to 0.0001, which of the three worlds will show the biggest drop in RMS error?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

noise = utils.marginal_preserving_noise(N_STATES)  # one fixed draw: the same nudge pattern for every world
worlds = [("wide", WIDE_TILT), ("narrow", NARROW_TILT), ("tied", TIED_TILT)]
break_rows = {}
print(f"{'world':<7} {'gap':>6}   " + "   ".join(f"eps = {eps:<6}" for eps in EPSILONS) + "      (misalignment, Eq. 3 bound)")
for name, tilt in worlds:
    Pi1 = utils.ring_world(tilt)
    gap = utils.describe_world(Pi1, 1)["eigengap"]
    results = [misalignment_and_bound(Pi1, utils.perturb_positives(Pi1, eps, noise), 1) for eps in EPSILONS]
    break_rows[f"{name} (gap {gap:.3f})"] = [err for err, _ in results]
    print(f"{name:<7} {gap:>6.3f}   " + "   ".join(f"{err:5.3f} ({bound:6.2f})" for err, bound in results))
utils.plot_break_table(break_rows, [f"eps = {eps}" for eps in EPSILONS])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/break_table.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">world      gap   eps = 0.0001   eps = 0.001    eps = 0.003       (misalignment, Eq. 3 bound)
wide     0.107   0.004 (  0.13)   0.053 (  1.53)   0.217 (  8.02)
narrow   0.011   0.006 (  1.47)   0.276 ( 70.55)   1.224 ( 66.54)
tied     0.000   0.736 ( 13.82)   0.710 ( 16.60)   0.655 ( 32.34)</pre>

</details>

Why can the row labelled “tied” have a finite bound?

<details><summary>Answer</summary>

In the displayed run the narrow world's error falls from 0.276 to 0.006, the largest drop on this draw. The wide world's falls from 0.053 to 0.004. At the tie the error even rises slightly, from 0.710 to 0.736.
A tiny change can select a different line in the tied plane. It could also select one close to the original. The original line itself depends on the eigensolver.
Even switching from multiplication by inverse square roots to division by square roots can change the rounding and select a different optimal line. For example, we saw 0.821 instead of 0.710 at ε = 0.001 with that change alone. Check the loss and gap before treating a different tied row as a bug.

The perturbed $K_2$ has a positive gap in all these runs. That's why a finite bound appears even in the bottom row. At ε = 0.0001 it is 13.82, well above the universal ceiling $\sqrt{2}$. Only the top-left entry gives a stronger guarantee than that ceiling.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A lossy rendering, and no whitening

Let's break injectivity. Observer 2 can no longer tell two states apart. We merge state 0 with another state, either in its own group (state 1) or in a group on the other side of the kept split AB | CD (state 12).
Observer 2's embedding is then repeated on the two merged states, and we measure the misalignment against observer 1 on all 24 states, weighted by $p$.
To compare kernels of the same size, `lift_merged_kernel` redistributes the merged mass over the original states in proportion to $p$. This adds a zero eigenvalue for the contrast the merge erased. The leading mode here has positive eigenvalue, so lifting the kernel gives the same embedding as copying the merged row back onto both states.

One complication is that the two merges can move the kernel by different amounts. To control for distance, call the original table $A$ and the two lifted tables $B$ (within A's group) and $C$ (across the split). Mix a fraction $\alpha$ of $C$ into $A$. With a shared marginal the map $\Pi\mapsto K$ is linear, so

$$\|K_{(1-\alpha)A+\alpha C}-K_A\|_F=\alpha\|K_C-K_A\|_F.$$

We can give this mixture **exactly the same distance** from the original as the within-group merge. We'll also compare the whitened and collapsed embeddings at both dimensions.

**Make a prediction first:** will the two changes at equal Frobenius distance give the same error?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def kernel_distance(Pi1: Tensor, Pi2: Tensor) -> float:
    """||K1 - K2||_F of the two observers' normalised pair operators."""
    return float(t.linalg.matrix_norm(normalized_pair_operator(Pi1) - normalized_pair_operator(Pi2), "fro"))
Pi = utils.ring_world(WIDE_TILT)
p = Pi.sum(1)
lifted_merges = {}
for name, other in [("merge states 0 and 1 (same group A)", 1), ("merge states 0 and 12 (across the kept split)", 12)]:
    merged, index = utils.merge_states(Pi, 0, other)
    lifted = utils.lift_merged_kernel(merged, index, p)
    err, bound = misalignment_and_bound(Pi, lifted, 1)
    lifted_merges[other] = lifted
    print(f"{name}: misalignment {err:.3f}, ||K1 - K2||_F = {kernel_distance(Pi, lifted):.6f}, Eq. 3 bound {bound:.2f}")
within, across = lifted_merges[1], lifted_merges[12]
alpha = kernel_distance(Pi, within) / kernel_distance(Pi, across)
matched = (1 - alpha) * Pi + alpha * across
matched_error, matched_bound = misalignment_and_bound(Pi, matched, 1)
matched_distance = kernel_distance(Pi, matched)
assert math.isclose(matched_distance, kernel_distance(Pi, within), rel_tol=1e-10)
print(f"mix {alpha:.3f} across: misalignment {matched_error:.3f}, ||K1 - K2||_F = {matched_distance:.6f}, Eq. 3 bound {matched_bound:.2f}")
for k in (1, 2):
    Phi, mu = spectral_embedding(Pi, k)
    print(f"k = {k}: loss at the spectral embedding {float(population_prediction_loss(Phi, Phi, Pi)):.4f}, "
          f"at the collapsed embedding {float(population_prediction_loss(t.zeros(N_STATES, k), t.zeros(N_STATES, k), Pi)):.4f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">merge states 0 and 1 (same group A): misalignment 0.000, ||K1 - K2||_F = 0.178571, Eq. 3 bound 4.71
merge states 0 and 12 (across the kept split): misalignment 0.557, ||K1 - K2||_F = 0.565539, Eq. 3 bound 9.45
mix 0.316 across: misalignment 0.352, ||K1 - K2||_F = 0.178571, Eq. 3 bound 2.73
k = 1: loss at the spectral embedding 0.1071, at the collapsed embedding 0.0000
k = 2: loss at the spectral embedding 0.4286, at the collapsed embedding 0.0000</pre>

</details>

Which result rules out using kernel distance alone to predict the error?

<details><summary>Answer</summary>

Merging two states of the same group changes nothing the first mode can see: misalignment 0.000. Merging across the split gives 0.557, a large misalignment from changing one pair of states out of 24. A lossy rendering matters when the states it confuses are ones the kept modes separate.
Compare the first and third rows. At the same distance of 0.178571, the within-group merge has zero error but the partial cross-split change gives 0.352. **Direction matters.** We matched the Frobenius distance only. The spectral norm and the second kernel's gap can both change, so the two bounds can differ.

And the collapsed embedding has loss 0, below the spectral minimum at both `k`. A JEPA with this loss and no whitening (or other anti-collapse term) would be free to collapse.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## When is Eq. 3 informative?

Now the bound against the measurement. For each of the three worlds we sweep ε over a log grid, from 0.00001 to 0.003, compute the distance $\|K_1 - K_2\|_F$ between the two observers' kernels, and plot the measured misalignment next to Eq. 3's bound.
The star and diamond mark the two lifted merges. The triangle marks the mixture at the same distance as the star.
The grey line is $\sqrt{2k}$: anything above it can't be reached, so a bound above it is vacuous. The tied world is our control. Its perturbed copy supplies the gap, just as in the table.

**Make a prediction first:** how far left on the plot will you have to go before the narrow world's guarantee beats the grey line?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

eps_grid = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]
sweeps = {}
for label, tilt in [("gap 0.107", WIDE_TILT), ("gap 0.011", NARROW_TILT), ("tied (gap 0)", TIED_TILT)]:
    Pi1 = utils.ring_world(tilt)
    sweep = {"norm": [], "error": [], "bound": []}
    for eps in eps_grid:
        Pi2 = utils.perturb_positives(Pi1, eps, noise)
        err, bound = misalignment_and_bound(Pi1, Pi2, 1)
        sweep["norm"].append(kernel_distance(Pi1, Pi2))
        sweep["error"].append(err)
        sweep["bound"].append(bound)
        print(f"{label:<13} eps = {eps:<7} ||K1 - K2||_F = {sweep['norm'][-1]:.5f}   misalignment {err:.4f}   Eq. 3 bound {bound:8.3f}")
    sweeps[label] = sweep

Pi = utils.ring_world(WIDE_TILT)
marked = {}
for label, other in [("merge in A (zero)", 1), ("merge across split", 12)]:
    merged, index = utils.merge_states(Pi, 0, other)
    lifted = utils.lift_merged_kernel(merged, index, Pi.sum(1))
    err, _ = misalignment_and_bound(Pi, lifted, 1)
    marked[label] = (kernel_distance(Pi, lifted), max(err, 1e-6))  # a misalignment of 0 can't sit on a log axis: drawn at 1e-6
marked["partial cross-split mixture"] = (matched_distance, matched_error)
utils.plot_signature(sweeps, marked)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/signature.png" width="750">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">gap 0.107     eps = 1e-05   ||K1 - K2||_F = 0.00127   misalignment 0.0004   Eq. 3 bound    0.013
gap 0.107     eps = 3e-05   ||K1 - K2||_F = 0.00382   misalignment 0.0011   Eq. 3 bound    0.040
gap 0.107     eps = 0.0001  ||K1 - K2||_F = 0.01272   misalignment 0.0036   Eq. 3 bound    0.135
gap 0.107     eps = 0.0003  ||K1 - K2||_F = 0.03802   misalignment 0.0109   Eq. 3 bound    0.411
gap 0.107     eps = 0.001   ||K1 - K2||_F = 0.12296   misalignment 0.0533   Eq. 3 bound    1.532
gap 0.107     eps = 0.003   ||K1 - K2||_F = 0.33792   misalignment 0.2171   Eq. 3 bound    8.023
gap 0.011     eps = 1e-05   ||K1 - K2||_F = 0.00127   misalignment 0.0006   Eq. 3 bound    0.135
gap 0.011     eps = 3e-05   ||K1 - K2||_F = 0.00382   misalignment 0.0017   Eq. 3 bound    0.412
gap 0.011     eps = 0.0001  ||K1 - K2||_F = 0.01271   misalignment 0.0058   Eq. 3 bound    1.475
gap 0.011     eps = 0.0003  ||K1 - K2||_F = 0.03798   misalignment 0.0204   Eq. 3 bound    5.597
gap 0.011     eps = 0.001   ||K1 - K2||_F = 0.12321   misalignment 0.2760   Eq. 3 bound   70.547
gap 0.011     eps = 0.003   ||K1 - K2||_F = 0.33575   misalignment 1.2240   Eq. 3 bound   66.542
tied (gap 0)  eps = 1e-05   ||K1 - K2||_F = 0.00127   misalignment 0.7373   Eq. 3 bound   13.781
tied (gap 0)  eps = 3e-05   ||K1 - K2||_F = 0.00382   misalignment 0.7370   Eq. 3 bound   13.789
tied (gap 0)  eps = 0.0001  ||K1 - K2||_F = 0.01271   misalignment 0.7359   Eq. 3 bound   13.815
tied (gap 0)  eps = 0.0003  ||K1 - K2||_F = 0.03797   misalignment 0.7329   Eq. 3 bound   13.894
tied (gap 0)  eps = 0.001   ||K1 - K2||_F = 0.12304   misalignment 0.7098   Eq. 3 bound   16.604
tied (gap 0)  eps = 0.003   ||K1 - K2||_F = 0.33575   misalignment 0.6549   Eq. 3 bound   32.343</pre>

</details>

Why are the narrow world's last two dotted points almost level even as the measured error rises?

<details><summary>Answer</summary>

The horizontal axis measures Frobenius distance. At $k=1$ the bound uses the **spectral** norm, and its denominator also changes as the second kernel moves. There is no reason to expect a straight line. The narrow world's bound even falls from 70.547 to 66.542 while the error grows from 0.276 to 1.224.

On this grid the last informative point is ε = 0.0003 for the wide ring and ε = 0.00003 for the narrow one. None of the dotted points for the tied ring beats $\sqrt{2}$. The measured errors still obey Eq. 3. In the 300 other random worlds, the largest error was about 16.3% of its bound.

The star for the merge in A represents zero, drawn at $10^{-6}$ on the log scale. Directly above it, the triangle gives 0.352 at the same distance. The diamond for the full cross-split merge gives 0.557 at kernel distance 0.566.
Our largest wide-ring nudge reaches only 0.338 on the horizontal axis, so these points can't tell you which intervention would do more damage at equal distance.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - predict a gap, then measure it

Change the tilt in the ring from 0.5 to 0.3. What would you expect to happen to the gap and the error? Keep the pattern fixed as you change the tilt.

```python
ring = utils.ring_world(0.3)
pattern = utils.marginal_preserving_noise(N_STATES)
print(utils.describe_world(ring, 1))
print(misalignment_and_bound(ring, utils.perturb_positives(ring, 1e-3, pattern), 1))
```

<details><summary>Answer</summary>

The original gap falls to 0.0643, and the error moves from 0.0533 to 0.0568. Try a different pattern. Does the smaller gap always mean a larger observed error?

</details>

## Summary of 2️⃣

- Eq. 3 says misalignment is at most $\frac{2\sqrt{2}}{\delta}\min(\sqrt{k}\|K_1-K_2\|_2, \|K_1-K_2\|_F)$, with $\delta$ the gap of $K_2$ and the expectation weighted by $p$. It held on every random world we tried, at a small fraction of its value.
- At the same positive gap, a small enough mismatch gives a useful guarantee. At a tie in the original ring, shrinking this nudge barely changed the observed error.
- Merging states on opposite sides of the retained split changed the first mode. A merge within A preserved it despite a nonzero kernel distance.
- These examples suggest a new question. What distinction will the observer keep if the views share a detail we *don't* want it to learn?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Good views, bad views, and transfer
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Nuisance in the views

The ring makes nearby houses predictable from one another. But what if every photo has a coloured border, and the two members of a positive pair often have the same colour? Would an observer spend a scarce embedding direction on the border?

Draw the two **states** from the ring table as before. They are distinct. Independently of those states, draw a uniform colour from four choices for the first observation. With probability `shared` copy it to the second observation, otherwise draw again independently. Even at `shared = 0` the colours sometimes agree by chance.

There are now $24\times 4=96$ observations. For observations $(z,c)$ and $(z',c')$, the pair probability is $\Pi[z,z']\,((1-s)/16+s\,\mathbf{1}_{c=c'}/4)$, where $s$ is `shared`. A good view for our purposes makes the colour useless for prediction.

How well can you reconstruct each row of the embedding from *just* its colour? Replace each row with its colour's mean, and see how much variation survives. Define the **nuisance share** of an embedding as the fraction of its $p$-weighted variance explained by the nuisance label:
$R^2(\text{label}) = \sum_c P(c)\,\|\mathbb{E}_p[\Phi \mid \text{label} = c]\|^2 \,/\, \mathbb{E}_p\|\Phi\|^2$, summed over embedding dimensions, with $\mathbb{E}_p\Phi = 0$. An orthogonal change of basis preserves this ratio. Compute it again grouping by house. The shares needn't exhaust the variance. An interaction between house and colour can hide from either label alone.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the nuisance share

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `nuisance_share(Phi, nuisance_labels, state_labels, p)`, which returns `(R2 on the nuisance, R2 on the state)` for an embedding `Phi` of shape `[N, k]`, integer label tensors of shape `[N]`, and marginal `p`.
Assume every weight is positive. Normalise `p` to sum to 1, subtract the $p$-weighted mean of `Phi`, and take the ratio from the formula above, summed over all dimensions of `Phi` at once. Raise `ValueError` for a constant embedding. Its total variance is zero, so neither share is defined.

<details><summary>Hint</summary>

Think of the prediction you would make using only a single label. How should the size of that label's group affect both the prediction and its contribution to the numerator?

</details>

<details><summary>Expected output</summary>

All tests in `test_nuisance_share` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def nuisance_share(Phi: Tensor, nuisance_labels: Tensor, state_labels: Tensor, p: Tensor) -> tuple[float, float]:
    """R^2 of the embedding on the nuisance and on the state: the share of its p-weighted variance explained by each label.

    Both use weighted, centred variation, summed over all coordinates. Reject constant embeddings.
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if (Phi == Phi[0]).all():
        raise ValueError("A constant embedding has no variance to explain.")
    Phi, p = Phi.double(), p.double() / p.sum()
    Phi = Phi - (p[:, None] * Phi).sum(0)
    total = (p[:, None] * Phi.square()).sum()

    def share(labels: Tensor) -> float:
        between = Phi.new_zeros(())
        for c in labels.unique():
            m = labels == c
            mean = (p[m, None] * Phi[m]).sum(0) / p[m].sum()
            between = between + p[m].sum() * mean.square().sum()
        return float(between / total)

    return share(nuisance_labels), share(state_labels)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_nuisance_share(nuisance_share)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the wide-gap world with four nuisance values per state, embedded in `k = 3` dimensions, at three levels of sharing. We print the top four eigenvalues of $K$ (after the constant one) and the nuisance and state shares.
A fully shared nuisance (`shared = 1`) would disconnect the graph, and `spectral_embedding` would raise, so the last row uses 0.99.

**Make a prediction first:** at `shared = 0.8`, how many of the three directions will encode the colour?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

Pi_state = utils.ring_world(WIDE_TILT)
for shared in (0.0, 0.8, 0.99):
    Pi, state, nuisance = utils.nuisance_world(Pi_state, 4, shared)
    Phi, mu = spectral_embedding(Pi, 3)
    nuisance_r2, state_r2 = nuisance_share(Phi, nuisance, state, Pi.sum(1))
    print(f"shared = {shared:<4}: eigenvalues mu_1..mu_4 = {[round(float(m), 3) for m in mu[1:5]]}; "
          f"share on nuisance {nuisance_r2:.3f}, on state {state_r2:.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">shared = 0.0 : eigenvalues mu_1..mu_4 = [0.946, 0.839, 0.786, 0.0]; share on nuisance 0.000, on state 1.000
shared = 0.8 : eigenvalues mu_1..mu_4 = [0.946, 0.839, 0.8, 0.8]; share on nuisance 0.333, on state 0.667
shared = 0.99: eigenvalues mu_1..mu_4 = [0.99, 0.99, 0.99, 0.946]; share on nuisance 1.000, on state 0.000</pre>

</details>

Why does copying a colour 80% of the time give a share of just one third?

<details><summary>Answer</summary>

Take any centred colour score. On a copied pair its expected score is the first score, on a fresh draw it is zero. So averaging over a partner multiplies the first score by $s$. Four colours give three independent centred contrasts with this same eigenvalue. The joint operator is a tensor product, so its eigenvalues are products of a ring eigenvalue with either $1$ or $s$.

At $s=0$ the top three non-constant modes are all ring modes. At $s=0.8$ the colour contrasts beat 0.786 but lose to 0.839 and 0.946. One gets in, and whitening gives each kept direction one third of the variance. **Which** colour contrast gets in is ambiguous because of the tie. At $s=0.99$ all three get in and the state share is zero.

In the first row the state explains all the embedding variance. You still couldn't identify every house from those three group-level directions. The direction of that prediction matters.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Transporting an edit

If two observers agree up to a rotation, a direction in one is a direction in the other, once we know the rotation. Take an **edit** in observer 1's embedding, the vector from state $a$ to state $b$, $\Phi_1(b) - \Phi_1(a)$, meaning "turn $a$ into $b$".
Observer 2 has no idea what $\Phi_1$'s coordinates are. But if both observers see a handful of **anchor** states, we can fit the rotation on those alone, rotate the edit by it, and add it to observer 2's embedding of $a$.
Does it land on $b$?

This world is a random 30-state world, with a target observer whose positives are reweighted by $\exp(\sigma \cdot \text{noise})$, and `k = 3`. At σ = 0 the tables match, while increasing σ strengthens the reweighting.
We fit on eight random anchor states and score every ordered edit between distinct non-anchors. That's $22\times21=462$ edits per world. These edits share the same states and fitted map.
The score is an exact oracle: add the transported edit to the target's embedding of the start state, find the nearest of the 30 states, and count how often it is the true goal.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - transport an edit

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement two functions.

`transport_edit(Phi_src, Phi_tgt, anchors, edit_src, p)`: fit the weighted Procrustes map on the anchor states only (`Phi_tgt[anchors] ~ Phi_src[anchors] @ Q.T`, weights `p[anchors]`) and return the edits rotated by it.
`edit_src` is `[m, k]` or `[k]`. Here `anchors` is a one-dimensional tensor of integer indices. Raise a `ValueError` if there are fewer anchors than dimensions `k`: that can't fix a rotation.
Even with enough anchors, exact recovery in the shared world requires that their rows span the space ([Proposition 2](https://arxiv.org/pdf/2610.39302#page=4)). Assume full rank in these trials. Fitting on every state would leak the states you are scored on.

`edit_landing_accuracy(Phi_tgt, start, goal, edit_tgt)`: the fraction of edits for which the nearest target state (Euclidean) to `Phi_tgt[start] + edit_tgt` is `goal`.

<details><summary>Hint</summary>

Which of the two arguments to your Procrustes function is the destination? When you look for the closest state, keep the full target table as the candidate set, including the anchors.

</details>

<details><summary>Expected output</summary>

All tests in `test_transport_edit` passed!
All tests in `test_edit_landing_accuracy` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def transport_edit(Phi_src: Tensor, Phi_tgt: Tensor, anchors: Tensor, edit_src: Tensor, p: Tensor) -> Tensor:
    """Carry an edit of the source embedding into the target's coordinates, through a rotation fitted on the anchors only."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    k = Phi_src.shape[1]
    if len(anchors) < k:
        raise ValueError(f"need at least k = {k} anchor states to fix a rotation, got {len(anchors)}")
    Q = weighted_procrustes(Phi_tgt[anchors], Phi_src[anchors], p[anchors])
    return edit_src.double() @ Q.T
    # END SOLUTION


def edit_landing_accuracy(Phi_tgt: Tensor, start: Tensor, goal: Tensor, edit_tgt: Tensor) -> float:
    """The exact state oracle: the fraction of edits whose start embedding plus edit has the goal as its nearest state."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    landed = Phi_tgt[start].double() + edit_tgt.double()
    nearest = t.cdist(landed, Phi_tgt.double()).argmin(1)
    return float((nearest == goal).double().mean())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_transport_edit(transport_edit)
    tests.test_edit_landing_accuracy(edit_landing_accuracy)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - does the pairing really matter?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

If the target is just a rotated copy, a few anchors could be enough. But maybe many directions of the right length would hit the goal, or the choice of anchor pairing hardly matters. Write the comparison that could expose those explanations.

Implement `compare_transport` for two embeddings of shape `[n, k]` with weights `p`. Use `utils.edit_pairs(n, anchors)` for the ordered start and goal indices. The rows of `directions` correspond to those edits in that order and contain nonzero random vectors.
Both anchor tensors are one-dimensional arrays of state indices. Return four fractions as a dictionary using these keys.

| Key | What to add to each target start |
|---|---|
| `real map` | The source goal minus source start, transported through the fit on matching anchors |
| `shuffled anchors` | The same edit transported after pairing source `anchors[i]` with target `shuffled_anchors[i]` |
| `random edit` | The supplied direction, rescaled to the length of that source edit and transported through the real fit |
| `untransported` | The unchanged source edit |

Score **all four** against the original target table. A random permutation may leave some matches intact. Keep them. Don't modify the inputs.

<details><summary>Hint</summary>

Which argument should you copy before shuffling rows? Try drawing arrows from the original source anchors to the permuted target anchors. For the length control, each edit gets its own radius. Which axis holds the components of a single direction?

</details>

<details><summary>Expected output</summary>

All tests in `test_compare_transport` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def compare_transport(
    Phi_src: Tensor, Phi_tgt: Tensor, p: Tensor, anchors: Tensor, shuffled_anchors: Tensor, directions: Tensor
) -> dict[str, float]:
    """Score the same ordered non-anchor edits with a real fit, shuffled fit, length control and no map."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    start, goal = utils.edit_pairs(len(p), anchors)
    edit = Phi_src[goal] - Phi_src[start]
    shuffled = Phi_tgt.clone()
    shuffled[anchors] = Phi_tgt[shuffled_anchors]
    random_edit = directions / directions.norm(dim=-1, keepdim=True) * edit.norm(dim=-1, keepdim=True)
    candidates = {
        "real map": transport_edit(Phi_src, Phi_tgt, anchors, edit, p),
        "shuffled anchors": transport_edit(Phi_src, shuffled, anchors, edit, p),
        "random edit": transport_edit(Phi_src, Phi_tgt, anchors, random_edit, p),
        "untransported": edit,
    }
    return {name: edit_landing_accuracy(Phi_tgt, start, goal, candidate) for name, candidate in candidates.items()}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_compare_transport(compare_transport)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Before averaging, follow one edit. Use the same seed and anchor set in two worlds. At σ = 0.2 the target's positive pairs have changed. The true answer is still state 2.

**Make a prediction first:** will the nearest target state stay the same?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def transport_inputs(seed: int, sigma: float, k: int = 3, n_anchors: int = 8):
    """Keep the anchor set and random coordinates paired across changes to sigma."""
    Pi1, Pi2 = utils.edit_world_pair(seed, 30, sigma)
    Phi_src, _ = spectral_embedding(Pi1, k)
    Phi_tgt, _ = spectral_embedding(Pi2, k)
    generator = make_generator(seed + 1)
    Phi_tgt = Phi_tgt @ utils.random_rotation(k, generator)
    anchors = t.randperm(30, generator=generator)[:n_anchors]
    return Phi_src, Phi_tgt, Pi1.sum(1), anchors, generator
# Trace one edit from seed 0. Neither state 1 nor state 2 is an anchor.
for sigma in (0.0, 0.2):
    src, tgt, p, anchors, _ = transport_inputs(0, sigma)
    landed = tgt[1] + transport_edit(src, tgt, anchors, src[2] - src[1], p)
    nearest = (tgt - landed).norm(dim=1).argmin()
    print(f"sigma = {sigma}, edit 1 -> 2, nearest target state = {nearest.item()}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">sigma = 0.0, edit 1 -&gt; 2, nearest target state = 2
sigma = 0.2, edit 1 -&gt; 2, nearest target state = 27</pre>

</details>

What does one missed goal tell you about the rest of the table?

<details><summary>Answer</summary>

It rules out perfect recovery for this world at σ = 0.2. It can't tell us whether most edits still work or whether the pairing helped. Now compare all 462 edits within each world, then average the fractions across ten worlds (seeds 0 to 9).

</details>

The cell also runs a separate check on eight worlds at σ = 0.05 using embeddings from a generalised eigenproblem.

**Make a prediction first:** at σ = 0.2, which control will come closest to the real fit?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def transport_trial(seed: int, sigma: float, k: int = 3, n_anchors: int = 8) -> dict[str, float]:
    """One world pair with the same held-out edits in every condition."""
    src, tgt, p, anchors, generator = transport_inputs(seed, sigma, k, n_anchors)
    shuffled_anchors = anchors[t.randperm(len(anchors), generator=generator)]
    n_held = len(p) - len(anchors)
    directions = t.randn(n_held * (n_held - 1), k, generator=generator, dtype=src.dtype)
    return compare_transport(src, tgt, p, anchors, shuffled_anchors, directions)
# First average within each world, then give each world the same weight.
names = ("real map", "shuffled anchors", "random edit", "untransported")
print(f"{'sigma':>6}  " + "  ".join(f"{name:>16}" for name in names))
for sigma in (0.0, 0.1, 0.2, 0.4):
    trials = [transport_trial(seed, sigma) for seed in range(10)]
    print(f"{sigma:>6}  " + "  ".join(f"{np.mean([trial[name] for trial in trials]):>16.2f}" for name in names))
    if sigma == 0:
        shuffled_scores = [trial["shuffled anchors"] for trial in trials]
print(f"Shuffled anchors at sigma = 0, range across worlds: {min(shuffled_scores):.3f} to {max(shuffled_scores):.3f}")
tests.test_edit_transport_controls(transport_edit, edit_landing_accuracy)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"> sigma          real map  shuffled anchors       random edit     untransported
   0.0              1.00              0.17              0.06              0.04
   0.1              0.82              0.15              0.05              0.04
   0.2              0.58              0.12              0.05              0.05
   0.4              0.30              0.09              0.04              0.04
Shuffled anchors at sigma = 0, range across worlds: 0.013 to 0.712
All tests in `test_edit_transport_controls` passed! (real 0.93, shuffled anchors 0.18, random edit 0.05)</pre>

</details>

Why does the shuffled fit score 17% at σ = 0, when a uniform guess among 30 states would score only 3.3%?

<details><summary>Answer</summary>

A shuffled fit still acts on the **real** edit. The permutation can leave some anchors in place, and the fitted map can align some directions by accident. Its 0.17 average hides a range from 0.013 to 0.712. To isolate the role of surviving matches, try shuffles with no fixed points while holding the worlds and edits fixed.

Even the random edit gets the right length and starting point. Neither control samples a state uniformly. At σ = 0.2 the real map recovers 58% of goals, against 12% with shuffled anchors, 5% with random directions and 5% with no rotation. The exact rotated copy at σ = 0 checks the implementation. The changed-pair rows test how far it works beyond that setting.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- At `shared = 0.8`, one of three directions carries colour. The conditional means reveal which variation the embedding keeps.
- On a rotated copy, eight anchors suffice here to recover every edit. Reweighting positives by σ = 0.4 brings the mean to 30%, still above the strongest control at 9%.
- These are nearest-state retrieval scores. A small embedding error can still move a point across the boundary between two nearby states.

## What did we establish?

| Claim | What to check |
|---|---|
| The optimum can be unique up to rotation | The gap argument in Part 1 and the independently trained pairs, with the tie as a counterexample to unconditional agreement |
| Eq. 3 can be correct yet uninformative | Compare the dotted lines with both the measured errors and $\sqrt{2k}$ in Part 2 |
| Shared detail can displace a state distinction | Compare colour and state shares across the three levels of copying |
| Correctly paired anchors help transfer | Compare the real and shuffled fits on the same held-out edits in each changed world |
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
You have one carefully chosen perturbation, two ways to lose information, and a bound that can be much larger than the error. Which of those results can you use to forecast a new measurement?

Following Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)*, predict each result before you run anything. If you miss, compare your reasoning with the reveal.

**How it works**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran: **Easy** is something you built, used on a case it was designed for; **Medium** is one setting beyond the range you ran; **Hard** is a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing. There are 10 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

**The baseline.** Use the all-state RMS after the best rotation. For a one-dimensional embedding its maximum is $\sqrt{2}$. For two dimensions it is 2. When a question averages over patterns, compute this RMS separately for each pattern and average those numbers.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Many nudges at a small gap &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 you measured the narrow-gap world (0.011) at ε = 0.003 with the selected pattern (seed 203). Its error was 1.224.

**This question changes.** The nudge pattern: 50 different ones, seeds 0 to 49.

```diff
- noise = utils.marginal_preserving_noise(N_STATES)
+ noise = utils.marginal_preserving_noise(N_STATES, seed)   # seed = 0, ..., 49
  Pi1 = utils.ring_world(NARROW_TILT)
  err, bound = misalignment_and_bound(Pi1, utils.perturb_positives(Pi1, 3e-3, noise), 1)
```

**What is the mean misalignment over the 50 patterns at `k = 1`?** Think about whether the original pattern was typical.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.30 | 0.30 to 0.55 | 0.55 to 0.85 | 0.85 to 1.10 | 1.10 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Merging two states on the same side &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 you merged state 0 with state 1 (same group) and with state 12 (across the split AB | CD), at `k = 1`, in the wide-gap world.

**This question changes.** The partner is state 6, a state in group B, on the same side of the split as state 0, and the embedding has two dimensions.

```diff
  Pi = utils.ring_world(WIDE_TILT)
- merged, index = utils.merge_states(Pi, 0, 1)
+ merged, index = utils.merge_states(Pi, 0, 6)
  lifted = utils.lift_merged_kernel(merged, index, Pi.sum(1))
- err, bound = misalignment_and_bound(Pi, lifted, 1)
+ err, bound = misalignment_and_bound(Pi, lifted, 2)
```

**What is the RMS misalignment after this merge?** Include both kept directions. Sketch the two splits of the ring before you decide.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.01 | 0.01 to 0.25 | 0.25 to 0.50 | 0.50 to 1 | 1 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. A tied world in two dimensions &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The tied ring rewards AB against CD and BC against DA equally. In Part 2 our solver picked one line in that plane, giving a one-dimensional error of 0.710 at ε = 0.001 (seed 203). A different valid choice can give a different error.

**This question changes.** Keep two directions. Compare the original ring to its perturbed copies at ε = 0.001, averaging over seeds 0 to 19. Use the same seeds for the one-dimensional comparison.

```diff
  Pi1 = utils.ring_world(TIED_TILT)
- noise = utils.marginal_preserving_noise(N_STATES)
+ noise = utils.marginal_preserving_noise(N_STATES, seed)   # seed = 0, ..., 19
  Pi2 = utils.perturb_positives(Pi1, 1e-3, noise)
- err, bound = misalignment_and_bound(Pi1, Pi2, 1)
+ err, bound = misalignment_and_bound(Pi1, Pi2, 2)
```

**What is the mean two-dimensional misalignment over those 20 perturbations?** In your reason distinguish the uniqueness of the original plane from its stability when the positive pairs change.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.01 | 0.01 to 0.30 | 0.30 to 0.60 | 0.60 to 1 | 1 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Doubling the difference between the kernels &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** At ε = 0.00003 in the wide ring you saw an error near 0.0011 and a bound near 0.040. Eq. 3 uses the gap of its *second* input.

**This question changes.** Put the original ring second so its gap is fixed. Double the **final** kernel difference along the selected direction (seed 203). These particular tables stay non-negative. Doubling ε before clipping and rescaling would be a different experiment.

```diff
- Pi1 = utils.ring_world(WIDE_TILT)
- Pi2 = utils.perturb_positives(Pi1, 3e-5, noise)
- err, bound = misalignment_and_bound(Pi1, Pi2, 1)
+ Pi2 = utils.ring_world(WIDE_TILT)
+ Pi1 = utils.perturb_positives(Pi2, 3e-5, noise)
+ err, bound = misalignment_and_bound(2 * Pi1 - Pi2, Pi2, 1)
```

**What percentage of the new bound does the new measured error use, $100\,\mathrm{err}/\mathrm{bound}$?** Explain which change follows from the formula and which requires a prediction.

| a | b | c | d | e |
|---|---|---|---|---|
| below 5% | 5% to 10% | 10% to 25% | 25% to 50% | 50% or more |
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

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # "a" to "e"
    "Q4": "",  # "a" to "e"
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
}


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell contains the key and scores your answers. Finish all four predictions first.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz
quiz = Quiz({
    "Q1": Interval("c", points=3),
    "Q2": Interval("d", points=2),
    "Q3": Interval("b", points=3),
    "Q4": Interval("a", points=2),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: many nudges at a small gap</summary>

**Answer: c.** The 50 errors average **0.720**. Seed 0 gives 1.341 and seed 6 gives 0.081. The full range is 0.081 to 1.406. Even- and odd-numbered seeds separately average 0.730 and 0.711.

**The mental model.** Part 2's selected pattern turned the leading line almost perpendicular to its original direction. Other patterns can favour the original line. For a rough scale, imagine the line turns freely in the plane of the first two modes.
A sign fit leaves an acute angle $\theta$, so the error is the chord $\sqrt{2-2\cos\theta}=2\sin(\theta/2)$. Uniform angles from 0 to $\pi/2$ would give an average of $\frac{8}{\pi}(1-1/\sqrt{2})\approx0.746$. That's an estimate. Our noise needn't pick a uniform angle or keep the line in that plane.

If you chose e, you carried over the selected draw. If you chose a, you may have expected every positive gap to protect the line even when the change is large relative to the gap.
</details>

<details>
<summary>Reveal - Q2: merging two states on the same side</summary>

**Answer: d.** This deterministic merge gives **0.644** at `k = 2` and 0.000 at `k = 1`. Merging 0 with 12 at `k = 2` gives 1.418.

**The mental model.** The first split, AB against CD, assigns the same sign to states 0 and 6. The second, BC against DA, assigns opposite signs. In a convenient basis their rows are $(1,-1)$ and $(1,1)$.
A merged observer has to represent both by the same point, even after rotation. The midpoint alone would cost a squared error of $(1+1)/24$, hence RMS at least $1/\sqrt{12}\approx0.289$. Reoptimising a whitened table moves other entries as well.

If you chose a or b, that lower bound already rules it out. If you chose c, the midpoint cost is a floor. If you chose e, compare with the 0 and 12 merge, which disturbs both splits.
</details>

<details>
<summary>Reveal - Q3: a tied world in two dimensions</summary>

**Answer: b.** The mean is **0.124** (range 0.039 to 0.252) across seeds 0 to 19, against 0.685 for one dimension with this choice of tied line. The unperturbed ring has $\mu_1=\mu_2$ and $\mu_2-\mu_3=0.107$.

**The mental model.** The proof in Part 1 asks about the gap at the cut. For two observers with *identical* pairs the two-dimensional plane is unique and their optimal error is zero.
When you perturb the pairs, rotations **inside** that plane still cost nothing, but a tilt **out** of it costs something. The gap below the plane now matches the wide ring's first gap. That suggests a modest error on this scale.

If you chose a, you may have applied exact uniqueness to changed pairs. If you chose d or e, you may have treated a tie inside the kept space like a tie at the cut. Even rounding can change the one-dimensional reference by selecting a different line in the original tied plane. The question scores only the two-dimensional mean.
</details>

<details>
<summary>Reveal - Q4: doubling the difference between the kernels</summary>

**Answer: a.** With the original ring second, the bound changes from 0.03998 to 0.07996. The measured error moves from 0.00106 to 0.00213. It uses **2.67%** of the new bound (seed 203).

**The mental model.** Both norms in Eq. 3 are positively homogeneous. At fixed gap, doubling the difference therefore doubles the bound exactly. Part 2's small wide-ring nudges suggest that the error is approximately proportional to a small change along one direction.
If so, its *share* should stay near the original $100\times 0.00106/0.03998\approx2.65\%$. The measured factor was 2.007. Eq. 3 alone never promised that.

If you chose b, doubling the error while keeping the old bound would land there. If you chose e, compare the distance between the solid and dotted curves near the left of the plot.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Reproduce the two-dimensional part of Q3. Then change `k` or the tilt. Does the instability follow the name “tied” or the gap below the last direction you keep?

```python
k = 2
ring = utils.ring_world(TIED_TILT)
errors = []
for seed in range(20):
    nudge = utils.marginal_preserving_noise(N_STATES, seed)
    copy = utils.perturb_positives(ring, 1e-3, nudge)
    errors.append(misalignment_and_bound(ring, copy, k)[0])
print(utils.describe_world(ring, k))
print(np.mean(errors))
```

## The runs behind this quiz

This cell repeats the four experiments and checks the answers. Compare the individual patterns with their mean in the first and third panels.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right

def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]

started = time.perf_counter()
Pi_narrow = utils.ring_world(NARROW_TILT)
q1_values = [
    misalignment_and_bound(Pi_narrow, utils.perturb_positives(Pi_narrow, 3e-3, utils.marginal_preserving_noise(N_STATES, seed)), 1)[0]
    for seed in range(50)
]
q1_value = float(np.mean(q1_values))
print(f"Q1: narrow gap, eps = 0.003, mean misalignment over 50 nudge patterns: {q1_value:.3f} (single draws {min(q1_values):.3f} to {max(q1_values):.3f})")
print(f"    seeds 0 and 6: {q1_values[0]:.3f}, {q1_values[6]:.3f}. Even and odd means: {np.mean(q1_values[::2]):.3f}, {np.mean(q1_values[1::2]):.3f}")

Pi_wide = utils.ring_world(WIDE_TILT)
p_wide = Pi_wide.sum(1)
q2 = {}
for k, other in [(2, 6), (1, 6), (2, 12)]:
    merged, index = utils.merge_states(Pi_wide, 0, other)
    q2[(k, other)] = misalignment_and_bound(Pi_wide, utils.lift_merged_kernel(merged, index, p_wide), k)[0]
q2_value = q2[(2, 6)]
print(f"Q2: merge state 0 with state 6, k = 2: {q2_value:.3f}; with k = 1: {q2[(1, 6)]:.3f}; merge with state 12, k = 2: {q2[(2, 12)]:.3f}")

Pi_tied = utils.ring_world(TIED_TILT)
_, mu_tied = spectral_embedding(Pi_tied, 2)
q3_gap = float(mu_tied[2] - mu_tied[3])
q3_k2 = [
    misalignment_and_bound(Pi_tied, utils.perturb_positives(Pi_tied, 1e-3, utils.marginal_preserving_noise(N_STATES, seed)), 2)[0]
    for seed in range(20)
]
q3_k1 = [
    misalignment_and_bound(Pi_tied, utils.perturb_positives(Pi_tied, 1e-3, utils.marginal_preserving_noise(N_STATES, seed)), 1)[0]
    for seed in range(20)
]
q3_value = float(np.mean(q3_k2))
print(f"Q3: tied world, mu_2 - mu_3 = {q3_gap:.3f}; mean misalignment over 20 nudge patterns, k = 2: {q3_value:.3f} ({min(q3_k2):.3f} to {max(q3_k2):.3f}); k = 1: {np.mean(q3_k1):.3f}")

Pi2 = utils.ring_world(WIDE_TILT)
Pi1 = utils.perturb_positives(Pi2, 3e-5, utils.marginal_preserving_noise(N_STATES))
(err_old, bound_old), (err_new, bound_new) = misalignment_and_bound(Pi1, Pi2, 1), misalignment_and_bound(2 * Pi1 - Pi2, Pi2, 1)
q4_value = 100 * err_new / bound_new
print(f"Q4: bound {bound_old:.5f} -> {bound_new:.5f}, ratio {bound_new / bound_old:.3f}; measured misalignment {err_old:.5f} -> {err_new:.5f}, ratio {err_new / err_old:.3f}; new error / new bound: {q4_value:.2f}%")
print(f"key runs took {time.perf_counter() - started:.0f} s")

utils.plot_quiz_runs(
    q1={"per nudge pattern": q1_values, "mean": [q1_value]},
    q2={"state 6, k = 2": [q2_value], "state 6, k = 1": [q2[(1, 6)]], "state 12, k = 2": [q2[(2, 12)]]},
    q3={"k = 2": q3_k2, "mean (2)": [q3_value], "k = 1": q3_k1, "mean (1)": [np.mean(q3_k1)]},
    q4={"original": [100 * err_old / bound_old], "doubled": [q4_value]},
)

# The written key must match what these runs produced.
EDGES = {"Q1": [0.30, 0.55, 0.85, 1.10], "Q2": [0.01, 0.25, 0.50, 1.0],
         "Q3": [0.01, 0.30, 0.60, 1.0], "Q4": [5, 10, 25, 50]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q3": q3_value, "Q4": q4_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
print(f"whole notebook so far: {time.perf_counter() - run_started:.0f} s")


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
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: narrow gap, eps = 0.003, mean misalignment over 50 nudge patterns: 0.720 (single draws 0.081 to 1.406)
    seeds 0 and 6: 1.341, 0.081. Even and odd means: 0.730, 0.711
Q2: merge state 0 with state 6, k = 2: 0.644; with k = 1: 0.000; merge with state 12, k = 2: 1.418
Q3: tied world, mu_2 - mu_3 = 0.107; mean misalignment over 20 nudge patterns, k = 2: 0.124 (0.039 to 0.252); k = 1: 0.685
Q4: bound 0.03998 -&gt; 0.07996, ratio 2.000; measured misalignment 0.00106 -&gt; 0.00213, ratio 2.007; new error / new bound: 2.67%
key runs took 0 s
The key matches the runs: {'Q1': 'c', 'Q2': 'd', 'Q3': 'b', 'Q4': 'a'}
whole notebook so far: 3 s</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

Q1 and Q3 show the errors for each pattern and their means separately. The one-dimensional reference in Q3 depends on the basis selected at the tie. Q2 compares three deterministic merges. Q4 uses percentages. Near-equal heights mean the *share* has barely moved even though the absolute error changed.

</details>

## What this quiz tested

- One selected perturbation can be misleading about the mean over new directions.
- Which distinctions a merge destroys depends on how many modes you keep.
- A unique solution for fixed data can still move when those data change.
- A measured error and a bound can grow together without being close in size.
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
## The paper's Flickr experiment

In [Section 3.1 and Figure 5](https://arxiv.org/pdf/2610.39302#page=8), Balestriero and LeCun train separate image and text encoders. They fit a rotation on 1,014 validation pairs and retrieve a caption from 1,000 test candidates.
A text JEPA trained on different captions of the same photograph gets the right caption first 4.4% of the time on average over three seeds, compared with 2.7% for masked spans and 2.1% for next-token prediction. Uniform guessing gets 0.1%.

Which part of our anchor experiment does the validation fit resemble? Which part would fail if you used the test captions to fit the rotation? The paper also reports that scene identity explains more of the good-view text embedding's variation. Try to explain why an improvement in that measure needn't imply perfect retrieval.

## A different proof of a similar claim

[Ziyin and Chuang, *Proof of a perfect platonic representation hypothesis*](https://arxiv.org/abs/2507.01098) prove a related statement for embedded deep linear networks trained with SGD.
Set the two side by side, assumption by assumption: what plays the role of the finite world, of the shared positives, of the rotation-unique solution, and of the population minimiser?
What is the analogue of an eigengap in their setting, and what breaks in each proof when it fails? The two settings explain different things, and neither theorem is the other's special case.

## An alternative to whitening

Whitening (centring and requiring $\mathbb{E}_p[\Phi\Phi^\top] = I$) is one way to stop collapse. [LeJEPA](https://arxiv.org/abs/2511.08544) uses a different regulariser, SIGReg, which pushes the embedding towards an isotropic Gaussian instead of whitening it.
Does the spectral solution of Part 1 survive that change?
The paper leaves the uniqueness of the minimiser under SIGReg as an assumption. Suppose someone proved uniqueness up to rotation. Which argument would that rescue, Theorem 1 or Eq. 3? Locate the step of the perturbation argument that actually uses a spectral embedding.

## The paper's empirical claims

The authors [report](https://arxiv.org/abs/2610.39302) that their good-view objective reaches a given alignment with about 1/42 as many training samples as next-token prediction on the same corpus. They also compare a 109-million-parameter text JEPA with language models up to 72 billion parameters on alignment benchmarks. Treat these as author-reported claims.
For each, write down the claim with its number, the comparison it rests on, the cheapest run that could contradict it, and the assumption of Theorem 1 that it does **not** meet (the paper's own limitations section says that no experiment meets all of them).

## What this lesson doesn't show

The 24-state ring, its 96 state-colour observations, the 30-state transfer trials and the random kernel pairs all give us exact pair probabilities. Part 1 trains tables with L-BFGS against this population loss.
We haven't trained a deep network or estimated error from a finite training sample. Held-out states test a rotation fitted elsewhere, while all states enter the representations.

Our largest random-world error was 16.3% of its bound. The paper's 18% comes from a different distribution of worlds. Neither number is a universal guarantee. At a tie the residual also depends on the reference direction and the particular perturbation.
For measurements on real models with other training rules, see [19.2](../../../chapter19_platonic_representation_hypothesis/exercises/part2_do_real_models_converge/19.2_Do_Real_Models_Converge_Replicate_and_Critique_the_PRH_exercises.ipynb).

## Further reading

- Balestriero and LeCun, [*Proving and Improving the Platonic Representation Hypothesis with JEPAs*](https://arxiv.org/abs/2610.39302) (2026): Theorems 1 and 2 and Eq. 3.
- Huh et al., [*The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987) (2024): the hypothesis.
- Ziyin and Chuang, [*Proof of a perfect platonic representation hypothesis*](https://arxiv.org/abs/2507.01098) (2025): a proof for deep linear networks.
- Balestriero and LeCun, [*LeJEPA*](https://arxiv.org/abs/2511.08544) (2025): SIGReg.
'''
