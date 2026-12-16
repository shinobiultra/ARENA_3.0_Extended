# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One world, two observers", "icon": "1-circle-fill", "subtitle": "(30%)"},
    {"title": "Break each assumption", "icon": "2-circle-fill", "subtitle": "(30%)"},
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
Take a world with 24 states. Two observers each learn an embedding of it, trained with the same rule: states that are drawn together as a positive pair should get nearby embeddings.
If both observers use exactly the same positive pairs, their embeddings agree up to a rotation, and after we fit that rotation the leftover disagreement is **0.000**.
Now nudge which pairs count as positive, by a tiny amount (every pair's weight moves by at most 0.0001). If the world has a clear gap in its spectrum, the leftover is small: **0.004**.
If the world has a tie, the same nudge leaves **0.736**, which is huge, and shrinking the nudge doesn't bring it back.

**Make a prediction first:** a second world has a small gap, 0.011 instead of 0.107. With the same 0.0001 nudge, is the leftover closer to the small number or the huge one? Write down a value; you'll measure it in Part 2.

The leftover is the **p-weighted RMS misalignment after the best rotation**, the quantity that [Balestriero and LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs*](https://arxiv.org/abs/2610.39302) bound in their Theorem 2 (their Eq. 3).
This lesson builds what their theorem is about, on a toy world where everything can be computed exactly: a joint-embedding predictive architecture's best possible solution, written as a spectral embedding. Then we check their theorem, break its assumptions one at a time, and see which breaks matter.
It runs on a CPU in a few seconds.

In this section you will:

- build a JEPA's population solution as a spectral embedding, and the rotation that lines up two of them;
- derive Theorem 1 for a finite world, then check it on observers trained by gradient descent that never use the formula, with a tied world as the control;
- break each assumption in turn and see which ones matter;
- check the paper's Eq. 3 bound against your own measured misalignment (the lesson's **signature figure**);
- add nuisance views and transfer an edit from one observer to the other.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [19.1] Measuring Convergence: Kernels, CKA and Mutual Neighbours, [14.1] I-JEPA from Scratch, [14.4] The JEPA Family and [0.7] Foundations Toolkit (Part 4).

[19.1] built the rulers for "do two representations agree". Here we ask when they must. The paper's claim is conditional:
if a finite world, injective renderings, shared symmetric positive pairs, population minimisers, an identity predictor and a rotation-unique solution all hold, then two JEPAs trained on the same world have embeddings that differ only by a rotation.
We don't take that on trust, and we don't test it on real models (the paper itself says that no experiment meets every assumption). We test what the *mathematics* says, in a world small enough to enumerate, and find out how fast the conclusion degrades when an assumption fails.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One world, two observers

A finite world, a table of which states are drawn together as positives, and the embedding that a JEPA with no predictor and a whitening constraint ends up at. You'll build that embedding, the rotation between two of them, and the loss it minimises.

> ##### Learning Objectives
>
> - Understand a positive-pair kernel as a weighted graph over the states of a world
> - Implement the normalised pair operator, the spectral embedding (constant mode dropped) and weighted Procrustes
> - Derive the spectral embedding and Theorem 1 step by step, then check them on observers trained without the eigenvectors, with a tied world as the control
> - Read Theorem 1's assumptions as a table

### 2️⃣ Break each assumption

Change the positives a little, merge two states, remove the whitening, and measure the misalignment each time. Then transcribe the paper's Eq. 3 and check that it holds, on this world and on 300 random ones.

> ##### Learning Objectives
>
> - Measure which assumptions break convergence quickly (an eigengap of zero, a lossy rendering) and which slowly
> - Implement misalignment and Eq. 3's bound, with the p-weighting and the right eigengap
> - Read a bound that holds but says nothing, and know when a bound is informative

### 3️⃣ Good views, bad views, and transfer

Two views of one scene can share the state we want or a nuisance we don't. You'll measure how much of an embedding is nuisance, then use the rotation between two observers to carry an edit from one to the other, with controls.

> ##### Learning Objectives
>
> - Implement the share of an embedding explained by a label (nuisance or state)
> - See how shared nuisance takes over the leading modes
> - Transport an edit between two embeddings through an anchor-fitted rotation, and score it with an exact state oracle and two controls

### 🎯 Held-out Quiz

Four experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict a misalignment, a bound ratio and an identifiability question in settings you haven't run
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

The paper's Flickr experiment, a different proof of the same kind of statement, an alternative to whitening, and the paper's empirical claims as claims to check.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Everything runs on a CPU: a full run took about 5 seconds (Core Ultra 9 285HX, 8 threads). There are no downloads and no GPU is used. Treat the difficulty ratings and time estimates as relative.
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

Our world has $S$ **states**, which are everything a scene can be (24 here, in four groups of six). An observer never sees a state, only an observation of it, and we assume the rendering is injective, so each observation shows exactly one state.
What the world tells us is which states are drawn together as a **positive pair**, two views of the same scene.
That is a table $\Pi$ of size $S \times S$: $\Pi[z, z']$ is the probability that a positive pair is $(z, z')$. It is symmetric, non-negative and sums to 1, and its row sums are the **marginal** $p(z) = \sum_{z'} \Pi[z, z']$, how often each state shows up.

Read $\Pi$ as a weighted graph. In our world, two states in the same group are joined strongly, neighbouring groups weakly, and the groups form a loop A - B - C - D - A. A **JEPA** trains an encoder $\Phi$ so that the two members of a positive pair get nearby embeddings,

$$\mathcal{L}(\Phi_1, \Phi_2) = \sum_{z, z'} \Pi[z, z']\,\|\Phi_1(z) - \Phi_2(z')\|^2,$$

with an identity predictor (no predictor at all), so $\Phi_1 = \Phi_2 = \Phi$. Alone, that loss is minimised by embedding everything at one point. To stop that we ask for a **whitened** embedding:
$\mathbb{E}_p[\Phi] = 0$ (centred) and $\mathbb{E}_p[\Phi\Phi^\top] = I_k$ (every direction has unit spread, and no two directions are copies of each other).

We now derive the best whitened embedding in four steps. Theorem 1 falls out of the last one, and so does the way it can fail. The code in this lesson then checks the derivation against things that never saw it.

> **First, the one fact from linear algebra we need.** A symmetric matrix $K$ has orthonormal eigenvectors $v_i$ with eigenvalues $\mu_i$.
> The *score* $u^\top K u$ of a unit vector $u$ is a weighted average of the $\mu_i$ (the weights are $u$'s squared coordinates along the $v_i$), so the best single unit vector is the top eigenvector.
> Toy: $K = \text{diag}(0.9, 0.5, 0.1)$. The unit vector $(1, 0, 0)$ scores 0.9. The vector $(0.8, 0.6, 0)$ scores $0.64 \cdot 0.9 + 0.36 \cdot 0.5 = 0.756$. For *two* orthogonal unit vectors the best total is $0.9 + 0.5 = 1.4$, from the first two coordinate axes.
> The pair $(0.8, 0.6, 0)$ and $(-0.6, 0.8, 0)$ also totals $0.756 + 0.644 = 1.4$: it spans the same plane, just rotated inside it. A pair that leaves the plane, such as the first and third axes, totals only 1.0.
> So the total score of $k$ orthogonal unit vectors is largest exactly when they span the plane of the top $k$ eigenvectors, and it doesn't care which orthonormal basis of that plane you pick. (That is the Ky Fan principle.) Go deeper:
> [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds eigenvectors and whitening from the covariance matrix.

**Step 1: the loss is a score.** With $\Phi_1 = \Phi_2 = \Phi$, expand the squared distance. The row sums of $\Pi$ are $p$, and so are its column sums (it is symmetric), so

$$\sum_{z,z'}\Pi[z,z']\,\|\Phi(z) - \Phi(z')\|^2 = 2\,\mathbb{E}_p\|\Phi\|^2 - 2\sum_{z,z'}\Pi[z,z']\,\Phi(z)\cdot\Phi(z') = 2k - 2\,\text{tr}\big(\Phi^\top \Pi\,\Phi\big).$$

The first term is fixed: whitening makes $\mathbb{E}_p\|\Phi\|^2 = \text{tr}\,\mathbb{E}_p[\Phi\Phi^\top] = k$. So minimising the loss is the same as *maximising* the score $\text{tr}(\Phi^\top \Pi\,\Phi)$, how much positive pairs' embeddings point the same way.

**Step 2: a change of variables.** Let $D = \text{diag}(p)$, $K = D^{-1/2}\,\Pi\,D^{-1/2}$, and $U = D^{1/2}\Phi$ (each column $u_i = \sqrt{p}\odot\Phi_i$).
Then $\Phi^\top\Pi\,\Phi = U^\top K\,U$, whitening says $U^\top U = I_k$ (the $u_i$ are orthonormal), and centring says each $u_i$ is orthogonal to the vector $\sqrt{p}$. The problem is now:
**maximise $\text{tr}(U^\top K U)$ over orthonormal $U$ whose columns are orthogonal to $\sqrt{p}$.**

**Step 3: the answer is the top eigenvectors.** $\sqrt{p}$ is itself an eigenvector, with eigenvalue 1: $K\sqrt{p} = D^{-1/2}\Pi\mathbf{1} = D^{-1/2}p = \sqrt{p}$. Sort the eigenvalues $1 = \mu_0 \ge \mu_1 \ge \dots$.
We may not use $v_0 = \sqrt{p}$, so by the fact above the best $U$ spans $v_1, \dots, v_k$, its score is $\sum_{i=1}^k\mu_i$, and the minimal loss is $2k - 2\sum_{i=1}^k \mu_i = 2\sum_{i=1}^k (1 - \mu_i)$. Undoing the change of variables,

$$\Phi(z) = \big(v_1(z), \dots, v_k(z)\big)\,/\,\sqrt{p(z)}.$$

This is the top $k$ **non-constant** eigenvectors of $K$ with the $\sqrt{p}$ taken out. Dropping the constant mode is what the centring costs.

**Step 4: where "up to a rotation" comes from.** Replacing $U$ by $UQ$ for an orthogonal $Q$ leaves the score alone ($\text{tr}(Q^\top U^\top K U Q) = \text{tr}(U^\top K U)$), so a rotation of a minimiser is a minimiser.
The converse needs the **eigengap** $\mu_k > \mu_{k+1}$: then exactly one $k$-dimensional plane reaches the top score, the plane of $v_1, \dots, v_k$, so any two minimisers $U_1, U_2$ are two orthonormal bases of the *same* plane and $U_2 = U_1 Q$ for some orthogonal $Q$.
Dividing by $\sqrt{p}$, $\Phi_2 = \Phi_1 Q$. That is Theorem 1 in our world.
If instead $\mu_k = \mu_{k+1}$ (a **tie** at the cut), the tied directions can be mixed freely: with $k = 1$ and $\mu_1 = \mu_2$, every $u = \cos\theta\, v_1 + \sin\theta\, v_2$ scores the same.
There are many best planes, no rotation relates them, and two observers can land on different ones even with the same $\Pi$.

Everything below tests the claims of this derivation: the loss at the spectral embedding is $2\sum(1-\mu_i)$, a minimiser found *without* the eigenvectors matches it up to a rotation when there is a gap, and doesn't when there is a tie.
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

Use `t.isfinite(Pi).all()`, `(Pi < 0).any()`, `t.allclose(Pi, Pi.T, atol=atol, rtol=0)` and `abs(float(Pi.sum()) - 1)`. Work in float64.

</details>

<details><summary>Expected output</summary>

`All tests in `test_validate_positive_kernel` passed!`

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

Implement `normalized_pair_operator(Pi)`, which returns $K = D^{-1/2}\,\Pi\,D^{-1/2}$ in float64: `K[i, j] = Pi[i, j] / sqrt(p[i] * p[j])`. Call `validate_positive_kernel` first.

<details><summary>Hint</summary>

With `s = p.rsqrt()`, `Pi * s[:, None] * s[None, :]` scales row `i` and column `j`. The result is symmetric, its spectrum lies in $[-1, 1]$, and $\sqrt{p}$ is an eigenvector with eigenvalue 1.

</details>

<details><summary>Expected output</summary>

`All tests in `test_normalized_pair_operator` passed!`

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

Implement `spectral_embedding(Pi, k)`, which returns `(Phi, mu)`: the `[S, k]` embedding $\Phi = (v_1, \dots, v_k)/\sqrt{p}$ and **all** eigenvalues of $K$ in descending order, so `mu[0]` is 1.

Drop the constant mode. Fix each column's sign so that its largest entry (in absolute value) is positive, so repeated calls agree. Raise a `ValueError` if `k` is not in `1..S-1`, or if the positive-pair graph is disconnected (then eigenvalue 1 repeats and the constant mode isn't unique).

If you keep the constant mode, the embedding is not centred and uses only $k - 1$ informative directions: the test will catch it.

<details><summary>Hint</summary>

`t.linalg.eigh(K)` returns eigenvalues in ascending order, so flip both `mu` and `V` (`mu.flip(0)`, `V.flip(1)`). Then `V[:, 1 : k + 1] / p.sqrt()[:, None]` are the non-constant modes. Check `mu[1] > 1 - 1e-9` to detect a disconnected graph.

For the signs, `Phi.gather(0, Phi.abs().argmax(0, keepdim=True))` picks each column's entry of largest magnitude.

</details>

<details><summary>Expected output</summary>

`All tests in `test_spectral_embedding` passed!`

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
    if float(mu[1]) > 1 - 1e-9:
        raise ValueError("the positive-pair graph is disconnected: eigenvalue 1 is repeated")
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

Two observers' embeddings differ by a rotation, so to compare them we first fit the best one. Implement `weighted_procrustes(Phi1, Phi2, p)`, which returns the orthogonal `[k, k]` matrix `Q` minimising $\sum_z p(z)\,\|\Phi_1(z) - Q\,\Phi_2(z)\|^2$. With rows as states, that is `Phi1 ~ Phi2 @ Q.T`.
You met orthogonal Procrustes in [19.1] and [11.2]. The only change is the weights: states that occur more often count more.

Implement `population_prediction_loss(Phi1, Phi2, Pi)` too: $\sum_{z,z'}\Pi[z,z']\,\|\Phi_1(z) - \Phi_2(z')\|^2$, the loss of the section above.

<details><summary>Hint</summary>

Scale row $z$ of both matrices by $\sqrt{p(z)}$, then it is the plain Procrustes problem: if $U\Sigma V^\top$ is the SVD of $(\sqrt{p}\,\Phi_2)^\top(\sqrt{p}\,\Phi_1)$, then $Q^\top = UV^\top$.

For the loss, `t.cdist(Phi1, Phi2).square()` is the `[S, S]` table of squared distances.

</details>

<details><summary>Expected output</summary>

`All tests in `test_weighted_procrustes` passed!`
`All tests in `test_population_prediction_loss` passed!`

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
The derivation made one number-for-number claim: at the spectral embedding the loss is $2\sum_{i=1}^k(1 - \mu_i)$. This cell computes both sides with your functions, and the loss of the collapsed embedding that puts every state at one point.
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

<details><summary>Help - how should I interpret this?</summary>

The loss at the spectral embedding matches $2\sum(1-\mu_i)$, which is step 3 of the derivation. The collapsed embedding scores 0, *lower*.
So the whitening is what stops a JEPA from collapsing here, and it's part of the theorem's premise: take it away and the minimiser is useless. We come back to that in Part 2.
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
Raise a `ValueError` if there is nothing to hold out.

The tests compare against a numpy oracle, and include two observers that agree on the `fit` states and nothing else: a rotation fitted on the scored states, or on every state, must fail.

<details><summary>Hint</summary>

`held = ~fit`. With `Q = weighted_procrustes(Phi1[fit], Phi2[fit], p[fit])`, the answer is `((p[held] * (Phi1[held] - Phi2[held] @ Q.T).square().sum(1)).sum() / p[held].sum()).sqrt()`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_heldout_misalignment` passed!`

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
For each of three worlds we train six observers and measure how far apart they land, with the rotation fitted on the even-numbered states and scored on the odd-numbered ones (the odd and even states cover all four groups). Each observer is also compared with the closed-form `spectral_embedding`.
The worlds are the ones that differ only by their eigengap at the cut: 0.107 (wide), 0.011 (narrow) and 0 (tied). With $k = 1$ the embedding is a single number per state, so "up to a rotation" means "up to a sign", and the most any misalignment can be is $\sqrt{2} = 1.414$.

**Make a prediction first:** step 4 says a gap forces agreement and a tie does not.
Without any nudging, just six random starts, what do you expect the worst pair's misalignment to be in the wide world, in the narrow world (a gap one tenth the size), and in the tied world? Would the narrow gap already break the agreement?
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
    loss = float(population_prediction_loss(observers[0], observers[0], Pi_w))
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

<details><summary>Help - how should I interpret this?</summary>

With a gap, the observers find the same embedding, up to a sign, from every random start, and it is the closed form too: the trained loss equals $2(1 - \mu_1)$ to four decimals. That is step 4 with nothing to fall back on: both sides were computed by routes that never touched the other.
The narrow world is the surprise. A gap ten times smaller makes the embedding *more fragile* under nudges in Part 2, but at the exact minimum it is just as unique. The gap decides how much a perturbation can turn the answer, not whether there is an answer.
The tied world is the control, drawn on the same axes.
Its trained observers reach the same loss, $2(1 - \mu_1)$, so each is a true minimiser, and yet pairs of them disagree by anything from about 0.1 to 1.2, and one disagrees with the closed form by 1.38, close to the maximum of 1.414, with no nudge at all.
Each started at a different angle $\theta$ in the tied plane and stayed there: the premise of step 4 failed, and so did its conclusion.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What Theorem 1 assumes

The theorem says: if all of the following hold, two JEPAs trained on the same world have embeddings that differ by a rotation. Each row is a place where a real setting can fail, and Part 2 breaks one at a time.

| Assumption | What it means here | What breaks it |
|---|---|---|
| Finite world | $S$ states, so $\Pi$ is a matrix | continuous scenes (we can only sample them) |
| Injective renderings | each observation shows one state | an observer that can't tell two states apart (a lossy view) |
| Shared symmetric positives and marginal | both observers see the same $\Pi$ and the same $p$ | different data, different pairs, different sampling |
| Population minimisers | the exact best embedding, not a trained network | finite data, finite training, optimisation error |
| Identity predictor | no predictor between the two views | a learned or action-conditioned predictor |
| Rotation-unique solution | an eigengap $\mu_k > \mu_{k+1}$, so the minimiser is unique up to rotation | a tie in the spectrum at the cut |

We can't break "population minimisers" in a world this small without a training loop, and the paper leaves a learned predictor out of scope. The other four are all things we can do, on this world, in a line each.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A positive-pair kernel $\Pi$ is a weighted graph over states. With a whitening constraint and an identity predictor, a JEPA's best embedding is the top non-constant eigenvectors of $K = D^{-1/2}\Pi D^{-1/2}$, divided by $\sqrt{p}$.
- It is unique up to a rotation exactly when there is an eigengap at the cut. Two observers with the same $\Pi$ then agree after a weighted Procrustes fit.
- Without the whitening, the minimiser of the loss is the collapsed embedding.
- Observers trained from different random starts, using only the loss, agree up to a rotation when there is a gap and don't when there is a tie, even with no nudge at all.
- Theorem 1's conditions are a short table. Next we break them.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Break each assumption
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The paper's bound, Eq. 3

When the two observers' positives are not exactly the same, Theorem 2 of the paper bounds how far apart their embeddings can be.
Write $K_1, K_2$ for the two observers' normalised pair operators (same marginal $p$), $\Phi_1, \Phi_2$ for their $k$-dimensional spectral embeddings, and $\delta = \mu_k - \mu_{k+1}$ for the eigengap of $K_2$ just below the kept modes (indexing from $\mu_0 = 1$, as above). Then

$$\min_{Q \in O(k)} \Big(\mathbb{E}_{z\sim p}\,\big\|\Phi_1(z) - Q\,\Phi_2(z)\big\|^2\Big)^{1/2} \;\le\; \frac{2\sqrt{2}}{\delta}\,\min\Big(\sqrt{k}\,\|K_1 - K_2\|_2,\ \|K_1 - K_2\|_F\Big).$$

The left side is the **p-weighted RMS misalignment after the best rotation**, the leftover from the introduction. The right side is the bound: the spectral norm $\|\cdot\|_2$ (largest singular value) and the Frobenius norm $\|\cdot\|_F$ of the difference of the two kernels, divided by the gap.
**Where it comes from.** Write $E = K_1 - K_2$. The two embeddings span the top-$k$ eigenspaces of $K_1$ and $K_2$ (as $U_1, U_2$ in step 2).
A perturbation $E$ can only tilt the top-$k$ eigenspace of $K_2$ by about $\|E\|/\delta$, because the gap $\delta$ is how much the eigenspace is held in place by the eigenvalues below it (the Davis-Kahan theorem; the version with both norms gives $2\min(\sqrt{k}\|E\|_2, \|E\|_F)/\delta$ for the sine of the tilt).
After the best rotation, two orthonormal frames at tilt $\sin\Theta$ differ by at most $\sqrt{2}$ times that. Multiplying, $2\sqrt{2}/\delta \cdot \min(\sqrt{k}\|E\|_2, \|E\|_F)$. A tie makes $\delta = 0$ and the tilt unbounded, which is the tied world again.

Two details matter. The expectation is weighted by $p$, not uniform. And the gap is $K_2$'s, the observer whose embedding we rotate, not $K_1$'s.

Since every whitened embedding has $\mathbb{E}_p\|\Phi\|^2 = k$, the left side can never exceed $\sqrt{2k}$. So a bound above $\sqrt{2k}$ is true and says nothing. We'll see how often that happens.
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

- Validate both kernels. If their marginals differ, raise a `ValueError`: there is no common $p$ to weight by, and Eq. 3 doesn't apply. Also require `1 <= k <= S - 2`, so that $\mu_{k+1}$ exists.
- Embed both with `spectral_embedding`, fit `Q` with `weighted_procrustes(Phi1, Phi2, p)`, and take the $p$-weighted RMS of `Phi1 - Phi2 @ Q.T`.
- $\delta$ is `mu2[k] - mu2[k + 1]`, from `Pi2`'s eigenvalues (with `mu2[0] = 1`). If $\delta$ is 0 (a tie at the cut), no bound applies: return `inf`.
- The norms are of `normalized_pair_operator(Pi1) - normalized_pair_operator(Pi2)`: `t.linalg.matrix_norm(diff, 2)` and `t.linalg.matrix_norm(diff, "fro")`.

The tests compare against a brute-force oracle, check that relabelling the states changes nothing, and check that the bound holds on 300 random worlds with 8 to 39 states and `k` from 1 to 5 (the paper reports at most 18% of the bound on its own random worlds).
Using the unweighted RMS, or the gap of the wrong kernel, must fail.

<details><summary>Hint</summary>

The error is `(p * (Phi1 - Phi2 @ Q.T).square().sum(1)).sum().sqrt()`. The bound is `2 * math.sqrt(2) / delta * min(math.sqrt(k) * spectral, frobenius)`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_misalignment_and_bound` passed!`
`All tests in `test_bound_on_random_worlds` passed! (largest misalignment / bound = 0.163)`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def misalignment_and_bound(Pi1: Tensor, Pi2: Tensor, k: int) -> tuple[float, float]:
    """Measured misalignment and Eq. 3's bound for two observers of one world.

    Returns `(min_Q (E_p |Phi1 - Q Phi2|^2)^{1/2}, 2 sqrt(2) / delta * min(sqrt(k) |K1 - K2|_2, |K1 - K2|_F))`, with
    `delta = mu_k - mu_{k+1}` of `K2`. The bound is `inf` when `delta` is 0. Raises ValueError if the kernels differ in marginal.
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    p1, p2 = validate_positive_kernel(Pi1), validate_positive_kernel(Pi2)
    if not t.allclose(p1, p2, atol=1e-9, rtol=0):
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
Observer 1 uses the world as built. Observer 2 uses the same positives with a random nudge of size ε added to every pair's weight, clipped at zero, and then rescaled so that each state keeps its marginal, which is the paper's setting.
With `k = 1` we embed in one dimension, so the embedding is defined up to a sign.

**Make a prediction first:** you wrote down a value for the narrow world at ε = 0.0001 in the introduction. Before running the next cell, also predict the tied world at ε = 0.0001, and whether shrinking ε by 10 would shrink either. The most any misalignment can be at `k = 1` is $\sqrt{2} = 1.414$.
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

<details><summary>Help - how should I interpret this?</summary>

Read each row left to right. The wide-gap world's misalignment grows with ε (0.004 at 0.0001, 0.217 at 0.003) but stays small: a clear gap makes the embedding stable.
The narrow-gap world is stable at the smallest ε (0.006) and, from ε = 0.001 on, the nudge can turn the leading direction almost completely (1.224 at 0.003, close to the maximum 1.414).
The tied world is the break that matters most: 0.736 at ε = 0.0001, and not much different at ε = 0.003. A tie has no preferred direction, so any nudge, however small, picks one of them, and the two observers' nudges pick different ones. Shrinking ε doesn't help.

The numbers in parentheses are Eq. 3's bound. For the wide world at the smallest ε it is informative; elsewhere it is above $\sqrt{2} = 1.414$ and holds trivially. A gap is what makes the bound informative, and a tiny one leaves it vacuous.
These are one noise draw each: a different draw changes each number, and the tied world's residual in particular depends on the direction the nudge picks inside the tie.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A lossy rendering, and no whitening

Two more assumptions we can break. **Injective renderings**: let observer 2 be unable to tell two states apart, by merging them into one. We merge state 0 with another state, either in its own group (state 1) or in a group on the other side of the kept split AB | CD (state 12).
Observer 2's embedding is then repeated on the two merged states, and we measure the misalignment against observer 1 on all 24 states, weighted by $p$.
Merging inside a group costs nothing at `k = 1`, because the first mode is constant on each side of the split. Merging across the split mixes states that the mode separates.

**Anti-collapse**: the loss alone has a trivial minimiser. In the cell after the merges we compare the loss at the spectral embedding and at the collapsed one.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

Pi = utils.ring_world(WIDE_TILT)
p = Pi.sum(1)
for name, other in [("merge states 0 and 1 (same group A)", 1), ("merge states 0 and 12 (across the kept split)", 12)]:
    merged, index = utils.merge_states(Pi, 0, other)
    lifted = utils.lift_merged_kernel(merged, index, p)
    err, bound = misalignment_and_bound(Pi, lifted, 1)
    diff = t.linalg.matrix_norm(normalized_pair_operator(Pi) - normalized_pair_operator(lifted), "fro")
    print(f"{name}: misalignment {err:.3f}, ||K1 - K2||_F = {float(diff):.3f}, Eq. 3 bound {bound:.2f}")

for k in (1, 2):
    Phi, mu = spectral_embedding(Pi, k)
    print(f"k = {k}: loss at the spectral embedding {float(population_prediction_loss(Phi, Phi, Pi)):.4f}, "
          f"at the collapsed embedding {float(population_prediction_loss(t.zeros(N_STATES, k), t.zeros(N_STATES, k), Pi)):.4f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">merge states 0 and 1 (same group A): misalignment 0.000, ||K1 - K2||_F = 0.179, Eq. 3 bound 4.71
merge states 0 and 12 (across the kept split): misalignment 0.557, ||K1 - K2||_F = 0.566, Eq. 3 bound 9.45
k = 1: loss at the spectral embedding 0.1071, at the collapsed embedding 0.0000
k = 2: loss at the spectral embedding 0.4286, at the collapsed embedding 0.0000</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Merging two states of the same group changes nothing the first mode can see: misalignment 0.000. Merging across the split gives 0.557, a large misalignment from changing one pair of states out of 24. A lossy rendering matters when the states it confuses are ones the kept modes separate.
The bound is computed on the lifted kernel, which is a valid world in its own right, but the rendering isn't injective, so Theorem 1's premise is broken: the bound is above $\sqrt{2}$ in both cases and tells us nothing here.

And the collapsed embedding has loss 0, below the spectral minimum at both `k`. A JEPA with this loss and no whitening (or other anti-collapse term) would be free to collapse.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature figure

Now the bound against the measurement. For each of the three worlds we sweep ε over a log grid, from 0.00001 to 0.003, compute the distance $\|K_1 - K_2\|_F$ between the two observers' kernels, and plot the measured misalignment next to Eq. 3's bound.
The two lossy observers from above are marked with stars.
The grey line is $\sqrt{2k}$: anything above it can't be reached, so a bound above it is vacuous. The tied world is the control: no bound applies there, and the misalignment is large at every ε.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def kernel_distance(Pi1: Tensor, Pi2: Tensor) -> float:
    """||K1 - K2||_F of the two observers' normalised pair operators."""
    return float(t.linalg.matrix_norm(normalized_pair_operator(Pi1) - normalized_pair_operator(Pi2), "fro"))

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
    sweeps[label] = sweep if tilt != TIED_TILT else {**sweep, "bound": None}

Pi = utils.ring_world(WIDE_TILT)
marked = {}
for label, other in [("lossy: merge in group A", 1), ("lossy: merge across the kept split", 12)]:
    merged, index = utils.merge_states(Pi, 0, other)
    lifted = utils.lift_merged_kernel(merged, index, Pi.sum(1))
    err, _ = misalignment_and_bound(Pi, lifted, 1)
    marked[label] = (kernel_distance(Pi, lifted), max(err, 1e-6))  # a misalignment of 0 can't sit on a log axis: drawn at 1e-6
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

<details><summary>Help - how should I read this figure?</summary>

Every measured point sits below its bound, as Eq. 3 says it must (solid lines under dotted lines of the same colour). The bound is a ceiling, not a prediction: the measurement is a small fraction of it (at most 3.5% of it across these sweeps).
Below the grey line the theorem says something; above it, nothing. The wide-gap bound stays below the grey line up to ε = 0.0003, the narrow-gap bound only up to ε = 0.00003, ten times smaller. That is the reason a gap matters: the bound scales as $1/\delta$.
The tied sweep (crosses) is drawn without a bound: with no gap, Eq. 3 says nothing (the finite values in Part 2's table come from the tiny gap of the nudged copy and sit far above the grey line), and its measured misalignment is flat, near 0.7, however small ε is.
The lossy star across the split has a large misalignment from changing a single pair of states, much larger than a nudge of comparable kernel distance does to the wide-gap world (compare the largest point of that sweep), so a lossy rendering is a bigger break than a nudge of the same size.
The star in group A sits at 1e-6, drawn there because the misalignment is exactly 0.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- Eq. 3 says misalignment is at most $\frac{2\sqrt{2}}{\delta}\min(\sqrt{k}\|K_1-K_2\|_2, \|K_1-K_2\|_F)$, with $\delta$ the gap of $K_2$ and the expectation weighted by $p$. It held on every random world we tried, at a small fraction of its value.
- A clear gap makes a small change in positives a small change in the embedding. A tie makes any change large, and shrinking it doesn't help.
- A lossy rendering costs a lot exactly when it confuses states the kept modes separate. Without whitening, the loss is minimised by collapse.
- The bound is informative only for a wide gap and a tiny change. Elsewhere it holds and says nothing.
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

So far the two members of a positive pair showed the same state and nothing else. Real views also carry things we don't care about: a crop, a background, a caption's wording. Let each observation be a pair (state, nuisance value), with four nuisance values per state.
Two views of one scene always show the same state. Their nuisance is either drawn **independently** (two different crops), or **shared** (one fixed background), or a mixture, with `shared` the fraction.
The positive-pair kernel is the state kernel times a nuisance kernel, and the world now has $24 \times 4 = 96$ states.

An embedding then splits its variance between the state and the nuisance. Define the **nuisance share** of an embedding as the fraction of its $p$-weighted variance explained by the nuisance label:
$R^2(\text{label}) = \sum_c P(c)\,\|\mathbb{E}_p[\Phi \mid \text{label} = c]\|^2 \,/\, \mathbb{E}_p\|\Phi\|^2$, summed over embedding dimensions, with $\mathbb{E}_p\Phi = 0$. It doesn't depend on the basis of the embedding.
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
Normalise `p` to sum to 1, subtract the $p$-weighted mean of `Phi`, and take the ratio from the formula above, summed over all dimensions of `Phi` at once.

<details><summary>Hint</summary>

For each label value `c` with mask `m`: `P(c) = p[m].sum()`, and the conditional mean is `(p[m, None] * Phi[m]).sum(0) / p[m].sum()`. The between-label term is `P(c) * mean.square().sum()`, added over `c`; the total is `(p[:, None] * Phi.square()).sum()`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_nuisance_share` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def nuisance_share(Phi: Tensor, nuisance_labels: Tensor, state_labels: Tensor, p: Tensor) -> tuple[float, float]:
    """R^2 of the embedding on the nuisance and on the state: the share of its p-weighted variance explained by each label.

    A good pair of views leaves the nuisance share near 0; shared nuisance pushes it towards 1.
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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

<details><summary>Help - how should I interpret this?</summary>

With independent nuisance the embedding carries none of it (share 0.000) and all of the state (1.000): the nuisance kernel is flat, so its modes have eigenvalue 0 and never reach the top.
With a fraction 0.8 shared, the nuisance has modes with eigenvalue 0.8, which are competing with the state's third mode (0.786) and win: a third of the embedding is nuisance.
At 0.99 the three leading modes are all nuisance and the state is gone from the embedding. A pair of views is a bad pair when its nuisance is the thing the two views agree on, because agreement is exactly what a JEPA is rewarded for.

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

This world is a random 30-state world, with a target observer whose positives are reweighted by $\exp(\sigma \cdot \text{noise})$, and `k = 3`. σ = 0 is the same world, and larger σ means more disagreement.
We hold out eight random anchor states and transport the edits between every ordered pair of the remaining states.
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
`edit_src` is `[m, k]` or `[k]`. Raise a `ValueError` if there are fewer anchors than dimensions `k`: that can't fix a rotation. Fitting on every state would leak the states you are scored on.

`edit_landing_accuracy(Phi_tgt, start, goal, edit_tgt)`: the fraction of edits for which the nearest target state (Euclidean) to `Phi_tgt[start] + edit_tgt` is `goal`.

<details><summary>Hint</summary>

The fit is `weighted_procrustes(Phi_tgt[anchors], Phi_src[anchors], p[anchors])`, and a source row `e` becomes `e @ Q.T`. The nearest state is `t.cdist(landed, Phi_tgt).argmin(1)`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_transport_edit` passed!`
`All tests in `test_edit_landing_accuracy` passed!`
`All tests in `test_edit_transport_controls` passed! (real 0.93, shuffled anchors 0.18, random edit 0.05)`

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
    tests.test_edit_transport_controls(transport_edit, edit_landing_accuracy)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The experiment, with two controls and a baseline. **Shuffled anchors**: the anchors' target embeddings are permuted among themselves, so the fitted rotation pairs the wrong states. **Random edit**: a random direction with the same length as each real edit.
**Untransported**: the source edit added to the target without any rotation.
Chance (a random edit landing on the goal) is about 1 in 30. We average over ten worlds for each σ.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def transport_trial(seed: int, sigma: float, k: int = 3, n_anchors: int = 8) -> dict[str, float]:
    """One world pair: accuracy of the real map, the shuffled-anchor control, the random-edit control and no transport."""
    Pi1, Pi2 = utils.edit_world_pair(seed, 30, sigma)
    p = Pi1.sum(1)
    Phi_src, _ = spectral_embedding(Pi1, k)
    Phi_tgt, _ = spectral_embedding(Pi2, k)
    generator = make_generator(seed + 1)
    Phi_tgt = Phi_tgt @ utils.random_rotation(k, generator)  # the target's own coordinates are unrelated to the source's
    anchors = t.randperm(30, generator=generator)[:n_anchors]
    start, goal = utils.edit_pairs(30, anchors)
    edit = Phi_src[goal] - Phi_src[start]
    shuffled_target = utils.shuffle_anchor_pairing(Phi_tgt, anchors, generator)
    return {
        "real map": edit_landing_accuracy(Phi_tgt, start, goal, transport_edit(Phi_src, Phi_tgt, anchors, edit, p)),
        "shuffled anchors": edit_landing_accuracy(Phi_tgt, start, goal, transport_edit(Phi_src, shuffled_target, anchors, edit, p)),
        "random edit": edit_landing_accuracy(Phi_tgt, start, goal, transport_edit(Phi_src, Phi_tgt, anchors, utils.random_edit_like(edit, generator), p)),
        "untransported": edit_landing_accuracy(Phi_tgt, start, goal, edit),
    }

print(f"{'sigma':>6}  " + "  ".join(f"{name:>16}" for name in ("real map", "shuffled anchors", "random edit", "untransported")))
for sigma in (0.0, 0.1, 0.2, 0.4):
    trials = [transport_trial(seed, sigma) for seed in range(10)]
    print(f"{sigma:>6}  " + "  ".join(f"{np.mean([trial[name] for trial in trials]):>16.2f}" for name in trials[0]))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"> sigma          real map  shuffled anchors       random edit     untransported
   0.0              1.00              0.17              0.06              0.04
   0.1              0.82              0.15              0.05              0.04
   0.2              0.58              0.12              0.05              0.05
   0.4              0.30              0.09              0.04              0.04</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

At σ = 0 the two observers have the same positives and the anchors alone recover the rotation exactly: 1.00. As σ grows the real map's accuracy falls (0.30 at σ = 0.4), because the target is no longer a rotated copy, but it stays well above the controls throughout.
The controls sit near chance (about 1 in 30): a rotation fitted on mismatched anchors transports nothing, a random direction of the right length lands nowhere, and an edit that isn't rotated at all fails because the coordinates differ.
So the transport works because of what the theorem says, a rotation between the observers, and it degrades the way Part 2's measurements do: with how far the two observers' positives are from each other.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- Shared nuisance between the two views is what a JEPA ends up encoding: independent nuisance leaves no trace in the embedding, and a heavily shared one takes over the leading modes.
- A rotation fitted on a few anchor states carries an edit from one observer to another, exactly when the observers differ by a rotation and approximately as they drift apart.
- The controls (shuffled anchors, a random edit, no rotation) all sit near chance, which is what makes the real map's accuracy mean something.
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
You've built the embedding, the rotation between two observers and Eq. 3, and broken the theorem's assumptions one at a time. We ran four more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran: **Easy** is something you built, used on a case it was designed for; **Medium** is one setting beyond the range you ran; **Hard** is a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and a neighbouring interval earns half. Question 3 has a one-word answer, which earns full points or none. There are 10 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

**The baseline.** In your runs, the wide-gap world (0.107) stayed within a small misalignment under a 0.0001 nudge and the tied world did not; merging state 0 with a state in its own group left observer 1's first mode untouched; Eq.
3's bound held in every world and was above $\sqrt{2k}$ in most; and the bound is $\frac{2\sqrt2}{\delta}\min(\sqrt{k}\|K_1-K_2\|_2, \|K_1-K_2\|_F)$.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Many nudges at a small gap &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 you measured the narrow-gap world (0.011) at ε = 0.003 with one fixed nudge pattern.

**This question changes.** The nudge pattern: 50 different ones, seeds 0 to 49.

```diff
- noise = utils.marginal_preserving_noise(N_STATES)
+ noise = utils.marginal_preserving_noise(N_STATES, seed)   # seed = 0, ..., 49
  Pi1 = utils.ring_world(NARROW_TILT)
  err, bound = misalignment_and_bound(Pi1, utils.perturb_positives(Pi1, 3e-3, noise), 1)
```

**What is the misalignment (`k = 1`)?** The answer is the mean over the 50 nudge patterns.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.30 | 0.30 to 0.55 | 0.55 to 0.85 | 0.85 to 1.10 | above 1.10 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Merging two states on the same side &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 you merged state 0 with state 1 (same group) and with state 12 (across the split AB | CD), at `k = 1`, in the wide-gap world.

**This question changes.** The partner is state 6, a state in group B, on the same side of the split as state 0, and the embedding has two dimensions.

```diff
- merged, index = utils.merge_states(Pi, 0, 1)
+ merged, index = utils.merge_states(Pi, 0, 6)
- err, bound = misalignment_and_bound(Pi, lifted, 1)
+ err, bound = misalignment_and_bound(Pi, lifted, 2)
```

**What is the misalignment?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.20 | 0.20 to 0.50 | 0.50 to 0.80 | 0.80 to 1.10 | above 1.10 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. A tied world in two dimensions &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 the tied world (the two splits AB | CD and BC | DA equally good, so $\mu_1 = \mu_2$) had a large misalignment at every ε, with a one-dimensional embedding.

**This question changes.** The embedding has two dimensions, `k = 2`, so both tied modes are kept and the cut falls below them, between $\mu_2$ and $\mu_3$.

```diff
- err, bound = misalignment_and_bound(Pi1, Pi2, 1)
+ err, bound = misalignment_and_bound(Pi1, Pi2, 2)   # Pi1 = the tied world, Pi2 = its nudged copy
```

**Is the 2-D subspace spanned by the embedding unique, that is, would two observers of the tied world always agree on it up to a rotation?** Answer `yes` or `no`.

| yes | no |
|---|---|
| the subspace is unique up to a rotation | the subspace depends on the nudge |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Doubling the difference between the kernels &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** Eq. 3's bound is $\frac{2\sqrt2}{\delta}\min(\sqrt{k}\|K_1-K_2\|_2, \|K_1-K_2\|_F)$, with $\delta$ the gap of $K_2$.

**This question changes.** Replace observer 1's kernel $\Pi_1$ by $2\Pi_1 - \Pi_2$. That doubles $K_1 - K_2$ and leaves $K_2$ (so $\delta$) and the marginal unchanged. Observer 2 is the wide-gap world (gap 0.107) and observer 1 its nudged copy at ε = 0.00003.

```diff
- err, bound = misalignment_and_bound(Pi1, Pi2, 1)
+ err, bound = misalignment_and_bound(2 * Pi1 - Pi2, Pi2, 1)
```

**By what factor does the bound change?** (The answer is the ratio of the new bound to the old.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 1.5 | 1.5 to 1.9 | 1.9 to 2.1 | 2.1 to 2.5 | above 2.5 |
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
    "Q2": "",  # "a" to "e"
    "Q3": "",  # "yes" or "no"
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
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

quiz = Quiz({
    "Q1": Interval("c", points=3),
    "Q2": Interval("c", points=2),
    "Q3": Word("yes", points=3, choices=("yes", "no")),
    "Q4": Interval("c", points=2),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: many nudges at a small gap</summary>

Run it yourself, it takes a second:

```python
Pi1 = utils.ring_world(NARROW_TILT)
errs = [misalignment_and_bound(Pi1, utils.perturb_positives(Pi1, 3e-3, utils.marginal_preserving_noise(N_STATES, seed)), 1)[0] for seed in range(50)]
print(sum(errs) / len(errs))
```

The mean misalignment is **0.720**, with single draws between 0.081 and 1.406 (the maximum possible at `k = 1` is 1.414).

**Answer: c.**

**The mental model.** With a gap of 0.011 the leading direction is nearly tied with the next one, so a nudge of 0.003 can turn it anywhere between "not at all" and "completely", depending on which way the nudge happens to point.
One draw tells you little: the one-draw number in Part 2's table is one point in a wide spread.
The mean is what's stable, and it sits between the wide-gap world's small values and the tied world's flat 0.7.

If you chose a, you expected a gap to protect the embedding; at 0.011 it barely does. If you chose e, you expected the nudge to always flip the direction; it flips it only for some draws.
</details>

<details>
<summary>Reveal - Q2: merging two states on the same side</summary>

With `k = 2`, merging state 0 with state 6 gives a misalignment of **0.644**. At `k = 1` the same merge gives 0.000, and merging state 0 with state 12 (across the split) at `k = 2` gives 1.418.

**Answer: c.**

**The mental model.** At `k = 1` the only mode is the split AB | CD, and states 0 and 6 are on the same side of it, so merging them changes nothing the mode sees: misalignment 0, exactly as in Part 2.
A second dimension adds the next mode, which separates A from B (and C from D). States 0 and 6 are in different groups, so merging them damages that mode.
"Same side of the split" protected the first mode and not the second. Whether a lossy rendering is harmless depends on how many modes you keep.

If you chose a, you carried the `k = 1` result over to `k = 2`. If you chose e, you expected a merge to cost as much as the worst case, merging across the split.
</details>

<details>
<summary>Reveal - Q3: a tied world in two dimensions</summary>

**Answer: yes.** The eigenvalue gap at the cut is $\mu_2 - \mu_3 = $ **0.107** (the tie is $\mu_1 = \mu_2$, inside the kept pair). Over 20 nudge patterns at ε = 0.001, the 2-D misalignment has mean **0.124**, against 0.685 for the 1-D embedding of the same world.

**The mental model.** Uniqueness up to a rotation needs a gap at the cut ($\mu_k > \mu_{k+1}$), not between every pair of kept modes.
The tie $\mu_1 = \mu_2$ makes a single direction ambiguous, but the 2-D plane that holds both tied directions is well defined, and any rotation inside it is allowed. With `k = 1` the cut falls inside the tie and the embedding is not unique, so the measured misalignment is large.
Choosing `k` so that it doesn't cut a tie is the fix.

If you chose no, you read "tied world" as "ambiguous embedding" without asking where the cut falls.
</details>

<details>
<summary>Reveal - Q4: doubling the difference between the kernels</summary>

Run it yourself:

```python
noise = utils.marginal_preserving_noise(N_STATES)
Pi2 = utils.ring_world(WIDE_TILT)
Pi1 = utils.perturb_positives(Pi2, 3e-5, noise)
print(misalignment_and_bound(2 * Pi1 - Pi2, Pi2, 1)[1] / misalignment_and_bound(Pi1, Pi2, 1)[1])
```

The bound's ratio is **2.000**. The measured misalignment changes by a factor of 2.007.

**Answer: c.**

**The mental model.** Eq. 3's right side is $\frac{2\sqrt2}{\delta}\min(\sqrt{k}\|\Delta K\|_2, \|\Delta K\|_F)$ with $\delta$ fixed, and both norms are linear in $\Delta K = K_1 - K_2$.
Doubling $\Delta K$ doubles both, so it doubles the minimum and the bound: the ratio is 2 exactly, and it can be read off the formula without running anything.
The measured misalignment is not bound to double, but at this size it nearly does.

If you chose a or b, you expected a bound to grow slower than its input. If you chose d or e, you expected the gap to move too; here we deliberately kept $K_2$ fixed, and without that (doubling ε instead) $\delta$ moves with the nudge and the ratio is no longer 2.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - predict a gap, then measure it

Build your own world and predict its eigengap before computing the residual. For example, a ring of six groups, or your own table of positives:

```python
Pi = utils.ring_world(0.3)        # change the tilt, or build your own symmetric non-negative table that sums to 1
print(utils.describe_world(Pi, 1))      # the gap you predicted
noise = utils.marginal_preserving_noise(N_STATES)
print(misalignment_and_bound(Pi, utils.perturb_positives(Pi, 1e-3, noise), 1))
```

A small tilt makes a small gap. Predict the tilt at which the misalignment at ε = 0.001 crosses 0.5, then check.

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reruns all the key runs and draws the figure below. You don't need to run it.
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
Pi_narrow = utils.ring_world(NARROW_TILT)
q1_values = [
    misalignment_and_bound(Pi_narrow, utils.perturb_positives(Pi_narrow, 3e-3, utils.marginal_preserving_noise(N_STATES, seed)), 1)[0]
    for seed in range(50)
]
q1_value = float(np.mean(q1_values))
print(f"Q1: narrow gap, eps = 0.003, mean misalignment over 50 nudge patterns: {q1_value:.3f} (single draws {min(q1_values):.3f} to {max(q1_values):.3f})")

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
q3_answer = "yes" if q3_gap > 0.01 and q3_value < 0.3 else "no"
print(f"Q3: tied world, mu_2 - mu_3 = {q3_gap:.3f}; mean misalignment over 20 nudge patterns, k = 2: {q3_value:.3f}; k = 1: {np.mean(q3_k1):.3f}")

Pi2 = utils.ring_world(WIDE_TILT)
Pi1 = utils.perturb_positives(Pi2, 3e-5, utils.marginal_preserving_noise(N_STATES))
(err_old, bound_old), (err_new, bound_new) = misalignment_and_bound(Pi1, Pi2, 1), misalignment_and_bound(2 * Pi1 - Pi2, Pi2, 1)
q4_value = bound_new / bound_old
print(f"Q4: bound {bound_old:.5f} -> {bound_new:.5f}, ratio {q4_value:.3f}; measured misalignment {err_old:.5f} -> {err_new:.5f}, ratio {err_new / err_old:.3f}")
print(f"key runs took {time.perf_counter() - started:.0f} s")

utils.plot_quiz_runs(
    q1={"per nudge pattern": q1_values, "mean": [q1_value]},
    q2={"state 6, k = 2": [q2_value], "state 6, k = 1": [q2[(1, 6)]], "state 12, k = 2": [q2[(2, 12)]]},
    q3={"k = 2, per nudge": q3_k2, "k = 1, per nudge": q3_k1},
    q4={"bound ratio": [q4_value], "measured ratio": [err_new / err_old]},
)

# The written key must match what these runs produced.
EDGES = {"Q1": [0.30, 0.55, 0.85, 1.10], "Q2": [0.20, 0.50, 0.80, 1.10], "Q4": [1.5, 1.9, 2.1, 2.5]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert quiz.questions["Q3"].key == q3_answer, f"Q3: the key says {quiz.questions['Q3'].key}, but the runs say {q3_answer}"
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
Q2: merge state 0 with state 6, k = 2: 0.644; with k = 1: 0.000; merge with state 12, k = 2: 1.418
Q3: tied world, mu_2 - mu_3 = 0.107; mean misalignment over 20 nudge patterns, k = 2: 0.124; k = 1: 0.685
Q4: bound 0.03998 -&gt; 0.07996, ratio 2.000; measured misalignment 0.00106 -&gt; 0.00213, ratio 2.007
key runs took 0 s
The key matches the runs: {'Q1': 'c', 'Q2': 'c', 'Q3': 'yes', 'Q4': 'c'}
whole notebook so far: 1 s</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

One panel per question, each point one run. **Q1:** the misalignment for each of 50 nudge patterns and their mean. **Q2:** the three merges. **Q3:** the misalignment for 20 nudge patterns, at `k = 2` and `k = 1`. **Q4:** the bound's ratio (exactly 2) and the measured misalignment's ratio.

</details>

## What this quiz tested

- **A small gap protects only on average** (Q1): one nudge can leave the embedding alone or turn it completely, and a single draw is not a result.
- **A lossy rendering is harmless only for the modes it doesn't touch** (Q2): the same merge costs nothing at `k = 1` and a lot at `k = 2`.
- **Uniqueness needs a gap at the cut, not everywhere** (Q3): a tie inside the kept modes is harmless, and one that the cut splits is not.
- **A bound is a formula** (Q4): at a fixed gap, doubling the kernel difference doubles it, whatever the measurement does.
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

[Balestriero and LeCun](https://arxiv.org/abs/2610.39302) also train JEPAs on image and caption data and compare good views with bad ones.
Their repository ([galilai-group/prh-proof](https://github.com/galilai-group/prh-proof)) states roughly 1 to 2 GPU-hours per Flickr arm; that's the authors' estimate, not something this lesson ran.
If you want to try it, it's a GPU job on a cluster, and needs your permission and a time budget before you start. Which of the theorem's assumptions does the Flickr experiment meet, which doesn't it, and which would you test with the toy of Part 3?
The paper's own limitations section is a good place to begin.

## A different proof of a similar claim

[Ziyin and Chuang, *Proof of a perfect platonic representation hypothesis*](https://arxiv.org/abs/2507.01098) prove a related statement for embedded deep linear networks trained with SGD.
Set the two side by side, assumption by assumption: what plays the role of the finite world, of the shared positives, of the rotation-unique solution, and of the population minimiser?
What is the analogue of an eigengap in their setting, and what breaks in each proof when it fails? The two settings explain different things, and neither theorem is the other's special case.

## An alternative to whitening

Whitening (the constraint $\mathbb{E}_p[\Phi\Phi^\top] = I$) is one way to stop collapse. [LeJEPA](https://arxiv.org/abs/2511.08544) uses a different regulariser, SIGReg, which pushes the embedding towards an isotropic Gaussian instead of whitening it.
Does the spectral solution of Part 1 survive that change?
The paper leaves the uniqueness of the minimiser under SIGReg as an assumption. Is it enough for Eq. 3's argument that the minimiser be unique up to a rotation, or do you also need the loss itself to be rotation invariant? What would you have to compute in the toy world to find out?

## The paper's empirical claims

The paper reports that its recipe needs 42 times fewer samples than the baseline it compares with, and trains a text JEPA with 109 million parameters that it compares with language models up to 72 billion parameters on alignment benchmarks. Treat these as author-reported claims.
For each, write down the claim with its number, the comparison it rests on, the cheapest run that could contradict it, and the assumption of Theorem 1 that it does **not** meet (the paper's own limitations section says that no experiment meets all of them).

## What this lesson doesn't show

Everything here is a 24-state or 30-state world with exact eigendecompositions. There is no network, no optimiser and no data, so population minimisers and finite-sample error are outside what we tested.
The bound's empirical looseness (a small fraction of its value on our worlds) is a property of these random worlds and these nudges, and the paper's 18% is a property of theirs.
The tied-world residual depends on which direction a given nudge picks inside the tie, so it is large but not a fixed number. And a theorem that holds for JEPAs with an identity predictor says nothing about models trained differently: whether real models converge is [19.2]'s question.

## Further reading

- Balestriero and LeCun, [*Proving and Improving the Platonic Representation Hypothesis with JEPAs*](https://arxiv.org/abs/2610.39302) (2026): Theorems 1 and 2 and Eq. 3.
- Huh et al., [*The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987) (2024): the hypothesis.
- Ziyin and Chuang, [*Proof of a perfect platonic representation hypothesis*](https://arxiv.org/abs/2507.01098) (2025): a proof for deep linear networks.
- Balestriero and LeCun, [*LeJEPA*](https://arxiv.org/abs/2511.08544) (2025): SIGReg.
'''
