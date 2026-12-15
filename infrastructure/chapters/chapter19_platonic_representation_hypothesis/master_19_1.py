# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Same examples, different coordinates", "icon": "1-circle-fill", "subtitle": "(25%)"},
    {"title": "Noise that looks converged", "icon": "2-circle-fill", "subtitle": "(30%)"},
    {"title": "Local or global? Structure or metric?", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(15%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(10%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [19.1] Measuring Convergence: Kernels, CKA and Mutual Neighbours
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
Here are two matrices of pure Gaussian noise, drawn independently: 1,024 rows (the "examples") by 16,384 columns (the "neurons"). They share nothing.
Their linear CKA, the most popular score for "these two networks represent the data the same way", is **0.94**, close to its maximum of 1.

**Make a prediction first:** what is it if you keep the 1,024 rows but use only 4,096 columns? Write a number down; you'll measure it right after you've built CKA.

The **Platonic Representation Hypothesis** (PRH) says that as models get bigger and better, their representations converge, across architectures and even across vision and language. Before you can test a claim like that you need scores that don't fall for noise, and this lesson builds them on toys where we know the answer.
We use no models at all: noise matrices, a copy of a point cloud in rotated coordinates, stacks of "layers" that share a hidden signal or don't, and clusters of points that we move around. Everything runs on a CPU.

In this section you will:

- build CKA, debiased CKA, mutual k-nearest neighbours and Procrustes retrieval, and check each on a rotated copy and a row-shuffled control;
- watch plain CKA rise with width on pure noise, and fix it with the debiased estimator (the lesson's **signature figure** puts both, and mutual neighbours at chance, on one axis);
- see a maximum over layer pairs manufacture "alignment", and calibrate it with a permutation null of the whole search;
- find a pair of representations with global CKA 0.97 and only 8% shared neighbours, and draw it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [11.1] PCA, SVD and Geometry Controls and [11.2] CCA, SVCCA and Representation Alignment (Parts 1–2).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Three parts of [0.7 Foundations Toolkit](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) are useful companions:
Part 2 (covariance, PCA and a short CKA block), Part 3 (neighbour graphs and a mutual k-NN block) and Part 5 (permutation nulls).
[0.6](../../../chapter0_fundamentals/exercises/part6_fake_interpretability_results/0.6_How_to_Know_When_an_Interpretability_Result_Is_Fake_exercises.ipynb) explains why a search over many analyses needs a null of the whole search.

**The claim we'll test, and who disagrees.** [Huh et al., *The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987) (2024) measure "alignment" between two models as the overlap of each example's nearest neighbours, take the best pair of layers, and report that it grows as language models get better.
[Gröger et al., *An Aristotelian View*](https://arxiv.org/abs/2602.14486) repeat the measurement with a calibrated null and find that what survives is mostly **local**: neighbours agree, global geometry much less.
[You et al., *Structure over Geometry*](https://arxiv.org/abs/2609.27252) reply that what agrees is the **structure** (which examples are joined to which), not the metric.
[Balestriero and LeCun](https://arxiv.org/abs/2610.39302) prove convergence for joint-embedding predictive architectures, under conditions: a finite world, injective renderings, shared symmetric positive pairs, population minimisers, an identity predictor and a rotation-unique solution. We'll come back to those in [19.3].
In this lesson we only build the rulers and find out what each one can be fooled by. [19.2] uses them on real models.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Same examples, different coordinates

Two models never share coordinates, only examples. You'll build scores that compare the table of similarities between examples, and check them on a rotated copy, where every score should say "identical", and on a copy with its rows shuffled, where none should.

> ##### Learning Objectives
>
> - Understand a representation as the n x n similarity matrix of its examples
> - Implement centring, linear CKA, cosine k-nearest neighbours and mutual k-NN
> - Implement orthogonal Procrustes and retrieval, and explain why retrieval needs a map when CKA doesn't

### 2️⃣ Noise that looks converged

Two ways a score can find agreement where there is none: plain CKA grows with width on independent noise, and a maximum over many layer pairs grows with the number of layers. You'll fix the first with a debiased estimator and calibrate the second with a permutation null.

> ##### Learning Objectives
>
> - Measure biased CKA on noise against width and explain why it is about d / (d + n)
> - Implement debiased CKA from the unbiased HSIC estimator
> - Implement a permutation null of the maximum over layer pairs, with one shared re-pairing, and a calibrated p-value
> - Compare it with a single-pair null that is too easy to beat

### 3️⃣ Local or global? Structure or metric?

A global score and a local one can disagree completely. You'll build two altered copies of a cluster world, one that keeps every neighbour and one that keeps the global layout, and measure them with CKA, mutual k-NN and the overlap of minimum spanning trees.

> ##### Learning Objectives
>
> - Implement the minimum spanning tree of a point cloud and the overlap of two trees
> - Find a pair with high CKA and almost no shared neighbours, and the reverse
> - Read the result the way Gröger et al. and You et al. would

### 🎯 Held-out Quiz

Four experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict CKA, mutual k-NN and a null's false-positive rate in settings you haven't run
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

CKNNA, a score between mutual k-NN and CKA; pairing two representations without paired examples; and what this lesson doesn't show.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Everything runs on a CPU: a full run took about 4 minutes on a laptop CPU (an Intel Core Ultra 9 285HX), and any recent CPU should manage it in under 15. The slowest cells are the layer search in Part 2 (about a minute) and the quiz's key runs (about a minute and a half). There are no downloads. Treat the difficulty ratings and time estimates as relative.
'''


# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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
from chapter19_platonic_representation_hypothesis.exercises.part1_measuring_convergence import tests, utils
from chapter19_platonic_representation_hypothesis.exercises.part1_measuring_convergence.utils import (
    N_ITEMS, WIDTHS, layer_stacks, local_global_worlds, make_generator, noise_pair, rotated_organism, shuffle_rows,
)
from chapter19_platonic_representation_hypothesis.exercises.prh_tools import mutual_knn_grid

if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")
    run_started = time.perf_counter()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Same examples, different coordinates
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A representation is a table of similarities

Take two networks and feed both the same 1,024 images. One gives 768 numbers per image, the other 1,024, and neuron 17 of the first has nothing to do with neuron 17 of the second. So we can't compare the coordinates. What we *can* compare is how each network arranges the **examples**: which images it puts close together and which far apart.

So for us a representation is an `[n, d]` matrix `X` with one row per example, and what we compare is its **Gram matrix** `X @ X.T`, the `n x n` table of dot products between examples. Any change of coordinates that keeps dot products, a rotation or a reflection, leaves that table exactly as it was.
Here is a toy: three points at angles 0°, 90° and 45° on the unit circle have the Gram matrix with rows (1, 0, 0.71), (0, 1, 0.71), (0.71, 0.71, 1). Rotate all three by 30° and the table doesn't change. Swap two of the points and two rows *and* two columns swap: the table now pairs example 1 with someone else's similarities.

**CKA** (centred kernel alignment) is a correlation between two such tables. First we **centre** each table, subtracting each row's mean and each column's mean and adding back the overall mean, which is what the Gram matrix would be if we'd centred the data first. Then CKA is the cosine between the two centred tables, read as long vectors:

$$\text{CKA}(X, Y) = \frac{\langle K_X, K_Y\rangle}{\|K_X\|\,\|K_Y\|}, \qquad K_X = H X X^\top H,\quad H = I - \tfrac{1}{n}\mathbf{1}\mathbf{1}^\top.$$

It is 1 for a rotated or rescaled copy and has no notion of "neuron 17". Its trap is the one in the introduction, and it's the subject of Part 2.
Go deeper: [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) has a short CKA block with a picture.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - centre a Gram matrix

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `center_gram(K)`, which returns $HKH$ for an `[n, n]` matrix `K` without building $H$: subtract each column's mean and each row's mean, and add back the overall mean.

<details><summary>Expected output</summary>

`All tests in `test_center_gram` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def center_gram(K: Tensor) -> Tensor:
    """H K H with H = I - 11^T/n."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_center_gram(center_gram)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - linear CKA

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `linear_cka(X, Y)` for `[n, d1]` and `[n, d2]` representations of the same `n` examples, following the formula above. Work in float64 (`.double()`): with 16,384 columns the sums get large.

If every example has the same vector, the centred Gram matrix is zero and CKA is 0/0. Raise a `ValueError` in that case rather than return `nan`: a collapsed representation should stop an analysis, not quietly give a number. Treat a centred Gram matrix as zero when its norm is below `1e-10` times the norm of the uncentred one.

<details><summary>Hint</summary>

`(Kx * Ky).sum()` is the inner product of two matrices read as vectors, and `Kx.norm()` is the Frobenius norm.

</details>

<details><summary>Expected output</summary>

`All tests in `test_linear_cka` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def linear_cka(X: Tensor, Y: Tensor) -> Tensor:
    """Linear CKA with the plain (biased) estimator: the cosine between the two centred Gram matrices."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    X, Y = X.double(), Y.double()
    Gx, Gy = X @ X.T, Y @ Y.T
    Kx, Ky = center_gram(Gx), center_gram(Gy)
    if Kx.norm() <= 1e-10 * Gx.norm() or Ky.norm() <= 1e-10 * Gy.norm():
        raise ValueError("a centred Gram matrix is zero (every example has the same vector): CKA is undefined")
    return (Kx * Ky).sum() / (Kx.norm() * Ky.norm())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_linear_cka(linear_cka)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the introduction's two noise matrices, and your prediction for 4,096 columns.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for d in (16384, 4096):
    A, B = noise_pair(N_ITEMS, d, make_generator(d))
    print(f"two independent noise matrices, n = {N_ITEMS:,}, d = {d:>6,}: linear CKA = {float(linear_cka(A, B)):.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">two independent noise matrices, n = 1,024, d = 16,384: linear CKA = 0.941
two independent noise matrices, n = 1,024, d =  4,096: linear CKA = 0.800</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Two matrices that share nothing score 0.80 at 4,096 columns, and 0.94 at 16,384. So CKA is not measuring a shared structure here: it's measuring width.
Part 2 explains where the number comes from (it is almost exactly d / (d + n)) and builds an estimator that gives about 0 for unrelated matrices at any width. Keep the number in mind: any comparison in which wider models score higher is suspect before it starts.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Neighbours instead of the whole table

CKA compares the whole table, including the similarity between examples that are far apart. Huh et al. use a local score instead: for each example, take its $k$ nearest neighbours in each representation and count how many the two lists share.
The **mutual k-NN** score $m_{NN}$ is that shared fraction, averaged over examples. It is 1 when every example has the same neighbours in both, and about $k / (n-1)$, the chance that a random other example is on both lists, when the two representations are unrelated. With $n = 1{,}024$ and $k = 10$, chance is 0.0098.
We use cosine similarity, as Huh et al. do, and an example is never its own neighbour: if you let it be, every list starts with a free match and the score is inflated by $1/k$.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - k nearest neighbours by cosine

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `knn_indices(X, k)`: for `X` of shape `[..., n, d]` return the indices `[..., n, k]` of each row's `k` most cosine-similar other rows (any order). Supporting leading batch dimensions lets Part 2 do every layer at once. Raise a `ValueError` if a row is the zero vector.

<details><summary>Hint</summary>

Normalise the rows, take `unit @ unit.transpose(-1, -2)`, fill the diagonal with `-inf` (`masked_fill` with `t.eye(n, dtype=t.bool)`), and use `.topk(k, dim=-1).indices`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_knn_indices` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def knn_indices(X: Tensor, k: int) -> Tensor:
    """The `k` nearest neighbours of every example by cosine similarity, self excluded: `[..., n, d]` to `[..., n, k]`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    norms = X.norm(dim=-1, keepdim=True)
    if (norms == 0).any():
        raise ValueError("a zero vector has no cosine similarity")
    unit = X / norms
    similarity = unit @ unit.transpose(-1, -2)
    similarity = similarity.masked_fill(t.eye(X.shape[-2], dtype=t.bool, device=X.device), float("-inf"))
    return similarity.topk(k, dim=-1).indices
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_knn_indices(knn_indices)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - mutual k-NN

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `mutual_knn(X, Y, k)`: for each example, the fraction of its `k` neighbours in `X` that are also among its `k` neighbours in `Y`, averaged over examples.

<details><summary>Hint</summary>

With `nx, ny` of shape `[n, k]`, `(nx[:, :, None] == ny[:, None, :]).any(-1)` marks which of `nx`'s neighbours appear in `ny`'s list.

</details>

<details><summary>Expected output</summary>

`All tests in `test_mutual_knn` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mutual_knn(X: Tensor, Y: Tensor, k: int = 10) -> Tensor:
    """The average over examples of the fraction of their `k` neighbours that X and Y agree on."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    nx, ny = knn_indices(X, k), knn_indices(Y, k)
    shared = (nx[:, :, None] == ny[:, None, :]).any(-1).sum(-1)
    return (shared.double() / k).mean()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mutual_knn(mutual_knn)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Retrieval needs a map

CKA and mutual k-NN never look at coordinates. A different question does: given an example's vector in `X`, can you find its partner among the rows of `Y`? With **retrieval@1** we take each row of `X`, find the most cosine-similar row of `Y`, and count how often it is the right one.
That only makes sense once the two are in the same coordinates, so first we fit a map. The best *orthogonal* map (a rotation or reflection, which keeps every distance) from `X` to `Y` is the **orthogonal Procrustes** solution, which you met in [11.2]: if $X^\top Y = U \Sigma V^\top$, then $R = UV^\top$ minimises $\|XR - Y\|_F$.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - Procrustes and retrieval@1

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `fit_procrustes(X, Y)`, which returns the orthogonal `[d, d]` matrix `R` making `X @ R` closest to `Y`, and `retrieval_at_1(X, Y)`, the fraction of rows `i` whose most cosine-similar row of `Y` is row `i`.

<details><summary>Hint</summary>

`t.linalg.svd(X.T @ Y)` returns `U, S, Vh`, and $V^\top$ is `Vh`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_fit_procrustes` passed!`
`All tests in `test_retrieval_at_1` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fit_procrustes(X: Tensor, Y: Tensor) -> Tensor:
    """The orthogonal matrix R that makes `X @ R` as close to `Y` as possible."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    U, _, Vh = t.linalg.svd(X.double().T @ Y.double())
    return U @ Vh
    # END SOLUTION


def retrieval_at_1(X: Tensor, Y: Tensor) -> Tensor:
    """The fraction of examples whose nearest row of Y (cosine) is its own pair."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    unit_x, unit_y = X / X.norm(dim=-1, keepdim=True), Y / Y.norm(dim=-1, keepdim=True)
    nearest = (unit_x @ unit_y.T).argmax(-1)
    return (nearest == t.arange(len(X), device=X.device)).double().mean()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_procrustes(fit_procrustes)
    tests.test_retrieval_at_1(retrieval_at_1)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The rotation organism

Our first world: 1,024 points in 10 Gaussian clusters in 64 dimensions, `X`, and the same points in randomly rotated coordinates, `Y = X @ R`. As a control we also shuffle all of `Y`'s rows, so that row `i` of `Y` belongs to a different example: same points, broken pairing.
Every score we built should call `X` and `Y` identical and the shuffled copy unrelated.

**Make a prediction first:** before fitting any map, what is retrieval@1 from `X` to `Y`, the rotated copy of the very same points?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

X, Y, R, labels = rotated_organism(seed=0)
Y_shuffled = shuffle_rows(Y, 1.0, make_generator(1))
train, test = slice(0, 512), slice(512, None)
R_fit = fit_procrustes(X[train], Y[train]).float()
print(f"rotated copy:  CKA {float(linear_cka(X, Y)):.3f}, mutual k-NN {float(mutual_knn(X, Y)):.3f}")
print(f"               retrieval@1 without a map {float(retrieval_at_1(X[test], Y[test])):.3f} (chance {1 / 512:.3f})")
print(f"               retrieval@1 after Procrustes fitted on the other 512 pairs {float(retrieval_at_1(X[test] @ R_fit, Y[test])):.3f}")
print(f"shuffled rows: CKA {float(linear_cka(X, Y_shuffled)):.3f}, mutual k-NN {float(mutual_knn(X, Y_shuffled)):.3f} (chance {10 / (N_ITEMS - 1):.4f})")
utils.plot_gram_matrices(X, Y, Y_shuffled, labels)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/gram_matrices.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">rotated copy:  CKA 1.000, mutual k-NN 1.000
               retrieval@1 without a map 0.000 (chance 0.002)
               retrieval@1 after Procrustes fitted on the other 512 pairs 1.000
shuffled rows: CKA 0.008, mutual k-NN 0.011 (chance 0.0098)</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The rotated copy scores 1.000 on both CKA and mutual k-NN, and its Gram matrix (middle) is the same picture as `X`'s (left): ten bright blocks, one per cluster.
Yet retrieval without a map is 0.000: in raw coordinates, a point's nearest row of `Y` is almost never its own partner, because the axes are scrambled. After Procrustes, fitted on 512 pairs and tested on the other 512, retrieval is 1.000.
So "the same representation" means the same similarities, and retrieval asks something stronger, that the coordinates line up, which is why every retrieval result needs a map fitted on held-out pairs.

The shuffled control drops to chance on both scores (CKA 0.008, mutual k-NN 0.011 against a chance level of 0.0098), and its Gram matrix (right) loses the blocks: the pairing of examples is the only thing these scores look at.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A representation, for comparing models, is its `n x n` table of similarities between examples. Rotations and rescalings don't change it; shuffling the rows destroys it.
- Linear CKA is the cosine between two centred Gram matrices; mutual k-NN is the fraction of nearest neighbours two representations share (chance about $k/(n-1)$).
- Retrieval asks for matching coordinates, so it needs a map, fitted on other pairs: on the rotated copy it goes from 0.000 to 1.000.
- And CKA already failed once: 0.94 on two noise matrices that share nothing.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Noise that looks converged
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why plain CKA grows with width

Look at the Gram matrix of a noise matrix with `d` columns. Each diagonal entry is a row's squared length, about `d`. Each off-diagonal entry is a dot product of two independent rows, about $\pm\sqrt d$.
So for wide noise the Gram matrix is close to `d` times the identity, and so is the other noise matrix's. Two near-identity tables look alike, and CKA rewards that: the diagonal, which says only "every example is similar to itself", is the shared part.
Working the expectations through gives CKA $\approx d / (d + n)$ for two independent isotropic noise matrices: with `n = 1,024`, that's 0.50 at `d = 1,024` and 0.94 at 16,384. It isn't a rounding error. It is the dominant term whenever `d` is comparable to `n`, which is exactly the regime of hidden states (thousands of neurons) on a few thousand probe examples.

We'll measure it across widths, and next to it two controls: mutual k-NN on the same noise, and plain CKA between a matrix and its own rotated copy with its rows shuffled, which should be as unrelated as two noise matrices.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sweep = {"biased": [], "biased_shuffled": [], "mnn": [], "chance": []}
for d in WIDTHS:
    A, B = noise_pair(N_ITEMS, d, make_generator(100 + d))
    g = make_generator(200 + d)
    orthogonal = (A[:, t.randperm(d, generator=g)] * (2 * t.randint(0, 2, (d,), generator=g) - 1))  # a signed permutation is a rotation
    sweep["biased"].append(float(linear_cka(A, B)))
    sweep["biased_shuffled"].append(float(linear_cka(A, shuffle_rows(orthogonal, 1.0, g))))
    sweep["mnn"].append(float(mutual_knn(A, B)))
    sweep["chance"].append(10 / (N_ITEMS - 1))
    print(f"d = {d:>6,}: biased CKA {sweep['biased'][-1]:.3f} (d/(d+n) = {d / (d + N_ITEMS):.3f}), rotated copy with shuffled rows {sweep['biased_shuffled'][-1]:.3f}, mutual k-NN {sweep['mnn'][-1]:.4f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">d =     16: biased CKA 0.015 (d/(d+n) = 0.015), rotated copy with shuffled rows 0.015, mutual k-NN 0.0098
d =     64: biased CKA 0.057 (d/(d+n) = 0.059), rotated copy with shuffled rows 0.057, mutual k-NN 0.0106
d =    256: biased CKA 0.200 (d/(d+n) = 0.200), rotated copy with shuffled rows 0.200, mutual k-NN 0.0117
d =  1,024: biased CKA 0.500 (d/(d+n) = 0.500), rotated copy with shuffled rows 0.499, mutual k-NN 0.0125
d =  4,096: biased CKA 0.800 (d/(d+n) = 0.800), rotated copy with shuffled rows 0.800, mutual k-NN 0.0100
d = 16,384: biased CKA 0.941 (d/(d+n) = 0.941), rotated copy with shuffled rows 0.941, mutual k-NN 0.0114</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Plain CKA follows d / (d + n) to within a few thousandths at every width, from 0.015 at 16 columns to 0.941 at 16,384. The shuffled control, a copy of the *same* matrix whose pairing we broke, gives the same numbers, so the score is coming from the width and not from anything the two matrices share.
Mutual k-NN stays near its chance level of 0.0098 at every width (between 0.0098 and 0.0125): a local score has no diagonal to reward. That doesn't make it safe, as the second half of this part shows.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Debiased CKA

The fix is to stop rewarding the diagonal. CKA is built from the **HSIC**, $\langle K_X, K_Y\rangle$ between centred kernels, scaled by $1/n^2$. Its plain estimator averages over all pairs of examples *including* each example with itself, and those $n$ self-pairs are the near-identity part.
The **unbiased HSIC estimator** (Song et al., 2012) averages only over distinct examples. With the diagonals of $K$ and $L$ (uncentred Gram matrices) set to zero, written $\tilde K, \tilde L$:

$$\text{HSIC}_u(K, L) = \frac{1}{n(n-3)}\left[\langle \tilde K, \tilde L\rangle + \frac{\mathbf 1^\top \tilde K \mathbf 1 \cdot \mathbf 1^\top \tilde L \mathbf 1}{(n-1)(n-2)} - \frac{2}{n-2}\, \mathbf 1^\top \tilde K \tilde L \mathbf 1\right],$$

and **debiased CKA** is $\text{HSIC}_u(K, L) / \sqrt{\text{HSIC}_u(K, K)\,\text{HSIC}_u(L, L)}$. The second and third terms do the centring without ever touching a self-pair. For independent representations its expectation is 0 at any width, and for a rotated copy it is still exactly 1. Unlike plain CKA it can come out slightly negative.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - debiased CKA

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `debiased_cka(X, Y)` with the formula above, in float64. It needs at least 4 examples (raise a `ValueError` otherwise), and if the denominator isn't positive raise a `ValueError` too.
The test checks your function against the estimator's definition as an average over all ordered 4-tuples of distinct examples on 7 examples, then checks that it gives about 0 on independent noise at three widths and 1 on a rotated copy. Plain CKA fails the noise check.

<details><summary>Hint</summary>

Write a helper `hsic_u(K, L)`. `K - t.diag(t.diag(K))` zeroes the diagonal, $\mathbf 1^\top \tilde K \mathbf 1$ is `K.sum()`, and $\mathbf 1^\top \tilde K \tilde L \mathbf 1$ is `K.sum(0) @ L.sum(0)` (both are symmetric).

</details>

<details><summary>Expected output</summary>

`All tests in `test_debiased_cka` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def debiased_cka(X: Tensor, Y: Tensor) -> Tensor:
    """Linear CKA built on the unbiased HSIC estimator: about 0 for independent representations at any width."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    X, Y = X.double(), Y.double()
    n = X.shape[0]
    if n < 4:
        raise ValueError("the unbiased HSIC estimate needs at least 4 examples")

    def hsic_u(K: Tensor, L: Tensor) -> Tensor:
        K, L = K - t.diag(t.diag(K)), L - t.diag(t.diag(L))
        first = (K * L).sum()
        second = K.sum() * L.sum() / ((n - 1) * (n - 2))
        third = 2 * (K.sum(0) @ L.sum(0)) / (n - 2)
        return (first + second - third) / (n * (n - 3))

    K, L = X @ X.T, Y @ Y.T
    denominator = hsic_u(K, K) * hsic_u(L, L)
    if denominator <= 0:
        raise ValueError("the unbiased HSIC of a representation with itself is not positive: CKA is undefined")
    return hsic_u(K, L) / denominator.sqrt()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_debiased_cka(debiased_cka)
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sweep["debiased"], sweep["debiased_true"] = [], []
for d in WIDTHS:
    A, B = noise_pair(N_ITEMS, d, make_generator(100 + d))
    g = make_generator(200 + d)
    orthogonal = (A[:, t.randperm(d, generator=g)] * (2 * t.randint(0, 2, (d,), generator=g) - 1))
    sweep["debiased"].append(float(debiased_cka(A, B)))
    sweep["debiased_true"].append(float(debiased_cka(A, orthogonal)))
    print(f"d = {d:>6,}: debiased CKA on independent noise {sweep['debiased'][-1]:+.4f}, on a rotated copy {sweep['debiased_true'][-1]:.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">d =     16: debiased CKA on independent noise -0.0006, on a rotated copy 1.000
d =     64: debiased CKA on independent noise -0.0016, on a rotated copy 1.000
d =    256: debiased CKA on independent noise -0.0003, on a rotated copy 1.000
d =  1,024: debiased CKA on independent noise -0.0002, on a rotated copy 1.000
d =  4,096: debiased CKA on independent noise -0.0007, on a rotated copy 1.000
d = 16,384: debiased CKA on independent noise -0.0018, on a rotated copy 1.000</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The search over layer pairs

Huh et al. don't compare one layer of each model. They compute mutual k-NN for **every pair of layers** (each language-model layer against each vision-model layer) and report the maximum. That's a reasonable thing to want, since we don't know where in a network the shared structure lives, but a maximum over many noisy numbers is larger than any one of them.
With 12 layers per model that's 144 scores, and their maximum is above chance even when nothing is shared.

To tell how large a maximum is "large", we need its distribution when nothing is shared, a **null**. We get one by **re-pairing**: shuffle which example of model B goes with which example of model A, recompute the whole search, and take the maximum again. Do that a few hundred times.
Two details decide whether the null is right:

- **one permutation for every layer.** A re-pairing is a statement about examples ("example 5 of A goes with example 812 of B"), so it must be the same in every layer of B; the layers of one model stay as correlated with each other as they really are.
- **the null of the maximum, not of one pair.** The observed number is a maximum over 144 pairs, so it must be compared with maxima over 144 pairs. Comparing it with the spread of a *single* layer pair's score makes every search look significant.

The p-value is then $(1 + \#\{\text{null draws} \ge \text{observed}\}) / (1 + \#\text{draws})$, which is never 0: with 200 draws the smallest possible p is 1/201 = 0.005.
Go deeper: [0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds permutation nulls from scratch.

We give you `mutual_knn_grid(As, Bs, k)`, a batched version of your `mutual_knn` that scores every layer of a stack `[La, n, d]` against every layer of `[Lb, n, d]` at once and returns `[La, Lb]`.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - re-pair, take the null of the maximum, and calibrate

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement three functions:

- `permute_rows(stack, generator)`: draw **one** random permutation of the `n` examples (`t.randperm(n, generator=generator)`) and apply it to the rows of every layer of a `[layers, n, d]` stack.
- `null_of_max(As, Bs, n_perm, generator, statistic=mutual_knn_grid)`: `n_perm` draws of the maximum of `statistic(As, permute_rows(Bs, generator))` over all layer pairs, as a tensor of shape `[n_perm]`.
- `calibrated_p(observed, null)`: the p-value above.

The test runs your null on 20 datasets of stacks with no shared signal and checks that the p-values look uniform (mean about 0.5), including on stacks whose layers are all identical; then that a planted shared signal gives a small p.
A single-pair null fails the first check by giving too many small p; a null that permutes each layer independently fails the identical-layers check by giving too few.

<details><summary>Hint</summary>

`stack[:, permutation]` permutes the rows of every layer at once.

</details>

<details><summary>Expected output</summary>

`All tests in `test_permute_rows` passed!`
`All tests in `test_calibrated_p` passed!`
`All tests in `test_null_of_max` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def permute_rows(stack: Tensor, generator: t.Generator) -> Tensor:
    """Re-pair the examples: ONE permutation applied to the rows of every layer of `[layers, n, d]`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    permutation = t.randperm(stack.shape[1], generator=generator).to(stack.device)
    return stack[:, permutation]
    # END SOLUTION


def null_of_max(As: Tensor, Bs: Tensor, n_perm: int, generator: t.Generator, statistic=mutual_knn_grid) -> Tensor:
    """The null distribution of the maximum of `statistic(As, Bs)` over all layer pairs, re-pairing the examples."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return t.stack([statistic(As, permute_rows(Bs, generator)).max() for _ in range(n_perm)])
    # END SOLUTION


def calibrated_p(observed: Tensor | float, null: Tensor) -> float:
    """(1 + number of null draws at least as large as `observed`) / (1 + number of draws)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return float((1 + (null >= observed).sum()) / (1 + len(null)))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_permute_rows(permute_rows)
    tests.test_calibrated_p(calibrated_p)
    tests.test_null_of_max(null_of_max, mutual_knn_grid, calibrated_p, layer_stacks)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the search itself. `layer_stacks(n, width, layers, signal, generator)` makes two models' layers shaped like a residual stream: each layer is the previous one plus a little fresh noise, so neighbouring layers are highly correlated, and the two models share an 8-dimensional hidden signal scaled by `signal`. With `signal = 0` they share nothing.
We run the search with 1, 3, 6 and 12 layers per model (1,024 examples, width 256, k = 10, 200 permutations), and calibrate the same observed maximum two ways: against the null of the whole search, and against a single-pair null (the spread of the last layer pair's score under re-pairing). Then one run with a planted signal.

**Make a prediction first:** with 12 layers per model and no shared signal, what p does the single-pair null give the observed maximum?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

started = time.perf_counter()
layer_counts, raw_max, right_band, single_band = [1, 3, 6, 12], [], [], []
for layers in layer_counts:
    As, Bs = layer_stacks(N_ITEMS, 256, layers, 0.0, make_generator(10 + layers))
    observed = mutual_knn_grid(As, Bs).max()
    null = null_of_max(As, Bs, 200, make_generator(1))
    single = null_of_max(As[-1:], Bs[-1:], 200, make_generator(2))  # wrong: the null of one layer pair
    raw_max.append(float(observed))
    right_band.append(float(null.quantile(0.95)))
    single_band.append(float(single.quantile(0.95)))
    print(f"{layers:>2} layers per model: raw maximum {float(observed):.4f}; p against the null of the search {calibrated_p(observed, null):.3f}, against a single-pair null {calibrated_p(observed, single):.3f}")
As, Bs = layer_stacks(N_ITEMS, 256, 12, 0.2, make_generator(7))
observed = mutual_knn_grid(As, Bs).max()
print(f"12 layers, planted signal 0.2: raw maximum {float(observed):.3f}, p against the null of the search {calibrated_p(observed, null_of_max(As, Bs, 200, make_generator(1))):.3f}")
print(f"(took {time.perf_counter() - started:.0f} s)")
utils.plot_layer_search(layer_counts, raw_max, right_band, single_band, "No shared signal: the maximum over layer pairs grows with the search")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/layer_search.png" width="650">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"> 1 layers per model: raw maximum 0.0116; p against the null of the search 0.095, against a single-pair null 0.070
 3 layers per model: raw maximum 0.0119; p against the null of the search 0.328, against a single-pair null 0.060
 6 layers per model: raw maximum 0.0123; p against the null of the search 0.498, against a single-pair null 0.035
12 layers per model: raw maximum 0.0132; p against the null of the search 0.373, against a single-pair null 0.010
12 layers, planted signal 0.2: raw maximum 0.169, p against the null of the search 0.005
(took 76 s)</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

With no shared signal the raw maximum over layer pairs rises from 0.0116 with one layer per model to 0.0132 with 12, all of it from searching more pairs. Against the single-pair null the same numbers look better and better: p falls from 0.070 to 0.010, and at 12 layers you'd report "significant alignment" between two models that share nothing.
The null of the whole search rises with the raw maximum (the blue line stays above the red one), and its p-values (0.095, 0.328, 0.498, 0.373) look like what they are, draws from a uniform distribution. With a planted signal (0.2) the raw maximum is 0.169 and p = 0.005, the smallest possible with 200 permutations: the right null costs no power when there is something to find.
Notice also the scale: every number here is between 0.011 and 0.014, around a chance level of 0.0098. On real models the maximum is larger, and so is the room for a search to manufacture it.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- Plain CKA on two independent noise matrices is about d / (d + n): it measures width, because both Gram matrices are close to `d` times the identity. Debiased CKA, which never uses an example's similarity to itself, is about 0 at every width and still 1 on a rotated copy.
- Mutual k-NN stays at chance on noise, but its maximum over layer pairs grows with the number of pairs searched.
- A search needs the null of the whole search: re-pair the examples with one permutation for every layer, redo the search, take the maximum. A single pair's null makes a search of 12 layers look significant when nothing is shared.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Local or global? Structure or metric?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two altered copies of one world

CKA compares the whole similarity table, so the far-apart pairs, which are most of the pairs, dominate it. Mutual k-NN looks only at each example's few closest. These can disagree, and when they do, they say different things about "convergence".
We build one world, `X`: 8 clusters of 128 points in 32 dimensions. Then two altered copies:

- **(a) same neighbours, new layout.** Every point keeps its offset inside its cluster, but the clusters move to new places and each is rescaled by 0.2, 1 or 3. Locally nothing changes; globally the picture is different.
- **(b) same layout, new neighbours.** The clusters stay where they are, but every point is redrawn at a new random position inside its own cluster. Globally nothing changes; locally every neighbour list is new.

A third score helps separate *which examples are joined* from *how far apart they are*: the **minimum spanning tree** (MST), the shortest set of edges that connects every point. Its edges say who is joined to whom, and they don't change if you stretch distances while keeping their order.
You et al. compare models by how many MST edges they share. Kruskal's algorithm builds the tree: sort all pairs by distance, and add an edge whenever it joins two points that aren't connected yet (a union-find structure tracks that).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - minimum spanning tree and edge overlap

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `mst_edges(X)`, which returns the set of edges `(i, j)` with `i < j` of the Euclidean minimum spanning tree of the rows of `X`, and `edge_overlap(edges_a, edges_b)`, the fraction of A's edges that B also has. The test compares your tree's total length with `scipy.sparse.csgraph.minimum_spanning_tree`.

<details><summary>Hint</summary>

`t.cdist` gives all distances and `t.triu_indices(n, n, 1)` lists the pairs with `i < j`. For union-find, keep `parent = list(range(n))` and a `find(i)` that follows parents to the root; two points are connected when they have the same root. Stop once you have `n - 1` edges.

</details>

<details><summary>Expected output</summary>

`All tests in `test_mst_edges` passed!`
`All tests in `test_edge_overlap` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mst_edges(X: Tensor) -> set[tuple[int, int]]:
    """The edges (i < j) of the Euclidean minimum spanning tree of the rows of X, by Kruskal's algorithm."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = X.shape[0]
    distance = t.cdist(X.double(), X.double())
    rows, cols = t.triu_indices(n, n, 1)
    order = distance[rows, cols].argsort().tolist()
    rows, cols = rows.tolist(), cols.tolist()
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges: set[tuple[int, int]] = set()
    for e in order:
        a, b = find(rows[e]), find(cols[e])
        if a != b:
            parent[a] = b
            edges.add((rows[e], cols[e]))
            if len(edges) == n - 1:
                break
    return edges
    # END SOLUTION


def edge_overlap(edges_a: set[tuple[int, int]], edges_b: set[tuple[int, int]]) -> float:
    """The fraction of A's edges that B also has."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return len(edges_a & edges_b) / len(edges_a)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mst_edges(mst_edges)
    tests.test_edge_overlap(edge_overlap)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
First copy (a). Before you run the second cell, make your prediction.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

Xw, Ya, Yb, world_labels = local_global_worlds(seed=0)
edge_sets = {"X": mst_edges(Xw), "Ya": mst_edges(Ya), "Yb": mst_edges(Yb)}

def three_scores(Y: Tensor, key: str) -> tuple[float, float, float]:
    return float(linear_cka(Xw, Y)), float(mutual_knn(Xw, Y)), edge_overlap(edge_sets["X"], edge_sets[key])

scores_a = three_scores(Ya, "Ya")
print(f"(a) same neighbours, new layout: CKA {scores_a[0]:.3f}, mutual k-NN {scores_a[1]:.3f}, MST edge overlap {scores_a[2]:.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">(a) same neighbours, new layout: CKA 0.728, mutual k-NN 0.710, MST edge overlap 0.993</pre>

</details>

**Make a prediction first:** copy (b) keeps every cluster where it was and redraws each point inside its own cluster. What will its CKA and its mutual k-NN be: both high, both low, or one of each?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

scores_b = three_scores(Yb, "Yb")
print(f"(b) same layout, new neighbours: CKA {scores_b[0]:.3f}, mutual k-NN {scores_b[1]:.3f}, MST edge overlap {scores_b[2]:.3f}")
rotated = Xw @ utils.random_rotation(32, make_generator(3))
print(f"control, a rotated copy: CKA {float(linear_cka(Xw, rotated)):.3f}, mutual k-NN {float(mutual_knn(Xw, rotated)):.3f}, MST edge overlap {edge_overlap(edge_sets['X'], mst_edges(rotated)):.3f}")
shuffled = shuffle_rows(Xw, 1.0, make_generator(4))
print(f"control, shuffled rows: CKA {float(linear_cka(Xw, shuffled)):.3f}, mutual k-NN {float(mutual_knn(Xw, shuffled)):.3f}, MST edge overlap {edge_overlap(edge_sets['X'], mst_edges(shuffled)):.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">(b) same layout, new neighbours: CKA 0.971, mutual k-NN 0.076, MST edge overlap 0.017
control, a rotated copy: CKA 1.000, mutual k-NN 1.000, MST edge overlap 1.000
control, shuffled rows: CKA 0.006, mutual k-NN 0.010, MST edge overlap 0.001</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

(b) is the point of this part: CKA is 0.971, close to a rotated copy's, while only 8% of the neighbours agree (mutual k-NN 0.076) and 2% of the tree's edges (0.017). The layout of the clusters is most of what CKA sees, and (b) kept it.
(a) is the reverse: every neighbour list survives, so mutual k-NN is 0.710 and the tree is almost unchanged (0.993), while CKA drops to 0.728 because the clusters moved and changed size. Mutual k-NN isn't 1 because rescaling a cluster changes which points of *other* clusters are nearest to its edge points.
The controls behave: the rotated copy scores 1.000 on all three, and shuffled rows score at chance on all three (CKA 0.006, mutual k-NN 0.010, edge overlap 0.001).

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature figure

On the left, the scores against width on noise from Part 2, with their controls: plain CKA rising along d / (d + n), the shuffled copy on top of it, debiased CKA at 0 on noise and at 1 on a rotated copy, and mutual k-NN on its chance line.
On the right, the 2×2 from this part drawn as trees: every picture uses the same 2-D layout of `X`'s points (its top two principal components), and only the edges change.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

centred = Xw - Xw.mean(0)
layout = centred @ t.linalg.svd(centred, full_matrices=False).Vh[:2].T
utils.plot_signature(sweep, Xw, Ya, Yb, edge_sets, layout)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/signature.png" width="1300">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The left panel is the reason for everything in [19.2]: on data with no shared structure at all, the most popular score rises with width to 0.94, and only the debiased version and the local score stay where they should. Any comparison of models of different widths needs the debiased estimator, or a null.

The right three panels are the reason we report two scores. In (a), X's tree survives almost edge for edge (blue), though CKA dropped. In (b), nearly every edge is new (red), though CKA is 0.97. A paper that reports only CKA would call (b) "converged"; one that reports only mutual k-NN would call (a) converged and (b) unrelated.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Change `n` and `d` below and predict plain CKA on noise before you run the cell, then check the formula d / (d + n). Try `n` much larger than `d`, and `d` much larger than `n`. Then swap in `debiased_cka`: how small does `n` have to get before its spread over seeds is larger than you'd accept?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

n, d = 512, 2048
A, B = noise_pair(n, d, make_generator(0))
print(f"n = {n}, d = {d}: plain CKA {float(linear_cka(A, B)):.3f} (d/(d+n) = {d / (d + n):.3f}), debiased CKA {float(debiased_cka(A, B)):+.4f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">n = 512, d = 2048: plain CKA 0.800 (d/(d+n) = 0.800), debiased CKA -0.0019</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- A global score (CKA) and a local one (mutual k-NN) can disagree completely: (b) keeps the layout and scores CKA 0.97 with almost no shared neighbours, and (a) keeps the neighbours with a lower CKA.
- The MST overlap follows the neighbours: it asks which examples are joined, not how far apart they are.
- Gröger et al. would read a pair like (a) as "the calibrated support is local". You et al. would add that what agrees is the structure, the tree, rather than the metric. Neither reading is available if you measure only one score.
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
You've built four rulers and found what fools two of them. We ran four more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran: **Easy** is something you built, used on a case it was designed for; **Medium** is one setting beyond the range you ran; **Hard** is a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and a neighbouring interval earns half. There are 10 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

**The baseline.** In your runs, plain CKA on noise followed d / (d + n) with n = 1,024; the rotated organism scored mutual k-NN 1.000 and its fully shuffled copy 0.011; with 12 layers per model and no signal, the single-pair null gave p = 0.010; and debiased CKA on noise at n = 1,024 stayed within a few thousandths of 0.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A square noise matrix &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 you measured plain CKA between two independent noise matrices with n = 1,024 rows at six widths.

**This question changes.** The number of rows: n = 4,096, at d = 4,096 columns.

```diff
- A, B = noise_pair(N_ITEMS, d, make_generator(100 + d))
+ A, B = noise_pair(4096, 4096, make_generator(0))
```

**What is plain (biased) linear CKA?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.30 | 0.30 to 0.70 | 0.70 to 0.90 | above 0.90 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Half the rows shuffled &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 1 the rotated organism scored mutual k-NN 1.000, and with all of its rows shuffled 0.011.

**This question changes.** The fraction of `Y`'s rows that are shuffled: half of them, chosen at random (the other half stay paired). Three seeds for the shuffle.

```diff
- Y_shuffled = shuffle_rows(Y, 1.0, make_generator(1))
+ Y_shuffled = shuffle_rows(Y, 0.5, make_generator(seed))   # seed = 0, 1, 2
```

**What is mutual k-NN (k = 10) between `X` and the half-shuffled `Y`?** The answer is the mean over the three seeds.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.20 | 0.20 to 0.35 | 0.35 to 0.65 | above 0.65 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. A deeper search with the wrong null &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 you calibrated the maximum over layer pairs of stacks with no shared signal against a single-pair null, for up to 12 layers per model, one dataset per layer count.

**This question changes.** 36 layers per model, and 20 independent datasets (512 examples, width 256, 200 permutations each).

```diff
- As, Bs = layer_stacks(N_ITEMS, 256, layers, 0.0, make_generator(10 + layers))
+ As, Bs = layer_stacks(512, 256, 36, 0.0, make_generator(500 + dataset))   # dataset = 0, ..., 19
  single = null_of_max(As[-1:], Bs[-1:], 200, make_generator(2))
```

**In what fraction of the 20 datasets is the single-pair p at most 0.05?** (This is the false-positive rate at α = 0.05; a correct test gives about 0.05.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.30 | 0.30 to 0.60 | 0.60 to 0.90 | above 0.90 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Debiased CKA with few examples &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 debiased CKA on independent noise with n = 1,024 examples stayed within a few thousandths of 0 at every width up to 16,384.

**This question changes.** Only n = 256 examples, at d = 16,384 columns (where plain CKA would be 0.985). Ten seeds.

```diff
- A, B = noise_pair(N_ITEMS, d, make_generator(100 + d))
+ A, B = noise_pair(256, 16384, make_generator(seed))   # seed = 0, ..., 9
```

**What is debiased CKA?** The answer is the mean over the ten seeds.

| a | b | c | d | e |
|---|---|---|---|---|
| below -0.05 | -0.05 to -0.01 | -0.01 to 0.01 | 0.01 to 0.05 | above 0.05 |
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
from quiz import Interval, Quiz

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",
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
    "Q1": Interval("c", points=2),
    "Q2": Interval("c", points=3),
    "Q3": Interval("e", points=3),
    "Q4": Interval("c", points=2),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a square noise matrix</summary>

Run it yourself, it takes a second:

```python
A, B = noise_pair(4096, 4096, make_generator(0))
print(linear_cka(A, B))
```

Plain CKA is **0.5000** at n = d = 4,096, against d / (d + n) = 0.5.

**Answer: c.**

**The mental model.** The formula from Part 2 depends only on the ratio of `d` to `n`: both Gram matrices are close to `d` times the identity, and with `d = n` the diagonal makes up half of what CKA sees. Making both larger doesn't make it go away.

If you chose a or b, you expected more examples to wash the bias out; it scales with `d` as well. If you chose d or e, you remembered the 0.94 but not where it came from.
</details>

<details>
<summary>Reveal - Q2: half the rows shuffled</summary>

With half the rows shuffled, mutual k-NN is **0.253, 0.270 and 0.272, mean 0.265,** (seeds 0, 1 and 2), against 1.000 unshuffled and 0.011 fully shuffled.

**Answer: c.**

**The mental model.** A neighbour is shared only if both the example and its neighbour are still in place in `Y`: each survives with probability one half, so about $(1 - f)^2 = 0.25$ of the neighbour lists survive, not $1 - f = 0.5$. Mutual k-NN is a score of *pairs* of examples, so damage to the pairing counts twice.

If you chose d, you expected the score to fall linearly with the fraction shuffled.
</details>

<details>
<summary>Reveal - Q3: a deeper search with the wrong null</summary>

With 36 layers per model and nothing shared, the single-pair p was at most 0.05 in **all 20 (a rate of 1.00; the largest single-pair p was 0.025)** of the 20 datasets.

**Answer: e.**

**The mental model.** The observed number is a maximum over 36 × 36 = 1,296 layer pairs, and the single-pair null describes one pair. Part 2's raw maximum grew with every layer you added while the single pair's 95th percentile stayed put, and at 12 layers it was already above it.
At 36 layers the maximum is above essentially every single-pair draw, so almost every dataset "finds" alignment.

If you chose a, you expected the wrong null to be only slightly too lenient. It isn't slightly wrong: its false-positive rate goes to 1 as the search grows.
</details>

<details>
<summary>Reveal - Q4: debiased CKA with few examples</summary>

Over ten seeds, debiased CKA at n = 256, d = 16,384 is **between −0.0066 and +0.0078 per seed (standard deviation 0.0047), with a mean of −0.0001**.

**Answer: c.**

**The mental model.** The unbiased estimator's expectation is 0 for independent representations at any `n` and `d`; what small `n` changes is its spread, not its centre. The mean over ten seeds sits within 0.01 of 0 while plain CKA would say 0.985.

If you chose d or e, you expected the bias to come back at small `n`. If you chose a or b, you expected the correction to overshoot.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Rerun Q2 with a fraction of 0.25 and check $(1 - f)^2$:

```python
X, Y, _, _ = rotated_organism(seed=0)
print(mutual_knn(X, shuffle_rows(Y, 0.25, make_generator(0))), (1 - 0.25) ** 2)
```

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
A, B = noise_pair(4096, 4096, make_generator(0))
q1_value = float(linear_cka(A, B))
print(f"Q1: plain CKA at n = d = 4,096: {q1_value:.4f}")

X, Y, _, _ = rotated_organism(seed=0)
q2_values = [float(mutual_knn(X, shuffle_rows(Y, 0.5, make_generator(seed)))) for seed in range(3)]
q2_value = float(np.mean(q2_values))
print(f"Q2: mutual k-NN with half the rows shuffled, seeds 0-2: {[round(v, 3) for v in q2_values]}; mean {q2_value:.3f}")

q3_p = []
for dataset in range(20):
    As, Bs = layer_stacks(512, 256, 36, 0.0, make_generator(500 + dataset))
    observed = mutual_knn_grid(As, Bs).max()
    q3_p.append(calibrated_p(observed, null_of_max(As[-1:], Bs[-1:], 200, make_generator(2))))
q3_value = float(np.mean(np.array(q3_p) <= 0.05))
print(f"Q3: single-pair p over 20 datasets, 36 layers: {[round(p, 3) for p in q3_p]}; fraction at most 0.05: {q3_value:.2f}")

q4_values = [float(debiased_cka(*noise_pair(256, 16384, make_generator(seed)))) for seed in range(10)]
q4_value = float(np.mean(q4_values))
print(f"Q4: debiased CKA at n = 256, d = 16,384, seeds 0-9: {[round(v, 4) for v in q4_values]}; mean {q4_value:+.4f} (sd over seeds {np.std(q4_values):.4f})")
print(f"key runs took {time.perf_counter() - started:.0f} s")

utils.plot_quiz_runs(
    q1={"d/(d+n)": [0.5], "measured": [q1_value]},
    q2={"unshuffled": [1.0], "half shuffled": q2_values, "(1-f)^2": [0.25], "all shuffled": [0.011]},
    q3={"single-pair p": q3_p, "alpha": [0.05]},
    q4={"debiased, per seed": q4_values, "mean": [q4_value]},
)

# The written key must match what these runs produced.
EDGES = {"Q1": [0.05, 0.30, 0.70, 0.90], "Q2": [0.05, 0.20, 0.35, 0.65], "Q3": [0.10, 0.30, 0.60, 0.90], "Q4": [-0.05, -0.01, 0.01, 0.05]}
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: plain CKA at n = d = 4,096: 0.5000
Q2: mutual k-NN with half the rows shuffled, seeds 0-2: [0.253, 0.27, 0.272]; mean 0.265
Q3: single-pair p over 20 datasets, 36 layers: [0.005, 0.005, 0.01, 0.025, 0.005, 0.005, 0.01, 0.01, 0.005, 0.01, 0.01, 0.02, 0.005, 0.01, 0.005, 0.01, 0.005, 0.005, 0.005, 0.005]; fraction at most 0.05: 1.00
Q4: debiased CKA at n = 256, d = 16,384, seeds 0-9: [-0.0066, 0.0005, 0.0041, 0.0078, -0.0053, -0.0058, -0.0019, -0.0004, 0.0009, 0.0056]; mean -0.0001 (sd over seeds 0.0047)
key runs took 83 s
The key matches the runs: {'Q1': 'c', 'Q2': 'c', 'Q3': 'e', 'Q4': 'c'}
whole notebook so far: 225 s</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

One panel per question, each point one run. **Q1:** the measured CKA next to d / (d + n). **Q2:** mutual k-NN unshuffled, half shuffled (three seeds), the $(1-f)^2$ guess and fully shuffled. **Q3:** the single-pair p of each of the 20 datasets, with α = 0.05 for reference. **Q4:** debiased CKA for each of ten seeds and their mean.

</details>

## What this quiz tested

- **The width bias depends on d / n** (Q1): more examples don't remove it if the width grows too.
- **Mutual k-NN is a score of pairs of examples** (Q2): breaking the pairing of a fraction f leaves about (1 − f)² of it.
- **A search needs the null of the search** (Q3): a single-pair null's false-positive rate goes to 1 as the number of layer pairs grows.
- **Debiased means centred, not precise** (Q4): at small n the estimate is noisy but still centred on 0.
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
## CKNNA: CKA restricted to neighbours

Huh et al.'s appendix defines a score between CKA and mutual k-NN, **CKNNA** (centred kernel nearest-neighbour alignment). It is CKA computed only over the pairs `(i, j)` where `j` is among `i`'s `k` nearest neighbours in *both* representations:

$$\text{Align}_k(K, L) = \sum_{i \ne j} \alpha_{ij}\, \bar K_{ij} \bar L_{ij}, \qquad \text{CKNNA} = \frac{\text{Align}_k(K, L)}{\sqrt{\text{Align}_k(K, K)\,\text{Align}_k(L, L)}},$$

with $\bar K, \bar L$ the centred Gram matrices and $\alpha_{ij} = 1$ when `j` is in both neighbour lists of `i`. With `k = n - 1` every off-diagonal pair counts and it becomes CKA without the diagonal; with small `k` it keeps only local pairs.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - CKNNA

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `cknna(X, Y, k)` with the formula above, reusing `center_gram` and `knn_indices`. The neighbour mask for $\text{Align}_k(K, K)$ is `K`'s own neighbour list. Then compare it with CKA and mutual k-NN on Part 3's two copies.

<details><summary>Expected output</summary>

`All tests in `test_cknna` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def cknna(X: Tensor, Y: Tensor, k: int = 10) -> Tensor:
    """CKA restricted to the pairs (i, j) where j is among i's k nearest neighbours in both X and Y."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    X, Y = X.double(), Y.double()
    n = X.shape[0]
    Kc, Lc = center_gram(X @ X.T), center_gram(Y @ Y.T)
    mask_x = t.zeros(n, n, dtype=t.bool).scatter_(1, knn_indices(X, k), True)
    mask_y = t.zeros(n, n, dtype=t.bool).scatter_(1, knn_indices(Y, k), True)

    def align(A: Tensor, B: Tensor, mask: Tensor) -> Tensor:
        return (A * B * mask).sum()

    return align(Kc, Lc, mask_x & mask_y) / (align(Kc, Kc, mask_x) * align(Lc, Lc, mask_y)).sqrt()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_cknna(cknna, linear_cka)
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for name, Y in [("(a) same neighbours, new layout", Ya), ("(b) same layout, new neighbours", Yb)]:
    print(f"{name}: CKA {float(linear_cka(Xw, Y)):.3f}, CKNNA (k = 10) {float(cknna(Xw, Y)):.3f}, mutual k-NN {float(mutual_knn(Xw, Y)):.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">(a) same neighbours, new layout: CKA 0.728, CKNNA (k = 10) 0.674, mutual k-NN 0.710
(b) same layout, new neighbours: CKA 0.971, CKNNA (k = 10) 0.075, mutual k-NN 0.076</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Pairing without pairs

Every score in this lesson assumes paired examples: row `i` of `X` and row `i` of `Y` are the same input. [Schnaus et al., *Rosetta Stone*](https://arxiv.org/abs/2610.09411) ask whether two representations can be aligned *without* knowing the pairing, by matching their similarity structure alone.
Try it on the rotation organism: shuffle `Y`'s rows completely, then look for the permutation that makes `Y`'s Gram matrix most like `X`'s (a quadratic assignment problem; start from matching each example's sorted similarity profile, and refine with `scipy.optimize.linear_sum_assignment`). How much of the true pairing do you recover?
Then build a **symmetric world**, points on a regular polygon or a lattice, where many permutations leave the Gram matrix unchanged. No method that sees only similarities can pair it: the structure is the same under every symmetry, so the data underdetermine the answer. Which of this lesson's scores would notice?

## What this lesson doesn't show

Every result here is on toys whose answer we built in: Gaussian noise, clusters, stacks with a planted 8-dimensional signal. They show what each score *can* be fooled by, not how often it is fooled on real models, where widths differ, features are not isotropic, and the examples are images and captions rather than draws from a Gaussian.
The d / (d + n) formula is exact only for isotropic noise; real hidden states have a few dominant directions, and the bias of plain CKA on them can be smaller or larger. The permutation null calibrates the search you ran, not the searches you could have run (other values of `k`, other metrics, other layers' pooling), and a p-value is not the size of an effect.
And none of this says whether models converge. That is [19.2]'s question, on Pythia, DINOv2 and CLIP, and [19.3]'s, on a world where convergence can be proved.

## Further reading

- Kornblith et al., [*Similarity of Neural Network Representations Revisited*](https://arxiv.org/abs/1905.00414) (2019): where CKA comes from.
- Murphy et al., [*Correcting Biased Centered Kernel Alignment Measures in Biological and Artificial Neural Networks*](https://arxiv.org/abs/2405.01012) (2024): the width bias and the debiased estimator in practice.
- Song et al., [*Feature Selection via Dependence Maximization*](https://jmlr.org/papers/v13/song12a.html) (2012): the unbiased HSIC estimator.
- Huh et al., [*The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987) (2024), Appendix: mutual k-NN and CKNNA.
'''
