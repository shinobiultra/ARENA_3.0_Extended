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
Imagine comparing two networks on the same images. You replace both networks' activations with **independent Gaussian noise** and rerun your analysis. Would your similarity score catch the swap? Would it matter how many neurons each layer had?

The **Platonic Representation Hypothesis** (PRH) proposes that as models get bigger and better, their representations converge, even across vision and language. We'll test the measuring tools on toys where we control exactly what the two sides share.
Then [19.2](../../../chapter19_platonic_representation_hypothesis/exercises/part2_do_real_models_converge/19.2_Do_Real_Models_Converge_Replicate_and_Critique_the_PRH_exercises.ipynb) uses them on Pythia and DINOv2.

In this section you will:

- compare two tables of similarities, two sets of neighbours and a direct search for matching examples
- vary the width of the noise matrices and test two versions of centred kernel alignment (CKA)
- search for the best-matching pair of layers and decide how to tell a lucky match from a shared signal
- move clusters of points around, then check which connections survived and which ones changed
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [11.1] PCA, SVD and Geometry Controls and [11.2] CCA, SVCCA and Representation Alignment (Parts 1–2).

Use [the SVD](../../../chapter11_representation_geometry/exercises/part1_pca_svd_geometry_controls/11.1_PCA_SVD_and_Geometry_Controls_exercises.ipynb) to separate the major axes of variation.
Then revisit [the alignment problem](../../../chapter11_representation_geometry/exercises/part2_cca_svcca_alignment/11.2_CCA_SVCCA_and_Representation_Alignment_exercises.ipynb). What should count as agreement if two observers use different coordinates?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Three parts of [0.7 Foundations Toolkit](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) are useful companions:
Part 2 (covariance, PCA and a short CKA block), Part 3 (neighbour graphs and a mutual k-NN block) and Part 5 (permutation nulls).
[0.6](../../../chapter0_fundamentals/exercises/part6_fake_interpretability_results/0.6_How_to_Know_When_an_Interpretability_Result_Is_Fake_exercises.ipynb) explains why a search over many analyses needs a null of the whole search.

**Why these measurements?** [Huh et al., *The Platonic Representation Hypothesis*](https://arxiv.org/html/2405.07987v5) (2024) measure alignment between two models as the overlap of each example's nearest neighbours, take the best pair of layers and report that alignment grows as language models get better.
[Gröger et al., *An Aristotelian View*](https://arxiv.org/abs/2602.14486) ask how much of that trend survives when we account for model depth and width.
[You et al., *Structure over Geometry*](https://arxiv.org/abs/2609.27252) ask a different question. Does agreeing about **which points are connected** also mean agreeing on their distances?
[Balestriero and LeCun](https://arxiv.org/abs/2610.39302) give conditions under which two models learning from positive pairs agree up to a rotation.
[19.3](../../../chapter19_platonic_representation_hypothesis/exercises/part3_prh_with_jepas/19.3_Proving_and_Improving_the_Platonic_Representation_Hypothesis_with_JEPAs_exercises.ipynb) tests those assumptions. Here we'll ask what each measurement can be fooled by.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Same examples, different coordinates

Two models can see the same inputs and use different coordinates. You'll compare a point cloud with a rotated copy and with a copy whose rows have been shuffled.

> ##### Learning Objectives
>
> - Understand a representation as the n x n similarity matrix of its examples
> - Implement centring, linear CKA, cosine k-nearest neighbours and mutual k-NN
> - Implement orthogonal Procrustes and retrieval, and explain why retrieval needs a map when CKA doesn't

### 2️⃣ Noise that looks converged

Where should a score land if the two models share nothing? We'll vary how many columns we give each matrix and how many layers we search.

> ##### Learning Objectives
>
> - Explain the width dependence of plain CKA on noise
> - Implement debiased CKA from the unbiased HSIC estimator
> - Implement a permutation null of the maximum over layer pairs, with one shared re-pairing, and a calibrated p-value
> - Compare this with a null that scores one fixed pair

### 3️⃣ Local or global? Structure or metric?

We'll change the relative positions of clusters or redraw the individual points inside them. What does each similarity score actually detect?

> ##### Learning Objectives
>
> - Implement the minimum spanning tree of a point cloud and the overlap of two trees
> - Test how the choice of origin affects cosine neighbours
> - Distinguish shared edges within a cluster from shared edges between clusters

### 🎯 Held-out Quiz

Four experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict CKA, neighbour overlap, false positives and variation across random seeds
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

We'll implement a local version of kernel alignment and identify symmetries that make the pairing ambiguous.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Everything runs on a CPU, with no downloads. Allow about six to seven minutes on one CPU thread, mostly for the layer search and quiz.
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
Three points at angles 0°, 90° and 45° on the unit circle have Gram rows (1, 0, 0.71), (0, 1, 0.71), (0.71, 0.71, 1). Rotate all three by 30° and the table doesn't change. Swap points 1 and 3 and two rows *and* two columns swap. Now the first row starts (1, 0.71, 0).

**CKA** (centred kernel alignment) is a correlation between two such tables. First we **centre** each table, subtracting each row's mean and each column's mean and adding back the overall mean, which is what the Gram matrix would be if we'd centred the data first. Then CKA is the cosine between the two centred tables, read as long vectors:

$$\text{CKA}(X, Y) = \frac{\langle K_X, K_Y\rangle}{\|K_X\|\,\|K_Y\|}, \qquad K_X = H X X^\top H,\quad H = I - \tfrac{1}{n}\mathbf{1}\mathbf{1}^\top.$$

For a non-collapsed representation, rotation leaves the table unchanged and multiplying the whole representation by a positive constant scales every entry by the same factor. Either way CKA is 1. But what happens to the entries on the diagonal when you add neurons?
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

Implement `center_gram(K)`, which returns $HKH$ for a symmetric `[n, n]` Gram matrix `K` without building $H$. Every row and every column of the result should sum to zero.

<details><summary>Hint</summary>

Which dimension should you keep when subtracting one mean per row? If you use both means from the original matrix, how many times have you removed the grand mean?

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_center_gram` passed!</pre>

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

If every example has the same vector, the centred Gram matrix is zero and CKA is 0/0. Raise a `ValueError` if either centred matrix has norm at most `1e-10` times its uncentred norm. This includes an all-zero input.

<details><summary>Hint</summary>

Imagine flattening both tables into vectors. Which products enter their dot product? Which norm on a matrix is the length of its flattened vector?

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_linear_cka` passed!</pre>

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
**Make a prediction first:** you draw two independent noise matrices, each with 1,024 examples. At 16,384 columns, is plain CKA closer to 0, 0.5 or 1? What if you cut both widths to 4,096?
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

Could a high score by itself tell us that two networks learnt the same features?

<details><summary>Answer</summary>

No. The score was 0.941 at 16,384 columns and 0.800 at 4,096, even though neither side saw any images. We'll explain those two numbers in Part 2. First let's try a score that leaves out self-similarities.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Neighbours instead of the whole table

CKA compares the whole table, including the similarity between examples that are far apart. Huh et al. use a local score instead: for each example, take its $k$ nearest neighbours in each representation and count how many the two lists share.
The **mutual k-NN** score $m_{NN}$ is that shared fraction, averaged over examples. For lists $[2,5,9]$ and $[5,4,2]$, this row contributes $2/3$. Order doesn't matter. We'll use cosine similarity and exclude the query itself, since including it gives every row a free match.

Fix a member of the first list. If the second list is a uniform random subset of the other $n-1$ examples, it includes that member with probability $k/(n-1)$. That's the expected overlap fraction, 0.0098 at $n=1{,}024$ and $k=10$. For a particular index chosen **before** seeing either list, the chance of being in both independent lists is instead $[k/(n-1)]^2$.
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

For `X` of shape `[..., n, d]`, implement `knn_indices(X, k)` returning the indices `[..., n, k]` of each row's `k` most cosine-similar other rows (any order). Exclude self by index. Two different rows can be identical.
You may break remaining ties arbitrarily. Assume $1\le k<n$. Supporting leading batch dimensions lets Part 2 score whole layers at once. Raise a `ValueError` if a row is the zero vector.

<details><summary>Hint</summary>

Which two axes should you transpose if there is a leading layer axis? Masking self-similarity with zero might let it beat a negative cosine.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_knn_indices` passed!</pre>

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

Implement `mutual_knn(X, Y, k)` for `[n, d1]` and `[n, d2]` inputs. For each example, find the fraction of its `k` neighbours in `X` that also appear among its `k` neighbours in `Y`. Return the average over examples. The widths can differ.

<details><summary>Hint</summary>

How could you use broadcasting to ask whether a neighbour appears **anywhere** in the other list for the same query?

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_mutual_knn` passed!</pre>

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

Check which factor the third return value of `t.linalg.svd` represents. For retrieval, along which axis do you search the candidate rows?

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_fit_procrustes` passed!
All tests in `test_retrieval_at_1` passed!</pre>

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
We'll measure the two within-model similarity scores on all 1,024 examples. For retrieval we'll reserve 512 pairs for fitting and search only the other 512.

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
Would matching Gram matrices be enough to guarantee retrieval in the original coordinates? Explain your answer from the scores.

<details><summary>Answer</summary>

The rotated copy scores 1.000 on both CKA and mutual k-NN, and its Gram matrix (middle) is the same picture as `X`'s (left): ten bright blocks, one per cluster.
Yet retrieval without a map is 0.000: in raw coordinates, a point's nearest row of `Y` is almost never its own partner, because the axes are scrambled. After Procrustes, fitted on 512 pairs and tested on the other 512, retrieval is 1.000.
Retrieval compares coordinates across models. Here we learnt their correspondence from the fitting pairs and measured retrieval on different pairs. Models already trained in a common coordinate system can be tested directly.

The shuffled copy has CKA 0.008 and mutual k-NN 0.011 against the single-pair chance level of 0.0098 for neighbours. The blocks disappear because we kept the ordering from `X`. An inverse permutation would bring them back.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A rotation preserves the Gram matrix. A common rescaling multiplies its entries by the square of the scale. A row permutation reorders both axes.
- Linear CKA is the cosine between two centred Gram matrices. Mutual k-NN is the fraction of nearest neighbours two representations share (chance $k/(n-1)$ for independent uniform lists).
- On the rotated copy, fitting a map on separate pairs takes retrieval from 0.000 to 1.000.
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

Where did the 0.941 come from? Each row of standard Gaussian noise has expected squared length $d$. Two different rows have expected dot product zero. So even two independent Gram matrices share a predictable diagonal. After centring, both tables have expectation $dH$. How big is this common part compared with the fluctuations?

'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - account for the diagonal (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

In an orthonormal basis with the mean direction last, $H$ keeps $m=n-1$ coordinates and zeros the last. Rotating a standard Gaussian column leaves its distribution unchanged. In these coordinates the nonzero block of $K_X$ is the Gram matrix of $m$ independent Gaussian rows.

1. For a diagonal entry $D$, use $\mathbb E D=d$ and $\operatorname{Var} D=2d$ to find $\mathbb E D^2$. For an off-diagonal entry $O$, use $\mathbb E O=0$ and $\operatorname{Var} O=d$.
2. Count the two kinds of entry. Work out $\mathbb E\|K_X\|_F^2$ and $\mathbb E\langle K_X,K_Y\rangle$ for independent $X,Y$ of equal width.
3. Use the ratio of these expectations to estimate both scores from Part 1. Which step is only approximate?

<details><summary>Hint</summary>

The diagonal of one matrix has a positive mean. What does independence let you do to the expected product of two corresponding entries?

</details>

<details><summary>Solution</summary>

The second moments are $d^2+2d$ and $d$. Summing over ordered pairs gives

$$\mathbb E\|K_X\|_F^2=m(d^2+2d)+m(m-1)d=md(d+n).$$

Independence gives $\mathbb E\langle K_X,K_Y\rangle=md^2$, since only corresponding diagonal entries have nonzero means in this basis. Replacing the terms in the cosine by their typical sizes gives $d/(d+n)$. At $n=1{,}024$ that's $16/17$ and $4/5$. The moments are exact. A ratio of expectations needn't equal the expected ratio, so check the approximation on actual draws.

</details>

We'll compare that estimate with the measurements at six widths. Two controls help separate the effects of width and pairing. Measure mutual k-NN on the same noise, then plain CKA between a matrix and its orthogonal copy with the rows shuffled. The shuffle breaks the pairing while keeping the same set of points up to a change of coordinates.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sweep = {"biased": [], "biased_shuffled": [], "mnn": [], "chance": []}
for d in WIDTHS:
    A, B = noise_pair(N_ITEMS, d, make_generator(100 + d))
    g = make_generator(200 + d)
    orthogonal = (A[:, t.randperm(d, generator=g)] * (2 * t.randint(0, 2, (d,), generator=g) - 1))  # orthogonal, possibly a reflection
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

Can a control with the right points but the wrong pairing score as highly as the wide noise matrices?

<details><summary>Answer</summary>

Plain CKA follows $d/(d+n)$ to within a few thousandths at every width, from 0.015 at 16 columns to 0.941 at 16,384. The shuffled control tracks it closely, so we don't need a correct pairing to get this trend. Mutual k-NN excludes the diagonal and stays near its single-pair chance level of 0.0098 (between 0.0098 and 0.0125).

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Debiased CKA

How could we remove the self-pairs? Ordinary centring mixes diagonal entries into the means. Zeroing the diagonal afterwards still leaves some of their influence. We need to change the centring too.

The **Hilbert–Schmidt independence criterion** (HSIC) measures dependence between the two views. For linear kernels its ordinary sample estimate is proportional to the numerator of CKA.
[Song et al., Theorem 2](https://www.jmlr.org/papers/volume13/song12a/song12a.pdf) give an unbiased estimate of HSIC using distinct examples. Write $\tilde K, \tilde L$ for the **uncentred** Gram matrices with their diagonals set to zero.

$$\text{HSIC}_u(K, L) = \frac{1}{n(n-3)}\left[\langle \tilde K, \tilde L\rangle + \frac{\mathbf 1^\top \tilde K \mathbf 1 \cdot \mathbf 1^\top \tilde L \mathbf 1}{(n-1)(n-2)} - \frac{2}{n-2}\, \mathbf 1^\top \tilde K \tilde L \mathbf 1\right],$$

Divide by $\sqrt{\text{HSIC}_u(K,K)\,\text{HSIC}_u(L,L)}$ for **debiased CKA**. The second and third terms correct the centring. The unbiasedness theorem concerns HSIC. Dividing by a random denominator gives no general unbiasedness guarantee for the ratio. Negative values are possible, so keep the sign.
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

Implement `debiased_cka(X, Y)` with the formula above in float64. Raise a `ValueError` for fewer than four examples or if either self-HSIC is nonpositive.
The test uses the definition as an average over every ordered 4-tuple of distinct examples on a seven-row input. It also checks independent noise and a rotated copy.

<details><summary>Hint</summary>

Write a helper for the three HSIC terms. In the last term, try doing both products with $\mathbf 1$ first. What size are the two vectors left to multiply?

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_debiased_cka` passed!</pre>

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def debiased_cka(X: Tensor, Y: Tensor) -> Tensor:
    """Normalise the unbiased HSIC estimate for two representations of the same examples."""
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
    xx, yy = hsic_u(K, K), hsic_u(L, L)
    if xx <= 0 or yy <= 0:
        raise ValueError("the unbiased HSIC of a representation with itself is not positive: CKA is undefined")
    return hsic_u(K, L) / (xx * yy).sqrt()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_debiased_cka(debiased_cka)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** on the 1,024 independent examples, will the largest absolute debiased score across widths be closer to 1, 0.1, 0.01 or 0.001? Compare with the same estimator on an orthogonal copy.
'''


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

What do the signs tell you? Does this sweep establish a systematic bias in either direction?

<details><summary>Answer</summary>

All six scores on noise came out negative. The largest magnitude was 0.0018, while the transformed copies scored 1.000. There's just one draw per width. Under this independent Gaussian null, reordering one side leaves its distribution unchanged.
The two self-HSICs stay fixed, while cross-HSIC averages to zero over all permutations. So the ratio is centred at zero under this null whenever defined. Nothing requires any one draw to be exactly zero.

To think about precision, count the distinct off-diagonal pairs. At 1,024 examples there are 523,776 unordered pairs. If these were independent contributions with unit variance, their average would fluctuate by roughly $1/\sqrt{523776}\approx 0.0014$. That's a rough scale. Pairs share rows, and centring and normalisation couple them further.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The search over layer pairs

The neighbour score looked well behaved on each pair of noise matrices. Would it still look that way if you got to pick the best pair? In Huh et al.'s vision–language comparison, we search over pairs of layers. With 12 layers on either side that's 144 candidate matches. The maximum is at least as large as any one score. How much larger could it be by chance?

To tell how large a maximum is "large", we need its distribution when nothing is shared, a **null**. We get one by **re-pairing**: shuffle which example of model B goes with which example of model A, recompute the whole search, and take the maximum again. Do that a few hundred times.
Two details decide whether the null is right:

- **Use one permutation for every layer.** If example 5 of A is paired with example 812 of B, keep that pairing at every layer. This preserves the relationships between layers of the same model.
- **Repeat the search.** The observed number is a maximum over 144 pairs, so compare it with maxima over the same 144 pairs. A null based on one fixed pair omits that selection step. If all layers were identical, however, searching wouldn't buy you anything.

The p-value is $(1 + \#\{\text{null draws} \ge \text{observed}\}) / (1 + \#\text{draws})$. With 200 draws the smallest possible p is $1/201\approx0.005$. This test relies on the rows being exchangeable under the null. If several captions describe the same image, you might have to shuffle whole groups.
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

The test checks your null with a different statistic, then looks at 20 datasets with no shared signal and at stacks whose layers are identical. It also checks that a planted shared signal gives a small p.
Using a single-pair null after a search can give too many small p-values. Permuting layers independently can give too few when the layers are identical.

<details><summary>Hint</summary>

Which axis indexes examples? If you draw a new permutation inside a loop over layers, what happens to identical layers?

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_permute_rows` passed!
All tests in `test_calibrated_p` passed!
All tests in `test_null_of_max` passed!</pre>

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
utils.plot_layer_search(layer_counts, raw_max, right_band, single_band, "One noise dataset per depth, two nulls for the same maximum")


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
(took 245 s)</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
At which depths would the two tests give different decisions at 5%? Must the two p-values match at one layer?

<details><summary>Answer</summary>

At 6 and 12 layers. The single-pair p-values (0.035 and 0.010) look significant. The whole-search p-values (0.498 and 0.373) don't. At one layer both tests sample the same null distribution, but seeds 1 and 2 give different finite sets of permutations.

Each depth uses a new dataset. The rise from 0.0116 to 0.0132 mixes selection and draw-to-draw variation. Four p-values tell us little about calibration. The planted signal did survive the whole search (0.169, p ≈ 0.005), which shows we could detect **this** signal. A weaker one could be harder to detect.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- On independent Gaussian noise, plain CKA followed $d/(d+n)$. Debiased CKA stayed within 0.002 of zero and scored 1 on the orthogonal copy.
- Mutual k-NN stayed near chance on individual noise pairs. Choosing a maximum can raise the score.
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

After calibrating the search, what kind of agreement could we actually claim? CKA compares the whole similarity table. Mutual k-NN looks only at each example's few closest points. We'll try both on a world of eight clusters of 128 points in 32 dimensions. Each point $x_i=c_g+u_i$ has a centre $c_g$ and an offset $u_i$. We'll make two copies.

- **(a) Move the clusters.** Set $y_i=c'_g+s_gu_i$ with a new centre and one positive scale (0.2, 1 or 3) per cluster.
- **(b) Redraw the points.** Set $y_i=c_g+u'_i$ with fresh independent offsets inside the same clusters.

How could we compare connections across the whole cloud? The **minimum spanning tree** (MST) connects all points with the smallest total edge length. Even two isolated groups need a link between them.
Kruskal's algorithm sorts all pairs by distance and adds an edge whenever it joins two previously disconnected groups. With distinct distances, any transformation preserving their order leaves the tree unchanged.

[You et al., Proposition 1](https://arxiv.org/html/2609.27252v1) identify **$H_0$ skeleton overlap** with the fraction of labelled MST edges in common. We'll build Euclidean trees on the original rows. Keep in mind that our nearest-neighbour lists use cosines.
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

Implement `mst_edges(X)`, which returns the set of edges `(i, j)` with `i < j` of a Euclidean minimum spanning tree of the rows of `X`. Coincident rows are different vertices with a zero-length edge. Any valid minimum tree is fine when weights tie. The test compares the total length with SciPy on distinct points and checks a duplicate by hand.

Then implement `edge_overlap(edges_a, edges_b)`, the fraction of A's edges that B also has. Accept sets of different sizes, assuming A is nonempty.

<details><summary>Hint</summary>

`t.cdist` gives pairwise distances. Which triangle of the distance matrix do you need? For union-find, track a parent for each point and follow parents to a root. Two points are already connected when they have the same root. How many edges should be in the finished tree?

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_mst_edges` passed!
All tests in `test_edge_overlap` passed!</pre>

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
**Make a prediction first:** copy (a) preserves the order of Euclidean distances **within** each cluster. Will every row keep its ten cosine neighbours? Look at the actual lists for point 0 first.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

Xw, Ya, Yb, world_labels = local_global_worlds(seed=0)
edge_sets = {"X": mst_edges(Xw), "Ya": mst_edges(Ya), "Yb": mst_edges(Yb)}

def three_scores(Y: Tensor, key: str) -> tuple[float, float, float]:
    return float(linear_cka(Xw, Y)), float(mutual_knn(Xw, Y)), edge_overlap(edge_sets["X"], edge_sets[key])

for name, view in [("X", Xw), ("a", Ya)]:
    print(f"Point 0 in {name}, neighbours by index: {sorted(knn_indices(view, 10)[0].tolist())}")
scores_a = three_scores(Ya, "Ya")
print(f"(a) moved clusters: CKA {scores_a[0]:.3f}, mutual k-NN {scores_a[1]:.3f}, MST edge overlap {scores_a[2]:.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Point 0 in X, neighbours by index: [19, 23, 27, 33, 59, 80, 94, 104, 116, 122]
Point 0 in a, neighbours by index: [19, 23, 27, 59, 81, 94, 101, 104, 116, 122]
(a) moved clusters: CKA 0.728, mutual k-NN 0.710, MST edge overlap 0.993</pre>

</details>

For point 0, compare the two lists. If any indices changed, do the replacements come from another cluster? The original clusters occupy rows 0–127, 128–255 and so on.

<details><summary>Answer</summary>

It lost 33 and 80 and gained 81 and 101. All four are in its own cluster. That challenges one explanation of the 0.710 score. Perhaps moving a cluster changed the angles even *within* it. We'll check every row shortly.

</details>

**Make a prediction first:** copy (b) keeps each centre and redraws the points. Which will change more relative to (a), CKA or mutual k-NN?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

scores_b = three_scores(Yb, "Yb")
print(f"(b) redrawn points: CKA {scores_b[0]:.3f}, mutual k-NN {scores_b[1]:.3f}, MST edge overlap {scores_b[2]:.3f}")
rotated = Xw @ utils.random_rotation(32, make_generator(3))
print(f"control, a rotated copy: CKA {float(linear_cka(Xw, rotated)):.3f}, mutual k-NN {float(mutual_knn(Xw, rotated)):.3f}, MST edge overlap {edge_overlap(edge_sets['X'], mst_edges(rotated)):.3f}")
shuffled = shuffle_rows(Xw, 1.0, make_generator(4))
print(f"control, shuffled rows: CKA {float(linear_cka(Xw, shuffled)):.3f}, mutual k-NN {float(mutual_knn(Xw, shuffled)):.3f}, MST edge overlap {edge_overlap(edge_sets['X'], mst_edges(shuffled)):.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">(b) redrawn points: CKA 0.971, mutual k-NN 0.076, MST edge overlap 0.017
control, a rotated copy: CKA 1.000, mutual k-NN 1.000, MST edge overlap 1.000
control, shuffled rows: CKA 0.006, mutual k-NN 0.010, MST edge overlap 0.001</pre>

</details>

Could agreement on the cluster label alone explain the neighbour overlap in (b)? Compare it with two different chance levels.

<details><summary>Answer</summary>

The change in mutual k-NN is larger (0.710 to 0.076), even as CKA rises from 0.728 to 0.971. The redraw beats a global shuffle (0.010). But two independent lists drawn from the 127 other points **in the same cluster** would already share $10/127\approx0.079$ of their entries on average.
Cluster membership alone could account for the observed overlap. Check whether the candidate lists actually stay inside clusters before using that explanation.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - why did the cosine neighbours change?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

In (a), can the lost matches be explained by **other clusters** moving into the top ten? Or is the choice of **origin** affecting cosine similarity? Design the check for (a) and run it unchanged on (b), where the offsets really were redrawn.

Implement `compare_neighbours`. Return a `[2, 3]` tensor with one row per comparison, first `X` against `moved`, then `X` against `redrawn`. The columns are

1. Mutual k-NN on the original coordinates.
2. The total number of directed neighbour slots **across both original lists** whose query and neighbour have different labels. Count each side separately, even if they agree.
3. Mutual k-NN after subtracting from each row its cluster's empirical mean in that representation. Recompute the means separately in each view. All other rows are still candidates.

Inputs are three `[n, d]` matrices and `[n]` integer labels. Rows can be interleaved, clusters can differ in size and labels can skip numbers. Assume no zero rows before or after centring. Leave the inputs unchanged.

<details><summary>Hint</summary>

Which labels go with the `[n, k]` indices returned by `knn_indices`? For the last column, a loop over distinct labels is fine. What would go wrong if you restricted the candidate set as well as changing the origin?

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_compare_neighbours` passed!</pre>

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def compare_neighbours(X: Tensor, moved: Tensor, redrawn: Tensor, labels: Tensor, k: int = 10) -> Tensor:
    """Rows for moved and redrawn. Columns for raw overlap, cross-cluster slot count and centred overlap."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def cross_cluster_count(view: Tensor) -> int:
        neighbours = knn_indices(view, k)
        return int((labels[neighbours] != labels[:, None]).sum())

    def offsets(view: Tensor) -> Tensor:
        result = view.clone()
        for label in labels.unique():
            mask = labels == label
            result[mask] -= view[mask].mean(0)
        return result

    X0 = offsets(X)
    cross_x = cross_cluster_count(X)
    rows = []
    for view in (moved, redrawn):
        raw = mutual_knn(X, view, k)
        cross = cross_x + cross_cluster_count(view)
        centred = mutual_knn(X0, offsets(view), k)
        rows.append([float(raw), cross, float(centred)])
    return t.tensor(rows, dtype=t.float64)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_compare_neighbours(compare_neighbours)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** if the choice of origin explains the change, how should subtracting each cluster mean affect the two rows?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

comparison = compare_neighbours(Xw, Ya, Yb, world_labels)
for name, (raw, cross, centred_score) in zip(("moved", "redrawn"), comparison):
    print(f"{name:>7}: raw {raw:.4f}, cross-cluster slots {int(cross):,} / {2 * len(Xw) * 10:,}, centred {centred_score:.4f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">  moved: raw 0.7104, cross-cluster slots 0 / 20,480, centred 1.0000
redrawn: raw 0.0759, cross-cluster slots 0 / 20,480, centred 0.0086</pre>

</details>

Which explanation survived? Why was the redrawn copy essential?

<details><summary>Answer</summary>

No neighbour crossed a cluster boundary in any of the three original views. A translation can still change angles measured from the origin. After centring (a) within each group, $y_i-\bar y_g=s_g(u_i-\bar u_g)=s_g(x_i-\bar x_g)$.
Positive scales cancel in a cosine, so a score of 1 is an algebra check. The informative comparison is the independent redraw. Its overlap falls to 0.0086, showing that applying the same label-based centring to both sides didn't by itself restore matching lists.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which edges did the trees keep?

We'll draw the original trees using the same two principal components of `X` for every view. Only the edges change. Beside them is the width sweep from Part 2.

**Make a prediction first:** the MST of (a) kept 99.3% of the original edges. Does that tell us whether it kept even one edge joining different clusters?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for within, name in [(True, "within"), (False, "between")]:
    reference = {(i, j) for i, j in edge_sets["X"] if bool(world_labels[i] == world_labels[j]) == within}
    print(f"{name} clusters: (a) kept {len(reference & edge_sets['Ya'])}/{len(reference)}, (b) kept {len(reference & edge_sets['Yb'])}/{len(reference)}")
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
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">within clusters: (a) kept 1016/1016, (b) kept 17/1016
between clusters: (a) kept 0/7, (b) kept 0/7</pre>

</details>

Where do the shared edges sit? Would you reach the same conclusion by looking only at links *between* clusters?

<details><summary>Answer</summary>

Of the 1,023 original edges, 1,016 join points inside a cluster. Copy (a) kept every one of those and lost all seven between clusters. The tree really does span the world, but its aggregate overlap weights each labelled edge equally. Losing an edge between two particular points still allows a different pair of points to connect the same clusters.

In (b), only 17 edges survive even with CKA at 0.971. On the left panel, plain CKA also reaches 0.941 for a different reason, the common diagonal of wide noise matrices. A similar number can call for a different control.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Change `n` and `d` below. Try swapping them. Then hold their ratio fixed and vary both the sample size and seed. Can a score's typical value stay similar even while its spread changes? Keep `n` under 4,096 here because each Gram matrix uses $8n^2$ bytes in float64.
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

Gröger et al. find calibrated agreement in local neighbourhoods across modalities. You et al. also find agreement in spanning structure. Our trees show why an aggregate spanning score still leaves a useful question about the links between groups.

| What can we claim here? | Which comparison supports it? |
|---|---|
| Matching similarities needn't give direct retrieval. | Rotate the cloud, then fit a map on separate pairs. |
| Width can inflate plain CKA. | Compare independent noise with shuffled copies and debiased CKA across six widths. |
| Selection changes the relevant null. | Score the same maximum against both nulls, then check a planted signal. |
| The origin affects cosine neighbourhoods. | Compare the moved and redrawn clouds before and after within-cluster centring. |
| Aggregate tree overlap can hide lost links. | Count retained edges within and between clusters separately. |

In [19.2](../../../chapter19_platonic_representation_hypothesis/exercises/part2_do_real_models_converge/19.2_Do_Real_Models_Converge_Replicate_and_Critique_the_PRH_exercises.ipynb), try asking the same question about Pythia and DINOv2. If images and captions both sort neatly by topic, how would you test for agreement *within* topics?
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
What changes when the noise matrices get bigger, some of the pairs are wrong, or the search gets deeper? Predict the results of four runs before looking at them.

As in Stanford's *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)*, you'll predict a new result from an earlier one. If a number surprises you, check which assumption in your reasoning failed.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Easy** questions use a familiar tool on its intended case. **Medium** takes one setting beyond the range you ran. **Hard** asks you to reason quantitatively in a new regime.

**Scoring.** The right interval earns full points and any other interval earns nothing. There are 10 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A square noise matrix &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 you measured plain CKA between two independent noise matrices with n = 1,024 rows at six widths.

**This question changes.** Keep the 4,096-column setting but give each matrix 4,096 rows. Use a fresh draw with seed 0.

```diff
- A, B = noise_pair(N_ITEMS, d, make_generator(100 + d))
+ A, B = noise_pair(4096, 4096, make_generator(0))
```

**What is plain (biased) linear CKA?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.01 | 0.01 to 0.10 | 0.10 to 0.30 | 0.30 to 0.70 | at least 0.70 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Half the rows shuffled &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 1 the rotated organism scored mutual k-NN 1.000, and with all of its rows shuffled 0.011.

**This question changes.** Select 512 rows uniformly without replacement and cyclically shift them in their sampled order. These 512 rows all move. The others stay paired. Keep the same rotated cloud (seed 0) for all three shuffles.

```diff
- Y_shuffled = shuffle_rows(Y, 1.0, make_generator(1))
+ Y_shuffled = shuffle_rows(Y, 0.5, make_generator(seed))   # seed = 0, 1, 2
```

**What is mutual k-NN (k = 10) between `X` and the half-shuffled `Y`?** The answer is the mean over the three seeds.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.40 | 0.40 to 0.60 | 0.60 to 0.90 | at least 0.90 |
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
  observed = mutual_knn_grid(As, Bs).max()
  single = null_of_max(As[-1:], Bs[-1:], 200, make_generator(2))
  p = calibrated_p(observed, single)
```

**In what fraction of the 20 datasets is the single-pair p at most 0.05?** Count one false positive for each dataset that passes this threshold, then divide by 20. Each dataset uses the same permutation seed.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.30 | 0.30 to 0.60 | 0.60 to 0.90 | at least 0.90 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. How noisy is one estimate? &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 debiased CKA on independent noise with n = 1,024 examples stayed within a few thousandths of 0 at every width up to 16,384.

**This question changes.** At width 16,384, reduce the number of examples to 256 and repeat for ten seeds. Imagine someone wants to interpret a positive score from a single draw.

```diff
- A, B = noise_pair(N_ITEMS, d, make_generator(100 + d))
- sweep["debiased"].append(float(debiased_cka(A, B)))
+ scores = [float(debiased_cka(*noise_pair(256, 16384, make_generator(seed)))) for seed in range(10)]
+ spread = np.std(scores, ddof=0)
```

**What is the standard deviation of the ten signed CKA scores?** Measure the typical spread of individual results around their mean, using divisor 10. Consecutive cutoffs differ by a factor of five.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.0004 | 0.0004 to 0.002 | 0.002 to 0.010 | 0.010 to 0.050 | at least 0.050 |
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
The next cell contains the key and scores your answers.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz
quiz = Quiz({
    "Q1": Interval("d", points=2),
    "Q2": Interval("b", points=3),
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

You can check the first prediction directly.

```python
A, B = noise_pair(4096, 4096, make_generator(0))
print(linear_cka(A, B))
```

Plain CKA is **0.5000** at n = d = 4,096, against d / (d + n) = 0.5.

**Answer: d.**

**The mental model.** At fixed width, giving each matrix more rows makes the off-diagonal terms count for more. Part 2 gave 0.800 with 1,024 rows at this width. Here the two contributions in $md(d+n)$ are equally large, just as in the smaller square case.

If you chose a or b, ask how many columns you still have per example. If you chose e, you may have kept the earlier width while overlooking the fourfold increase in rows.
</details>

<details>
<summary>Reveal - Q2: half the rows shuffled</summary>

With half the rows shuffled, mutual k-NN is **0.253, 0.270 and 0.272, mean 0.265** (shuffle seeds 0, 1 and 2), against 1.000 unshuffled and 0.011 fully shuffled.

**Answer: b.**

**The mental model.** Pick an original directed edge $i\to j$. If both endpoints stay put, the edge survives because the rotation preserved the neighbour sets in Part 1. This happens with probability $\frac{512}{1024}\frac{511}{1023}\approx0.250$.
The mean can exceed that benchmark because even a moved endpoint can produce a match by coincidence. The three seeds also differ in exactly which edges were touched.

If you chose c, you may have counted intact queries alone. If you chose d, you may have counted every edge with **either** endpoint intact. Try following the index of the neighbour as well as that of the query.
</details>

<details>
<summary>Reveal - Q3: a deeper search with the wrong null</summary>

For seeds 500–519, the single-pair p-values ranged from 0.005 to 0.025 (rounded). **20 of 20** were at most 0.05, an observed false-positive fraction of **1.00**.

**Answer: e.**

**The mental model.** Part 2's 12-layer maximum gave p = 0.010 against the single-pair null and 0.373 against the search null. Here 36 × 36 = 1,296 pairs compete to beat a threshold for one fixed pair.
For scale, even 50 **independent** chances at 5% each would give $1-0.95^{50}\approx0.92$ for at least one success. The layers are correlated, so that calculation is only an illustration.

If you chose a, you may have copied the nominal 5% level or a single p-value. Conversely, 20/20 doesn't establish a population rate of 1. Duplicating the same layer 36 times would give only one distinct pair.
</details>

<details>
<summary>Reveal - Q4: how noisy is one estimate?</summary>

The **standard deviation is 0.0047**. The signed scores for seeds 0–9 were −0.0066, +0.0005, +0.0041, +0.0078, −0.0053, −0.0058, −0.0019, −0.0004, +0.0009 and +0.0056. They average −0.0001.

**Answer: c.**

**The mental model.** Part 2's pair-count argument gives $256\times255/2=32{,}640$ distinct pairs, roughly a sixteenth as many as before. An independent-pair approximation puts the scale at $1/\sqrt{32640}\approx0.0055$. A result of +0.005 on a single draw wouldn't surprise us here.

If you chose a or b, did you estimate the mean or its standard error? The question asks how far **one run** typically varies. If you chose e, check whether you counted just the 256 examples and ignored the many pairs.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Rerun Q2 with a fraction of 0.25. How far does the measured score land from $(1-f)^2$?

'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

X, Y, _, _ = rotated_organism(seed=0)
fraction = 0.25
trial = float(mutual_knn(X, shuffle_rows(Y, fraction, make_generator(0))))
print(f"mutual k-NN {trial:.4f}, intact-endpoint approximation {(1 - fraction) ** 2:.4f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">mutual k-NN 0.5787, intact-endpoint approximation 0.5625</pre>

</details>

## The runs behind this quiz

This optional cell reruns the four experiments and checks the measured intervals against the key.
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
q2_control = shuffle_rows(Y, 1.0, make_generator(1))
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
q4_value = float(np.std(q4_values, ddof=0))
print(f"Q4: debiased CKA at n = 256, d = 16,384, seeds 0-9: {[round(v, 4) for v in q4_values]}; mean {np.mean(q4_values):+.4f} (sd over seeds {q4_value:.4f})")
print(f"key runs took {time.perf_counter() - started:.0f} s")

utils.plot_quiz_runs(q1_value, q2_values, q3_p, q4_values, float(mutual_knn(X, Y)), float(mutual_knn(X, q2_control)))

# The written key must match what these runs produced.
EDGES = {
    "Q1": [0.01, 0.10, 0.30, 0.70],
    "Q2": [0.10, 0.40, 0.60, 0.90],
    "Q3": [0.10, 0.30, 0.60, 0.90],
    "Q4": [0.0004, 0.002, 0.010, 0.050],
}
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
key runs took 64 s
The key matches the runs: {'Q1': 'd', 'Q2': 'b', 'Q3': 'e', 'Q4': 'c'}
whole notebook so far: 336 s</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

Q1 compares measured CKA with $d/(d+n)$ on the full score scale. Q2 plots all three half-shuffles with two guesses about which endpoints matter and the original controls from Part 1. For Q3 count the points at or below 0.05 and divide by 20. In Q4 each point is a signed score. The band extends one standard deviation either side of the mean.

</details>

## What this quiz tested

- **The width bias depends on d / n** (Q1): more examples don't remove it if the width grows too.
- **Paired neighbours** (Q2) survive intact when both endpoints stay fixed. Other matches can occur by chance.
- **Selection** (Q3) can make a null for one fixed pair severely understate the chance of a match.
- **Precision** (Q4) depends on sample size even when estimates are centred at zero.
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

[Huh et al., Appendix A, equations 12–18](https://arxiv.org/pdf/2405.07987) introduce **CKNNA** (centred kernel nearest-neighbour alignment). We'll implement a variant using our double-centred Gram matrices, cosine neighbours and explicit self-exclusion.
The paper writes row centring in equation 12. Here the numerator uses pairs `(i, j)` where `j` is among `i`'s `k` nearest neighbours in both representations.

$$\text{Align}_k(K, L) = \sum_{i \ne j} \alpha_{ij}\, \bar K_{ij} \bar L_{ij}, \qquad \text{CKNNA} = \frac{\text{Align}_k(K, L)}{\sqrt{\text{Align}_k(K, K)\,\text{Align}_k(L, L)}},$$

with $\bar K, \bar L$ the centred Gram matrices and $\alpha_{ij} = 1$ when `j` is in both neighbour lists of `i`, zero otherwise. With `k = n - 1` every off-diagonal pair counts and it becomes CKA without the diagonal. With small `k` it keeps only local pairs.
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

<details><summary>Hint</summary>

Imagine flattening each table **after** zeroing its own non-neighbour entries. Which entries can contribute to the dot product, and which to the lengths?

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_cknna` passed!</pre>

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** on the redrawn copy, will the new score be closer to ordinary CKA or to mutual k-NN?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for name, Y in [("(a) moved clusters", Ya), ("(b) redrawn points", Yb)]:
    print(f"{name}: CKA {float(linear_cka(Xw, Y)):.3f}, CKNNA (k = 10) {float(cknna(Xw, Y)):.3f}, mutual k-NN {float(mutual_knn(Xw, Y)):.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">(a) moved clusters: CKA 0.728, CKNNA (k = 10) 0.674, mutual k-NN 0.710
(b) redrawn points: CKA 0.971, CKNNA (k = 10) 0.075, mutual k-NN 0.076</pre>

</details>

Which pairs contribute to the numerator, and how does that explain the result for (b)?

<details><summary>Answer</summary>

In (b), CKNNA is 0.075, close to the 0.076 neighbour overlap. The numerator only gets contributions for shared neighbours, while each side's own neighbours enter the normalisation. The shared cluster layout can influence many entries that are excluded here.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why did counting pairs work so well?

Q4 used an independent-pair approximation even though two pairs can share a row. Here's how to check the scale exactly for one fixed comparison under a uniform random permutation.

<details><summary>Derivation using the row sums</summary>

Take the zero-diagonal matrix $\tilde K$ from Part 2, with row sums $r_i$ and total $r$. Apply [U-centring (Székely and Rizzo, Definition 2)](https://arxiv.org/pdf/1310.2926). Keep the diagonal zero, and for $i\ne j$ set

$$A_{ij}=\tilde K_{ij}-\frac{r_i+r_j}{n-2}+\frac{r}{(n-1)(n-2)}.$$

Every row now sums to zero. Do the same for $B$ from $\tilde L$. Expanding the product gives $\langle A,B\rangle_F=n(n-3)\,\mathrm{HSIC}_u(K,L)$. So debiased CKA is the cosine of their upper triangles, each containing $M=n(n-1)/2$ unordered pairs. Call the two unit vectors $a,b$, assuming both norms are positive.

Fix an edge $e=\{i,j\}$. The entries of $a$ on **other** edges touching $i$ or $j$ sum to $-2a_e$ by the two row sums. All entries together sum to zero, so the disjoint edges sum to $a_e$. Multiply each of those sums by $a_e$ and sum over $e$. The three classes of ordered edge pairs (same, touching, disjoint) give totals $1,-2,1$. The same holds for $b$.

A uniform permutation $\pi$ of examples maps an ordered edge pair uniformly into its own class. For each first edge there are $1$, $2(n-2)$ and $(n-2)(n-3)/2$ choices for the second. The score $S=\sum_e a_e b_{\pi(e)}$ has mean zero. To compute its second moment, multiply each class total for $a$ by the average product for $b$ in that class.

$$\operatorname{Var}_\pi S=\frac{1}{M}\left(1+\frac{4}{2(n-2)}+\frac{2}{(n-2)(n-3)}\right)=\frac{2}{n(n-3)}.$$

At $n=256$ this predicts a population SD of 0.00556 for a random pairing. Q4's 0.0047 describes just ten draws. This derivation needs a uniform pairing and a fixed statistic. Choosing the largest score across layers changes the problem.

</details>

## Pairing without pairs

Every score in this lesson assumes paired examples. [Schnaus et al., *Rosetta Stone*](https://arxiv.org/abs/2610.09411) ask whether two disjoint sets of representations can be aligned without knowing pairs. Here's a simpler puzzle in which the same examples are present on both sides.
Try it on the rotated cloud. Shuffle `Y`'s rows completely, then look for the permutation that makes `Y`'s Gram matrix most like `X`'s. This is a quadratic assignment problem. For an initial guess, match each example's sorted similarity profile with `scipy.optimize.linear_sum_assignment`. How much of the true pairing do you recover?
Then build a **symmetric world**, points on a regular polygon or a lattice, where many permutations leave the Gram matrix unchanged. No method that sees only similarities can pair it: the structure is the same under every symmetry, so the data underdetermine the answer. Which of this lesson's scores would notice?

## What this lesson doesn't show

Every result here is on toys whose answer we built in: Gaussian noise, clusters, stacks with a planted 8-dimensional signal. They show what each score *can* be fooled by, not how often it is fooled on real models, where widths differ, features are not isotropic, and the examples are images and captions rather than draws from a Gaussian.
The $d/(d+n)$ formula is an approximation even for independent Gaussian noise. Real hidden states can have dominant directions. Repeat every selection step in the permutation null, including choices of `k`, metrics or pooling if you used them to pick your result. Report the size of the effect separately from the p-value.
And none of this says whether models converge. That is [19.2]'s question, on Pythia, DINOv2 and CLIP, and [19.3]'s, on a world where convergence can be proved.

## Further reading

- Kornblith et al., [*Similarity of Neural Network Representations Revisited*](https://arxiv.org/abs/1905.00414) (2019) apply CKA to neural representations.
- Murphy et al., [*Correcting Biased Centered Kernel Alignment Measures in Biological and Artificial Neural Networks*](https://arxiv.org/abs/2405.01012) (2024): the width bias and the debiased estimator in practice.
- Song et al., [*Feature Selection via Dependence Maximization*](https://jmlr.org/papers/v13/song12a.html) (2012): the unbiased HSIC estimator.
- Huh et al., [*The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987) (2024), Appendix: mutual k-NN and CKNNA.
'''
