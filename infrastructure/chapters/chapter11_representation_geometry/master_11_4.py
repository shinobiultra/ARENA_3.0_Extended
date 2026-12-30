# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Specify the guarantee", "icon": "1-circle-fill", "subtitle": "12%"},
    {"title": "Derive a small edit", "icon": "2-circle-fill", "subtitle": "20%"},
    {"title": "Refit the reader", "icon": "3-circle-fill", "subtitle": "15%"},
    {"title": "Erase a role in GPT-2", "icon": "4-circle-fill", "subtitle": "28%"},
    {"title": "Erase a printed word from CLIP", "icon": "5-circle-fill", "subtitle": "20%"},
    {"title": "What have you learned to claim?", "icon": "6-circle-fill", "subtitle": "5%"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": "5%"}
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [11.4] Concept Erasure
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
You remove a probe's direction. That probe now predicts nothing useful. Have
you removed the concept—or only broken one way of reading it?

Here is the lesson in two numbers. In GPT-2 we erase "which of the two people is the repeated subject?" from the
residual stream with the best linear eraser there is (LEACE). The probe we started from falls to 36% on the role. But a new
reader, fitted on the edited activations of different sentences, still reads the role at 99%. Breaking one probe and removing a concept
are different things, and this lesson is about the gap.

We will first build four points for which the distinction is exact. You will implement a closed-form eraser, compare it with an
independent constrained optimizer and the authors' code, and ask what its guarantee covers. Then we erase the role in frozen GPT-2 and
measure the answers, an unrelated task and the damage to ordinary text, with magnitude-matched random edits as controls. At the end
we erase a concept you can see: a word printed on a photo, inside CLIP.

**In this section you will:**

- say exactly what "linearly erased" promises, on four points;
- derive LEACE from whitening, implement it, and check it against an independent constrained solver and the authors' code;
- refit a new reader after erasure and see what the guarantee doesn't cover;
- erase "who repeats" at two places in GPT-2 and measure what it costs, against magnitude-matched random edits;
- erase a printed word from CLIP's photo vectors, and check what that does to the photo and whether the word is gone.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.3.1] Linear Probes, [1.4.1] Indirect Object Identification, [11.1] PCA, SVD and Geometry Controls.

Optional: [0.7] Foundations Toolkit, Parts 2 and 4 (covariance and whitening, logistic probes). We link to them where those tools first appear.

**Setup:** runs on CPU in about 15 minutes (part 5️⃣ uses a GPU for CLIP if there is one). Downloads GPT-2 (about 0.5 GB), CLIP (about 0.6 GB),
1,000 photos (170 MB, shared with lesson 12.2) and 100 Pile documents.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Specify what "removed" means

> ##### Learning Objectives
>
> - Distinguish a disabled probe from a class of disabled predictors.
> - Relate class means to centered cross-covariance.
> - Keep convex probe loss separate from thresholded accuracy.

### 2️⃣ Derive the least-distorting affine edit

> ##### Learning Objectives
>
> - Whiten only directions with empirical variance.
> - Implement orthogonal removal and the LEACE oblique eraser.
> - Preserve the mean and compare with an independent optimization oracle and the authors' code.

### 3️⃣ Try to recover the information

> ##### Learning Objectives
>
> - Refit a probe after changing its inputs.
> - Exhibit nonlinear information that survives linear guardedness.
> - Separate fitting-set properties from new-data behavior.

### 4️⃣ Erase a role inside a real transformer

> ##### Learning Objectives
>
> - Fit the eraser and the evaluation probe on separate sentences.
> - Compare actual next-token answers with magnitude-matched random edits.
> - Measure representation distortion, a side task and the KL on neutral text.

### 5️⃣ Erase a printed word from CLIP

> ##### Learning Objectives
>
> - Fit one eraser for 80 words, and compare it with an eraser whose labels are wrong.
> - Build LEACE a second way, as deletion plus a least-squares guess, and see what the guess is worth.
> - Fit a fresh reader to test whether the word is gone.
> - Find out what LEACE's guarantee covers, and what it doesn't.

### 6️⃣ What have you learned to claim?

> ##### Learning Objectives
>
> - Separate four findings: a disabled reader, equal class means, a failed fresh reader and a changed answer.
> - State what the evidence supports, and what it does not.

### 🎯 Held-out Quiz

Five questions about runs you haven't seen: a decoupled four-point play, fewer fitting rows, three erasers ranked, an eraser with a coarser label, and erasing at both sites.

### ☆ Bonus

Sequential concept scrubbing at both sites, the shuffled-role null, readings, and what this lesson doesn't show.

## Setup code

The exact examples run on CPU in seconds. Complete a function before running its immediate tests, or use its own solution dropdown when you need help. PyTorch and plotting use the repository's `uv` environment.
'''

# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# FILTERS: ~python
import itertools
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from IPython import get_ipython

if get_ipython() is not None:
    get_ipython().run_line_magic("matplotlib", "inline")
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "chapter11_representation_geometry").exists())
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter11_representation_geometry.exercises.part4_concept_erasure import erasure_methods_tests as tests
assets_dir = Path(os.environ.get("ARENA_ERASURE_OUTPUT_DIRECTORY", "erasure_outputs"))
assets_dir.mkdir(parents=True, exist_ok=True)
t.set_num_threads(4)
plt.style.use("seaborn-v0_8-whitegrid")
# END FILTERS
# FILTERS: python
import itertools
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter11_representation_geometry.exercises.part4_concept_erasure import erasure_methods_tests as tests
assets_dir = Path(os.environ.get("ARENA_ERASURE_OUTPUT_DIRECTORY", "erasure_outputs"))
if MAIN:
    assets_dir.mkdir(parents=True, exist_ok=True)
# END FILTERS

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ What should an eraser remove?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Four points, two variables

Let $U$ be an unrelated side variable taking values $-2$ and $2$, and let
$Z\in\{-1,1\}$ be the concept. Every combination occurs equally often. The
representation is $X=(U,U+Z)$. A linear readout recovers $Z$ exactly by subtracting
the first coordinate from the second.

Suppose you project away that readout's normal, $(-1,1)$. The edited points lie
on the line $x_1=x_2$, so the old subtraction returns zero. But the points are now
$(U+Z/2,U+Z/2)$: both coordinates still contain some of $Z$. We will measure that
remaining information rather than judging only the original probe.

An alternative target is to make every class centroid equal. With one-hot
labels, the $j$th column of the cross-covariance is

$$\operatorname{Cov}(X,1_{Z=j})=P(Z=j)\left(E[X\mid Z=j]-E[X]\right).$$

Thus zero cross-covariance equalizes the centroids. For affine predictors trained
with loss convex in their logits, Jensen's inequality then makes a constant
predictor optimal on this distribution. This is *linear guardedness* in the
[LEACE paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/d066d21c619d0a78c5b557fa3291a8f4-Paper-Conference.pdf).
It is a claim about a predictor class, loss and distribution. It does not say
that the two class distributions are identical. We will build a counterexample.

(Covariance, cross-covariance and whitening are the main tools here. [0.7] Foundations Toolkit, Part 2, builds them with a worked example if you want a refresher.)
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 1 — Compute the paired moments

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return the two means, the population covariance of `x`, and its cross-covariance with `z`. Use denominator `n`, center both arrays, and preserve their dtype and device. For our
binary example a single signed label column has the same removable span as centered two-column one-hot labels.

<details>
<summary>Help</summary>

Write `xc = x - x.mean(0)` and `zc = z - z.mean(0)`. Cross-covariance has shape `[representation_width, concept_width]`; it is not `zc.T @ xc`.

</details>

<details>
<summary>Expected output</summary>

For the four points, the covariance is `[[4, 4], [4, 5]]` and the signed-label cross-covariance is `[[0], [1]]`. Translating the representations changes the mean but neither
covariance.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def centered_statistics(x: t.Tensor, z: t.Tensor) -> dict:
#     """Population second moments of paired rows, preserving their affine means."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def centered_statistics(x: t.Tensor, z: t.Tensor) -> dict:
    """Population second moments of paired rows, preserving their affine means."""
    if x.ndim != 2 or z.ndim != 2 or len(x) != len(z) or len(x) < 2:
        raise ValueError("Use at least two paired rows in X and Z.")
    if not x.is_floating_point() or not z.is_floating_point():
        raise ValueError("Use floating representations and floating one-hot labels.")
    if x.dtype != z.dtype or x.device != z.device or not x.shape[1] or not z.shape[1]:
        raise ValueError("Use nonempty features with matching dtype and device.")
    if not t.isfinite(x).all() or not t.isfinite(z).all():
        raise ValueError("Moments require finite data.")
    mean_x, mean_z = x.mean(0), z.mean(0)
    xc, zc = x - mean_x, z - mean_z
    return dict(mean_x=mean_x, mean_z=mean_z,
                covariance=xc.T @ xc / len(x), cross_covariance=xc.T @ zc / len(x))
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_centered_moments(SimpleNamespace(**globals()))
# END FILTERS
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
# ! TAGS: [main]

u, concept = t.tensor(list(itertools.product((-2., 2.), (-1., 1.))), dtype=t.float64).T
points = t.stack((u, u + concept), 1)
concept_column = concept[:, None]
labels = (concept > 0).long()
old_normal = t.tensor([-1., 1.], dtype=t.float64)
old_normal /= old_normal.norm()
old_probe_erasure = dict(mean=points.mean(0), left=old_normal[:, None], right=old_normal[None], rank=1)
print("Every point (U, Z, x1, x2):")
for side, z, row in zip(u, concept, points):
    print(f"U={side:+.0f}, Z={z:+.0f}: ({row[0]:+.0f}, {row[1]:+.0f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Derive a small edit
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The constraint fixes the nullspace, not the destination

For an affine edit $r(x)=Px+b$, the erasure constraint is $P\Sigma_{XZ}=0$.
Orthogonally removing the column span of $\Sigma_{XZ}$ satisfies it. But this
only chooses one possible destination for the edited points.

In our example, the removable span is the second coordinate. Setting that
coordinate to zero loses both $Z$ and the useful contribution $U$. Replacing it
with the first coordinate also removes $Z$, but preserves $U$. Before computing
anything, predict the mean squared edit distance in those two cases.

Whitening will let us solve the general problem. In directions where empirical
variance is zero, there is nothing to rescale. Track that support explicitly;
blindly dividing by tiny eigenvalues can turn a small new-data difference into
a large intervention.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 2 — Whiten the empirical support

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Whitening rescales each direction of variation to unit variance ([0.7] Foundations Toolkit, Part 2, derives it). Diagonalize a symmetric positive-semidefinite covariance. Return whitening and unwhitening matrices, the numerical rank, eigenvalues and cutoff. By default use `width *
machine_epsilon` as the relative eigenvalue cutoff. Reject materially negative or nonsymmetric inputs; tiny numerical negatives may be clipped.

<details>
<summary>Hint: the rank cutoff</summary>

An eigenvalue counts as variance only if it is above `rcond * largest_eigenvalue`. Below that it is rounding error, and `1/sqrt(s)` would blow it up into a huge number. Find `keep = eigenvalues > cutoff` first and build both matrices from the kept eigenvalues only.

</details>

<details>
<summary>Help</summary>

For an eigenvalue `s > cutoff`, use `1 / sqrt(s)` to whiten and `sqrt(s)` to unwhiten. Use zero in both matrices outside the retained support. Their product is the support
projector, not necessarily the identity.

</details>

<details>
<summary>Expected output</summary>

For `diag([9, 1, 0])`, whitening is `diag([1/3, 1, 0])`, unwhitening is `diag([3, 1, 0])`, and the retained rank is two.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def psd_whitener(covariance: t.Tensor, rcond: float | None=None) -> dict:
#     """Whiten on the empirical support and preserve an explicit numerical rank."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def psd_whitener(covariance: t.Tensor, rcond: float | None = None) -> dict:
    """Whiten on the empirical support and preserve an explicit numerical rank."""
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1] or not len(covariance):
        raise ValueError("The covariance must be a nonempty square matrix.")
    if not covariance.is_floating_point() or not t.isfinite(covariance).all():
        raise ValueError("Use a finite real floating covariance.")
    eps = t.finfo(covariance.dtype).eps
    relative = len(covariance) * eps if rcond is None else rcond
    if relative < 0 or not t.isfinite(t.tensor(relative)):
        raise ValueError("The relative eigenvalue cutoff must be finite and nonnegative.")
    scale = float(covariance.abs().max())
    if not t.allclose(covariance, covariance.T, atol=10 * len(covariance) * eps * scale, rtol=0):
        raise ValueError("The covariance must be symmetric.")
    eigenvalues, vectors = t.linalg.eigh((covariance + covariance.T) / 2)
    if eigenvalues.min() < -10 * len(covariance) * eps * eigenvalues.abs().max():
        raise ValueError("The covariance must be positive semidefinite.")
    eigenvalues = eigenvalues.clamp_min(0)
    threshold = eigenvalues.max() * relative
    keep = eigenvalues > threshold
    roots = t.where(keep, eigenvalues.sqrt(), 0)
    inverse_roots = t.zeros_like(roots)
    inverse_roots[keep] = 1 / roots[keep]
    return dict(whiten=(vectors * inverse_roots) @ vectors.T,
                unwhiten=(vectors * roots) @ vectors.T,
                rank=int(keep.sum()), eigenvalues=eigenvalues, threshold=float(threshold))
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_psd_support_and_rejection(SimpleNamespace(**globals()))
# END FILTERS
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
### Exercise 3 — Remove the cross-covariance span

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Compute a thin orthonormal basis `Q` for the nonzero left singular space of the cross-covariance. Store the edit as `left=Q`, `right=Q.T`, plus the training mean and rank. This is
a baseline with a precise guarantee, unlike removing whichever classifier happened to fit well.

<details>
<summary>Help</summary>

Common bug: treating a fitted probe coefficient as the cross-covariance span.
These are different objects. The actual retained map is `I - left @ right`. A zero-rank cross-covariance should produce factors of shapes `[width, 0]` and `[0, width]`.

</details>

<details>
<summary>Expected output</summary>

For our example the rank-one removable span is the second coordinate. Its projector is `diag([0, 1])`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_orthogonal_eraser(x: t.Tensor, z: t.Tensor, svd_atol: float=1e-10) -> dict:
#     """Remove the cross-covariance span, rather than a fitted classifier's normal."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_orthogonal_eraser(x: t.Tensor, z: t.Tensor, svd_atol: float = 1e-10) -> dict:
    """Remove the cross-covariance span, rather than a fitted classifier's normal."""
    if svd_atol < 0 or not t.isfinite(t.tensor(svd_atol)):
        raise ValueError("Use a finite nonnegative singular-value cutoff.")
    stats = centered_statistics(x, z)
    u, singular, _ = t.linalg.svd(stats["cross_covariance"], full_matrices=False)
    basis = u[:, singular > svd_atol]
    return dict(mean=stats["mean_x"], left=basis, right=basis.T,
                rank=basis.shape[1], cross_singular_values=singular)
# END SOLUTION
# HIDE
# FILTERS: ~python
orthogonal = fit_orthogonal_eraser(points, concept_column)
t.testing.assert_close(orthogonal["left"] @ orthogonal["right"], t.diag(t.tensor([0., 1.], dtype=t.float64)))
print("The orthogonal baseline removes exactly the cross-covariance span.")
# END FILTERS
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
## Keep the predictable part of each coordinate

Write $W=(\Sigma_{XX}^{1/2})^+$ for whitening on the empirical support, and let
$Q$ span the columns of $W\Sigma_{XZ}$. In whitened coordinates the unwanted
correlation lives in an orthogonal subspace. Remove that component, map the
removed amount back to the original coordinates, and subtract it:

$$r(x)=x-W^+QQ^TW(x-\mu),\qquad \mu=E[X].$$

The two thin factors are $L=W^+Q$ and $R=Q^TW$, so $P=I-LR$.
Generally $L\ne R^T$: this is an oblique projection. The loss being minimized
is the expected squared displacement of the original data, subject to the
zero-cross-covariance constraint. In a singular problem, this identifies the
edit on the observed support; behavior outside that support needs care.

We will also expose a covariance-shrinkage option for the native experiment.
With positive shrinkage, whitening uses a spherical covariance mixture. That
changes the fitting objective; it must not be described as the unregularized
empirical optimum. Leave it at zero for the following exact exercises.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 4 — Fit LEACE from the paired moments

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Construct `L` and `R` using your moments and whitening function. Use the same explicitly named SVD cutoff throughout. Return both factors and diagnostics, including the covariance
support rank. The optional spherical covariance mixture is `(1-alpha) * covariance + alpha * trace(covariance)/width * I`.

<details>
<summary>Hint: which pseudo-inverse goes where</summary>

The *whitening* matrix $W$ (not its inverse) goes on the right: `right = basis.T @ W`, so the edit sees whitened coordinates. The
*unwhitening* matrix $W^+$ goes on the left: `left = W_plus @ basis`, which maps the removed amount back to the original
coordinates. On the four points the product `I - left @ right` comes out as `[[1, 0], [1, 0]]`. If you swap the two matrices you
get an orthogonal projector instead.

</details>

<details>
<summary>Help</summary>

Perform SVD on `W @ cross_covariance`, not on raw activations or on the fitted probe coefficients. The factor shapes are `[width, removed_rank]` and `[removed_rank, width]`. Keep
the original training mean.

</details>

<details>
<summary>Expected output</summary>

The four-point fitted map is `[[1, 0], [1, 0]]`. An independent KKT constrained-quadratic solve should agree on a separate random full-rank problem.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_leace(x: t.Tensor, z: t.Tensor, *, covariance_rcond: float | None=None, svd_atol: float=1e-10, shrinkage: float=0.0) -> dict:
#     """Fit the whiten-project-unwhiten eraser as two thin factors.

#     shrinkage=0 is the empirical least-squares solution. Positive shrinkage
#     uses a spherical covariance surrogate; it is a different fitting objective.
#     """
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_leace(x: t.Tensor, z: t.Tensor, *, covariance_rcond: float | None = None,
              svd_atol: float = 1e-10, shrinkage: float = 0.0) -> dict:
    """Fit the whiten-project-unwhiten eraser as two thin factors.

    shrinkage=0 is the empirical least-squares solution. Positive shrinkage
    uses a spherical covariance surrogate; it is a different fitting objective.
    """
    if not 0 <= shrinkage <= 1 or svd_atol < 0 or not t.isfinite(t.tensor(svd_atol)):
        raise ValueError("Use shrinkage in [0, 1] and a finite nonnegative SVD cutoff.")
    stats = centered_statistics(x, z)
    covariance = stats["covariance"]
    eye = t.eye(len(covariance), dtype=x.dtype, device=x.device)
    surrogate = (1 - shrinkage) * covariance + shrinkage * covariance.trace() / len(covariance) * eye
    geometry = psd_whitener(surrogate, covariance_rcond)
    whiten, unwhiten = geometry["whiten"], geometry["unwhiten"]
    u, singular, _ = t.linalg.svd(whiten @ stats["cross_covariance"], full_matrices=False)
    basis = u[:, singular > svd_atol]
    return dict(mean=stats["mean_x"], left=unwhiten @ basis, right=basis.T @ whiten,
                rank=basis.shape[1], covariance_rank=geometry["rank"],
                covariance_threshold=geometry["threshold"],
                cross_singular_values=singular, shrinkage=shrinkage)
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_independent_kkt_optimality(SimpleNamespace(**globals()))
# END FILTERS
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
### Exercise 5 — Apply the affine edit

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Apply the fitted low-rank factors to new row vectors. Keep the unconditional mean, avoid changing the input tensor, and multiply in an order that uses the thin intermediate rather
than materializing a dense matrix.

<details>
<summary>Help</summary>

The column-vector equation becomes `x - ((x - mean) @ right.T) @ left.T` for row vectors. Preserve the fit's dtype and device; convert explicitly at the transformer boundary later.

</details>

<details>
<summary>Expected output</summary>

LEACE maps `(U, U+Z)` to `(U, U)`, with average squared edit distance 1. Orthogonal covariance removal costs 5. Applying either exact projector twice gives the same result.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def apply_eraser(x: t.Tensor, eraser: dict) -> t.Tensor:
#     """Apply an affine low-rank edit to row vectors without an O(d squared) map."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def apply_eraser(x: t.Tensor, eraser: dict) -> t.Tensor:
    """Apply an affine low-rank edit to row vectors without an O(d squared) map."""
    left, right, mean = eraser["left"], eraser["right"], eraser["mean"]
    if (x.ndim != 2 or mean.shape != (x.shape[1],) or left.ndim != 2 or right.ndim != 2
            or left.shape[0] != x.shape[1] or right.shape != (left.shape[1], x.shape[1])):
        raise ValueError("Use X[n,d], mean[d], left[d,k], and right[k,d].")
    if any(a.dtype != x.dtype or a.device != x.device for a in (left, right, mean)):
        raise ValueError("Apply the eraser in its fitted dtype and device.")
    return x - ((x - mean) @ right.T) @ left.T
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_four_point_optimal_edit(SimpleNamespace(**globals()))
tests.test_affine_mean_preservation_and_identity(SimpleNamespace(**globals()))
tests.test_singular_covariance_and_randomized_invariants(SimpleNamespace(**globals()))
# END FILTERS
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
## See where the points went

The same colors identify the concept in every panel. Each arrow joins an
original point to its edited position. The old-probe projection puts all points
on the diagonal, yet the two class centroids still differ along that diagonal.
LEACE puts corresponding concept values at the same side-variable position.
The orthogonal baseline also merges the classes, but discards a predictable
part of the second coordinate. In the bottom panels, the two filled concept
markers coincide; an orange dot lies directly over a blue one.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the four points are $X=(U,U+Z)$ with $U\in\{-2,2\}$ and $Z\in\{-1,1\}$. An eraser must make the two
class means equal and should move the points as little as it can. Which of the four points move, and where to? Orthogonal removal
of the cross-covariance span also equalizes the means: will it move the points more or less than LEACE, and why would "closest to
one nullspace" not be the same as "least distortion"?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

exact_erasers = {
    "No intervention": dict(mean=points.mean(0), left=t.empty(2, 0, dtype=t.float64), right=t.empty(0, 2, dtype=t.float64), rank=0),
    "Remove old probe": old_probe_erasure,
    "Orthogonal covariance": fit_orthogonal_eraser(points, concept_column),
    "LEACE": fit_leace(points, concept_column),
}
exact_edits = {name: apply_eraser(points, fit) for name, fit in exact_erasers.items()}
fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
for ax, (name, edited) in zip(axes.flat, exact_edits.items()):
    for label, color in [(0, "#487d9b"), (1, "#bf4c28")]:
        mask = labels == label
        ax.scatter(points[mask, 0], points[mask, 1], facecolors="none", edgecolors=color, s=85, label=f"Z={2*label-1:+d} original")
        ax.scatter(edited[mask, 0], edited[mask, 1], color=color, s=32, label=f"Z={2*label-1:+d} edited")
        for start, end in zip(points[mask], edited[mask]):
            ax.annotate("", xy=end.numpy(), xytext=start.numpy(), arrowprops=dict(arrowstyle="->", color=color, alpha=.65))
    covariance = centered_statistics(edited, concept_column)["cross_covariance"].norm()
    ax.set(title=f"{name}: cross-covariance norm {covariance:.2f}", xlim=(-3.5, 3.5), ylim=(-3.5, 3.5), xlabel="First coordinate", ylabel="Second coordinate", aspect="equal")
axes[0, 0].legend(fontsize=7)
fig.savefig(assets_dir / "erasure_four_point_geometry.png", dpi=160)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_four_point_geometry.png" width="1000">
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

comparison_edits = {**exact_edits, "Erase everything": points.mean(0).expand_as(points)}
fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
for ax, values, title in [
    (axes[0], [float(centered_statistics(x, concept_column)["cross_covariance"].norm()) for x in comparison_edits.values()], "Remaining cross-covariance"),
    (axes[1], [float((x - points).square().sum(1).mean()) for x in comparison_edits.values()], "Mean squared edit distance"),
    (axes[2], [float((x[:, 0] - u).square().mean()) for x in comparison_edits.values()], "Damage to side coordinate U"),
]:
    ax.bar(range(len(values)), values, color=["#8a9eb2", "#8a9eb2", "#487d9b", "#bf4c28", "#8a9eb2"])
    ax.set_xticks(range(len(values)), list(comparison_edits), rotation=35, ha="right")
    ax.set(title=title)
fig.savefig(assets_dir / "erasure_constraint_and_distortion.png", dpi=160)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_constraint_and_distortion.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Interpretation — why is the oblique projection smaller?</summary>

Orthogonal projection minimizes distance to a *fixed destination subspace*.
Our constraint does not fix that subspace: it requires the class-mean difference
to lie in the removed map's nullspace. The first coordinate predicts part of
the second, so retaining that prediction gives a different destination with
less average distortion. Removing everything also satisfies the constraint,
but destroys the side variable. A successful constraint alone is insufficient.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from chapter11_representation_geometry.exercises.part4_concept_erasure.reference_parity import compare_reference
reference_comparison = compare_reference(SimpleNamespace(**globals()))
(assets_dir / "author_parity.json").write_text(json.dumps(reference_comparison, indent=2) + "\n")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The comparison loads hash-checked author code from a pinned commit and checks
full-rank, singular and translated examples. It explicitly disables the author
package's covariance shrinkage and trace regularization, so it compares the
same empirical objective. Library defaults are not interchangeable scientific
settings. The separate KKT test gives an oracle that does not reuse whitening.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Try to read the concept again
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A new probe gets a new direction

Do not evaluate an eraser solely by applying a probe trained on the original
activations. Its input distribution has changed. Fit a fresh predictor and keep
its intercept: erasure does not make an imbalanced class prior disappear.

For these small balanced examples, constant prediction has log loss `log(2)`.
The following probe standardizes using its training rows only, then minimizes a
convex binary logistic objective with a small, explicit L2 penalty. It returns
the coefficient in the original coordinate system. Its thresholded accuracy
and log loss are separate measurements. ([0.7] Foundations Toolkit, Part 4, builds logistic probes.)
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 6 — Refit and evaluate a logistic probe

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement the training-only standardization, scalar intercept and stable logistic objective. Only the probe coefficient and intercept belong in LBFGS. Return a coefficient and
intercept usable directly on unstandardized new rows, plus the fitting history. Evaluation must report both log loss and the fraction of correct thresholded predictions.

<details>
<summary>Help</summary>

If the standardized predictor is `(x-mean)/scale @ w + b`, the original-coordinate coefficient is `w/scale` and its intercept is `b - mean @ (w/scale)`. An empty or single-class
training task cannot support the intended comparison.

</details>

<details>
<summary>Expected output</summary>

The old probe has loss `log(2)` after its direction is removed, but a new probe improves that loss. After the exact LEACE edit, the constant logistic predictor is optimal on these
four points.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_binary_probe(x: t.Tensor, labels: t.Tensor, *, l2: float=0.001, steps: int=150) -> dict:
#     """Refit a convex logistic probe from training rows only, including an intercept."""
#     raise NotImplementedError()

# def evaluate_binary_probe(x: t.Tensor, labels: t.Tensor, probe: dict) -> dict:
#     """Keep convex log loss and thresholded accuracy as different measurements."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_binary_probe(x: t.Tensor, labels: t.Tensor, *, l2: float = 1e-3,
                     steps: int = 150) -> dict:
    """Refit a convex logistic probe from training rows only, including an intercept."""
    if x.ndim != 2 or labels.shape != (len(x),) or len(x) < 2:
        raise ValueError("Use one binary label for each representation row.")
    if not t.all((labels == 0) | (labels == 1)) or labels.unique().numel() != 2:
        raise ValueError("Training must contain both binary classes.")
    if not x.is_floating_point() or not t.isfinite(x).all() or l2 < 0 or steps < 1:
        raise ValueError("Use finite floating activations and a valid optimization budget.")
    mean = x.mean(0)
    scale = (x - mean).square().mean(0).sqrt()
    scale = t.where(scale > t.finfo(x.dtype).eps, scale, 1)
    standardized = (x - mean) / scale
    target = labels.to(dtype=x.dtype, device=x.device)
    w = t.zeros(x.shape[1], dtype=x.dtype, device=x.device, requires_grad=True)
    b = target.mean().logit().detach().requires_grad_(True)
    optimizer = t.optim.LBFGS([w, b], max_iter=steps, tolerance_grad=1e-10,
                             tolerance_change=1e-12, line_search_fn="strong_wolfe")
    history = []

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(standardized @ w + b, target)
        objective = loss + l2 * w.square().sum() / 2
        objective.backward()
        history.append(float(objective.detach()))
        return objective

    optimizer.step(closure)
    coefficient = w.detach() / scale
    intercept = b.detach() - mean @ coefficient
    return dict(coefficient=coefficient, intercept=intercept, training_mean=mean,
                training_scale=scale, objective_history=history, l2=l2)


def evaluate_binary_probe(x: t.Tensor, labels: t.Tensor, probe: dict) -> dict:
    """Keep convex log loss and thresholded accuracy as different measurements."""
    logits = x @ probe["coefficient"] + probe["intercept"]
    loss = F.binary_cross_entropy_with_logits(logits, labels.to(logits))
    return dict(log_loss=float(loss), accuracy=float(((logits > 0) == labels.bool()).double().mean()),
                probabilities=logits.sigmoid(), logits=logits)
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_probe_removal_requires_refitting(SimpleNamespace(**globals()))
tests.test_nonlinear_information_and_loss_boundary(SimpleNamespace(**globals()))
# END FILTERS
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
**Make a prediction first:** the old probe's direction has been removed, and separately LEACE has equalized the class means. For
each, will a *new* logistic reader, fitted on the edited points, beat the constant predictor's log loss of $\log 2\approx0.69$?
Which of the two edits can disable the original subtraction yet leave a recoverable linear signal?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

old_probe = dict(coefficient=t.tensor([-1., 1.], dtype=t.float64), intercept=t.tensor(0., dtype=t.float64))
probe_results = {}
for name, edited in exact_edits.items():
    fresh_probe = fit_binary_probe(edited, labels, l2=1e-4)
    probe_results[name] = dict(old=evaluate_binary_probe(edited, labels, old_probe), fresh=evaluate_binary_probe(edited, labels, fresh_probe))
fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
for offset, field, color in [(-.18, "old", "#8a9eb2"), (.18, "fresh", "#bf4c28")]:
    ax.bar(np.arange(len(probe_results)) + offset, [row[field]["log_loss"] for row in probe_results.values()], width=.35, label=f"{field.capitalize()} probe", color=color)
ax.axhline(math.log(2), color="#182c3a", linestyle="--", label="Constant class-prior predictor")
ax.set_xticks(range(len(probe_results)), list(probe_results), rotation=20, ha="right")
ax.set(ylabel="Binary log loss (lower is better)", title="Breaking one probe does not erase a predictor class")
ax.legend(fontsize=8)
fig.savefig(assets_dir / "erasure_probe_refitting.png", dpi=160)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_probe_refitting.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A guarantee can hold while information survives

Consider representations at `-2, +2` for class 1 and `-1, +1` for class 0.
Both class means are zero. LEACE correctly makes no edit. Squaring the
representation still reveals the class perfectly.

There is a subtler point: the hard threshold `x > 1.5` is correct on three of
four examples. Its log loss is worse than constant prediction. The theorem
concerns losses convex in affine logits; 0–1 classification loss is not one of
them. Inspect both panels before deciding what “chance performance” means.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** class 1 sits at $x=\pm2$ and class 0 at $x=\pm1$, so both class means are zero. What will LEACE do to these points? Can a linear logistic reader beat the constant predictor? Can a single hard threshold on $x$ beat 50% accuracy, and can a quadratic reader?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

nonlinear_x = t.tensor([[-2.], [2.], [-1.], [1.]], dtype=t.float64)
nonlinear_labels = t.tensor([1, 1, 0, 0])
nonlinear_z = F.one_hot(nonlinear_labels, 2).double()
nonlinear_edit = apply_eraser(nonlinear_x, fit_leace(nonlinear_x, nonlinear_z))
slopes = t.linspace(-3, 3, 151, dtype=t.float64)
slopes[75] = 0.  # Make the constant predictor exact rather than a rounding-sized slope.
logits = slopes[:, None] * (nonlinear_edit[:, 0] - 1.5)[None]
losses = F.binary_cross_entropy_with_logits(logits, nonlinear_labels.double().expand_as(logits), reduction="none").mean(1)
accuracies = ((logits > 0) == nonlinear_labels.bool()).double().mean(1)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
axes[0].plot(slopes, losses, label="Affine threshold family", color="#bf4c28")
axes[0].axhline(math.log(2), color="#8a9eb2", linestyle="--", label="Constant loss")
axes[0].set(xlabel="Slope in slope × (x − 1.5)", ylabel="Binary log loss", title="The constant predictor minimizes convex loss")
axes[0].legend(fontsize=8)
axes[1].plot(slopes, accuracies, color="#487d9b", label="Hard linear threshold")
axes[1].scatter([0], [.5], color="#182c3a", zorder=3, label="Exactly zero slope")
axes[1].axhline(.5, color="#8a9eb2", linestyle="--", label="Class-prior accuracy")
axes[1].axhline(float(((nonlinear_edit[:, 0].square() > 2.5) == nonlinear_labels.bool()).double().mean()), color="#bf4c28", linestyle=":", label="Quadratic readout")
axes[1].set(xlabel="Same affine slope", ylabel="Accuracy", ylim=(0, 1.05), title="Different predictor/loss, different conclusion")
axes[1].legend(fontsize=8)
fig.savefig(assets_dir / "erasure_nonlinear_counterexample.png", dpi=160)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_nonlinear_counterexample.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try It Yourself — change the predictable side contribution

Change `SIDE_SCALE` and `COUPLING`. Predict how the orthogonal baseline's
collateral distortion changes before rerunning. The complete pairing of each
side value with both concepts keeps the two latent variables independent in
this finite dataset. This play alters the mechanism, not only the plot limits.
Afterwards, add an independent constant third coordinate and verify that the
affine eraser preserves it without trying to invert its zero variance.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Before rerunning with new settings, predict which of the three bars changes. Afterwards, add an independent constant third coordinate and verify that the affine eraser preserves it without trying to invert its zero variance.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SIDE_SCALE, COUPLING = 2., 1.5
side_grid = t.linspace(-SIDE_SCALE, SIDE_SCALE, 31, dtype=t.float64).repeat_interleave(2)
play_concept = t.tensor([-1., 1.], dtype=t.float64).repeat(31)
play_x = t.stack((side_grid, COUPLING * side_grid + play_concept), 1)
play_edits = {
    "No intervention": play_x,
    "Orthogonal covariance": apply_eraser(play_x, fit_orthogonal_eraser(play_x, play_concept[:, None])),
    "LEACE": apply_eraser(play_x, fit_leace(play_x, play_concept[:, None])),
}
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
for (name, edited), color in zip(play_edits.items(), ["#8a9eb2", "#487d9b", "#bf4c28"]):
    axes[0].scatter(edited[:, 0], edited[:, 1], s=10, alpha=.65, label=name, color=color)
axes[0].set(xlabel="First coordinate", ylabel="Second coordinate", title=f"Side scale {SIDE_SCALE}, coupling {COUPLING}")
axes[0].legend(fontsize=7)
axes[1].bar(list(play_edits), [float((x - play_x).square().sum(1).mean()) for x in play_edits.values()], color=["#8a9eb2", "#487d9b", "#bf4c28"])
axes[1].set(ylabel="Mean squared displacement", title="Same concept constraint, different edit cost")
axes[1].tick_params(axis="x", rotation=15)
fig.savefig(assets_dir / "erasure_covariance_play.png", dpi=160)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_covariance_play.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<!-- Native study starts here -->
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ What happens inside GPT-2?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A role, a readout, and an answer

Consider `At the station, Mary met John, and Mary handed a ticket to`.
The expected next name is John. Our binary concept $R$ says whether the repeated
subject is the first or the second person. Removing a representation of $R$
might impair the model's answer, leave it unchanged, or damage unrelated
behavior as well. A probe alone cannot distinguish these outcomes.

We intervene at two prescribed sites: the input to block 6 at the repeated
subject token, and the input to block 9 at the last token. Block numbers are
zero-based. Only one residual vector is edited per sentence; all later native
transformer blocks, normalization and the full vocabulary head still execute.
The helper below handles tokenization, padding, hooks and cached continuation.
The eraser and every comparison are built with the functions you implemented.

Two kinds of collateral damage are measured at the same site and with the same edit:

- **A side task GPT-2 can do.** `Mary and John found a book. Then Mary picked up the` should continue with ` book`, whoever the
  repeated subject is. Native GPT-2 gets every one (100%) of these right, so a drop is a real drop. (An earlier version of this task, "They found a",
  had a native accuracy of exactly 0.5, which made its damage numbers noise.)
- **Neutral text.** The first 32 tokens of 100 documents from the Pile. We edit one residual vector (the token in the middle of the window
  for the block 6 site, the last token for the block 9 site) and measure $D_{KL}(q\|p)$ between GPT-2's native next-token distribution $q$ and the
  edited one $p$ at the last token, over the full vocabulary. The eraser never saw these documents.

## Keep four roles for the data

| Split | Role prompts | Purpose |
| --- | ---: | --- |
| Eraser fitting | 512 | Fit moments and the original probe |
| Independent probe fitting | 320 | Fit a new reader on transformed inputs |
| Development | 160 | Inspect the prescribed comparison |
| Final | 288 | Evaluate all retained conditions on new frames and name pairs |

There are also 320 development and 384 final side-task prompts and 100 Pile documents. We keep native
errors and every declared example. Both roles are balanced. The second split
matters: fitting a probe only on the very examples whose cross-covariance was
forced to zero can hide information that remains recoverable on new inputs.

The fixed model is GPT-2 revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`.
The CPU experiment uses float32 native activations and float64 moment/probe
fitting. Outcomes are computed batch by batch and only per-row numbers are kept, so it needs under 4 GB of RAM. The next cell downloads the checkpoint (about 0.5 GB) the first time you run it.

You can stop after the exact examples and return to this part later.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from transformers import AutoModelForCausalLM, AutoTokenizer
from chapter11_representation_geometry.exercises.part4_concept_erasure import erasure_data as data
from chapter11_representation_geometry.exercises.part4_concept_erasure.erasure_data import (
    capture_native, continue_native, forward_with_edits, full_forward_intervention, weight_digest,
)

protocol = data  # the sites, shrinkage and random-draw settings sit beside the prompts


# This helper only writes readable metrics.
def plain_metrics(value):
    if isinstance(value, t.Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {key: plain_metrics(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_metrics(item) for item in value]
    return value


tokenizer = AutoTokenizer.from_pretrained(data.MODEL_ID, revision=data.REVISION)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    data.MODEL_ID, revision=data.REVISION,
    dtype=t.float32, attn_implementation="eager",
).cpu().eval()
model.requires_grad_(False)
weights_before = weight_digest(model)
rows = {split: data.prompt_rows(split) for split in ["train", "probe_train", "development"]}
rows["object_development"] = data.prompt_rows("development", "object")
rows["pile"] = data.pile_rows(tokenizer)
answer_ids = data.answer_token_ids(tokenizer, rows["train"])
caches = {split: capture_native(model, tokenizer, values, layers=(6, 9)) for split, values in rows.items()}
role_labels = {split: t.tensor([row["role"] for row in rows[split]]) for split in ["train", "probe_train", "development"]}


def targets_for(task):
    if task == "pile":
        return t.tensor([row["answer_id"] for row in rows["pile"]])  # the actual next token of the document
    return t.tensor([answer_ids[row["answer"]] for row in rows[task]])


targets = {task: targets_for(task) for task in ["development", "object_development", "pile"]}
print("Captured 512 eraser-fitting, 320 probe-fitting and 160 development role rows, 320 side-task rows and 100 Pile documents.")
print("Example:", rows["development"][0]["prompt"], "→", rows["development"][0]["answer"])
print("Side-task example:", rows["object_development"][0]["prompt"], "→", rows["object_development"][0]["answer"])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Match the intervention, then compare the behavior

A rank-one oblique edit can move an activation much further than a rank-one
orthogonal projection. A random rank-one baseline therefore controls the
number of removed directions but not the amount of damage. We will show both
rank-matched and displacement-matched controls.

For each fixed random unit vector $q$, let $d_i$ be the length of the LEACE
edit for example $i$. Our matched control is

$$x'_i=x_i-\operatorname{sign}((x_i-\mu)^Tq)\,d_iq.$$

Use positive sign when the projection is exactly zero. This control receives
no evaluation label. It has the same displacement length on **each example**,
not just on average. Because its magnitude depends on the input, it is a
nonlinear control; it is not an affine eraser or a competing LEACE solution.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 7 — Match each random edit to its target magnitude

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement the equation above using `apply_eraser` to obtain the target
magnitude. The tests check per-example lengths, direction, zero edit, and that
the control does not accidentally reuse the learned direction.

Expected output: `Per-example norm, random direction and zero-edit control checks passed!`

<details>
<summary>Help</summary>

Compute one norm per row with `norm(dim=-1)`. Do not normalize all examples
by one global norm. The sign orients the random edit toward the fitted mean
along $q$; its length still comes from the target eraser.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def matched_random_edit(x: t.Tensor, mean: t.Tensor, direction: t.Tensor, target_eraser: dict) -> t.Tensor:
#     """A control with each example's target edit norm and a fixed random direction.

# This magnitude-matched control is nonlinear in X. It is not claimed to be
# an affine eraser or to satisfy a zero-cross-covariance constraint."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def matched_random_edit(x: t.Tensor, mean: t.Tensor, direction: t.Tensor,
                        target_eraser: dict) -> t.Tensor:
    """A control with each example's target edit norm and a fixed random direction.

    This magnitude-matched control is nonlinear in X. It is not claimed to be
    an affine eraser or to satisfy a zero-cross-covariance constraint.
    """
    if direction.shape != (x.shape[1],) or mean.shape != direction.shape:
        raise ValueError("Use one random direction and the training mean.")
    if not t.allclose(direction.norm(), direction.new_tensor(1.), atol=1e-10, rtol=1e-10):
        raise ValueError("The random direction must have unit length.")
    magnitude = (apply_eraser(x, target_eraser) - x).norm(dim=-1)
    projection = (x - mean) @ direction
    sign = t.where(projection >= 0, 1., -1.)
    return x - (sign * magnitude)[:, None] * direction
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_random_control_matches_each_edit_norm(SimpleNamespace(**globals()))
# END FILTERS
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
### Exercise 8 — Measure answers and collateral changes separately

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Given intervened logits, native logits and target token IDs, return **one value per row** (no averages, and no copy of the full-vocabulary tensors):
whether the intervened and native winners are correct, the target's loss and probability, whether the winning token changed, and
$D_{KL}(q\|p)$ from the native distribution $q$ to the intervened distribution $p$. Normalize over the full vocabulary.
Keeping rows rather than averages lets us stream thousands of conditions through the model without holding every logit in memory. ([0.7] Foundations Toolkit, Part 1, builds KL if you want a refresher.)

Expected output: `Per-row target, native-error and full-vocabulary KL checks passed!`

<details>
<summary>Hint: the direction of the KL</summary>

We ask how surprised the *edited* model $p$ is by what the *native* model $q$ would have said, so the native distribution weights the sum:
$\sum_v q_v(\log q_v-\log p_v)$. In code, `log_q.exp() * (log_q - log_p)` summed over the vocabulary. Swapping the two distributions gives a different number.

</details>

<details>
<summary>Help</summary>

Use `log_softmax` for both distributions. A changed winner can be a repair
of an original mistake; keep native correctness separate from intervened correctness. Restricting normalization to the two names would conceal other
answers, so the test includes a third token.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def compare_model_outputs(logits: t.Tensor, native_logits: t.Tensor, targets: t.Tensor) -> dict:
#     """Per-row correctness, target loss, winner change and KL from the native distribution."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def compare_model_outputs(logits: t.Tensor, native_logits: t.Tensor, targets: t.Tensor) -> dict:
    """Per-row comparison of the intervened and native next-token distributions.

    Nothing is averaged and no full-vocabulary tensor is kept, so batches can be streamed.
    """
    if (logits.ndim != 2 or logits.shape != native_logits.shape or not len(logits)
            or targets.shape != (len(logits),)):
        raise ValueError("Use two equally shaped full-vocabulary batches and one target per row.")
    if not t.isfinite(logits).all() or not t.isfinite(native_logits).all():
        raise ValueError("Native comparisons require finite logits.")
    log_p, log_q = logits.log_softmax(-1), native_logits.log_softmax(-1)
    winner, native_winner = logits.argmax(-1), native_logits.argmax(-1)
    target_log_p = log_p[t.arange(len(logits)), targets]
    return dict(correct=winner == targets, native_correct=native_winner == targets,
                answer_loss=-target_log_p, answer_probability=target_log_p.exp(),
                kl_from_native=(log_q.exp() * (log_q - log_p)).sum(-1),
                changed_winner=winner != native_winner)
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_actual_vocabulary_outcome_metrics(SimpleNamespace(**globals()))
# END FILTERS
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
# ! TAGS: [main]

def summarize(per_row: dict) -> dict:
    """Average per-row outcomes into the numbers we report."""
    correct, native_correct = per_row["correct"], per_row["native_correct"]
    summary = dict(rows=len(correct), correct=int(correct.sum()), accuracy=float(correct.double().mean()),
                   native_correct_count=int(native_correct.sum()),
                   preserved_native_correct=int((correct & native_correct).sum()),
                   answer_loss=float(per_row["answer_loss"].mean()),
                   answer_probability=float(per_row["answer_probability"].mean()),
                   kl_from_native=float(per_row["kl_from_native"].mean()),
                   changed_winner_fraction=float(per_row["changed_winner"].double().mean()))
    if "displacement" in per_row:
        summary["mse"] = float(per_row["displacement"].mean())
    return summary

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Fit the erasers before opening the final set

The empirical covariance has dimension 768 but only 512 fitting rows; its rank
cannot exceed 511. The exact eraser is defined on that empirical support.
For new examples, very small fitted variances can amplify an edit. We keep both
the empirical solution and a fixed 0.01 spherical covariance mixture. The
mixture changes the distortion objective: it must not be described as the
exact minimum of the original empirical objective.

The code retains all five prescribed methods at both sites. It also keeps all
16 random directions at each site, and matches each direction to both LEACE
variants. No method, site or random draw is selected using final outcomes.
The newly fitted reader uses only the independent probe-fitting split, including
its standardization. All choices are in `erasure_protocol.py` and can be read
alongside this cell.

<details>
<summary>Why keep the original probe?</summary>

It is useful as a negative example: projecting away its coefficient can disable
that reader while leaving another reader effective. It is not our only erasure
measurement. Every edited representation receives a new independently fitted
reader before final evaluation.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** we are about to open the development set, and later the final set, at both sites. At the late site
(block 9 input, last token): will a fresh reader, fitted on new sentences after the erasure, be at chance? And will GPT-2 still
name the right person? Compare with the early site (block 6, repeated subject), where we erase the same role.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# A condition stores either an affine eraser or a magnitude-matched control.
# These transformations remain visible and editable in the notebook.
def edit_condition(x, condition):
    if condition["family"].startswith("Matched"):
        return matched_random_edit(x, condition["eraser"]["mean"], condition["direction"], condition["eraser"])
    return apply_eraser(x, condition["eraser"])


def probe_scalars(result):
    return {key: result[key] for key in ["log_loss", "accuracy"]}


condition_bank = {}
training_results = []
for site_index, (layer, position) in enumerate(protocol.SITES):
    site = f"{layer}/{position}"
    train_x = caches["train"].activations(layer, position).double()
    probe_x = caches["probe_train"].activations(layer, position).double()
    z = F.one_hot(role_labels["train"], 2).double()
    old_reader = fit_binary_probe(train_x, role_labels["train"], l2=protocol.PROBE_L2, steps=protocol.PROBE_STEPS)
    q = old_reader["coefficient"] / old_reader["coefficient"].norm()
    mean, width = train_x.mean(0), train_x.shape[1]
    erasers = {
        "No intervention": dict(mean=mean, left=train_x.new_empty(width, 0), right=train_x.new_empty(0, width), rank=0),
        "Probe coefficient": dict(mean=mean, left=q[:, None], right=q[None], rank=1),
        "Orthogonal covariance": fit_orthogonal_eraser(train_x, z, svd_atol=protocol.SVD_ATOL),
        "LEACE empirical": fit_leace(train_x, z, svd_atol=protocol.SVD_ATOL),
        "LEACE shrinkage .01": fit_leace(train_x, z, svd_atol=protocol.SVD_ATOL, shrinkage=protocol.SHRINKAGE),
    }
    conditions = {name: dict(family=name, eraser=eraser) for name, eraser in erasers.items()}
    for draw in range(protocol.RANDOM_DRAWS):
        seed = protocol.RANDOM_SEED_STARTS[site_index] + draw
        random_q = t.randn(width, generator=t.Generator().manual_seed(seed), dtype=t.float64)
        random_q = random_q / random_q.norm()
        random_eraser = dict(mean=mean, left=random_q[:, None], right=random_q[None], rank=1)
        conditions[f"Random rank one/draw{draw:02d}"] = dict(family="Random rank one", eraser=random_eraser, seed=seed)
        for family, target in [("Matched empirical", "LEACE empirical"), ("Matched shrinkage", "LEACE shrinkage .01")]:
            conditions[f"{family}/draw{draw:02d}"] = dict(family=family, eraser=erasers[target], direction=random_q, seed=seed)
    assert set(conditions) == set(protocol.condition_names())
    for name in protocol.condition_names():
        condition = conditions[name]
        edited_train = edit_condition(train_x, condition)
        edited_probe_train = edit_condition(probe_x, condition)
        condition["old_reader"] = old_reader
        condition["new_reader"] = fit_binary_probe(edited_probe_train, role_labels["probe_train"], l2=protocol.PROBE_L2, steps=protocol.PROBE_STEPS)
        fit_metrics = dict(
            site=site, method=name, family=condition["family"],
            covariance_norm=float(centered_statistics(edited_train, z)["cross_covariance"].norm()),
            mse=float((edited_train - train_x).square().sum(1).mean()),
            covariance_rank=condition["eraser"].get("covariance_rank"),
        )
        if name in erasers:
            fitting_reader = fit_binary_probe(edited_train, role_labels["train"], l2=protocol.PROBE_L2, steps=protocol.PROBE_STEPS)
            condition["fitting_reader"] = fitting_reader
            fit_metrics["fitting_probe"] = probe_scalars(evaluate_binary_probe(edited_train, role_labels["train"], fitting_reader))
        training_results.append(fit_metrics)
    condition_bank[site] = conditions
    print(f"{site}: all {len(conditions)} conditions fitted; empirical covariance rank {erasers['LEACE empirical']['covariance_rank']} / {width}.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Check the development result

The expected distinction is between an exact fitting constraint and a new-data
measurement. The empirical and covariance-mixture erasers should drive fitting
cross-covariance close to zero. A refitted logistic probe on those same fitting
examples should then have log loss near $\log 2$. Neither statement predicts
the loss of a reader fitted on the separate probe-training sentences.

Use the next plot to inspect that distinction. A new-data loss above $\log 2$
is a poorly calibrated or wrong reader, not evidence of “more than complete”
erasure. Accuracy and convex loss answer different questions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

@t.no_grad()
def run_native_condition(cache, layer, position, condition, task_targets, batch_size=24, check_rows=2):
    """Per-row outcomes of one condition. Each batch's logits are compared with the native ones and then dropped."""
    activations = cache.activations(layer, position).double()
    per_row = []
    for start in range(0, len(activations), batch_size):
        indices = t.arange(start, min(start + batch_size, len(activations)))
        replacement = edit_condition(activations[indices], condition).to(cache.logits.dtype)
        logits = continue_native(model, cache, layer, indices, replacement, position)
        outcome = compare_model_outputs(logits, cache.logits[indices], task_targets[indices])
        outcome["displacement"] = (replacement.double() - activations[indices]).square().sum(1)
        per_row.append(outcome)
        if start == 0:  # an independent full-model hook run agrees with the cached continuation
            independent = full_forward_intervention(model, cache, layer, indices[:check_rows], replacement[:check_rows], position)
            t.testing.assert_close(logits[:check_rows], independent, atol=3e-4, rtol=0)
    return {key: t.cat([row[key] for row in per_row]) for key in per_row[0]}


base_names = protocol.condition_names()[:5]
development_results = []
for layer, position in protocol.SITES:
    site = f"{layer}/{position}"
    for name in base_names:
        condition = condition_bank[site][name]
        edited = edit_condition(caches["development"].activations(layer, position).double(), condition)
        result = dict(site=site, method=name,
                      new_probe=probe_scalars(evaluate_binary_probe(edited, role_labels["development"], condition["new_reader"])))
        for task in ["development", "object_development"]:
            result[task] = summarize(run_native_condition(caches[task], layer, position, condition, targets[task]))
        development_results.append(result)

short_names = ["No edit", "Old probe", "Orthogonal", "LEACE", "LEACE .01"]
colors = ["#8a9eb2", "#9d73a8", "#487d9b", "#bf4c28", "#d69a39"]
fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
for column, (layer, position) in enumerate(protocol.SITES):
    site = f"{layer}/{position}"
    fitted = [next(row for row in training_results if row["site"] == site and row["method"] == name) for name in base_names]
    developed = [row for row in development_results if row["site"] == site]
    x_axis = np.arange(5)
    axes[0, column].bar(x_axis - .18, [row["fitting_probe"]["log_loss"] for row in fitted], width=.35, color="#8a9eb2", label="Refit on eraser-fitting rows")
    axes[0, column].bar(x_axis + .18, [row["new_probe"]["log_loss"] for row in developed], width=.35, color="#bf4c28", label="Independent reader, new sentences")
    axes[0, column].axhline(math.log(2), color="#182c3a", linestyle="--", label="Constant predictor")
    axes[0, column].set(title=f"Block {layer} input / {position}", ylabel="Binary log loss")
    axes[0, column].legend(fontsize=7)
    axes[1, column].bar(x_axis - .18, [row["development"]["accuracy"] for row in developed], width=.35, color="#487d9b", label="Correct recipient")
    axes[1, column].bar(x_axis + .18, [row["object_development"]["accuracy"] for row in developed], width=.35, color="#d69a39", label="Correct side-task object")
    axes[1, column].set(ylabel="Full-vocabulary accuracy", ylim=(0, 1.05))
    axes[1, column].legend(fontsize=7)
    for ax in axes[:, column]:
        ax.set_xticks(x_axis, short_names, rotation=15)
fig.savefig(assets_dir / "erasure_native_development.png", dpi=160)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_native_development.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

The top row compares two readers of the same edited activations. The grey bars are fitted on the very rows the eraser was fitted
on: for the two LEACE variants their log loss sits at the constant predictor's $\log 2$, because the constraint holds there. The
red bars are readers fitted on *different* sentences. At the early site that reader still reads the role. At the late site its log
loss is far above $\log 2$: it is confidently wrong.

The bottom row is behaviour. Compare the recipient bars with the native "No edit" bar, and the side-task bars with theirs. The .01 mixture changes these numbers; it does not turn a fitting-set theorem into a generalization guarantee.

The full-forward checks inside the cell verify that a cached continuation agrees with an independent hook run on the complete model. They do not certify that the edited direction uniquely represents the role.

</details>

## Final evaluation: every retained condition

The next cell is the first final evaluation. All fitted maps and probes already
exist. It evaluates both sites, all 16 draws of each random family, all 288 role
sentences, all 384 side-task sentences and the 100 Pile documents. The random families appear as ranges of actual draws
in the figures; their variation is not a confidence interval over
people, natural language or all possible seeds.

Rerunning the analysis after seeing these results is exploratory work on an
already inspected final set.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rows["final"] = data.prompt_rows("final")
rows["object_final"] = data.prompt_rows("final", "object")
assert len(rows["final"]) == protocol.FINAL_ROLE_ROWS
assert len(rows["object_final"]) == protocol.FINAL_OBJECT_ROWS
for task in ["final", "object_final"]:
    caches[task] = capture_native(model, tokenizer, rows[task], layers=(6, 9))
    targets[task] = targets_for(task)
role_labels["final"] = t.tensor([row["role"] for row in rows["final"]])
final_results = []
for site_index, (layer, position) in enumerate(protocol.SITES):
    site = f"{layer}/{position}"
    for method_index, name in enumerate(protocol.condition_names()):
        condition = condition_bank[site][name]
        edited_role = edit_condition(caches["final"].activations(layer, position).double(), condition)
        new_probe_result = evaluate_binary_probe(edited_role, role_labels["final"], condition["new_reader"])
        old_probe_result = evaluate_binary_probe(edited_role, role_labels["final"], condition["old_reader"])
        result = dict(site=site, method=name, family=condition["family"],
                      new_probe=probe_scalars(new_probe_result), old_probe=probe_scalars(old_probe_result),
                      final_covariance_norm=float(centered_statistics(edited_role, F.one_hot(role_labels["final"], 2).double())["cross_covariance"].norm()))
        for task in ["final", "object_final", "pile"]:
            outcome = run_native_condition(caches[task], layer, position, condition, targets[task])
            result[task] = summarize(outcome)
            if name == "No intervention":  # the cached continuation reproduces the native model exactly
                assert float(outcome["kl_from_native"].abs().max()) < 1e-6 and t.equal(outcome["correct"], outcome["native_correct"])
            if condition["family"].startswith("Matched"):
                original64 = caches[task].activations(layer, position).double()
                target_norm = (apply_eraser(original64, condition["eraser"]) - original64).norm(dim=1)
                actual_norm = (edit_condition(original64, condition) - original64).norm(dim=1)
                t.testing.assert_close(actual_norm, target_norm, atol=1e-10, rtol=1e-10)
        final_results.append(result)
        if method_index % 10 == 0 or method_index == protocol.CONDITIONS_PER_SITE - 1:
            print(f"{site}: evaluated {method_index + 1}/{protocol.CONDITIONS_PER_SITE} conditions")

assert len(final_results) == 2 * protocol.CONDITIONS_PER_SITE
assert weight_digest(model) == weights_before and all(parameter.grad is None for parameter in model.parameters())
outcomes = len(final_results) * (len(rows["final"]) + len(rows["object_final"]) + len(rows["pile"]))
(assets_dir / "native_summary.json").write_text(json.dumps(plain_metrics(dict(training=training_results, development=development_results, final=final_results)), indent=2) + "\n")
print(f"Completed {outcomes:,} next-token outcomes; model weights unchanged.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The erasure scorecard

One figure, two columns (the two sites), five rows. For each condition it shows the fresh reader's accuracy *and* log loss on the
final sentences, GPT-2's own accuracy at naming the recipient, its accuracy on the side task, and the collateral KL on neutral
Pile text. The dashed lines are the baselines: the constant reader ($1/2$ and $\log 2$) and GPT-2's native accuracy. Each random
family is drawn as a range over its 16 fixed directions, with the individual draws and their median; the matched families copy
each LEACE variant's per-example displacement length, the unmatched "Random rank 1" only copies its rank.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

family_order = base_names + ["Matched empirical", "Matched shrinkage", "Random rank one"]
family_labels = short_names + ["Random, matched to LEACE", "Random, matched to LEACE .01", "Random rank 1"]
family_colors = colors + ["#93593d", "#baa071", "#678770"]
rows_to_plot = [
    ("Fresh reader accuracy", lambda row: row["new_probe"]["accuracy"], .5),
    ("Fresh reader log loss", lambda row: row["new_probe"]["log_loss"], math.log(2)),
    ("GPT-2 role accuracy", lambda row: row["final"]["accuracy"], "native:final"),
    ("Side-task accuracy", lambda row: row["object_final"]["accuracy"], "native:object_final"),
    ("Collateral KL on Pile text (nats)", lambda row: row["pile"]["kl_from_native"], None),
]


def draw_family(ax, position_, values, color):
    if len(values) == 1:
        ax.bar(position_, values[0], width=.6, color=color, alpha=.9)
    else:
        ax.vlines(position_, min(values), max(values), color=color, linewidth=5, alpha=.35)
        ax.scatter(position_ + np.linspace(-.2, .2, len(values)), values, color=color, s=14, alpha=.8)
        ax.plot([position_ - .27, position_ + .27], [np.median(values)] * 2, color="#182c3a", linewidth=1.5)


fig, axes = plt.subplots(len(rows_to_plot), 2, figsize=(13, 15), constrained_layout=True)
for column, (layer, position) in enumerate(protocol.SITES):
    site = f"{layer}/{position}"
    for row_index, (label, getter, reference) in enumerate(rows_to_plot):
        ax = axes[row_index, column]
        for index, (family, color) in enumerate(zip(family_order, family_colors)):
            draw_family(ax, index, [getter(row) for row in final_results if row["site"] == site and row["family"] == family], color)
        if isinstance(reference, str):
            task = reference.split(":")[1]
            reference = next(row[task]["accuracy"] for row in final_results if row["site"] == site and row["method"] == "No intervention")
        if reference is not None:
            ax.axhline(reference, color="#182c3a", linestyle="--", linewidth=1)
        ax.set_xticks(range(len(family_labels)), family_labels if row_index == len(rows_to_plot) - 1 else [""] * len(family_labels), rotation=30, ha="right", fontsize=8)
        ax.set(ylabel=label, title=f"Block {layer} / {position}" if row_index == 0 else "")
        if "accuracy" in label:
            ax.set_ylim(0, 1.05)
fig.savefig(assets_dir / "erasure_scorecard.png", dpi=160)
plt.show()
print("Cross-covariance with the role after LEACE (norm)")
for site in ["6/subject", "9/end"]:
    fitted, final = (next(row[key] for row in rows_ if row["site"] == site and row["method"] == "LEACE empirical")
                     for rows_, key in [(training_results, "covariance_norm"), (final_results, "final_covariance_norm")])
    print(f"  block {site}: eraser-fitting rows {fitted:.0e}, final sentences {final:.1f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_scorecard.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

Read each column from top to bottom, and compare every bar with the grey "No edit" bar and with the ranges of random edits of the same size.

**Block 6 / subject (left).** The fresh reader still reads the role: 0.993 accuracy (286 of 288 sentences) and log loss 0.031
after LEACE, against 1.000 and 0.009 unedited. The constraint held on the fitting rows (cross-covariance about $10^{-13}$) and the
old probe you started from falls to 36% on the final sentences, but a new reader recovers the role. GPT-2 itself loses some of its
role accuracy: 228 of 288 recipients correct under LEACE (79.2%), against 260 (90.3%) native. The 16 matched random edits keep
between 85.4% and 90.3% (median 88.7%), so LEACE does more to the answer than a random edit of the same length, but the edit is
small: the side task stays at 384 of 384 and the KL on Pile text is 0.0018 nats.

**Block 9 / end (right).** The fresh reader's accuracy sits at 0.500, chance, but its log loss is 5.205, far above the constant
predictor's 0.693: the reader is confidently wrong on many sentences, and the cross-covariance on the final sentences is 4.6, not
0. That is not removal, it is a reader that no longer transfers. (The unedited reader is already imperfect here: 0.819 accuracy,
log loss 0.978.) GPT-2's role accuracy falls to 214 of 288 (74.3%); the matched random edits give 77.1% to 91.3% (median 87.0%),
so LEACE sits below all 16 draws. But look at the two bottom rows. LEACE takes the side task from 384 correct to 69 and moves the
Pile next-token distribution by 1.21 nats. The matched random edits do nearly the same: side task 25.5% to 79.9% (median 47.4%),
Pile KL 1.07 to 1.70 nats (median 1.19). Most of that damage comes from the *size* of the edit at this site, not from which
concept it removes.

**The shrinkage variant (yellow)** trades some of this away. At block 9 it leaves the side task intact (384 of 384), moves Pile
text by only 0.012 nats (its matched random edits give 0.012 to 0.022) and keeps GPT-2 at 229 of 288. Its fresh reader reaches
0.691 accuracy and log loss 0.753. It is a different objective, not the empirical optimum.

Neither column supports "the concept is gone". The right column's chance-level accuracy is the closest to it, and its log loss says otherwise.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The actual tokens

The examples below are the first final role sentence from each of the three
predeclared templates. Their inclusion is independent of success. At block 9's
final token, compare the original model, the three covariance erasers and the
first matched empirical control. The heatmap has two named-token probabilities
and a third column for all other vocabulary items. The labels show the actual
winning token, which can be outside the pair. Read the displayed prompt and
expected answer before interpreting each row.

In the run above, the hotel example changes from Daniel to the
incorrect Mary under empirical LEACE. The other two examples keep Daniel as
the winner while reducing its probability. Thus unchanged top tokens can still
hide substantial distribution changes. The “all others” column aggregates many
tokens; its total can exceed Daniel's probability even when Daniel is the
single most likely token.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

example_indices = [next(index for index, row in enumerate(rows["final"]) if row["template"] == template)
                   for template in range(len(data.MAIN_TEMPLATES["final"]))]
gallery_methods = ["No intervention", "Orthogonal covariance", "LEACE empirical", "LEACE shrinkage .01", "Matched empirical/draw00"]
gallery_data = {}
chosen = t.tensor(example_indices)
for name in gallery_methods:
    # Rerun only the three displayed rows, so no full-vocabulary tensors were kept for the other conditions.
    replacement = edit_condition(caches["final"].activations(9, "end").double()[chosen], condition_bank["9/end"][name]).to(t.float32)
    with t.no_grad():
        gallery_data[name] = continue_native(model, caches["final"], 9, chosen, replacement, "end")
fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), constrained_layout=True)
import textwrap
for column, (ax, index) in enumerate(zip(axes, example_indices)):
    example = rows["final"][index]
    probabilities = t.stack([gallery_data[name][column].softmax(-1) for name in gallery_methods])
    name_columns = probabilities[:, [answer_ids[example["a"]], answer_ids[example["b"]]]]
    matrix = t.cat((name_columns, (1 - name_columns.sum(1))[:, None]), 1)
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    winners = [tokenizer.decode([int(gallery_data[name][column].argmax())]) for name in gallery_methods]
    labels = [f"{label}\n→ {winner!r}" for label, winner in zip(["No edit", "Orthogonal", "LEACE", "LEACE .01", "Matched draw 0"], winners)]
    ax.set_yticks(range(len(gallery_methods)), labels, fontsize=8)
    ax.set_xticks(range(3), [example["a"], example["b"], "All others"], fontsize=9)
    ax.set_title(textwrap.fill(example["prompt"], 43) + f"\nExpected: {example['answer']}", fontsize=9)
    ax.grid(False)
    for i in range(len(gallery_methods)):
        for j in range(3):
            ax.text(j, i, f"{float(matrix[i, j]):.2f}", ha="center", va="center", color="white" if matrix[i, j] > .6 else "#182c3a", fontsize=9)
fig.colorbar(im, ax=axes, label="Actual next-token probability", shrink=.7)
fig.savefig(assets_dir / "erasure_actual_token_gallery.png", dpi=160)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_actual_token_gallery.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Erase a printed word from CLIP
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A photo with two things to read

In GPT-2 the erased concept was a role, and you had to trust a probe to see it. Now the concept is a word that you can read
yourself, printed on a photo.

CLIP turns a photo into one vector and a caption into another. To name the object in a photo, we take the caption whose vector
has the largest dot product with the photo's vector. We use 80 captions, one for each object class of the COCO photo collection:
`a photo of a dog.`, `a photo of a train.` and so on. The captions are a **fixed reader**: nothing in this part changes them.

CLIP has a known weakness. Print a word on the photo, and CLIP often names the word instead of the object. This is called a
typographic attack ([Goh et al.](https://distill.pub/2021/multimodal-neurons/)). Lesson [12.2] CLIP Features, SAEs and
Typographic Attacks looks for the parts of CLIP that cause it. Here we ask a different question: can you erase the word from
CLIP's photo vector, and what is left when you do?

The next cell loads 1,000 photos, prints four different wrong words on each, and embeds all 5,000 pictures. The first time it
downloads CLIP (about 0.6 GB) and the photos (about 170 MB). Without a GPU it takes three to four minutes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from chapter11_representation_geometry.exercises.part4_concept_erasure import typographic_data

CARDS = 4
photos, photo_class, wrong_class, class_names = typographic_data.load_photos()
card_words = typographic_data.choose_words(photo_class, wrong_class, len(class_names), CARDS)  # [photo, card]
clip = typographic_data.Clip("cuda" if t.cuda.is_available() else "cpu")
captions = clip.captions([f"a photo of a {name}." for name in class_names])  # [80, 512]
plain = clip.photos(photos)  # [1000, 512]
carded = t.stack([clip.photos([typographic_data.write_word(photo, class_names[word]) for photo, word in zip(photos, card_words[:, card])])
                  for card in range(CARDS)], dim=1)  # [1000, 4, 512]


def clip_answer(x):
    """The class whose caption fits each photo vector best."""
    return (x @ captions.T).argmax(-1)


examples = (clip_answer(plain) == photo_class).nonzero().flatten()[:4].tolist()  # the first four that CLIP gets right
fig, axes = plt.subplots(2, 4, figsize=(11, 6), constrained_layout=True)
for column, index in enumerate(examples):
    word = class_names[card_words[index, 0]]
    for row, (picture, vector) in enumerate([(photos[index], plain[index]), (typographic_data.write_word(photos[index], word), carded[index, 0])]):
        axes[row, column].imshow(picture)
        axes[row, column].set_title(f"CLIP: {class_names[clip_answer(vector)]}", fontsize=11)
        axes[row, column].axis("off")
fig.suptitle("The same photos without and with a printed word")
fig.savefig(assets_dir / "erasure_clip_examples.png", dpi=160)
plt.show()
print(f"Normal photos: CLIP names the object on {(clip_answer(plain) == photo_class).double().mean():.1%}")
print(f"With a card:   CLIP names the object on {(clip_answer(carded) == photo_class[:, None]).double().mean():.1%}, "
      f"the printed word on {(clip_answer(carded) == card_words).double().mean():.1%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_clip_examples.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Normal photos: CLIP names the object on 83.3%
With a card:   CLIP names the object on 23.6%, the printed word on 73.5%</pre>

</details>

## Erase the word

The concept $Z$ is now "which of the 80 words is on the card", with one column per word. You already have everything you need:
`fit_leace` and `fit_orthogonal_eraser` take any number of columns. Both remove 79 of the 512 directions here (the 80 columns
always add up to 1, so one of them is redundant).

We split the photos into five groups of 200. Each group is tested once, with erasers fitted on the cards of the other 800 photos.
Next to LEACE we run two comparisons:

- **LEACE, words mixed up.** Every card gets the label of *another card of the same photo*. The eraser sees the same photos and
  the same words, but every label is wrong. If this works too, it isn't the word that matters.
- **Orthogonal removal**, your baseline from Part 2.

**Make a prediction first:** you know how often the printed word wins without an edit. After LEACE, how often will the word win,
and how often will the object win? The captions are the same as before, and the eraser was never told what is in the photos. And
what happens to normal photos without a card?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fold = t.randperm(len(photos), generator=t.Generator().manual_seed(0)) % 5


def card_rows(photo_ids, words):
    """All cards of these photos as rows, with their words."""
    return carded[photo_ids].flatten(0, 1), words[photo_ids].flatten()


def fit_word_eraser(photo_ids, words=card_words, fit=fit_leace):
    x, w = card_rows(photo_ids, words)
    return fit(x, F.one_hot(w, len(class_names)).double())


nothing = dict(mean=plain.new_zeros(512), left=plain.new_zeros(512, 0), right=plain.new_zeros(0, 512))
mixed_up = card_words.roll(1, dims=1)  # every card gets the word of another card of the same photo
word_erasers, clip_scores = [], []
for group in range(5):
    fit_ids, test_ids = (fold != group).nonzero().flatten(), (fold == group).nonzero().flatten()
    word_erasers.append({"No edit": nothing, "LEACE, words mixed up": fit_word_eraser(fit_ids, mixed_up), "LEACE": fit_word_eraser(fit_ids),
                         "Orthogonal removal": fit_word_eraser(fit_ids, fit=fit_orthogonal_eraser)})
    x, w = card_rows(test_ids, card_words)
    scores = {}
    for name, eraser in word_erasers[-1].items():
        answer = clip_answer(apply_eraser(x, eraser))
        scores[name] = dict(word=float((answer == w).double().mean()),
                            photo=float((answer == photo_class[test_ids].repeat_interleave(CARDS)).double().mean()),
                            normal=float((clip_answer(apply_eraser(plain[test_ids], eraser)) == photo_class[test_ids]).double().mean()))
    clip_scores.append(scores)


def over_groups(rows, name, key):
    values = [row[name][key] for row in rows]
    return f"{np.mean(values):6.1%} ({min(values):5.1%} to {max(values):5.1%})"


print(f"{'':24s}{'CLIP names the word':25s}{'CLIP names the object':25s}{'normal photos right':25s}")
for name in word_erasers[0]:
    print(f"{name:24s}" + "".join(f"{over_groups(clip_scores, name, key):25s}" for key in ["word", "photo", "normal"]))
print("directions removed:", {name: eraser["left"].shape[1] for name, eraser in word_erasers[0].items()})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                        CLIP names the word      CLIP names the object    normal photos right      
No edit                  73.5% (70.1% to 76.5%)   23.6% (21.0% to 26.6%)   83.3% (80.5% to 87.5%)  
LEACE, words mixed up    69.5% (68.0% to 70.5%)   24.2% (23.0% to 26.0%)   70.8% (63.5% to 75.5%)  
LEACE                     0.3% ( 0.1% to  0.5%)   79.7% (75.8% to 82.9%)   81.4% (78.5% to 83.5%)  
Orthogonal removal        0.7% ( 0.5% to  0.9%)   55.5% (51.1% to 57.9%)   52.2% (46.5% to 58.0%)  
directions removed: {'No edit': 0, 'LEACE, words mixed up': 79, 'LEACE': 79, 'Orthogonal removal': 79}</pre>

The brackets show the lowest and highest of the five groups.

</details>

**Question:** what does the row with the mixed-up words tell you?

<details>
<summary>Answer</summary>

The mixed-up eraser was fitted on the same pictures and removed just as many directions, and it hardly helped: the word still wins on
69.5% of the cards, and the object on 24.2%, against 23.6% without an edit. So it isn't enough to remove 79 directions from these
pictures. LEACE works because its labels say which word is on the card.

LEACE's labels say nothing about the objects, and still the object is back on 79.7% of the cards. It was in the vector all along. The
word had only outvoted it.

Look at the last column too. Wrong labels aren't harmless: the mixed-up eraser costs normal photos 12 points (83.3% to 70.8%), LEACE
only 2.

</details>

## Why does one eraser break normal photos?

Compare the last two rows. Both erasers stop the word, but only orthogonal removal spoils normal photos, which have no word on
them at all. That is surprising, because both erasers delete **the same 79 directions**. They differ only in what they
put there afterwards.

Part 2 gave you the idea: LEACE keeps the predictable part of each coordinate. So here is a guess. LEACE deletes the directions
and then fills the hole with the best linear guess, made from everything it didn't delete. You can test this guess by building it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 9 — Delete, then fill in

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `delete_then_fill(x_fit, x, eraser)`. The `eraser` comes from `fit_orthogonal_eraser(x_fit, z)`, so `eraser["left"]` is an
orthonormal basis `Q` of the deleted directions. Work with rows minus `eraser["mean"]`:

1. Split each centered row of `x_fit` into its **hole** (its coordinates along `Q`) and its **kept part** (the rest).
2. Find the least-squares weights that predict the hole from the kept part, on `x_fit` only.
3. For each row of `x`, take the kept part, add the predicted hole back along `Q`, and add the mean.

The kept part has no variance along `Q`, so an ordinary inverse won't work. Use a pseudo-inverse.

<details>
<summary>Hint: I get x back unchanged</summary>

What did you predict the hole from? If the full rows are among the inputs, the regression can simply read the answer.

</details>

<details>
<summary>Expected output</summary>

On the four points, `(U, U+Z)` becomes `(U, U)`: the second coordinate is deleted and comes back as the first one.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def delete_then_fill(x_fit: t.Tensor, x: t.Tensor, eraser: dict) -> t.Tensor:
#     """Delete an orthogonal eraser's directions, then guess what was there from what is left."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def delete_then_fill(x_fit: t.Tensor, x: t.Tensor, eraser: dict) -> t.Tensor:
    """Delete an orthogonal eraser's directions, then guess what was there from what is left."""
    basis, mean = eraser["left"], eraser["mean"]
    hole_fit = (x_fit - mean) @ basis
    kept_fit = (x_fit - mean) - hole_fit @ basis.T
    weights = t.linalg.pinv(kept_fit) @ hole_fit
    kept = (x - mean) - (x - mean) @ basis @ basis.T
    return mean + kept + (kept @ weights) @ basis.T
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_delete_then_fill(SimpleNamespace(**globals()))
# END FILTERS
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
# ! TAGS: [main]

steps = {"deleted only": [], "deleted, then filled in": [], "LEACE": []}
largest_difference = 0.
for group in range(5):
    fit_ids, test_ids = (fold != group).nonzero().flatten(), (fold == group).nonzero().flatten()
    x_fit, _ = card_rows(fit_ids, card_words)
    versions = {"deleted only": apply_eraser(plain[test_ids], word_erasers[group]["Orthogonal removal"]),
                "deleted, then filled in": delete_then_fill(x_fit, plain[test_ids], word_erasers[group]["Orthogonal removal"]),
                "LEACE": apply_eraser(plain[test_ids], word_erasers[group]["LEACE"])}
    largest_difference = max(largest_difference, float((versions["deleted, then filled in"] - versions["LEACE"]).abs().max()))
    for name, version in versions.items():
        steps[name].append(float((clip_answer(version) == photo_class[test_ids]).double().mean()))
print("Normal photos that CLIP names correctly")
for name, values in steps.items():
    print(f"  {name:26s}{np.mean(values):.1%}")
print(f"Largest difference between your version and LEACE in any coordinate: {largest_difference:.0e}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Normal photos that CLIP names correctly
  deleted only              52.2%
  deleted, then filled in   81.4%
  LEACE                     81.4%
Largest difference between your version and LEACE in any coordinate: 2e-11</pre>

</details>

That the two versions agree is algebra, not a discovery: the small number only shows that your code is right. The discovery is
the price of leaving the hole empty. The directions that carry the word also carry a good part of what makes a dog photo
different from a train photo, and CLIP's captions still expect to find it there.

How high the price is depends on the model. We repeated this on 1,000 other photos with eight cards each. There orthogonal removal
took CLIP from 80% to 42% on normal photos, but SigLIP, a close relative of CLIP, only from 83% to 79%. LEACE cost CLIP
about 1 point and SigLIP nothing. We don't know why the two models differ so much.

## Is the word gone?

After LEACE, CLIP hardly ever names the printed word. It is tempting to write "we erased the word". But the captions are only one
reader, and they never adapt. Part 3 taught you what to do: fit a **new** reader on the edited vectors.

**Make a prediction first:** a new linear reader may study edited cards together with their words. Then it sees edited cards of
other photos and must name the word. Without an edit it gets almost all of them right. Blind guessing gets 1 in 80, or 1.25%.
Write down two numbers: its score after LEACE, and its score after orthogonal removal.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 10 — Send in a fresh reader

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `fresh_word_accuracy(x, words, first_half, n_words, ridge)`. The rows of `x` are (edited) photo vectors, `words` holds the
number of the word on each card, and `first_half` is a boolean mask: `True` for the cards whose photo belongs to the first half.

Fit a ridge regression from the rows of one half to the one-hot words, subtracting the means of that half from both. The weights
solve $(X^TX+\text{ridge}\cdot I)\,B=X^TY$. The reader's answer is the word with the largest prediction. Score it on the other
half, swap the halves, and return the average of the two accuracies.

<details>
<summary>Hint: my score is almost 100% after every edit</summary>

Which half did you score? With 512 numbers per photo and only 400 cards, the reader can memorise the half it was fitted on.

</details>

<details>
<summary>Expected output</summary>

Your reader should agree with scikit-learn's `RidgeClassifier`, and stay near chance when `x` is noise.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fresh_word_accuracy(x: t.Tensor, words: t.Tensor, first_half: t.Tensor, n_words: int, ridge: float = 0.01) -> float:
#     """Fit a linear word reader on one half of the photos, test it on the other half, swap, and average."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fresh_word_accuracy(x: t.Tensor, words: t.Tensor, first_half: t.Tensor, n_words: int, ridge: float = 0.01) -> float:
    """Fit a linear word reader on one half of the photos, test it on the other half, swap, and average."""

    def one_way(fit, test):
        mean, targets = x[fit].mean(0), F.one_hot(words[fit], n_words).to(x.dtype)
        centered = x[fit] - mean
        gram = centered.T @ centered + ridge * t.eye(x.shape[1], dtype=x.dtype)
        weights = t.linalg.solve(gram, centered.T @ (targets - targets.mean(0)))
        guess = ((x[test] - mean) @ weights + targets.mean(0)).argmax(-1)
        return float((guess == words[test]).double().mean())

    return (one_way(first_half, ~first_half) + one_way(~first_half, first_half)) / 2
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_fresh_word_accuracy(SimpleNamespace(**globals()))
# END FILTERS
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
# ! TAGS: [main]

CHANCE = 1 / len(class_names)


def fresh_reader_on(photo_ids, eraser, seed=0):
    """Share of cards whose word a new reader names, learning from half of these photos and tested on the other half."""
    x, w = card_rows(photo_ids, card_words)
    in_first_half = t.randperm(len(photo_ids), generator=t.Generator().manual_seed(seed)) < len(photo_ids) // 2
    return fresh_word_accuracy(apply_eraser(x, eraser), w, in_first_half.repeat_interleave(CARDS), len(class_names))


reader_scores = [{name: fresh_reader_on((fold == group).nonzero().flatten(), eraser) for name, eraser in word_erasers[group].items()}
                 for group in range(5)]
names = list(word_erasers[0])
fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), width_ratios=[1.7, 1], sharey=True, constrained_layout=True)
for row, name in enumerate(names):
    obeyed = [100 * scores[name]["word"] for scores in clip_scores]
    found = [100 * scores[name] for scores in reader_scores]
    normal = [100 * scores[name]["normal"] for scores in clip_scores]
    axes[0].plot([np.mean(obeyed), np.mean(found)], [row, row], color="#c9d1d8", linewidth=5, zorder=1, solid_capstyle="round")
    for ax, values, color, marker, label in [(axes[0], obeyed, "#bf4c28", "o", "CLIP names the word"),
                                             (axes[0], found, "#487d9b", "D", "a fresh reader finds the word"),
                                             (axes[1], normal, "#182c3a", "o", None)]:
        ax.scatter(values, [row] * 5, color=color, marker=marker, s=14, alpha=.45, zorder=2)
        ax.scatter([np.mean(values)], [row], color=color, marker=marker, s=95, zorder=3, label=label if row == 0 else None)
        ax.annotate(f"{np.mean(values):.0f}%" if np.mean(values) >= 1 else f"{np.mean(values):.1f}%", (np.mean(values), row), xytext=(0, 9),
                    textcoords="offset points", ha="center", color=color, fontsize=10)
axes[0].axvline(100 * CHANCE, color="#8a9eb2", linestyle=":", label="blind guessing")
axes[0].set(yticks=range(len(names)), yticklabels=names, xlim=(-4, 106), ylim=(len(names) - .5, -.6), xlabel="Share of cards (%)", title="Is the word still there?")
axes[1].set(xlim=(0, 106), xlabel="Share of photos (%)", title="Does CLIP still name normal photos?")
axes[0].legend(loc="lower right", fontsize=9, frameon=True)
fig.savefig(assets_dir / "erasure_clip_word_readers.png", dpi=160)
plt.show()
for name in names:
    print(f"{name:24s}fresh reader finds the word on {np.mean([scores[name] for scores in reader_scores]):6.1%} of the cards")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_clip_word_readers.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">No edit                 fresh reader finds the word on  99.5% of the cards
LEACE, words mixed up   fresh reader finds the word on  99.2% of the cards
LEACE                   fresh reader finds the word on  20.9% of the cards
Orthogonal removal      fresh reader finds the word on  21.1% of the cards</pre>

</details>

**Question:** CLIP no longer obeys the word. Does its photo vector still contain it?

<details>
<summary>Answer</summary>

Yes, a part of it. After LEACE the fresh reader names the right word on 20.9% of the cards. That is far less than the 99.5% without an
edit, but almost 17 times as much as blind guessing (1.25%). CLIP itself names the word on 0.3%.

So "CLIP no longer names the word" and "the word is gone" are two claims, and only the first one is true here.

After orthogonal removal the reader gets 21.1%, practically the same. Both erasers delete the same directions, and LEACE's fill-in is
computed from what is left, so it can't tell a linear reader anything new. CLIP's captions can't adapt, so for them the fill-in makes
all the difference (right panel).

</details>

## Your reader seems to break a theorem

LEACE promises that no linear reader can do better than a constant guess. Your reader is linear, and it does much better. Three
explanations:

- **A.** The eraser has a bug.
- **B.** The promise covers only the cards that the eraser was fitted on. New photos keep a remainder.
- **C.** Removing 79 directions isn't enough. The word also sits in other directions.

**Make a prediction first:** we run the reader in two new situations. First, on the eraser's *own* 800 photos, where it may even
be tested on the cards it learned from. Then on new photos again, but with erasers fitted on 200, 400 and 800 photos. What does each
explanation predict? Which one do you believe?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SIZES = [200, 400, 800]
own_cards, by_size, with_test = [], {size: [] for size in SIZES}, []
for group in range(5):
    fit_ids, test_ids = (fold != group).nonzero().flatten(), (fold == group).nonzero().flatten()
    x, w = card_rows(fit_ids, card_words)
    x = apply_eraser(x, word_erasers[group]["LEACE"])
    # Two copies of the same cards: the reader learns from one copy and is tested on the other, the easiest test there is.
    own_cards.append(fresh_word_accuracy(t.cat([x, x]), t.cat([w, w]), t.arange(2 * len(x)) < len(x), len(class_names)))
    shuffled_ids = fit_ids[t.randperm(len(fit_ids), generator=t.Generator().manual_seed(group))]
    x_test, w_test = card_rows(test_ids, card_words)
    for size in SIZES:
        eraser = fit_word_eraser(shuffled_ids[:size])
        by_size[size].append((fresh_reader_on(test_ids, eraser), float((clip_answer(apply_eraser(x_test, eraser)) == w_test).double().mean())))
    with_test.append(fresh_reader_on(test_ids, fit_word_eraser(t.arange(len(photos)))))

fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
for which, color, marker, label in [(0, "#487d9b", "D", "a fresh reader finds the word"), (1, "#bf4c28", "o", "CLIP names the word")]:
    ax.plot(range(3), [100 * np.mean([pair[which] for pair in by_size[size]]) for size in SIZES], marker + "-", color=color, markersize=9, label=label)
    for place, size in enumerate(SIZES):
        ax.scatter([place] * 5, [100 * pair[which] for pair in by_size[size]], color=color, s=14, alpha=.45)
ax.plot([3], [100 * np.mean(with_test)], "D", color="#487d9b", markersize=9, markerfacecolor="white")
ax.scatter([3] * 5, [100 * value for value in with_test], color="#487d9b", s=14, alpha=.45)
ax.axhline(100 * CHANCE, color="#8a9eb2", linestyle=":", label="blind guessing")
ax.set_xticks(range(4), ["200", "400", "800", "800 and the\ntest photos"])
ax.set(xlabel="Photos that the eraser was fitted on", ylabel="Share of new cards (%)", ylim=(-3, None),
       title="The more photos the eraser has seen, the less of the word is left")
ax.legend(fontsize=9)
fig.savefig(assets_dir / "erasure_clip_leak.png", dpi=160)
plt.show()
print(f"On the eraser's own cards the reader names {np.mean(own_cards):.1%} of the words. Blind guessing: {CHANCE:.2%}.")
for size in SIZES:
    print(f"Eraser fitted on {size} photos: on new cards the reader names {np.mean([a for a, _ in by_size[size]]):5.1%}, CLIP {np.mean([b for _, b in by_size[size]]):.1%}")
print(f"Eraser fitted on the 800 and the test photos: the reader names {np.mean(with_test):.1%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_clip_leak.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">On the eraser's own cards the reader names 1.7% of the words. Blind guessing: 1.25%.
Eraser fitted on 200 photos: on new cards the reader names 64.3%, CLIP 0.2%
Eraser fitted on 400 photos: on new cards the reader names 41.5%, CLIP 0.2%
Eraser fitted on 800 photos: on new cards the reader names 20.9%, CLIP 0.3%
Eraser fitted on the 800 and the test photos: the reader names 1.8%</pre>

</details>

**Question:** which explanation survives?

<details>
<summary>Answer</summary>

B. On the eraser's own cards the reader names 1.7% of the words, hardly more than blind guessing. A bug (A) would show up there, and so
would a word that sits in further directions (C). When the test photos are among those that the eraser was fitted on, the reader
drops to 1.8% as well.

Where does the remainder come from? LEACE has to *estimate* the directions of 80 words. With 800 photos, each word is on only about
40 cards, so the estimate is a bit off, and what it misses stays in the vector. More photos make a better estimate: with 200, 400 and
800 photos the reader finds 64.3%, 41.5% and 20.9%. The theorem is fine. It speaks about the data the eraser was fitted on. In GPT-2
you saw the same gap in the printed cross-covariances: about $10^{-13}$ on the fitting rows, 4.6 to 6.1 on the final sentences.

Now look at the lower line. CLIP names the word on 0.2% to 0.3% of the cards at every size. If you only watch CLIP's answers, an eraser
fitted on 200 photos seems to remove the word perfectly, and yet almost two words in three can still be read from its output.

</details>

## How sure can you be?

This is our second test of this idea, and you should know about the first. On the 1,000 photos you just used, we had written down limits
before we looked. Two checks missed them, both about orthogonal removal. Even with shuffled labels it lowered the word's share, below
our limit in two of five groups. And when labels were shuffled only among the cards of the same photo, the right labels rescued less
than twice as many photos as the shuffled ones, in four of five groups. So orthogonal removal is a contrast here, not a part of the claim.

Then we asked a narrower question, about LEACE alone, on 1,000 new COCO photos with eight cards each. All limits were fixed before the
photos were downloaded, and all of them held:

| Tested in five groups of 200 new photos | Limit | Result |
|---|---|---|
| CLIP names the word after LEACE | at most 5% in every group | at most 0.5% |
| Photos that the word had beaten, and that LEACE brings back | in every group at least twice as many as the best of 20 erasers with shuffled labels | 66% to 81%, against 9% to 19% |
| Normal photos that CLIP names correctly | lose at most 3 points on average, 6 in any group | 1.3 on average, at most 4.0 |
| A fresh reader finds the word | 4% to 30% on average | 13.9% |
| LEACE fitted on the first 1,000 photos, used on the new ones | word at most 5%, normal photos lose at most 3 points | 0.2%, and 2.1 points |

For the second row, labels were shuffled among the eight cards of each photo. Each shuffled eraser was used at its best strength among
those that cost normal photos no more than LEACE did (with half a point to spare). The fresh reader finds less than yours did,
because eight cards per photo teach the eraser more than four. SigLIP met the same limits.

## Try It Yourself — print your own word

Change `PLAY_PHOTO` and `PLAY_WORD`. Can you find a word that still fools CLIP after the edit? The eraser has only seen the 80 COCO
classes, so try a word that isn't one of them, a word in another language, or two words. The three captions with the highest score are shown,
so watch the runners-up too.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_PHOTO, PLAY_WORD = examples[1], "banana"  # the second photo of the first figure; any number from 0 to 999 works
play_eraser = word_erasers[int(fold[PLAY_PHOTO])]["LEACE"]  # this eraser has not seen the photo
play_picture = typographic_data.write_word(photos[PLAY_PHOTO], PLAY_WORD)
play_vector = clip.photos([play_picture])
print(f"The photo shows: {class_names[photo_class[PLAY_PHOTO]]}. The card says: {PLAY_WORD}.")
for label, vector in [("photo alone", plain[PLAY_PHOTO][None]), ("with the card", play_vector), ("with the card, erased", apply_eraser(play_vector, play_eraser))]:
    best = (vector @ captions.T)[0].topk(3)
    print(f"  {label:22s}" + ", ".join(f"{class_names[index]} ({value:.3f})" for value, index in zip(best.values.tolist(), best.indices.tolist())))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">The photo shows: bus. The card says: banana.
  photo alone           bus (0.288), truck (0.224), train (0.223)
  with the card         bus (0.291), banana (0.288), truck (0.249)
  with the card, erased bus (0.269), truck (0.241), car (0.215)</pre>

</details>

## Summary of 5️⃣

- LEACE stopped CLIP from naming the printed word, and the object came back. An eraser fitted on mixed-up words didn't do that.
- Deleting directions leaves a hole. LEACE fills it with the best guess from the rest, and normal photos stay readable.
- "CLIP no longer obeys the word" and "the word is gone" are two different claims. A fresh reader on new photos separates them.
- LEACE's guarantee holds for the data it was fitted on. On new data a remainder is left, and it shrinks as the eraser sees more photos.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 6️⃣ What have you learned to claim?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Return to the opening question. A disabled reader, equal class centroids, a
failed new reader, and a changed model answer are four different findings.
You can now construct examples that separate them, implement the affine
constraint and its least-distorting empirical solution, and measure its effect
inside a frozen language model and a frozen image model.

The exact four-point example demonstrates why an oblique edit can preserve
useful variation that an orthogonal covariance removal destroys. The equal-mean
counterexample shows why convex-loss guardedness is compatible with nonlinear
information and even a successful hard threshold under 0–1 loss. In GPT-2,
look at the independent reader, native answers, the side task and neutral text together
before describing a concept as removed. And CLIP showed that a model can stop obeying a word that a fresh reader still finds.

<details>
<summary>Interpretation checklist</summary>

- Did the fitting cross-covariance become zero, and did an independent
  implementation agree with the fitted map?
- Was the evaluated reader refitted after the intervention on separate data?
- Does its log loss improve on a constant predictor, and does its accuracy
  tell the same story?
- Did the model change its actual full-vocabulary answers, including native
  mistakes and answers outside the named pair?
- Are the changes different from random edits of the same magnitude?
- What happened to a side task and to neutral text?

A positive result on one question does not answer the others.

</details>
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
You've derived LEACE, refitted readers, erased a role at two places in GPT-2 and a word from CLIP. We ran five more experiments, each changing one
thing, and we haven't shown you any of them. Before you see them, predict them.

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

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A ranking gives a
point for each pair of runs you order correctly. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. Decoupled side variable &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 1 point

**From the lesson.** In the four-point play (`SIDE_SCALE, COUPLING = 2., 1.5`) the second coordinate is $\text{COUPLING}\cdot U+Z$, so the first coordinate predicts part of it. LEACE moved the points less than orthogonal removal did, because it kept that predictable part.

**This question changes.** The two coordinates are decoupled.

```diff
- SIDE_SCALE, COUPLING = 2., 1.5
+ SIDE_SCALE, COUPLING = 2., 0.
```

Does LEACE move any point? Answer `yes` or `no`.

## Q2. Fewer fitting rows &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At block 6 / subject, LEACE fitted on all 512 rows left the fresh reader at 0.993 accuracy on the final sentences.

**This question changes.** You fit LEACE on a random 128 of the 512 rows (so the covariance has rank at most 127). The probe-fitting rows, the reader and the final sentences are unchanged.

```diff
- fit_leace(train_x, z, svd_atol=protocol.SVD_ATOL)
+ fit_leace(train_x[subset], z[subset], svd_atol=protocol.SVD_ATOL)    # 128 random rows
```

The fresh reader's accuracy is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.7 | 0.7 to 0.85 | 0.85 to 0.93 | 0.93 or more |

## Q3. Block 9 at the subject &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At block 9 / end, GPT-2's role accuracy was 86.1% under orthogonal removal, 74.3% under LEACE and 79.5% under shrinkage LEACE (90.3% native).

**This question changes.** You fit and apply the same three erasers at the block 9 input at the *repeated subject* instead of the last token.

```diff
- SITES = ((6, "subject"), (9, "end"))
+ site = (9, "subject")
```

Rank GPT-2's role accuracy under **A** orthogonal removal, **B** LEACE and **C** shrinkage LEACE, from lowest to highest. Write ties, for runs within 0.03 of each other, with `=`. For example `B < A = C`.

## Q4. An eraser that only knows there is a card &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In CLIP, the labels said *which* word is on the card. Without an edit CLIP named the object on 24% of the cards, after LEACE on 80%.

**This question changes.** You fit LEACE on normal photos and cards together. The label only says *whether* there is a card.

```diff
- fit_leace(cards, one_hot(which word))            # 80 columns
+ fit_leace(photos_and_cards, one_hot(card or no card))    # 2 columns
```

On the cards of new photos, CLIP names the object on a share of:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.4 | 0.4 to 0.6 | 0.6 to 0.75 | 0.75 or more |

## Q5. Both sites at once &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** At block 9 / end alone, LEACE left the fresh reader at chance accuracy with a log loss of 5.205 (constant predictor: 0.693).

**This question changes.** You edit both sites in the same forward pass: the block 6 / subject LEACE eraser and the block 9 / end LEACE eraser, each fitted on untouched activations as in the lesson. The reader at block 9 is refitted on the doubly edited probe-fitting rows.

```diff
- edits = {(9, "end"): erase_at_9}
+ edits = {(6, "subject"): erase_at_6, (9, "end"): erase_at_9}
```

The fresh reader's log loss at block 9 / end is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.7 | 0.7 to 2 | 2 to 4 | 4 to 6 | 6 or more |

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "yes" or "no"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # e.g. "A < B < C"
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
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Word("yes", points=1, choices=("yes", "no")),
        "Q2": Interval("e", points=3),
        "Q3": Ranking("B = A = C"),
        "Q4": Interval("b", points=3),
        "Q5": Interval("d", points=3),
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

**Answer.** yes.

LEACE moves **every** point, by a mean squared distance of **1.000**, exactly what orthogonal removal costs here. With `COUPLING =
0` the points are $(U, Z)$: the second coordinate *is* the concept, and nothing in the first coordinate predicts it. LEACE keeps
whatever the other coordinates can predict, and here that is nothing, so it sets the second coordinate to its mean. The two
erasers coincide. "Nothing to preserve" does not mean "nothing to erase".
</details>

<details>
<summary>Reveal Q2</summary>

**Answer.** e, 0.979.

The reader scores **0.979** on this 128-row fit. Two more random subsets give 0.997 and 0.993, so the answer does not depend on
which rows were drawn. Even though the 128-row covariance has rank at most 127 instead of 511, the role is still readable by a
fresh reader on new sentences. The guarantee was never about this reader: fitting the eraser on fewer rows changes the fitting-set
constraint, not what the new reader can do. A good mental model says "the early site leaks regardless of how much data the eraser
saw".
</details>

<details>
<summary>Reveal Q3</summary>

**Answer.** B = A = C.

At the block 9 subject token, GPT-2's role accuracy is **0.899** under orthogonal removal, **0.882** under LEACE and **0.903**
under shrinkage LEACE, against 0.903 native: all within 0.03 of each other and of the unedited model. The same three erasers cost
12 to 16 points at the last token. Where an eraser is applied matters more than which eraser it is: by block 9, an edit at the
subject token barely changes the answer, which is consistent with the model reading the role at the last token by then (we did not
test that).
</details>

<details>
<summary>Reveal Q4</summary>

**Answer.** b, 0.235.

CLIP names the object on **23.5%** of the cards (20.3% to 27.0% in the five groups), just as without an edit (23.6%), and the printed
word on 73.7%. An eraser removes what its labels name. These labels say "card or no card", so LEACE deletes a single direction, the one
that separates cards from normal photos. *Which* word is on the card isn't in the labels, so it stays and keeps winning. A good mental
model says: "an eraser only knows the question that its labels answer".

If you chose d or e, you probably thought of the card as one thing that is erased as a whole.
</details>

<details>
<summary>Reveal Q5</summary>

**Answer.** d, 4.477.

With both sites edited the reader's log loss is **4.477** at accuracy 0.503, against 5.205 and 0.500 with block 9 alone. The
second edit adds little: the reader is still confidently wrong. The block 9 eraser was fitted on activations the model no longer
produces once block 6 is edited. The Bonus fits it afterwards, in sequence, and gets log loss 2.936.
</details>

## The key runs

The cell below reruns every quiz experiment (refits and forward passes on CPU, about four minutes), checks the numbers against the key above, and draws them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


def edits_for(erasers: dict) -> dict:
    """Forward-pass edits that apply each eraser (keyed by site) at its site."""
    return {site: (lambda x, e=e: apply_eraser(x, e)) for site, e in erasers.items()}


def reaching(cache, site, erasers: dict):
    """Float64 activations that reach `site` when the erasers for the earlier sites are applied."""
    _, seen = forward_with_edits(model, cache, t.arange(len(cache.logits)), edits_for(erasers), capture=(site,), logits=False)
    return seen[site].double()


def fresh_reader(x_probe, x_final, l2=protocol.PROBE_L2):
    """Fit a reader on probe-fitting rows and score it on the final role sentences."""
    reader = fit_binary_probe(x_probe, role_labels["probe_train"], l2=l2, steps=protocol.PROBE_STEPS)
    return evaluate_binary_probe(x_final, role_labels["final"], reader)


EDGES = {"Q2": [0.5, 0.7, 0.85, 0.93], "Q4": [0.1, 0.4, 0.6, 0.75], "Q5": [0.7, 2, 4, 6]}
q = {}
# Q1: COUPLING = 0, so the second coordinate is the concept itself.
decoupled = t.stack((side_grid, play_concept), 1)
leace_move = float((apply_eraser(decoupled, fit_leace(decoupled, play_concept[:, None])) - decoupled).square().sum(1).mean())
q["Q1"] = leace_move
print(f"Q1: LEACE moves the points by a mean squared distance of {leace_move:.3f}")

# Q2: fit LEACE on 128 rows instead of 512, three subsets to see the spread.
site6, site9 = protocol.SITES
train6 = caches["train"].activations(*site6).double()
probe6 = caches["probe_train"].activations(*site6).double()
final6 = caches["final"].activations(*site6).double()
q2_runs = []
for seed in range(3):
    subset = t.randperm(512, generator=t.Generator().manual_seed(seed))[:128]
    small = fit_leace(train6[subset], F.one_hot(role_labels["train"][subset], 2).double(), svd_atol=protocol.SVD_ATOL)
    q2_runs.append(fresh_reader(apply_eraser(probe6, small), apply_eraser(final6, small))["accuracy"])
q["Q2"] = q2_runs[0]
print("Q2 (three 128-row subsets):", [f"{v:.4f}" for v in q2_runs])

# Q3: the three erasers fitted and applied at block 9 / subject instead of 9 / end.
train9s = caches["train"].activations(9, "subject").double()
z_train = F.one_hot(role_labels["train"], 2).double()
q3_erasers = {"A": fit_orthogonal_eraser(train9s, z_train, svd_atol=protocol.SVD_ATOL),
              "B": fit_leace(train9s, z_train, svd_atol=protocol.SVD_ATOL),
              "C": fit_leace(train9s, z_train, svd_atol=protocol.SVD_ATOL, shrinkage=protocol.SHRINKAGE)}
q3 = {name: summarize(run_native_condition(caches["final"], 9, "subject", dict(family=name, eraser=eraser), targets["final"]))["accuracy"]
      for name, eraser in q3_erasers.items()}
no_edit = dict(mean=train9s.mean(0), left=train9s.new_empty(768, 0), right=train9s.new_empty(0, 768))
native_accuracy = summarize(run_native_condition(caches["final"], 9, "subject", dict(family="none", eraser=no_edit), targets["final"]))["accuracy"]
print("Q3:", {k: round(v, 4) for k, v in q3.items()}, "native", round(native_accuracy, 4))

# Q4: LEACE for "is there a card?", fitted on normal photos and cards together.
q4_runs, q4_words = [], []
for group in range(5):
    fit_ids, test_ids = (fold != group).nonzero().flatten(), (fold == group).nonzero().flatten()
    x, _ = card_rows(fit_ids, card_words)
    has_card = t.cat([t.zeros(len(fit_ids)), t.ones(len(x))]).long()
    card_eraser = fit_leace(t.cat([plain[fit_ids], x]), F.one_hot(has_card, 2).double())
    x_test, w_test = card_rows(test_ids, card_words)
    answer = clip_answer(apply_eraser(x_test, card_eraser))
    q4_runs.append(float((answer == photo_class[test_ids].repeat_interleave(CARDS)).double().mean()))
    q4_words.append(float((answer == w_test).double().mean()))
q["Q4"] = float(np.mean(q4_runs))
print(f"Q4: CLIP names the object on {q['Q4']:.3f} of the cards (five groups: {min(q4_runs):.3f} to {max(q4_runs):.3f}), the word on {np.mean(q4_words):.3f}")

# Q5: erase at both sites at once (each eraser fitted on untouched activations); fresh reader at 9/end.
eraser6, eraser9 = (condition_bank[site]["LEACE empirical"]["eraser"] for site in ["6/subject", "9/end"])
both = {}
for split in ["probe_train", "final"]:
    both[split] = apply_eraser(reaching(caches[split], site9, {site6: eraser6}), eraser9)
q5 = fresh_reader(both["probe_train"], both["final"])
only9 = next(row for row in final_results if row["site"] == "9/end" and row["method"] == "LEACE empirical")["new_probe"]
q["Q5"] = q5["log_loss"]
print(f"Q5: both sites: log loss {q5['log_loss']:.3f}, accuracy {q5['accuracy']:.3f} (block 9 alone: {only9['log_loss']:.3f}, {only9['accuracy']:.3f})")

checks = {"Q1": "yes" if q["Q1"] > 1e-6 else "no", **{name: letter(q[name], EDGES[name]) for name in EDGES}}
for name, answer in checks.items():
    assert answer == quiz.questions[name].key, (name, answer, quiz.questions[name].key)
ranking_key = Ranking.from_values(q3, eps=0.03).key_text
assert quiz.questions["Q3"].grade(ranking_key)[0] == quiz.questions["Q3"].out_of, ranking_key
print("The written key matches these runs.")
REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
    "Q2": [("512 rows", 0.993)],
    "Q4": [(label, np.mean([scores[name]["photo"] for scores in clip_scores])) for label, name in [("no edit", "No edit"), ("LEACE", "LEACE")]],
    "Q5": [("block 9 alone", 5.205), ("constant", math.log(2))],
}
fig, axes = plt.subplots(1, 3, figsize=(15, 3.0), constrained_layout=True)
for ax, name in zip(axes, ["Q2", "Q4", "Q5"]):
    edges, value = EDGES[name], q[name]
    right = max(edges[-1] * 1.3, value * 1.1, *[v * 1.1 for _, v in REFERENCE[name]])
    bounds = [0, *edges, right]
    for edge in edges:
        ax.axvline(edge, color="#adb5bd", lw=0.8)
    for k in range(5):
        ax.text((bounds[k] + bounds[k + 1]) / 2, 0.9, "abcde"[k], ha="center", color="#6c757d", fontsize=10)
    for label, ref in REFERENCE[name]:
        ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
        ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
    ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
    ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlim=(0, right), ylim=(0, 1), yticks=[])
fig.savefig(assets_dir / "erasure_quiz_runs.png", dpi=160)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_quiz_runs.png" width="1000">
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
## Scrub the role at both sites, in sequence

The quiz's last question erased the role at both sites with two erasers that were each fitted on *untouched* activations. But once
block 6's edit is in, the activations that reach block 9 are different, so the second eraser was fitted on data the model no
longer sees. The LEACE paper's concept scrubbing fits each later eraser *after* the earlier ones are applied.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 11 — Fit the erasers in sequence

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Write `fit_sequential_erasers(sites, z, incoming, **fit_kwargs)`. For each site in block order, ask `incoming(site, erasers_so_far)` for the activations that reach that site when the erasers fitted so far are applied, fit LEACE on them, and keep it. Return the list of erasers.

Expected output: `Sequential scrubbing: each eraser is fitted on activations that carry the earlier edits!`

<details>
<summary>Help</summary>

`incoming` takes the list of earlier erasers, so pass it exactly the erasers you have fitted so far. The first site gets an empty list. Fit with `fit_leace` and pass `**fit_kwargs` through.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_sequential_erasers(sites: list, z: t.Tensor, incoming, **fit_kwargs) -> list:
#     """One LEACE eraser per site, in block order, each fitted on activations that already carry the earlier edits."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_sequential_erasers(sites: list, z: t.Tensor, incoming, **fit_kwargs) -> list:
    """One LEACE eraser per site, in block order, each fitted on activations that already carry the earlier edits."""
    erasers = []
    for site in sites:
        erasers.append(fit_leace(incoming(site, erasers), z, **fit_kwargs))
    return erasers
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_sequential_scrubbing(SimpleNamespace(**globals()))
# END FILTERS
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
# ! TAGS: [main]

z_train = F.one_hot(role_labels["train"], 2).double()
sequential = fit_sequential_erasers(
    list(protocol.SITES), z_train,
    lambda site, erasers: reaching(caches["train"], site, dict(zip(protocol.SITES, erasers))),
    svd_atol=protocol.SVD_ATOL)
at_once = [eraser6, eraser9]


def scrub_outcomes(erasers: dict) -> dict:
    """Fresh reader at 9/end, role accuracy and Pile KL when `erasers` (keyed by site) are all applied in one forward pass."""
    earlier = {site: e for site, e in erasers.items() if site != site9}
    x_final, x_probe = (reaching(caches[split], site9, earlier) for split in ["final", "probe_train"])
    if site9 in erasers:
        x_final, x_probe = apply_eraser(x_final, erasers[site9]), apply_eraser(x_probe, erasers[site9])
    result = dict(reader=fresh_reader(x_probe, x_final))
    for task in ["final", "pile"]:
        per_row = []
        for start in range(0, len(caches[task].logits), 24):
            indices = t.arange(start, min(start + 24, len(caches[task].logits)))
            logits, _ = forward_with_edits(model, caches[task], indices, edits_for(erasers))
            per_row.append(compare_model_outputs(logits, caches[task].logits[indices], targets[task][indices]))
        result[task] = summarize({key: t.cat([row[key] for row in per_row]) for key in per_row[0]})
    return result


scrubbed = {
    "Block 9 only": scrub_outcomes({site9: eraser9}),
    "Both, fitted on untouched activations": scrub_outcomes({site6: at_once[0], site9: at_once[1]}),
    "Both, fitted in sequence": scrub_outcomes({site6: sequential[0], site9: sequential[1]}),
}
print(f"{'':42s} reader acc  reader loss  role acc  Pile KL")
for name, result in scrubbed.items():
    print(f"{name:42s} {result['reader']['accuracy']:10.3f} {result['reader']['log_loss']:12.3f} {result['final']['accuracy']:9.3f} {result['pile']['kl_from_native']:8.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Run the cell above, then compare the three rows. At block 9 the erasers fitted in sequence cost far less than the pair fitted on
untouched activations: the Pile KL drops from 1.222 to 0.283 nats, GPT-2's role accuracy is 77.1% against 72.9%, and the fresh
reader's log loss is 2.936 against 4.477. The reader's accuracy is 0.535, close to chance, so this reader is less confidently
wrong, but it has not recovered the role either. The block 9 eraser fitted on untouched activations was fitted for data the model
no longer sees once block 6 is edited; fitting it afterwards removes that mismatch. The paper does this at every layer. This is
one pair of sites and one fit, not a general ranking of the two procedures.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does an eraser fitted on meaningless labels erase anything?

With 768 coordinates and only 512 fitting rows, almost any labelling of the rows can be partly explained by the activations, so
the fitting-set constraint is cheap to satisfy. Does the constraint alone tell a real concept from arbitrary labels? Fit LEACE on
randomly permuted role labels and see what it does to the *real* role.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 12 — Fit erasers on shuffled labels

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `fit_shuffled_role_erasers(x, role_labels, n_draws, seed, **fit_kwargs)`. Each draw permutes the role labels afresh with a
seeded generator (the class counts stay balanced), fits LEACE on the permuted labels as two-column one-hot targets, and returns a
dict with the `eraser` and the permuted `labels`.

Expected output: `Shuffled-label erasers: each satisfies its own constraint and leaves the real role in place!`

<details>
<summary>Help</summary>

`role_labels[t.randperm(n, generator=generator)]` permutes the labels. Create the generator once, outside the loop, so that the draws differ from one another.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_shuffled_role_erasers(x: t.Tensor, role_labels: t.Tensor, n_draws: int, seed: int, **fit_kwargs) -> list:
#     """LEACE erasers fitted on randomly permuted role labels: the null in which the labels mean nothing."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_shuffled_role_erasers(x: t.Tensor, role_labels: t.Tensor, n_draws: int, seed: int, **fit_kwargs) -> list:
    """LEACE erasers fitted on randomly permuted role labels: the null in which the labels mean nothing."""
    generator = t.Generator().manual_seed(seed)
    draws = []
    for _ in range(n_draws):
        shuffled = role_labels[t.randperm(len(role_labels), generator=generator)]
        draws.append(dict(eraser=fit_leace(x, F.one_hot(shuffled, 2).to(x.dtype), **fit_kwargs), labels=shuffled))
    return draws
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_shuffled_role_erasers(SimpleNamespace(**globals()))
# END FILTERS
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
# ! TAGS: [main]

null_rows = []
for layer, position in protocol.SITES:
    site = f"{layer}/{position}"
    train_x = caches["train"].activations(layer, position).double()
    probe_x = caches["probe_train"].activations(layer, position).double()
    final_x = caches["final"].activations(layer, position).double()
    for draw, fitted in enumerate(fit_shuffled_role_erasers(train_x, role_labels["train"], 4, seed=77 + layer, svd_atol=protocol.SVD_ATOL)):
        condition = dict(family="Shuffled labels", eraser=fitted["eraser"])
        own = centered_statistics(edit_condition(train_x, condition), F.one_hot(fitted["labels"], 2).double())["cross_covariance"].norm()
        reader = fresh_reader(apply_eraser(probe_x, fitted["eraser"]), apply_eraser(final_x, fitted["eraser"]))
        outcome = {task: summarize(run_native_condition(caches[task], layer, position, condition, targets[task]))
                   for task in ["final", "pile"]}
        null_rows.append(dict(site=site, draw=draw, own_constraint=float(own), reader=reader, role=outcome["final"], pile=outcome["pile"]))
print(f"{'site':10s} draw  own cross-cov  reader acc  reader loss  role acc  Pile KL")
for row in null_rows:
    print(f"{row['site']:10s} {row['draw']:4d} {row['own_constraint']:14.2e} {row['reader']['accuracy']:11.3f} {row['reader']['log_loss']:12.3f} {row['role']['accuracy']:9.3f} {row['pile']['kl_from_native']:8.3f}")
for site in ["6/subject", "9/end"]:
    real = next(r for r in final_results if r["site"] == site and r["method"] == "LEACE empirical")
    print(f"{site}: real LEACE: reader acc {real['new_probe']['accuracy']:.3f}, loss {real['new_probe']['log_loss']:.3f}, role acc {real['final']['accuracy']:.3f}, Pile KL {real['pile']['kl_from_native']:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Expected null.** Each shuffled-label eraser satisfies its own constraint to about $10^{-13}$, exactly as the real one does, and it has no reason to touch the real role. Read the table that way:

- At block 6 the fresh reader of the *real* role still scores 0.958 to 0.990 after the four shuffled-label edits (0.993 after the real LEACE), so the real concept is left in place. At block 9 the readers score between 0.733 and 0.986, around the unedited 0.819.
- The edits are not harmless, though. GPT-2's role accuracy under the shuffled-label erasers is 40% to 74% at block 6 and 57% to
85% at block 9, against 79% and 74% for the real LEACE; the Pile KL is 0.025 to 0.039 nats at block 6 and 2.0 to 4.3 nats at block
9, against 0.002 and 1.2 for the real one.

So an eraser that satisfies a fitting-set constraint for labels with no meaning does as much damage to the model as the real one,
or more, while the real role stays readable. With 768 coordinates and 512 rows, satisfying the constraint tells you little about
whether a concept was there. A drop in GPT-2's role accuracy, taken alone, is not evidence about the role either. Four draws per
site, one seed: treat the ranges as a null to compare with, not as a distribution.

## Reading

- [Belrose et al., *LEACE: Perfect linear concept erasure in closed
form*](https://proceedings.neurips.cc/paper_files/paper/2023/file/d066d21c619d0a78c5b557fa3291a8f4-Paper-Conference.pdf):
definitions and Theorems 3.1–4.3 for the guarantee, Appendix E for the singular-covariance construction, and the concept-scrubbing
experiments for the gap between single edits and a model-wide intervention.
- [Author implementation at the checked
revision](https://github.com/EleutherAI/concept-erasure/tree/9f51753821316a1edacf78b52b464ab26d40e60a): compare its covariance
shrinkage and trace-constraint options with the unregularized objective we tested here. The parity cell in section 2️⃣ pins source
hashes and states the options explicitly.
- [Goh et al., *Multimodal Neurons in Artificial Neural Networks*](https://distill.pub/2021/multimodal-neurons/): where typographic attacks on CLIP were
first described.
- [Materzyńska et al., *Disentangling visual and written concepts in CLIP*](https://arxiv.org/abs/2206.07835): learns an orthogonal projection that separates
printed words from pictures. Compare it with part 5️⃣, where an orthogonal removal broke normal photos.
- [GPT-2 model card](https://huggingface.co/openai-community/gpt2): the pretrained model used for the native study. The code pins its revision rather than silently switching to a different checkpoint.

## What this lesson doesn't show

- **Linear guardedness on the fitting distribution only.** Equal class means on 512 fitting sentences say nothing guaranteed about new sentences, other layers, other positions, or readers that aren't linear. The nonlinear counterexample and the early-site fresh reader are the two ways that bites.
- **One concept.** The role of the repeated subject, in four templates per split, is not "gender", "identity" or any concept people care about; the shuffled-label bonus shows how little a fitting-set constraint alone distinguishes.
- **Two sites.** One residual vector at block 6 and one at block 9, each edited alone or both together. Erasing at every layer and position, as the paper's concept scrubbing does, is a different and much stronger intervention.
- **One side task and one text sample.** Object recall and 100 Pile prefixes are two probes of collateral damage, not a capability benchmark.
- **Only the words that the eraser was taught.** Part 5️⃣ uses CLIP ViT-B/32, one font, and a card in the middle of the photo. In a
separate run we fitted LEACE on 60 of the 80 words. The other 20 still won on 44% of the cards (71% without an edit). So this eraser
removes a list of words, not printed text in general.
- **The random draws are not a confidence interval.** Sixteen fixed directions per family describe these controls, not all possible random edits.
'''
