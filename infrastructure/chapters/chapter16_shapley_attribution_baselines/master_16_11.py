# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
  {
    "title": "Datamodels: predict subset models",
    "icon": "1-circle-fill",
    "subtitle": ""
  },
  {
    "title": "Cartography: read training histories",
    "icon": "2-circle-fill",
    "subtitle": ""
  },
  {
    "title": "Held-out Quiz",
    "icon": "bullseye",
    "subtitle": ""
  },
  {
    "title": "Bonus",
    "icon": "star",
    "subtitle": ""
  }
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [16.11] Datamodels and Dataset Cartography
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
Two questions about training data need two different experiments: can subset membership predict a classifier response, and can a training history guide selection? Implement and compare both complete studies below.

The training subsets, seeds, queries, noise labels and evaluation images are reused across figures; counts of pairs, images, fits, seeds and epochs are different denominators.

**Prerequisites:** [0.3] Optimization.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Datamodels

Can knowing which images went into a classifier tell you how it will classify a particular digit?

> ##### Learning Objectives
>
> - Predict margins on held-out subsets and select regularization using validation subsets.
> - Test coefficient-based deletions against matched random removals.

### 2️⃣ Dataset Cartography

Track how each training image moves through the learning process, then use those histories to choose a subset.

> ##### Learning Objectives
>
> - Measure confidence, variability and correctness over training.
> - Compare region selections with class-matched and update-matched controls.

### 🎯 Held-out Quiz

You'll change the masks a datamodel sees and the parts of a training history you retain. Predict what those changes do to a specific set of images.

> ##### Learning Objectives
>
> - Identify a response that a fitted linear datamodel can miss even with balanced training masks.
> - Predict how a change in logging or ranking alters the examples you would inspect.

### ☆ Bonus

Compare the units of evidence in the two experiments.
'''

# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"
from pathlib import Path as _MigrationPath
import sys as _migration_sys
_MIGRATION_ROOT = _MigrationPath(__file__).resolve().parents[3]
if str(_MIGRATION_ROOT) not in _migration_sys.path:
    _migration_sys.path.insert(0, str(_MIGRATION_ROOT))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Datamodels: predict subset models
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Introduction to Datamodels

Can you predict what a model will say **before retraining it on a different training set**?

Imagine choosing half the training images at random, training a classifier from
scratch, and asking it about the same handwritten digit. Repeat with another
half. The answers change. Your job is to learn that change from a simple input:
one bit for each image saying whether it was included in training.

You will build a model of model training, inspect its coefficients as images,
and test its predictions by actually removing those images and retraining. The
most interesting result is where a convincing prediction stops working.

## Original study goals

- Construct the subset/output dataset used to fit a datamodel.
- Implement Lasso with a checked optimum and choose regularization on validation subsets.
- Distinguish a held-out image from a held-out training subset.
- Use datamodel weights to propose a deletion and compare it with actual retraining.
- Explain why subset size and coefficient identifiability matter for counterfactuals.

You should be comfortable with the training loops in original ARENA
[0.3 Optimization](../../../chapter0_fundamentals/exercises/part3_optimization/0.3_Optimization_exercises.ipynb).
[16.10 Influence Functions and TracIn](../part10_influence_tracin/16.10_Influence_Functions_and_TracIn_exercises.ipynb)
provides a useful comparison: it differentiates an optimum or follows one
training path; here we learn from many complete training runs.

Allow several hours to work through the derivations and experiments. The full
reference study runs on CPU, including every retraining. The initial data
download needs an internet connection; subsequent runs use checked source bytes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from pathlib import Path as dm_Path

from types import SimpleNamespace as dm_SimpleNamespace

import json as dm_json

import math as dm_math

import os as dm_os

import sys as dm_sys

import tempfile as dm_tempfile

import numpy as dm_np

import torch as dm_torch

from torch import Tensor as dm_Tensor

import matplotlib.pyplot as dm_plt

from IPython import get_ipython as dm_get_ipython

if MAIN:
    if dm_get_ipython() is not None:
        dm_get_ipython().run_line_magic('matplotlib', 'inline')

if MAIN:
    dm_ROOT = next((p for p in [dm_Path.cwd(), *dm_Path.cwd().parents] if (p / 'chapter16_shapley_attribution_baselines').exists()))

if MAIN:
    if str(dm_ROOT) not in dm_sys.path:
        dm_sys.path.insert(0, str(dm_ROOT))

from chapter16_shapley_attribution_baselines.exercises.part10_datamodels import datamodel_methods_tests as dm_tests

from chapter16_shapley_attribution_baselines.exercises.part10_datamodels.datamodel_data import load_data, data_manifest

if MAIN:
    dm_torch.set_num_threads(4)

if MAIN:
    DTYPE = dm_torch.float64

if MAIN:
    PART = dm_ROOT / 'chapter16_shapley_attribution_baselines/exercises/part10_datamodels'

if MAIN:
    dm_OUTPUT = dm_Path(dm_os.environ.get('ARENA_DATAMODELS_OUTPUT_DIRECTORY', '/tmp/arena16_10_datamodels'))

if MAIN:
    dm_OUTPUT.mkdir(parents=True, exist_ok=True)

if MAIN:
    dm_plt.rcParams.update({'figure.figsize': (10, 4), 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})

def dm_show_figure(figure, name):
    figure.tight_layout()
    figure.savefig(dm_OUTPUT / f'{name}.png', dpi=150, bbox_inches='tight')
    dm_plt.show()

if MAIN:
    data = load_data()

if MAIN:
    assert data_manifest(data) == dm_json.loads((PART / 'data_manifest.json').read_text())

if MAIN:
    dm_train, query = (data['train'], data['query'])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A prediction depends on which images taught the classifier

These are actual UCI digits, with the source labels shown. We use 128 training
images of threes and eights, and 64 query images from the source's separate test
writer group. Selection uses a fixed hash of the source row; nothing is selected
for making the classifier or attribution method look good. Pixel counts are
divided by sixteen and no labels are changed.

Data: [Alpaydin and Kaynak (1998), Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Individual writer IDs
are unavailable. There are no exact duplicate pixel images between our two splits.

The query's label is needed to measure its correct-class margin. It is never
included in classifier training, but its margin **will** be used to fit the
datamodel. Keep those two learning problems separate.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    dm_fig, dm_axes = dm_plt.subplots(2, 3, figsize=(9, 6))

if MAIN:
    for dm_row, dm_label in enumerate((0, 1)):
        ids = dm_torch.nonzero(dm_train['y'] == dm_label).flatten()[:2]
        q = dm_torch.nonzero(query['y'] == dm_label).flatten()[0]
        for dm_ax, dm_split, dm_i, role in zip(dm_axes[dm_row], [dm_train, dm_train, query], [*ids, q], ['Training', 'Training', 'Query']):
            dm_ax.imshow(dm_split['images'][dm_i], cmap='gray_r', vmin=0, vmax=1)
            dm_ax.set_title(f"{role}: digit {dm_split['digit'][dm_i].item()}")
            dm_ax.set_xlabel(dm_split['ids'][dm_i], fontsize=9)
            dm_ax.set_xticks([])
            dm_ax.set_yticks([])

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_images')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_3_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 1️⃣ Turn training into a supervised learning problem

Write the training pool as $S=\{z_1,\ldots,z_n\}$. For a subset $S'$, let
$m\in\{0,1\}^n$ be its membership mask. The learning algorithm $A$ trains a
classifier on $S'$; for a fixed target $x$, its output is $f_A(x;S')$.

Our regression examples are now pairs $(m,f_A(x;S'))$. Each **row** is one
independently trained classifier. Each **column** of $m$ corresponds to one
original training image. Training one classifier supplies outputs for every
query, so the expensive work is shared across query-specific datamodels.

We sample uniformly from subsets of size $k=\alpha n$, as in the paper. Independent
Bernoulli inclusion would vary subset size; it is a different sampling distribution.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - sample fixed-size training subsets

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return a boolean tensor of shape `[models, training_images]`. Every row must contain exactly `size` true entries. Use a local CPU generator so this function does not change the global random state.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict how many memberships each row and each image column should have; which quantity is fixed and which varies?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def sample_subsets(n: int, size: int, count: int, seed: int) -> dm_Tensor:
#     """Uniform fixed-size membership masks, one independent permutation per row."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def sample_subsets(n: int, size: int, count: int, seed: int) -> dm_Tensor:
    """Uniform fixed-size membership masks, one independent permutation per row."""
    if not 0 < size < n or count < 1:
        raise ValueError('Use a nonempty proper subset and a positive sample count.')
    generator = dm_torch.Generator(device='cpu').manual_seed(seed)
    masks = dm_torch.zeros(count, n, dtype=dm_torch.bool)
    for row in range(count):
        included = dm_torch.randperm(n, generator=generator)[:size]
        masks[row, included] = True
    return masks
# END SOLUTION

if MAIN:
    dm_tests.test_sample_subsets(sample_subsets)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

The first `size` positions of a uniformly random permutation form a uniform subset. Draw a new permutation for every model. Do not use a sliding window through a single permutation.

</details>

<details>
<summary>Expected output</summary>

The test checks all twenty possible size-three subsets of six items, their approximate frequencies, and exact reproducibility for a fixed seed.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    dm_fig, dm_axes = dm_plt.subplots(1, 3, figsize=(12, 4), sharey=True)

if MAIN:
    for dm_ax, fraction in zip(dm_axes, (0.25, 0.5, 0.75)):
        masks = sample_subsets(32, int(32 * fraction), 20, 1610)
        dm_ax.imshow(masks, cmap='Blues', vmin=0, vmax=1, aspect='auto', interpolation='nearest')
        dm_ax.set_title(f'α = {fraction}: {int(32 * fraction)} of 32 images')
        dm_ax.set_xlabel('Training-image index')

if MAIN:
    dm_axes[0].set_ylabel('Independently sampled model')

if MAIN:
    dm_axes[0].set_yticks([0, 5, 10, 15, 19])

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_membership')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_8_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Which output should the datamodel predict?

Correct/incorrect is a useful decision but discards how close we are to its
boundary. The paper uses the **correct-class margin**:

$$f_A(x;S') = h_y(x)-\max_{c\ne y}h_c(x),$$

where $h_c$ is the classifier's logit for class $c$. Positive means the true
class is strictly ahead, zero is a tie, and negative means another class wins.
Adding the same constant to every logit changes neither the margin nor the
prediction. A probability difference is not the same quantity.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compute the correct-class margin

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Support logits shaped `[..., queries, classes]` and one integer label per query. Return `[..., queries]`, preserving every model/batch axis. Do not modify the input tensor.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict the correct-class margin when the correct logit ties the largest competitor. How should leading batch axes survive?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def correct_class_margins(logits: dm_Tensor, labels: dm_Tensor) -> dm_Tensor:
#     """True-class logit minus the largest other logit; preserve leading axes."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def correct_class_margins(logits: dm_Tensor, labels: dm_Tensor) -> dm_Tensor:
    """True-class logit minus the largest other logit; preserve leading axes."""
    if logits.ndim < 2 or logits.shape[-1] < 2 or labels.shape != (logits.shape[-2],):
        raise ValueError('Expected logits [..., queries, classes] and labels [queries].')
    if labels.dtype != dm_torch.int64 or (labels < 0).any() or (labels >= logits.shape[-1]).any():
        raise ValueError('Labels must index valid classes.')
    index = labels.expand(*logits.shape[:-1]).unsqueeze(-1)
    correct = logits.gather(-1, index).squeeze(-1)
    incorrect = logits.scatter(-1, index, -dm_torch.inf).amax(-1)
    return correct - incorrect
# END SOLUTION

if MAIN:
    dm_tests.test_correct_class_margins(correct_class_margins)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

Gather the true-class logit, then exclude that class before finding the maximum competitor. Setting it to zero is wrong when all logits are negative; use negative infinity in a separate tensor.

</details>

<details>
<summary>Expected output</summary>

The fixture returns `[[4, 1], [0, -1]]`. It includes a tie, negative logits and a common logit shift.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 2️⃣ Fit a simple surrogate to a complicated operation

For each query fit $g(m)=b+m^Tw$, with one coefficient per training image. The
target remains the output of a fully trained classifier; we are not assuming
the classifier parameters themselves are linear in membership.

We minimize an independent Lasso objective for each query:

$$J(w,b)=\frac{1}{2M}\sum_{r=1}^M (b+m_r^Tw-y_r)^2+\lambda\|w\|_1.$$

The bias is unpenalized. Center $X$ and $Y$ using **training-row means** to remove
it from the optimization, then recover $b=\bar y-\bar m^Tw$. Do not center a
validation or test set using its own mean. Our squared-error factor is half
the one in the paper's equation 8, so equivalent regularization uses half its
$\lambda$.

The L1 term can set coefficients exactly to zero. This is a modeling preference,
not a guarantee that the data will support a sparse explanation.

**Common bug:** centering validation masks or responses with their own means
changes the predictor at evaluation time. Save the training means and recover
one intercept from them; then apply that same fitted function to every split.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement soft thresholding

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement the proximal map of the L1 penalty, allowing a scalar or broadcastable nonnegative threshold. Try deriving it by considering positive, zero and negative solutions separately.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Sketch the soft-threshold curve for two penalties and predict its zero interval.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def soft_threshold(values: dm_Tensor, threshold: dm_Tensor | float) -> dm_Tensor:
#     """Proximal map for a nonnegative elementwise L1 penalty."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def soft_threshold(values: dm_Tensor, threshold: dm_Tensor | float) -> dm_Tensor:
    """Proximal map for a nonnegative elementwise L1 penalty."""
    threshold = dm_torch.as_tensor(threshold, dtype=values.dtype, device=values.device)
    if not dm_torch.isfinite(threshold).all() or (threshold < 0).any():
        raise ValueError('Thresholds must be finite and nonnegative.')
    return values.sign() * (values.abs() - threshold).clamp_min(0)
# END SOLUTION

if MAIN:
    dm_tests.test_soft_threshold(soft_threshold)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

The scalar minimizer of $(u-v)^2/2+\tau|u|$ is $\operatorname{sign}(v)\max(|v|-\tau,0)$. Thresholding the magnitude and restoring the sign avoids separate update branches.

</details>

<details>
<summary>Expected output</summary>

At threshold one, `[-3, -1, 0, 1, 3]` becomes `[-2, 0, 0, 0, 2]`. An independent grid search checks the scalar minimizer.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    dm_values = dm_torch.linspace(-3, 3, 301, dtype=DTYPE)

if MAIN:
    dm_fig, dm_ax = dm_plt.subplots(figsize=(7, 4))

if MAIN:
    dm_ax.plot(dm_values, dm_values, ':', color='0.5', label='No penalty')

if MAIN:
    for threshold in (0.5, 1.0):
        dm_ax.plot(dm_values, soft_threshold(dm_values, threshold), label=f'Threshold {threshold}')

if MAIN:
    dm_ax.set(xlabel='Before proximal step', ylabel='After proximal step')

if MAIN:
    dm_ax.axhline(0, color='0.8', linewidth=0.8)

if MAIN:
    dm_ax.axvline(0, color='0.8', linewidth=0.8)

if MAIN:
    dm_ax.legend()

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_soft_threshold')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_17_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### How do we know the solver has finished?

With centered inputs, define $G=X_c^TX_c/M$, $C=X_c^TY_c/M$ and
$g=Gw-C$. For an optimum, every nonzero coordinate must satisfy
$g_j=-\lambda\operatorname{sign}(w_j)$, while each zero coordinate must satisfy
$|g_j|\leq\lambda$. These are the KKT conditions. Convexity makes them
sufficient for a global optimum, although the coefficients need not be unique.

We will report the largest violation. A small change between two iterates alone
does not establish these conditions: an excessively small step can barely move
an incorrect answer.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - measure the objective and check stationarity

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Return one objective and one maximum KKT violation per target. `weights` has shape `[training_images, targets]`; each target has its own penalty. For the KKT function, `gram` and `cross` already use centered training rows.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict the KKT violation for a zero versus nonzero coefficient with the same gradient.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def lasso_objective(x: dm_Tensor, y: dm_Tensor, weights: dm_Tensor, bias: dm_Tensor, penalty: dm_Tensor) -> dm_Tensor:
#     """One objective per target: mean squared error / 2 plus lambda * L1."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def lasso_objective(x: dm_Tensor, y: dm_Tensor, weights: dm_Tensor, bias: dm_Tensor, penalty: dm_Tensor) -> dm_Tensor:
    """One objective per target: mean squared error / 2 plus lambda * L1."""
    residual = x @ weights + bias - y
    return residual.square().mean(0) / 2 + penalty * weights.abs().sum(0)
# END SOLUTION

# EXERCISE
# def lasso_kkt(gram: dm_Tensor, cross: dm_Tensor, weights: dm_Tensor, penalty: dm_Tensor) -> dm_Tensor:
#     """Maximum stationarity violation per target for centered Lasso."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def lasso_kkt(gram: dm_Tensor, cross: dm_Tensor, weights: dm_Tensor, penalty: dm_Tensor) -> dm_Tensor:
    """Maximum stationarity violation per target for centered Lasso."""
    gradient = gram @ weights - cross
    active = (gradient + penalty * weights.sign()).abs()
    inactive = (gradient.abs() - penalty).clamp_min(0)
    return dm_torch.where(weights != 0, active, inactive).amax(0)
# END SOLUTION

if MAIN:
    dm_tests.test_lasso_objective(lasso_objective)

if MAIN:
    dm_tests.test_lasso_kkt(lasso_kkt)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

For a nonzero coefficient use `abs(gradient + penalty * sign(weight))`. For a zero coefficient only the excess of `abs(gradient)` over the penalty violates stationarity. The intercept contributes squared error but never an L1 penalty.

</details>

<details>
<summary>Expected output</summary>

The objective fixture gives `[0.2, 3.15]`. The exact orthogonal-design optimum has zero KKT violation; deliberate errors produce `[1.3, 0.5]`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 3️⃣ Solve all target regressions together

A proximal-gradient step is

$$w^+=\operatorname{soft\_threshold}\left(w-\frac{Gw-C}{L},\frac{\lambda}{L}\right),$$

where $L$ is the largest eigenvalue of $G$. The same $G$ is shared by every
target, so one matrix multiplication advances all regressions. This batching
does not share their coefficients or penalties.

We use accelerated steps: extrapolate from the last two iterates with
$t^+=(1+\sqrt{1+4t^2})/2$ and coefficient $(t-1)/t^+$. If
$(z-w^+)^T(w^+-w)>0$, restart that target's acceleration. Here $z$ is the
extrapolated point. The restart is an optimization choice; the checked KKT
condition still determines whether to accept the result.

The exercise is deliberately substantial. Start with ordinary proximal gradient,
check the orthogonal fixture, then add acceleration. A zero Gram matrix needs
only the mean-response intercept.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - fit Lasso with a checked optimum

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30-45 minutes on this exercise.
> ```

Fit centered multi-target Lasso with `soft_threshold` and `lasso_kkt`. Recover the intercept. Stop only when every KKT residual is within `tolerance`. Raise an error if you reach the step limit without converging.

Return a dictionary with `weights` of shape `[features, targets]`, `bias` and `kkt` each of shape `[targets]`, the step count `steps` and a two-column `history` containing the checked steps and their largest residuals.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Forecast how the objective and maximum KKT residual should evolve; distinguish convergence from predictive usefulness.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_lasso(x: dm_Tensor, y: dm_Tensor, penalty: dm_Tensor, initial: dm_Tensor | None=None, tolerance: float=1e-08, max_steps: int=20000) -> dict[str, dm_Tensor | int]:
#     """Accelerated proximal gradient with target-wise adaptive restart."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def fit_lasso(x: dm_Tensor, y: dm_Tensor, penalty: dm_Tensor, initial: dm_Tensor | None=None, tolerance: float=1e-08, max_steps: int=20000) -> dict[str, dm_Tensor | int]:
    """Accelerated proximal gradient with target-wise adaptive restart.

    Center using training means only. The Gram matrix is shared by all targets;
    each target still has its own coefficients, penalty and acceleration state.
    A checked KKT residual, not an iteration count, certifies convergence.
    """
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or (len(x) < 1):
        raise ValueError('Expected x [models, examples] and y [models, targets].')
    if penalty.shape != (y.shape[1],) or (penalty < 0).any() or (not dm_torch.isfinite(penalty).all()):
        raise ValueError('Provide one finite nonnegative penalty per target.')
    if not dm_torch.isfinite(x).all() or not dm_torch.isfinite(y).all():
        raise ValueError('Regression inputs must be finite.')
    if not dm_math.isfinite(tolerance) or tolerance <= 0 or max_steps < 1:
        raise ValueError('Use a positive finite tolerance and positive step limit.')
    x_mean, y_mean = (x.mean(0), y.mean(0))
    xc, yc = (x - x_mean, y - y_mean)
    gram, cross = (xc.T @ xc / len(x), xc.T @ yc / len(x))
    lipschitz = dm_torch.linalg.eigvalsh(gram)[-1]
    shape = (x.shape[1], y.shape[1])
    weights = x.new_zeros(shape) if initial is None else initial.clone()
    if weights.shape != shape or not dm_torch.isfinite(weights).all():
        raise ValueError('Initial coefficients have the wrong shape or nonfinite entries.')
    if lipschitz <= dm_torch.finfo(x.dtype).eps:
        weights.zero_()
        residual = lasso_kkt(gram, cross, weights, penalty)
        return dict(weights=weights, bias=y_mean, kkt=residual, steps=0, history=dm_torch.cat([x.new_zeros(1), residual.max().reshape(1)])[None])
    extrapolated = weights.clone()
    momentum_time = x.new_ones(y.shape[1])
    history = []
    for step in range(1, max_steps + 1):
        gradient = gram @ extrapolated - cross
        updated = soft_threshold(extrapolated - gradient / lipschitz, penalty / lipschitz)
        next_time = (1 + dm_torch.sqrt(1 + 4 * momentum_time.square())) / 2
        restart = ((extrapolated - updated) * (updated - weights)).sum(0) > 0
        acceleration = dm_torch.where(restart, 0, (momentum_time - 1) / next_time)
        extrapolated = updated + acceleration * (updated - weights)
        momentum_time = dm_torch.where(restart, 1, next_time)
        weights = updated
        if step == 1 or step % 10 == 0 or step == max_steps:
            residual = lasso_kkt(gram, cross, weights, penalty)
            history.append(dm_torch.stack([x.new_tensor(step), residual.max()]))
            if (residual <= tolerance).all():
                return dict(weights=weights, bias=y_mean - x_mean @ weights, kkt=residual, steps=step, history=dm_torch.stack(history))
    raise RuntimeError(f'Lasso did not converge: maximum KKT residual {residual.max().item():.3g}.')
# END SOLUTION

if MAIN:
    dm_tests.test_fit_lasso(fit_lasso)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

Center once, form `gram` and `cross`, and use `torch.linalg.eigvalsh(gram)[-1]` for the step scale. Maintain one acceleration time per target. Check KKT at step one, every ten steps and the final allowed step. A warm start is allowed for the regression coefficients; classifier retraining later always starts from zero.

</details>

<details>
<summary>Expected output</summary>

The test compares predictions and objective values with scikit-learn coordinate descent, including a fixed-cardinality design with non-unique coefficient offsets. Passing does not depend on selecting exactly the same representative coefficients.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 4️⃣ Choose regularization without reading test responses

For centered training rows, $\lambda_{\max}=\max_j|C_j|$ makes the zero weight
vector optimal. Fit a descending path from that value to $10^{-4}$ of it. Each
query gets its own scale and its own validation choice. On an exact tie, keep
the earlier, more regularized path point.

The regression train/validation/test split is a split over **trained models**.
All three can evaluate the same fixed query image. Reusing a model in two splits
would leak its response, even if the response was saved under a different filename.

We retain the whole path. A selected endpoint is evidence that the best penalty
may lie beyond the tested range; it is not proof that we found the globally
best hyperparameter.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - fit and validate a regularization path

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-30 minutes on this exercise.
> ```

Warm-start each penalty from the previous fit on the training data. For each query, choose the first path index that minimizes validation MSE. Keep test responses out of this decision.

Return a dictionary. For P penalties, D features and Q queries, the path contains `weights` `[P, D, Q]`, `bias`, `penalty`, `validation_mse` and `kkt` each `[P, Q]`, and step counts `steps` `[P]`. The selection contains `selected` indices `[Q]`, `selected_weights` `[D, Q]` and `selected_bias` `[Q]`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which penalty wins validation, and what information must remain unopened? Predict how correlated membership columns affect coefficients.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_datamodel_path(x_train: dm_Tensor, y_train: dm_Tensor, x_val: dm_Tensor, y_val: dm_Tensor, fractions: dm_Tensor) -> dict[str, dm_Tensor]:
#     """Fit every path point on train rows, then select per target on validation."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def fit_datamodel_path(x_train: dm_Tensor, y_train: dm_Tensor, x_val: dm_Tensor, y_val: dm_Tensor, fractions: dm_Tensor) -> dict[str, dm_Tensor]:
    """Fit every path point on train rows, then select per target on validation."""
    if fractions.ndim != 1 or len(fractions) < 1 or (not dm_torch.isfinite(fractions).all()):
        raise ValueError('Use a nonempty finite path of penalty fractions.')
    if (fractions <= 0).any() or (fractions > 1).any() or (fractions[1:] > fractions[:-1]).any():
        raise ValueError('Penalty fractions must descend within (0, 1].')
    if x_val.shape[1:] != x_train.shape[1:] or y_val.shape != (len(x_val), y_train.shape[1]):
        raise ValueError('Validation masks and targets must align with the training axes.')
    xc, yc = (x_train - x_train.mean(0), y_train - y_train.mean(0))
    lambda_max = (xc.T @ yc / len(x_train)).abs().amax(0)
    weights, biases, residuals, steps, validation, penalties = ([], [], [], [], [], [])
    initial = None
    for fraction in fractions:
        penalty = fraction * lambda_max
        fit = fit_lasso(x_train, y_train, penalty, initial=initial)
        initial = fit['weights']
        weights.append(fit['weights'])
        biases.append(fit['bias'])
        residuals.append(fit['kkt'])
        steps.append(fit['steps'])
        penalties.append(penalty)
        prediction = x_val @ fit['weights'] + fit['bias']
        validation.append((prediction - y_val).square().mean(0))
    weights, biases = (dm_torch.stack(weights), dm_torch.stack(biases))
    validation = dm_torch.stack(validation)
    selected = validation.argmin(0)
    targets = dm_torch.arange(y_train.shape[1], device=x_train.device)
    return dict(
        weights=weights,
        bias=biases,
        penalty=dm_torch.stack(penalties),
        kkt=dm_torch.stack(residuals),
        steps=dm_torch.tensor(steps),
        validation_mse=validation,
        selected=selected,
        selected_weights=weights[selected, :, targets].T,
        selected_bias=biases[selected, targets],
    )
# END SOLUTION

if MAIN:
    dm_tests.test_fit_datamodel_path(fit_datamodel_path)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

Use training means for `lambda_max`. Stack weights as `[path, images, targets]` and validation losses as `[path, targets]`. Advanced indexing can transpose selected axes unexpectedly; explicitly check that selected weights are `[images, targets]`.

</details>

<details>
<summary>Expected output</summary>

The synthetic test chooses path indices `[2, 0]`: a predictive target prefers less shrinkage, while a constant target ties and chooses the first index. Changing validation labels must leave every fitted path coefficient unchanged.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Try It Yourself — when is a linear datamodel insufficient?

This small, exact fixture separates solver error from model misspecification.
Its output is a sparse linear membership function plus an optional interaction.
The interaction makes one training example's effect depend on another's presence.

Change `INTERACTION` from zero to one or two, or change `SUBSET_SIZE`. The seed
and row splits stay fixed. Compare held-out predictions with the identity line
and the mean-response baseline. Stronger interactions cannot be repaired merely
by driving the Lasso optimization residual closer to zero.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Forecast held-out error before increasing the interaction while keeping the linear solver fixed.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    INTERACTION = 0.0

if MAIN:
    SUBSET_SIZE = 12

if MAIN:
    fixture_masks = [sample_subsets(24, SUBSET_SIZE, count, seed).double() for count, seed in ((384, 31), (128, 32), (256, 33))]

if MAIN:
    fixture_weights = dm_torch.zeros(24, 1, dtype=DTYPE)

if MAIN:
    fixture_weights[[0, 4, 11], 0] = dm_torch.tensor([1.5, -1.0, 0.7], dtype=DTYPE)

def fixture_response(x):
    interaction = (x[:, 1] - x[:, 2]) * (x[:, 7] - x[:, 8])
    return 0.3 + x @ fixture_weights + INTERACTION * interaction[:, None]

if MAIN:
    fixture_y = [fixture_response(x) for x in fixture_masks]

if MAIN:
    fixture_path = fit_datamodel_path(*[fixture_masks[0], fixture_y[0], fixture_masks[1], fixture_y[1]], dm_torch.logspace(0, -4, 16, dtype=DTYPE))

if MAIN:
    fixture_pred = fixture_masks[2] @ fixture_path['selected_weights'] + fixture_path['selected_bias']

if MAIN:
    dm_fig, dm_axes = dm_plt.subplots(1, 2, figsize=(11, 4))

if MAIN:
    dm_axes[0].scatter(fixture_pred[:, 0], fixture_y[2][:, 0], s=12, alpha=0.45, label='Datamodel')

if MAIN:
    dm_axes[0].scatter(dm_torch.full_like(fixture_y[2][:, 0], fixture_y[0].mean()), fixture_y[2][:, 0], s=10, alpha=0.15, color='0.5', label='Mean only')

if MAIN:
    bounds = [float(fixture_y[2].min()), float(fixture_y[2].max())]

if MAIN:
    dm_axes[0].plot(bounds, bounds, 'k--', linewidth=1)

if MAIN:
    dm_axes[0].set(xlabel='Predicted output', ylabel='Exact held-out output', title=f'Interaction = {INTERACTION}')

if MAIN:
    dm_axes[0].legend()

if MAIN:
    dm_axes[1].plot(fixture_path['penalty'][:, 0], fixture_path['validation_mse'][:, 0], 'o-')

if MAIN:
    dm_chosen = fixture_path['selected'][0]

if MAIN:
    dm_axes[1].scatter(fixture_path['penalty'][dm_chosen, 0], fixture_path['validation_mse'][dm_chosen, 0], color='crimson', zorder=3, label='Validation choice')

if MAIN:
    dm_axes[1].axhline(float((fixture_y[1] - fixture_y[0].mean()).square().mean()), color='0.5', linestyle=':', label='Mean only')

if MAIN:
    dm_axes[1].set(xscale='log', yscale='log', xlabel='L1 penalty', ylabel='Validation MSE')

if MAIN:
    dm_axes[1].legend()

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_fixture_play')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_31_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 5️⃣ A coefficient offset you cannot identify

Every fixed-size mask obeys $m^T\mathbf{1}=k$. Consequently,

$$m^T(w+c\mathbf{1})+(b-kc)=m^Tw+b.$$

The same-size data cannot distinguish these coefficient/bias pairs. An L1
penalty prefers representatives with a small absolute coefficient sum, but that
choice does not identify an underlying causal offset. For a different size
$k'$, the predictions differ by $(k'-k)c$.

Try deriving the difference for removing $r$ images from the full pool: the
predicted change shifts by $-rc$. Rankings are unchanged. A method can therefore
agree about **which** images to remove while disagreeing about **how much** the
margin should change.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    gauge_masks = sample_subsets(24, 12, 48, 615).double()

if MAIN:
    gauge_w = fixture_path['selected_weights'][:, 0]

if MAIN:
    gauge_b = fixture_path['selected_bias'][0]

if MAIN:
    offset = 0.2

if MAIN:
    original = gauge_masks @ gauge_w + gauge_b

if MAIN:
    shifted = gauge_masks @ (gauge_w + offset) + gauge_b - 12 * offset

if MAIN:
    dm_torch.testing.assert_close(original, shifted)

if MAIN:
    dm_sizes = [4, 8, 12, 16, 20]

if MAIN:
    means, shifted_means = ([], [])

if MAIN:
    for size in dm_sizes:
        masks = sample_subsets(24, size, 48, 615).double()
        means.append(float((masks @ gauge_w + gauge_b).mean()))
        shifted_means.append(float((masks @ (gauge_w + offset) + gauge_b - 12 * offset).mean()))

if MAIN:
    dm_fig, dm_axes = dm_plt.subplots(1, 2, figsize=(11, 4))

if MAIN:
    dm_axes[0].scatter(original, shifted, alpha=0.6)

if MAIN:
    dm_axes[0].plot([float(original.min()), float(original.max())], [float(original.min()), float(original.max())], 'k--')

if MAIN:
    dm_axes[0].set(xlabel='Original prediction', ylabel='Offset prediction', title='Same subset size: identical')

if MAIN:
    dm_axes[1].plot(dm_sizes, means, 'o-', label='Original coefficients')

if MAIN:
    dm_axes[1].plot(dm_sizes, shifted_means, 's--', label='Same-size equivalent coefficients')

if MAIN:
    dm_axes[1].axvline(12, color='0.7', linestyle=':')

if MAIN:
    dm_axes[1].set(xlabel='Included images', ylabel='Mean predicted output', title='Changed size: different predictions')

if MAIN:
    dm_axes[1].legend(fontsize=9)

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_gauge')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_33_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compare datamodel directions

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Treat each target’s weights as an embedding and return a `[targets, targets]` cosine-similarity matrix. Remove each target’s mean coefficient first so the result is invariant to arbitrary common offsets. Give an all-constant vector zero similarity rather than dividing by zero.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Add $c$ to every coefficient of one target. What happens to centered similarity and to a size-$k$ prediction if you hold the intercept fixed? What changes if you also subtract $kc$ from the intercept?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def centered_weight_similarity(weights: dm_Tensor) -> dm_Tensor:
#     """Cosine similarity of target datamodels, invariant to target-wise offsets."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def centered_weight_similarity(weights: dm_Tensor) -> dm_Tensor:
    """Cosine similarity of target datamodels, invariant to target-wise offsets."""
    centered = weights - weights.mean(0, keepdim=True)
    norms = centered.norm(dim=0)
    normalized = centered / norms.clamp_min(dm_torch.finfo(weights.dtype).eps)
    return normalized.T @ normalized
# END SOLUTION

if MAIN:
    dm_tests.test_centered_weight_similarity(centered_weight_similarity)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

The training-image axis is the first axis. Center along it, normalize each column, and multiply normalized columns by one another. Centered cosine is our explicitly chosen comparison, not a claim that the paper used this exact normalization.

</details>

<details>
<summary>Expected output</summary>

The fixture includes identical, opposite and constant directions. Adding a separate offset to every target leaves the matrix unchanged.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 6️⃣ Propose a deletion, then test it

For a query with weight vector $w$, removing indices $R$ changes the datamodel
prediction by $-\sum_{i\in R}w_i$. To reduce the margin, remove the largest
weights. This is a proposal, not an observed effect. We must train on $S\setminus R$
to find out what happens.

Removing many examples of one class changes the class balance. Our random
controls match the selected deletion's number of threes and eights exactly.
They answer whether these particular images matter beyond that class composition.
They may overlap the selected set by chance; do not exclude overlaps artificially.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - select supportive images and match random controls

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Select the largest `budget` scores with stable source-order ties. Then sample random index sets without replacement, matching the selected set’s count in every observed class. Return sorted indices for easy comparison; do not use the query outcome to choose controls.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which source IDs win a tie, and what class counts must every random removal preserve?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def select_supportive(scores: dm_Tensor, budget: int) -> dm_Tensor:
#     """Indices with largest scores, breaking ties by the original source order."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def select_supportive(scores: dm_Tensor, budget: int) -> dm_Tensor:
    """Indices with largest scores, breaking ties by the original source order."""
    if scores.ndim != 1 or not dm_torch.isfinite(scores).all() or (not 0 <= budget < len(scores)):
        raise ValueError('Provide finite scores and a budget leaving at least one example.')
    return dm_torch.argsort(scores, descending=True, stable=True)[:budget].sort().values
# END SOLUTION

# EXERCISE
# def matched_random_removals(labels: dm_Tensor, selected: dm_Tensor, count: int, seed: int) -> dm_Tensor:
#     """Random index sets matching the selected set's count in every class."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def matched_random_removals(labels: dm_Tensor, selected: dm_Tensor, count: int, seed: int) -> dm_Tensor:
    """Random index sets matching the selected set's count in every class."""
    if labels.ndim != 1 or labels.dtype != dm_torch.int64 or selected.dtype != dm_torch.int64:
        raise ValueError('Labels and selected indices must be integer vectors.')
    if selected.ndim != 1 or len(selected.unique()) != len(selected) or count < 1:
        raise ValueError('Use distinct selected indices and a positive control count.')
    if (selected < 0).any() or (selected >= len(labels)).any():
        raise ValueError('Selected indices are outside the training pool.')
    generator = dm_torch.Generator(device='cpu').manual_seed(seed)
    sets = []
    for _ in range(count):
        pieces = []
        for label in labels.unique(sorted=True):
            candidates = dm_torch.nonzero(labels == label).flatten()
            number = int((labels[selected] == label).sum())
            permutation = dm_torch.randperm(len(candidates), generator=generator)
            pieces.append(candidates[permutation[:number]])
        sets.append(dm_torch.cat(pieces).sort().values)
    return dm_torch.stack(sets)
# END SOLUTION

if MAIN:
    dm_tests.test_select_supportive(select_supportive)

if MAIN:
    dm_tests.test_matched_random_removals(matched_random_removals)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

Sort the scores descending with `stable=True`. For each random replicate, independently permute the available indices within each class and take the required count. Matching labels means matching the labels actually used for training.

</details>

<details>
<summary>Expected output</summary>

The selection fixture keeps indices `[1, 4]`. Every random control in the three-class fixture removes exactly `[1, 2, 1]` examples from the three classes.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 7️⃣ Train the real subset models

The classifier is the regularized logistic model from 16.9: mean cross-entropy
plus $0.02\|\theta\|^2/2$, including the bias. Every subset fit starts at zero
and converges to a gradient infinity norm below $10^{-10}$. Batching accelerates
independent fits; it does not continue one model's training inside another.

This choice isolates variation due to training subsets. There is no random
initialization or stochastic optimization noise floor to estimate here. The
paper's deep-network experiments have both sources of variation; their procedure
averages multiple trainings when estimating expected outputs.

For each $\alpha\in\{0.25,0.5,0.75\}$ we fit 1,024 training-subset models and
128 validation-subset models. Another 256 models per fraction are held out for
evaluation. Each fit supplies margins for all 64 queries. The datamodel never
receives pixels as regression inputs—only membership bits.

The following driver connects your functions. The classifier optimizer is the
only reused method, linked and taught in 16.9. All subset sampling, regression,
selection, prediction and intervention logic is visible below.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from chapter16_shapley_attribution_baselines.exercises.part9_influence_and_tracin.attribution_methods import fit_weighted_logistic

if MAIN:
    FRACTIONS = (0.25, 0.5, 0.75)

if MAIN:
    BUDGETS = (2, 8, 16, 32)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_designs(methods) -> dict:
    """Build and check the prescribed mask splits without fitting any classifier."""
    designs = {}
    for a, fraction in enumerate(FRACTIONS):
        sizes = (('train', 1024), ('validation', 128), ('test', 256))
        design = {name: methods.sample_subsets(128, int(fraction * 128), count, 161000 + 100 * a + split) for split, (name, count) in enumerate(sizes)}
        together = dm_torch.cat(list(design.values()))
        if together.unique(dim=0).shape[0] != len(together):
            raise ValueError('A duplicate subset crossed or appeared within the prescribed splits.')
        designs[fraction] = design
    return designs

def refit_masks(train: dict, masks: dm_Tensor) -> dict[str, dm_Tensor]:
    """Batched independent classifier fits using the optimizer taught in 16.9."""
    if masks.ndim != 2 or masks.shape[1] != len(train['x']) or masks.dtype != dm_torch.bool:
        raise ValueError('Provide boolean training membership masks.')
    if (masks.sum(1) == 0).any():
        raise ValueError('A model cannot be trained on an empty subset.')
    weights, gradients, objectives = ([], [], [])
    for batch in masks.split(128):
        fit = fit_weighted_logistic(train['x'], train['y'], batch.double(), l2=0.02)
        weights.append(fit['theta'])
        gradients.append(fit['gradient_norms'][-1])
        objectives.append(fit['objective'])
    return dict(theta=dm_torch.cat(weights), gradient_norm=dm_torch.cat(gradients), objective=dm_torch.cat(objectives))

def model_margins(fit: dict, query: dict, methods) -> dm_Tensor:
    logit = fit['theta'] @ query['x'].T
    two_class_logits = dm_torch.stack([dm_torch.zeros_like(logit), logit], dim=-1)
    return methods.correct_class_margins(two_class_logits, query['y'])

def least_squares_datamodel(x: dm_Tensor, y: dm_Tensor) -> dict[str, dm_Tensor]:
    """Unpenalized minimum-norm baseline; center on training rows only."""
    xc, yc = (x - x.mean(0), y - y.mean(0))
    weights = dm_torch.linalg.lstsq(xc, yc, driver='gelsd').solution
    return dict(weights=weights, bias=y.mean(0) - x.mean(0) @ weights)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### What will count as a useful prediction?

We compare Lasso with an intercept-only predictor, minimum-norm least squares,
and a control that permutes the association between training masks and responses.
The permutation preserves the response values, but destroys which subset produced
each one. It receives the same validation procedure as Lasso.

At $\alpha=0.5$ we also use the first 64, 128, 256 and 512 training-subset models.
This gives a sample-complexity curve without retraining or choosing favorable
samples. Every point uses the same separate validation and test subsets.

The deletion experiment uses 24 fixed queries: the first twelve source-ordered
queries in each class. Four rankings propose deletions: one datamodel for each
fraction and signed pixel cosine similarity. Every ranking/query/budget has
sixteen class-matched random controls. We construct all 6,528 masks before
reading their outcomes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fit_response_models(x: dm_Tensor, y: dm_Tensor, xv: dm_Tensor, yv: dm_Tensor, methods) -> dict:
    """Lasso and controls see only their fit and validation subset responses."""
    penalties = dm_torch.logspace(0, -4, 16, dtype=x.dtype)
    result = {'lasso': methods.fit_datamodel_path(x, y, xv, yv, penalties)}
    permutation = dm_torch.randperm(len(y), generator=dm_torch.Generator().manual_seed(161440))
    result['permuted'] = methods.fit_datamodel_path(x, y[permutation], xv, yv, penalties)
    result['permutation'] = permutation
    result['least_squares'] = least_squares_datamodel(x, y)
    result['intercept'] = y.mean(0)
    return result

def build_deletion_masks(train: dict, query: dict, responses: dict, methods) -> dict:
    """Freeze all selected and matched control sets before seeing refit outcomes."""
    query_ids = dm_torch.cat([dm_torch.nonzero(query['y'] == label).flatten()[:12] for label in (0, 1)]).sort().values
    pixel = dm_torch.nn.functional.normalize(train['x'][:, :64], dim=1)
    target_pixel = dm_torch.nn.functional.normalize(query['x'][:, :64], dim=1)
    pixel_scores = pixel @ target_pixel.T * dm_torch.where(train['y'][:, None] == query['y'][None], 1.0, -1.0)
    all_scores = [responses[a]['lasso']['selected_weights'] for a in FRACTIONS] + [pixel_scores]
    masks, target, budget_values, method_values, replicate, class_counts = ([], [], [], [], [], [])
    for method_index, scores in enumerate(all_scores):
        for position, q in enumerate(query_ids.tolist()):
            for budget in BUDGETS:
                selected = methods.select_supportive(scores[:, q], budget)
                seed = 162000 + 10000 * method_index + 100 * position + budget
                controls = methods.matched_random_removals(train['y'], selected, 16, seed)
                for rep, removed in enumerate(dm_torch.cat([selected[None], controls])):
                    mask = dm_torch.ones(len(train['y']), dtype=dm_torch.bool)
                    mask[removed] = False
                    masks.append(mask)
                    target.append(q)
                    budget_values.append(budget)
                    method_values.append(method_index)
                    replicate.append(rep - 1)
                    class_counts.append(dm_torch.bincount(train['y'][removed], minlength=2))
    return dict(
        masks=dm_torch.stack(masks),
        target=dm_torch.tensor(target),
        budget=dm_torch.tensor(budget_values),
        method=dm_torch.tensor(method_values),
        replicate=dm_torch.tensor(replicate),
        removed_class_counts=dm_torch.stack(class_counts),
        query_indices=query_ids,
        pixel_scores=pixel_scores,
    )

def prepare_study(train: dict, query: dict, designs: dict, methods, directory: dm_Path) -> dict:
    """Fit/validate datamodels and construct deletions; never fit test subsets."""
    directory.mkdir(parents=True, exist_ok=False)
    subset_fits, outputs, responses, learning = ({}, {}, {}, {})
    for fraction in FRACTIONS:
        fit = {name: refit_masks(train, designs[fraction][name]) for name in ('train', 'validation')}
        margins = {name: model_margins(value, query, methods) for name, value in fit.items()}
        x, xv = [designs[fraction][name].double() for name in ('train', 'validation')]
        y, yv = (margins['train'], margins['validation'])
        response = fit_response_models(x, y, xv, yv, methods)
        if fraction == 0.5:
            for count in (64, 128, 256, 512):
                learning[count] = fit_response_models(x[:count], y[:count], xv, yv, methods)
        subset_fits[fraction], outputs[fraction], responses[fraction] = (fit, margins, response)
    deletions = build_deletion_masks(train, query, responses, methods)
    result = dict(
        phase="FIT_VALIDATION_AND_DELETION_SELECTION_COMPLETE",
        designs=designs,
        subset_fits=subset_fits,
        margins=outputs,
        responses=responses,
        learning=learning,
        deletions=deletions,
        training_ids=train["ids"],
        query_ids=query["ids"],
        test_subset_responses_seen=False,
        counterfactual_responses_seen=False,
    )
    dm_torch.save(result, directory / 'prepared.pt')
    return result

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Before model fitting, forecast relative held-out performance of Lasso, least squares, mean-only and permuted-response controls.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    method_names = ['sample_subsets', 'correct_class_margins', 'fit_datamodel_path', 'select_supportive', 'matched_random_removals']

if MAIN:
    dm_methods = dm_SimpleNamespace(**{name: globals()[name] for name in method_names})

if MAIN:
    designs = make_designs(dm_methods)

if MAIN:
    NATIVE = dm_Path(dm_tempfile.mkdtemp(prefix='native-', dir=dm_OUTPUT)) / 'study'

if MAIN:
    dm_prepared = prepare_study(dm_train, query, designs, dm_methods, NATIVE)

if MAIN:
    print('3,456 classifier fits complete. All paths and deletion masks fixed; test responses still unseen.')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Inspect the validation path before opening the test responses

The left plot shows validation error relative to the mean-only baseline. The
middle plot shows the median number of nonzero coefficients; the right plot
shows which path points were selected. Bands describe variation across the 64
queries, not confidence intervals.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** at the validation minimum, will a typical query use fewer than half, roughly half, or nearly all 128 coefficients?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    dm_fig, dm_axes = dm_plt.subplots(1, 3, figsize=(14, 4))

if MAIN:
    path_fractions = dm_torch.logspace(0, -4, 16, dtype=DTYPE)

if MAIN:
    for fraction, color in zip(FRACTIONS, ('C0', 'C1', 'C2')):
        response = dm_prepared['responses'][fraction]
        path = response['lasso']
        yv = dm_prepared['margins'][fraction]['validation']
        baseline = (yv - response['intercept']).square().mean(0)
        ratio = path['validation_mse'] / baseline
        dm_axes[0].plot(path_fractions, ratio.median(1).values, color=color, label=f'α={fraction}')
        dm_axes[0].fill_between(path_fractions, ratio.quantile(0.1, dim=1), ratio.quantile(0.9, dim=1), color=color, alpha=0.15)
        dm_axes[1].plot(path_fractions, (path['weights'] != 0).sum(1).double().median(1).values, color=color)
        dm_axes[2].plot(range(16), dm_torch.bincount(path['selected'], minlength=16), 'o-', color=color)

if MAIN:
    dm_axes[0].axhline(1, color='0.5', linestyle=':', label='Mean-only baseline')

if MAIN:
    dm_axes[0].set(xscale='log', yscale='log', xlabel='λ / λ_max', ylabel='Validation MSE / baseline MSE')

if MAIN:
    dm_axes[0].legend(fontsize=8)

if MAIN:
    dm_axes[1].set(xscale='log', xlabel='λ / λ_max', ylabel='Median nonzero coefficients', ylim=(-3, 132))

if MAIN:
    dm_axes[2].set(xlabel='Selected path index (15 = weakest penalty)', ylabel='Number of queries', xticks=[0, 5, 10, 15])

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_validation_path')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_48_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
How sparse were the fits that validation picked?

<details><summary>Answer</summary>

The median counts are 126, 126 and 128 of 128 coefficients at the three fractions. Many queries select the weakest penalty. Lasso allows zeros, but a sparse fit doesn't have to predict well.

</details>

## 8️⃣ Open the held-out subset results

Now train the held-out models and evaluate the frozen choices. There is no
regularization selection in this function. It also performs the full-pool and
counterfactual fits; their masks have already been fixed.

The main signature result is a prediction made from membership alone, compared
with the margin obtained after actual retraining. We first subtract each query's
test mean from both axes for plotting. This visualization removes between-query
offsets; it does **not** change predictions or evaluation metrics. Without this
view, a pooled correlation could mostly reflect that some digits are always easy.

Watch the query coverage in this plot. Blue includes all 256 masks × 64 queries. Orange takes every 32nd point after flattening the same grid row by row. That shows only queries 0 and 32 for each mask. Use the next per-query plot to assess the control across all 64 queries.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def response_predictions(response: dict, masks: dm_Tensor) -> dict[str, dm_Tensor]:
    x = masks.double()
    predictions = {}
    for name in ('lasso', 'permuted'):
        model = response[name]
        predictions[name] = x @ model['selected_weights'] + model['selected_bias']
    model = response['least_squares']
    predictions['least_squares'] = x @ model['weights'] + model['bias']
    predictions['intercept'] = response['intercept'].expand(len(x), -1)
    return predictions

def dm_evaluate_study(prepared: dict, train: dict, query: dict, methods, directory: dm_Path) -> dict:
    """Retrain held-out subsets and frozen counterfactuals, with no model selection."""
    if prepared.get('phase') != 'FIT_VALIDATION_AND_DELETION_SELECTION_COMPLETE':
        raise ValueError('Complete all datamodel fitting and deletion selection before evaluation.')
    if prepared['training_ids'] != train['ids'] or prepared['query_ids'] != query['ids']:
        raise ValueError('Data row identity/order changed between preparation and evaluation.')
    if prepared['test_subset_responses_seen'] or prepared['counterfactual_responses_seen']:
        raise ValueError('The prepared experiment claims it already inspected evaluation outcomes.')
    tests, cross_fraction, learning_predictions = ({}, {}, {})
    for fraction in FRACTIONS:
        masks = prepared['designs'][fraction]['test']
        fit = refit_masks(train, masks)
        margin = model_margins(fit, query, methods)
        predictions = response_predictions(prepared['responses'][fraction], masks)
        tests[fraction] = dict(fit=fit, margin=margin, predictions=predictions)
        cross_fraction[fraction] = {source: response_predictions(prepared['responses'][source], masks)['lasso'] for source in FRACTIONS}
        if fraction == 0.5:
            for count, response in prepared['learning'].items():
                learning_predictions[count] = response_predictions(response, masks)
    base_fit = refit_masks(train, dm_torch.ones(1, len(train['y']), dtype=dm_torch.bool))
    base_margin = model_margins(base_fit, query, methods)[0]
    deletion = prepared['deletions']
    refits = refit_masks(train, deletion['masks'])
    all_margin = model_margins(refits, query, methods)
    rows = dm_torch.arange(len(all_margin))
    query_index = deletion['target']
    target_margin = all_margin[rows, query_index]
    prediction = []
    for fraction in FRACTIONS:
        weights = prepared['responses'][fraction]['lasso']['selected_weights']
        full_changes = -(~deletion['masks']).double() @ weights
        prediction.append(full_changes[rows, query_index])
    result = dict(
        phase="FROZEN_EVALUATION_COMPLETE",
        test=tests,
        cross_fraction=cross_fraction,
        learning_predictions=learning_predictions,
        base_fit=base_fit,
        base_margin=base_margin,
        counterfactual=dict(
            fit=refits,
            all_margin=all_margin,
            target_margin=target_margin,
            actual_change=target_margin - base_margin[query_index],
            predicted_change=dm_torch.stack(prediction, dim=1),
        ),
        selection_used_test_responses=False,
    )
    dm_torch.save(result, directory / 'evaluated.pt')
    return result

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Forecast the Lasso-versus-permuted identity-line scatter separately for each subset fraction.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    dm_evaluated = dm_evaluate_study(dm_prepared, dm_train, query, dm_methods, NATIVE)

if MAIN:
    dm_fig, dm_axes = dm_plt.subplots(1, 3, figsize=(13, 4))

if MAIN:
    for dm_ax, fraction in zip(dm_axes, FRACTIONS):
        result = dm_evaluated['test'][fraction]
        observed = result['margin']
        center = observed.mean(0)
        predicted = result['predictions']['lasso']
        xp, yp = ((predicted - center).flatten().numpy(), (observed - center).flatten().numpy())
        dm_ax.hexbin(xp, yp, gridsize=35, mincnt=1, cmap='Blues')
        control = (result['predictions']['permuted'] - center).flatten().numpy()
        dm_ax.scatter(control[::32], yp[::32], color='darkorange', alpha=0.2, s=7, label='Permuted responses')
        limits = [min(xp.min(), yp.min()), max(xp.max(), yp.max())]
        dm_ax.plot(limits, limits, 'k--', linewidth=1)
        dm_ax.set(xlabel='Predicted margin − query mean', ylabel='Retrained margin − query mean', title=f'α = {fraction}')

if MAIN:
    dm_axes[0].legend(fontsize=8)

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_heldout_predictions')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_51_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The blue density follows the identity line. For the two queries shown in orange, the permuted-response predictions cluster near the query means. How well does each method do on the other digits? The next plot gives every query its own $R^2$.

$$R_x^2=1-\frac{\sum_r(\widehat f_{rx}-f_{rx})^2}{\sum_r(f_{rx}-\overline f_x)^2}.$$

An $R^2$ near one means we predict the subset-dependent variation. Zero is the
test-mean baseline and negative values are possible. Our actual intercept-only
model uses a training mean, so it need not land exactly at zero.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** as the training fraction rises from a quarter to three quarters, will the worst query's $R^2$ rise, fall or stay flat?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    dm_fig, dm_axes = dm_plt.subplots(3, 1, figsize=(12, 8), sharex=True)

if MAIN:
    styles = {'lasso': ('C0', '-'), 'least_squares': ('C2', '--'), 'permuted': ('C1', '-'), 'intercept': ('0.5', ':')}

if MAIN:
    for dm_ax, fraction in zip(dm_axes, FRACTIONS):
        result = dm_evaluated['test'][fraction]
        observed = result['margin']
        for dm_name, prediction in result['predictions'].items():
            mse = (prediction - observed).square().mean(0)
            r2 = 1 - mse / observed.var(0, unbiased=False)
            color, linestyle = styles[dm_name]
            dm_ax.plot(r2, label=dm_name.replace('_', ' '), color=color, linestyle=linestyle, linewidth=1.4)
        dm_ax.set(ylabel='Per-query R²', title=f'α = {fraction}', ylim=(-0.09, 1.03))
        dm_ax.axhline(0, color='0.8', linewidth=0.7)

if MAIN:
    dm_axes[0].legend(ncol=4, fontsize=9)

if MAIN:
    dm_axes[-1].set_xlabel('Query index in fixed source order')

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_query_r2')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_53_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
How well did the least predictable query do?

<details><summary>Answer</summary>

The lowest $R^2$ is about 0.86, 0.94 and 0.98 across the three fractions. Least squares is competitive and sometimes slightly better. High predictive accuracy here gives us little evidence that the L1 penalty was essential.

</details>

### What did the extra training runs buy?

Keep the test set fixed and vary the number of subset/response pairs used for
regression. The left plot averages squared error over the same 64 queries and
256 held-out models. The middle panel shows selected Lasso density. The right panel shows the ratio of largest to smallest nonzero singular value of the centered design. We exclude the structural zero from fixed subset size. A large ratio warns that small changes in the responses can move the fit substantially.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** will held-out least-squares error fall at every step as we supply more subset models? Pay attention to the region around 128 fits for 128 coefficients.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    dm_counts = [64, 128, 256, 512, 1024]

if MAIN:
    observed = dm_evaluated['test'][0.5]['margin']

if MAIN:
    dm_fig, dm_axes = dm_plt.subplots(1, 3, figsize=(15, 4))

if MAIN:
    for dm_name, (color, linestyle) in styles.items():
        errors = []
        for count in dm_counts:
            predictions = dm_evaluated['test'][0.5]['predictions'] if count == 1024 else dm_evaluated['learning_predictions'][count]
            errors.append(float((predictions[dm_name] - observed).square().mean()))
        dm_axes[0].plot(dm_counts, errors, 'o', linestyle=linestyle, color=color, label=dm_name.replace('_', ' '))

if MAIN:
    densities = []

if MAIN:
    for count in dm_counts:
        response = dm_prepared['responses'][0.5] if count == 1024 else dm_prepared['learning'][count]
        densities.append((response['lasso']['selected_weights'] != 0).sum(0).double())

if MAIN:
    densities = dm_torch.stack(densities)

if MAIN:
    dm_axes[1].plot(dm_counts, densities.median(1).values, 'o-', label='Median query')

if MAIN:
    dm_axes[1].fill_between(dm_counts, densities.min(1).values, densities.max(1).values, alpha=0.15, label='All-query range')

if MAIN:
    dm_axes[0].set(xscale='log', yscale='log', xlabel='Subset models used for regression', ylabel='Held-out margin MSE')

if MAIN:
    dm_axes[1].set(xscale='log', xlabel='Subset models used for regression', ylabel='Selected nonzero coefficients', ylim=(-3, 132))

if MAIN:
    condition_numbers = []

if MAIN:
    design = dm_prepared['designs'][0.5]['train'].double()

if MAIN:
    for count in dm_counts:
        singular_values = dm_torch.linalg.svdvals(design[:count] - design[:count].mean(0))
        nonzero = singular_values[singular_values > 1e-10]
        condition_numbers.append(float(nonzero.max() / nonzero.min()))

if MAIN:
    dm_axes[2].plot(dm_counts, condition_numbers, 'o-', color='C3')

if MAIN:
    dm_axes[2].set(xscale='log', yscale='log', xlabel='Subset models used for regression', ylabel='Nonzero singular-value condition number')

if MAIN:
    for dm_ax in dm_axes:
        dm_ax.set_xticks(dm_counts, [str(c) for c in dm_counts])

if MAIN:
    for dm_ax in dm_axes[:2]:
        dm_ax.legend(fontsize=8)

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_sample_complexity')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_55_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What happens near 128 training models?

<details><summary>Answer</summary>

Least-squares error spikes. The condition number rises to about 218 there, compared with about 5.4 at 256 models. An accurate solver can still amplify variation that the linear model cannot fit.

</details>

### Change the subset size

Apply every fitted datamodel to every test subset size. Diagonal cells use the
same sampling fraction for fitting and testing. Off-diagonal cells change the
distribution of training sets. The regressor receives the new membership mask,
but was never trained on that cardinality.

The difference is large: the datamodel fitted at $\alpha=0.25$ has MSE about
0.015 on its own test distribution and 0.344 on size-96 subsets. The coefficient
offset ambiguity explains why same-size success alone cannot establish a
unique extension to other sizes. Nonlinearity of the learning algorithm creates
another reason for the extension to fail.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cross_mse = dm_torch.tensor([[float((dm_evaluated['cross_fraction'][target][source] - dm_evaluated['test'][target]['margin']).square().mean()) for target in FRACTIONS] for source in FRACTIONS])

if MAIN:
    dm_fig, dm_ax = dm_plt.subplots(figsize=(7, 5))

from matplotlib.colors import LogNorm

if MAIN:
    heat = dm_ax.imshow(cross_mse, cmap='magma_r', norm=LogNorm(vmin=float(cross_mse.min()), vmax=float(cross_mse.max())))

if MAIN:
    for dm_row in range(3):
        for dm_col in range(3):
            dm_ax.text(dm_col, dm_row, f'{cross_mse[dm_row, dm_col]:.4f}', ha='center', va='center', color='white' if cross_mse[dm_row, dm_col] > 0.01 else 'black')

if MAIN:
    dm_ax.set(xticks=range(3), xticklabels=FRACTIONS, yticks=range(3), yticklabels=FRACTIONS, xlabel='Test subset fraction', ylabel='Fitted subset fraction', title='Actual held-out margin MSE')

if MAIN:
    dm_fig.colorbar(heat, ax=dm_ax, label='MSE (log color scale)')

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_cross_fraction')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_57_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 9️⃣ Read coefficients as images, then confront them with retraining

The following gallery always uses the first two source-ordered queries of each
class. The datamodel fraction is 0.5. Compare its two largest and two smallest
coefficients with the two closest signed pixel neighbors. The score is relative
to the query's **correct-class margin**, not a universal value of the image.

Coefficients and pixel similarity can highlight different aspects of the same
task. A visually familiar image can be redundant; an opposing example can be
important because it constrains the decision boundary. The gallery suggests
hypotheses. The deletion experiment below tests them.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Forecast the coefficient sign for same-class and opposite-class images; explain a plausible counterexample.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    dm_gallery = dm_torch.cat([dm_torch.nonzero(query['y'] == label).flatten()[:2] for label in (0, 1)]).sort().values

if MAIN:
    weights = dm_prepared['responses'][0.5]['lasso']['selected_weights']

if MAIN:
    dm_fig, dm_axes = dm_plt.subplots(4, 7, figsize=(14, 9))

if MAIN:
    for dm_row, q in enumerate(dm_gallery.tolist()):
        w = weights[:, q]
        high = dm_torch.argsort(w, descending=True, stable=True)[:2]
        low = dm_torch.argsort(w, stable=True)[:2]
        close = dm_torch.argsort(dm_prepared['deletions']['pixel_scores'][:, q], descending=True, stable=True)[:2]
        dm_axes[dm_row, 0].imshow(query['images'][q], cmap='gray_r', vmin=0, vmax=1)
        dm_axes[dm_row, 0].set_title(f"Query: {query['digit'][q].item()}", fontsize=10)
        dm_axes[dm_row, 0].set_xlabel(query['ids'][q], fontsize=7)
        for dm_col, (dm_index, role) in enumerate(zip([*high, *low, *close], ['Support', 'Support', 'Oppose', 'Oppose', 'Pixel', 'Pixel']), start=1):
            dm_axes[dm_row, dm_col].imshow(dm_train['images'][dm_index], cmap='gray_r', vmin=0, vmax=1)
            dm_axes[dm_row, dm_col].set_title(f"{role}: {dm_train['digit'][dm_index].item()}\nw = {w[dm_index]:+.3f}", fontsize=9)
            dm_axes[dm_row, dm_col].set_xlabel(dm_train['ids'][dm_index], fontsize=7)

if MAIN:
    for dm_ax in dm_axes.flat:
        dm_ax.set_xticks([])
        dm_ax.set_yticks([])

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_coefficient_gallery')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_59_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Similarity between target-specific datamodels

Use your centered-weight cosine function to compare the queries' directions in
training-image space. For readability, the figure orders queries by their source
label; that display order changes no fit. The control independently shuffles
the training-image coordinates in each target's weight vector, preserving its
values while destroying correspondence between image identities.

This is an exploratory representation, not evidence of duplicate images or
train/test leakage. Those claims would require inspecting the images and
checking provenance, as we did for exact pixel duplicates at the start.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict how independent coefficient shuffles affect target-direction similarity.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    ordered = dm_torch.argsort(query['y'], stable=True)

if MAIN:
    weights = dm_prepared['responses'][0.5]['lasso']['selected_weights']

if MAIN:
    shuffled_weights = weights.clone()

if MAIN:
    generator = dm_torch.Generator().manual_seed(161771)

if MAIN:
    for q in range(weights.shape[1]):
        shuffled_weights[:, q] = weights[dm_torch.randperm(len(weights), generator=generator), q]

if MAIN:
    dm_fig, dm_axes = dm_plt.subplots(1, 2, figsize=(10, 4.5))

if MAIN:
    for dm_ax, current, dm_title in zip(dm_axes, [weights, shuffled_weights], ['Datamodel directions', 'Independent coordinate shuffle']):
        similarity = centered_weight_similarity(current)[ordered][:, ordered]
        heat = dm_ax.imshow(similarity, cmap='RdBu_r', vmin=-1, vmax=1)
        dm_ax.axvline(31.5, color='0.3', linewidth=0.8)
        dm_ax.axhline(31.5, color='0.3', linewidth=0.8)
        dm_ax.set(title=dm_title, xlabel='Queries: 32 threes, then 32 eights', ylabel='Query')
        dm_fig.colorbar(heat, ax=dm_ax, fraction=0.046, pad=0.04, label='Centered cosine')

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_similarity')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_61_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Did removing supportive images actually hurt the margin?

For each method and budget, the solid line is the mean observed margin change
across the 24 fixed queries. The dashed line is the datamodel prediction. The
gray band spans the sixteen matched-random replicate means; it is not a
confidence interval. The pixel baseline's predictions use the $\alpha=0.5$
datamodel for the images selected by pixel similarity.

All curves begin at zero for removing nothing. Negative means the correct-class
margin became smaller. The original full-pool classifier gets all 64 queries
right, so a later negative margin is an actual correct-to-incorrect transition.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict observed deletion-margin changes relative to class-matched random removal and pixel similarity; separate ranking from calibration.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    deletions = dm_prepared['deletions']

if MAIN:
    counterfactual = dm_evaluated['counterfactual']

if MAIN:
    method_labels = ['Datamodel α=.25', 'Datamodel α=.5', 'Datamodel α=.75', 'Pixel similarity']

if MAIN:
    dm_fig, dm_axes = dm_plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)

if MAIN:
    for method_index, (dm_ax, dm_label) in enumerate(zip(dm_axes.flat, method_labels)):
        actual, prediction, low, high, average = ([0.0], [0.0], [0.0], [0.0], [0.0])
        for budget in BUDGETS:
            scope = (deletions['method'] == method_index) & (deletions['budget'] == budget)
            dm_chosen = scope & (deletions['replicate'] == -1)
            actual.append(float(counterfactual['actual_change'][dm_chosen].mean()))
            prediction.append(float(counterfactual['predicted_change'][dm_chosen, method_index if method_index < 3 else 1].mean()))
            controls = dm_torch.stack([counterfactual['actual_change'][scope & (deletions['replicate'] == rep)].mean() for rep in range(16)])
            low.append(float(controls.min()))
            high.append(float(controls.max()))
            average.append(float(controls.mean()))
        dm_budgets = [0, *BUDGETS]
        dm_ax.plot(dm_budgets, actual, 'o-', label='Actual selected deletion')
        dm_ax.plot(dm_budgets, prediction, 's--', label='Datamodel prediction')
        dm_ax.plot(dm_budgets, average, color='0.5', label='Matched random mean')
        dm_ax.fill_between(dm_budgets, low, high, color='0.5', alpha=0.2, label='16 random replicate means')
        dm_ax.set(title=dm_label, xlabel='Images removed', ylabel='Mean correct-margin change')

if MAIN:
    dm_axes[0, 0].legend(fontsize=8)

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_deletion_curves')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_63_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The rankings find consequential images, but calibration depends strongly on the
fitted fraction. At budget 32 the $\alpha=0.25$ datamodel predicts a mean change
of about −3.52; actual retraining gives −1.68. For $\alpha=0.75$, the prediction
is −1.15 and the observed change is −1.62. Neither sign of error should be hidden.

At the same budget, the three datamodel rankings flip 4, 3 and 3 of the 24 fixed
queries; pixel similarity flips 3. A flipped query supplies a tested upper bound
on its minimum deletion support. We did not search all subsets, so this is not
an exact minimum, and it is not a theorem about unseen queries or models.

The next plot keeps all 24 query outcomes visible at the largest prescribed
budget. Some averaged effects conceal a much more fragile individual prediction.
The shaded flip-count control spans all four methods and sixteen random
replicates: no random cohort flips a query at budgets 2, 8 or 16, while
the budget-32 cohorts flip between zero and one of the 24 queries.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Forecast whether a large deletion preserves single-image additivity across subset fractions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    dm_fig, dm_axes = dm_plt.subplots(1, 2, figsize=(13, 4.5))

if MAIN:
    for method_index, dm_label in enumerate(method_labels):
        dm_chosen = (deletions['method'] == method_index) & (deletions['budget'] == 32) & (deletions['replicate'] == -1)
        targets = deletions['target'][dm_chosen]
        dm_axes[0].plot(range(len(targets)), counterfactual['target_margin'][dm_chosen], 'o-', markersize=3, label=dm_label)
        flips = []
        for budget in BUDGETS:
            dm_selected = (deletions['method'] == method_index) & (deletions['budget'] == budget) & (deletions['replicate'] == -1)
            flips.append(int((counterfactual['target_margin'][dm_selected] < 0).sum()))
        dm_axes[1].plot([0, *BUDGETS], [0, *flips], 'o-', label=dm_label)

if MAIN:
    dm_axes[0].plot(range(24), dm_evaluated['base_margin'][deletions['query_indices']], 'k:', label='Full pool')

if MAIN:
    dm_axes[0].axhline(0, color='crimson', linewidth=1)

if MAIN:
    dm_axes[0].set(xlabel='Fixed intervention-query position', ylabel='Actual retrained margin', title='Remove 32 images')

if MAIN:
    random_low, random_high = ([0], [0])

if MAIN:
    for budget in BUDGETS:
        dm_counts = []
        for method_index in range(4):
            for dm_replicate in range(16):
                dm_selected = (deletions['method'] == method_index) & (deletions['budget'] == budget) & (deletions['replicate'] == dm_replicate)
                dm_counts.append(int((counterfactual['target_margin'][dm_selected] < 0).sum()))
        random_low.append(min(dm_counts))
        random_high.append(max(dm_counts))

if MAIN:
    dm_axes[1].fill_between([0, *BUDGETS], random_low, random_high, color='0.5', alpha=0.25, label='Matched random: all method/seed counts')

if MAIN:
    dm_axes[1].legend(fontsize=7, loc='upper left')

if MAIN:
    dm_axes[1].set(xlabel='Images removed', ylabel='Correct → incorrect queries (of 24)', yticks=range(0, 6))

if MAIN:
    dm_axes[0].legend(fontsize=7, ncol=2)

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_individual_flips')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_65_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Try It Yourself — choose a query and retrain its counterfactual

Change `QUERY_INDEX`, `SUBSET_FRACTION` or `REMOVAL_BUDGET`. The function fits a
full-pool base model, your selected deletion and sixteen class-matched random
deletions from scratch. It shows a query image, the removed images and the
observed margin changes. The vertical line is the datamodel's predicted change.

Try a query whose margin stayed positive in the reference study, then one close
to the decision boundary. Compare the two fractions that over- and underpredicted
the average effect. These explorations are additional experiments; they do not
replace any point in the frozen reference study.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def deletion_play(prepared: dict, train: dict, query: dict, methods, query_index: int=0, fraction: float=0.5, budget: int=8) -> dict:
    """An editable intervention: base, selected deletion and sixteen random refits."""
    if not 0 <= query_index < len(query['y']) or fraction not in FRACTIONS:
        raise ValueError('Choose an available query and fitted subsampling fraction.')
    weights = prepared['responses'][fraction]['lasso']['selected_weights'][:, query_index]
    selected = methods.select_supportive(weights, budget)
    controls = methods.matched_random_removals(train['y'], selected, 16, 163001)
    removals = dm_torch.cat([selected[None], controls])
    masks = dm_torch.ones(18, len(train['y']), dtype=dm_torch.bool)
    for i, removed in enumerate(removals, start=1):
        masks[i, removed] = False
    fit = refit_masks(train, masks)
    margin = model_margins(fit, query, methods)[:, query_index]
    prediction = -(~masks).double() @ weights
    return dict(query_index=query_index, fraction=fraction, budget=budget, removals=removals, masks=masks, fit=fit, margin=margin, actual_change=margin - margin[0], predicted_change=prediction)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Choose the query and budget before seeing its retrained result; predict the selected-versus-random signed margin contrast.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    QUERY_INDEX = 0

if MAIN:
    SUBSET_FRACTION = 0.5

if MAIN:
    REMOVAL_BUDGET = 8

if MAIN:
    dm_play = deletion_play(dm_prepared, dm_train, query, dm_methods, QUERY_INDEX, SUBSET_FRACTION, REMOVAL_BUDGET)

if MAIN:
    dm_torch.save(dm_play, NATIVE / 'play.pt')

if MAIN:
    dm_fig = dm_plt.figure(figsize=(12, 6.5))

if MAIN:
    grid = dm_fig.add_gridspec(2, 2, height_ratios=[1, 1.25])

if MAIN:
    ax_query = dm_fig.add_subplot(grid[0, 0])

if MAIN:
    ax_query.imshow(query['images'][QUERY_INDEX], cmap='gray_r', vmin=0, vmax=1)

if MAIN:
    ax_query.set_title(f"Query {QUERY_INDEX}: digit {query['digit'][QUERY_INDEX].item()} | base margin {dm_play['margin'][0]:.3f}")

if MAIN:
    ax_query.axis('off')

if MAIN:
    ax_changes = dm_fig.add_subplot(grid[0, 1])

if MAIN:
    ax_changes.scatter(dm_play['actual_change'][2:], dm_np.arange(16), color='0.5', s=20, label='Matched random refits')

if MAIN:
    ax_changes.axvline(float(dm_play['actual_change'][1]), label='Selected deletion: actual', color='C0')

if MAIN:
    ax_changes.axvline(float(dm_play['predicted_change'][1]), label='Selected deletion: prediction', color='C1', linestyle='--')

if MAIN:
    ax_changes.axvline(0, color='0.8', linewidth=0.7)

if MAIN:
    ax_changes.set(xlabel='Correct-margin change', ylabel='Random replicate', yticks=[0, 5, 10, 15])

if MAIN:
    ax_changes.legend(fontsize=7)

if MAIN:
    removed = dm_play['removals'][0]

if MAIN:
    columns = min(8, max(1, len(removed)))

if MAIN:
    dm_rows = dm_math.ceil(max(1, len(removed)) / columns)

if MAIN:
    image_grid = grid[1, :].subgridspec(dm_rows, columns)

if MAIN:
    for dm_position in range(dm_rows * columns):
        dm_ax = dm_fig.add_subplot(image_grid[dm_position // columns, dm_position % columns])
        if dm_position < len(removed):
            dm_i = removed[dm_position]
            dm_ax.imshow(dm_train['images'][dm_i], cmap='gray_r', vmin=0, vmax=1)
            dm_ax.set_title(f"{dm_train['digit'][dm_i].item()} | {dm_train['ids'][dm_i].split(':')[-1]}", fontsize=8)
        dm_ax.axis('off')

if MAIN:
    dm_show_figure(dm_fig, 'datamodel_real_play')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dm_68_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Interpreting the result

You have predicted a real classifier's output using only the identities of its
training images. Accurate held-out-subset prediction survives a per-query check,
and permuting the mask/response association destroys it. The training outputs,
not a report or precomputed explanation, supplied the supervision.

You also found an important boundary. Predictions learned at one subset size do
not automatically carry over to another. The same coefficient ranking can
identify damaging deletions while its predicted effect size is wrong. Actual
retraining, class-matched controls and the offset derivation let you distinguish
these claims.

## Limitations and further investigations

- The base learner is a small deterministic convex classifier. The paper studies
  stochastic deep networks and expected outputs across training randomness.
  This lesson does not reproduce that noise floor, architecture or data scale.
- The 64 query images are held out from classifier fitting. They are deliberately
  present as datamodel targets; the 256 test **subsets** per fraction are the
  unseen inputs used for our central predictive evaluation.
- Most selected coefficient vectors are dense. Lasso and least squares are
  close here, and many validation choices hit the weakest tested penalty.
- Deletion rankings and their controls test particular subsets. An observed flip
  bounds the minimum support from above; it does not find a globally minimal set.
- Coefficient similarity is exploratory. It does not establish duplicate data,
  semantic equivalence, universal example value or an exact Shapley allocation.

For anomaly hunting, start with the worst per-query held-out prediction. Inspect
its image and the masks with large errors. Then compare two deletion sets with
similar predicted changes and different actual outcomes. Is class composition
enough to explain the difference? What additional interaction would a linear
datamodel need to represent it?

## Reading

- [Ilyas et al. (2022), Datamodels: Understanding Predictions with Data and Data with Predictions](https://proceedings.mlr.press/v162/ilyas22a.html).
  Sections 1–3 give the framework, fixed-size sampling and sparse regression;
  section 4 tests data counterfactuals. The linked PDF retains an earlier title.
- [The authors' Datamodels implementation](https://github.com/MadryLab/datamodels).
  Its separation between subset training and regression is useful when scaling
  beyond the CPU-sized experiment here.
- [16.10 Influence Functions and TracIn](../part10_influence_tracin/16.10_Influence_Functions_and_TracIn_exercises.ipynb).
  Compare the estimands: local upweight derivatives, checkpoint gradient
  agreement, and a learned predictor of complete subset retraining outcomes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from chapter16_shapley_attribution_baselines.exercises.part10_datamodels.datamodel_study import reference_checks as dm_reference_checks

if MAIN:
    references = dm_reference_checks(data, dm_prepared, dm_evaluated)

if MAIN:
    print('Independent classifier and Lasso checks passed. All native fits and figures are saved.')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

Each cell of the transfer matrix averages over all 64 queries. Choose a query
index `q` from 0 to 63. In a new cell, set `q` and copy the `cross_mse` assignment
from **Change the subset size**. Call the result `query_mse` and replace
`.square().mean()` with `.square().mean(0)[q]`. Axis 0 runs over the 256 held-out
subsets, so `[q]` picks out one query's mean squared error. Print `query_mse` and
compare two fitted fractions (rows) at the same test fraction (column).

For an exploratory check in **Try It Yourself**, set `QUERY_INDEX = q`, keep
`REMOVAL_BUDGET` fixed and run the cell once for each fitted `SUBSET_FRACTION`.
Compare the selected deletions with the matched random ones and each predicted
margin change with the observed one. Which held up better across the two fits,
the ranking of influential images or the size of the effect? Give one number
from a held-out subset comparison and one from
retraining after deletion. Explain why the 64 query images count as supervision
for the datamodel even though the classifiers never train on them.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Dataset Cartography: read training histories
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## [16.11] Dataset Cartography

## Introduction

**Can a model's learning history tell you which training examples to keep?**

Suppose two handwritten digits both receive the correct answer after training.
One was recognized almost immediately. The other spent ten epochs looking like
a different digit before the model learned it. Final accuracy treats them alike.
A **data map** puts their learning histories back into the picture.

In these exercises you will make this map yourself, follow particular images
across training, and use the map to choose training data. Then you will train
fresh models to find out whether your choices helped. You will also inject a
known set of label errors and investigate how reliably the map finds them.

### Original study goals

1. **Coordinates from learning histories.** Track stable example IDs, compute
   assigned-label confidence, temporal variability and correctness, and derive
   the curved boundary of a data map.
2. **Map a real training run.** Implement the logging loop; compare seeds,
   architectures, logging times, label errors and training windows. Inspect the
   images behind the points instead of treating region names as ground truth.
3. **Choose data, then retrain.** Compare map regions with uniform and
   class-matched random subsets; separate data-selection effects from class
   coverage and optimizer-update budgets.

You should be comfortable with minibatch training and PyTorch autograd from
original ARENA [0.3 Optimization](../../../chapter0_fundamentals/exercises/part3_optimization/0.3_Optimization_exercises.ipynb).
[16.10 Influence and TracIn](../part10_influence_tracin/16.10_Influence_Functions_and_TracIn_exercises.ipynb) and
Part 1 (Datamodels) of this lesson ask related questions about
training data. Here we begin with the history of one training run rather than
an optimum derivative or a regression across many subsets.

Allow **4–6 hours** for the implementations, explanations and experiments.
The complete reference experiment runs on CPU. Its speed comes from training
small independent networks together, with no shared parameters or cached fits.
The first run downloads a small public dataset; subsequent runs check the same
source bytes locally.

## Setup
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from pathlib import Path as cart_Path

from types import SimpleNamespace as cart_SimpleNamespace

import json as cart_json

import math as cart_math

import os as cart_os

import sys as cart_sys

import tempfile as cart_tempfile

import numpy as cart_np

import torch as cart_torch

from torch import Tensor as cart_Tensor

import torch.nn.functional as F

import matplotlib.pyplot as cart_plt

from IPython import get_ipython as cart_get_ipython

if MAIN:
    if cart_get_ipython() is not None:
        cart_get_ipython().run_line_magic('matplotlib', 'inline')

if MAIN:
    cart_ROOT = next((p for p in [cart_Path.cwd(), *cart_Path.cwd().parents] if (p / 'chapter16_shapley_attribution_baselines').exists()))

if MAIN:
    if str(cart_ROOT) not in cart_sys.path:
        cart_sys.path.insert(0, str(cart_ROOT))

from chapter16_shapley_attribution_baselines.exercises.part11_dataset_cartography import cartography_methods_tests as cart_tests

from chapter16_shapley_attribution_baselines.exercises.part11_dataset_cartography.cartography_data import load_training, load_evaluation, data_manifest as cart_data_manifest

from chapter16_shapley_attribution_baselines.exercises.part11_dataset_cartography.cartography_study import reference_checks as cart_reference_checks

if MAIN:
    cart_torch.set_num_threads(4)

if MAIN:
    cart_torch.use_deterministic_algorithms(True)

if MAIN:
    cart_OUTPUT = cart_Path(cart_os.environ.get('ARENA_CARTOGRAPHY_OUTPUT_DIRECTORY', '/tmp/arena16_11_cartography'))

if MAIN:
    cart_OUTPUT.mkdir(parents=True, exist_ok=True)

if MAIN:
    cart_plt.rcParams.update({'figure.figsize': (10, 4), 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})

def cart_show_figure(figure, name):
    figure.savefig(cart_OUTPUT / f'{name}.png', dpi=145, bbox_inches='tight')
    cart_plt.show()
    cart_plt.close(figure)

if MAIN:
    assert cart_data_manifest() == cart_json.loads((cart_ROOT / 'chapter16_shapley_attribution_baselines/exercises/part11_dataset_cartography/data_manifest.json').read_text())

if MAIN:
    cart_train = load_training()

if MAIN:
    print(f"Training pool: {len(cart_train['ids'])} images; 300 per digit; 300 known injected label errors.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### A label is an assertion you can inspect

The source contains 8×8 images of ten handwritten digits. We use 3,000 images
from the original training file, chosen before fitting any model. The remaining
823 images form a same-source holdout. The original 1,797-image test file comes
from separate writers. No exact pixel duplicates cross either training/holdout
boundary. Individual writer IDs are unavailable, so the same-source holdout is
not guaranteed to contain different writers.

For the noise experiment, we change exactly 30 labels per class to the next
class modulo ten. The original images stay fixed. This is deliberately created
noise, with a known answer to the diagnosis exercise. It does not establish that
an untouched source example has an annotation error.

Look at the images below. For each changed label, predict what will happen to
the probability of its **assigned** label during training.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(2, 5, figsize=(11, 4.6))

if MAIN:
    for cart_position, cart_ax in enumerate(cart_axes.flat):
        indices = cart_torch.where((cart_train['y'] == cart_position) & cart_train['changed'])[0]
        cart_index = int(indices[0])
        cart_ax.imshow(cart_train['x'][cart_index].reshape(8, 8), cmap='gray_r', vmin=0, vmax=1)
        cart_ax.set_title(f"Original {cart_position} → assigned {int(cart_train['noisy_y'][cart_index])}", fontsize=10)
        cart_ax.set_xlabel(cart_train['ids'][cart_index], fontsize=8)
        cart_ax.set_xticks([])
        cart_ax.set_yticks([])

if MAIN:
    cart_fig.suptitle('The same pixels, with a controlled label change', y=1.03)

if MAIN:
    cart_fig.tight_layout()

if MAIN:
    cart_show_figure(cart_fig, 'cartography_images')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_3_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 1️⃣ Turn a learning history into coordinates

For example $i$, let $p_{e,i}$ be the probability assigned to its dataset label
at epoch $e$. The label may be wrong. This is **not** the maximum probability
among classes. A network that confidently calls a mislabeled “3” an “8” can
have a high maximum probability and a very low assigned-label probability.

Our three coordinates are

$$\mu_i=\frac{1}{E}\sum_{e=1}^E p_{e,i},\qquad
\sigma_i=\sqrt{\frac{1}{E}\sum_{e=1}^E(p_{e,i}-\mu_i)^2},\qquad
c_i=\frac{1}{E}\sum_{e=1}^E\mathbf{1}[\arg\max_k z_{e,i,k}=y_i].$$

Confidence is $\mu$, variability is $\sigma$, and correctness is $c$. The data
map places variability horizontally and confidence vertically; color represents
correctness. These summaries discard temporal order. A steadily improving
example can have the same coordinates as an example that repeatedly flips.

Before computing them, we need to make sure that row 17 at one epoch still
means the same image at the next epoch. Minibatch shuffling makes this easy to
get wrong without producing an obvious tensor-shape error.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - restore example identity after shuffling

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`logits` has shape `[models, examples, classes]`. Each corresponding row of
`visited_ids` is a permutation of canonical IDs `0, ..., N-1`. Return logits in
canonical order. Reject duplicates, missing IDs and shape mismatches. Different
models may visit examples in different orders.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict how permuting visitation order affects raw versus ID-aligned histories.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def align_epoch(logits: cart_Tensor, visited_ids: cart_Tensor) -> cart_Tensor:
#     """Restore B × N × C logits to canonical integer IDs 0 through N-1."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def align_epoch(logits: cart_Tensor, visited_ids: cart_Tensor) -> cart_Tensor:
    """Restore B × N × C logits to canonical integer IDs 0 through N-1."""
    if logits.ndim != 3 or visited_ids.shape != logits.shape[:2]:
        raise ValueError('Expected one visited ID per model and example.')
    expected = cart_torch.arange(logits.shape[1], device=visited_ids.device)
    if not cart_torch.equal(visited_ids.sort(dim=1).values, expected.expand_as(visited_ids)):
        raise ValueError('Every epoch must visit each ID exactly once; check missing/duplicate IDs.')
    return logits.gather(1, visited_ids.argsort(dim=1)[..., None].expand_as(logits))
# END SOLUTION

if MAIN:
    cart_tests.test_align_epoch(align_epoch)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

Sort the IDs, check that the sorted values equal `arange(N)`, then use the
sorting indices to gather the class vectors. Sorting the logits themselves
would destroy the labels' meaning.

</details>

<details>
<summary>Expected output</summary>

The shuffled example with canonical ID 2 returns to row 2 for both models.
Duplicate or missing visits raise an informative error. A passing shape check
alone would not catch the identity bug.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compute confidence, variability and correctness

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement the assigned-label probability and the three map statistics.
The full logit tensor has shape `[epochs, models, examples, classes]`; labels
have shape `[models, examples]`. Preserve model and example axes. Use population
standard deviation and the first class index for an argmax tie.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def gold_probabilities(logits: cart_Tensor, labels: cart_Tensor) -> cart_Tensor:
#     """Gather the assigned label, preserving any leading epoch dimension."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def gold_probabilities(logits: cart_Tensor, labels: cart_Tensor) -> cart_Tensor:
    """Gather the assigned label, preserving any leading epoch dimension."""
    probabilities = logits.softmax(dim=-1)
    indices = labels.expand(logits.shape[:-1]).unsqueeze(-1)
    return probabilities.gather(-1, indices).squeeze(-1)
# END SOLUTION

if MAIN:
    cart_tests.test_gold_probabilities(gold_probabilities)

# EXERCISE
# def training_statistics(logits: cart_Tensor, labels: cart_Tensor) -> dict[str, cart_Tensor]:
#     """Reduce E × B × N × C over epochs only; variability uses population SD."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def training_statistics(logits: cart_Tensor, labels: cart_Tensor) -> dict[str, cart_Tensor]:
    """Reduce E × B × N × C over epochs only; variability uses population SD."""
    if logits.ndim != 4 or logits.shape[0] == 0 or labels.shape != logits.shape[1:3]:
        raise ValueError('Use nonempty epoch/model/example/class logits and model/example labels.')
    probabilities = gold_probabilities(logits, labels)
    return dict(confidence=probabilities.mean(dim=0), variability=probabilities.std(dim=0, correction=0), correctness=(logits.argmax(dim=-1) == labels).float().mean(dim=0))
# END SOLUTION

if MAIN:
    cart_tests.test_training_statistics(training_statistics)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

Apply softmax over the last axis, gather labels, then reduce over axis zero.
PyTorch's default standard-deviation correction is one; the paper divides by
`E`, so use `correction=0`. A one-epoch map must have variability zero.

</details>

<details>
<summary>Expected output</summary>

The history `[0.1, 0.5, 0.9]` has confidence 0.5 and variability about 0.327.
A constant history has zero variability. The tests distinguish assigned-label
probability from top-class probability and check ties and a one-epoch window.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Why does the map have a curved edge?

For any $p\in[0,1]$, $p^2\le p$. Apply this inequality to every epoch and take
the mean. What upper bound does it give on $\sigma^2$? What kinds of learning
histories approach the boundary?

<details><summary>Help - expand the variance</summary>

Write $\sigma^2=E[p^2]-E[p]^2$. Here $E[\cdot]$ is an average over the recorded
epochs, not an expectation over independently trained models.

</details>

<details><summary>Solution - variance bound</summary>

$$\sigma^2\le\mu-\mu^2=\mu(1-\mu).$$

Equality requires probabilities to be zero or one at every recorded epoch.
The boundary is therefore a mathematical property of bounded probabilities;
it is not evidence for three natural species of training examples. In particular,
large variability requires confidence away from both zero and one.

</details>

### Try It Yourself - change a learning history

Try a smooth rise, alternating extremes and a constant sequence. Use probabilities strictly between zero and one. Where will the map point move if you reverse exactly the same values?

The dashed line is a constant history at the same mean. On the right its variability is zero, so look on the vertical axis if the legend obscures the point. These are probability fixtures you can edit.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict the largest possible variability at fixed mean and a history that approaches it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    history = cart_torch.tensor([0.05, 0.08, 0.16, 0.32, 0.55, 0.73, 0.87, 0.95])

if MAIN:
    assert ((history > 0) & (history < 1)).all(), 'Keep fixture probabilities strictly between zero and one.'

if MAIN:
    curves = {'Your history': history, 'Reversed': history.flip(0), 'Constant mean': history.mean().expand_as(history)}

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(1, 2, figsize=(10, 4))

if MAIN:
    for cart_name, cart_values in curves.items():
        logits = cart_torch.stack([cart_values.log(), (1 - cart_values).log()], dim=-1)[:, None, None]
        point = training_statistics(logits, cart_torch.zeros(1, 1, dtype=cart_torch.long))
        cart_axes[0].plot(range(1, len(cart_values) + 1), cart_values, 'o--' if cart_name == 'Constant mean' else 'o-', label=cart_name)
        cart_axes[1].scatter(point['variability'], point['confidence'], s=110 if cart_name == 'Your history' else 40, label=cart_name, alpha=0.8)

if MAIN:
    mu = cart_torch.linspace(0, 1, 401)

if MAIN:
    cart_axes[1].plot(cart_torch.sqrt(mu * (1 - mu)), mu, color='gray', label='Feasible boundary')

if MAIN:
    cart_axes[0].set(xlabel='Epoch', ylabel='Assigned-label probability', ylim=(-0.03, 1.03))

if MAIN:
    cart_axes[1].set(xlabel='Variability (population SD)', ylabel='Confidence', xlim=(-0.02, 0.52), ylim=(-0.03, 1.03))

if MAIN:
    for cart_ax in cart_axes:
        cart_ax.legend(fontsize=9)

if MAIN:
    cart_fig.tight_layout()

if MAIN:
    cart_show_figure(cart_fig, 'cartography_trajectory_play')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_12_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 2️⃣ Make the map from actual training

We will train a 64 → 64 → 10 ReLU network with ordinary minibatch SGD. Each
independent run has its own parameters, random generator, initialization and
epoch permutation. The extra leading dimension below simply schedules several
runs together. There is no ensembling of predictions during training.

The optimizer uses learning rate 0.05, momentum 0.9 and weight decay 0.0001 on
all parameters, including biases. We train for 30 epochs with batches of 128,
including the final partial batch. There is no dropout, augmentation, early
stopping, tuned checkpoint or learned input normalization.

The initialization helper below provides the small architecture's parameters.
The two central operations—forward computation and training/logging—are yours
to implement. A width of zero selects the linear comparison model.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def initialize_parameters(features, classes, width, generators):
    """Small architecture setup; independent generators also supply batch orders."""
    draws = []
    for generator in generators:
        if width:
            item = dict(
                w1=cart_torch.randn(features, width, generator=generator) * cart_math.sqrt(2 / features),
                b1=cart_torch.zeros(1, width),
                w2=cart_torch.randn(width, classes, generator=generator) / cart_math.sqrt(width),
                b2=cart_torch.zeros(1, classes),
            )
        else:
            item = dict(w=cart_torch.randn(features, classes, generator=generator) / cart_math.sqrt(features), b=cart_torch.zeros(1, classes))
        draws.append(item)
    return {name: cart_torch.stack([item[name] for item in draws]).requires_grad_() for name in draws[0]}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - evaluate independent networks together

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Apply each parameter set to its corresponding input tensor. Inputs have shape
`[B, N, D]`, hidden weights `[B, D, H]`, hidden biases `[B, 1, H]`, output weights
`[B, H, C]`, and output biases `[B, 1, C]`. The linear case has keys `w` and `b`.
Return `[B, N, C]` logits. Keep the model axis intact.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict whether changing one ensemble member changes another member logits.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def batched_logits(parameters: dict[str, cart_Tensor], x: cart_Tensor) -> cart_Tensor:
#     """Apply independent linear or one-hidden-layer networks along model axis B."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def batched_logits(parameters: dict[str, cart_Tensor], x: cart_Tensor) -> cart_Tensor:
    """Apply independent linear or one-hidden-layer networks along model axis B."""
    if 'w1' in parameters:
        hidden = (x @ parameters['w1'] + parameters['b1']).relu()
        return hidden @ parameters['w2'] + parameters['b2']
    return x @ parameters['w'] + parameters['b']
# END SOLUTION

if MAIN:
    cart_tests.test_batched_logits(batched_logits)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

Matrix multiplication handles the leading model dimension. ReLU belongs
between the two linear operations. A model's output must not depend on another
model's weights or examples.

</details>

<details>
<summary>Expected output</summary>

Both architectures agree with an independent NumPy loop for each model.
No averaging over models occurs.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Two reasonable logging times can yield different maps

The paper's equation uses the parameters at the **end of an epoch**. The released
training loop instead saves an example's logits when its minibatch is visited,
before that minibatch's update. The two records answer different questions:

- **Visited minibatch:** how did the model respond when it trained on this example?
- **Epoch end:** how does one common checkpoint respond to every example?

We retain both. The main results use epoch-end snapshots; we directly measure
how much the other convention changes the map. This distinction matters most
when substantial learning happens during the first epoch.

A common bug in accelerated training is to take a mean over models as well as
examples. That divides each network's gradient by the number of scheduled runs.
Use the mean loss **within each model**, then sum those independent losses before
calling autograd. The sum introduces no cross-model gradient paths.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - train and record both learning histories

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 35-45 minutes on this exercise.
> ```

Train fresh models and return final parameters, both `[E, B, N, C]` logit
traces, `[E, B]` epoch-end losses, seed metadata and the number of updates per
model. Reuse the initializer and forward function above. Each epoch must visit
every training example exactly once. Record visited logits before updating,
then realign them by canonical ID. Record the second trace after the full epoch.
Return a dictionary with `parameters`, `online_logits`, `end_logits`, `loss`, `steps` and `seeds` in model order. Include the hidden `width` and the example count `n`. For `record=False`, keep the same keys but use empty tensors for both logit traces. Later refits rely on this to save memory.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict how online pre-update logits differ from full epoch-end logits even with identical seeds.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def train_ensemble(x: cart_Tensor, labels: cart_Tensor, seeds: list[int], width: int=64, epochs: int=30, batch_size: int=128, lr: float=0.05, momentum: float=0.9, weight_decay: float=0.0001, classes: int=10, record: bool=True) -> dict:
#     """Fresh SGD runs, with pre-update visits and epoch-end snapshots aligned by ID."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def train_ensemble(x: cart_Tensor, labels: cart_Tensor, seeds: list[int], width: int=64, epochs: int=30, batch_size: int=128, lr: float=0.05, momentum: float=0.9, weight_decay: float=0.0001, classes: int=10, record: bool=True) -> dict:
    """Fresh SGD runs, with pre-update visits and epoch-end snapshots aligned by ID."""
    if x.ndim != 3 or labels.shape != x.shape[:2] or len(seeds) != x.shape[0]:
        raise ValueError('Provide B × N × D inputs, B × N labels and B run seeds.')
    if min(epochs, batch_size, x.shape[1]) < 1:
        raise ValueError('Epoch, minibatch and dataset sizes must be positive.')
    generators = [cart_torch.Generator().manual_seed(seed) for seed in seeds]
    parameters = initialize_parameters(x.shape[-1], classes, width, generators)
    velocity = {name: cart_torch.zeros_like(value) for name, value in parameters.items()}
    model_ids = cart_torch.arange(len(seeds))[:, None]
    online_trace, end_trace, losses = ([], [], [])
    steps = 0
    for _ in range(epochs):
        order = cart_torch.stack([cart_torch.randperm(x.shape[1], generator=g) for g in generators])
        visits = []
        for start in range(0, x.shape[1], batch_size):
            ids = order[:, start:start + batch_size]
            batch_x, batch_y = (x[model_ids, ids], labels[model_ids, ids])
            logits = batched_logits(parameters, batch_x)
            if record:
                visits.append(logits.detach().clone())
            individual_losses = F.cross_entropy(logits.flatten(0, 1), batch_y.flatten(), reduction='none').reshape_as(batch_y).mean(dim=1)
            gradients = cart_torch.autograd.grad(individual_losses.sum(), tuple(parameters.values()))
            with cart_torch.no_grad():
                for (name, value), gradient in zip(parameters.items(), gradients):
                    gradient = gradient + weight_decay * value
                    velocity[name].mul_(momentum).add_(gradient)
                    value.add_(velocity[name], alpha=-lr)
            steps += 1
        with cart_torch.no_grad():
            end = batched_logits(parameters, x)
            losses.append(F.cross_entropy(end.flatten(0, 1), labels.flatten(), reduction='none').reshape_as(labels).mean(dim=1))
            if record:
                online_trace.append(align_epoch(cart_torch.cat(visits, dim=1), order))
                end_trace.append(end.clone())
    return dict(
        parameters={name: value.detach().clone() for name, value in parameters.items()},
        online_logits=cart_torch.stack(online_trace) if record else cart_torch.empty(0),
        end_logits=cart_torch.stack(end_trace) if record else cart_torch.empty(0),
        loss=cart_torch.stack(losses),
        steps=steps,
        seeds=list(seeds),
        width=width,
        n=x.shape[1],
    )
# END SOLUTION

if MAIN:
    cart_tests.test_train_ensemble(train_ensemble)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

Create one generator per run and draw its weights before its permutations.
For momentum, the first buffer is the gradient including weight decay; a zero
buffer followed by `buffer = momentum * buffer + gradient` gives this behavior.
Update parameters under `torch.no_grad()`. Clone recorded tensors so later
updates cannot alter earlier observations. Check the final partial minibatch.

</details>

<details>
<summary>Expected output</summary>

An independent ordinary `torch.nn` + `torch.optim.SGD` loop matches both
architectures and both seeds on a small fixture, including every visited logit,
epoch-end logit, final parameter and loss. The fixture has nine updates, not six.
The two logging conventions produce different traces.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Region names become selection rules

“Easy,” “hard,” and “ambiguous” are descriptions relative to this model and
training history. For the experiments, we make them operational: highest mean
assigned-label probability, lowest mean assigned-label probability, and highest
variability. They are overlapping rankings; they do not partition the dataset.
The number retained is an explicit budget, not a universal region boundary.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - rank a region with stable ties

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Return the top `k` canonical example indices. `largest=False` returns the
lowest scores. Ties must preserve source order so later selections are repeatable.
Validate finite scores and a legal retained size.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict which source index wins a tied score; explain why hard/easy/ambiguous rankings need not partition the dataset.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def select_indices(score: cart_Tensor, k: int, largest: bool=True) -> cart_Tensor:
#     """Rank examples; ties retain canonical source order."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def select_indices(score: cart_Tensor, k: int, largest: bool=True) -> cart_Tensor:
    """Rank examples; ties retain canonical source order."""
    if score.ndim != 1 or not 0 < k <= score.numel() or (not cart_torch.isfinite(score).all()):
        raise ValueError('Use a finite score vector and a positive retained size at most N.')
    return cart_torch.argsort(score, descending=largest, stable=True)[:k]
# END SOLUTION

if MAIN:
    cart_tests.test_select_indices(select_indices)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

Use a stable argsort. Do not sort by label or silently choose a threshold that
changes the requested number of retained examples.

</details>

<details>
<summary>Expected output</summary>

For scores `[0.2, 0.7, 0.7, -0.1]`, the top three indices are `[1, 2, 0]`.
The lowest two are `[3, 0]`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - measure retrieval of known label errors

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Treat low confidence as an inspection ranking. At each requested budget,
return the number of known injected errors found, precision and recall. Preserve
the input order of budgets. Use the provided boolean error mask only for scoring
the ranking, never for choosing its order.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict noise-retrieval precision at random selection and distinguish it from recall.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def retrieval_curve(score: cart_Tensor, changed: cart_Tensor, budgets: cart_Tensor) -> dict[str, cart_Tensor]:
#     """Low-confidence retrieval of known injected errors, with stable ranking ties."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def retrieval_curve(score: cart_Tensor, changed: cart_Tensor, budgets: cart_Tensor) -> dict[str, cart_Tensor]:
    """Low-confidence retrieval of known injected errors, with stable ranking ties."""
    if changed.shape != score.shape or not changed.any() or changed.dtype != cart_torch.bool:
        raise ValueError('Provide an aligned boolean error mask containing at least one error.')
    if budgets.ndim != 1 or not ((budgets > 0) & (budgets <= score.numel())).all():
        raise ValueError('Retrieval budgets must lie between one and the dataset size.')
    order = select_indices(score, len(score), largest=False)
    found = changed[order].cumsum(dim=0)[budgets - 1]
    return dict(found=found, precision=found / budgets, recall=found / changed.sum())
# END SOLUTION

if MAIN:
    cart_tests.test_retrieval_curve(retrieval_curve)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

Sort confidence ascending, take a cumulative sum of the reordered error mask,
and index it at `budget - 1`. Precision divides by the inspection budget;
recall divides by the total number of injected errors.

</details>

<details>
<summary>Expected output</summary>

The fixture finds `[1, 1, 2]` errors at budgets `[1, 2, 4]`. Precision is
`[1, 0.5, 0.5]`, while recall is `[0.5, 0.5, 1]`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compare selected sets

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement Jaccard overlap: intersection size divided by union size. Ordering
inside a selected set does not matter. Return a scalar tensor and reject empty
inputs. We will use this to compare high-variability selections across seeds.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict Jaccard overlap for identical, disjoint and independently drawn selections.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def selection_overlap(left: cart_Tensor, right: cart_Tensor) -> cart_Tensor:
#     """Jaccard overlap of two selected index sets, not agreement of their ordering."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def selection_overlap(left: cart_Tensor, right: cart_Tensor) -> cart_Tensor:
    """Jaccard overlap of two selected index sets, not agreement of their ordering."""
    if left.numel() == 0 or right.numel() == 0:
        raise ValueError('Compare nonempty selected sets.')
    intersection = cart_torch.isin(left.unique(), right.unique()).sum()
    union = cart_torch.cat([left, right]).unique().numel()
    return intersection.float() / union
# END SOLUTION

if MAIN:
    cart_tests.test_selection_overlap(selection_overlap)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

`torch.isin` gives membership and `unique` gives set values. Dividing by the
retained budget would instead compute overlap fraction, a different statistic.

</details>

<details>
<summary>Expected output</summary>

Sets `{1, 2, 3}` and `{3, 4, 5}` have overlap `1/5`. Reordering an identical
set leaves its overlap at one.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Train the four comparisons

Run the cell below. It trains five clean MLPs, five with the controlled label
errors, five with randomly permuted labels, and five clean linear classifiers.
Every condition uses the same five initialization/order seeds. Each map remains
a **single-run** map; averaging the seeds before computing temporal variability
would change the method.

The clean MLPs and linear classifiers train on the original labels. For noise detection, the mask of deliberately changed labels tells us which examples should be retrieved. Holdout predictions remain unopened.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** how will the shuffled-label map differ from the clean one? Why might accuracy on assigned training labels rise without improving recognition on new writers?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cart_methods = cart_SimpleNamespace(train_ensemble=train_ensemble, training_statistics=training_statistics, select_indices=select_indices, retrieval_curve=retrieval_curve)

def map_training_data(train, methods, directory):
    seeds = list(range(161100, 161105))
    mapping = dict(ids=train['ids'], runs={}, statistics={}, windows={}, diagnosis={})
    for name, label_name, width in (('clean', 'y', 64), ('noisy', 'noisy_y', 64), ('shuffled', 'shuffled_y', 64), ('linear', 'y', 0)):
        labels = train[label_name].expand(5, -1)
        run = methods.train_ensemble(train['x'].expand(5, -1, -1), labels, seeds, width=width)
        mapping['runs'][name] = run
        mapping['statistics'][name] = {mode: methods.training_statistics(run[f'{mode}_logits'], labels) for mode in ('online', 'end')}
    clean = mapping['runs']['clean']['end_logits']
    labels = train['y'].expand(5, -1)
    mapping['windows'] = {'early': methods.training_statistics(clean[:10], labels), 'late': methods.training_statistics(clean[-10:], labels), 'repeated_final': methods.training_statistics(clean[-1:].expand_as(clean), labels)}
    budgets = cart_torch.tensor([30, 100, 300, 600, 1000])
    for replicate in range(5):
        noisy_score = mapping['statistics']['noisy']['end']['confidence'][replicate]
        clean_score = mapping['statistics']['clean']['end']['confidence'][replicate]
        generator = cart_torch.Generator().manual_seed(166100 + replicate)
        random_score = cart_torch.rand(len(train['y']), generator=generator)
        mapping['diagnosis'][str(replicate)] = {name: methods.retrieval_curve(score, train['changed'], budgets) for name, score in (('noisy', noisy_score), ('clean', clean_score), ('random', random_score))}
    mapping['diagnosis_budgets'] = budgets
    mapping['mapping_runs'] = 20
    directory.mkdir(parents=True, exist_ok=False)
    cart_torch.save(mapping, directory / 'mapping.pt')
    return mapping

if MAIN:
    native_parent = cart_Path(cart_tempfile.mkdtemp(prefix='native-', dir=cart_OUTPUT))

if MAIN:
    native_directory = native_parent / 'study'

if MAIN:
    mapping = map_training_data(cart_train, cart_methods, native_directory)

if MAIN:
    print('20 fresh training runs recorded; both logging conventions retain every example.')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Forecast relative clean/noisy map positions without treating region names as intrinsic labels.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def draw_map(ax, stats, title, replicate=0):
    points = ax.scatter(stats['variability'][replicate], stats['confidence'][replicate], c=stats['correctness'][replicate], s=8, cmap='viridis', vmin=0, vmax=1, alpha=0.65, rasterized=True)
    mean = cart_torch.linspace(0, 1, 301)
    ax.plot(cart_torch.sqrt(mean * (1 - mean)), mean, color='gray', lw=0.8, ls='--')
    ax.set(title=title, xlabel='Variability', ylabel='Confidence', xlim=(-0.01, 0.51), ylim=(-0.02, 1.02))
    return points

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)

if MAIN:
    for cart_ax, cart_name, cart_title in zip(cart_axes.flat, ('clean', 'noisy', 'shuffled', 'linear'), ('Clean labels · MLP', '10% injected errors · MLP', 'Permuted labels · MLP', 'Clean labels · linear')):
        points = draw_map(cart_ax, mapping['statistics'][cart_name]['end'], cart_title)

if MAIN:
    cart_fig.colorbar(points, ax=cart_axes, label='Correctness fraction', shrink=0.7)

if MAIN:
    cart_show_figure(cart_fig, 'cartography_maps')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_34_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Read a point before naming a region

At the upper left, the assigned label receives high probability throughout the
recorded window. At the lower left, it receives low probability throughout.
The right-hand region contains substantial change over time. That change can
include a smooth learning transition; it need not mean the image is ambiguous
to a human, or that the model oscillates between answers.

The shuffled-label map has a different interpretation from the clean-label map.
Its labels no longer provide a reliable digit-recognition target. A visually
structured map alone cannot establish that its regions are useful. Check the
training curves, then later its held-out predictions against original labels.
The linear comparison changes the learner while keeping data and optimizer
settings fixed.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(1, 2, figsize=(11, 4))

if MAIN:
    for cart_name, cart_label in (('clean', 'Clean MLP'), ('noisy', 'Noisy MLP'), ('shuffled', 'Permuted MLP'), ('linear', 'Clean linear')):
        loss = mapping['runs'][cart_name]['loss']
        cart_axes[0].plot(range(1, 31), loss.mean(1), label=cart_label)
        cart_axes[0].fill_between(range(1, 31), loss.min(1).values, loss.max(1).values, alpha=0.12)
        correct = (mapping['runs'][cart_name]['end_logits'].argmax(-1) == cart_train[{'clean': 'y', 'noisy': 'noisy_y', 'shuffled': 'shuffled_y', 'linear': 'y'}[cart_name]]).float().mean(-1)
        cart_axes[1].plot(range(1, 31), correct.mean(1), label=cart_label)

if MAIN:
    cart_axes[0].axhline(cart_math.log(10), color='gray', ls='--', label='Uniform probability')

if MAIN:
    cart_axes[1].axhline(0.1, color='gray', ls='--', label='Uniform guess expectation')

if MAIN:
    cart_axes[0].set(xlabel='Epoch', ylabel='Training cross entropy', ylim=(0, 2.5))

if MAIN:
    cart_axes[1].set(xlabel='Epoch', ylabel='Assigned-label training accuracy', ylim=(0, 1.03))

if MAIN:
    cart_axes[0].legend(fontsize=9)

if MAIN:
    cart_axes[1].legend(fontsize=9)

if MAIN:
    cart_fig.tight_layout()

if MAIN:
    cart_show_figure(cart_fig, 'cartography_training')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_36_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### When was the measurement taken?

The next plots compare the two logging conventions for the same clean model.
Each point now represents one example measured twice. The identity line would
mean exact agreement. Then compare early, full and late training windows.
A repeated final checkpoint is the control: it contains no training history
and its variability is zero, even for an incorrectly classified image.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** for an image the model learns slowly, will variability be highest in the early, late or full window?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(1, 2, figsize=(10, 4))

if MAIN:
    for cart_ax, metric in zip(cart_axes, ('confidence', 'variability')):
        online = mapping['statistics']['clean']['online'][metric][0]
        end = mapping['statistics']['clean']['end'][metric][0]
        upper = 1 if metric == 'confidence' else 0.5
        cart_ax.scatter(online, end, s=6, alpha=0.3)
        cart_ax.plot([0, upper], [0, upper], 'k--', lw=1, label='Identity')
        correlation = float(cart_torch.corrcoef(cart_torch.stack([online, end]))[0, 1])
        cart_ax.set(xlabel=f'Visited minibatch {metric}', ylabel=f'Epoch-end {metric}', title=f'Pearson r = {correlation:.3f}', xlim=(0, upper), ylim=(0, upper))
        cart_ax.legend()

if MAIN:
    cart_fig.tight_layout()

if MAIN:
    cart_show_figure(cart_fig, 'cartography_logging')

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(1, 4, figsize=(15, 3.5), constrained_layout=True)

if MAIN:
    for cart_ax, stats, cart_title in zip(
        cart_axes,
        [
            mapping["windows"]["early"],
            mapping["statistics"]["clean"]["end"],
            mapping["windows"]["late"],
            mapping["windows"]["repeated_final"],
        ],
        ["Epochs 1–10", "Epochs 1–30", "Epochs 21–30", "Final checkpoint repeated"],
    ):
        points = draw_map(cart_ax, stats, cart_title)

if MAIN:
    cart_fig.colorbar(points, ax=cart_axes, label='Correctness', shrink=0.8)

if MAIN:
    cart_show_figure(cart_fig, 'cartography_windows')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_38_0.png" width="1050">
<img src="media/cart_38_1.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Interpretation - what changed most?</summary>

In the reference run, online and epoch-end confidence correlate at about 0.997,
but variability correlates at about 0.718. The first convention includes the
model before it has learned from many first-epoch minibatches. This need not
preserve a ranking based on temporal standard deviation.

The late-window map asks about a different part of learning. Its smaller
variability does not prove those examples were always easy. Keep the epoch
window with the map whenever reporting a result.

</details>

### How stable is the map across runs?

Correlation asks whether scores move together across all examples. Jaccard
asks whether two rankings actually choose the same retained set. High overall
correlation does not force the examples near a selection cutoff to agree.
The diagonal is the identical-run control; a random one-third set has expected
intersection near $N/9$, giving a large-$N$ Jaccard reference near $1/5$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** will the top-1,000 variability sets from different seeds usually give a Jaccard score near the random reference, near 0.5 or near 1? Use the off-diagonal cells to check.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    stats = mapping['statistics']['clean']['end']

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)

if MAIN:
    for cart_ax, metric in zip(cart_axes[:2], ('confidence', 'variability')):
        matrix = cart_torch.corrcoef(stats[metric])
        image = cart_ax.imshow(matrix, vmin=0, vmax=1, cmap='viridis')
        cart_ax.set(title=f'{metric.title()} correlation', xlabel='Mapping seed index', ylabel='Mapping seed index')
        cart_ax.set_xticks(range(5))
        cart_ax.set_yticks(range(5))
        for cart_i in range(5):
            for j in range(5):
                cart_ax.text(j, cart_i, f'{matrix[cart_i, j]:.2f}', ha='center', va='center', fontsize=8)

if MAIN:
    cart_selected = [select_indices(row, 1000) for row in stats['variability']]

if MAIN:
    jaccard = cart_torch.stack([cart_torch.stack([selection_overlap(a, b) for b in cart_selected]) for a in cart_selected])

if MAIN:
    cart_axes[2].imshow(jaccard, vmin=0, vmax=1, cmap='viridis')

if MAIN:
    cart_axes[2].set(title='Top-1000 variability Jaccard', xlabel='Mapping seed index', ylabel='Mapping seed index')

if MAIN:
    cart_axes[2].set_xticks(range(5))

if MAIN:
    cart_axes[2].set_yticks(range(5))

if MAIN:
    for cart_i in range(5):
        for j in range(5):
            cart_axes[2].text(j, cart_i, f'{jaccard[cart_i, j]:.2f}', ha='center', va='center', fontsize=8)

if MAIN:
    cart_fig.colorbar(image, ax=cart_axes, shrink=0.8)

if MAIN:
    cart_show_figure(cart_fig, 'cartography_seed_stability')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_40_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Does a different measurement select the same data?

Each cell averages five comparisons with the full-window epoch-end MLP map. Changing the logging time or window reuses the same clean MLP run. The linear classifier is a separate fit paired by seed and examples.

The first two columns give Pearson correlations for confidence and variability. The remaining columns compare the top 1,000 sets. An identical measurement scores 1. The repeated checkpoint has constant variability, so the plot labels its correlation “undefined”.

The repeated-checkpoint variability ranking consists entirely of ties. Its
selected set therefore reflects our source-order tie rule, not a measured
learning difficulty. This is a useful example of a perfectly reproducible
selection that has no temporal information behind it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict agreement across logging conventions, architecture and seeds; identify which comparisons reuse the same images.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    alternatives = {
        "Visited minibatch": mapping["statistics"]["clean"]["online"],
        "Epochs 1–10": mapping["windows"]["early"],
        "Epochs 21–30": mapping["windows"]["late"],
        "Linear learner": mapping["statistics"]["linear"]["end"],
        "Repeated final": mapping["windows"]["repeated_final"],
        "Identical measurement": stats,
    }

if MAIN:
    comparison = []

if MAIN:
    for cart_name, other in alternatives.items():
        cart_rows = []
        for cart_replicate in range(5):
            cart_values = []
            for metric in ('confidence', 'variability'):
                left, right = (stats[metric][cart_replicate], other[metric][cart_replicate])
                cart_values.append(float(cart_torch.corrcoef(cart_torch.stack([left, right]))[0, 1]) if right.std() > 0 else float('nan'))
            for metric, largest in (('confidence', True), ('confidence', False), ('variability', True)):
                left = select_indices(stats[metric][cart_replicate], 1000, largest=largest)
                right = select_indices(other[metric][cart_replicate], 1000, largest=largest)
                cart_values.append(float(selection_overlap(left, right)))
            cart_rows.append(cart_values)
        comparison.append(cart_torch.tensor(cart_rows).mean(0))

if MAIN:
    comparison = cart_torch.stack(comparison)

if MAIN:
    cart_fig, cart_ax = cart_plt.subplots(figsize=(10, 5), constrained_layout=True)

if MAIN:
    colormap = cart_plt.colormaps['viridis'].copy()

if MAIN:
    colormap.set_bad('lightgray')

if MAIN:
    image = cart_ax.imshow(comparison, vmin=0, vmax=1, cmap=colormap, aspect='auto')

if MAIN:
    cart_ax.set_yticks(range(len(alternatives)), labels=list(alternatives))

if MAIN:
    cart_ax.set_xticks(range(5), labels=['Confidence\ncorrelation', 'Variability\ncorrelation', 'Easy\nJaccard', 'Hard\nJaccard', 'Ambiguous\nJaccard'])

if MAIN:
    for cart_i in range(len(alternatives)):
        for j in range(5):
            cart_label = f'{comparison[cart_i, j]:.2f}' if cart_torch.isfinite(comparison[cart_i, j]) else 'undefined'
            cart_ax.text(j, cart_i, cart_label, ha='center', va='center', fontsize=9)

if MAIN:
    cart_ax.set_title('Agreement with full-window epoch-end MLP map · five paired seeds')

if MAIN:
    cart_fig.colorbar(image, ax=cart_ax, label='Correlation or Jaccard')

if MAIN:
    cart_show_figure(cart_fig, 'cartography_measurement_stability')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_42_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Find the images behind the coordinates

Inspect the first four images in each ranking. The fourth row is a fixed random
control. The next figure follows those same images across every epoch. Compare
a steady rise with an actual reversal, and compare assigned-label probability
with the maximum probability over classes. A disagreement between the two curves
means the model preferred a different label.

The top of a ranking is shown to help interpret the rule; it is not a random
sample of the entire retained set.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Forecast class counts and image appearances behind each ranked region.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cart_gallery = {
        "Easy": select_indices(stats["confidence"][0], 4),
        "Hard": select_indices(stats["confidence"][0], 4, largest=False),
        "Ambiguous": select_indices(stats["variability"][0], 4),
        "Random control": cart_torch.randperm(
            3000, generator=cart_torch.Generator().manual_seed(166200)
        )[:4],
    }

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(4, 4, figsize=(10, 9))

if MAIN:
    for cart_row, (region, indices) in enumerate(cart_gallery.items()):
        for cart_ax, cart_index in zip(cart_axes[cart_row], indices):
            cart_ax.imshow(cart_train['x'][cart_index].reshape(8, 8), cmap='gray_r', vmin=0, vmax=1)
            cart_ax.set_title(f"Label {int(cart_train['y'][cart_index])} · μ={stats['confidence'][0, cart_index]:.2f}\nσ={stats['variability'][0, cart_index]:.2f}", fontsize=9)
            cart_ax.set_xlabel(cart_train['ids'][cart_index], fontsize=8)
            cart_ax.set_xticks([])
            cart_ax.set_yticks([])
        cart_axes[cart_row, 0].set_ylabel(region, fontsize=11)

if MAIN:
    cart_fig.tight_layout()

if MAIN:
    cart_show_figure(cart_fig, 'cartography_region_gallery')

if MAIN:
    probabilities = gold_probabilities(mapping['runs']['clean']['end_logits'], cart_train['y'].expand(5, -1))

if MAIN:
    top_probability = mapping['runs']['clean']['end_logits'].softmax(-1).max(-1).values

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)

if MAIN:
    for cart_ax, (region, indices) in zip(cart_axes.flat, cart_gallery.items()):
        for cart_index in indices:
            line, = cart_ax.plot(range(1, 31), probabilities[:, 0, cart_index], label=cart_train['ids'][cart_index])
            cart_ax.plot(range(1, 31), top_probability[:, 0, cart_index], ls=':', color=line.get_color(), alpha=0.6)
        cart_ax.set(title=region, xlabel='Epoch', ylabel='Probability', ylim=(-0.02, 1.02))
        cart_ax.legend(fontsize=8, loc='lower right')

if MAIN:
    cart_fig.suptitle('Solid: assigned label · dotted: most probable class', y=1.01)

if MAIN:
    cart_fig.tight_layout()

if MAIN:
    cart_show_figure(cart_fig, 'cartography_region_trajectories')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_44_0.png" width="1050">
<img src="media/cart_44_1.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Diagnose the controlled errors

Each noisy model starts from the same initialization and uses the same example
order as its paired clean model. We rank by low confidence **in the changed
assigned label**. Compare against random inspection and the confidence ranking
from the uncorrupted training run. The latter asks whether the original digit
was already difficult before its label was changed.

The known injected-error mask is available only because we created the errors.
For naturally labeled data, low-confidence examples need inspection; a score
alone does not tell you whether the label, the image or the learner is at fault.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict injected-noise retrieval against random selection; distinguish known synthetic errors from natural annotation errors.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cart_budgets = mapping['diagnosis_budgets']

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(1, 2, figsize=(11, 4))

if MAIN:
    for method, cart_label in (('noisy', 'Noisy-run low confidence'), ('clean', 'Clean-run low confidence'), ('random', 'Random inspection')):
        for cart_ax, metric in zip(cart_axes, ('precision', 'recall')):
            cart_values = cart_torch.stack([mapping['diagnosis'][str(i)][method][metric] for i in range(5)])
            cart_ax.plot(cart_budgets, cart_values.mean(0), 'o-', label=cart_label)
            cart_ax.fill_between(cart_budgets, cart_values.min(0).values, cart_values.max(0).values, alpha=0.15)
            cart_ax.set(xlabel='Images inspected', ylabel=metric.title(), ylim=(0, 1.03))

if MAIN:
    cart_axes[0].axhline(0.1, color='gray', ls='--', label='Injected-error prevalence')

if MAIN:
    cart_axes[1].plot(cart_budgets, cart_budgets / 3000, 'k--', label='Random expected recall')

if MAIN:
    for cart_ax in cart_axes:
        cart_ax.legend(fontsize=8)

if MAIN:
    cart_fig.tight_layout()

if MAIN:
    cart_show_figure(cart_fig, 'cartography_error_retrieval')

if MAIN:
    indices = select_indices(mapping['statistics']['noisy']['end']['confidence'][0], 4, largest=False)

if MAIN:
    random = cart_torch.randperm(3000, generator=cart_torch.Generator().manual_seed(166201))[:4]

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(2, 4, figsize=(11, 5))

if MAIN:
    for cart_row, (cart_title, cart_chosen) in enumerate((('Lowest noisy confidence', indices), ('Random control', random))):
        for cart_ax, cart_index in zip(cart_axes[cart_row], cart_chosen):
            cart_ax.imshow(cart_train['x'][cart_index].reshape(8, 8), cmap='gray_r', vmin=0, vmax=1)
            cart_ax.set_title(f"Original {int(cart_train['y'][cart_index])} → assigned {int(cart_train['noisy_y'][cart_index])}\nInjected error: {bool(cart_train['changed'][cart_index])}", fontsize=9)
            cart_ax.set_xlabel(cart_train['ids'][cart_index], fontsize=8)
            cart_ax.set_xticks([])
            cart_ax.set_yticks([])
        cart_axes[cart_row, 0].set_ylabel(cart_title, fontsize=10)

if MAIN:
    cart_fig.tight_layout()

if MAIN:
    cart_show_figure(cart_fig, 'cartography_noise_gallery')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_46_0.png" width="1050">
<img src="media/cart_46_1.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output and interpretation</summary>

At an inspection budget of 300, the five noisy-run rankings have precision
about 0.883–0.897. Since there are exactly 300 injected errors, recall has the
same numerical value at this particular budget. That equality would disappear
at a different budget. A random ranking has expected precision 0.1.

The misses and false positives matter. Neither a 300-image inspection budget
nor a low-confidence cutoff establishes that every retrieved example is wrong.
The untouched source labels are comparison labels, not a fresh human audit.

</details>

## 3️⃣ Does selecting a region help a new model?

A map is descriptive. A claim about which data to keep requires a new training
experiment. We fix the clean MLP map from seed 161100 before opening holdout
predictions. We retain 300, 1,000 or 2,000 examples by each region ranking and
train five fresh models for every selection.

A first complication is **class coverage**. Globally selecting high-confidence
examples can almost eliminate a class. Uniform random subsets control retained
size, but they do not reproduce that class imbalance. We therefore add random
subsets with exactly the selected set's label counts. These controls may share
examples with the selected set; disjointness would change the sampling question.

Mapping seeds are separate from retraining seeds. We retain all five results,
including failures; the best seed is never selected by a holdout score.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - construct a class-matched random control

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Given observed labels, one selected index vector and a fresh seed, draw a
uniform random subset within each class with exactly the selected counts.
Return sorted canonical indices without replacement. The control uses observed
labels; it does not consult model scores or held-out performance.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict which class-count equality must hold exactly under matched random selection.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def matched_random_indices(labels: cart_Tensor, selected: cart_Tensor, seed: int) -> cart_Tensor:
#     """Uniform sampling within each observed class, matching selected label counts."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def matched_random_indices(labels: cart_Tensor, selected: cart_Tensor, seed: int) -> cart_Tensor:
    """Uniform sampling within each observed class, matching selected label counts."""
    if selected.ndim != 1 or selected.unique().numel() != selected.numel():
        raise ValueError('Selected training indices must be a vector without duplicates.')
    generator = cart_torch.Generator().manual_seed(seed)
    result = []
    for label in labels.unique(sorted=True):
        candidates = cart_torch.where(labels == label)[0]
        count = int((labels[selected] == label).sum())
        order = cart_torch.randperm(len(candidates), generator=generator)
        result.append(candidates[order[:count]])
    return cart_torch.cat(result).sort().values
# END SOLUTION

if MAIN:
    cart_tests.test_matched_random_indices(matched_random_indices)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

Count selected examples per label. Permute all candidates in that label with
a local generator, take the required number, and concatenate. Sorting the final
indices establishes the canonical order before the training loop shuffles them.

</details>

<details>
<summary>Expected output</summary>

A selection with class counts `[2, 3, 1]` yields a random control with exactly
those counts for every tested seed, with no duplicate examples.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - evaluate every held-out example

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Evaluate the fixed models on every held-out example without training or selection. For B models, N examples and C classes, return a dictionary with `logits` `[B, N, C]`, `correct` and `loss_per_example` `[B, N]`, `accuracy` and mean `cross_entropy` `[B]`, and `class_accuracy` `[B, C]`. The holdout includes every class.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Predict why evaluation batch shape must preserve separate ensemble models and image denominators.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def evaluate_models(parameters: dict[str, cart_Tensor], x: cart_Tensor, labels: cart_Tensor) -> dict[str, cart_Tensor]:
#     """One fixed holdout, evaluated for every model; no selection or fitting."""
#     raise NotImplementedError()
# END EXERCISE

# SOLUTION
def evaluate_models(parameters: dict[str, cart_Tensor], x: cart_Tensor, labels: cart_Tensor) -> dict[str, cart_Tensor]:
    """One fixed holdout, evaluated for every model; no selection or fitting."""
    models = len(next(iter(parameters.values())))
    with cart_torch.no_grad():
        logits = batched_logits(parameters, x.expand(models, -1, -1))
        repeated_labels = labels.expand(models, -1)
        correct = logits.argmax(dim=-1) == repeated_labels
        losses = F.cross_entropy(logits.flatten(0, 1), repeated_labels.flatten(), reduction='none').reshape_as(repeated_labels)
        class_accuracy = cart_torch.stack([correct[:, labels == label].float().mean(dim=1) for label in range(logits.shape[-1])], dim=-1)
    return dict(logits=logits, correct=correct, loss_per_example=losses, accuracy=correct.float().mean(dim=1), cross_entropy=losses.mean(dim=1), class_accuracy=class_accuracy)
# END SOLUTION

if MAIN:
    cart_tests.test_evaluate_models(evaluate_models)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - where should I start?</summary>

Expand the holdout along the model axis, run the forward function under
`no_grad`, and retain the per-example results before taking means. Cross entropy
uses the assigned true holdout labels, not the argmax predictions.

</details>

<details>
<summary>Expected output</summary>

Two fixture models obtain accuracies one and zero on exactly the same two
examples. Their losses match independent analytic logistic-loss values.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Fix selections, train all models, then open the holdouts

The code below makes every selection first, then trains 120 new networks. At
each size it includes the three regions, three class-matched controls, and a
uniform random control. Five full-pool models provide a reference.

The final ten runs address optimizer budget. A 1,000-image subset gets eight
minibatches per epoch, versus 24 for the full pool. Training the ambiguous
subset and its matched random controls for 90 epochs gives them the same 720
updates as 30 full-pool epochs. This controls update count for this one
comparison; it is not a claim that all learning conditions are equivalent.

The complete selected sets and final parameters are saved before computing any
holdout model predictions. The save is a reproducibility aid; the plots below
are calculated from the actual models trained in these cells.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cart_methods.matched_random_indices = matched_random_indices

if MAIN:
    cart_methods.evaluate_models = evaluate_models

def make_selections(train, mapping, methods):
    stats = mapping['statistics']['clean']['end']
    selections = {'full': cart_torch.arange(len(train['y'])).expand(5, -1).clone()}
    for size_index, size in enumerate((300, 1000, 2000)):
        for region_index, region in enumerate(('easy', 'hard', 'ambiguous')):
            score = stats['variability' if region == 'ambiguous' else 'confidence'][0]
            selected = methods.select_indices(score, size, largest=region != 'hard').sort().values
            name = f'{region}_{size}'
            selections[name] = selected.expand(5, -1).clone()
            selections[f'{name}_matched'] = cart_torch.stack([methods.matched_random_indices(train['y'], selected, 161300 + 1000 * region_index + 10 * size_index + replicate) for replicate in range(5)])
        selections[f'uniform_{size}'] = cart_torch.stack([cart_torch.randperm(len(train['y']), generator=cart_torch.Generator().manual_seed(165000 + 10 * size_index + replicate))[:size].sort().values for replicate in range(5)])
    return selections

def retrain_selections(train, mapping, methods, directory):
    selections = make_selections(train, mapping, methods)
    cart_torch.save(selections, directory / 'selections_before_refits.pt')
    fits = {}
    seeds = list(range(161200, 161205))
    for name, indices in selections.items():
        fits[name] = methods.train_ensemble(train['x'][indices], train['y'][indices], seeds, record=False)
    for source in ('ambiguous_1000', 'ambiguous_1000_matched'):
        indices = selections[source]
        name = f'{source}_equal_updates'
        fits[name] = methods.train_ensemble(train['x'][indices], train['y'][indices], seeds, epochs=90, record=False)
        cart_torch.testing.assert_close(fits[name]['loss'][:30], fits[source]['loss'], rtol=0, atol=0)
        selections[name] = indices.clone()
    result = dict(phase='ALL_SELECTIONS_AND_FRESH_TRAINING_COMPLETE', ids=train['ids'], selections=selections, fits=fits, heldout_predictions_computed=False, refits=sum((len(run['seeds']) for run in fits.values())))
    if result['refits'] != 120:
        raise ValueError('The complete selection study requires 120 fresh refits.')
    cart_torch.save(result, directory / 'prepared.pt')
    return result

if MAIN:
    cart_prepared = retrain_selections(cart_train, mapping, cart_methods, native_directory)

if MAIN:
    print('All selections and 120 fresh refits saved. Holdout predictions have not been computed.')

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(1, 3, figsize=(13, 3.7), constrained_layout=True)

if MAIN:
    for cart_ax, region in zip(cart_axes, ('easy', 'hard', 'ambiguous')):
        cart_counts = cart_torch.stack([cart_torch.bincount(cart_train['y'][cart_prepared['selections'][f'{region}_{n}'][0]], minlength=10) for n in (300, 1000, 2000)])
        image = cart_ax.imshow(cart_counts, vmin=0, vmax=300, cmap='Blues', aspect='auto')
        cart_ax.set(title=region.title(), xlabel='Observed digit class', ylabel='Retained images')
        cart_ax.set_xticks(range(10))
        cart_ax.set_yticks(range(3), labels=[300, 1000, 2000])
        for cart_i in range(3):
            for j in range(10):
                cart_ax.text(j, cart_i, int(cart_counts[cart_i, j]), ha='center', va='center', fontsize=7, color='white' if cart_counts[cart_i, j] > 170 else 'black')

if MAIN:
    cart_fig.colorbar(image, ax=cart_axes, label='Examples in class', shrink=0.8)

if MAIN:
    cart_show_figure(cart_fig, 'cartography_class_counts')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_56_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The easy 300-image selection contains **no examples of digits 3, 5, 8 or 9**
in the reference run. Its matched control has the same omissions. The one-third
ambiguous selection heavily favors some classes and contains only five zeros.
This is why a size-matched uniform control and a class-matched control answer
different questions. These counts come entirely from training data.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def cart_evaluate_study(mapping, prepared, evaluation, methods, directory):
    if prepared['phase'] != 'ALL_SELECTIONS_AND_FRESH_TRAINING_COMPLETE' or prepared['heldout_predictions_computed']:
        raise ValueError('Save every selection and fresh training run before evaluating holdouts.')
    output = dict(holdout_ids={name: split['ids'] for name, split in evaluation.items()}, mapping={}, refits={})
    for category, runs in (('mapping', mapping['runs']), ('refits', prepared['fits'])):
        for name, run in runs.items():
            output[category][name] = {split_name: methods.evaluate_models(run['parameters'], split['x'], split['y']) for split_name, split in evaluation.items()}
    output['evaluated_models'] = 140
    output['evaluation_used_for_selection'] = False
    cart_torch.save(output, directory / 'evaluated.pt')
    return output

if MAIN:
    evaluation = load_evaluation()

if MAIN:
    cart_evaluated = cart_evaluate_study(mapping, cart_prepared, evaluation, cart_methods, native_directory)

if MAIN:
    print('Evaluated all 140 models on 823 same-source and 1797 separate-writer images.')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Do the map controls generalize to original labels?

Compare the four mapping conditions on both holdouts. Every dot is one of the five seeds. Both holdouts use the original labels.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** how close will the shuffled-label MLP come to 10% accuracy on separate writers? Where will the noisy-label MLP fall relative to it and the clean MLP?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, constrained_layout=True)

if MAIN:
    conditions = ('clean', 'noisy', 'shuffled', 'linear')

if MAIN:
    for cart_ax, cart_split in zip(cart_axes, ('same_source', 'separate_writers')):
        for cart_index, cart_name in enumerate(conditions):
            cart_values = cart_evaluated['mapping'][cart_name][cart_split]['accuracy']
            cart_ax.bar(cart_index, cart_values.mean(), color=f'C{cart_index}', alpha=0.55)
            cart_ax.scatter(cart_index + cart_np.linspace(-0.1, 0.1, 5), cart_values, color='black', s=18)
            cart_ax.text(cart_index, float(cart_values.max()) + 0.025, f'{cart_values.mean():.1%}', ha='center', fontsize=9)
        cart_ax.axhline(0.1, color='gray', ls='--', label='Uniform guess expectation')
        cart_ax.set_xticks(range(4), labels=['Clean MLP', 'Noisy MLP', 'Permuted MLP', 'Clean linear'], fontsize=9)
        cart_ax.set(title=cart_split.replace('_', ' ').title(), ylabel='Original-label held-out accuracy', ylim=(0, 1.05))
        cart_ax.legend(fontsize=8, loc='center right')

if MAIN:
    cart_show_figure(cart_fig, 'cartography_mapping_generalization')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_60_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Did the rise in shuffled-label training accuracy carry over to new writers?

<details><summary>Answer</summary>

The shuffled-label model averages about 9.3% on separate writers, close to the 10% uniform guess rate. The noisy-label model still recognizes digits, though it trails the clean MLP.

</details>

### Read all seeds, not just the winner

Each curve below shows the mean of five retraining runs, with the full range
shaded. This range describes these runs; it is not a confidence interval over
all possible datasets. For a fixed region, the selected set is shared across
seeds. Its matched controls also vary the sampled subset. Paired seeds share
initializations, but differing training inputs still change the optimization
path. The horizontal full-pool baseline uses all 3,000 images.

The second set of curves uses cross entropy. Accuracy can stay unchanged while
confidence on correct or incorrect predictions changes substantially.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cart_sizes = (300, 1000, 2000)

if MAIN:
    for metric, ylabel, filename in (('accuracy', 'Held-out accuracy', 'cartography_selection_accuracy'), ('cross_entropy', 'Held-out cross entropy', 'cartography_selection_loss')):
        cart_fig, cart_axes = cart_plt.subplots(2, 3, figsize=(13, 7), sharey=True, constrained_layout=True)
        for cart_row, cart_split in enumerate(('same_source', 'separate_writers')):
            for cart_col, region in enumerate(('easy', 'hard', 'ambiguous')):
                cart_ax = cart_axes[cart_row, cart_col]
                for kind, cart_label, style in ((region, 'Selected region', 'o-'), (region + '_matched', 'Class-matched random', 's--'), ('uniform', 'Uniform random', '^:')):
                    keys = [f'{region}_{n}_matched' if kind.endswith('_matched') else f'{kind}_{n}' for n in cart_sizes]
                    cart_values = cart_torch.stack([cart_evaluated['refits'][key][cart_split][metric] for key in keys])
                    line, = cart_ax.plot(cart_sizes, cart_values.mean(1), style, label=cart_label)
                    cart_ax.fill_between(cart_sizes, cart_values.min(1).values, cart_values.max(1).values, alpha=0.13, color=line.get_color())
                full = cart_evaluated['refits']['full'][cart_split][metric]
                cart_ax.axhline(float(full.mean()), color='black', ls='--', lw=1, label='Full pool')
                cart_ax.axhspan(float(full.min()), float(full.max()), color='gray', alpha=0.12)
                cart_ax.set(title=f"{region.title()} · {cart_split.replace('_', ' ')}", xlabel='Retained training images', ylabel=ylabel)
                cart_ax.set_xticks(cart_sizes)
                if metric == 'accuracy':
                    cart_ax.set_ylim(0.45, 1.01)
                else:
                    cart_ax.set_ylim(bottom=0)
                if cart_row == 0 and cart_col == 0:
                    cart_ax.legend(fontsize=8)
        cart_show_figure(cart_fig, filename)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_62_0.png" width="1050">
<img src="media/cart_62_1.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Interpretation - did ambiguity win?</summary>

At 1,000 retained images, the separate-writer accuracy averages about **86.3%**
for high variability, **89.7%** for its class-matched random control, and **93.9%**
for uniform random selection. Low-confidence selection averages about **95.0%**,
close to the full-pool mean of **95.4%**. The larger 2,000-image selections tell
a different story, so do not summarize the entire experiment with one budget.

The paper found high-variability subsets useful for its NLP tasks and challenge
sets. That is a result to investigate, not a theorem about every dataset and
learner. This experiment uses a small digit network and a source-provided writer
split. It does not reproduce the paper's RoBERTa or natural-language OOD results.
Our own trajectories and class counts offer concrete reasons to be cautious
about transferring the word “ambiguous” across experiments.

</details>

### Does equalizing update count rescue the selection?

Compare the one-third ambiguous selection at 240 and 720 optimizer updates.
The matched random subsets get exactly the same two budgets. The full-pool
baseline has 720 updates.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** at 720 updates, will the high-variability subset overtake its class-matched control on separate-writer accuracy?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    keys = ['ambiguous_1000', 'ambiguous_1000_matched', 'ambiguous_1000_equal_updates', 'ambiguous_1000_matched_equal_updates', 'full']

if MAIN:
    labels = ['Ambiguous\n240 steps', 'Matched random\n240 steps', 'Ambiguous\n720 steps', 'Matched random\n720 steps', 'Full pool\n720 steps']

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

if MAIN:
    for cart_ax, metric, ylabel in zip(cart_axes, ('accuracy', 'cross_entropy'), ('Separate-writer accuracy', 'Separate-writer cross entropy')):
        cart_values = cart_torch.stack([cart_evaluated['refits'][key]['separate_writers'][metric] for key in keys])
        cart_ax.bar(range(5), cart_values.mean(1), color=['C0', 'C1', 'C0', 'C1', 'gray'], alpha=0.65)
        for seed in range(5):
            cart_ax.scatter(cart_np.arange(5) + (seed - 2) * 0.04, cart_values[:, seed], color='black', s=15)
        cart_ax.set_xticks(range(5), labels=labels, fontsize=8)
        cart_ax.set_ylabel(ylabel)
        if metric == 'accuracy':
            cart_ax.set_ylim(0, 1.02)
        else:
            cart_ax.set_ylim(bottom=0)

if MAIN:
    cart_show_figure(cart_fig, 'cartography_equal_updates')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_64_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What did the extra updates buy?

<details><summary>Answer</summary>

Both one-third groups improve in mean separate-writer accuracy. The matched random subset stays ahead at 720 updates.

</details>

### Which classes and examples changed?

An average can hide a class that has nearly disappeared from the training set.
The first heatmap compares per-class accuracy for the one-third selections and
controls. The second figure pairs each selected model with the corresponding
full-pool seed and counts held-out examples that were gained or lost. A gain
means selected-only correct; a loss means full-pool-only correct. Shared errors
are excluded, so the two counts need not sum to the test-set size.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** which digits will lose the most accuracy after high-variability selection? Will matching class counts reproduce the same losses? Then check how many individual predictions change in each direction within each seed.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    keys = ['full', 'easy_1000', 'easy_1000_matched', 'hard_1000', 'hard_1000_matched', 'ambiguous_1000', 'ambiguous_1000_matched', 'uniform_1000']

if MAIN:
    cart_values = cart_torch.stack([cart_evaluated['refits'][key]['separate_writers']['class_accuracy'].mean(0) for key in keys])

if MAIN:
    cart_fig, cart_ax = cart_plt.subplots(figsize=(11, 5.5), constrained_layout=True)

if MAIN:
    image = cart_ax.imshow(cart_values, cmap='viridis', vmin=0, vmax=1, aspect='auto')

if MAIN:
    cart_ax.set_xticks(range(10))

if MAIN:
    cart_ax.set_yticks(range(len(keys)), labels=[k.replace('_1000', '').replace('_', ' ') for k in keys])

if MAIN:
    cart_ax.set(xlabel='Digit class', title='Separate-writer accuracy by class · five-run mean')

if MAIN:
    for cart_i in range(len(keys)):
        for j in range(10):
            cart_ax.text(j, cart_i, f'{cart_values[cart_i, j]:.2f}', ha='center', va='center', fontsize=8, color='white' if cart_values[cart_i, j] < 0.6 else 'black')

if MAIN:
    cart_fig.colorbar(image, ax=cart_ax, label='Accuracy')

if MAIN:
    cart_show_figure(cart_fig, 'cartography_class_accuracy')

if MAIN:
    cart_fig, cart_ax = cart_plt.subplots(figsize=(9, 4), constrained_layout=True)

if MAIN:
    full_correct = cart_evaluated['refits']['full']['separate_writers']['correct']

if MAIN:
    for j, cart_name in enumerate(('easy', 'hard', 'ambiguous', 'uniform')):
        correct = cart_evaluated['refits'][f'{cart_name}_1000']['separate_writers']['correct']
        gains = (correct & ~full_correct).sum(1)
        losses = (~correct & full_correct).sum(1)
        cart_ax.scatter(cart_torch.full((5,), j - 0.1), gains, color='C0', alpha=0.7, label='Gained versus full' if j == 0 else None)
        cart_ax.scatter(cart_torch.full((5,), j + 0.1), -losses, color='C3', alpha=0.7, label='Lost versus full' if j == 0 else None)

if MAIN:
    cart_ax.axhline(0, color='gray', lw=1)

if MAIN:
    cart_ax.set_xticks(range(4), labels=['Easy', 'Hard', 'Ambiguous', 'Uniform random'])

if MAIN:
    cart_ax.set(ylabel='Held-out examples gained (+) or lost (−)', title='One-third selections · each point is a paired seed')

if MAIN:
    cart_ax.legend()

if MAIN:
    cart_show_figure(cart_fig, 'cartography_paired_changes')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_66_0.png" width="1050">
<img src="media/cart_66_1.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Try It Yourself - choose a region and actually retrain

Change `region`, `retained`, `seed` or `epochs` below. For 300, 1,000 or 2,000 images, use the earlier class-count plot to predict which digits may suffer. For other sizes, compare your prediction with the counts shown after the run.

The cell trains fresh networks on your selection and a newly sampled class-matched control using the same initialization seed.

Use 90 epochs at 1,000 retained examples to repeat the equal-update question.
These experiments reuse the holdouts after we have already inspected results,
so treat new choices as exploration. Do not silently promote your favorite play
setting into the frozen experiment above.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Commit the region, size, seed and epochs, then forecast its freshly retrained performance against its paired class-matched random control.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def retraining_play(train, mapping, evaluation, methods, region='ambiguous', size=1000, seed=166000, epochs=30):
    if region not in ('easy', 'hard', 'ambiguous'):
        raise ValueError('Choose easy, hard or ambiguous.')
    stats = mapping['statistics']['clean']['end']
    score = stats['variability' if region == 'ambiguous' else 'confidence'][0]
    selected = methods.select_indices(score, size, largest=region != 'hard').sort().values
    random = methods.matched_random_indices(train['y'], selected, seed + 1)
    indices = cart_torch.stack([selected, random])
    run = methods.train_ensemble(train['x'][indices], train['y'][indices], [seed, seed], epochs=epochs, record=False)
    return dict(region=region, indices=indices, run=run, evaluation={name: methods.evaluate_models(run['parameters'], split['x'], split['y']) for name, split in evaluation.items()}, exploratory_holdout_reuse=True)

if MAIN:
    region = 'ambiguous'

if MAIN:
    retained = 1000

if MAIN:
    seed = 166000

if MAIN:
    epochs = 30

if MAIN:
    cart_play = retraining_play(cart_train, mapping, evaluation, cart_methods, region, retained, seed, epochs)

if MAIN:
    cart_torch.save(cart_play, native_directory / 'play.pt')

if MAIN:
    cart_fig, cart_axes = cart_plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)

if MAIN:
    for cart_index, cart_label in enumerate(('Selected', 'Class-matched random')):
        cart_axes[0].plot(range(1, epochs + 1), cart_play['run']['loss'][:, cart_index], label=cart_label)
        cart_counts = cart_torch.bincount(cart_train['y'][cart_play['indices'][cart_index]], minlength=10)
        cart_axes[1].plot(range(10), cart_counts, 'o-' if cart_index == 0 else 'x--', label=cart_label)
        results = [float(cart_play['evaluation'][name]['accuracy'][cart_index]) for name in ('same_source', 'separate_writers')]
        cart_axes[2].bar(cart_np.arange(2) + (cart_index - 0.5) * 0.32, results, width=0.32, label=cart_label)

if MAIN:
    cart_axes[0].set(xlabel='Epoch', ylabel='Training cross entropy')

if MAIN:
    cart_axes[1].set(xlabel='Digit class', ylabel='Retained images')

if MAIN:
    cart_axes[1].set_xticks(range(10))

if MAIN:
    cart_axes[2].set_xticks(range(2), labels=['Same source', 'Separate writers'])

if MAIN:
    cart_axes[2].set(ylabel='Held-out accuracy', ylim=(0, 1.02))

if MAIN:
    for cart_ax in cart_axes:
        cart_ax.legend(fontsize=8)

if MAIN:
    cart_show_figure(cart_fig, 'cartography_real_play')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cart_68_0.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What did the map tell us?

You implemented the coordinates, a training loop that records both logging
conventions, a controlled noise-diagnosis experiment, and actual retraining from
selected data. The result separates three questions that can otherwise blur
together: whether an example is learned late, whether its label is wrong, and
whether keeping it improves a new model.

Confidence was fairly stable across mapping seeds here, while variability and
selection membership were less stable. Low confidence found many injected label
errors, yet it also selected useful clean training examples. High variability
was not a universal best-subset rule. Class coverage and optimizer-update count
both mattered, and neither alone explained every difference.

### Limitations and further research

- The MLP and linear model are small digit classifiers. The separate-writer
  split tests a particular source-defined generalization setting, not the paper's
  independently collected language challenge sets.
- Noise is a fixed cyclic 10% corruption with known original labels. Real label
  ambiguity, systematic annotation conventions and naturally occurring errors
  require a separate audit; the detector's measured precision does not transfer
  automatically.
- There are five fixed mapping seeds and five retraining seeds. Selection uses
  one prescribed map. The result does not average across independent datasets,
  mapping-seed choices or alternative optimizers.
- The primary comparisons fix epochs. The 720-update control covers only the
  one-third ambiguous subset and its matched random controls. Mapping itself
  also costs a full training run; pruning does not make this initial cost vanish.
- A map loses temporal order and depends on the probability scale. It is not an
  estimate of an example's causal contribution, a posterior uncertainty measure,
  or evidence that an input is inherently easy or ambiguous.

For deeper self-study, explain why permuting epochs leaves every coordinate
unchanged but may change a forgetting count. Compare the same top-1,000 region
across all five mapping seeds. Design a class-stratified selection rule, fix its
budget and training schedule in advance, then reserve new evaluation data before
claiming an improvement. Identify which assumptions would have to change to
apply this notebook to fine-tuning a language model.

## Reading

- Swayamdipta et al. (2020), [Dataset Cartography: Mapping and Diagnosing Datasets
  with Training Dynamics](https://aclanthology.org/2020.emnlp-main.746/): start
  with Sections 2–3, then the noise experiment and Appendix A.1. Compare its
  model, task and evaluation setting with the claims supported here.
- [Authors' implementation](https://github.com/allenai/cartography): inspect
  `cartography/classification/run_glue.py` for the logging time and
  `cartography/selection/train_dy_filtering.py` for population variability.
  The code stores correctness as a count; our displayed fraction divides by epochs.
- [UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49),
  Alpaydin and Kaynak (1998), CC BY 4.0. The frozen source manifest records every
  selected row and checksum.

### Optional reproducibility checks

The following cell repeats two full mapping runs separately and compares all
of their snapshots and final parameters with the scheduled runs. An independent
NumPy calculation checks the real-data coordinates. The earlier learner test
also compared your training loop with ordinary `torch.nn` and `torch.optim.SGD`.
These checks support the figures; they are not a substitute for interpreting them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    checks = cart_reference_checks(cart_train, mapping, cart_methods)

if MAIN:
    print('Separate full training and independent NumPy coordinate checks passed.')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

Imagine your retrained model wins on the ambiguous subset. Which comparison
tests whether that win comes from seeing different class proportions? Use the
class counts to name one difference a size-matched draw can leave uncontrolled.
Then compare the two training budgets. Write down what one more paired seed
would tell you, and which claim would still require new test images.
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
Would you inspect the same 300 images if you had saved just six epochs? We'll come back to this question after two experiments with masks and one with an eight-epoch history.

Make all five predictions first. Write one sentence for each explaining which result from the lesson you used. This [Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)-style quiz is worth **15 points**. Choose one interval per question. Only the right interval earns points. Your score stays in this notebook.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Leave just one out · Easy · 2 points

**From the lesson.** You added 0.2 to each of 24 fitted coefficients and subtracted $12\times 0.2$ from the intercept. Every prediction on a size-12 mask stayed the same.

**This question changes** the mask size at prediction time. Use the same two fitted predictors and the same intercept correction.

```diff
- gauge_masks = sample_subsets(24, 12, 48, 615).double()
+ gauge_masks = sample_subsets(24, 23, 48, 615).double()
  original = gauge_masks @ gauge_w + gauge_b
  shifted = gauge_masks @ (gauge_w + offset) + gauge_b - 12 * offset
```

**What is the mean of `shifted - original` across the 48 new masks?**

| a | b | c | d | e |
|---|---|---|---|---|
| below −1.8 | $[-1.8,-0.2)$ | $[-0.2,0.2)$ | $[0.2,1.8)$ | at least 1.8 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. A mask and its opposite · Hard · 3 points

**From the lesson.** Your toy response included the option of adding a product of two membership differences. The least-squares baseline in the digit study fitted one coefficient per image and a free intercept.

**This question changes** the training design and target for that same least-squares fit. Pair each mask with the mask containing all the other images. Give the fit just the product as its target. The column numbers below are zero-based.

```diff
- result['least_squares'] = least_squares_datamodel(x, y)
+ half = sample_subsets(24, 12, 384, 731).double()
+ x = dm_torch.cat([half, 1 - half])
+ y = ((x[:, 1] - x[:, 2]) * (x[:, 7] - x[:, 8]))[:, None]
+ result['least_squares'] = least_squares_datamodel(x, y)
```

On 256 fresh size-12 masks (seed 732), **what is the test MSE of the linear fit divided by the test MSE of predicting the training mean?** Both models see exactly the same 768 training rows.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.25 | $[0.25,0.90)$ | $[0.90,1.10)$ | $[1.10,2)$ | at least 2 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. The same dot on the map · Medium · 3 points

**From the lesson.** Your hand-built assigned-label probabilities were `[0.05, 0.08, 0.16, 0.32, 0.55, 0.73, 0.87, 0.95]`. With one rival class, the assigned label won on four of eight epochs.

**This question changes** the rivals. Keep the assigned-label probability exactly as it was at each epoch. Split everything left over equally between nine other classes. Use `cart_values = history` from the first curve. Label 0 is still the assigned label.

```diff
- logits = cart_torch.stack([cart_values.log(), (1 - cart_values).log()], dim=-1)[:, None, None]
+ rest = ((1 - cart_values) / 9)[:, None].expand(-1, 9)
+ logits = cart_torch.cat([cart_values[:, None], rest], dim=1).log()[:, None, None]
  point = training_statistics(logits, cart_torch.zeros(1, 1, dtype=cart_torch.long))
```

**How much does correctness change, in percentage points?** Subtract the old fraction of epochs won from the new one and multiply by 100.

| a | b | c | d | e |
|---|---|---|---|---|
| below −35 | $[-35,-15)$ | $[-15,15)$ | $[15,35)$ | at least 35 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Which labels should you check? · Hard · 3 points

**From the lesson.** You deliberately changed 300 labels among 3,000 digits. Inspecting the 300 lowest-confidence examples in each noisy run found an average of 266.8 changed labels. Uniform inspection would find 30 in expectation.

**This question changes** the ranking. Inspect the 300 examples with the **highest variability** of the probability of their assigned label. Keep all 30 epoch-end snapshots. The minus sign is there because `retrieval_curve` inspects the smallest scores first.

```diff
- noisy_score = mapping['statistics']['noisy']['end']['confidence'][replicate]
+ noisy_score = -mapping['statistics']['noisy']['end']['variability'][replicate]
  methods.retrieval_curve(noisy_score, train['changed'], budgets)
```

**How many changed labels does this find on average?** Count hits separately for seeds 161100–161104, then take the mean. The maximum is 300.

| a | b | c | d | e |
|---|---|---|---|---|
| below 10 | $[10,45)$ | $[45,120)$ | $[120,240)$ | at least 240 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Six snapshots to choose 300 images · Hard · 4 points

**From the lesson.** Early and late windows gave different sets of high-variability images. Repeating the final checkpoint erased all temporal variation.

**This question changes** how often you save a snapshot. Use the same noisy runs as Q4 and keep epochs 1, 6, 11, 16, 21 and 26. The models have already trained for all 30 epochs. Adapt the lesson's comparison of 1,000 clean examples to our 300-image inspection budget.

```diff
- stats = mapping['statistics']['clean']['end']
+ run = mapping['runs']['noisy']
+ labels = cart_train['noisy_y'].expand(5, -1)
+ stats = training_statistics(run['end_logits'][::5], labels)
- left = select_indices(stats[metric][cart_replicate], 1000, largest=largest)
+ left = select_indices(stats['variability'][cart_replicate], 300, largest=True)
```

For each seed, compare this set with the 300 most variable examples using all 30 snapshots. **What is the mean Jaccard overlap across the five seeds?** Divide intersection size by union size within each seed before averaging.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.12 | $[0.12,0.40)$ | $[0.40,0.65)$ | $[0.65,0.90)$ | at least 0.90 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

Use one letter from `a` to `e` for each answer. Name a result from the lesson in each reason.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell contains the key and scores your predictions. Finish all five answers before opening it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    dm_sys.path.append(str(dm_ROOT / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz

    quiz = Quiz(
        {
            "Q1": Interval("e", points=2),
            "Q2": Interval("c", points=3),
            "Q3": Interval("d", points=3),
            "Q4": Interval("a", points=3),
            "Q5": Interval("b", points=4),
        }
    )
    quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal Q1 · Leave just one out</summary>

**e.** All 48 masks from seed 615 gave the same shift of **+2.2**. The size-12 control gave zero to numerical precision.

**The mental model.** The offset demonstration in Part 1 counted one extra 0.2 for each included image. You added $23\times0.2$ to the sum and took $12\times0.2$ out of the intercept. Any choice of 23 images leaves $11\times0.2$.

**If you chose c**, write down the condition that made the cancellation work. It was the number of ones in a mask, even if the sample contained many different masks.

</details>

<details>
<summary>Reveal Q2 · A mask and its opposite</summary>

**c.** With training seed 731 and test seed 732, both predictors had test MSE **0.274217**, a ratio of **1.000**. On the same masks with just the first difference as the response, the linear fit's MSE fell below $10^{-20}$ while the mean predictor's was 0.554688.

**The mental model.** The least-squares baseline centered each column. Each paired mask now contributes the negative of its partner's centered input. Complementing the mask flips both differences, leaving their product unchanged. Each pair therefore contributes zero to the centered input–response cross-product. The minimum-norm fit keeps only the mean.

**If you chose a**, the response is indeed deterministic. Try representing it with a sum of per-image weights and ask what the sum must do on the complement.

</details>

<details>
<summary>Reveal Q3 · The same dot on the map</summary>

**d.** The assigned class won six times out of eight, up from four. That is **+25 percentage points**. Both deterministic histories gave confidence 0.46375 and population SD 0.33749.

**The mental model.** The map uses only assigned-label probabilities. Correctness compares each of them with the strongest rival. With nine equal rivals the threshold solves $p>(1-p)/9$, so the 0.16 and 0.32 epochs now count as wins.

**If you chose c**, look at one epoch with probability 0.32. A single rival gets 0.68. Nine equal rivals each get about 0.076.

</details>

<details>
<summary>Reveal Q4 · Which labels should you check?</summary>

**a.** In seed order 161100–161104, high variability found **3, 6, 4, 4 and 1** changed labels, a mean of **3.6**. Low confidence found 265, 267, 266, 267 and 269. Even uniform inspection would find more errors in expectation than high variability did here.

**The mental model.** Look back at the feasible boundary on the training map. A probability stuck near zero has little room to vary. An image whose assigned label the model steadily rejects can stand out by low confidence and never appear among the largest swings.

**If you chose e**, picture a clean example whose probability rises from 0.05 to 0.95 during learning. Compare its spread with a wrong label that stays close to 0.05.

</details>

<details>
<summary>Reveal Q5 · Six snapshots to choose 300 images</summary>

**b.** Jaccard overlaps for seeds 161100–161104 were **0.195, 0.285, 0.293, 0.250 and 0.242**. The mean was **0.253**. Repeating the comparison for the *lowest-confidence* 300 gave **0.966**.

**The mental model.** The window experiment in Part 2 showed that a history can contain a short burst of change. Sampling every fifth epoch can miss that burst or give one unusual snapshot a large share of the variance. The same schedule preserved most low-confidence selections here.

**If you chose e**, a long training span still leaves gaps between observations. For a Jaccard overlap of 0.25, two 300-image lists share only 120 images, since $120/(600-120)=0.25$.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Reproduce the first seed in Q4, then raise the inspection budget to 600. Predict whether the number of discoveries will double.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    # Reproduce the first noisy-label run, then change the inspection budget.
    inspect = 300
    variation = mapping["statistics"]["noisy"]["end"]["variability"][0]
    selected = select_indices(variation, inspect, largest=True)
    found = int(cart_train["changed"][selected].sum())
    print(f"Found {found} changed labels in {inspect} images. Random expectation: {inspect / 10:g}.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Run all five comparisons

This cell rebuilds the measurements and checks each answer against the written key.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    from bisect import bisect_right


    # Q1. Hold the size-12 intercept correction fixed on both panels.
    def quiz_offset(size):
        masks = sample_subsets(24, size, 48, 615).double()
        original_pred = masks @ gauge_w + gauge_b
        shifted_pred = masks @ (gauge_w + 0.2) + gauge_b - 12 * 0.2
        return shifted_pred - original_pred


    quiz_shift = [float(quiz_offset(size).mean()) for size in (12, 23)]
    print("Q1  Mean differences for 12 and 23 members:", quiz_shift)


    # Q2. Give the linear model every mask and its complement.
    def quiz_interaction(masks):
        return ((masks[:, 1] - masks[:, 2]) * (masks[:, 7] - masks[:, 8]))[:, None]


    quiz_half = sample_subsets(24, 12, 384, 731).double()
    quiz_design = dm_torch.cat([quiz_half, 1 - quiz_half])
    quiz_test = sample_subsets(24, 12, 256, 732).double()
    quiz_all = dm_torch.cat([quiz_design, quiz_test])
    assert len(quiz_all.unique(dim=0)) == len(quiz_all)
    quiz_mse = {}
    for response, train_y, test_y in (
        ("Product", quiz_interaction(quiz_design), quiz_interaction(quiz_test)),
        (
            "Difference",
            quiz_design[:, 1:2] - quiz_design[:, 2:3],
            quiz_test[:, 1:2] - quiz_test[:, 2:3],
        ),
    ):
        fit = least_squares_datamodel(quiz_design, train_y)
        prediction = quiz_test @ fit["weights"] + fit["bias"]
        quiz_mse[response] = [
            float((test_y - train_y.mean()).square().mean()),
            float((test_y - prediction).square().mean()),
        ]
    print("Q2  Test MSE for the mean and linear predictors:", quiz_mse)


    # Q3. The assigned class keeps the same probability at every epoch.
    def quiz_history(rivals):
        p = cart_torch.tensor([0.05, 0.08, 0.16, 0.32, 0.55, 0.73, 0.87, 0.95])
        rest = ((1 - p) / rivals)[:, None].expand(-1, rivals)
        logits = cart_torch.cat([p[:, None], rest], dim=1).log()[:, None, None]
        point = training_statistics(logits, cart_torch.zeros(1, 1, dtype=cart_torch.long))
        return {key: float(value.item()) for key, value in point.items()}


    quiz_histories = [quiz_history(rivals) for rivals in (1, 9)]
    print("Q3  One and nine rivals:", quiz_histories)

    # Q4–Q5. All five noisy-label runs contribute once. Keep IDs paired within each run.
    quiz_logits = mapping["runs"]["noisy"]["end_logits"]
    quiz_labels = cart_train["noisy_y"].expand(5, -1)
    quiz_full = training_statistics(quiz_logits, quiz_labels)
    quiz_sparse = training_statistics(quiz_logits[::5], quiz_labels)
    quiz_hits, quiz_overlaps = {}, {}
    for metric, high in (("confidence", False), ("variability", True)):
        counts, overlaps = [], []
        for full, sparse in zip(quiz_full[metric], quiz_sparse[metric], strict=True):
            # retrieval_curve inspects the smallest scores first.
            result = retrieval_curve(
                -full if high else full, cart_train["changed"], cart_torch.tensor([300])
            )
            counts.append(int(result["found"].item()))
            original_set = select_indices(full, 300, largest=high)
            sparse_set = select_indices(sparse, 300, largest=high)
            overlaps.append(float(selection_overlap(original_set, sparse_set)))
        quiz_hits[metric], quiz_overlaps[metric] = counts, overlaps
        print(f"Q4  {metric}, errors found: {counts}, mean {dm_np.mean(counts):.1f}")
        print(f"Q5  {metric}, overlaps: {dm_np.round(overlaps, 3)}, mean {dm_np.mean(overlaps):.4f}")

    quiz_fig = cart_plt.figure(figsize=(13, 7), layout="constrained")
    quiz_grid = quiz_fig.add_gridspec(2, 6)
    qa, qb, qc = [quiz_fig.add_subplot(quiz_grid[0, i : i + 2]) for i in (0, 2, 4)]
    qd, qe = [quiz_fig.add_subplot(quiz_grid[1, i : i + 3]) for i in (0, 3)]
    navy, orange = "#215585", "#bb4b23"
    qa.bar(["12", "23"], quiz_shift, color=navy)
    qa.axhline(0, color="#566674", lw=0.8)
    qa.set(
        title="Q1 · Shift every coefficient", xlabel="Members in a mask", ylabel="Mean prediction shift"
    )
    for i, (name, shade) in enumerate((("Mean", navy), ("Linear", orange))):
        qb.bar(
            dm_np.arange(2) + (i - 0.5) * 0.38,
            [v[i] for v in quiz_mse.values()],
            0.38,
            color=shade,
            label=name,
        )
    qb.set(
        title="Q2 · Additive or joint?",
        xlabel="Target response",
        ylabel="Test MSE",
        xticks=[0, 1],
        xticklabels=list(quiz_mse),
    )
    qb.legend(fontsize=9)
    for i, (point, shade) in enumerate(zip(quiz_histories, (navy, orange), strict=True)):
        qc.bar(
            dm_np.arange(3) + (i - 0.5) * 0.38,
            list(point.values()),
            0.38,
            color=shade,
            label="One rival" if i == 0 else "Nine rivals",
        )
    qc.set(
        title="Q3 · Divide the rival mass",
        xlabel="Training statistic",
        ylabel="Value",
        ylim=(0, 1),
        xticks=[0, 1, 2],
        xticklabels=["Mean", "SD", "Correct"],
    )
    qc.legend(fontsize=9, ncols=2)
    quiz_seeds = mapping["runs"]["noisy"]["seeds"]
    for metric, label, shade, symbol in (
        ("confidence", "Low confidence", navy, "o"),
        ("variability", "High variability", orange, "D"),
    ):
        qd.scatter(range(5), quiz_hits[metric], color=shade, marker=symbol, label=label)
        qe.scatter(range(5), quiz_overlaps[metric], color=shade, marker=symbol, label=label)
    qd.axhline(30, color="#566674", linestyle="--", label="Random mean")
    qd.set_yscale("log")
    qd.set(
        title="Q4 · Inspect 300 images",
        ylabel="Errors found (log scale)",
        yticks=[1, 3, 10, 30, 100, 300],
        yticklabels=["1", "3", "10", "30", "100", "300"],
        ylim=(0.7, 450),
    )
    qe.set(title="Q5 · Keep six epochs", ylabel="Jaccard overlap", ylim=(0, 1.05))
    for axis in (qd, qe):
        axis.set(xlabel="Training seed", xticks=range(5), xticklabels=quiz_seeds)
    qd.legend(fontsize=9, loc="center right", bbox_to_anchor=(1, 0.69), ncols=2)
    qe.legend(fontsize=9, loc="center")
    quiz_fig.suptitle("What does the summary leave out?", fontsize=15)
    cart_plt.show()

    quiz_edges = {
        "Q1": [-1.8, -0.2, 0.2, 1.8],
        "Q2": [0.25, 0.9, 1.1, 2.0],
        "Q3": [-35, -15, 15, 35],
        "Q4": [10, 45, 120, 240],
        "Q5": [0.12, 0.40, 0.65, 0.90],
    }
    quiz_values = {
        "Q1": quiz_shift[1],
        "Q2": quiz_mse["Product"][1] / quiz_mse["Product"][0],
        "Q3": 100 * (quiz_histories[1]["correctness"] - quiz_histories[0]["correctness"]),
        "Q4": dm_np.mean(quiz_hits["variability"]),
        "Q5": dm_np.mean(quiz_overlaps["variability"]),
    }
    for name, value in quiz_values.items():
        assert dm_np.isfinite(value)
        letter = "abcde"[bisect_right(quiz_edges[name], value)]
        assert quiz.questions[name].key == letter, f"{name} measured {value}, which falls in {letter}"
    print("The key matches the runs.", {name: item.key_text for name, item in quiz.questions.items()})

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
<details>
<summary>Help - how should I read this figure?</summary>

In Q1 the change is measured relative to the original predictor. In Q2 compare the colours within each target. Only the difference is exactly representable. In Q3 the two bars separate at correctness. Q4 uses a log scale to show counts from one to nearly 300, with the random expectation dashed. In Q5 compare dots above the same training seed. The two rankings use identical snapshots.

</details>

## What this quiz tested

- The equivalence of two coefficient vectors can depend on mask size.
- In a paired design, a deterministic interaction can have zero linear signal.
- The same position on a training map can correspond to different classification accuracy.
- Looking for unstable assignments and looking for wrong labels can select very different images.
- A logging schedule that preserves a confidence ranking may change a variability ranking.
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
## Compare the two protocols

Which result estimates a relationship across different subset-trained classifiers, and which uses histories within a training run? Explain why an epoch, seed, query or image pair cannot automatically count as an independent experimental unit. Design a new contrast on paper before changing the existing frozen experiments. Keep all proposed modifications exploratory until explicitly adopted.
'''

