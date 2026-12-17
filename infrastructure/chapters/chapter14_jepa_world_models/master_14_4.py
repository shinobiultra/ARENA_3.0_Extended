# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One predictive core, several choices", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "Time and sound", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "Motion and content", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Across modalities", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "The same probes for all", "icon": "5-circle-fill", "subtitle": "(10%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [14.4] The JEPA Family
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
TODO
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
TODO
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One predictive core, several choices

You'll write the pieces every JEPA shares (a masked average, a loss on latents, an EMA update, a collapse check) and assemble them into one core whose teacher and loss are switches. Then you'll see which switch each paper flips.

> ##### Learning Objectives
>
> - Implement a loss on latents with three distances (L1, L2, 1 - cosine), and a teacher that is an EMA copy, a frozen network or the student itself
> - Test the choices that matter: a frozen teacher never changes, EMA with momentum 1 does nothing, a shared teacher collapses
> - Compare the choices that five papers made, in one table

### 2️⃣ Time and sound

You'll train the core on a generated two-tone time series (TS-JEPA) and on generated sounds as log-mel spectrograms (A-JEPA), with the teacher's contract written into the loss, and ask what each encoder learned without being told.

> ##### Learning Objectives
>
> - Implement random patch masks, a series with known frequencies, and a log-mel spectrogram, each with an independent test
> - Implement the masked-prediction step, with a teacher that sees the whole input and a variant that sees only the visible patches
> - Read a frequency and a pitch out of the learned representation with a probe, against a shuffled-pair, a collapsed and a random control

### 3️⃣ Motion and content

You'll build MC-JEPA's two objectives on moving digits: a flow branch that warps one frame onto the next, and a content branch trained with VICReg. Then you'll make a clip with one digit's looks and another's motion.

> ##### Learning Objectives
>
> - Implement the flow warp and the VICReg loss, and test both against hand-worked examples
> - Train a shared encoder with both objectives, and read content and velocity out of it
> - Intervene: swap content and motion between clips, and ablate motion, before claiming that a branch "knows" anything

### 4️⃣ Across modalities

You'll train VL-JEPA (predict a frozen text encoder's embedding of a caption from frozen CLIP features of a photo) and LLM-JEPA (an embedding-prediction term next to GPT-2's language-modelling loss on descriptions and regular expressions).

> ##### Learning Objectives
>
> - Implement the bidirectional InfoNCE loss and a retrieval score, and compare retrieval with CLIP's own zero-shot scores
> - Implement the LLM-JEPA objective: last-token embeddings of two views, and a cosine distance next to the language-modelling loss
> - Predict whether an auxiliary embedding-prediction term helps a language model write the regular expression

### 5️⃣ The same probes for all

You'll fit the same probe, with the same data split and the same ridge strength search, to every encoder, and put the five worlds in one figure beside their shuffled-pair, collapsed and random twins.

> ##### Learning Objectives
>
> - Implement a ridge probe and a normalised probe error, and select the ridge on data the reported error never sees
> - Check that each collapsed twin actually collapsed, with a feature spread and an effective rank
> - Judge which of the five results would survive another seed, and which would not

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. Each changes one choice in a run you made, and you predict the result before you see it.

> ##### Learning Objectives
>
> - Predict what happens to a representation when a paper's choice is swapped for another
> - Name the result from this lesson your prediction rests on
> - Find where your picture of teachers, losses or contracts breaks

### ☆ Bonus

What this lesson doesn't show, reading cards for nine more JEPAs (with the objective and the teacher update of each), a 3D-JEPA exercise, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

TODO
'''

# ! CELL TYPE: code
# ! FILTERS: [~]
# ! TAGS: []

from IPython import get_ipython

ipython = get_ipython()
ipython.run_line_magic("load_ext", "autoreload")
ipython.run_line_magic("autoreload", "2")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import copy
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display
from tqdm.auto import tqdm

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter14_jepa_world_models"
section = "part4_jepa_family"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part4_jepa_family.tests as tests
import part4_jepa_family.utils as utils

pd.set_option("display.width", 200)

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ One predictive core, several choices
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The shape of every JEPA

Every model in this lesson does the same thing. It takes two views of one example (a signal's past and its future, a spectrogram with a hole in it, a photo and its caption) and trains a network to **predict the representation of one view from the other**. Not the pixels, not the samples: the representation.

Three parts do the work:

- a **context encoder** $f_\theta$ turns the visible view into a representation;
- a **predictor** $g_\phi$ turns that into a guess about the representation of the hidden view;
- a **teacher** $f_{\bar\theta}$ produces the representation the guess is compared with (the **target**), and its output is never trained to be easy to predict.

$$L = d\big(g_\phi(f_\theta(x_{\text{context}})),\ \operatorname{sg}[f_{\bar\theta}(x_{\text{target}})]\big)$$

where $\operatorname{sg}$ means "no gradient flows through this". [14.1] built this with I-JEPA and showed what happens when you remove the teacher's slow update and the stop-gradient: the loss goes to zero and the representation collapses to a constant.

What differs from paper to paper is exactly three things, and this lesson makes each of them a **switch** in one piece of code:

- **the teacher**: an **EMA** of the encoder (I-JEPA, V-JEPA, TS-JEPA, A-JEPA), a **frozen** network that never changes (3D-JEPA, US-JEPA, VL-JEPA's text side), or the student itself (nothing keeps it from collapsing, so it's our control);
- **the distance** $d$: squared L2 (I-JEPA, A-JEPA), L1 (V-JEPA, TS-JEPA), 1 - cosine (3D-JEPA, LLM-JEPA), or InfoNCE (VL-JEPA, in Part 4);
- **the mask**: which part the encoder sees and which part it must predict.

The next four exercises are the parts every instance needs. The fifth builds the core out of them.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `masked_mean`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Compute the average of the visible tokens, shape `(batch, features)`. A hidden token must contribute neither to the sum nor to the count: a zero-filled hidden token would dilute the mean and leak how many tokens were hidden. Keep it differentiable for the visible values, and raise a `ValueError` if a row has no visible token.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def masked_mean(tokens, visible):
    """tokens: (batch, n_tokens, features); visible: (batch, n_tokens) bools. Returns (batch, features)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    weights = visible.to(tokens.dtype)[..., None]
    count = weights.sum(dim=1)
    if t.any(count == 0):
        raise ValueError("each context needs a visible token")
    return (tokens * weights).sum(dim=1) / count
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_masked_mean(masked_mean)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Multiply by a float mask and divide by the mask's sum, not by the number of tokens.

</details>

<details><summary>Expected output</summary>

The test should print `All tests in `test_masked_mean` passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `jepa_mse`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Return the mean squared difference between the prediction and the target, with **the target treated as a constant**: no gradient may reach it. This is the stop-gradient of the formula above.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def jepa_mse(prediction, target):
    """The squared-L2 latent loss with a stop-gradient on the target."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return ((prediction - target.detach()) ** 2).mean()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_jepa_mse(jepa_mse)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`target.detach()` is the stop-gradient.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ema_update`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Move every teacher parameter towards the matching student parameter, in place: $\bar\theta \leftarrow m\,\bar\theta + (1-m)\,\theta$. It is an update of numbers, not a step of an optimiser, so it must not build a gradient graph. A momentum of 1 must leave the teacher unchanged, and 0 must copy the student.

`teacher` and `student` are iterables of tensors (for example `net.parameters()`).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ema_update(teacher, student, momentum):
    """In place: teacher <- momentum * teacher + (1 - momentum) * student, parameter by parameter."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not 0 <= momentum <= 1:
        raise ValueError("momentum must be in [0,1]")
    with t.no_grad():
        for target, source in zip(teacher, student, strict=True):
            target.mul_(momentum).add_(source, alpha=1 - momentum)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ema_update(ema_update)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`target.mul_(momentum).add_(source, alpha=1 - momentum)` inside `torch.no_grad()`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `collapse_statistics`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Given embeddings `(n, d)` as a numpy array, return the **variance of each coordinate** and the **effective rank** $\exp(H(p))$, where $p_i \propto \sigma_i^2$ are the normalised squared singular values of the centred matrix and $H$ is their entropy. A constant embedding (even a non-zero one) has variance 0 and effective rank 0. Two equally spread directions have rank 2.

The effective rank counts the directions in which the representation varies, and it is the second collapse check of 14.1 (the first was the feature spread). Both are diagnostics, not scores: a representation can have a high rank and still be useless.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def collapse_statistics(embeddings):
    """Return (per-coordinate variance, effective rank) of an (n, d) array."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    variance = np.mean(centered**2, axis=0)
    energy = np.linalg.svd(centered, compute_uv=False) ** 2
    if energy.sum() < 1e-20:
        return variance, 0.0
    p = energy[energy > 1e-20] / energy.sum()
    return variance, float(np.exp(-np.sum(p * np.log(p))))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_collapse_statistics(collapse_statistics)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Centre first. The covariance eigenvalues are proportional to the squared singular values of the centred matrix.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The core, with switches

Now we put the three parts together. `JEPACore` holds the context encoder, the predictor and a teacher, and exposes the two things a training loop needs: the **target** for an input, and the **distance** between a prediction and a target. The switches are the arguments:

- `teacher="ema"`: the teacher starts as a copy of the encoder and follows it by `ema_update` after each step;
- `teacher="frozen"`: the teacher is a network you hand in (a copy of the encoder if you don't), and nothing ever changes it;
- `teacher="shared"`: the teacher **is** the encoder, and the gradient flows through the target too. This is the control that collapses. We only use it to show what the other two prevent;
- `loss="l1" | "l2" | "cos"`: the distance, taken as a mean over everything (the cosine one is $1-\cos$, per token).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `JEPACore`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Fill in the four places:

- `__init__`: build the teacher for each setting. An EMA or frozen teacher gets `requires_grad_(False)` on every parameter. An unknown teacher name is a `ValueError`;
- `target(inputs)`: the teacher's output. For `"ema"` and `"frozen"` it carries no gradient; for `"shared"` it does;
- `distance(prediction, target)`: the L1, L2 or 1 - cosine distance, as a scalar mean. An unknown loss name is a `ValueError`;
- `update_teacher()`: an EMA step for `"ema"` (reading `self.momentum` when it is called), and nothing for the others.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class JEPACore(nn.Module):
    """A context encoder, a predictor and a teacher, with the teacher's update and the distance as switches."""

    def __init__(self, encoder, predictor, teacher="ema", loss="l2", momentum=0.996, teacher_encoder=None):
        super().__init__()
        self.encoder, self.predictor, self.loss_kind, self.momentum, self.teacher_kind = encoder, predictor, loss, momentum, teacher
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        if teacher == "shared":
            self.teacher = encoder
        elif teacher == "frozen" and teacher_encoder is not None:
            self.teacher = teacher_encoder
        elif teacher in ("ema", "frozen"):
            self.teacher = copy.deepcopy(encoder)
        else:
            raise ValueError(f"unknown teacher {teacher!r}")
        if teacher != "shared":
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        # END SOLUTION

    def target(self, inputs):
        """The teacher's representation of `inputs` (no gradient unless the teacher is shared)."""
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        if self.teacher_kind == "shared":
            return self.teacher(inputs)
        with t.no_grad():
            return self.teacher(inputs)
        # END SOLUTION

    def distance(self, prediction, target):
        """The scalar loss between a prediction and a target, for `self.loss_kind`."""
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        if self.loss_kind == "l1":
            return (prediction - target).abs().mean()
        if self.loss_kind == "l2":
            return ((prediction - target) ** 2).mean()
        if self.loss_kind == "cos":
            return (1 - F.cosine_similarity(prediction, target, dim=-1)).mean()
        raise ValueError(f"unknown loss {self.loss_kind!r}")
        # END SOLUTION

    def update_teacher(self):
        """One teacher update: an EMA step for "ema", nothing otherwise."""
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        if self.teacher_kind == "ema":
            ema_update(self.teacher.parameters(), self.encoder.parameters(), self.momentum)
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_jepa_core(JEPACore)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`copy.deepcopy(encoder)` makes the teacher. For the frozen case use the network you were given if there is one.

</details>

<details><summary>Expected output</summary>

The test should print `All tests in `test_jepa_core` passed!`: a frozen teacher's parameters never change and never get a gradient, EMA with momentum 1 does nothing, and a shared teacher keeps its gradient.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What each paper chose

Here is the part of every paper's contract that this lesson reproduces. Each trained instance in the next parts uses its source's choices, and prints them next to its results.

| instance | what it predicts from what | teacher | distance | mask |
| --- | --- | --- | --- | --- |
| **TS-JEPA** (time series) | masked 16-sample patches of a series, from the visible patches | EMA, momentum 0.998 | L1 | uniformly random patches, 70% hidden |
| **A-JEPA** (audio) | masked patches of a log-mel spectrogram, from the visible ones | EMA, and it sees the **whole** spectrogram | L2 | blocks (time-frequency), 62% hidden |
| **MC-JEPA** (video) | no prediction in latent space: a flow branch and a VICReg content branch share one encoder | none | photometric L1 and VICReg | none |
| **VL-JEPA** (image and text) | a caption's embedding from a photo | a text encoder (a frozen one here; trained jointly, at a small learning rate, in the paper) | bidirectional InfoNCE | the whole caption is the target |
| **LLM-JEPA** (language) | a regular expression's embedding from its description, next to next-token loss | none: the same weights embed both views | 1 - cosine | one extra predictor token |

Two entries need a word. MC-JEPA is the odd one out: it is in the family because it learns content and motion in a shared embedding space with no pixel decoder, but it has no EMA teacher and no mask, and collapse is prevented by VICReg's variance and covariance terms instead. And in VL-JEPA's paper the text encoder is trained along with the predictor; here it is a frozen MiniLM sentence encoder with a small trainable linear layer on top, which keeps the idea (predict a text embedding, with negatives to prevent collapse) while costing one download of 90 MB.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Time and sound
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reading a representation with a probe

Before we train anything, we need a way to ask what a representation knows. We'll use the same one for every instance in this lesson, so that results are comparable: a **linear probe**. Take the encoder's output for a set of examples, fit a ridge regression from it to a **factor** we know (a frequency, a pitch, a velocity), and measure the error on examples the probe never saw. The error is divided by the factor's variance, so $0$ means "read perfectly" and $1$ means "no better than guessing the average".

A probe doesn't say that the encoder *uses* the factor, only that it is there to be read by something linear. That is why we'll always put the same probe on three other encoders: one that was trained on mismatched pairs, one that collapsed, and one that was never trained.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `fit_affine`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Fit a ridge regression with an intercept, in closed form. `inputs` is `(n, d)`, `targets` is `(n, k)`; return weights of shape `(d + 1, k)` where the last row is the intercept. The ridge penalty is `ridge * n` times the identity on the weights, and **the intercept is not penalised**. With `ridge=0` and exact data the fit must recover the true weights.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fit_affine(inputs, targets, ridge=1e-3):
    """Ridge regression with an unpenalised intercept. Returns weights of shape (d + 1, k), intercept last."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    design = np.c_[inputs, np.ones(len(inputs))]
    penalty = ridge * len(inputs) * np.eye(design.shape[1])
    penalty[-1, -1] = 0
    return np.linalg.solve(design.T @ design + penalty + 1e-12 * np.eye(design.shape[1]), design.T @ targets)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_affine(fit_affine)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Append a column of ones, then solve the normal equations $(X^\top X + \lambda n I) w = X^\top y$ with a zero in the corner for the intercept.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `normalized_probe_error`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Return, for each factor (each column), the mean squared error of the prediction divided by the variance of the truth. Raise a `ValueError` if a factor does not vary at all: there is nothing to read.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def normalized_probe_error(prediction, truth):
    """Per-column mean squared error divided by the column's variance. (n, k) arrays in, (k,) array out."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    variance = np.var(truth, axis=0)
    if np.any(variance < 1e-12):
        raise ValueError("probe factors must vary")
    return np.mean((prediction - truth) ** 2, axis=0) / variance
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_normalized_probe_error(normalized_probe_error)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`np.mean((prediction - truth) ** 2, axis=0) / np.var(truth, axis=0)`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the protocol, which we write once and use for every encoder. It standardises the features with the training set's statistics, **chooses the ridge strength on a separate validation set** and reports the error on a **test set** that neither the fit nor the choice has seen. It takes a fixed split of the examples (`2,000 / 500 / 1,000`), so every encoder is read with the same data, the same probe and the same ridge grid.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

RIDGES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def fit_probe(features: np.ndarray, factors: np.ndarray, split: tuple[slice, slice, slice]):
    """Fit the lesson's probe. Returns (a function from features to predicted factors, the normalised error on the test slice).

    The features are standardised with the training slice's statistics, the ridge strength is chosen on the validation slice, and the
    error is measured on the test slice, which neither the fit nor the choice has seen.
    """
    train, val, test = split
    mean, std = features[train].mean(0), features[train].std(0) + 1e-6
    predict = lambda f, w: np.c_[(f - mean) / std, np.ones(len(f))] @ w
    errors = {r: normalized_probe_error(predict(features[val], fit_affine((features[train] - mean) / std, factors[train], r)), factors[val]).mean() for r in RIDGES}
    weights = fit_affine((features[train] - mean) / std, factors[train], min(errors, key=errors.get))
    return (lambda f: predict(f, weights)), float(normalized_probe_error(predict(features[test], weights), factors[test]).mean())


def probe_error(features: np.ndarray, factors: np.ndarray, split: tuple[slice, slice, slice]) -> float:
    """The test error of `fit_probe`: 0 is a perfect read-out and 1 is no better than the average."""
    return fit_probe(features, factors, split)[1]


PROBE_SPLIT = (slice(0, 2000), slice(2000, 2500), slice(2500, 3500))  # train, validation, test

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The first world: a time series nobody labelled

Our first world is a series of 160 samples made of **two sine waves**: a slow one (2 to 10 cycles over the series) and a fast one (12 to 24 cycles), each with its own phase and amplitude, plus a little noise. The series is cut into **ten patches of sixteen samples**. We never give the network a frequency, a phase or an amplitude: only the samples.

TS-JEPA (2025, linked at the end) masks 70% of the patches at random, encodes the visible ones, and trains a predictor to produce what an **EMA** copy of the encoder says about each *hidden* patch, with an **L1** loss. That is the instance we build.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `time_views`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Build the series from its factors. Each argument is a `(n,)` tensor: the frequency (cycles per series), phase (radians) and amplitude of the slow and the fast wave. The series lasts one unit of time and has 160 samples, so sample $k$ is at time $k/160$:

$$x_k = a_1\sin(2\pi f_1 k/160 + \varphi_1) + a_2\sin(2\pi f_2 k/160 + \varphi_2).$$

Return the series cut into ten patches of sixteen consecutive samples: shape `(n, 10, 16)`. (We add the noise afterwards.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def time_views(freq1, phase1, amp1, freq2, phase2, amp2):
    """Two sine waves, 160 samples over one unit of time, cut into (n, 10, 16) patches."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    time = t.arange(160, device=freq1.device) / 160
    wave = lambda f, p, a: a[:, None] * t.sin(2 * math.pi * f[:, None] * time[None] + p[:, None])
    return (wave(freq1, phase1, amp1) + wave(freq2, phase2, amp2)).reshape(-1, 10, 16)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_time_views(time_views)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Use `time = torch.arange(160) / 160` and broadcast the `(n, 1)` factors against it.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_series(n: int, generator: t.Generator, noise: float = 0.1) -> tuple[t.Tensor, dict[str, t.Tensor]]:
    """`n` noisy series as (n, 10, 16) patches, and the factors that made them."""
    factors = utils.sample_series_factors(n, generator, device)
    series = time_views(factors["freq1"], factors["phase1"], factors["amp1"], factors["freq2"], factors["phase2"], factors["amp2"])
    return series + noise * t.randn(series.shape, device=device, generator=generator), factors

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_series_examples(make_series, t.Generator(device).manual_seed(5))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/series_examples.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The model

The encoder is a small transformer over patches: a linear map from a 16-sample patch to 64 numbers, a learned position, three transformer layers. The predictor gets the encoder's output for the visible patches, adds a **mask token** with the position of each hidden patch, runs two transformer layers and returns a guess for every hidden patch. Both are the plain building blocks of [14.1] and [1.1] and they're given here: what we care about is the loss around them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class Block(nn.Module):
    """A pre-norm transformer block: attention, then an MLP, each with a residual connection."""

    def __init__(self, d: int, heads: int = 4):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attention(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


def gather(x, idx):
    """x: (batch, n, d), idx: (batch, k) -> (batch, k, d): the rows of x named by idx."""
    return x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))


class TokenEncoder(nn.Module):
    """Patches -> latents. Given `idx` (the positions of the patches it is shown), it adds the right position embeddings."""

    def __init__(self, patch_dim: int, n_tokens: int, d: int = 64, depth: int = 3):
        super().__init__()
        self.embed = nn.Linear(patch_dim, d)
        self.pos = nn.Parameter(t.randn(1, n_tokens, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d) for _ in range(depth))
        self.norm = nn.LayerNorm(d)

    def forward(self, patches, idx=None):
        pos = self.pos if idx is None else gather(self.pos.expand(len(patches), -1, -1), idx)
        x = self.embed(patches) + pos
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class TokenPredictor(nn.Module):
    """Latents of the visible patches (+ a mask token at each hidden position) -> guesses for the hidden patches' latents."""

    def __init__(self, n_tokens: int, d: int = 64, depth: int = 2):
        super().__init__()
        self.mask_token = nn.Parameter(t.zeros(1, 1, d))
        self.pos = nn.Parameter(t.randn(1, n_tokens, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d) for _ in range(depth))
        self.norm = nn.LayerNorm(d)

    def forward(self, context, visible, hidden):
        pos = lambda idx: gather(self.pos.expand(len(context), -1, -1), idx)
        x = t.cat([context + pos(visible), self.mask_token.expand(len(context), hidden.shape[1], -1) + pos(hidden)], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, context.shape[1] :]

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Masks, and the teacher's contract

Which patches are hidden is a design choice, and TS-JEPA's is the simplest: pick the visible patches uniformly at random, the same number for every series. We need indices, not booleans, because the encoder only *sees* the visible patches (they are gathered before it runs: hidden patches cost nothing and can't leak).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `random_patch_masks`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

For each of `batch` series choose `n_visible` of the `n_patches` patch positions uniformly at random, without replacement. Return `(visible, hidden)`: two integer tensors of shape `(batch, n_visible)` and `(batch, n_patches - n_visible)`, each row **sorted**, together covering every patch exactly once. Draw the random numbers from `generator` so runs can be repeated.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def random_patch_masks(batch, n_patches, n_visible, generator=None):
    """Uniformly random visible/hidden patch indices, sorted, one split per row."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    device_ = generator.device if generator is not None else None
    order = t.rand(batch, n_patches, generator=generator, device=device_).argsort(dim=1)
    return order[:, :n_visible].sort(dim=1).values, order[:, n_visible:].sort(dim=1).values
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_random_patch_masks(random_patch_masks)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Argsort a matrix of uniform random numbers: the first `n_visible` positions of each row's argsort are a random subset.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the loss that makes it a JEPA. For a batch of patches, the **student** sees only the visible patches. The **teacher** supplies the targets: the latents of the hidden patches. And here is the first place two papers disagree. In TS-JEPA and A-JEPA, as in I-JEPA, **the teacher reads the whole input** and we then *select* the hidden positions of its output. Its latent for a hidden patch has therefore been computed with the help of everything else in the series. That's what makes the target worth predicting.

Following I-JEPA's code, we layer-normalise the target latents (no learned scale) before the loss, so that the loss compares the shape of a latent and not its overall scale.

We also write a second contract, `teacher_sees="visible"`: the teacher is given the same masked input as the student (hidden patches set to zero). Neither paper does that, and the quiz asks you what it would change.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `masked_step`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Compute the JEPA loss for one batch of patches `(batch, n_patches, patch_dim)` with `visible` and `hidden` index tensors:

1. the context encoder runs on the visible patches (`core.encoder(gather(patches, visible), visible)`), and the predictor turns its output into guesses for the hidden positions (`core.predictor(context, visible, hidden)`);
2. the teacher produces the target: `core.target(...)` of the **whole** `patches` when `teacher_sees="all"`, or of `patches` with the hidden patches multiplied by zero when `teacher_sees="visible"`. Select the hidden positions of its output and layer-normalise them over the last dimension;
3. return `core.distance(prediction, target)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def masked_step(core, patches, visible, hidden, teacher_sees="all"):
    """The loss of one batch of masked prediction. `core` is a JEPACore over TokenEncoder and TokenPredictor."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    context = core.encoder(gather(patches, visible), visible)
    prediction = core.predictor(context, visible, hidden)
    teacher_input = patches
    if teacher_sees == "visible":
        keep = t.zeros(patches.shape[:2], device=patches.device, dtype=patches.dtype).scatter_(1, visible, 1.0)
        teacher_input = patches * keep[..., None]
    target = gather(core.target(teacher_input), hidden)
    target = F.layer_norm(target, target.shape[-1:])
    return core.distance(prediction, target)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_masked_step(masked_step)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

For the visible-only contract, build a 0/1 mask with `scatter_` from `visible` and multiply the patches by it before calling `core.target`.

</details>

<details><summary>Expected output</summary>

The test should print `All tests in `test_masked_step` passed!`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_masked_jepa(
    make_batch, mask_fn, n_tokens: int, patch_dim: int, *, teacher: str = "ema", loss: str = "l2", momentum: float = 0.996,
    teacher_sees: str = "all", shuffled_targets: bool = False, steps: int = 2500, seed: int = 0, batch_size: int = 128, show_progress: bool = True,
) -> JEPACore:
    """Train a masked-prediction JEPA on freshly generated batches. `make_batch(n, generator)` returns patches; `mask_fn(n, generator)` returns (visible, hidden).

    `shuffled_targets=True` is the control: the teacher reads another series' patches (rolled by one in the batch), so the targets say nothing about the visible context.
    """
    t.manual_seed(seed)
    generator = t.Generator(device).manual_seed(seed)
    core = JEPACore(TokenEncoder(patch_dim, n_tokens), TokenPredictor(n_tokens), teacher=teacher, loss=loss, momentum=momentum).to(device)
    if shuffled_targets:
        core.teacher = utils.RolledTeacher(core.teacher)
    optimiser = t.optim.AdamW([p for p in core.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.04)
    for _ in tqdm(range(steps), disable=not show_progress, desc="training"):
        patches = make_batch(batch_size, generator)
        visible, hidden = mask_fn(batch_size, generator)
        step_loss = masked_step(core, patches, visible, hidden, teacher_sees)
        optimiser.zero_grad()
        step_loss.backward()
        optimiser.step()
        core.update_teacher()
    return core.eval()


@t.no_grad()
def encode_tokens(core: JEPACore, patches: t.Tensor) -> np.ndarray:
    """The encoder's latents for whole inputs, averaged over the patches: one vector per example. (The probe reads these.)"""
    return core.encoder(patches).mean(1).cpu().numpy()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Train it, and ask what it knows

We train for 2,500 steps on freshly generated series, with TS-JEPA's own choices (EMA at 0.998, L1, 70% of the patches hidden), alongside three controls built to the same recipe:

- a **shuffled-pair twin**: the teacher reads *another* series, so its targets say nothing about the visible patches;
- a **collapsed twin**: the teacher is the encoder itself, with the gradient flowing through the target (`teacher="shared"`);
- a **random encoder**: the same network, never trained.

Then we read the **frequency of the slow wave** out of each encoder's output with the probe of the last section. Nobody ever told any of these networks that a frequency exists.

**Make a prediction first:** will the trained encoder's probe error on the slow wave's frequency be close to 0, close to 1, or in between? And will the untrained encoder be at 1?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

make_series_patches = lambda n, generator: make_series(n, generator)[0]
ts_mask = lambda n, generator: random_patch_masks(n, 10, 3, generator)  # 3 of 10 patches visible

generator = t.Generator(device).manual_seed(1000)  # the probe set: the same series for every encoder
probe_patches, probe_factors = make_series(3500, generator)
slow_frequency = probe_factors["freq1"].cpu().numpy()[:, None]
slow_phase = np.c_[probe_factors["phase1"].cos().cpu().numpy(), probe_factors["phase1"].sin().cpu().numpy()]

ts_models = {
    "TS-JEPA (EMA, L1)": train_masked_jepa(make_series_patches, ts_mask, 10, 16, teacher="ema", loss="l1", momentum=0.998),
    "shuffled-pair twin": train_masked_jepa(make_series_patches, ts_mask, 10, 16, teacher="ema", loss="l1", momentum=0.998, shuffled_targets=True),
    "collapsed twin": train_masked_jepa(make_series_patches, ts_mask, 10, 16, teacher="shared", loss="l1"),
}
t.manual_seed(0)
ts_models["random encoder"] = JEPACore(TokenEncoder(16, 10), TokenPredictor(10)).to(device).eval()
ts_features = {name: encode_tokens(core, probe_patches) for name, core in ts_models.items()}
ts_rows = []
for name, features in ts_features.items():
    spread, rank = features.std(0).mean(), collapse_statistics(features)[1]
    ts_rows.append({"encoder": name, "frequency error": probe_error(features, slow_frequency, PROBE_SPLIT), "phase error": probe_error(features, slow_phase, PROBE_SPLIT), "feature spread": spread, "effective rank": rank})
display(pd.DataFrame(ts_rows).set_index("encoder").round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
TODO
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_frequency_readout(ts_features, slow_frequency, PROBE_SPLIT, fit_probe)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/frequency_readout.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
TODO
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The second world: sound

Time series are the easy case, because the patches are one-dimensional. Sound is usually a picture: a **spectrogram**, which has time along one axis and frequency along the other. A-JEPA (Fei et al., 2023) treats the log-mel spectrogram of a recording like an image and masks **blocks** of it, so a hidden patch is surrounded by hidden patches in both time and frequency, and the encoder can't fill it in by interpolating.

We generate one second of sound at 8 kHz in three kinds: a **tone** (a note with two quiet overtones), a **chord** (a major triad, three notes at ratios 1, 1.26 and 1.5 of a root) and a **chirp** (a note gliding up by 80%), with the root note between 200 and 800 Hz. The **log-mel spectrogram** is the power in 32 frequency bands spaced like our hearing (mel), over 32 time frames, with the log taken so that loud and quiet matter alike. You write it yourself.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `log_mel_patches`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Turn waveforms `(n, 8000)` into patches `(n, 64, 16)`:

1. `torch.stft` with `n_fft=512`, `hop_length=250`, a Hann window (`torch.hann_window(512)`), `return_complex=True`; take the **power** `|STFT|²`, shape `(n, 257, 33)`;
2. multiply by the mel filter bank `bank` `(32, 257)` to get `(n, 32, 33)`, keep the first 32 frames, and take `log(· + 1e-3)`;
3. **standardise each clip** to zero mean and unit standard deviation (add `1e-5` to the standard deviation);
4. cut each `(32, 32)` spectrogram into an 8 by 8 grid of 4 by 4 patches, flattened to 16 numbers, ordered with the mel bands varying slowest (`(n, 8, 4, 8, 4) -> (n, 8, 8, 4, 4) -> (n, 64, 16)`).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def log_mel_patches(wave, bank):
    """Waveforms (n, 8000) and a mel filter bank (32, 257) -> standardised log-mel spectrogram patches (n, 64, 16)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    spectrum = t.stft(wave, 512, 250, window=t.hann_window(512, device=wave.device), return_complex=True).abs() ** 2
    mel = t.log(bank @ spectrum + 1e-3)[:, :, :32]
    mel = (mel - mel.mean((1, 2), keepdim=True)) / (mel.std((1, 2), keepdim=True) + 1e-5)
    return mel.reshape(-1, 8, 4, 8, 4).permute(0, 1, 3, 2, 4).reshape(-1, 64, 16)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_log_mel_patches(log_mel_patches, utils.mel_filterbank())
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The test compares with an independent numpy computation, frame by frame. `mel.reshape(-1, 8, 4, 8, 4).permute(0, 1, 3, 2, 4)` puts the two patch indices first.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

MEL_BANK = utils.mel_filterbank(device)


def make_audio(n: int, generator: t.Generator) -> tuple[t.Tensor, dict[str, t.Tensor]]:
    """`n` sounds as log-mel patches (n, 64, 16), and their factors (the kind of sound, the root note in Hz)."""
    wave, factors = utils.synthesise_audio(n, generator, device)
    return log_mel_patches(wave, MEL_BANK), factors


def block_masks(n: int, generator: t.Generator, n_hidden: int = 40) -> tuple[t.Tensor, t.Tensor]:
    """A-JEPA-style masks: three random 3 x 3 blocks of the 8 x 8 patch grid are hidden, topped up (or trimmed) with random patches to exactly `n_hidden` hidden patches."""
    score = t.rand(n, 64, device=device, generator=generator)
    rows, cols = t.arange(8, device=device)[None, :, None], t.arange(8, device=device)[None, None, :]
    for _ in range(3):
        top, left = (t.randint(0, 6, (n, 1, 1), device=device, generator=generator) for _ in range(2))
        score = score + 2 * ((rows >= top) & (rows < top + 3) & (cols >= left) & (cols < left + 3)).reshape(n, 64)
    order = score.argsort(dim=1, descending=True)
    return order[:, n_hidden:].sort(dim=1).values, order[:, :n_hidden].sort(dim=1).values

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_audio_examples(make_audio, block_masks, t.Generator(device).manual_seed(6))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/audio_examples.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A-JEPA's contract differs from TS-JEPA's in three ways: **L2** loss, EMA at 0.996, and a mask made of blocks. And one more thing that matters most: the teacher encodes the **whole** spectrogram and we select the hidden positions of its output, just as in `masked_step`'s default. We train it, with the same three controls as before, and read out the **pitch** of the root note (log frequency).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

au_mask = lambda n, generator: block_masks(n, generator, 40)
make_audio_patches = lambda n, generator: make_audio(n, generator)[0]
generator = t.Generator(device).manual_seed(2000)
probe_audio, audio_factors = make_audio(3500, generator)
pitch = audio_factors["root"].log().cpu().numpy()[:, None]
kind = F.one_hot(audio_factors["kind"], 3).float().cpu().numpy()

au_models = {
    "A-JEPA (EMA, L2)": train_masked_jepa(make_audio_patches, au_mask, 64, 16, teacher="ema", loss="l2", momentum=0.996),
    "shuffled-pair twin": train_masked_jepa(make_audio_patches, au_mask, 64, 16, teacher="ema", loss="l2", momentum=0.996, shuffled_targets=True),
    "collapsed twin": train_masked_jepa(make_audio_patches, au_mask, 64, 16, teacher="shared", loss="l2"),
}
t.manual_seed(0)
au_models["random encoder"] = JEPACore(TokenEncoder(16, 64), TokenPredictor(64)).to(device).eval()
au_features = {name: encode_tokens(core, probe_audio) for name, core in au_models.items()}
au_rows = []
for name, features in au_features.items():
    au_rows.append({"encoder": name, "pitch error": probe_error(features, pitch, PROBE_SPLIT), "kind error": probe_error(features, kind, PROBE_SPLIT), "feature spread": features.std(0).mean(), "effective rank": collapse_statistics(features)[1]})
display(pd.DataFrame(au_rows).set_index("encoder").round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
TODO
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Motion and content
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two things move through a video, and one of them doesn't change

Watch a digit slide across a canvas. Two kinds of facts describe the clip: **what** is moving (a 7), which doesn't change from frame to frame, and **how** it moves (3 pixels right, 2 up per frame), which doesn't depend on which digit it is. MC-JEPA (Bardes et al., 2023) trains one encoder to carry both, with two objectives that share it:

- a **flow branch** looks at two consecutive frames and predicts, for every pixel, where it went. We train it without any label for motion, by **warping**: if the predicted flow is right, pulling the second frame back along the flow must reproduce the first;
- a **content branch** looks at two differently distorted views of the same picture and is trained to give them the same embedding, with VICReg's variance and covariance terms stopping the embedding from becoming a constant.

There is no EMA teacher and no mask: this is the member of the family that gets its learning signal from motion and from invariance, and whose "prediction" is the flow.

Our clips are two frames of one MNIST digit, enlarged to 28 by 28 pixels' worth of a 64 by 64 canvas, moving at a constant velocity between $-5$ and $+5$ pixels per frame in each direction, sub-pixel positions included. This renderer is the Moving MNIST of [14.2], with the digit's label kept.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `motion_content_views`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

A clip is a digit, a start position and a velocity. Return its two frames, stacked on dimension 1: shape `(n, 2, 1, 64, 64)`. Frame 0 shows the digit centred at `start`, and frame 1 shows the **same** digit at `start + velocity`. Use `utils.render_digits(digits, centres)`, which takes `(n, 28, 28)` digits and `(n, 2)` centres in pixels (x, y).

Because content and motion are separate arguments, we can mix them: the digit from one clip and the velocity from another is one call away. We'll do that in a moment.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def motion_content_views(digits, start, velocity):
    """Two frames (n, 2, 1, 64, 64) of each digit: at `start`, then at `start + velocity`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return t.stack([utils.render_digits(digits, start), utils.render_digits(digits, start + velocity)], dim=1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_motion_content_views(motion_content_views, utils.render_digits)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`torch.stack([...], dim=1)` of two calls to `render_digits`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ablate_motion`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Remove the motion and keep the content: return clips (same shape) in which every frame is a copy of frame 0. Don't change the input in place.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ablate_motion(frames):
    """Clips (n, frames, ...) in which every frame is a copy of the first."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return frames[:, :1].expand_as(frames).clone()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ablate_motion(ablate_motion)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Index `frames[:, :1]` and expand it back to the original shape.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The flow branch: warp one frame onto the other

The flow branch outputs a **flow field**: for every pixel $(x, y)$ of frame 0, a displacement $(u, v)$ in pixels saying where to look in frame 1. If it's right, frame 1 *sampled* at $(x+u, y+v)$ reproduces frame 0. That is a **backward warp**, and the difference between frame 0 and the warped frame 1 is an unsupervised signal for motion: no one told the network what a velocity is.

`torch.nn.functional.grid_sample` does the sampling, with bilinear interpolation (so half-pixel flows work and gradients flow into the flow field). It wants a grid in $[-1, 1]$ coordinates, where one pixel is $2/\text{width}$ across.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `warp`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

`image` is `(n, c, h, w)` and `flow` is `(n, 2, h, w)` in **pixels**, with `flow[:, 0]` the horizontal and `flow[:, 1]` the vertical displacement. Return the image sampled at (pixel position + flow): output pixel $(y, x)$ equals `image` at $(y + v, x + u)$. Pixels that look outside the image are zero.

Build the identity grid with `F.affine_grid(identity, (n, 1, h, w), align_corners=False)` (identity is `torch.eye(2, 3)` repeated), add the flow converted to normalised units, and call `F.grid_sample(..., align_corners=False, padding_mode="zeros")`. A flow of zero must return the image.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def warp(image, flow):
    """Backward-warp `image` (n, c, h, w) by `flow` (n, 2, h, w) given in pixels (x first)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n, _, h, w = image.shape
    base = F.affine_grid(t.eye(2, 3, device=image.device).expand(n, -1, -1), (n, 1, h, w), align_corners=False)
    shift = t.stack([flow[:, 0] * 2 / w, flow[:, 1] * 2 / h], dim=-1)
    return F.grid_sample(image, base + shift, align_corners=False, padding_mode="zeros")
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_warp(warp)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The grid has shape `(n, h, w, 2)` with x first. One pixel is `2 / w` in x and `2 / h` in y.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The content branch: VICReg

Two views of the same digit must get the same embedding, but a network that outputs the same constant for everything satisfies that perfectly. VICReg (Bardes et al., 2022) adds two terms to stop it. For two batches of embeddings $z, z' \in \mathbb{R}^{n \times d}$:

$$L = 25\,\underbrace{\operatorname{mean}\,(z - z')^2}_{\text{invariance}} \;+\; 25\,\underbrace{\big[v(z) + v(z')\big]}_{\text{variance}} \;+\; 1\cdot\underbrace{\big[c(z) + c(z')\big]}_{\text{covariance}}$$

- the **variance** term $v(z) = \operatorname{mean}_j \max(0,\ 1 - \sqrt{\operatorname{Var}(z_j) + 10^{-4}})$ pushes every embedding coordinate to vary across the batch (its standard deviation should be at least 1);
- the **covariance** term $c(z)$ is the sum of the squared off-diagonal entries of $z$'s covariance matrix (the batch of $z$ centred), divided by $d$, and pushes the coordinates to be uncorrelated, so they carry different information.

Together these do the work that EMA and stop-gradient did in I-JEPA: they keep the embedding from collapsing, and they do it with **no teacher at all**.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `vicreg_loss`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Return `25 * invariance + 25 * (variance(z1) + variance(z2)) + covariance(z1) + covariance(z2)` as defined above. Use the **unbiased** variance (`z.var(0)`, which divides by $n - 1$) and divide the covariance matrix of the centred batch by $n - 1$ as well.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def vicreg_loss(z1, z2):
    """VICReg: invariance + variance + covariance, for two (n, d) batches of embeddings."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    invariance = F.mse_loss(z1, z2)

    def variance(z):
        return F.relu(1 - (z.var(0) + 1e-4).sqrt()).mean()

    def covariance(z):
        z = z - z.mean(0)
        c = z.T @ z / (len(z) - 1)
        return (c.pow(2).sum() - c.diag().pow(2).sum()) / z.shape[1]

    return 25 * invariance + 25 * (variance(z1) + variance(z2)) + covariance(z1) + covariance(z2)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_vicreg_loss(vicreg_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`F.relu(1 - std).mean()` for the variance term. The off-diagonal sum is the total sum of squares minus the diagonal's.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The model, and training it

One small convolutional encoder reads a frame and returns an `8 x 8` map of 64 features. The two branches hang off it:

- the **flow head** takes the maps of both frames (and their difference), runs a convolution and predicts a flow field at 1/8 resolution, which we upsample to the full canvas (and multiply by 8 to convert to pixels);
- the **content head** averages the map over space and passes it through a small MLP, the projector, whose output is what VICReg compares.

For the content branch, the two views are the digit rendered at the clip's start position with two different random **shifts and brightness changes**: the encoder must ignore where the digit is and how bright it is, and keep what it is.

The loss is `20 x` the photometric error of the warped frame plus a smoothness term on the flow, plus the VICReg loss. MC-JEPA alternates the two objectives on different datasets; at this scale we add them on the same batch.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class MCJEPA(nn.Module):
    """One shared convolutional encoder with a flow head (motion) and a projector (content)."""

    def __init__(self, width: int = 48):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, width, 5, 2, 2), nn.GELU(), nn.Conv2d(width, width, 3, 2, 1), nn.GELU(),
            nn.Conv2d(width, width, 3, 1, 1), nn.GELU(), nn.Conv2d(width, width, 3, 2, 1), nn.GELU(), nn.Conv2d(width, 64, 3, 1, 1),
        )  # fmt: skip
        self.flow_hidden = nn.Sequential(nn.Conv2d(64 * 3, 64, 3, 1, 1), nn.GELU())
        self.flow_out = nn.Conv2d(64, 2, 3, 1, 1)
        self.projector = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 256))

    def flow(self, frame0, frame1):
        """Flow field (n, 2, 64, 64) in pixels and the flow head's hidden map (n, 64, 8, 8)."""
        f0, f1 = self.encoder(frame0), self.encoder(frame1)
        hidden = self.flow_hidden(t.cat([f0, f1, f0 - f1], dim=1))
        return F.interpolate(self.flow_out(hidden), size=frame0.shape[-1], mode="bilinear", align_corners=False) * 8, hidden

    def content_readout(self, frame):
        return self.encoder(frame).mean((2, 3))  # the content branch's representation

    def motion_readout(self, frame0, frame1):
        return self.flow(frame0, frame1)[1].mean((2, 3))  # the motion branch's representation


def augment(frames: t.Tensor, generator: t.Generator, max_shift: float = 8.0) -> t.Tensor:
    """A random shift (up to 8 pixels each way) and brightness change per frame."""
    n = len(frames)
    theta = t.eye(2, 3, device=frames.device)[None].repeat(n, 1, 1)
    theta[:, :, 2] = (t.rand(n, 2, device=frames.device, generator=generator) * 2 - 1) * max_shift / 32
    shifted = F.grid_sample(frames, F.affine_grid(theta, frames.shape, align_corners=False), align_corners=False)
    return shifted * (0.7 + 0.6 * t.rand(n, 1, 1, 1, device=frames.device, generator=generator))


def train_mc_jepa(
    digits: t.Tensor, steps: int = 2500, seed: int = 0, *, variance_terms: bool = True, shuffled_pairs: bool = False, batch_size: int = 128, show_progress: bool = True,
) -> MCJEPA:
    """Train MC-JEPA's two objectives together. `variance_terms=False` drops VICReg's variance and covariance terms (invariance only). `shuffled_pairs=True` pairs frame 0 with another clip's frame 1 (flow) and another digit (content)."""
    t.manual_seed(seed)
    generator = t.Generator(device).manual_seed(seed)
    model = MCJEPA().to(device)
    optimiser = t.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in tqdm(range(steps), disable=not show_progress, desc="training"):
        index = t.randint(0, len(digits), (batch_size,), device=device, generator=generator)
        start, velocity = utils.sample_motion(batch_size, generator, device)
        frames = motion_content_views(digits[index], start, velocity)
        frame0, frame1 = frames[:, 0], frames[:, 1]
        other = lambda x: x.roll(1, 0) if shuffled_pairs else x
        flow, _ = model.flow(frame0, other(frame1))
        photometric = (frame0 - warp(other(frame1), flow)).abs().mean()
        smooth = (flow[:, :, 1:] - flow[:, :, :-1]).abs().mean() + (flow[..., 1:] - flow[..., :-1]).abs().mean()
        view1, view2 = augment(frame0, generator), augment(utils.render_digits(other(digits[index]), start), generator)
        z1, z2 = model.projector(model.content_readout(view1)), model.projector(model.content_readout(view2))
        content_loss = vicreg_loss(z1, z2) if variance_terms else 25 * F.mse_loss(z1, z2)
        loss = 20 * photometric + 0.5 * smooth + content_loss
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return model.eval()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We train MC-JEPA and the same three controls as before. The **shuffled-pair twin** gets, for the flow, frame 1 of *another* clip (so no motion can be recovered) and, for the content branch, a *different digit* as the second view. The **collapsed twin** drops VICReg's variance and covariance terms and keeps only the invariance term, which a constant embedding satisfies perfectly. The **random encoder** is the network at its initial weights.

We read two things out of the two branches: the **digit's class** (one-hot, ten values) from the content branch's representation of frame 0, and the **velocity** (two numbers) from the motion branch's, which is the flow head's hidden map pooled over space.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

all_digits, all_labels = utils.load_mnist(9500, device=device)
train_digits = all_digits[:6000]  # the digits MC-JEPA trains on; the probe's 3,500 digits are different ones
probe_digits, probe_labels = all_digits[6000:], all_labels[6000:]

generator = t.Generator(device).manual_seed(3000)
probe_start, probe_velocity = utils.sample_motion(3500, generator, device)
probe_clips = motion_content_views(probe_digits, probe_start, probe_velocity)
digit_onehot = F.one_hot(probe_labels, 10).float().cpu().numpy()
velocity_np = probe_velocity.cpu().numpy()

mc_models = {
    "MC-JEPA (flow + VICReg)": train_mc_jepa(train_digits),
    "shuffled-pair twin": train_mc_jepa(train_digits, shuffled_pairs=True),
    "collapsed twin (no variance terms)": train_mc_jepa(train_digits, variance_terms=False),
}
t.manual_seed(0)
mc_models["random encoder"] = MCJEPA().to(device).eval()


@t.no_grad()
def mc_readouts(model: MCJEPA, clips: t.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(content branch features of frame 0, motion branch features of the clip), as numpy."""
    content, motion = [], []
    for i in range(0, len(clips), 500):
        batch = clips[i : i + 500]
        content.append(model.content_readout(batch[:, 0]).cpu())
        motion.append(model.motion_readout(batch[:, 0], batch[:, 1]).cpu())
    return t.cat(content).numpy(), t.cat(motion).numpy()


mc_features = {name: mc_readouts(model, probe_clips) for name, model in mc_models.items()}
mc_rows = []
for name, (content, motion) in mc_features.items():
    mc_rows.append({
        "encoder": name,
        "content branch: digit error": probe_error(content, digit_onehot, PROBE_SPLIT),
        "motion branch: velocity error": probe_error(motion, velocity_np, PROBE_SPLIT),
        "content feature spread": content.std(0).mean(),
        "content effective rank": collapse_statistics(content)[1],
    })  # fmt: skip
display(pd.DataFrame(mc_rows).set_index("encoder").round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
TODO
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Intervene before you claim anything

A probe that reads velocity out of the motion branch doesn't show that the model *uses* the motion between the frames: perhaps the digit's position in frame 0 predicts the velocity in this world. Two interventions settle it, and `motion_content_views` and `ablate_motion` are the tools.

1. **Ablate the motion**: show the model frame 0 twice. The velocity reading should go to the average velocity (zero), and the content reading should not change.
2. **Swap**: build a clip from the **digit of clip A and the velocity of clip B** (`motion_content_views(digits_A, start_A, velocity_B)`). A model that separates content from motion reads A's digit and B's velocity. A model that has only learned a correlation between this digit and this speed will read A's velocity.

We fit one probe per branch on the ordinary clips of the training part of the probe set (the same rule as before) and apply it unchanged to the intervened clips, for the trained model and for each control.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

intervention_rows = []
generator = t.Generator(device).manual_seed(3001)
test = PROBE_SPLIT[2]
digits_a, labels_a, start_a, velocity_a = probe_digits[test], probe_labels[test], probe_start[test], probe_velocity[test]
digits_b, velocity_b = digits_a.roll(1, 0), velocity_a.roll(1, 0)  # clip B: the next clip's velocity
swapped = motion_content_views(digits_a, start_a, velocity_b)  # A's digit moving as B
ablated = ablate_motion(probe_clips[test])
for name, model in mc_models.items():
    content_features, motion_features = mc_features[name]
    read_content = fit_probe(content_features, digit_onehot, PROBE_SPLIT)[0]
    read_velocity = fit_probe(motion_features, velocity_np, PROBE_SPLIT)[0]
    row = {"encoder": name}
    for label, clips in (("ordinary", probe_clips[test]), ("motion ablated", ablated), ("swapped", swapped)):
        content_f, motion_f = mc_readouts(model, clips)
        digit_hit = (read_content(content_f).argmax(1) == labels_a.cpu().numpy()).mean()
        velocity_pred = read_velocity(motion_f)
        row[f"{label}: reads digit A"] = digit_hit
        row[f"{label}: velocity error vs own"] = np.abs(velocity_pred - (velocity_b if label == "swapped" else velocity_a).cpu().numpy()).mean()
        if label == "swapped":
            row["swapped: velocity error vs A's old"] = np.abs(velocity_pred - velocity_a.cpu().numpy()).mean()
    intervention_rows.append(row)
display(pd.DataFrame(intervention_rows).set_index("encoder").round(2).T)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
TODO
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_swapped_clips(mc_models["MC-JEPA (flow + VICReg)"], motion_content_views, probe_digits, probe_start, probe_velocity, PROBE_SPLIT[2], device)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/swapped_clips.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
TODO
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Across modalities
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## VL-JEPA: predict a caption's embedding from a photo

The fourth view pair is a photograph and its caption. VL-JEPA (2025) predicts the **embedding of the caption** from the image, instead of generating the caption word by word; the text only has to be produced later, and only if you ask for it. A prediction in embedding space can say "something like these captions" without committing to one wording, which is exactly what a latent prediction is for.

Our version, at the scale of one notebook:

- **the photos**: the first 2,000 photos of the COCO Karpathy test split, each with five human captions. The first 1,500 photos train the model; the last 500 are held out, with their 2,500 captions;
- **the image side**: the 50 patch tokens (7 x 7 patches plus a class token, 768 numbers each) of a **frozen** CLIP ViT-B/32. A small transformer we train (two layers, width 256) reads them, and a linear layer turns its class-token output into a 384-number prediction;
- **the target**: the embedding of the caption by a **frozen** sentence encoder (MiniLM-L6, mean-pooled and normalised), followed by a small trainable linear layer that starts as the identity and learns at 5% of the rate: a stand-in for the paper's jointly trained text encoder;
- **the loss**: the **bidirectional InfoNCE** of the paper. Within a batch, each image's prediction must be closest to its own caption's embedding, out of all the captions in the batch, and each caption's embedding must be closest to its own image's prediction out of all the predictions.

InfoNCE is what keeps this one from collapsing: every other caption in the batch is a **negative**, a thing the prediction must *not* be close to. It's the VICReg of this section: a different mechanism, the same job.

The first call downloads the photos (about 330 MB from COCO's server), CLIP and MiniLM; it can take a few minutes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

photos = utils.load_photo_caption_features(device)
N_TRAIN = utils.N_TRAIN_PHOTOS
print(f"{len(photos['captions'])} photos, {photos['tokens'].shape[1]} CLIP tokens each, {photos['minilm'].shape[1]} captions each; the last {len(photos['captions']) - N_TRAIN} are held out")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_photo_captions(photos, indices=[N_TRAIN + i for i in (0, 1, 2, 3)])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/photo_captions.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `visual_language_views`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

A training pair is a photo's tokens and **one random caption's** embedding. Given `tokens` `(n_photos, 50, 768)`, `captions` `(n_photos, 5, d)` and the photo indices `index` `(batch,)`, return `(tokens[index], one caption embedding per photo)`, choosing which of the five captions uniformly at random with `generator`. The caption must belong to the same photo.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def visual_language_views(tokens, captions, index, generator):
    """The tokens of the photos in `index`, and a random one of each photo's five caption embeddings."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    choice = t.randint(0, captions.shape[1], (len(index),), generator=generator, device=generator.device)
    return tokens[index], captions[index, choice]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_visual_language_views(visual_language_views)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`torch.randint(0, 5, (batch,), generator=generator)` picks the captions; index with both `index` and the choice.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `infonce_loss`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Normalise `predicted` and `target` (both `(n, d)`), compute the `(n, n)` matrix of cosine similarities divided by `temperature`, and return the average of two cross-entropies: **rows** (each prediction must pick its own target: label $i$ for row $i$) and **columns** (each target must pick its own prediction).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def infonce_loss(predicted, target, temperature=0.07):
    """Bidirectional InfoNCE between predictions and targets (matching rows are positives, all other rows negatives)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    logits = F.normalize(predicted, dim=-1) @ F.normalize(target, dim=-1).T / temperature
    labels = t.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_infonce_loss(infonce_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`F.cross_entropy(logits, labels)` handles the rows; use `logits.T` for the columns.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `retrieval_accuracy`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

For each query in `predicted` `(q, d)`, find the `k` candidates in `candidates` `(m, d)` with the highest **cosine** similarity. `candidate_owner` `(m,)` says which photo each candidate caption belongs to, and `true_index` `(q,)` is each query's own photo. Return the fraction of queries for which at least one of the `k` retrieved captions belongs to the query's photo.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def retrieval_accuracy(predicted, candidates, candidate_owner, true_index, k=1):
    """The fraction of queries whose top-k cosine-nearest candidates include a caption of their own photo."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    similarity = F.normalize(predicted, dim=-1) @ F.normalize(candidates, dim=-1).T
    top = similarity.topk(k, dim=1).indices
    return (candidate_owner[top] == true_index[:, None]).any(dim=1).float().mean().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_retrieval_accuracy(retrieval_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`similarity.topk(k, dim=1).indices` gives the candidates; look up their owners and compare with `true_index[:, None]`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class VLEncoder(nn.Module):
    """CLIP patch tokens (50, 768) -> a transformer -> a 384-number prediction of the caption's embedding. `features` is the class-token latent the probe reads."""

    def __init__(self, width: int = 256):
        super().__init__()
        self.inp = nn.Linear(768, width)
        self.pos = nn.Parameter(t.randn(1, 50, width) * 0.02)
        self.blocks = nn.ModuleList(Block(width) for _ in range(2))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 384)

    def features(self, tokens):
        x = self.inp(tokens) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 0]

    def forward(self, tokens):
        return self.head(self.features(tokens))


def train_vl_jepa(
    photos: dict, fraction: float = 1.0, seed: int = 0, *, steps: int = 1500, shuffled_captions: bool = False, negatives: bool = True, show_progress: bool = True,
) -> tuple[VLEncoder, nn.Linear]:
    """Train VL-JEPA on the first `fraction` of the 1,500 training photos. `shuffled_captions=True` pairs each photo with another photo's caption. `negatives=False` replaces InfoNCE by a plain cosine distance to the (trainable) target, the collapse control."""
    t.manual_seed(seed)
    generator = t.Generator(device).manual_seed(seed)
    n_photos = int(N_TRAIN * fraction)
    tokens, captions = photos["tokens"][:n_photos].to(device).float(), photos["minilm"][:n_photos].to(device)
    encoder, text_layer = VLEncoder().to(device), nn.Linear(384, 384).to(device)
    with t.no_grad():
        text_layer.weight.copy_(t.eye(384))
        text_layer.bias.zero_()
    optimiser = t.optim.AdamW(
        [{"params": encoder.parameters(), "lr": 5e-4}, {"params": text_layer.parameters(), "lr": 5e-4 * 0.05}], weight_decay=0.01
    )
    for _ in tqdm(range(steps), disable=not show_progress, desc="training"):
        index = t.randperm(n_photos, device=device, generator=generator)[:128]
        image_tokens, caption = visual_language_views(tokens, captions, index, generator)
        target = text_layer(caption)
        if shuffled_captions:
            target = target.roll(1, 0)
        prediction = encoder(image_tokens)
        loss = infonce_loss(prediction, target) if negatives else (1 - F.cosine_similarity(prediction, target, dim=-1)).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return encoder.eval(), text_layer.eval()


@t.no_grad()
def evaluate_retrieval(photos: dict, encoder: VLEncoder, text_layer: nn.Linear, k: int = 1) -> float:
    """Photo-to-caption retrieval on the 500 held-out photos: candidates are their 2,500 captions, a hit is any of the photo's own five."""
    tokens = photos["tokens"][N_TRAIN:].to(device).float()
    captions = text_layer(photos["minilm"][N_TRAIN:].to(device).reshape(-1, 384))
    n = len(tokens)
    owner = t.arange(n, device=device).repeat_interleave(utils.CAPTIONS_PER_PHOTO)
    return retrieval_accuracy(encoder(tokens), captions, owner, t.arange(n, device=device), k)


@t.no_grad()
def clip_zero_shot(photos: dict, k: int = 1) -> float:
    """The control: CLIP's own image and text embeddings (the pair it was trained on), same photos, same candidates."""
    n = len(photos["tokens"]) - N_TRAIN
    owner = t.arange(n).repeat_interleave(utils.CAPTIONS_PER_PHOTO)
    return retrieval_accuracy(photos["clip_image"][N_TRAIN:], photos["clip_text"][N_TRAIN:].reshape(-1, 512), owner, t.arange(n), k)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We train VL-JEPA and three controls. A **shuffled-caption twin** gets every photo paired with a random other photo's caption, so there is nothing to learn. A **collapsed twin** keeps the pairs but takes away the negatives: it just pulls each prediction towards its caption's embedding (a cosine distance), and the target layer is trainable, so nothing stops both from agreeing on a constant. The **random encoder** is the same network untrained. As a ceiling we add **CLIP's own zero-shot retrieval**, which was trained on 400 million pairs with a model about forty times larger than ours.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

vl_models = {
    "VL-JEPA (InfoNCE)": train_vl_jepa(photos),
    "shuffled-caption twin": train_vl_jepa(photos, shuffled_captions=True),
    "collapsed twin (no negatives)": train_vl_jepa(photos, negatives=False),
}
t.manual_seed(0)
vl_models["random encoder"] = (VLEncoder().to(device).eval(), vl_models["VL-JEPA (InfoNCE)"][1])
vl_rows = [{"encoder": name, "photo-to-caption top-1": evaluate_retrieval(photos, *pair, k=1), "top-5": evaluate_retrieval(photos, *pair, k=5)} for name, pair in vl_models.items()]
vl_rows.append({"encoder": "CLIP zero-shot (control)", "photo-to-caption top-1": clip_zero_shot(photos), "top-5": clip_zero_shot(photos, 5)})
display(pd.DataFrame(vl_rows).set_index("encoder").round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
TODO
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_retrieved_captions(photos, vl_models["VL-JEPA (InfoNCE)"], device)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/retrieved_captions.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
TODO
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## LLM-JEPA: an embedding-prediction term next to next-token prediction

The last instance is a language model. LLM-JEPA (Huang, LeCun and Balestriero, 2025) fine-tunes a language model on pairs of **views** of the same thing, such as a description and its code, and adds one term to the usual next-token loss: the embedding of the description (plus a few extra "predictor" tokens) should be close, in cosine distance, to the embedding of the code.

$$L \;=\; \underbrace{\textstyle\sum_{\ell} L_{\text{LLM}}(\text{Text}_{1:\ell-1},\ \text{Text}_\ell)}_{\text{next-token loss}} \;+\; \lambda \cdot d\big(\operatorname{Pred}(\operatorname{Enc}(\text{Text})),\ \operatorname{Enc}(\text{Code})\big)$$

Here $\operatorname{Enc}$ is **the last-layer hidden state of the last token**; $\operatorname{Pred}$ appends $k$ extra "predictor" tokens to the text and takes the embedding of the last of them (so it is the model itself, with the same weights, and it's the identity when $k=0$); and $d$ is a cosine distance. There is **no EMA teacher and no stop-gradient**: the same weights embed both views, and the next-token loss is what keeps the embeddings from collapsing.

Our task is a toy language, small enough to generate: a description like *A line that ends with the word "box", then three digits* paired with its regular expression, `box\d{3}$`. We fine-tune GPT-2 (124M parameters) on 300 pairs and test it on 300 others it never saw: the model writes the regular expression after the arrow, greedily, and **a hit is an exact match**.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for description, regex in utils.regex_pairs(5, seed=123):
    print(f"{description:<95} =>  {regex}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `text_views`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Given `pairs` of `(description, regex)`, return the two views as lists of strings. The **text view** is the description, then the arrow `" =>"`, then the predictor token `pred_token` repeated `k_pred` times (so `k_pred=0` is just the description and the arrow). The **code view** is the bare regular expression.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def text_views(pairs, k_pred, pred_token):
    """(text views with `k_pred` predictor tokens appended, code views) for a list of (description, regex) pairs."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return [description + " =>" + pred_token * k_pred for description, regex in pairs], [regex for description, regex in pairs]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_text_views(text_views)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

String multiplication: `"<p>" * 2 == "<p><p>"`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `last_token_embedding`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`hidden` is the last layer's hidden states `(batch, tokens, d)` of **right-padded** sequences, and `attention_mask` `(batch, tokens)` is 1 for real tokens and 0 for padding. Return each sequence's hidden state at its **last real token**: `(batch, d)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def last_token_embedding(hidden, attention_mask):
    """The hidden state at the last non-padding token of each (right-padded) sequence."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    last = attention_mask.sum(dim=1) - 1
    return hidden[t.arange(len(hidden)), last]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_last_token_embedding(last_token_embedding)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The last real token's index is the number of real tokens minus one.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `llm_jepa_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return `lm_loss + weight * mean(1 - cos(text_embedding, code_embedding))`, with the cosine taken between matching rows of two `(batch, d)` tensors. With `weight=0` it must return the language-model loss alone.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def llm_jepa_loss(lm_loss, text_embedding, code_embedding, weight):
    """Next-token loss plus `weight` times the mean cosine distance between the two views' embeddings."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return lm_loss + weight * (1 - F.cosine_similarity(text_embedding, code_embedding, dim=-1)).mean()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_llm_jepa_loss(llm_jepa_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`F.cosine_similarity(a, b, dim=-1)` compares matching rows.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from transformers import AutoModelForCausalLM, AutoTokenizer

PRED_TOKEN = "<pred>"


def load_gpt2():
    """GPT-2 (124M) with one extra token, `<pred>`, for the predictor."""
    tokenizer = AutoTokenizer.from_pretrained(utils.GPT2_ID, revision=utils.GPT2_REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_special_tokens({"additional_special_tokens": [PRED_TOKEN]})
    model = AutoModelForCausalLM.from_pretrained(utils.GPT2_ID, revision=utils.GPT2_REVISION).to(device)
    model.resize_token_embeddings(len(tokenizer))
    return model, tokenizer


def embed(model, tokenizer, texts: list[str]) -> t.Tensor:
    """Last-layer hidden state of the last token of each text (right-padded)."""
    tokenizer.padding_side = "right"
    batch = tokenizer(texts, return_tensors="pt", padding=True).to(device)
    return last_token_embedding(model(**batch, output_hidden_states=True).hidden_states[-1], batch.attention_mask)


def train_llm_jepa(
    jepa_weight: float = 1.0, seed: int = 0, *, n_train: int = 300, epochs: int = 8, shuffled_pairs: bool = False, lm_weight: float = 1.0, show_progress: bool = True,
):
    """Fine-tune GPT-2 to write the regular expression after the arrow, with the LLM-JEPA term at weight `jepa_weight`.

    `shuffled_pairs=True` pairs each description with another pair's regular expression in the JEPA term only. `lm_weight=0` drops the next-token loss (the control that can collapse).
    """
    t.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, tokenizer = load_gpt2()
    pairs = utils.regex_pairs(n_train + 300, seed=123)
    train_pairs = pairs[:n_train]
    optimiser = t.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    batch_size, steps = 16, epochs * (n_train // 16)
    scheduler = t.optim.lr_scheduler.LambdaLR(optimiser, lambda step: 1 - step / steps)
    model.train()
    with tqdm(total=steps, disable=not show_progress, desc="fine-tuning") as bar:
        for _ in range(epochs):
            order = rng.permutation(n_train)
            for b in range(n_train // batch_size):
                batch = [train_pairs[i] for i in order[b * batch_size : (b + 1) * batch_size]]
                tokenizer.padding_side = "right"
                full = tokenizer([d + " => " + r + tokenizer.eos_token for d, r in batch], return_tensors="pt", padding=True).to(device)
                labels = full.input_ids.clone()
                labels[full.attention_mask == 0] = -100
                for i, (d, _) in enumerate(batch):
                    labels[i, : len(tokenizer(d + " =>").input_ids)] = -100  # next-token loss on the regular expression only
                with t.autocast(device.type, dtype=t.bfloat16, enabled=device.type == "cuda"):
                    lm_loss = lm_weight * model(**full, labels=labels).loss
                    if jepa_weight > 0:
                        text_views_, code_views = text_views(batch, 1, PRED_TOKEN)
                        code_embedding = embed(model, tokenizer, code_views).float()
                        if shuffled_pairs:
                            code_embedding = code_embedding.roll(1, 0)
                        loss = llm_jepa_loss(lm_loss, embed(model, tokenizer, text_views_).float(), code_embedding, jepa_weight)
                    else:
                        loss = lm_loss
                optimiser.zero_grad()
                loss.backward()
                t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
                scheduler.step()
                bar.update(1)
    return model.eval(), tokenizer


@t.no_grad()
def evaluate_llm(model, tokenizer, n_train: int = 300) -> dict:
    """Exact-match accuracy on 300 unseen descriptions (greedy decoding), and the retrieval of each regex from its description's embedding among the 300."""
    test_pairs = utils.regex_pairs(n_train + 300, seed=123)[n_train:]
    hits = 0
    for i in range(0, 300, 100):
        chunk = test_pairs[i : i + 100]
        tokenizer.padding_side = "left"
        batch = tokenizer([d + " => " for d, _ in chunk], return_tensors="pt", padding=True).to(device)
        out = model.generate(**batch, max_new_tokens=40, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        hits += sum(tokenizer.decode(o[batch.input_ids.shape[1] :], skip_special_tokens=True).strip() == r for (_, r), o in zip(chunk, out))
    text_views_, code_views = text_views(test_pairs, 1, PRED_TOKEN)
    text_embedding = t.cat([embed(model, tokenizer, text_views_[i : i + 100]) for i in range(0, 300, 100)]).float()
    code_embedding = t.cat([embed(model, tokenizer, code_views[i : i + 100]) for i in range(0, 300, 100)]).float()
    similarity = F.normalize(text_embedding, dim=-1) @ F.normalize(code_embedding, dim=-1).T
    retrieval = (similarity.argmax(1) == t.arange(300, device=device)).float().mean().item()
    return {"exact match": hits / 300, "regex retrieval": retrieval, "text embedding": text_embedding.cpu().numpy()}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ The same probes for all
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One core, five worlds

We now have five trained encoders, each with its three controls, and the same probe. The probe for each world reads one factor that the network was never told about:

| world | the factor the probe reads | from |
| --- | --- | --- |
| time series | the slow wave's frequency | the patch-averaged latent |
| sound | the root note's pitch (log frequency) | the patch-averaged latent |
| video | the digit's class (ten one-hot values) | the content branch |
| photo and caption | the **meaning** of the caption: its coordinates along the top eight principal directions of the captions' embeddings | the encoder's class-token latent |
| language | the length of the regular expression, in characters | the embedding of the description (its last token) |

For every row, all four encoders get **the same probe** (ridge, with the strength chosen on a validation slice), **the same split** of the same examples, and **the same number of features**, and the error is measured on a test slice that neither the fit nor the ridge choice saw. A row compares its own four encoders; rows are not comparable with each other.

TODO
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print('todo')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/signature.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
TODO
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
stub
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
## What this lesson doesn't show

Five tiny instances on generated data, one real-data instance and one GPT-2 fine-tune. They show that **one piece of code, with a few switches, learns something readable in five very different kinds of data**. They don't show:

- **That these are the published models.** Our encoders have well under a million trained parameters (VL-JEPA's and LLM-JEPA's learned parts are bigger, with a frozen CLIP and a pretrained GPT-2 under them) and none of them saw more than a few thousand examples. A probe error of 0.01 on a two-sine world says that the mechanism works, not how well TS-JEPA does on real series.
- **That the papers' own recipes were followed beyond the three switches.** We reproduced the **teacher update, the distance and the mask** of each source as the Part 1 table lists them. We didn't reproduce their architectures, their data, their schedules or their benchmarks, and we didn't train any of them for long enough to compare numbers with the papers.
- **That a probe means "used".** A linear probe finds what a linear map can read. The collapsed twin shows that a probe error can be high because the representation is empty, and the random encoder shows that it can be low because the *architecture* already carries the factor. Neither says what a downstream model would do with the representation.
- **Anything about other seeds beyond the quiz's two.** The signature table is one seed per cell. The quiz runs use two seeds and tell you how much to trust differences of a given size.
- **A fair comparison of the five objectives.** The five rows differ in their data, their probes and their scales, so their errors are not comparable *across* rows: each row is a comparison between its own four encoders.
- **What happens at scale.** Whether an EMA teacher or a frozen one, an L1 or an L2, is better for a given modality is decided by experiments the papers ran at a scale we can't.

## Nine more JEPAs, as reading cards

Each card says what the paper predicts, what its teacher is and how it is updated, and its distance. The point of the cards is the last two: in each case, ask which switch of `JEPACore` the paper turns. The arXiv numbers are the versions we read.

| model | teacher and how it is updated | distance | what it predicts |
| --- | --- | --- | --- |
| **3D-JEPA** ([2409.15803](https://arxiv.org/abs/2409.15803)) | a **frozen** pretrained 3D teacher whose outputs are discrete-VAE tokens; **no EMA** | 1 - cosine | the tokens of three target blocks of a point cloud, from one large context block with the targets' points removed |
| **US-JEPA** ([2602.19322](https://arxiv.org/abs/2602.19322)) | a **frozen** domain teacher (a foundation model for ultrasound); "eliminates the need for EMA" | smooth L1 | block targets in 224-pixel grayscale ultrasound frames |
| **BiJEPA** ([2603.00049](https://arxiv.org/abs/2603.00049)) | **EMA**, momentum 0.995 (sine and Lorenz series) or 0.99 (MNIST), with stop-gradient | $\alpha\lVert P_\text{fwd} f(x) - s_y\rVert^2 + (1-\alpha)\lVert P_\text{bwd} f(y) - s_x\rVert^2$, with $\alpha = 0.5$ | the target view from the context view **and** the context view from the target view, with two predictors |
| **MJEPA** ([2606.25225](https://arxiv.org/abs/2606.25225)) | **EMA** of the context encoder (0.999 to 1, cosine schedule) | L1 on masked positions, an unweighted sum of nine terms (three within one modality, six across) | masked audio and video tokens, within and across modalities, from one shared transformer |
| **Demo-JEPA** ([2605.20811](https://arxiv.org/abs/2605.20811)) | a V-JEPA 2-style world model; the encoder is not trained in the stages that matter | L2 on latents, in three stages | a goal latent from a demonstration, for planning with CEM (a "Dreamer Predictor" here is a latent regressor, not a Dreamer RSSM) |
| **SparseJEPA** ([2504.16140](https://arxiv.org/abs/2504.16140)) | **not specified** by the paper | $\frac1M\sum_{i}\sum_{j\in B_i}\lVert\hat s_{y_j}-s_{y_j}\rVert^2 + \beta L_\text{KL} + \lambda \sum_g \sum_j \lVert W^{(g)}_{\cdot,j}\rVert_2$ | block targets in images; the last term is a **group-norm penalty** on the matrix that maps latents to groups |
| **Audio-JEPA** ([2507.02915](https://arxiv.org/abs/2507.02915)) | **EMA** with a cosine schedule from 0.996 to 1; the teacher encodes the **whole** spectrogram | mean squared L2 over masked patches (the released code's default is a normalised variant) | 40-60% randomly masked patches of a 128 x 256 log-mel spectrogram |
| **T-JEPA** ([2610.05731](https://arxiv.org/abs/2610.05731)) | **EMA**, 0.998 to 0.9996, with stop-gradient | $L = L_\text{rec} + 0.5\,L_\text{pred}$: squared L2 on all patches across forward pairs of time steps, plus a pixel reconstruction | the latent field of a later satellite observation, conditioned on the **time gap** between observations |
| **TC-JEPA** ([2605.03245](https://arxiv.org/abs/2605.03245)) | **EMA** copy of the context encoder, with stop-gradient | $L = L_\text{predict} + \lambda L_\text{sparse} + \beta L_\text{consistency}$, with $L_\text{predict} = \frac{1}{\lvert B_y\rvert}\sum_{j\in B_y}\lVert\hat z_{y_j}-z_{y_j}\rVert_2$ (unsquared), $\lambda = 0.1$, $\beta = 0.5$ | block targets in images, conditioned on captions through patch-word similarity maps $O = \max(\cos(q, K), 0)$ |

Three things in the table are easy to get wrong:

- **Three different papers have nearly the same name.** TS-JEPA ([2509.25449](https://arxiv.org/abs/2509.25449)) is the time-series model we built an instance of. **T-JEPA** is about satellite image time series and **TC-JEPA** is a text-conditional I-JEPA for images: neither is a time-series model, and neither is TS-JEPA.
- **A-JEPA and Audio-JEPA are different papers.** A-JEPA (Fei et al., [2311.15830](https://arxiv.org/abs/2311.15830)) uses block masks that move from I-JEPA's random blocks to time-frequency ones. Audio-JEPA (Tuncay et al.) masks patches at random. In both, the teacher reads the whole spectrogram, which is the contract Part 2's `masked_step` writes.
- **SparseJEPA is only partly specified.** Its group-norm penalty is defined. The distribution behind its KL term, and how its teacher is updated, are not defined in the paper.

And the one summary the table gives for free, grouped by what the teacher is. **EMA**: TS-, T-, A-, Audio-, MJEPA, BiJEPA and TC-JEPA. **Frozen**: 3D- and US-JEPA. **A jointly trained target**: VL-JEPA. **None**: MC-JEPA and LLM-JEPA. **Unspecified**: SparseJEPA.

## Questions to try

1. **Build 3D-JEPA's setup.** Generate point clouds of three shapes (a sphere, a cube, a torus; a few hundred points each), cut each into patches of nearby points, and train a masked-prediction JEPA with `JEPACore(..., teacher="frozen", loss="cos", teacher_encoder=...)`, where the frozen teacher is a **pretrained patch autoencoder** you train first and freeze (3D-JEPA's teacher produces discrete tokens; a continuous bottleneck will do). Reuse `masked_step`, with three target blocks and the context's overlap removed. Read the shape class out with the lesson's probe against a random encoder. Predict first: does a frozen teacher that was never trained to be easy to predict still give a readable student?
2. **Which switch matters most?** Take the time-series instance and turn each switch alone (teacher: `"ema"`, `"frozen"`, `"shared"`; loss: `"l1"`, `"l2"`, `"cos"`; momentum: 0.9, 0.998). Which one changes the frequency probe by the most? Which changes the feature spread?
3. **A frozen teacher that is random.** The Try-it cell below uses `teacher="frozen"` with a copy of the *untrained* encoder. What does it mean that a student can learn to predict a random network's features, and why is that not the same as 3D-JEPA's frozen teacher?
4. **Phase.** The slow wave's phase is much harder to read than its frequency. Why is the mean of the patch latents a bad place to look for it? Fit the probe on the latent of the first patch only.
5. **Pairs for LLM-JEPA.** The JEPA term pairs a description with its regular expression. What other pair of views could one use for a language model (a question and its answer, a sentence and its translation)? What would the shuffled-pair twin of that pair be?
6. **Selective decoding.** VL-JEPA only decodes text when asked. With the embedding your encoder predicts, retrieve the five nearest captions of the held-out set and write down what one decoding step would have to do to choose among them.

## Further reading

- Assran et al., [*Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*](https://arxiv.org/abs/2301.08243) (2023): I-JEPA, the model of [14.1].
- [*TS-JEPA*](https://arxiv.org/abs/2509.25449) (2025): L1 on masked patches, EMA at 0.998, ten patches, 70% masked.
- Fei, Fan and Huang, [*A-JEPA: Joint-Embedding Predictive Architecture Can Listen*](https://arxiv.org/abs/2311.15830) (2023).
- Bardes, Ponce and LeCun, [*MC-JEPA*](https://arxiv.org/abs/2307.12698) (2023), and Bardes et al., [*VICReg*](https://arxiv.org/abs/2105.04906) (2022).
- [*VL-JEPA*](https://arxiv.org/abs/2512.10942) (2025).
- Huang, LeCun and Balestriero, [*LLM-JEPA*](https://arxiv.org/abs/2509.14252) (2025), and its [code](https://github.com/rbalestr-lab/llm-jepa).
- The next section in this chapter, [14.5], leaves JEPAs and asks whether a transformer trained on mazes knows the maze's walls; [19.3] asks whether the representations of models like these converge.
'''
