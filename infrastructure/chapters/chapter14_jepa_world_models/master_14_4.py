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
    {"title": "The same questions for all", "icon": "5-circle-fill", "subtitle": "(10%)"},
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
Five papers, five kinds of data, one recipe: predict, in a space of learned features, the part of the input you can't see from the part you can. Does the recipe really stay the same, and what does it learn in each world?

We ask it on worlds we generate, with small models we train ourselves, and every instance comes with controls that can fail: a twin trained on mismatched pairs, a twin whose teacher is the student itself, and a random network.
The sharpest test is in the video world: two digits, moving in opposite directions, so that the picture as a whole doesn't move at all. Can a network trained only on single digits see both motions?
Before each result you will be asked to predict it, and at the end of the lesson there are five questions about experiments we ran and did not show you.

You will build one JEPA core, whose teacher and loss are switches, use it for the time-series and sound instances, and train three more instances (motion, photo and caption, language), each with the objective and the teacher update of its own paper.
You will find out what each one learned in one figure, *One core, five worlds*, beside a shuffled-pair twin, a collapsed twin and a random encoder.

In this section you will:

- write the pieces of a JEPA (an EMA update, a collapse check, a masked step) and assemble the first ones into one core;
- train a time-series instance (TS-JEPA) and a sound instance (A-JEPA) with their teacher contracts, then an MC-JEPA that splits motion from content, a VL-JEPA that predicts caption embeddings from photos, and an LLM-JEPA that adds an embedding term to GPT-2's loss;
- test what each learned with held-out probes and interventions (ablate the motion, read a displaced digit, move two digits in opposite directions), against controls that can fail in the ways a JEPA is known to fail;
- read nine more family members as cards, each with its objective and its teacher update, and write a 3D-JEPA yourself.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [14.1] I-JEPA from Scratch and [14.2] V-JEPA and Video World Models.

See also [12.1] CLIP and SigLIP from Scratch, which builds the two-way contrastive loss that VL-JEPA's retrieval objective uses (you do not need it: you write that loss here in six lines).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One predictive core, several choices

You'll write an EMA update and a collapse check, and assemble them into one core whose teacher and loss are switches. Then you'll see which switch each paper flips.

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
> - Intervene before claiming that a branch "knows" anything: ablate the motion, read the content from a displaced frame, and move two digits in opposite directions

### 4️⃣ Across modalities

You'll train VL-JEPA (predict a frozen text encoder's embedding of a caption from frozen CLIP features of a photo) and LLM-JEPA (an embedding-prediction term next to GPT-2's language-modelling loss on descriptions and regular expressions).

> ##### Learning Objectives
>
> - Implement the bidirectional InfoNCE loss and a retrieval score, and compare retrieval with CLIP's own zero-shot scores
> - Implement the LLM-JEPA objective: last-token embeddings of two views, and a cosine distance next to the language-modelling loss
> - Predict whether an auxiliary embedding-prediction term helps a language model write the regular expression

### 5️⃣ The same questions for all

You'll ask each world one question with the same data split and the same controls for every encoder (a probe where a probe is fair, the task's own score where it isn't), and put the five worlds in one figure beside their shuffled-pair, collapsed and random twins.

> ##### Learning Objectives
>
> - Implement a ridge probe and a normalised probe error, and select the ridge on data the reported error never sees
> - Check whether each collapsed twin actually collapsed, with a feature spread and an effective rank, and say so when it didn't
> - Put a paired uncertainty on a comparison, and see why one probe for all five worlds would have been unfair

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

The exercise tests run on a CPU in seconds. The lesson's own runs need a CUDA GPU: five small instances train for between 15 seconds and a few minutes each, and GPT-2 is fine-tuned five times.
A full run took 15 to 30 minutes on an NVIDIA RTX 5090 Laptop GPU (the longer time with the machine busy) with a peak of 3.2 GB of GPU memory, so a GPU with 6 GB should do.
The first run downloads 2,000 photos from COCO (about 330 MB), CLIP ViT-B/32 (about 0.6 GB), the MiniLM sentence encoder (about 90 MB), GPT-2 (about 0.5 GB) and the MNIST digits (about 12 MB). Treat the difficulty ratings and time estimates as relative.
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
pd.set_option("display.max_columns", None)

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

Every model in this lesson does the same thing. It takes two views of one example (a signal's past and its future, a spectrogram with a hole in it, a photo and its caption) and trains a network to **predict the representation of one view from the other**.
Not the pixels, not the samples: the representation.

Three parts do the work:

- a **context encoder** $f_\theta$ turns the visible view into a representation;
- a **predictor** $g_\phi$ turns that into a guess about the representation of the hidden view;
- a **teacher** $f_{\bar\theta}$ produces the representation the guess is compared with (the **target**), and its output is never trained to be easy to predict.

$$L = d\big(g_\phi(f_\theta(x_{\text{context}})),\ \operatorname{sg}[f_{\bar\theta}(x_{\text{target}})]\big)$$

where $\operatorname{sg}$ means "no gradient flows through this". [14.1] built this with I-JEPA and showed what happens when you remove the teacher's slow update and the stop-gradient: the loss goes to zero and the representation collapses to a constant.

What differs from paper to paper is exactly three things, and this lesson makes each of them a **switch** in one piece of code, `JEPACore`, which the time-series and sound instances use directly:

- **the teacher**: an **EMA** of the encoder (I-JEPA, V-JEPA, TS-JEPA, A-JEPA), a **frozen** network that never changes (3D-JEPA, US-JEPA, VL-JEPA's text side), or the student itself (nothing keeps it from collapsing, so it's our control);
- **the distance** $d$: squared L2 (I-JEPA, A-JEPA), L1 (V-JEPA, TS-JEPA), 1 - cosine (3D-JEPA, LLM-JEPA), or InfoNCE (VL-JEPA, in Part 4);
- **the mask**: which part the encoder sees and which part it must predict.

The next exercise is the core with its switches; the EMA update and the collapse check it needs are [14.1]'s. The other instances use the same ideas, a target that is not trained to be easy, a distance and a collapse check, in code of their own.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Two of the pieces you already built in [14.1], so we import them. `update_target_encoder(online, target, ema_decay)` moves every parameter of the target towards the online network, in place and without gradient:
$\bar\theta \leftarrow m\,\bar\theta + (1-m)\,\theta$. `collapse_diagnostics(features)` returns the two collapse checks: the **feature spread** (the mean standard deviation of a coordinate; 0 means constant)
and the **effective rank** (the exponential of the entropy of the shares of variance among the principal directions; it says in how many directions the representation varies, not how large the variation is).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from part1_ijepa_from_scratch.solutions import collapse_diagnostics, update_target_encoder

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The core, with switches

Now we put the three parts together. `JEPACore` holds the context encoder, the predictor and a teacher, and exposes the two things a training loop needs: the **target** for an input, and the **distance** between a prediction and a target. The switches are the arguments:

- `teacher="ema"`: the teacher starts as a copy of the encoder and follows it by `update_target_encoder` after each step;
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
- `target(*inputs)`: the teacher's output (pass every argument on to the teacher). For `"ema"` and `"frozen"` it carries no gradient; for `"shared"` it does;
- `distance(prediction, target)`: the L1, L2 or 1 - cosine distance, as a scalar mean. An unknown loss name is a `ValueError`;
- `update_teacher()`: an EMA step (`update_target_encoder`) for `"ema"` (reading `self.momentum` when it is called), and nothing for the others.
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

    def target(self, *inputs):
        """The teacher's representation of `inputs` (all arguments go to the teacher). No gradient unless the teacher is shared."""
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        if self.teacher_kind == "shared":
            return self.teacher(*inputs)
        with t.no_grad():
            return self.teacher(*inputs)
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
            update_target_encoder(self.encoder, self.teacher, self.momentum)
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

Two entries need a word.
MC-JEPA is the odd one out: it is in the family because it learns content and motion in a shared embedding space with no pixel decoder, but it has no EMA teacher and no mask, and collapse is prevented by VICReg's variance and covariance terms instead.
And in VL-JEPA's paper the text encoder is trained along with the predictor; here it is a frozen MiniLM sentence encoder with a small trainable linear layer on top, which keeps the idea (predict a text embedding, with negatives to prevent collapse) while costing one download of 90 MB.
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

Before we train anything, we need a way to ask what a representation knows. We'll use the same one for every instance in this lesson, so that results are comparable: a **linear probe**.
Take the encoder's output for a set of examples, fit a ridge regression from it to a **factor** we know (a frequency, a pitch, a velocity), and measure the error on examples the probe never saw.
The error is divided by the factor's variance, so $0$ means "read perfectly" and $1$ means "no better than guessing the average".

A probe doesn't say that the encoder *uses* the factor, only that it is there to be read by something linear. That is why we'll always put the same probe on three other encoders: one that was trained on mismatched pairs, one that collapsed, and one that was never trained.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The probe is the ridge regression with an unpenalised intercept that you wrote in [14.1] (penalty `ridge * n`), here reading numbers instead of classes, so it is given: `utils.fit_probe` and `utils.probe_error`.
It standardises the features with the training set's statistics, **chooses the ridge strength on a separate validation set** and reports the error on a **test set** that neither the fit nor the choice has seen.
It takes a fixed split of the examples (`2,000 / 500 / 1,000`), so every encoder is read with the same data, the same probe and the same ridge grid.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from part4_jepa_family.utils import fit_probe, probe_error

PROBE_SPLIT = (slice(0, 2000), slice(2000, 2500), slice(2500, 3500))  # train, validation, test

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The first world: a time series nobody labelled

Our first world is a series of 160 samples made of **two sine waves**: a slow one (2 to 10 cycles over the series) and a fast one (12 to 24 cycles), each with its own phase and amplitude, plus a little noise.
The series is cut into **ten patches of sixteen samples**. We never give the network a frequency, a phase or an amplitude: only the samples.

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

The encoder is a small transformer over patches: a linear map from a 16-sample patch to 64 numbers, a learned position, three transformer layers.
The predictor gets the encoder's output for the visible patches, adds a **mask token** with the position of each hidden patch, runs two transformer layers and returns a guess for every hidden patch.
Both are the plain building blocks of [14.1] and [1.1] and they're given here: what we care about is the loss around them.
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

Which patches are hidden is a design choice, and TS-JEPA's is the simplest: pick the visible patches uniformly at random, the same number for every series.
We need indices, not booleans, because the encoder only *sees* the visible patches (they are gathered before it runs: hidden patches cost nothing and can't leak).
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

For each of `batch` series choose `n_visible` of the `n_patches` patch positions uniformly at random, without replacement.
Return `(visible, hidden)`: two integer tensors of shape `(batch, n_visible)` and `(batch, n_patches - n_visible)`, each row **sorted**, together covering every patch exactly once. Draw the random numbers from `generator` so runs can be repeated.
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
The training loop's generator lives on the GPU, so draw on the generator's device: `torch.rand(batch, n_patches, generator=generator, device=generator.device)`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the loss that makes it a JEPA. For a batch of patches, the **student** sees only the visible patches. The **teacher** supplies the targets: the latents of the hidden patches. And here is the first place two papers disagree.
In TS-JEPA and A-JEPA, as in I-JEPA, **the teacher reads the whole input** and we then *select* the hidden positions of its output. Its latent for a hidden patch has therefore been computed with the help of everything else in the series.
That's what makes the target worth predicting.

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
    if teacher_sees == "hidden":
        target = core.target(gather(patches, hidden), hidden)
    else:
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
fast_frequency = probe_factors["freq2"].cpu().numpy()[:, None]
slow_phase = np.c_[probe_factors["phase1"].cos().cpu().numpy(), probe_factors["phase1"].sin().cpu().numpy()]


def train_ts(**choices) -> JEPACore:
    """The time-series instance with TS-JEPA's loss and momentum; `choices` changes anything else."""
    settings = {"teacher": "ema", "loss": "l1", "momentum": 0.998} | choices
    return train_masked_jepa(make_series_patches, settings.pop("mask_fn", ts_mask), 10, 16, **settings)


ts_models = {
    "TS-JEPA (EMA, L1)": train_ts(),
    "shuffled-pair twin": train_ts(shuffled_targets=True),
    "collapsed twin": train_ts(teacher="shared"),
}
t.manual_seed(0)
ts_models["random encoder"] = JEPACore(TokenEncoder(16, 10), TokenPredictor(10)).to(device).eval()
ts_features = {name: encode_tokens(core, probe_patches) for name, core in ts_models.items()}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `latent_map`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Before any probe, look at the representation itself. Each held-out series is one point in the encoder's 64-dimensional output space. Project the cloud onto its two directions of largest variance (the first two principal components) so that you can draw it.
Return the coordinates `(n, 2)`, largest variance first, and the **share** of the total variance each of the two directions holds.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def latent_map(features):
    """The first two principal components of (n, d) features: coordinates (n, 2) and the two shares of the variance."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    centred = features - features.mean(axis=0)
    _, singular, directions = np.linalg.svd(centred, full_matrices=False)
    return centred @ directions[:2].T, singular[:2] ** 2 / (singular**2).sum()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_latent_map(latent_map)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Centre first, then `np.linalg.svd`: the rows of `Vt` are the directions, in order of variance, and the squared singular values are proportional to the variances.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** you will see the trained encoder's map of 3,500 series it was never told anything about, coloured by each series' slow frequency, then the same dots coloured by the fast frequency, then the untrained network's map.
Draw the three on paper. A blob, separate clusters, or some other shape? Which colouring will look ordered?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ts_seeds = {0: ts_models["TS-JEPA (EMA, L1)"], 1: train_ts(seed=1, show_progress=False), 2: train_ts(seed=2, show_progress=False)}


def mapped(features):
    coords, shares = latent_map(features)
    return {"coords": coords, "shares": shares, "slow": probe_error(features, slow_frequency, PROBE_SPLIT), "fast": probe_error(features, fast_frequency, PROBE_SPLIT)}


seed_maps = {seed: mapped(encode_tokens(core, probe_patches)) for seed, core in ts_seeds.items()}
untrained_map = mapped(ts_features["random encoder"])
utils.plot_latent_map(probe_patches.flatten(1).cpu().numpy(), slow_frequency[:, 0], fast_frequency[:, 0], seed_maps, untrained_map)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/latent_map.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

@@MAP@@

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the numbers, with the probe, for the trained encoder and its three controls:

- a **shuffled-pair twin**: the teacher reads *another* series, so its targets say nothing about the visible patches;
- a **collapsed twin**: the teacher is the encoder itself, with the gradient flowing through the target (`teacher="shared"`);
- a **random encoder**: the same network, never trained.

And two readings that use no network. A probe on the Fourier magnitudes of the raw series, and a probe on **one number** per series: where the Fourier magnitude peaks, among 1 to 11 cycles.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ts_rows = []
for name, features in ts_features.items():
    ts_rows.append({
        "encoder": name,
        "slow frequency error": probe_error(features, slow_frequency, PROBE_SPLIT),
        "fast frequency error": probe_error(features, fast_frequency, PROBE_SPLIT),
        "phase error": probe_error(features, slow_phase, PROBE_SPLIT),
        "feature spread": features.std(0).mean(),
        "effective rank": collapse_diagnostics(t.from_numpy(features)).effective_rank,
    })
display(pd.DataFrame(ts_rows).set_index("encoder").round(3))
series = probe_patches.flatten(1).cpu().numpy()
fft_peak = utils.fft_peak_frequency(series)
print(f"no network, Fourier magnitudes (81 numbers): slow frequency error {probe_error(np.abs(np.fft.rfft(series)), slow_frequency, PROBE_SPLIT):.3f}")
print(f"no network, the position of the Fourier peak (1 number): slow frequency error {probe_error(fft_peak, slow_frequency, PROBE_SPLIT):.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

@@TABLE@@

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Three things you can change

The recipe had three choices that a paper makes for you. Change one at a time and keep everything else:

1. **What the teacher reads.** Your `masked_step` has three contracts: everything (the default here), only the hidden patches (what TS-JEPA's paper does), or only the visible patches, which the student has already seen.
2. **How much is hidden**: 7 of 10 patches (the default), 5 of 10, or 3 of 10.
3. **Whether anything stops collapse**: the shared teacher in the table above.

**Make a prediction first:** which of these changes will hurt the frequency read-out, and which will make no difference? Rank the three teacher contracts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def visible_mask(n_visible: int):
    return lambda n, generator: random_patch_masks(n, 10, n_visible, generator)


levers = {
    "teacher reads everything, 3 of 10 visible (default)": {},
    "teacher reads only the hidden patches": {"teacher_sees": "hidden"},
    "teacher reads only the visible patches": {"teacher_sees": "visible"},
    "5 of 10 patches visible": {"mask_fn": visible_mask(5)},
    "7 of 10 patches visible": {"mask_fn": visible_mask(7)},
}
lever_rows = []
for name, choices in levers.items():
    cores = [ts_seeds[0], ts_seeds[1]] if not choices else [train_ts(seed=seed, show_progress=False, **choices) for seed in [0, 1]]
    features = [encode_tokens(core, probe_patches) for core in cores]
    errors = [probe_error(f, slow_frequency, PROBE_SPLIT) for f in features]
    lever_rows.append({"change": name, "seed 0": errors[0], "seed 1": errors[1], "feature spread (seed 0)": features[0].std(0).mean()})
display(pd.DataFrame(lever_rows).set_index("change").round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

@@LEVERS@@

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The second world: sound

Time series are the easy case, because the patches are one-dimensional. Sound is usually a picture: a **spectrogram**, which has time along one axis and frequency along the other.
A-JEPA (Fei et al., 2023) treats the log-mel spectrogram of a recording like an image and masks **blocks** of it, so a hidden patch is surrounded by hidden patches in both time and frequency, and the encoder can't fill it in by interpolating.

Our masks are a simplification of A-JEPA's: the paper uses a masking curriculum, which starts from random blocks and moves towards masks that follow the structure of time and frequency; we keep fixed random blocks throughout.

We generate one second of sound at 8 kHz in three kinds: a **tone** (a note with two quiet overtones), a **chord** (a major triad, three notes at ratios 1, 1.26 and 1.5 of a root) and a **chirp** (a note gliding up by 80%), with the root note between 200 and 800 Hz.
The **log-mel spectrogram** is the power in 32 frequency bands spaced like our hearing (mel), over 32 time frames, with the log taken so that loud and quiet matter alike. You write it yourself.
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
    """A-JEPA-style masks: three random 3 x 3 blocks of the 8 x 8 patch grid are hidden, topped up (or trimmed) with random patches to exactly `n_hidden` hidden patches. A simplification: the paper's curriculum of masks is left out."""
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
A-JEPA's contract differs from TS-JEPA's in three ways: **L2** loss, EMA at 0.996, and a mask made of blocks.
And one more thing that matters most: the teacher encodes the **whole** spectrogram and we select the hidden positions of its output, just as in `masked_step`'s default.
We train it, with the same three controls as before, and read out the **pitch** of the root note (log frequency).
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
    au_rows.append({
        "encoder": name,
        "pitch error": probe_error(features, pitch, PROBE_SPLIT),
        "kind error": probe_error(features, kind, PROBE_SPLIT),
        "feature spread": features.std(0).mean(),
        "effective rank": collapse_diagnostics(t.from_numpy(features)).effective_rank,
    })
display(pd.DataFrame(au_rows).set_index("encoder").round(3))
spectrograms = probe_audio.flatten(1).cpu().numpy()  # no network: all 1,024 numbers of each spectrogram
print(f"the same probe on the raw spectrogram: pitch error {probe_error(spectrograms, pitch, PROBE_SPLIT):.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The sound instance reads pitch with error **0.003**, the shuffled-pair twin **0.172**, the collapsed twin **0.158** and the random encoder **0.178**. The kind of sound (tone, chord or chirp) is easy for everyone:
0.006 for the trained encoder and 0.033 for the random one. We read pitch because it needs the model to have predicted something.
With no network at all, the same probe on the 32 time-averaged mel bands reads pitch with error 0.046: much better than a random encoder, and far from the trained one's 0.003.

**Look at the collapsed twin's row.** Its features have a spread of 0.002, against 0.673 for the trained encoder: it did collapse. And yet the probe reads pitch from it with error 0.158, about as well as from a random network.
The probe **standardises** its features before it fits, which blows a nearly constant vector up to unit variance and lets it read whatever tiny differences are left.
A probe that standardises can hide a collapse, and so can the effective rank: the collapsed twin's 14.3 is higher than the trained encoder's 10.8. The feature spread is the number that shows the collapse, and section 5 adds a probe that doesn't standardise.

</details>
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

Watch a digit slide across a canvas. Two kinds of facts describe the clip: **what** is moving (a 7), which doesn't change from frame to frame, and **how** it moves (3 pixels right, 2 up per frame), which doesn't depend on which digit it is.
MC-JEPA (Bardes et al., 2023) trains one encoder to carry both, with two objectives that share it:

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

A clip is a digit, a start position and a velocity. Return its two frames, stacked on dimension 1: shape `(n, 2, 1, 64, 64)`. Frame 0 shows the digit centred at `start`, and frame 1 shows the **same** digit at `start + velocity`.
Use `utils.render_digits(digits, centres)`, which takes `(n, 28, 28)` digits and `(n, 2)` centres in pixels (x, y).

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

The flow branch outputs a **flow field**: for every pixel $(x, y)$ of frame 0, a displacement $(u, v)$ in pixels saying where to look in frame 1. If it's right, frame 1 *sampled* at $(x+u, y+v)$ reproduces frame 0.
That is a **backward warp**, and the difference between frame 0 and the warped frame 1 is an unsupervised signal for motion: no one told the network what a velocity is.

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

`image` is `(n, c, h, w)` and `flow` is `(n, 2, h, w)` in **pixels**, with `flow[:, 0]` the horizontal and `flow[:, 1]` the vertical displacement. Return the image sampled at (pixel position + flow): output pixel $(y, x)$ equals `image` at $(y + v, x + u)$.
Pixels that look outside the image are zero.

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

The loss is `20 x` the photometric error of the warped frame plus a smoothness term on the flow, plus `0.3 x` the VICReg loss. MC-JEPA alternates the two objectives on different datasets; at this scale we add them on the same batch.
Two choices are ours.
The photometric error is measured on the frames and on 9 x 9 box-blurred copies of them, because a thin stroke that has moved further than its own width gives the flow no gradient to follow (and the blurred copy of frame 1 is blurred *before* it is warped, so the sampling reads a smooth image); and the VICReg loss has weight 0.3.
Without them the flow branch trained well in some of our runs and not at all in others, from the same seed.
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


def blur(frames: t.Tensor) -> t.Tensor:
    """A 9 x 9 box blur: a digit's thin stroke has no gradient to follow once it has moved more than its width, a blurred one has."""
    return F.avg_pool2d(frames, 9, 1, 4)


def train_mc_jepa(
    digits: t.Tensor, steps: int = 2500, seed: int = 0, *, variance_terms: bool = True, shuffled_pairs: bool = False, content_objective: bool = True, batch_size: int = 128, show_progress: bool = True,
) -> MCJEPA:
    """Train MC-JEPA's two objectives together. `variance_terms=False` drops VICReg's variance and covariance terms (invariance only). `content_objective=False` leaves only the flow losses.
    `shuffled_pairs=True` pairs frame 0 with another clip's frame 1 (flow) and another digit (content)."""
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
        warped = warp(other(frame1), flow)
        photometric = (frame0 - warped).abs().mean() + (blur(frame0) - warp(blur(other(frame1)), flow)).abs().mean()  # fine, and coarse: warp the *pre-blurred* frame, so the sampling sees a smooth image
        smooth = (flow[:, :, 1:] - flow[:, :, :-1]).abs().mean() + (flow[..., 1:] - flow[..., :-1]).abs().mean()
        view1, view2 = augment(frame0, generator), augment(utils.render_digits(other(digits[index]), start), generator)
        z1, z2 = model.projector(model.content_readout(view1)), model.projector(model.content_readout(view2))
        content_loss = vicreg_loss(z1, z2) if variance_terms else 25 * F.mse_loss(z1, z2)
        loss = 20 * photometric + 0.5 * smooth + 0.3 * content_objective * content_loss
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return model.eval()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We train MC-JEPA and the same three controls as before. The **shuffled-pair twin** gets, for the flow, frame 1 of *another* clip and, for the content branch, a *different digit* as the second view.
The **collapsed twin** drops VICReg's variance and covariance terms and keeps only the invariance term, which a constant embedding satisfies perfectly. The **random encoder** is the network at its initial weights.

We read two things out of the two branches: the **digit's class** (one-hot, ten values) from the content branch's representation of frame 0, and the **velocity** (two numbers) from the motion branch's, which is the flow head's hidden map pooled over space.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

all_digits, all_labels = utils.load_mnist(9500, device=device)
train_digits = all_digits[:6000]  # the digits MC-JEPA trains on; the probe's 3,500 digits are different ones
probe_digits, probe_labels = all_digits[6000:], all_labels[6000:]

generator = t.Generator(device).manual_seed(5000)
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
        "content effective rank": collapse_diagnostics(t.from_numpy(content)).effective_rank,
    })  # fmt: skip
display(pd.DataFrame(mc_rows).set_index("encoder").round(3))
shift = utils.centroid_shift(probe_clips)  # no network: two numbers per clip
thumbnails = utils.centred_thumbnail(probe_clips[:, 0])  # no network: 8 x 8 numbers, after centring the ink
print(f"no network: velocity error from the shift of the brightness centroid {probe_error(shift, velocity_np, PROBE_SPLIT):.5f}; "
      f"digit error from a centred 8 x 8 thumbnail {probe_error(thumbnails, digit_onehot, PROBE_SPLIT):.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The content branch reads the digit with error **0.687**, no better than the shuffled-pair twin (0.641) or the collapsed twin (0.657), and the random encoder is at **0.929**: the shared encoder has learned something about digits, but not because of the content objective (the twins, which got the wrong second view or no variance terms, read as well), and it is the weakest reading in this lesson.
The motion branch is the opposite: velocity error **0.005** for MC-JEPA against **0.729** for the random encoder and **0.011** for the shuffled-pair twin.
That last number is strange, since the twin trained on mismatched frames. Hold on to it: an experiment below shows what this twin has learned.

**The collapsed twin has not collapsed on velocity.** Dropping VICReg's variance and covariance terms shrinks the content branch's feature spread from 0.053 to 0.016, but the motion branch is trained by the flow loss, which doesn't need them: its velocity error is 0.003, the best in the table.
VICReg's two terms protect the content branch; the flow branch needs no protection, because a constant can't predict a flow.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Does the flow branch train every time?** The warp's backward pass adds gradients with atomic operations, so two runs of the same seed can differ a little on a GPU, and a flow branch can occasionally fail to find the motion at all. Four more seeds, read out the same way:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

seed_errors = {0: mc_rows[0]["motion branch: velocity error"]}
for seed in [2, 3, 4, 5]:
    other_model = train_mc_jepa(train_digits, seed=seed, show_progress=False)
    seed_errors[seed] = probe_error(mc_readouts(other_model, probe_clips)[1], velocity_np, PROBE_SPLIT)
    del other_model
print("velocity error of the trained model by seed:", {seed: round(float(error), 3) for seed, error in seed_errors.items()})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''

Read these next to the seed-0 value of the table: a flow branch that works reads the velocity with an error of a few thousandths to a couple of hundredths. If one of your runs reads **0.1 or more**, the flow didn't train: train again with another seed, and look at whether the photometric loss fell.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Intervene before you claim anything

A probe that reads velocity out of the motion branch doesn't show that the model *uses* the motion between the frames: perhaps the digit's position in frame 0 predicts the velocity in this world. Two interventions, with the controls that make them fair:

1. **Ablate the motion**: show the model frame 0 twice. The velocity reading should fall to what you'd get by always answering "zero velocity" (the average), so we print that guess too.
2. **Read the content from the displaced frame**: a content branch that has learned what the digit *is* should read it from frame 1 (the digit, moved) with the probe fitted on frame 0.
   Showing the model frame 0 in every condition would make "the content reading doesn't change" automatic, so we don't.

We fit one probe per branch on the ordinary clips of the training part of the probe set and apply it unchanged to the intervened clips, for the trained model and for each control. The clips come from a population of 3,500 digit-and-velocity pairs that no earlier choice in this lesson was tuned on.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

intervention_rows = []
test = PROBE_SPLIT[2]
labels_test, velocity_test = probe_labels[test].cpu().numpy(), probe_velocity[test].cpu().numpy()
ablated = ablate_motion(probe_clips[test])
zero_guess = np.abs(velocity_test).mean()  # the error of always answering "zero velocity"
for name, model in mc_models.items():
    content_features, motion_features = mc_features[name]
    read_content = fit_probe(content_features, digit_onehot, PROBE_SPLIT)[0]
    read_velocity = fit_probe(motion_features, velocity_np, PROBE_SPLIT)[0]
    ordinary_content, ordinary_motion = mc_readouts(model, probe_clips[test])
    _, ablated_motion = mc_readouts(model, ablated)
    true_read, still_read = read_velocity(ordinary_motion), read_velocity(ablated_motion)
    displaced_content = mc_readouts(model, probe_clips[test][:, [1, 0]])[0]  # the content branch reads frame 1
    intervention_rows.append({
        "encoder": name,
        "velocity error, ordinary clips": np.abs(true_read - velocity_test).mean(),
        "velocity error, motion ablated": np.abs(still_read - velocity_test).mean(),
        "velocity error, always answering zero": zero_guess,
        "size of the velocity read, ordinary clips": np.abs(true_read).mean(),
        "size of the velocity read, motion ablated": np.abs(still_read).mean(),
        "digit read from frame 0": (read_content(ordinary_content).argmax(1) == labels_test).mean(),
        "digit read from frame 1 (displaced)": (read_content(displaced_content).argmax(1) == labels_test).mean(),
        "same answer from both frames, per clip": (read_content(ordinary_content).argmax(1) == read_content(displaced_content).argmax(1)).mean(),
    })
display(pd.DataFrame(intervention_rows).set_index("encoder").round(2).T)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''

<details><summary>Help - how should I interpret this?</summary>

Read the columns as one score per encoder, and the rows as what happens when we intervene:

- **Ordinary clips**: the trained model's velocity is read with a mean absolute error of 0.15 pixels per frame (a random encoder: 2.04).
- **Motion ablated** (frame 0 shown twice): the velocity the probe reads shrinks from 2.50 pixels in size to 0.07, close to zero. That is a direct comparison with zero; an error equal to that of always answering zero (2.51) would not by itself show it.
  The random encoder's readings on still clips are 0.62 in size.
- **Content read from frame 1** (the digit displaced by up to 5 pixels in each direction, with the digit probe fitted on frame 0): the trained model reads 68% of the digits from frame 0 and 66% from frame 1, but it gives **the same answer on both frames for only 76% of clips**.
  So the digit reading is about as *accurate* after a displacement, and not *invariant* to it: about a quarter of the individual answers change. The random encoder agrees with itself on 48%.

The shuffled-pair twin reads ordinary velocity at 0.23, far better than a random encoder although it never saw a digit move. The next experiment is a sharper test of the flow.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Two digits, two opposite motions

Everything so far moves one digit. A cheap summary of "something moved" is the shift of the whole picture's brightness centroid, and with one digit that summary *is* the velocity, so a model could be doing something much simpler than tracking. Here is a test that removes it.

Put **two** digits side by side, one moving four pixels up and the other four pixels down. The picture as a whole hasn't moved: its brightness centroid is the same in both frames. Then **reverse the two motions**, keeping each digit's identity:
A moves down and B moves up. (The first version of this test, below, has a hole. See whether you can find it before the text does.)
Only a model whose flow is *local*, one that sees which pixels moved where, can get both digits right.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `two_digit_clip`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return the two-frame clip `(n, 2, 1, 64, 64)` in which digit A starts at `start_a` and moves by `velocity_a`, and digit B starts at `start_b` and moves by `velocity_b`. Where the digits' pixels overlap, keep the picture within `[0, 1]`. Use `motion_content_views` for each digit.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def two_digit_clip(digits_a, digits_b, start_a, start_b, velocity_a, velocity_b):
    """Two frames (n, 2, 1, 64, 64) of two digits, each with its own start and velocity, in one picture."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (motion_content_views(digits_a, start_a, velocity_a) + motion_content_views(digits_b, start_b, velocity_b)).clamp(0, 1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_two_digit_clip(two_digit_clip, motion_content_views)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Add the two single-digit clips and clamp the sum. Each single-digit clip is `motion_content_views(digits, start, velocity)`.

</details>

<details><summary>Expected output</summary>

The test should print `All tests in `test_two_digit_clip` passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Make a prediction first

Digit A starts at x = 18 and digit B at x = 46, both at y = 32 (the vertical coordinate points down the picture). In the first condition A moves up (velocity (0, -4)) and B moves down (0, +4); in the second they swap.
The models are MC-JEPA, its twins, the random encoder, and one more control: **flow loss only, shuffled pairs**, a network trained on nothing but warping one digit's picture onto a *different* digit's.
For MC-JEPA, that last control and the random encoder, what do you expect the flow on A's pixels and on B's pixels to be, in each condition: two opposite motions (-4 and +4), or about the same on both (0, the average)?
Write down in particular what you expect from the control that never saw a digit move.
Then run the cell. The truth is always -4 and +4, so a model that sees only "the picture as a whole" has error 4 on every digit.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

n_pairs = 300
digits_a, digits_b = probe_digits[test][:n_pairs], probe_digits[test][n_pairs : 2 * n_pairs]  # 600 different digits: no digit is in two pairs
# give the two digits of a pair the same total brightness (dim the brighter one), so that opposite motions leave the picture's centroid where it was
ink_a, ink_b = digits_a.sum((1, 2), keepdim=True), digits_b.sum((1, 2), keepdim=True)
digits_a, digits_b = digits_a * (t.minimum(ink_a, ink_b) / ink_a), digits_b * (t.minimum(ink_a, ink_b) / ink_b)
start_a = t.tensor([18.0, 32.0], device=device).expand(n_pairs, 2)
start_b = t.tensor([46.0, 32.0], device=device).expand(n_pairs, 2)
up, down = t.tensor([0.0, -4.0], device=device).expand(n_pairs, 2), t.tensor([0.0, 4.0], device=device).expand(n_pairs, 2)
naive_clips = {"A up, B down": two_digit_clip(digits_a, digits_b, start_a, start_b, up, down), "A down, B up": two_digit_clip(digits_a, digits_b, start_a, start_b, down, up)}
rows_y = t.arange(64, device=device, dtype=t.float32)[None, :, None]
centroid_y = lambda frame: (frame[:, 0] * rows_y).sum((1, 2)) / frame[:, 0].sum((1, 2))
shifts = [(centroid_y(clips[:, 1]) - centroid_y(clips[:, 0])).abs().max().item() for clips in naive_clips.values()]
print(f"largest vertical shift of the whole picture's brightness centroid, over all clips: {max(shifts):.4f} pixels")

counter_models = dict(mc_models)
counter_models["flow loss only, shuffled pairs"] = train_mc_jepa(train_digits, shuffled_pairs=True, content_objective=False, show_progress=False)


@t.no_grad()
def digit_flows(model: MCJEPA, clips: t.Tensor, n_digits: int) -> np.ndarray:
    """The model's mean vertical flow over the pixels of each digit (digits sit in equal columns), ignoring the 6 rows at the top and bottom edge. `(n, n_digits)`."""
    flow = model.flow(clips[:, 0], clips[:, 1])[0][:, 1]  # (n, 64, 64): the vertical flow
    ink = clips[:, 0, 0] > 0.2
    ink[:, :6], ink[:, -6:] = False, False  # near the edges the warp has nothing to compare with
    column = t.arange(64, device=clips.device) * n_digits // 64
    masks = [ink & (column == i)[None, None, :] for i in range(n_digits)]
    return t.stack([(flow * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1) for m in masks], dim=1).cpu().numpy()


def score_motion(models: dict, clips_by_condition: dict, truths: dict) -> tuple[pd.DataFrame, dict]:
    """One row per model: its mean flow on each digit, the fraction of clips where it gets every direction right, and its error. Also returns the error per clip-pair.

    `truths[condition]` is the vertical velocity of each digit, left to right. The last row is what one shift and one slope for the whole picture
    can do at best (it is handed the truth): vertical velocity = a + k * (position from left to right)."""
    rows, errors_by_model = [], {}
    for name, model in models.items():
        row, errors, right = {"encoder": name}, [], []
        for condition, clips in clips_by_condition.items():
            truth = np.array(truths[condition], dtype=float)
            flows = digit_flows(model, clips, len(truth))
            row[condition] = " / ".join(f"{v:+.1f}" for v in flows.mean(0))
            right.append((np.sign(flows) == np.sign(truth)).all(1))
            errors.append(np.abs(flows - truth).mean(1))
        errors_by_model[name] = np.mean(errors, axis=0)
        row["every direction right"], row["error"] = np.mean(right), errors_by_model[name].mean()
        rows.append(row)
    row, errors, right = {"encoder": "one shift and one slope, at best"}, [], []
    for condition, truth in truths.items():
        position = np.arange(len(truth))
        best = np.polyval(np.polyfit(position, truth, 1), position)
        row[condition] = " / ".join(f"{v:+.1f}" for v in best)
        right.append((np.sign(best.round(6)) == np.sign(truth)).all())
        errors.append(np.abs(best - truth).mean())
    row["every direction right"], row["error"] = np.mean(right), np.mean(errors)
    rows.append(row)
    return pd.DataFrame(rows).set_index("encoder").round(2), errors_by_model


two_digits = {"A up, B down": [-4, 4], "A down, B up": [4, -4]}

naive_table, naive_errors = score_motion(counter_models, naive_clips, two_digits)
display(naive_table)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Every trained network gets the direction right. Before you believe that this shows they see motion, try to beat the test without seeing any.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `one_frame_guess`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Guess which way digit A moved from **a single frame** `(n, 1, 64, 64)`: return `+1` for "A up, B down" and `-1` for "A down, B up", one per picture. A single picture contains no motion, so any success is a flaw in the test.
Think about where the two digits *are* after each motion, when both started at the same height. A useful number is the brightness-weighted sum of $(x - 31.5)(y - 31.5)$ over the pixels.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def one_frame_guess(frame):
    """+1 ("A up, B down") or -1 ("A down, B up") for each picture (n, 1, 64, 64), from that one picture alone."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x = t.arange(64, device=frame.device, dtype=frame.dtype) - 31.5
    y = x[:, None]
    moment = (frame[:, 0] * x * y).sum((1, 2))  # positive: brightness in the top left and bottom right
    return t.where(moment > 0, 1, -1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_one_frame_guess(one_frame_guess)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

With the origin in the middle of the picture, $(x-31.5)(y-31.5)$ is positive in the top left and the bottom right quarters. After "A up, B down" the left digit is high and the right digit low.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]


def one_frame_score(clips_by_condition: dict, frame: int) -> float:
    """The fraction of clips whose direction `one_frame_guess` gets right when it is shown only frame `frame` of each clip."""
    guesses = [one_frame_guess(clips[:, frame]) == (1 if condition == "A up, B down" else -1) for condition, clips in clips_by_condition.items()]
    return t.cat(guesses).float().mean().item()


print(f"one-frame guess on these clips: from the first frame {one_frame_score(naive_clips, 0):.3f}, from the last frame {one_frame_score(naive_clips, 1):.3f} (chance 0.5)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
From the first frame it is a coin toss, and from the **last frame it is (almost) always right**, without any motion at all. Both digits started at the same height, so whichever is higher at the end is the one that moved up. The table above therefore proves nothing about motion.

The repair has to make one picture uninformative about the direction, however clever the reader. Two changes do it:

1. Each digit gets its own **random height**, and the picture wraps around from bottom to top (like a scrolling screen), so that every height is equally likely before and after the motion.
2. The second condition is the first **played backwards**: exactly the same two pictures, in the other order, so the opposite motion.

The first picture and the second then have the same distribution, and no function of one picture can tell them apart better than chance.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

heights = t.Generator(device).manual_seed(6000)
shift_a, shift_b = (t.randint(0, 64, (n_pairs,), device=device, generator=heights) for _ in range(2))
forwards = (utils.roll_rows(motion_content_views(digits_a, start_a, up), shift_a) + utils.roll_rows(motion_content_views(digits_b, start_b, down), shift_b)).clamp(0, 1)
counter_clips = {"A up, B down": forwards, "A down, B up": forwards.flip(1)}
print(f"one-frame guess on the new clips: from the first frame {one_frame_score(counter_clips, 0):.3f}, from the last frame {one_frame_score(counter_clips, 1):.3f} (chance 0.5)")


counter_table, counter_errors = score_motion(counter_models, counter_clips, two_digits)
display(counter_table)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''

<details><summary>Help - how should I interpret this?</summary>

Look at the columns **direction right** and **error** together. A model that only knew "the picture as a whole moved" would answer 0 for both digits and be wrong by 4 on every one.
MC-JEPA gets the direction right on 100% of the clips: its flow on the left digit is -2.9 and on the right one +2.5 when A moves up and B moves down, and +2.8 and -2.6 when the clip is played backwards.
**Both signs flip with the motions**, so the flow is local, although it was trained only on pictures with one digit. It underestimates the speed (mean absolute error 1.31 pixels).
The one-frame guesser scored 0.52 and 0.48 on these clips. Over a clip and its reverse its two scores add to 1 by construction, so what matters is that both are near 0.5.

**Now look at the control that only ever warped mismatched pairs.** It has no content objective and it never saw a digit move, and it gets the direction right on 98% of the clips (error 2.30): **warping alone is enough to see motion**.
Making one picture look like another rewards finding, for each patch, where its ink went, and that question has an answer even between two different digits.
The shuffled-pair twin of the table (mismatched pairs for both objectives) is at 90%, and the collapsed twin (correct pairs, no variance terms) at 100%. Only the untrained network is at chance.
What the correct pairs buy is accuracy: MC-JEPA's error is lower than the shuffled-pair twin's by 0.96 pixels (95% interval 0.88 to 1.04, resampling the 300 pairs of digits, no digit in two pairs; one training seed each).

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Three digits, so that no single slope will do

Two digits still leave a way out that doesn't track anything: give the *whole picture* a vertical velocity that changes steadily from left to right, a **shear** (one shift and one slope).
Up on the left and down on the right is exactly such a slope, as the last row of the table shows. So add a third digit in the middle and move the three **up, down, up** (and, played backwards, down, up, down). No shift plus slope can produce that: it can only rise or fall from left to right.

**Make a prediction first:** will MC-JEPA still get every direction right? And the controls that were trained on mismatched pairs?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

digit_sets = [probe_digits[test][i * n_pairs : (i + 1) * n_pairs] for i in range(3)]  # 900 different digits
least_ink = t.stack([d.sum((1, 2)) for d in digit_sets]).min(0).values
digit_sets = [d * (least_ink / d.sum((1, 2)))[:, None, None] for d in digit_sets]
rolls = t.Generator(device).manual_seed(6001)
up_down_up = 0
for digits, x, velocity in zip(digit_sets, [11.0, 32.0, 53.0], [up, down, up]):
    start = t.tensor([x, 32.0], device=device).expand(n_pairs, 2)
    shift = t.randint(0, 64, (n_pairs,), device=device, generator=rolls)
    up_down_up = up_down_up + utils.roll_rows(motion_content_views(digits, start, velocity), shift)
up_down_up = up_down_up.clamp(0, 1)
three_clips = {"up, down, up": up_down_up, "down, up, down": up_down_up.flip(1)}
three_digits = {"up, down, up": [-4, 4, -4], "down, up, down": [4, -4, 4]}
three_table, three_errors = score_motion(counter_models, three_clips, three_digits)
display(three_table)
gap = three_errors["MC-JEPA (flow + VICReg)"] - three_errors["shuffled-pair twin"]  # paired over the same 300 triples of digits
boot = np.random.default_rng(0)
resampled = [gap[boot.integers(0, len(gap), len(gap))].mean() for _ in range(2000)]
print(f"trained minus shuffled-pair twin, error per triple: {gap.mean():+.2f} pixels (95% interval {np.percentile(resampled, 2.5):+.2f} to {np.percentile(resampled, 97.5):+.2f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

@@THREE@@

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_counter_motion({name: counter_models[name] for name in ["MC-JEPA (flow + VICReg)", "flow loss only, shuffled pairs", "random encoder"]}, three_clips, three_digits, device)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/counter_motion.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''

<details><summary>Help - how should I interpret this?</summary>

The figure shows one pair of digits, with the average flow over each digit written above each panel: frame 0 in magenta, frame 1 in green, the flow in yellow. The left column is the truth, then each model's prediction.
The lower row is the upper row played backwards, so the colours swap and every arrow should turn around.
MC-JEPA's arrows point up on one digit and down on the other, and both reverse. The control trained on mismatched pairs gets the two vertical directions too, with arrows that wander sideways. The random encoder's flow is zero.
What this establishes: the motion branch reads the motion between the frames (on a still clip its reading is close to zero) and the flow is local rather than a whole-picture shift, on clips where a single picture tells nothing.
What it does **not** establish is that predicting a frame from *its own* past is the reason: a warping loss learns to see motion from mismatched pairs.

</details>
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

The fourth view pair is a photograph and its caption. VL-JEPA (2025) predicts the **embedding of the caption** from the image, instead of generating the caption word by word; the text only has to be produced later, and only if you ask for it.
A prediction in embedding space can say "something like these captions" without committing to one wording, which is exactly what a latent prediction is for.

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

A training pair is a photo's tokens and **one random caption's** embedding.
Given `tokens` `(n_photos, 50, 768)`, `captions` `(n_photos, 5, d)` and the photo indices `index` `(batch,)`, return `(tokens[index], one caption embedding per photo)`, choosing which of the five captions uniformly at random with `generator`.
The caption must belong to the same photo.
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

`torch.randint(0, 5, (len(index),), generator=generator, device=generator.device)` picks the captions (the training loop's generator lives on the GPU); index with both `index` and the choice.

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

Normalise `predicted` and `target` (both `(n, d)`), compute the `(n, n)` matrix of cosine similarities divided by `temperature`, and return the average of two cross-entropies:
**rows** (each prediction must pick its own target: label $i$ for row $i$) and **columns** (each target must pick its own prediction).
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

For each query in `predicted` `(q, d)`, find the `k` candidates in `candidates` `(m, d)` with the highest **cosine** similarity. `candidate_owner` `(m,)` says which photo each candidate caption belongs to, and `true_index` `(q,)` is each query's own photo.
Return the fraction of queries for which at least one of the `k` retrieved captions belongs to the query's photo.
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
    """Train VL-JEPA on the first `fraction` of the 1,500 training photos.

    `shuffled_captions=True` pairs each photo with another photo's caption. `negatives=False` replaces InfoNCE by a plain cosine distance to the (trainable) target, the collapse control.
    """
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
def retrieval_hits(photos: dict, encoder: VLEncoder, text_layer: nn.Linear) -> np.ndarray:
    """Which of the 500 held-out photos retrieve one of their own five captions at rank 1 (the per-photo version of `evaluate_retrieval`, for paired comparisons)."""
    tokens = photos["tokens"][N_TRAIN:].to(device).float()
    captions = text_layer(photos["minilm"][N_TRAIN:].to(device).reshape(-1, 384))
    similarity = F.normalize(encoder(tokens), dim=-1) @ F.normalize(captions, dim=-1).T
    return (similarity.argmax(1) // utils.CAPTIONS_PER_PHOTO == t.arange(len(tokens), device=device)).cpu().numpy()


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
We train VL-JEPA and three controls. A **shuffled-caption twin** gets every photo paired with a random other photo's caption, so there is nothing to learn.
A **collapsed twin** keeps the pairs but takes away the negatives: it just pulls each prediction towards its caption's embedding (a cosine distance), and the target layer is trainable, so nothing stops both from agreeing on a constant.
The **random encoder** is the same network untrained. As a ceiling we add **CLIP's own zero-shot retrieval**, which was trained on 400 million pairs with a model about forty times larger than ours.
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
<details><summary>Help - how should I interpret this?</summary>

VL-JEPA retrieves one of a held-out photo's five captions at rank 1 for **46.6%** of the photos (79.0% within the top five), against 0.2% (1.0%) for the random encoder.
For the shuffled-caption twin, which paired each photo with another photo's caption, it is **0.000** (chance is 0.002): it was trained on mismatched pairs and retrieves nothing.

**The collapsed twin has not collapsed.** Without negatives it retrieves 31.2% (59.6% in the top five): its feature spread is 0.774, close to the trained encoder's 0.979.
Its target is the caption's embedding passed through the trainable linear layer (which moves at 5% of the rate), so a constant solution exists in principle: both sides could agree on one output. This run did not find it.
The negatives bought **15 points of top-1 retrieval**, not the avoidance of a collapse, and we did not try a faster target layer.
We did not test a text encoder trained jointly, as in the paper, where the target can move and a collapse is possible.

The **CLIP zero-shot control** (76.2% top-1) uses CLIP's own trained text tower. Ours uses CLIP's frozen image tokens and a frozen MiniLM, and trains only a small transformer and a linear layer on 1,500 photos.

</details>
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
Each panel shows the three captions the prediction is closest to among the 2,500; `OWN` marks a caption written for that photo.
The captions retrieved for the wrong photos are not random: the street-sign photo retrieves captions about street signs, and the fire-hydrant photo captions about a dog on the ground.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## LLM-JEPA: an embedding-prediction term next to next-token prediction

The last instance is a language model.
LLM-JEPA (Huang, LeCun and Balestriero, 2025) fine-tunes a language model on pairs of **views** of the same thing, such as a description and its code, and adds one term to the usual next-token loss: the embedding of the description (plus a few extra "predictor" tokens) should be close, in cosine distance, to the embedding of the code.

$$L \;=\; \underbrace{\textstyle\sum_{\ell} L_{\text{LLM}}(\text{Text}_{1:\ell-1},\ \text{Text}_\ell)}_{\text{next-token loss}} \;+\; \lambda \cdot d\big(\operatorname{Pred}(\operatorname{Enc}(\text{Text})),\ \operatorname{Enc}(\text{Code})\big)$$

Here $\operatorname{Enc}$ is **the last-layer hidden state of the last token**;
$\operatorname{Pred}$ appends $k$ extra "predictor" tokens to the text and takes the embedding of the last of them (so it is the model itself, with the same weights, and it's the identity when $k=0$); and $d$ is a cosine distance.
There is **no EMA teacher and no stop-gradient**: the same weights embed both views, and the next-token loss is what keeps the embeddings from collapsing.

Our task is a toy language, small enough to generate: a description like *A line that ends with the word "box", then three digits* paired with its regular expression, `box\d{3}$`.
We fine-tune GPT-2 (124M parameters) on 300 pairs and test it on 300 others it never saw: the model writes the regular expression after the arrow, greedily, and **a hit is an exact match**.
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

Given `pairs` of `(description, regex)`, return the two views as lists of strings.
The **text view** is the description, then the arrow `" =>"`, then the predictor token `pred_token` repeated `k_pred` times (so `k_pred=0` is just the description and the arrow). The **code view** is the bare regular expression.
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
    hits = []
    for i in range(0, 300, 100):
        chunk = test_pairs[i : i + 100]
        tokenizer.padding_side = "left"
        batch = tokenizer([d + " =>" for d, _ in chunk], return_tensors="pt", padding=True).to(device)
        out = model.generate(**batch, max_new_tokens=40, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        hits += [tokenizer.decode(o[batch.input_ids.shape[1] :], skip_special_tokens=True).strip() == r for (_, r), o in zip(chunk, out)]
    text_views_, code_views = text_views(test_pairs, 1, PRED_TOKEN)
    text_embedding = t.cat([embed(model, tokenizer, text_views_[i : i + 100]) for i in range(0, 300, 100)]).float()
    code_embedding = t.cat([embed(model, tokenizer, code_views[i : i + 100]) for i in range(0, 300, 100)]).float()
    similarity = F.normalize(text_embedding, dim=-1) @ F.normalize(code_embedding, dim=-1).T
    retrieved = similarity.argmax(1).cpu().tolist()
    retrieval = float(np.mean([code_views[j] == code_views[i] for i, j in enumerate(retrieved)]))  # a hit is the same regular expression, not the same index
    return {"exact match": float(np.mean(hits)), "hits": np.array(hits), "regex retrieval": retrieval}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Make a prediction first

Does adding the JEPA term help GPT-2 write the regular expression?
Write down your guess (better, worse, the same, and by roughly how much in exact matches out of 300) and a second guess: what does the JEPA term do to **how close the description's embedding sits to its own regular expression's embedding**, measured as retrieval among the 300 test regular expressions?
Then run the cell.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

llm_configs = {
    "next-token only (no JEPA term)": dict(jepa_weight=0.0),
    "LLM-JEPA (weight 1)": dict(jepa_weight=1.0),
    "shuffled-pair twin": dict(jepa_weight=1.0, shuffled_pairs=True),
    "collapsed twin (JEPA term only)": dict(jepa_weight=1.0, lm_weight=0.0),
}  # the weight-100 runs, with their matched shuffled control, are the quiz's last question
llm_runs, llm_rows = {}, []
for name, config in llm_configs.items():
    model, tokenizer = train_llm_jepa(**config)
    llm_runs[name] = evaluate_llm(model, tokenizer)
    del model
model, tokenizer = load_gpt2()
llm_runs["untuned GPT-2"] = evaluate_llm(model.eval(), tokenizer)
del model
llm_rows = [{"model": name, "exact match (of 300)": int(run["hits"].sum()), "regex retrieval": run["regex retrieval"]} for name, run in llm_runs.items()]
display(pd.DataFrame(llm_rows).set_index("model").round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Fine-tuned for 8 epochs on 300 pairs, GPT-2 writes **215 of the 300** unseen regular expressions exactly with next-token loss alone and **215** with the LLM-JEPA term at weight 1.
The **shuffled-pair twin**, whose embedding term pulls each description toward another description's regex, gets **213**. The **collapsed twin** (the embedding term only, no next-token loss) writes **0**, as does the untuned GPT-2.
(The prompt ends at the arrow, exactly where training put the first character of the regular expression: a trailing space in the prompt would be a different token from the one the model saw in training, and would cost many matches.)

**The embedding term did not move retrieval.** From the description's embedding, picking its own regex among the 300 (a match of the regex string counts, since two descriptions can have the same one) is near chance with and without the term:
0.007 for both (two hits of 300), where chance is about 0.003.
We did not dig into why; a candidate is that GPT-2's last-layer states are very alike across texts (an effective rank of about four), so a cosine distance has little to separate.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

**What the prediction asked for.** 215 against 215 is **no detectable effect**: the paired difference in exact-match error is 0.000 (95% interval -0.033 to +0.033, section 5), and the shuffled-pair twin, whose term carries no information about the right regular expression, is at 213.
With 300 test descriptions and one seed we could miss a difference of about ten matches either way, so this is an inconclusive result and not a demonstration that the term does nothing.
The paper's gains come with larger models, more data and its own tuning of the weight and the number of predictor tokens, and the quiz asks what a much louder term does here.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ The same questions for all
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One core, five worlds

We now have five trained encoders, each with its three controls. Each row of the figure below asks one question of its world, and the same four encoders answer it:

| world | the question | how it is scored |
| --- | --- | --- |
| time series | what is the slow wave's frequency? | a linear probe on the patch-averaged latent, normalised error |
| sound | what is the root note's pitch (log frequency)? | the same probe |
| video | how fast is the digit moving? | the same probe, on the motion branch |
| photo and caption | which caption belongs to this photo, among 2,500? | 1 minus top-1 retrieval on 500 held-out photos |
| language | does the model write the regular expression? | 1 minus exact matches on 300 unseen descriptions |

The rows have **different metrics**, and the figure gives each its own scale. For the three probed rows the number is a normalised error: 0 reads the factor perfectly, and 1 is what answering with the average every time gives.
For the last two rows it is 1 minus an accuracy: 1 means every attempt failed.
A 1 in one row is not the same thing as a 1 in another, so compare bars **within a row**, and read each row's own baselines: its shuffled-pair twin, its collapsed twin and its random (or untuned) encoder, and for language the model fine-tuned on next-token loss alone.
For every probed row, all four encoders get **the same probe** (ridge, strength chosen on a validation slice), **the same examples and split** and **the same number of features**, and the error is measured on a test slice that neither the fit nor the ridge choice saw.

Why not one probe for all five rows?
We tried: reading the *meaning of a caption* out of VL-JEPA's latent and the *length of the regular expression* out of GPT-2's embedding works about as well for a random encoder as for the trained one, because the inputs (CLIP's tokens, a pretrained language model) already carry those factors.
A probe can't tell what training added when the input already says it, and the lesson's [Bonus](#bonus) asks you to find which questions a probe *can* answer there.

Each claim "the trained encoder beats a control" comes with **the paired difference**: for every test example, the difference of the two encoders' errors, averaged, with a 95% interval from resampling the test examples.
We report it against **two** controls: the random encoder, which says whether training learned anything, and the **shuffled-pair twin, which says whether the relation between the views is what taught it**. The second is the scientifically interesting one.
The interval says how much the *test set* could move the difference. It doesn't include seed-to-seed variation: the quiz's runs use two seeds.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `paired_difference`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

A comparison of two encoders needs an interval, and the right one is **paired**: both encoders are tested on the same examples, so what varies is the *difference* on each example, not each encoder's error on its own.
Given two arrays of per-example errors, return the mean of `errors_a - errors_b` and a 95% interval for it, from resampling **the examples** (the same indices for both arrays) `n_boot` times and taking the 2.5th and 97.5th percentiles of the resampled means.

Resample the *differences*. If you resampled the two arrays independently, the interval would include the variation between examples that the pairing removes, and it would be far too wide.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def paired_difference(errors_a: np.ndarray, errors_b: np.ndarray, n_boot: int = 2000) -> tuple[float, float, float]:
    """Mean of (a minus b) over the test examples, and a 95% bootstrap interval from resampling the examples."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    difference = errors_a - errors_b
    rng = np.random.default_rng(0)
    means = [difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(n_boot)]
    return float(difference.mean()), *map(float, np.percentile(means, [2.5, 97.5]))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_paired_difference(paired_difference)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`difference = errors_a - errors_b`, then `difference[rng.integers(0, len(difference), len(difference))].mean()` is one bootstrap mean. `np.percentile(means, [2.5, 97.5])` gives the interval.

</details>

<details><summary>Expected output</summary>

The test should print `All tests in `test_paired_difference` passed!`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def per_example_error(features: np.ndarray, factors: np.ndarray, split) -> np.ndarray:
    """Each test example's squared error of the probe, divided by the factor's variance on the test slice (averaged over factors)."""
    predict, _ = fit_probe(features, factors, split)
    test = split[2]
    return (((predict(features[test]) - factors[test]) ** 2) / factors[test].var(0)).mean(1)


@t.no_grad()
def vl_latents(encoder: VLEncoder) -> np.ndarray:
    return t.cat([encoder.features(photos["tokens"][i : i + 250].to(device).float()).cpu() for i in range(0, 2000, 250)]).numpy()


velocity_features = {name: motion for name, (content, motion) in mc_features.items()}
vl_features = {name: vl_latents(pair[0]) for name, pair in vl_models.items()}
vl_miss = {name: 1.0 - retrieval_hits(photos, *pair) for name, pair in vl_models.items()}
llm_miss = {name: 1.0 - run["hits"] for name, run in llm_runs.items()}

# per row: the four encoders' errors, and each encoder's per-example errors (for the paired difference)
probed = {
    "time series: slow frequency": (ts_features, slow_frequency),
    "sound: pitch": (au_features, pitch),
    "video: speed and direction": (velocity_features, velocity_np),
}
ENCODERS = ["trained", "shuffled-pair twin", "collapsed twin", "random / untuned"]
signature, per_example = {}, {}
for row, (features, factors) in probed.items():
    per_example[row] = dict(zip(ENCODERS, [per_example_error(f, factors, PROBE_SPLIT) for f in features.values()]))
    signature[row] = {name: float(e.mean()) for name, e in per_example[row].items()}  # (the mean of the per-example errors is the probe's normalised error)
no_network = {
    "time series: slow frequency": ("Fourier peak, 1 number", fft_peak),
    "sound: pitch": ("probe on the raw spectrogram", spectrograms),
    "video: speed and direction": ("shift of the brightness centroid", utils.centroid_shift(probe_clips)),
}
for row, (label, features) in no_network.items():
    per_example[row]["no network"] = per_example_error(features, probed[row][1], PROBE_SPLIT)
    signature[row][f"no network: {label}"] = float(per_example[row]["no network"].mean())
per_example["photo: caption retrieval"] = dict(zip(ENCODERS, vl_miss.values()))
language_names = {
    "trained": "LLM-JEPA (weight 1)", "shuffled-pair twin": "shuffled-pair twin", "collapsed twin": "collapsed twin (JEPA term only)",
    "random / untuned": "untuned GPT-2", "next-token only": "next-token only (no JEPA term)",
}  # fmt: skip
per_example["language: regex written"] = {name: llm_miss[key] for name, key in language_names.items()}
for row in ("photo: caption retrieval", "language: regex written"):
    signature[row] = {name: float(e.mean()) for name, e in per_example[row].items()}

paired_rows = []
for row, errors in per_example.items():
    for control in ["shuffled-pair twin", "random / untuned"] + (["no network"] if "no network" in errors else []) + (["next-token only"] if row.startswith("language") else []):
        difference, low, high = paired_difference(errors["trained"], errors[control])
        paired_rows.append({"row": row, "trained minus": control, "paired difference": difference, "95% interval": f"{low:+.3f} to {high:+.3f}"})
display(pd.DataFrame(paired_rows).set_index(["row", "trained minus"]).round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The comparison with the random encoder is large in the first four rows.
The comparison that matters is the one with the **shuffled-pair twin**: it is large for the time series, the sound and the photo rows, where the twin learned nothing from mismatched pairs, and it is **near zero for video**, where (as the counter-motion test showed) the flow loss rewards measuring a displacement even between two different digits.
The language rows are different in kind: an untuned GPT-2 can't write regular expressions at all, so the comparison with it says nothing about the JEPA term.
The comparisons with the **next-token-only** model and with the shuffled-pair twin are the ones that test it: weight 1 minus next-token only is 0.000 (95% interval -0.033 to +0.033), and weight 1 minus its shuffled-pair twin is -0.007 (-0.023 to +0.010).
There is no detectable effect, and neither interval excludes a small one.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

collapse_rows = []
for row, features in {"time series": ts_features, "sound": au_features, "video: content branch": {n: c for n, (c, m) in mc_features.items()}, "photo": vl_features}.items():
    for name, f in features.items():
        raw = {"time series": (slow_frequency, "frequency"), "sound": (pitch, "pitch")}.get(row)
        one_scale = (f - f[PROBE_SPLIT[0]].mean(0)) / f[PROBE_SPLIT[0]].std(0).mean()  # one number divides every feature: their sizes relative to each other survive
        collapse_rows.append({"world": row, "encoder": name, "feature spread": f.std(0).mean(), "effective rank": collapse_diagnostics(t.from_numpy(f)).effective_rank,
                              "probe error, raw scale": probe_error(f, raw[0], PROBE_SPLIT, standardise=False) if raw else np.nan,
                              "probe error, one common scale": probe_error(one_scale, raw[0], PROBE_SPLIT, standardise=False) if raw else np.nan})  # fmt: skip
display(pd.DataFrame(collapse_rows).set_index(["world", "encoder"]).round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Did each collapsed twin collapse?** It depends on the row, and the last two columns are the new check: the same ridge probe without standardising each feature, once on the features exactly as they are, and once with **one common scale** (every feature divided by the same number, so that their sizes relative to each other survive).

- **Time series and sound: in scale, yes; in content, not entirely.** A feature spread of 0.000 and 0.002 against 0.443 and 0.673. On the raw features the collapsed twins' error is 0.999 and 0.832, but with one common scale it is 0.303 and 0.158, as with standardising (0.304 and 0.158).
  So the raw-scale failure does not show that the information is gone. The features are tiny, and a ridge penalty that is small for features of size 1 is crushing for features a thousand times smaller. What a downstream layer can use depends on the scale it expects.
- **Video: partly.** The content branch's spread drops from 0.053 to 0.016, but the motion branch, which the variance terms never touched, is as good as before.
- **Photo and caption: no.** The no-negatives twin has a spread of 0.774. Its target is a caption embedding passed through a trainable layer, so a constant solution existed, and this run didn't find it.
- **Language:** not applicable. We check by what the model writes: with no next-token loss it writes nothing.

The effective rank doesn't help: the collapsed twins' ranks (23.5 and 14.3) are higher than the trained encoders' (4.3 and 10.8), because the rank ignores how small the variation is.
The feature spread is the check that shows the collapse; the probes show what can still be read at which scale.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

metrics = {
    "time series: slow frequency": "normalised probe error",
    "sound: pitch": "normalised probe error",
    "video: speed and direction": "normalised probe error",
    "photo: caption retrieval": "1 - top-1 retrieval",
    "language: regex written": "1 - exact match",
}
native = [
    "TS-JEPA: EMA 0.998 | L1 | random patches, 70% hidden",
    "A-JEPA: EMA 0.996 | L2 | blocks, 62% hidden | teacher sees all",
    "MC-JEPA: no teacher | flow + VICReg | no mask",
    "VL-JEPA: text side from a frozen encoder | InfoNCE | whole caption",
    "LLM-JEPA: no teacher | 1 - cos + next-token | 1 predictor token",
]
utils.plot_signature(signature, dict(zip(signature, native)), metrics)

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
<details><summary>Help - how should I interpret this?</summary>

What to see in the figure (each panel has its own scale, so compare bars inside a panel):

1. **The trained encoder is far below the random encoder in the first four panels.** It reads frequency at 0.006 against 0.125 for random, pitch at 0.003 against 0.178, velocity at 0.005 against 0.729, and caption retrieval fails for 53% of photos against 99.8%.
   The line under each panel title says how many times its error is below the best control, or that a control does at least as well.
2. **The shuffled-pair twin is as bad as a random encoder, or worse, in three panels.** The time-series and sound twins read about as well as random networks, and the photo twin retrieves nothing.
   **The video twin is the exception**, for the reason in Part 3: the flow objective rewards measuring a displacement, whether or not the two frames show the same digit.
   So a shuffled-pair control isolates the *relation between views* only where the objective needs that relation.
3. **The collapsed twins don't tell one story.** Time series and sound: collapsed in spread, yet a probe that rescales the features still reads something from them; on the raw features it doesn't (table above). Photo: not collapsed.
   Video: as good as the trained encoder on velocity, because the flow loss doesn't need the terms that were removed.
4. **The language panel is the hardest to read, and we keep it.** The next-token-only model (215 matches of 300) is exactly as good as the model with the JEPA term at weight 1, and its shuffled-pair twin (213) is within noise of both.
   There is no detectable effect of the term (paired interval -0.033 to +0.033).
A figure that kept only the rows where the recipe wins would have told a better story.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What changed from one world to the next** was the objective (L1, L2, flow, InfoNCE, cosine), the teacher (an EMA copy, none, a frozen sentence encoder), the masks and the data.
**What stayed the same** was the question: can a prediction made in feature space, with no labels, be read by a simple probe?
In four of five worlds the answer is yes, by a margin of 0.12 to 0.72 in normalised error (and, in the video row, with a control that also learned: a reminder to ask what each control can and cannot rule out).
In the fifth the answer is "not that we can tell", and the family's recipe is a way of asking the question rather than an answer to it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Every instance is one call. Change the teacher (`"ema"`, `"frozen"` or `"shared"`), the distance (`"l1"`, `"l2"` or `"cos"`) or the momentum of the time-series instance, retrain it (about 15 seconds on a GPU) and read the same probes.
A frozen teacher here is a copy of the **untrained** encoder, which is a different thing from 3D-JEPA's pretrained frozen teacher: the Bonus asks what that difference means.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

try_it = train_masked_jepa(make_series_patches, ts_mask, 10, 16, teacher="frozen", loss="cos", momentum=0.998, steps=1500)
features = encode_tokens(try_it, probe_patches)
print(f"frequency error {probe_error(features, slow_frequency, PROBE_SPLIT):.3f}, phase error {probe_error(features, slow_phase, PROBE_SPLIT):.3f}, feature spread {features.std(0).mean():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
With a frozen teacher (a copy of the untrained encoder) and a cosine loss, the time-series instance reads frequency with error 0.012, twice the 0.006 of the default and far below the 0.125 of a random encoder.
A target that is a random function of the input is enough to learn from, as long as the encoder has to predict it from *other* patches.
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
You've built one core and five instances of it, probed each against its controls, and read the family's other members. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran: **Easy** is something you built, used on a case it was designed for; **Medium** is one setting beyond the range you ran; **Hard** is a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing; a ranking earns one point for each pair of runs you order correctly. There are 14 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson. Each is run with two seeds (0 and 1) and reports the mean, and all probe errors are normalised (0 reads the factor perfectly, 1 is no better than the average).
Your runs: the time-series instance's frequency error was 0.006 (three visible patches); the sound instance's pitch error was 0.003 and a random encoder's 0.178; MC-JEPA's content branch read the digit with error 0.687;
VL-JEPA's top-1 retrieval on 500 held-out photos was 0.466 after training on 1,500 photos; GPT-2 fine-tuned with the JEPA term at weight 1 wrote 215 of 300 regular expressions exactly, and 215 without the term.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. One visible patch &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 you trained the time-series instance with three of the ten patches visible and probed the slow wave's frequency.

**This question changes.** The mask: **one** patch visible, nine hidden, everything else as before.

```diff
- ts_mask = lambda n, generator: random_patch_masks(n, 10, 3, generator)
+ ts_mask = lambda n, generator: random_patch_masks(n, 10, 1, generator)
```

**What is the frequency probe's normalised error of the trained encoder?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.02 | 0.02 to 0.07 | 0.07 to 0.15 | 0.15 to 0.30 | above 0.30 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Unequal starting heights &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 your `one_frame_guess` got every direction right on the first two-digit clips, from the last frame alone, where both digits had started at the same height.

**This question changes.** The digits no longer start level: A (on the left) starts at height y = 20 and B at y = 44, in both conditions. As before, in "A up, B down" A moves 4 pixels up and B 4 pixels down, and in "A down, B up" the reverse. Nothing wraps around.

```diff
- start_a, start_b = (18, 32), (46, 32)
+ start_a, start_b = (18, 20), (46, 44)
```

**What fraction of the 600 clips does `one_frame_guess` get right, shown only the last frame?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.25 | 0.25 to 0.40 | 0.40 to 0.60 | above 0.60 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Which branch knows the digit &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you read the digit's class out of MC-JEPA's content branch and the velocity out of its motion branch.

**This question changes.** The probe reads the **digit's class from three different features**: A is the content branch (as before), B is the motion branch's readout of the same clips, and C is the motion branch of a random encoder (initial weights).

```diff
- mc_readouts(model, probe_clips)[0]  # content branch, digit probe
+ mc_readouts(model, probe_clips)[1]  # B: the motion branch, digit probe
```

**Rank the digit probes' normalised errors of A, B and C, lowest to highest** (mean of two seeds for A and B), writing runs as e.g. `C < B = A`, with `=` for two within 0.05 of each other.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A quarter of the photos &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4 you trained VL-JEPA on 1,500 photos with five captions each and measured top-1 retrieval of a caption from its photo among 2,500 held-out captions.

**This question changes.** The training set: a quarter of the photos (375), everything else as before.

```diff
- train_vl_jepa(photos)
+ train_vl_jepa(photos, fraction=0.25)
```

**What is the photo-to-caption top-1 retrieval accuracy on the 500 held-out photos?** (Chance is 5 / 2,500 = 0.002: any one of the photo's five own captions among the 2,500.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.25 | 0.25 to 0.37 | 0.37 to 0.45 | above 0.45 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A louder JEPA term &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4 you fine-tuned GPT-2 with the LLM-JEPA term at weight 1 and counted exact matches out of 300.

**This question changes.** The weight of the JEPA term: 100 instead of 1.

```diff
- train_llm_jepa(jepa_weight=1.0)
+ train_llm_jepa(jepa_weight=100.0)
```

**How many exact matches out of 300?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 150 | 150 to 175 | 175 to 195 | 195 to 210 | above 210 |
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
    "Q2": "",
    "Q3": "",  # e.g. "C < B = A", from lowest to highest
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
The key is in the next cell, with your score. If you haven't answered yet, answer first.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

quiz = Quiz({
    "Q1": Interval("b", points=2),
    "Q2": Interval("d", points=3),
    "Q3": Ranking("A < B < C"),
    "Q4": Interval("c", points=3),
    "Q5": Interval("a", points=3),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: one visible patch</summary>

With one visible patch the frequency error is **0.039** (seeds 0.039 and 0.040), against 0.006 with three.

**Answer: b.**

**The mental model.** One visible patch is a tenth of the series, so it holds between a fifth of a cycle and one whole cycle of the slow wave (2 to 10 cycles across the series): a piece of the wave, not several repetitions of it.
What changes is only the *training* task, one patch to predict nine from; at test time the encoder reads all ten patches, so it still sees the whole wave.
It is read with about six times the error of three patches, not lost: the task got harder, not impossible.
The shuffled-pair twin, which had no usable targets at all, was at 0.118, so 0.039 is still much better than learning nothing.

If you chose a, you expected the extra patches to add nothing. If you chose c, d or e, you expected one patch to cost most of what the model had learned.
</details>

<details>
<summary>Reveal - Q2: unequal starting heights</summary>

The one-frame guess from the last frame is right on **@@Q2@@** of the clips, against 1.000 when the two digits start level.

**Answer: d.**

**The mental model.** The guess only asks which digit is higher. A starts 24 pixels above B and moves 4, so A ends above B in *every* clip, whichever way it moved: the guess is always "A up", and it is right for exactly the half of the clips where that is true.
The shortcut was never "seeing where a digit went". It used the fact that the starting positions were known and equal, so that the end position *was* the motion. Remove that knowledge and it is worth nothing, which is what the random heights and the backwards playing did.

If you chose e, you expected the cheat to survive any fixed starting heights. If you chose a or b, you expected it to be confidently wrong on most clips, but half of the clips really are "A up".
</details>

<details>
<summary>Reveal - Q3: which branch knows the digit</summary>

The digit probes' errors: A (content branch) **0.706** (seeds 0.680 and 0.731), B (motion branch) **0.809** (seeds 0.804 and 0.815), C (the random encoder's motion branch) **0.953**.

**Answer: A < B < C.**

**The mental model.** The two branches share one encoder, and what they read out differs. The content reading averages the encoder's own map; the motion reading averages the flow head's hidden map, which was trained to say where ink went, not which digit it is, but is computed from the frames and so still carries some of the shape.
That is why B is better than the random network and worse than A. What A does **not** show is that the content objective taught the digit: in Part 3 the twins with the wrong second view or no variance terms read it as well as MC-JEPA did.
"The motion branch knows nothing about the digit" is wrong; so is "it knows as much as the content branch".

If you tied A and B, you expected the two branches to share the digit. If you put C below B, you expected a random network to beat trained features.
</details>

<details>
<summary>Reveal - Q4: a quarter of the photos</summary>

With 375 training photos the top-1 retrieval is **0.308** (seeds 0.310 and 0.306), against 0.466 with 1,500.

**Answer: c.**

**The mental model.** Four times fewer photos costs a third of the retrieval, not three quarters: one reading is that the frozen CLIP and MiniLM features already carry most of what is needed and 375 photos are enough to align the two spaces roughly.
Retrieval among 2,500 captions is far above the chance of 0.002 even then.
The CLIP zero-shot control (0.762), trained on 400 million pairs, shows how much more there is to get from more data.

If you chose a or b, you expected the model to fail without data. If you chose d or e, you expected the quarter to cost little.
</details>

<details>
<summary>Reveal - Q5: a louder JEPA term</summary>

With the JEPA term at weight 100, GPT-2 writes **98** of the 300 regular expressions exactly (seeds 116 and 81), against 215 with weight 1 and 215 without the term: the paired error difference from next-token loss alone is +0.330 (95% interval +0.273 to +0.387) and +0.447 (+0.387 to +0.507).

**Answer: a.**

**The mental model.** At weight 1 the term was a bystander (no detectable effect on exact matches). At weight 100 the weighted term is large next to the next-token loss, and generation suffers badly (we did not measure the two gradients, so we don't say by how much one outweighs the other).
The matched control, the same weight with each description paired to another's regular expression, writes 117 and 93, so **most of the damage appears whichever regular expression the term points at**.
Pairing may still matter a little: the error of matched pairs minus shuffled pairs is +0.003 (95% interval -0.020 to +0.027) in one seed and +0.040 (+0.010 to +0.073, the matched pairs writing fewer) in the other.
What the right pairs do buy is some retrieval of a regular expression from its description's embedding: 0.057 and 0.033, against 0.033 and 0.010 for the twin (chance about 0.003). The numbers are small, and the two seeds differ a lot, so don't read more into them.
The paper tunes its weight; at this scale and with this task a louder term is a trade, not a gain.

If you chose b, c, d or e, you expected the louder term to leave most of the task intact.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q4 is the cheapest: it trains one small encoder on cached features in about 15 seconds.

```python
encoder, text_layer = train_vl_jepa(photos, fraction=0.25)
print(evaluate_retrieval(photos, encoder, text_layer))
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
ts_mask_one = lambda n, generator: random_patch_masks(n, 10, 1, generator)
# Q1: one visible patch, two seeds.
q1_seeds = []
for seed in [0, 1]:
    core = train_masked_jepa(make_series_patches, ts_mask_one, 10, 16, teacher="ema", loss="l1", momentum=0.998, seed=seed)
    q1_seeds.append(probe_error(encode_tokens(core, probe_patches), slow_frequency, PROBE_SPLIT))
q1_value = float(np.mean(q1_seeds))
print(f"Q1: frequency error with one visible patch: {q1_value:.3f} (seeds {q1_seeds[0]:.3f} and {q1_seeds[1]:.3f}); with three: {signature['time series: slow frequency']['trained']:.3f}")
# Q2: the one-frame guess when the digits start at different heights (no training: two sets of 600 digits).
q2_seeds = []
low, high = t.tensor([18.0, 20.0], device=device).expand(n_pairs, 2), t.tensor([46.0, 44.0], device=device).expand(n_pairs, 2)
for a_digits, b_digits in [(digits_a, digits_b), (digit_sets[2], digit_sets[1])]:
    unlevel = {"A up, B down": two_digit_clip(a_digits, b_digits, low, high, up, down), "A down, B up": two_digit_clip(a_digits, b_digits, low, high, down, up)}
    q2_seeds.append(one_frame_score(unlevel, 1))
q2_value = float(np.mean(q2_seeds))
print(f"Q2: one-frame guess from the last frame with unequal starting heights: {q2_value:.3f} (two sets of digits: {q2_seeds[0]:.3f} and {q2_seeds[1]:.3f}); with level starts {one_frame_score(naive_clips, 1):.3f}")
# Q3: the digit probe on three features.
q3_a, q3_b, q3_velocity = [], [], []
for seed in [0, 1]:
    model = train_mc_jepa(train_digits, seed=seed)
    content, motion = mc_readouts(model, probe_clips)
    q3_a.append(probe_error(content, digit_onehot, PROBE_SPLIT))
    q3_b.append(probe_error(motion, digit_onehot, PROBE_SPLIT))
    q3_velocity.append(probe_error(motion, velocity_np, PROBE_SPLIT))
q3_c = probe_error(mc_features["random encoder"][1], digit_onehot, PROBE_SPLIT)  # the random encoder's motion branch
q3_values = {"A": float(np.mean(q3_a)), "B": float(np.mean(q3_b)), "C": q3_c}
print(f"Q3: digit error: A content branch {q3_values['A']:.3f} (seeds {q3_a[0]:.3f} and {q3_a[1]:.3f}), "
      f"B motion branch {q3_values['B']:.3f} (seeds {q3_b[0]:.3f} and {q3_b[1]:.3f}), C random encoder's motion branch {q3_values['C']:.3f}")
print(f"    velocity error of the same two models' motion branches: {q3_velocity[0]:.3f} and {q3_velocity[1]:.3f} (seed 0 of the lesson run above: {mc_rows[0]['motion branch: velocity error']:.3f})")
# Q4: a quarter of the photos, two seeds.
q4_seeds = [evaluate_retrieval(photos, *train_vl_jepa(photos, fraction=0.25, seed=seed)) for seed in [0, 1]]
q4_value = float(np.mean(q4_seeds))
print(f"Q4: top-1 retrieval with a quarter of the photos: {q4_value:.3f} (seeds {q4_seeds[0]:.3f} and {q4_seeds[1]:.3f}); with all: {vl_rows[0]['photo-to-caption top-1']:.3f}")
# Q5: the JEPA term at weight 100, two seeds, each with a matched shuffled-pair twin.
q5_seeds, q5_retrieval, q5_shuffled, q5_difference, q5_hits, q5_shuffled_retrieval = [], [], [], [], [], []
for seed in [0, 1]:
    model, tokenizer = train_llm_jepa(jepa_weight=100.0, seed=seed)
    result = evaluate_llm(model, tokenizer)
    q5_seeds.append(result["exact match"] * 300)
    q5_retrieval.append(result["regex retrieval"])
    q5_hits.append(result["hits"])
    del model
    model, tokenizer = train_llm_jepa(jepa_weight=100.0, seed=seed, shuffled_pairs=True)  # the matched control: the same weight, the wrong regex in the term
    control = evaluate_llm(model, tokenizer)
    q5_shuffled.append(control["exact match"] * 300)
    q5_shuffled_retrieval.append(control["regex retrieval"])
    q5_difference.append(paired_difference(1.0 - result["hits"], 1.0 - control["hits"]))
    del model
q5_value = float(np.mean(q5_seeds))
print(
    f"Q5: exact matches (of 300) with the JEPA term at weight 100: {q5_value:.0f} (seeds {q5_seeds[0]:.0f} and {q5_seeds[1]:.0f}), "
    f"retrieval {q5_retrieval[0]:.3f} and {q5_retrieval[1]:.3f} (shuffled twin {q5_shuffled_retrieval[0]:.3f} and {q5_shuffled_retrieval[1]:.3f}); "
    f"at weight 1: {llm_rows[1]['exact match (of 300)']}, without the term: {llm_rows[0]['exact match (of 300)']}"
)
print(f"    matched shuffled-pair twin at weight 100: {q5_shuffled[0]:.0f} and {q5_shuffled[1]:.0f}; error difference (weight 100 minus its shuffled twin, paired over the 300 descriptions): "
      + " and ".join(f"{d:+.3f} ({lo:+.3f} to {hi:+.3f})" for d, lo, hi in q5_difference))
q5_baseline = [paired_difference(1.0 - hits, 1.0 - llm_runs["next-token only (no JEPA term)"]["hits"]) for hits in q5_hits]
print("    weight 100 minus next-token only (error on exact matches, paired): " + " and ".join(f"{d:+.3f} ({lo:+.3f} to {hi:+.3f})" for d, lo, hi in q5_baseline))
print(f"key runs took {time.perf_counter() - started:.0f} s")
if t.cuda.is_available():
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
utils.plot_quiz_runs(q1_seeds, q2_seeds, q3_values, q4_seeds, q5_seeds, signature, vl_rows[0]["photo-to-caption top-1"], [llm_rows[0]["exact match (of 300)"], llm_rows[1]["exact match (of 300)"]], q5_shuffled)
# The written key must match what these runs produced.
EDGES = {"Q1": [0.02, 0.07, 0.15, 0.3], "Q2": [0.1, 0.25, 0.4, 0.6], "Q4": [0.1, 0.25, 0.37, 0.45], "Q5": [150, 175, 195, 210]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
q3_key = Ranking.from_values(q3_values, eps=0.05).key_text
assert q3_key == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {q3_key}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1300">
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

Five small instances: two built on your `JEPACore` (time series and sound), and three with their own code (video, photo and caption, language). Each shows that its recipe learns something readable in its world, or that we could not detect it. They don't show:

- **That these are the published models.** Our encoders have well under a million trained parameters (VL-JEPA's and LLM-JEPA's learned parts are bigger, with a frozen CLIP and a pretrained GPT-2 under them) and none of them saw more than a few thousand examples.
  A probe error of 0.01 on a two-sine world says that the mechanism works, not how well TS-JEPA does on real series.
- **That the papers' own recipes were followed beyond the three switches.** We reproduced the **teacher update, the distance and the mask** of each source as the Part 1 table lists them.
  We didn't reproduce their architectures, their data, their schedules or their benchmarks, and we didn't train any of them for long enough to compare numbers with the papers.
- **That a probe means "used".** A linear probe finds what a linear map can read.
  The collapsed twin shows that a probe's answer can depend on the scale of the features, and the random encoder shows that it can be low because the *architecture* already carries the factor.
  Neither says what a downstream model would do with the representation.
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

- **Three different papers have nearly the same name.** TS-JEPA ([2509.25449](https://arxiv.org/abs/2509.25449)) is the time-series model we built an instance of.
  **T-JEPA** is about satellite image time series and **TC-JEPA** is a text-conditional I-JEPA for images: neither is a time-series model, and neither is TS-JEPA.
- **A-JEPA and Audio-JEPA are different papers.** A-JEPA (Fei et al., [2311.15830](https://arxiv.org/abs/2311.15830)) uses block masks that move from I-JEPA's random blocks to time-frequency ones. Audio-JEPA (Tuncay et al.) masks patches at random.
  In both, the teacher reads the whole spectrogram, which is the contract Part 2's `masked_step` writes.
- **SparseJEPA is only partly specified.** Its group-norm penalty is defined. The distribution behind its KL term, and how its teacher is updated, are not defined in the paper.

And the one summary the table gives for free, grouped by what the teacher is. **EMA**: TS-, T-, A-, Audio-, MJEPA, BiJEPA and TC-JEPA. **Frozen**: 3D- and US-JEPA. **A jointly trained target**: VL-JEPA. **None**: MC-JEPA and LLM-JEPA. **Unspecified**: SparseJEPA.

## Questions to try

1. **Build 3D-JEPA's setup.** Generate point clouds of three shapes (a sphere, a cube, a torus; a few hundred points each), cut each into patches of nearby points,
   and train a masked-prediction JEPA with `JEPACore(..., teacher="frozen", loss="cos", teacher_encoder=...)`, where the frozen teacher is a **pretrained patch autoencoder** you train first and freeze (3D-JEPA's teacher produces discrete tokens; a continuous bottleneck will do).
   Reuse `masked_step`, with three target blocks and the context's overlap removed. Read the shape class out with the lesson's probe against a random encoder.
   Predict first: does a frozen teacher that was never trained to be easy to predict still give a readable student?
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
