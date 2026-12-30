# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One predictive core, several choices", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "A series nobody labelled", "icon": "2-circle-fill", "subtitle": "(30%)"},
    {"title": "Motion and content", "icon": "3-circle-fill", "subtitle": "(35%)"},
    {"title": "The same questions for both", "icon": "4-circle-fill", "subtitle": "(10%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(optional)"},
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
**Nobody told this network that a frequency exists.** It was given series like the one below, 160 numbers each, and nothing else: no labels, no factors.

<img src="media/series_examples.png" width="900">

It learned by hiding most of a series and **predicting, in a space of its own learned features**, the hidden pieces from the visible ones. That is the recipe of a JEPA (joint-embedding predictive architecture). Afterwards, each held-out series is one dot, placed by the features the network gave it. Beside it, as a control, the same network before any training:

<img src="media/riddle.png" width="760">

The trained network's dots fall on a curve, and the colour runs along it. The colour is one of the numbers we used to generate each series, which neither network ever saw. **Which number, and why that one?**

1. the frequency of the **slow** wave;
2. the frequency of the **fast** wave;
3. **neither**: a phase, how loud a wave is, or the noise.

Then the same question for video, where the network learns by **warping one frame onto the next** and is never asked to predict a feature (our version of MC-JEPA, which the paper counts as a JEPA; the paper warps feature maps). Can a network trained only on single digits see two digits that move in opposite directions, so that the picture as a whole doesn't move at all?

We use data we generate and small models we train ourselves, because then we know what is in the data and can change it. Every instance comes with controls that can fail: a twin trained on mismatched pairs, a twin that is free to collapse, a random network, and a reading that uses **no network at all**.

In this section you will:

- write the pieces of a JEPA (a masked step, a core with switches) on top of [14.1]'s EMA update and collapse check;
- train a time-series instance (TS-JEPA), draw what it learned, and change the data, what the teacher sees, how much is hidden and whether anything stops collapse;
- train an MC-JEPA that splits motion from content, test it with interventions, and try to pass each of your own tests without a network;
- compare both instances with their controls, with a paired uncertainty;
- in the Bonus: run the core on sound, find out what a JEPA adds on top of frozen image features, try an embedding term on a language model, and read nine more family members as cards.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [14.1] I-JEPA from Scratch and [14.2] V-JEPA and Video World Models.

See also [12.1] CLIP and SigLIP from Scratch, which builds the two-way contrastive loss that the Bonus's photo model uses (given there; you do not need it).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One predictive core, several choices

You'll assemble [14.1]'s EMA update into one core whose teacher and loss are switches. Then you'll see which switch each paper flips.

> ##### Learning Objectives
>
> - Implement a loss on latents with three distances (L1, L2, 1 - cosine), and a teacher that is an EMA copy, a frozen network or the student itself
> - Test the choices that matter: a frozen teacher never changes, EMA with momentum 1 does nothing, a shared teacher receives gradient
> - Compare the choices that three papers made, in one table

### 2️⃣ A series nobody labelled

You'll train the core on a generated two-wave time series (TS-JEPA), draw the map of what it learned, and then change one thing at a time: the data, what the teacher reads, how much is hidden, whether anything stops collapse.

> ##### Learning Objectives
>
> - Implement random patch masks and a series with known frequencies, each with an independent test
> - Implement the masked-prediction step, with each of three teacher contracts (the teacher reads everything, only the hidden patches, or only the visible ones)
> - Draw a representation with its two main directions of variance, and say what the picture leaves out
> - Read a frequency with a probe, against a shuffled-pair, a collapsed and a random control and a reading with no network

### 3️⃣ Motion and content

You'll build MC-JEPA's two objectives on moving digits: a flow branch that warps one frame onto the next, and a content branch trained with VICReg. Then you'll intervene on the clips, put two and three digits with different motions in one picture, and try to pass each test without a network.

> ##### Learning Objectives
>
> - Implement the flow warp and test it against hand-worked examples, and read a given VICReg loss
> - Train a shared encoder with both objectives, and read content and velocity out of it
> - Intervene before claiming that a branch "knows" anything: ablate the motion, read the content from a displaced frame, and move two digits in opposite directions

### 4️⃣ The same questions for both

You'll ask each world one question with the same data split and the same kind of controls, and put both worlds in one figure beside their twins and the reading with no network.

> ##### Learning Objectives
>
> - Say what training added on top of the best reading that needs no network
> - Check whether each twin that was free to collapse did, with a feature spread and an effective rank
> - Put a paired uncertainty on a comparison

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. Each changes one choice in a run you made, and you predict the result before you see it.

> ##### Learning Objectives
>
> - Predict what happens to a representation when a paper's choice is swapped for another
> - Name the result from this lesson your prediction rests on
> - Find where your picture of teachers, losses or contracts breaks

### ☆ Bonus

The same core on sound, as log-mel spectrograms (A-JEPA); a photo and caption model set against one linear map, an embedding term on a language model, what this lesson doesn't show, reading cards for nine more JEPAs (with the objective and the teacher update of each), a 3D-JEPA exercise, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The exercise tests run on a CPU in seconds. The lesson's own runs need a CUDA GPU: the small instances train for between 15 seconds and a few minutes each.
A full run took between 25 and 35 minutes on an NVIDIA RTX 5090 Laptop GPU and used under 3 GB of GPU memory, so a GPU with 4 GB should do.
The run downloads the MNIST digits (about 12 MB). The Bonus's photo part downloads 2,000 photos from COCO (about 330 MB), CLIP ViT-B/32 (about 0.6 GB) and the MiniLM sentence encoder (about 90 MB); its language part downloads GPT-2 (about 0.5 GB) only if you call it. Treat the difficulty ratings and time estimates as relative.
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

where $\operatorname{sg}$ means "no gradient flows through this" (most members stop it there; some, such as VL-JEPA's text encoder and LLM-JEPA in the Bonus's papers, are trained on both sides). [14.1] built this with I-JEPA and showed what happens when you remove the teacher's slow update and the stop-gradient: the loss goes to zero and the representation collapses to a constant.

What differs from paper to paper is exactly three things, and this lesson makes each of them a **switch** in one piece of code, `JEPACore`, which the time-series instance (and the Bonus's sound instance) uses directly:

- **the teacher**: an **EMA** of the encoder (I-JEPA, V-JEPA, TS-JEPA, A-JEPA), a **frozen** network that never changes (3D-JEPA, US-JEPA, the text side of the Bonus's photo model), or the student itself (nothing keeps it from collapsing, so it's our control);
- **the distance** $d$: squared L2 (I-JEPA, A-JEPA), L1 (V-JEPA, TS-JEPA), 1 - cosine (3D-JEPA, LLM-JEPA), or InfoNCE (VL-JEPA, in the Bonus);
- **the mask**: which part the encoder sees and which part it must predict.

The next exercise is the core with its switches; the EMA update and the collapse check it needs are [14.1]'s. The motion model uses the same ideas, a target that is not trained to be easy, a distance and a collapse check, in code of their own.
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

- `__init__`: build the teacher for each setting and keep it as `self.teacher`. An EMA or frozen teacher gets `requires_grad_(False)` on every parameter. An unknown teacher name is a `ValueError`;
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

Which of the three teachers is a separate set of weights, and which is the very same module? A frozen teacher that nobody handed you must still not freeze the student.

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
| **TS-JEPA** (time series) | masked 16-sample patches of a series, from the visible patches | EMA, momentum 0.998; in the paper it reads **only the hidden patches** (ours reads the whole series, an adaptation) | L1 | uniformly random patches, 70% hidden |
| **A-JEPA** (audio) | masked patches of a log-mel spectrogram, from the visible ones | EMA (momentum 0.996 is our choice), and it sees the **whole** spectrogram | L2 | our blocks, 62% hidden (our choice) |
| **MC-JEPA** (video) | the paper warps one frame's **feature maps** onto the next's, at every level of a pyramid; ours warps the pixels, at one level. A VICReg content branch shares the encoder | none | feature, image, smoothness, cycle and variance-covariance terms, added to VICReg (ours: photometric, smoothness, VICReg) | none |

MC-JEPA is the odd one out: it has no EMA teacher and no mask, and it guards against collapse with VICReg's variance and covariance terms. Its flow objective in the paper regresses warped features onto features
at every level of the encoder's pyramid; our version keeps only the warping of the frames themselves, so it is an adaptation that predicts nothing in latent space.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ A series nobody labelled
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

The series lasts one unit of time and has 160 samples. At what time is sample `k`? Build that one row of times, on the factors' device, and let broadcasting give you one row per series.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_series(n: int, generator: t.Generator, noise: float = 0.1, **amplitudes) -> tuple[t.Tensor, dict[str, t.Tensor]]:
    """`n` noisy series as (n, 10, 16) patches, and the factors that made them. `amplitudes` changes the ranges of the two waves."""
    factors = utils.sample_series_factors(n, generator, device, **amplitudes)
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

Suppose each patch of each series drew one random number. How could the order of those numbers pick a random subset, without picking a patch twice? Then check where your random numbers live: the training loop hands you a generator on the GPU.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the loss that makes it a JEPA. For a batch of patches, the **student** sees only the visible patches. The **teacher** supplies the targets: the latents of the hidden patches. And here is the first place two papers disagree.
In A-JEPA, as in I-JEPA, **the teacher reads the whole input** and we then *select* the hidden positions of its output, so the latent of a hidden patch is computed with the help of everything else.
In TS-JEPA's paper the teacher is given **only the hidden patches**. Our time-series instance uses the whole-input contract by default, which is an adaptation; `teacher_sees="hidden"` is the paper's.

Following I-JEPA's code, we layer-normalise the target latents (no learned scale) before the loss, so that the loss compares the shape of a latent and not its overall scale.

There is a third contract, `teacher_sees="visible"`: the teacher is given the same masked input as the student (hidden patches set to zero). Neither paper does that.
Once the model is trained you will swap the three and see what each costs.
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

Compute the JEPA loss for one batch of patches `(batch, n_patches, patch_dim)` with `visible` and `hidden` index tensors. The core gives you three pieces:

- `core.encoder(patches, positions)` encodes patches and is told where in the series they came from;
- `core.predictor(context, context_positions, wanted_positions)` turns encoded context into guesses for the wanted positions;
- `core.target(patches, positions=None)` is the teacher; without positions it takes a whole series.

The student may use the visible patches only. `teacher_sees` says what the teacher reads for the target:

1. `"all"`: the whole series, of which you keep the hidden positions of the output;
2. `"visible"`: the whole series with the hidden patches multiplied by zero, and again you keep the hidden positions;
3. `"hidden"` (the paper's choice): the hidden patches only, so there is nothing to select.

In all three cases, layer-normalise the target over the last dimension;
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

Which of the three contracts changes what the teacher is *given*, and which changes what you *select* from its output? For visible-only you need zeros exactly where `visible` doesn't point; `scatter_` writes values at indices.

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
for name, features in ts_features.items():
    print(f"{name:<20} slow frequency error {probe_error(features, slow_frequency, PROBE_SPLIT):.3f}")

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
`features` is a **NumPy** array `(n, d)`, and so are both results. Return the coordinates `(n, 2)`, largest variance first, and the **share** of the total variance each of the two directions holds.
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
**Make a prediction first:** you have seen the shape at the top of the lesson. Now you will see those dots coloured by each series' slow frequency, then by its fast frequency, then the untrained network's map.
Which colouring will look ordered?
A fourth panel uses no network at all: the two directions in which the series' Fourier magnitudes vary most. How different from the trained encoder's map will it be?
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
fourier_map = mapped(np.abs(np.fft.rfft(probe_patches.flatten(1).cpu().numpy())))  # no network: 81 Fourier magnitudes per series
utils.plot_latent_map(probe_patches.flatten(1).cpu().numpy(), slow_frequency[:, 0], fast_frequency[:, 0], seed_maps[0], untrained_map, fourier_map)
for seed, m in seed_maps.items():
    print(f"seed {seed}: slow frequency error {m['slow']:.3f}, fast {m['fast']:.3f}")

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
**The map shows two directions of 64. What does the arc tell you about what the encoder kept, and what can it not tell you?**

<details><summary>Answer</summary>

The trained encoder lays the 3,500 series along **one arc**, and the position along it is the **slow** wave's frequency: dark at one end, yellow at the other, with no gaps and no folding back. Two of its 64 directions hold 79% of all its variation.
Coloured by the **fast** frequency, the same arc shows no order. A map shows only two directions of 64, so the probe, which may use all of them, is the better test: it reads the fast frequency with error **0.38** for seed 0, **0.29** and **0.25** for seeds 1 and 2,
against 0.38 for the untrained network (1 would be nothing at all). The arc and its order appear in all three seeds; which end is which, and which way it bends, do not matter.

**Now look at the right-hand panel.** Plain PCA of the Fourier magnitudes, with no network and no training, draws much the same arc. Someone who knows these are waves gets this picture for free.
What training did is find it without being told that waves or frequencies exist.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_riddle(seed_maps[0]["coords"], untrained_map["coords"], slow_frequency[:, 0])  # the picture that opens the lesson

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/riddle.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the numbers, with the probe, for the trained encoder and its three controls.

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
fast_peak = utils.fft_peak_frequency(series, low=12, high=24)
print(f"no network, the Fourier peak between 12 and 24 cycles (1 number): fast frequency error {probe_error(fast_peak, fast_frequency, PROBE_SPLIT):.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**One number read from the Fourier transform does as well as the trained encoder. So what did training do here?**

<details><summary>Answer</summary>

The trained encoder reads the slow wave's frequency with a normalised error of **0.007**.
The **shuffled-pair twin**, whose targets come from another series, reads **0.117**: about as badly as the **random encoder**'s **0.125**, so a teacher whose targets say nothing about the context teaches the encoder nothing.
The **collapsed twin** reads **0.304**, worse than a random network but far from 1. Its features are almost constant (a spread of 0.000, against 0.441 for the trained encoder) and yet not exactly constant, and the probe **standardises** each feature before it fits, which blows a tiny variation up to unit size. Section 4 repeats the read-out without standardising.

**What did training add?** Look at the last line: **one number**, the position of the Fourier peak, reads the frequency with error **0.005**, a little better than the trained encoder. The series is two waves and noise, and a person who knows that reaches for a Fourier transform.
The encoder was not told. What it did was *find* the quantity worth keeping, from the prediction task alone; it did not reach an accuracy that was otherwise out of reach.

**It keeps the slow wave and drops an equally readable fast one.** One Fourier peak between 12 and 24 cycles reads the fast frequency with error **0.002**, as easily as the slow one, so the information is plainly in the series. The trained encoder reads it with 0.379 and the random one with 0.378.
The phase is read poorly too (0.441 for the trained encoder, 0.570 for the random one). Why the slow wave and not the fast one? The next experiment asks.

**The collapsed twin is a warning about probes.** A feature spread of 0.000 says the features are all but constant, yet it reads 0.304 and not 1, and its effective rank (23.5) is *higher* than the trained encoder's (4.4). The probe standardises each feature, which blows a tiny variation up to unit size, and the rank ignores how small the variation is. Check the spread.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Turn the picture around

In our series the slow wave's amplitude is drawn between 0.7 and 1.3 and the fast wave's between 0.3 and 0.8. Exchange those two ranges and change nothing else: generate new series and train the same TS-JEPA on them.

**Make a prediction first:** which frequency will order the map now? The slow one as before, the fast one, both, or neither? Say what about a wave you think decides it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `crossed_errors`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

If you train on the swapped series and test on the swapped series, two things have changed at once, and a different result could come from either. Separate them: read **every** group of encoders on **every** test set, including a group that never trained.

- `encoders` maps a group's name to a list of encoders (several seeds of one recipe);
- `test_sets` maps a test set's name to `(patches, factors)`, where `factors["freq1"]` is the slow and `factors["freq2"]` the fast wave's frequency;
- `error_of(encoder, patches, frequency)` runs your probe and returns one number.

Return `{group: {f"{test set}: {wave} error": mean over the group's encoders}}`, with `wave` equal to `"slow"` or `"fast"`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def crossed_errors(encoders: dict, test_sets: dict, error_of) -> dict:
    """Each group of encoders on each test set, for the slow and the fast frequency, averaged over the group's encoders."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return {
        group: {
            f"{name}: {wave} error": float(np.mean([error_of(encoder, patches, factors[key]) for encoder in members]))
            for name, (patches, factors) in test_sets.items()
            for wave, key in [("slow", "freq1"), ("fast", "freq2")]
        }
        for group, members in encoders.items()
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_crossed_errors(crossed_errors)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Three loops: groups, test sets, waves. Only the innermost thing is averaged. Which of the three decides what the encoder learned from, and which what it is asked to read?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

swapped = {"amp_slow": (0.3, 0.8), "amp_fast": (0.7, 1.3)}  # the two ranges change places
make_swapped = lambda n, generator: make_series(n, generator, **swapped)[0]
swapped_patches, swapped_factors = make_series(3500, t.Generator(device).manual_seed(1000), **swapped)
swapped_cores = [train_masked_jepa(make_swapped, ts_mask, 10, 16, teacher="ema", loss="l1", momentum=0.998, seed=seed, show_progress=False) for seed in [0, 1]]
swapped_features = [encode_tokens(core, swapped_patches) for core in swapped_cores]
crossed = {"trained on the original series": [ts_seeds[0], ts_seeds[1]], "trained on the swapped series": swapped_cores, "never trained": [ts_models["random encoder"]]}
test_series = {"original test series": (probe_patches, probe_factors), "swapped test series": (swapped_patches, swapped_factors)}


def error_of(core, patches, frequency):
    return probe_error(encode_tokens(core, patches), frequency.cpu().numpy()[:, None], PROBE_SPLIT)


display(pd.DataFrame(crossed_errors(crossed, test_series, error_of)).round(3))
utils.plot_swapped_map(latent_map(swapped_features[0]), swapped_factors["freq1"].cpu().numpy(), swapped_factors["freq2"].cpu().numpy())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/swapped_map.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Which did the encoder prefer in our series: the slow wave, or something else about it?**

<details><summary>Answer</summary>

**The picture flips.** The colour order now follows the **fast** frequency, the louder of the two waves in the new series.

But two things changed at once, the series the encoder was trained on **and** the series it is tested on, and a random network also reads the louder wave better. So compare along a row of the table, where only the training differs.
On the **swapped** test series, the encoder trained on the original series reads the slow frequency with error **0.04**; the one trained on the swapped series reads the same series with **0.59**, about where an untrained network is (0.56).
On the **original** test series the roles reverse for the fast wave: **0.34** after training on the original series (untrained: 0.38), **0.06** after training on the swapped ones.
Each encoder keeps reading the wave that was loud in its training, also on series where that wave is the quiet one. That is a learned preference, not only something about the test series.
Slowness was never the point: what is preferred is set by the amplitudes in the training series, on top of what the network's architecture already favours.
The quieter wave is not erased: an untrained network can still be beaten on it, or lose to it, but not by much compared with what training gives the louder one. Both waves here could be predicted from the visible patches.
Before you trust a learned representation to hold what you care about, ask what else in the data is bigger.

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
**The visible-only teacher did not collapse, so why does it teach so little?**

<details><summary>Answer</summary>

**What the teacher reads.** Everything (0.007 and 0.006) and only the hidden patches, the paper's choice (0.007 and 0.008), give the same read-out: in this world the adaptation costs nothing. **Only the visible patches** (0.174 and 0.116) is as bad as not training, or worse,
although the features are far from collapsed (spread 0.587). The teacher never saw the hidden patches, so its targets for them say little about what is there, and predicting them asks nothing of the student.

**How much is hidden.** With 7 patches of 10 hidden the error is 0.007; with 5 hidden 0.016 and 0.015; with 3 hidden 0.022 and 0.018. Hiding *less* makes the task easier, and the encoder learns less: a hidden patch next to visible ones can be filled in from its neighbours without working out the whole wave.

**Collapse.** With the shared teacher of the table above, the spread is 0.000. Of the three choices, stopping collapse and letting the teacher see what it is asked about matter most here.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What Part 2 showed

Trained only to predict hidden patches, the encoder laid the series out by one of its two waves, the one that was louder in training, and read the other far worse (0.25 to 0.38 over three seeds, against 0.38 untrained). A teacher that reads other series, or only what the student already sees, teaches little or nothing; when the encoder is its own teacher, the features shrink to almost nothing.
A Fourier transform does the same job without training, so the point is not the accuracy but that nobody told the network what to look for. Next: what if the thing to find is motion, which no single frame contains?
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
Be clear about what this breaks: nothing in this world predicts in latent space, and it does not use your `JEPACore`. The recipe you have used so far does not describe it; what it shares with the time series is the question, and the name its paper gave it.

Our clips are two frames of one MNIST digit, enlarged to 28 by 28 pixels' worth of a 64 by 64 canvas, moving at a constant velocity between $-5$ and $+5$ pixels per frame in each direction, sub-pixel positions included. This is Moving MNIST, a common toy set for video models, with the digit's label kept.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A clip is a digit, a start position and a velocity. The next function, given, returns its two frames stacked on dimension 1, shape `(n, 2, 1, 64, 64)`: the digit at `start`, then the **same** digit at `start + velocity`.

Because content and motion are separate arguments, we can mix them: the digit from one clip and the velocity from another is one call away. We'll do that in a moment.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def motion_content_views(digits, start, velocity):
    """Two frames (n, 2, 1, 64, 64) of each digit: at `start`, then at `start + velocity`."""
    return t.stack([utils.render_digits(digits, start), utils.render_digits(digits, start + velocity)], dim=1)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
To remove the motion and keep the content, we replace every frame by a copy of frame 0 (given).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ablate_motion(frames):
    """Clips (n, frames, ...) in which every frame is a copy of the first."""
    return frames[:, :1].expand_as(frames).clone()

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
The loss is given: `25 * invariance + 25 * (variance(z1) + variance(z2)) + covariance(z1) + covariance(z2)`, as defined above, with the variance and the covariance divided by $n - 1$. It is not an exercise here. Its variance and covariance terms are there to stop collapse, and one of the twins below drops them so that you can see what they do in this world.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def vicreg_loss(z1, z2):
    """VICReg: invariance + variance + covariance, for two (n, d) batches of embeddings."""
    invariance = F.mse_loss(z1, z2)

    def variance(z):
        return F.relu(1 - (z.var(0) + 1e-4).sqrt()).mean()

    def covariance(z):
        z = z - z.mean(0)
        c = z.T @ z / (len(z) - 1)
        return (c.pow(2).sum() - c.diag().pow(2).sum()) / z.shape[1]

    return 25 * invariance + 25 * (variance(z1) + variance(z2)) + covariance(z1) + covariance(z2)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The model, and training it

One small convolutional encoder reads a frame and returns an `8 x 8` map of 64 features. The two branches hang off it:

- the **flow head** takes the maps of both frames (and their difference), runs a convolution and predicts a flow field at 1/8 resolution, which we upsample to the full canvas (and multiply by 8 to convert to pixels);
- the **content head** averages the map over space and passes it through a small MLP, the projector, whose output is what VICReg compares.

For the content branch, the two views are the digit rendered at the clip's start position with two different random **shifts and brightness changes**: the encoder must ignore where the digit is and how bright it is, and keep what it is.

The loss is `20 x` the photometric error of the warped frame plus a smoothness term on the flow, plus `0.3 x` the VICReg loss.
The paper also adds its two objectives, computing both at every step.
Ours is a smaller version of the method: the paper warps the encoder's feature maps at several resolutions (and adds cycle-consistency and feature variance-covariance terms), while we warp only the pixels, at one level.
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
utils.plot_one_flow({name: mc_models[name] for name in ["MC-JEPA (flow + VICReg)", "shuffled-pair twin", "random encoder"]}, probe_clips[PROBE_SPLIT[2]], probe_velocity[PROBE_SPLIT[2]])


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
# ! TAGS: [html]

r'''
<img src="media/one_flow.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**With one digit, a reading with no network gets the velocity. What does that say about this table as evidence of seeing motion?**

<details><summary>Answer</summary>

The motion branch reads the velocity with error **0.005**, against **0.729** for the random encoder and **0.012** for the shuffled-pair twin. That last number is low for a network trained on mismatched frames; the experiments below show what such a network does learn.
With no network, the shift of the picture's brightness centroid gives the velocity exactly. So with one digit on a black canvas, reading velocity is no evidence of tracking anything.

The content branch reads the digit with error **0.688**, against **0.929** for the random encoder. It is not thanks to the content objective: the shuffled-pair twin, whose second view shows a different digit, reads **0.658**, and the twin without VICReg's variance and covariance terms **0.662**.
A thumbnail of 8 x 8 pixels around the digit, with no network, reads it with **0.573**.

**Dropping VICReg's variance and covariance terms shrinks the encoder's features and costs the digit probe nothing.** Without them the content branch's feature spread goes from 0.056 to 0.016, but the digit is read as well (0.662 against 0.688) and the effective rank is higher (2.8 against 2.1).
These are the encoder's features, one step before the projector where those terms act: Part 4 checks both layers.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Does the flow branch train every time?** The warp's backward pass adds gradients with atomic operations, so two runs of the same seed can differ a little on a GPU, and a flow branch can occasionally fail to find the motion at all. In our run of four more seeds (2 to 5), read out the same way, the velocity error was 0.005, 0.011, 0.006 and 0.005. Set the flag to repeat it:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

RUN_MORE_SEEDS = False  # True trains four more models (about 5 minutes on a GPU)
seed_errors = {0: mc_rows[0]["motion branch: velocity error"]}
for seed in [2, 3, 4, 5] if RUN_MORE_SEEDS else []:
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

**Which rows show that the velocity is read from the movement between the frames, and is the digit reading the same before and after a displacement?**

<details><summary>Answer</summary>

Read the columns as one score per encoder, and the rows as what happens when we intervene:

- **Ordinary clips**: the trained model's velocity is read with a mean absolute error of 0.15 pixels per frame (a random encoder: 2.04).
- **Motion ablated** (frame 0 shown twice): the velocity the probe reads shrinks from 2.50 pixels in size to 0.08, close to zero. That is a direct comparison with zero; an error equal to that of always answering zero (2.51) would not by itself show it.
  The random encoder's readings on still clips are 0.62 in size.
- **Content read from frame 1** (the digit displaced by up to 5 pixels in each direction, with the digit probe fitted on frame 0): the trained model reads 67% of the digits from frame 0 and 65% from frame 1, but it gives **the same answer on both frames for only 76% of clips**.
  So the digit reading is about as *accurate* after a displacement, and not *invariant* to it: about a quarter of the individual answers change. The random encoder agrees with itself on 48%.

The shuffled-pair twin reads ordinary velocity with an error of 0.24 pixels, far better than a random encoder although it never saw a digit move. The next experiment is a sharper test of the flow.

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
A model that answers for the picture as a whole has nothing to go on.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next function, given, puts two digits in one picture, each with its own start and velocity, and keeps the sum of their pixels within `[0, 1]`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def two_digit_clip(digits_a, digits_b, start_a, start_b, velocity_a, velocity_b):
    """Two frames (n, 2, 1, 64, 64) of two digits, each with its own start and velocity, in one picture."""
    return (motion_content_views(digits_a, start_a, velocity_a) + motion_content_views(digits_b, start_b, velocity_b)).clamp(0, 1)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Make a prediction first

Digit A starts at x = 18 and digit B at x = 46, both at y = 32 (the vertical coordinate points down the picture). In the first condition A moves up (velocity (0, -4)) and B moves down (0, +4); in the second they swap.
The models are MC-JEPA, its twins, the random encoder, and one more control: **flow loss only, shuffled pairs**, a network trained on nothing but warping one digit's picture onto a *different* digit's.
For MC-JEPA, that last control and the random encoder, what do you expect the flow on A's pixels and on B's pixels to be, in each condition: two opposite motions (-4 and +4), or about the same on both (0, the average)?
Write down in particular what you expect from the control that never saw a digit move.
The table's last row is not a network: it is the best that **one shift and one slope** for the whole picture (vertical velocity changing steadily from left to right) could do if it were handed the truth.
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
    row, errors, right = {"encoder": "one shift and one slope, least-squares fit"}, [], []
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
Every trained network gets the direction right on almost every clip. Before you believe that this shows they see motion, try to beat the test without seeing any.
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
Think about where the two digits *are* after each motion, when both started at the same height, and what single number would tell the two cases apart.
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

A useful number is the brightness-weighted sum of $(x-31.5)(y-31.5)$ over the pixels. With the origin in the middle of the picture, $(x-31.5)(y-31.5)$ is positive in the top left and the bottom right quarters. After "A up, B down" the left digit is high and the right digit low.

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

The repair has to make one picture uninformative about the direction, however clever the reader. Three changes do it:

1. Each digit gets its own **random height**, and the picture wraps around from bottom to top (like a scrolling screen), so that every height is equally likely before and after the motion.
2. The second condition is the first **played backwards**: exactly the same two pictures, in the other order, so the opposite motion.
3. Each digit is **drawn once**, and its second frame is that same picture rolled by exactly 4 rows. Drawing it twice, at two places, leaves faint interpolation traces from which a linear reader can tell the direction from a single frame.

The first picture and the second then have the same distribution, and no function of one picture can tell them apart better than chance.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

heights = t.Generator(device).manual_seed(6000)
shift_a, shift_b = (t.randint(0, 64, (n_pairs,), device=device, generator=heights) for _ in range(2))
shifts = t.stack([shift_a, shift_b], 1)
forwards = utils.rolled_clips([digits_a, digits_b], [18.0, 46.0], t.tensor([-4, 4], device=device).expand(n_pairs, 2), shifts)
counter_clips = {"A up, B down": forwards, "A down, B up": forwards.flip(1)}
print(f"one-frame guess on the new clips: from the first frame {one_frame_score(counter_clips, 0):.3f}, from the last frame {one_frame_score(counter_clips, 1):.3f} (chance 0.5)")


counter_table, counter_errors = score_motion(counter_models, counter_clips, two_digits)
display(counter_table)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''

**The repaired clips tell nothing from one frame. Does passing them show that MC-JEPA follows each digit?**

<details><summary>Answer</summary>

Look at the columns **direction right** and **error** together. A model that only knew "the picture as a whole moved" would answer 0 for both digits and be wrong by 4 on every one.
MC-JEPA gets the direction right on 100% of the clips: its flow on the left digit is -2.9 and on the right one +2.5 when A moves up and B moves down, and +2.8 and -2.7 when the clip is played backwards.
**Both signs flip with the motions**, although it was trained only on pictures with one digit. It underestimates the speed (mean absolute error 1.29 pixels).
The one-frame guesser scored 0.52 and 0.48 on these clips. Over a clip and its reverse its two scores add to 1 by construction, so what matters is that both are near 0.5.

The controls fall behind, but not to nothing: the network that only ever warped mismatched pairs gets every direction right on 66% of the clips (error 2.45), the shuffled-pair twin on 67% and the twin without variance terms on 83%, where guessing each digit's direction would give 25%.
Making one picture look like another rewards finding where each patch's ink went, and that question has an answer even between two different digits. Only the untrained network answers nothing.

**But look at the last row.** "One shift and one slope" means: give the whole picture a vertical velocity that changes steadily from left to right. That is a very crude model of motion, with two numbers for the whole frame, and it solves this test perfectly. The test needs one more digit.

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
columns = [11.0, 32.0, 53.0]
shifts3 = t.randint(0, 64, (n_pairs, 3), device=device, generator=rolls)
up_down_up = utils.rolled_clips(digit_sets, columns, t.tensor([-4, 4, -4], device=device).expand(n_pairs, 3), shifts3)
three_clips = {"up, down, up": up_down_up, "down, up, down": up_down_up.flip(1)}
three_digits = {"up, down, up": [-4, 4, -4], "down, up, down": [4, -4, 4]}
three_table, three_errors = score_motion(counter_models, three_clips, three_digits)
display(three_table)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What can a test with three digits rule out that two could not?**

<details><summary>Answer</summary>

**No shift and slope gets a single clip right** (the last row: 0.00, error 3.56), and MC-JEPA still gets all three directions right on **85%** of the clips (error 2.03). Its flow follows each digit separately.
The network trained on mismatched pairs for the flow alone manages 24%, the shuffled-pair twin 34% and the twin without variance terms 38%, where guessing would give 12.5%.

Two limits. The flow head is a small convolutional network, so it is *built* to answer from a neighbourhood: what training supplies is what to say there, not the locality itself.
And these are single training runs, and the flow branch varies from seed to seed (the velocity error ran from 0.005 to 0.011 over five seeds in our run; your motion numbers will differ a little from these), so the gap between MC-JEPA and the twin that lacks only the variance terms should not be read as something those terms do.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - beat MC-JEPA without a network

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

MC-JEPA's score on the three digits looks like tracking. Before believing it, find what the test gives away. Write `pixel_reading(clips)`, which looks only at the pixels, with no network, and returns for each clip the vertical velocity (`-4.0` up, `+4.0` down) of the **leftmost** digit.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pixel_reading(clips):
    """The vertical velocity (-4.0 or +4.0 pixels) of the leftmost digit in each two-frame clip (n, 2, 1, 64, 64), from the pixels alone. `(n,)`"""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    first, second = clips[:, 0, 0, :, :16], clips[:, 1, 0, :, :16]  # only the leftmost digit lives in these columns
    errors = t.stack([((t.roll(first, velocity, dims=1) - second) ** 2).sum((1, 2)) for velocity in (-4, 4)], dim=1)
    return t.tensor([-4.0, 4.0], device=clips.device)[errors.argmin(1)]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pixel_reading(pixel_reading)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

You know the motion was 4 rows, up or down. Which of the two, applied to the first frame, would reproduce the second one, if you look only at the columns that no other digit reaches?

</details>

<details><summary>Hint: and the other two digits?</summary>

Every clip was up, down, up or down, up, down. Once you know the first digit, you know all three.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The shortcut, and the test that closes it.** The three-digit clips used only two of the eight possible direction patterns, so one digit gives away the other two. The repair is to choose every digit's direction **on its own**.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what would a method with no skill score?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

No code. Each of the three digits now moves up or down by its own coin flip. Work out, on paper, the share of clips on which **all three directions** are right for: (a) three coin flips; (b) your shortcut, which reads the left digit correctly and assumes the old pattern for the others; (c) a shear (one shift and one slope) that is handed the truth and fits it as well as a straight line can.
Then predict MC-JEPA's share, and only then run the cell.

<details><summary>Hint</summary>

List the eight patterns. For the shortcut: how many coins does it still have to be lucky with? For the shear: fit a straight line to (-4, -4, +4) and look at the signs of the three fitted values.

</details>

<details><summary>Answer</summary>

(a) 1/8 = 12.5%. (b) The other two digits each match the old pattern half the time: 1/4 = 25%. (c) The line through (-4, -4, +4) has values -5.3, -1.3, +2.7: the signs are all right. Only up-down-up and down-up-down defeat a line, so it gets 6/8 = 75%.
So a share of 75% would be no evidence against a shear, and the error in pixels has to be read beside it.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

directions = t.Generator(device).manual_seed(6002)
velocities3 = t.randint(0, 2, (n_pairs, 3), device=device, generator=directions) * 8 - 4  # each digit up or down on its own
mixed_clips = utils.rolled_clips(digit_sets, columns, velocities3, shifts3)
forward = np.tile([-4.0, 4.0, -4.0], (n_pairs, 1))
test_sets = {
    "up-down-up only": (up_down_up, forward),
    "two patterns": (t.cat([up_down_up, up_down_up.flip(1)]), np.concatenate([forward, -forward])),  # the clips, and the same clips backwards
    "all eight": (mixed_clips, velocities3.cpu().numpy().astype(float)),
}
shortcut_rows = {}
for label, (clips, truth) in test_sets.items():
    answers = {name: digit_flows(model, clips, 3) for name, model in counter_models.items()}
    answers["your shortcut (no network)"] = pixel_reading(clips).cpu().numpy()[:, None] * np.array([1.0, -1.0, 1.0])
    answers["constant: up, down, up (never looks)"] = np.tile([-4.0, 4.0, -4.0], (len(clips), 1))
    position = np.arange(3)
    answers["one shift and one slope, handed the truth"] = np.polyval(np.polyfit(position, truth.T, 1), position[:, None]).T
    for name, answer in answers.items():
        shortcut_rows.setdefault(name, {})[f"{label}: every direction right"] = (np.sign(answer.round(6)) == np.sign(truth)).all(1).mean()
        shortcut_rows[name][f"{label}: error"] = np.abs(answer - truth).mean()
display(pd.DataFrame(shortcut_rows).T.round(2))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**One row never looked at a single pixel. Where does it score 100%, and what does that say about those clips? And why do your few lines win on two of the three sets and not on the third?**

<details><summary>Answer</summary>

**A test with a leak in it.** On the first set every clip has the same answer, so a constant scores **100%**: a score there says nothing about seeing. Playing the clips backwards as well takes the constant down to 50%.
It doesn't touch your few lines, which still get **100%**, against MC-JEPA's 85%, because with the answer to one digit they have all three: two patterns still leak.
On the clips where each digit chooses for itself your lines know nothing about the other two and get all three right on 27% of the clips, about the 25% you derived, and the constant gets about 12.5%.
MC-JEPA gets 94% there. Its flow has no pattern to lean on, since it was trained on single digits.

The random encoder's 13% there is not skill either. Its flow is a few hundredths of a pixel and points up on every digit of every clip, and the score asks only for the sign: so it is right exactly on the clips where all three digits go up, one in eight.

Compare the last row. A shear handed the truth gets every sign right except for up, down, up and down, up, down, so its share of clips is high (73%), with a speed error of 1.80 pixels. MC-JEPA beats it on directions and not on speed (1.89 pixels): it underestimates how fast each digit moves.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `column_velocities`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

One leak is closed. Is there another? The three digits sit in columns of their own, pixels `0:16`, `25:39` and `48:64`, and every digit moves by 4 rows, up or down.
Return the vertical velocity of **each** digit, shape `(n, 3)`, left to right, from the pixels alone.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def column_velocities(clips):
    """The vertical velocity (-4.0 or +4.0 pixels) of the digit in each of the three columns, for two-frame clips (n, 2, 1, 64, 64), from the pixels alone. `(n, 3)`"""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    velocities = []
    for left, right in [(0, 16), (25, 39), (48, 64)]:
        first, second = clips[:, 0, 0, :, left:right], clips[:, 1, 0, :, left:right]
        errors = t.stack([((t.roll(first, velocity, dims=1) - second) ** 2).sum((1, 2)) for velocity in (-4, 4)], dim=1)
        velocities.append(t.tensor([-4.0, 4.0], device=clips.device)[errors.argmin(1)])
    return t.stack(velocities, dim=1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_column_velocities(column_velocities)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

You have already solved this for one column. What changes for the others?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for label, (clips, truth) in test_sets.items():
    answer = column_velocities(clips).cpu().numpy()
    shortcut_rows.setdefault("your matcher, column by column (no network)", {})[f"{label}: every direction right"] = (np.sign(answer) == np.sign(truth)).all(1).mean()
    shortcut_rows["your matcher, column by column (no network)"][f"{label}: error"] = np.abs(answer - truth).mean()
display(pd.DataFrame(shortcut_rows).T.round(2))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What is left of the claim that MC-JEPA sees motion?**

<details><summary>Answer</summary>

Your matcher gets **every** direction right on all three sets, with zero error: better than MC-JEPA's 94% and 1.89 pixels. So this benchmark does not need a network.
What it had to be told is where the digits are and that there are only two speeds, up 4 and down 4.
The claim that survives is smaller and still worth having: **without any labels, the network learned to read local shifts**, which a hand-written matcher reads better when you give it those two facts.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Take the two hints away

Would the network win where nobody can tell the matcher the columns and the speeds? Each digit now gets a speed of its own, any whole number from 2 to 6 rows, up or down, and the columns move by a few pixels from one group of clips to the next.
The matcher below knows neither. For every pixel it tries every shift up to 8 pixels in any direction and keeps the one that explains a 7 x 7 window best, the oldest method for optical flow.

**Make a prediction first:** which gets more clips right, this matcher or MC-JEPA?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def block_matching_flow(clips, reach: int = 8, window: int = 7):
    """The vertical flow (n, 64, 64) by exhaustive matching: per pixel, the shift of frame 0 that best explains the window around it in frame 1."""
    shifts = sorted(((dy, dx) for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)), key=lambda s: abs(s[0]) + abs(s[1]))  # ties: the smallest shift
    dys = t.tensor([float(dy) for dy, _ in shifts], device=clips.device)
    flows = []
    for batch in clips.split(50):
        cost = t.stack([F.avg_pool2d((batch[:, 0] - t.roll(batch[:, 1], (-dy, -dx), dims=(2, 3))) ** 2, window, 1, window // 2) for dy, dx in shifts], dim=1)
        flows.append(dys[cost.argmin(1)[:, 0]])
    return t.cat(flows)


free_digits = [probe_digits[i * n_pairs : (i + 1) * n_pairs] for i in range(3)]  # digits MC-JEPA never trained on
free_ink = t.stack([d.sum((1, 2)) for d in free_digits]).min(0).values
free_digits = [d * (free_ink / d.sum((1, 2)))[:, None, None] for d in free_digits]
free_rng = t.Generator(device).manual_seed(7000)
free_clips, free_truth = [], []
for group in range(10):  # ten groups of 30 clips, each with its own columns
    jitter = t.randint(-3, 4, (3,), device=device, generator=free_rng).tolist()
    speed = t.randint(2, 7, (30, 3), device=device, generator=free_rng) * (t.randint(0, 2, (30, 3), device=device, generator=free_rng) * 2 - 1)
    shift = t.randint(0, 64, (30, 3), device=device, generator=free_rng)
    free_clips.append(utils.rolled_clips([d[group * 30 : (group + 1) * 30] for d in free_digits], [c + j for c, j in zip(columns, jitter)], speed, shift))
    free_truth.append(speed.cpu().numpy())
free_clips, free_truth = t.cat(free_clips), np.concatenate(free_truth)


def per_digit_mean(flow, clips):
    """The mean flow over each digit's ink, scored the same way as the network's flow above. `(n, 3)`"""
    ink = clips[:, 0, 0] > 0.2
    ink[:, :6], ink[:, -6:] = False, False
    column = t.arange(64, device=clips.device) * 3 // 64
    masks = [ink & (column == i)[None, None, :] for i in range(3)]
    return t.stack([(flow * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1) for m in masks], dim=1).cpu().numpy()


free_answers = {"block matching (no network, no hints)": per_digit_mean(block_matching_flow(free_clips), free_clips)}
free_answers["MC-JEPA (flow + VICReg)"] = digit_flows(counter_models["MC-JEPA (flow + VICReg)"], free_clips, 3)
display(pd.DataFrame({name: {"every direction right": (np.sign(a.round(6)) == np.sign(free_truth)).all(1).mean(), "error (pixels)": np.abs(a - free_truth).mean()} for name, a in free_answers.items()}).T.round(2))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Does the network win anywhere here?**

<details><summary>Answer</summary>

No. The matcher gets **every** direction right, with an error of **0.04** pixels; MC-JEPA gets 87% with 1.96 pixels, its speeds pulled towards the range it was trained on.
These clips are clean: whole-number shifts, no noise, no change of shape. There, searching for the shift is close to exact, and we found no version of this task in which the network wins. Real video has blur, occlusion and changes of appearance, which this lesson does not test.

**The habit to keep:** before crediting a model with a skill, try to pass the test without it, first with a constant, then with the simplest reading of the input you can write.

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

**Look at the arrows. Where does the flow go, for the trained model, for the control trained on mismatched pairs and for the random encoder?**

<details><summary>Answer</summary>

The figure shows one clip of three digits, with the average flow over each digit written above each panel: frame 0 in magenta, frame 1 in green, the flow in yellow. The left column is the truth, then each model's prediction.
The lower row is the upper row played backwards, so the colours swap and every arrow should turn around.
In this clip MC-JEPA's arrows point up on the two outer digits and down on the middle one, and all of them turn around in the lower row; they are much shorter than the truth on the middle and right digits. The control trained on mismatched pairs has arrows that wander sideways and gets the middle digit's direction wrong. The random encoder's flow is zero.
What this establishes: the motion branch reads the motion between the frames (on a still clip its reading is close to zero) and the flow is local rather than a whole-picture shift, on clips where a single picture tells nothing.
What it does **not** establish is that predicting a frame from *its own* past is the reason: a warping loss learns to see motion from mismatched pairs. Nor that a network is needed for this task: the column-by-column matcher reads it exactly.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What Part 3 showed

A warp loss with no motion labels gave a flow that follows each digit on its own. It took three repairs of the test to be able to say so: two digits, so that the picture's centroid can't move; each digit drawn once and rolled, so that one frame says nothing; and directions chosen independently, so that one digit gives away no other.
Each repair came from trying to pass the test without the skill. The last attempt succeeded: told the columns and the two speeds, a few lines of pixel matching beat the network.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ The same questions for both
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two worlds, the same controls

We now have two trained encoders, each with its three controls and one reading that uses **no network at all**. Each row asks one question of its world:

| world | the question | with no network |
| --- | --- | --- |
| time series | what is the slow wave's frequency? | the position of the Fourier peak: one number |
| video | how fast is the digit moving? | the shift of the brightness centroid: two numbers |

Both are read with **the same kind of probe** (ridge, strength chosen on a validation slice) on the same split, and the error is measured on a test slice that neither the fit nor the ridge choice saw: 0 reads the factor perfectly, and 1 is what answering with the average every time gives.

Each claim "the trained encoder beats a control" comes with **the paired difference**: for every test example, the difference of the two errors, averaged, with a 95% interval from resampling the test examples.
The **shuffled-pair twin** says whether the relation between the views is what taught the encoder, the random encoder whether training did anything, and the no-network reading whether a network was needed.
The interval says how much the *test set* could move the difference. It doesn't include seed-to-seed variation.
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

Both encoders saw the same test examples. Which single array do you need, so that what makes one example harder than another cancels? A bootstrap repeats a statistic on examples drawn with replacement: which statistic, and which two percentiles of the repeats bound 95%?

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


velocity_features = {name: motion for name, (content, motion) in mc_features.items()}
# per row: the encoders' features, the factor, and the reading with no network
probed = {
    "time series: slow frequency": (ts_features, slow_frequency, "Fourier peak, 1 number", fft_peak),
    "video: speed and direction": (velocity_features, velocity_np, "shift of the brightness centroid", utils.centroid_shift(probe_clips)),
}
ENCODERS = ["trained", "shuffled-pair twin", "collapsed twin", "random"]
signature, per_example, paired_rows = {}, {}, []
for row, (features, factors, label, baseline) in probed.items():
    per_example[row] = dict(zip(ENCODERS, [per_example_error(f, factors, PROBE_SPLIT) for f in features.values()]))
    per_example[row]["no network"] = per_example_error(baseline, factors, PROBE_SPLIT)
    # (the mean of the per-example errors is the probe's normalised error)
    signature[row] = {(f"no network: {label}" if name == "no network" else name): float(e.mean()) for name, e in per_example[row].items()}
    for control in ["shuffled-pair twin", "random", "no network"]:
        difference, low, high = paired_difference(per_example[row]["trained"], per_example[row][control])
        paired_rows.append({"row": row, "trained minus": control, "paired difference": difference, "95% interval": f"{low:+.3f} to {high:+.3f}"})
display(pd.DataFrame(paired_rows).set_index(["row", "trained minus"]).round(3))

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

collapse_rows = []
for row, features in {"time series": ts_features, "video: content branch": {n: c for n, (c, m) in mc_features.items()}}.items():
    for name, f in features.items():
        raw = slow_frequency if row == "time series" else None
        one_scale = (f - f[PROBE_SPLIT[0]].mean(0)) / f[PROBE_SPLIT[0]].std(0).mean()  # one number divides every feature: their sizes relative to each other survive
        projected = np.nan
        if row != "time series":  # VICReg's terms act on the projector's output, one step after the features the probe reads
            with t.no_grad():
                projected = mc_models[name].projector(t.from_numpy(f).to(device)).std(0).mean().item()
        collapse_rows.append({"world": row, "encoder": name, "feature spread": f.std(0).mean(), "projector output spread": projected, "effective rank": collapse_diagnostics(t.from_numpy(f)).effective_rank,
                              "probe error, raw scale": probe_error(f, raw, PROBE_SPLIT, standardise=False) if raw is not None else np.nan,
                              "probe error, one common scale": probe_error(one_scale, raw, PROBE_SPLIT, standardise=False) if raw is not None else np.nan})  # fmt: skip
display(pd.DataFrame(collapse_rows).set_index(["world", "encoder"]).map(lambda value: "-" if pd.isna(value) else f"{value:.3f}"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Did each twin that was free to collapse do so?** Decide from the table before you open the answer. The last two columns are a new check: the same ridge probe without standardising each feature, once on the features exactly as they are, and once with **one common scale** (every feature divided by the same number, so that their sizes relative to each other survive).

<details><summary>Answer</summary>

- **Time series: in scale, yes; in content, not entirely.** A feature spread of 0.000 against 0.441. On the raw features its error is 0.999, but with one common scale it is 0.303, as with standardising.
  So the raw-scale failure does not show that the information is gone. The features are tiny, and a ridge penalty that is small for features of size 1 is crushing for features a thousand times smaller. What a downstream layer can use depends on the scale it expects.
- **Video: yes, exactly where the loss acts.** VICReg's terms act on the projector's output. With them its spread is **0.37**; the twin trained without them ends at **0.000**, as flat as an untrained network's: a constant, which satisfies the invariance term perfectly.
  The encoder features one step earlier only shrink (0.016 against 0.056, untrained 0.000) and the digit is read from them as well. Check the layer the loss touches **and** the layer you use.

Two cells that look like faults. A dash means "not run": the time series has no projector, and the raw-scale check needs one factor to read, so we run it for the time series only. And the random encoder's content spread of 0.000 is real: an untrained convolutional net averaged over a mostly black picture gives almost the same 64 numbers for every digit (they vary by less than 0.0001).

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**When does destroying the relation between the two views matter, and when doesn't it?**

<details><summary>Answer</summary>

Shuffling the pairs ruins the time series (slow frequency 0.007 to 0.117) and barely hurts velocity (0.005 to 0.012).
The hidden part of a series can only be predicted from *that* series, so a teacher that reads another one asks for nothing learnable.
Measuring a displacement can be learned by warping any picture onto any other: the flow objective rewards finding where ink went, whether or not the two frames show the same digit, and the network trained on mismatched pairs for the flow alone gets both opposite motions right on 66% of the clips, where guessing gives 25%.
Shuffling changes **both** of MC-JEPA's objectives at once (the warp gets another clip's frame, the content loss another digit), so this table cannot say which of the two mattered.
And the small difference on one digit is not the whole story: with three digits moving independently (Part 3) MC-JEPA got 94% of clips right and the shuffled-pair twin 40%.

Three more things to see in the numbers of Parts 2 and 3:

1. **Both trained encoders are far below their random encoders**: frequency 0.007 against 0.125, velocity 0.005 against 0.729.
2. **The reading with no network is the one to beat.** One Fourier peak reads the frequency at 0.005 (the trained encoder: 0.007), and the centroid shift gives the velocity exactly (the trained encoder: 0.005). Neither trained encoder is ahead of what somebody who knows the data computes without a network.
3. **A collapse shows where the loss acts.** Time series: the features themselves. Video, without the variance terms: the projector's output, while the encoder's features only shrink.

| claim | the experiment behind it |
| --- | --- |
| Prediction alone orders the series by a wave's frequency | the map and the probe, against the random and shuffled-pair twins (Part 2) |
| Of two predictable waves, the one that was louder in training is kept | the amplitude swap, crossed over both test sets (Part 2) |
| Without labels, the flow learned to read local shifts (a hand-written matcher reads them better) | opposite motions, directions chosen independently, against that matcher (Part 3) |
| Mismatched pairs can still teach a good deal about motion | the flow-only shuffled control (Part 3) |

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What changed from one world to the other** was the objective (predicting features, predicting flow), the teacher (an EMA copy or none), the masks and the data.
**What stayed the same** was the question: what does a network keep, when all it is asked to do is predict one part of its input from another, with no labels?
Here the answer was a quantity you would have computed by hand, had you known how the data were made. These worlds are simple enough for that; the reason to learn this way is for data where nobody knows what to compute.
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
**A frozen, random teacher sounds useless. Compare the frequency error with the default's and with the random encoder's: did the encoder learn anything?**

<details><summary>Answer</summary>

With a frozen teacher (a copy of the untrained encoder) and a cosine loss, the time-series instance reads frequency with error 0.012, about twice the 0.007 of the default and far below the 0.125 of a random encoder.
A target that is a random function of the input is enough to learn from, as long as the encoder has to predict it from *other* patches.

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
You've built one core, an instance of it and a motion model, and probed each against its controls. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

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
Your runs: the time-series instance's frequency error was 0.007 (three visible patches); MC-JEPA's content branch read the digit with error 0.688, and its motion branch the velocity with 0.005 against a random encoder's 0.729.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. One visible patch &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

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
## Q2. A third wave, louder than both &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 the series was a slow and a fast wave plus a little noise, and you saw what happens when their amplitudes change places.

**This question changes.** A **third** wave is added, louder than either (amplitude 1.5 to 2, 26 to 36 cycles over the series), and its phase is drawn anew **in every patch**. Everything else is as in the first TS-JEPA.

```diff
+ series = series + third_wave  # amplitude 1.5 to 2, a new random phase in each of the ten patches
```

**What is the slow-frequency probe's normalised error of the trained encoder?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.004 | 0.004 to 0.01 | 0.01 to 0.05 | 0.05 to 0.3 | above 0.3 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Who taught the digit? &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you read the digit's class out of the content branch of MC-JEPA, which was trained with both objectives: the flow losses and VICReg on two views of a digit.

**This question changes.** The probe reads the digit's class from **three sets of features**:

- A: the **motion** branch of a random encoder (initial weights);
- B: the content branch of a model trained on the **flow losses alone**, so it never had a content objective;
- C: the content branch of MC-JEPA, trained with both objectives (as before).

```diff
+ B: train_mc_jepa(train_digits, content_objective=False)   # then the same digit probe on its content branch
```

**Rank the digit probes' normalised errors of A, B and C, lowest to highest** (mean of two seeds for B and C), writing runs as e.g. `C < B = A`, with `=` for two within **0.1** of each other.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. No content objective &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 3 you trained MC-JEPA with both of its objectives, the flow losses and VICReg on two views of a digit, and read the velocity out of the motion branch.

**This question changes.** The content objective is switched off: the network is trained on the flow losses alone, on the same clips.

```diff
- train_mc_jepa(train_digits)
+ train_mc_jepa(train_digits, content_objective=False)
```

**What is the velocity probe's normalised error on the motion branch?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.20 | 0.20 to 0.45 | 0.45 to 0.65 | above 0.65 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Faster than anything it saw &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 MC-JEPA was trained on digits that move at most 5 pixels per frame in each direction, and the velocity probe was fitted on such clips.

**This question changes.** The probe is fitted as before. At test time each digit moves **8 to 12** pixels per frame in each direction, either way: faster than anything in training or in the probe's fit.

```diff
- velocity = uniform(-5, 5)
+ velocity = uniform(8, 12) * random_sign   # test clips only
```

**What is the velocity probe's normalised error on these clips?** (0 is a perfect reading, 1 is as good as always answering the average velocity. The error is divided by the variance of these fast clips' velocities, not of the ordinary ones.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.005 | 0.005 to 0.02 | 0.02 to 0.06 | 0.06 to 0.3 | above 0.3 |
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
    "Q1": Interval("b", points=3),
    "Q2": Interval("c", points=3),
    "Q3": Ranking("B = C < A"),
    "Q4": Interval("a", points=2),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: one visible patch</summary>

With one visible patch the frequency error is **0.039** (seeds 0.040 and 0.039), against 0.007 with three.

**Answer: b.**

**The mental model.** One visible patch is a tenth of the series, so it holds between a fifth of a cycle and one whole cycle of the slow wave (2 to 10 cycles across the series): a piece of the wave, not several repetitions of it.
What changes is only the *training* task, one patch to predict nine from; at test time the encoder reads all ten patches, so it still sees the whole wave.
It is read with more than five times the error of three patches, not lost: the task got harder, not impossible.
The shuffled-pair twin, which had no usable targets at all, was at 0.117, so 0.039 is still much better than learning nothing.

If you chose a, you may have extended the trend from Part 2, where hiding more kept helping (0.022, 0.016, 0.007). It turns here: with a single patch there is too little left to predict from. If you chose c, d or e, you expected one patch to cost most of what the model had learned.
</details>

<details>
<summary>Reveal - Q2: a third wave, louder than both</summary>

The slow frequency is read with error **0.016** (seeds 0.017 and 0.014), against 0.39 for an untrained network. The fast one, **0.78** (untrained: 0.89), is nearly lost, and the loud third wave is read with **0.061**, no better than by an untrained network (0.046).

**Answer: c.**

**The mental model.** The third wave is the biggest thing in every patch, and nothing in the visible patches says what its phase will be in a hidden one. Predicting its phase is hopeless. Its frequency is the same in every patch and is still read (0.061, against 0.046 untrained): what the training cannot use is the wave's value in a hidden patch.
The slow wave can be predicted from the visible patches, and it stays readable, at about twice the error it had without the third wave. So being the loudest is not enough: "the encoder keeps what is loud" came from the amplitude swap, where both waves could be predicted.
The fast wave can be predicted too and is nearly lost, so being predictable is not enough either. To separate the two you would need one more run, with a third wave just as loud whose phase stays the same across the patches. We haven't done it.

If you chose d or e, you expected loudness alone to decide. If you chose a or b, you expected the third wave to cost nothing; it doubles the error.
</details>

<details>
<summary>Reveal - Q3: who taught the digit?</summary>

The digit probes' errors: B (flow losses alone) **0.660** (seeds 0.662 and 0.658), C (both objectives) **0.693** (seeds 0.684 and 0.703), A (the random encoder's motion branch) **0.953**.

**Answer: B = C < A.**

The tie width of 0.1 was chosen after a two-seed pilot; any width from 0.04 to 0.25 gives this same key.

**The mental model.** The content branch is the encoder's own map, and the encoder is shared. A network that has to say where the ink went needs features that describe the strokes, and those strokes are what a linear probe reads the digit from.
Part 3 already hinted at it: the twins with a different digit as second view, or without the variance terms, read the digit as well as MC-JEPA. Here the content objective is gone altogether and the reading is no worse.
A branch's name says what its loss was meant to teach, not where the information came from.

If you put C below B, you expected the content objective to be what teaches the digit. If you tied B with A, you expected a branch without its own objective to learn nothing.
</details>

<details>
<summary>Reveal - Q4: no content objective</summary>

With the flow losses alone the velocity error is **0.0034**, against 0.0049 with both objectives and 0.729 for a random encoder.

**Answer: a.**

**The mental model.** Velocity is what the *flow* objective asks for: to rebuild one frame from the other the network has to say where the ink went. The content objective compares two still pictures of one digit and never asks about motion, so removing it takes away nothing the motion branch needs.
You saw the other half of this in Part 3: the twin without VICReg's variance terms read velocity as well as MC-JEPA did.
The two objectives share an encoder, but sharing did not make velocity depend on both.

If you chose b, c, d or e, you expected the shared encoder to need both objectives.
</details>

<details>
<summary>Reveal - Q5: faster than anything it saw</summary>

The velocity error on the fast clips is **0.18** (seeds 0.148 and 0.210), against 0.006 and 0.009 on ordinary ones. The direction is right in 100% of the cases, and the size is read as 6.5 and 6.2 pixels on average where the truth is about 10.

**Answer: d.**

The error is divided by the variance of the fast clips' velocities, about 101. Divided by the ordinary clips' 8.3, the same squared errors would read about 2.2, in interval e.

**The mental model.** The network learned where ink went, over displacements up to 5 pixels. Beyond them it still points the right way and stops short, by more than a third of the true size: that shortfall is the error, twenty times and more the ordinary one.
The error alone doesn't tell you how much the network extrapolates. A reading that stuck at 5 pixels, the edge of its training range, would score about 0.26, in the same interval. The size does tell you: 6.2 to 6.5 pixels is a little beyond anything it was trained on, and far from the 10 of a network that had learned the geometry exactly.

If you chose a, b or c, you expected the reading to extend to any speed. If you chose e, you expected it to collapse outside the training range.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q5 is the cheapest: it trains nothing and takes a few seconds on the model you already have.

```python
model = mc_models["MC-JEPA (flow + VICReg)"]
predict, _ = fit_probe(mc_readouts(model, probe_clips)[1], velocity_np, PROBE_SPLIT)
test = PROBE_SPLIT[2]
u = lambda: t.rand(len(probe_digits), 2, device=device)
velocity = (8 + 4 * u()) * t.where(u() < 0.5, -1.0, 1.0)
start = 28 + 8 * u() - velocity / 2
fast_clips = motion_content_views(probe_digits, start, velocity)
answer = predict(mc_readouts(model, fast_clips[test])[1])
print(utils.normalized_probe_error(answer, velocity[test].cpu().numpy()).mean())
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
# Q2: a third, louder wave whose phase is new in every patch, two seeds.
def make_three_waves(n: int, generator: t.Generator):
    """The lesson's series plus a loud third wave whose phase is drawn anew in every patch."""
    series, factors = make_series(n, generator)
    time_grid = t.arange(160, device=device).reshape(10, 16) / 160
    frequency = 26 + 10 * t.rand(n, 1, device=device, generator=generator)
    amplitude = 1.5 + 0.5 * t.rand(n, 1, device=device, generator=generator)
    phase = 2 * math.pi * t.rand(n, 10, device=device, generator=generator)
    third = amplitude[:, :, None] * t.sin(2 * math.pi * frequency[:, :, None] * time_grid[None] + phase[:, :, None])
    return series + third, factors | {"freq3": frequency[:, 0]}


three_patches, three_factors = make_three_waves(3500, t.Generator(device).manual_seed(1000))
q2_rows = []
for seed in [0, 1]:
    core = train_masked_jepa(lambda n, generator: make_three_waves(n, generator)[0], ts_mask, 10, 16, teacher="ema", loss="l1", momentum=0.998, seed=seed)
    features = encode_tokens(core, three_patches)
    q2_rows.append([probe_error(features, three_factors[key].cpu().numpy()[:, None], PROBE_SPLIT) for key in ["freq1", "freq2", "freq3"]])
random_features = encode_tokens(ts_models["random encoder"], three_patches)
q2_random = [probe_error(random_features, three_factors[key].cpu().numpy()[:, None], PROBE_SPLIT) for key in ["freq1", "freq2", "freq3"]]
q2_seeds = [row[0] for row in q2_rows]
q2_value = float(np.mean(q2_seeds))
for name, column in [("slow", 0), ("fast", 1), ("third", 2)]:
    print(f"Q2: {name} frequency error {q2_rows[0][column]:.3f} and {q2_rows[1][column]:.3f}; untrained network {q2_random[column]:.3f}")
# Q3: the digit probe on three features.
q3_c_seeds, q3_velocity, q5_seeds, q5_reads = [], [], [], []
fast_rng = t.Generator(device).manual_seed(5100)
uniform = lambda: t.rand(len(probe_digits), 2, device=device, generator=fast_rng)
fast_velocity = (8 + 4 * uniform()) * t.where(uniform() < 0.5, -1.0, 1.0)  # Q5: faster than anything in training
fast_clips = motion_content_views(probe_digits, 28 + 8 * uniform() - fast_velocity / 2, fast_velocity)
for seed in [0, 1]:
    model = train_mc_jepa(train_digits, seed=seed)
    content, motion = mc_readouts(model, probe_clips)
    q3_c_seeds.append(probe_error(content, digit_onehot, PROBE_SPLIT))
    predict, error = fit_probe(motion, velocity_np, PROBE_SPLIT)
    q3_velocity.append(error)
    test = PROBE_SPLIT[2]
    answer, truth = predict(mc_readouts(model, fast_clips[test])[1]), fast_velocity[test].cpu().numpy()  # for Q5
    q5_seeds.append(float(utils.normalized_probe_error(answer, truth).mean()))
    q5_reads.append(((np.sign(answer) == np.sign(truth)).mean(), np.abs(answer).mean()))
# Q4: the flow losses alone, two seeds.
q4_seeds, q3_b_seeds = [], []
for seed in [0, 1]:
    model = train_mc_jepa(train_digits, content_objective=False, seed=seed)
    content, motion = mc_readouts(model, probe_clips)
    q4_seeds.append(probe_error(motion, velocity_np, PROBE_SPLIT))
    q3_b_seeds.append(probe_error(content, digit_onehot, PROBE_SPLIT))  # Q3: the same model's content branch
q4_value = float(np.mean(q4_seeds))
print(f"Q4: velocity error with the flow losses alone: {q4_value:.4f} (seeds {q4_seeds[0]:.4f} and {q4_seeds[1]:.4f}); with both objectives: {mc_rows[0]['motion branch: velocity error']:.4f}")
q3_values = {"A": probe_error(mc_features["random encoder"][1], digit_onehot, PROBE_SPLIT), "B": float(np.mean(q3_b_seeds)), "C": float(np.mean(q3_c_seeds))}
print(f"Q3: digit error: A random encoder's motion branch {q3_values['A']:.3f}, B content branch, flow losses alone {q3_values['B']:.3f} (seeds {q3_b_seeds[0]:.3f} and {q3_b_seeds[1]:.3f}), "
      f"C content branch, both objectives {q3_values['C']:.3f} (seeds {q3_c_seeds[0]:.3f} and {q3_c_seeds[1]:.3f})")
# Q5: the fast clips, read by the two MC-JEPA models of Q3 (no further training).
q5_value = float(np.mean(q5_seeds))
print(f"Q5: velocity error at 8 to 12 pixels per frame: {q5_value:.3f} (seeds {q5_seeds[0]:.3f} and {q5_seeds[1]:.3f}); at the training speeds: {q3_velocity[0]:.3f} and {q3_velocity[1]:.3f}")
print(f"    direction right: {q5_reads[0][0]:.0%} and {q5_reads[1][0]:.0%}; size read: {q5_reads[0][1]:.1f} and {q5_reads[1][1]:.1f} pixels (truth {np.abs(fast_velocity[PROBE_SPLIT[2]].cpu().numpy()).mean():.1f})")
print(f"key runs took {time.perf_counter() - started:.0f} s")
if t.cuda.is_available():
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
utils.plot_quiz_runs(q1_seeds, q2_seeds, q3_values, q4_seeds, q5_seeds, signature)
# The written key must match what these runs produced.
EDGES = {"Q1": [0.02, 0.07, 0.15, 0.3], "Q2": [0.004, 0.01, 0.05, 0.3], "Q4": [0.05, 0.2, 0.45, 0.65], "Q5": [0.005, 0.02, 0.06, 0.3]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
q3_key = Ranking.from_values(q3_values, eps=0.1).key_text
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
<details><summary>Help - how to read this figure</summary>

One panel per question: the changed run beside the run the lesson already showed. Q1: with one visible patch there is less to predict from, and the frequency is read worse, though far better than by the mismatched pairs. Q2: a loud wave that cannot be predicted doubles the error of the slow one, which is still read well.
Q3: the content branch reads the digit as well without the content objective as with it, and far better than an untrained network.
Q4: without VICReg the flow branch reads velocity as well as before, because the content objective was never what taught it. Q5: at speeds it never saw, the flow branch points the right way and reads too small.

</details>

## What this quiz tested

Whether you can say what a change to the data or the objective does before running it: what the training task needs, what prediction keeps and what it leaves out, which objective a skill comes from, and how far a skill carries beyond the data.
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
Three more members of the family, on sound, real photos and real text. None is needed for the rest of the lesson.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Sound: the same core on spectrograms

Does the core you built carry over when the patches are two-dimensional? Sound is usually a picture: a **spectrogram**, which has time along one axis and frequency along the other.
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
Our A-JEPA instance differs from the time-series one in three ways: **L2** loss, EMA at 0.996 (the paper gives no value) and a mask made of blocks that hides 40 of 64 patches (the paper's ablation also tries 75%).
And one more thing that matters most: the teacher encodes the **whole** spectrogram and we select the hidden positions of its output, just as in `masked_step`'s default.
We train it, with the same three controls as before, and read out the **pitch** of the root note (log frequency).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

au_mask = lambda n, generator: block_masks(n, generator, 40)
make_audio_patches = lambda n, generator: make_audio(n, generator)[0]
generator = t.Generator(device).manual_seed(2000)
probe_wave, audio_factors = utils.synthesise_audio(3500, generator, device)
probe_audio = log_mel_patches(probe_wave, MEL_BANK)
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
low_peak = utils.lowest_strong_peak(probe_wave)  # no network: one number per sound
print(f"no network, the lowest strong spectral peak of the first quarter second (1 number): pitch error {probe_error(low_peak, pitch, PROBE_SPLIT):.3f}")
train, _, test = PROBE_SPLIT  # no network and no line: copy the pitch of the most similar training spectrogram
nearest = t.cdist(probe_audio[test].flatten(1), probe_audio[train].flatten(1)).argmin(1).cpu().numpy()
print(f"no network, nearest neighbour among the training spectrograms: pitch error {np.mean((pitch[train][nearest] - pitch[test]) ** 2) / pitch[test].var():.4f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The collapsed twin's features have almost no spread. Why does the probe still read pitch from them about as well as from a random network?**

<details><summary>Answer</summary>

The sound instance reads pitch with error **0.003**, the shuffled-pair twin **0.172**, the collapsed twin **0.158** and the random encoder **0.178**. The collapsed twin's features have a spread of 0.002, against 0.672 for the trained encoder: it did collapse.
The probe **standardises** each feature before it fits, which blows a nearly constant vector up to unit variance and lets it read whatever tiny differences are left. It is the same effect as the time series' collapsed twin in Part 2.

Without a network, the probe on the 1,024 numbers of the raw spectrogram reads pitch with error **0.012**, and one number, the lowest strong peak in the spectrum of the first quarter second, with **0.005**.
Copying the pitch of the **most similar training spectrogram** does better than the trained encoder (the last line of the output). So training bought a **linear** read-out that the raw input doesn't give, not a reading that was out of reach.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Photo and caption: what did training add?

VL-JEPA (Chen et al., 2025) predicts the **embedding of a photo's caption** from the photo, instead of generating the caption word by word. The paper's image side is a **frozen V-JEPA 2**, a video encoder that was trained without any text, and its loss is the
**bidirectional InfoNCE**: each prediction must be closest to its own caption's embedding among all captions in the batch, and each caption to its own prediction.

Our small version uses the first 2,000 photos of the COCO Karpathy test split (1,500 to train, 500 held out, five captions each), the patch tokens of a **frozen CLIP ViT-B/32** as the image side, a frozen MiniLM sentence encoder
(plus a small trainable linear layer) for the captions, and a two-layer transformer in between. CLIP is our substitute for V-JEPA 2, and it matters: **CLIP was trained with text**, on 400 million photo and caption pairs.

The code below is given. The first call downloads the photos (about 330 MB from COCO's server), CLIP and MiniLM.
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
*Photos: COCO 16631, 201732, 404886, 461278 (credits at the end of the lesson)*
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def visual_language_views(tokens, captions, index, generator):
    """The tokens of the photos in `index`, and a random one of each photo's five caption embeddings."""
    choice = t.randint(0, captions.shape[1], (len(index),), generator=generator, device=generator.device)
    return tokens[index], captions[index, choice]


def infonce_loss(predicted, target, temperature=0.07):
    """Bidirectional InfoNCE between predictions and targets (matching rows are positives, all other rows negatives)."""
    logits = F.normalize(predicted, dim=-1) @ F.normalize(target, dim=-1).T / temperature
    labels = t.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def retrieval_accuracy(predicted, candidates, candidate_owner, true_index, k=1):
    """The fraction of queries whose top-k cosine-nearest candidates include a caption of their own photo."""
    similarity = F.normalize(predicted, dim=-1) @ F.normalize(candidates, dim=-1).T
    top = similarity.topk(k, dim=1).indices
    return (candidate_owner[top] == true_index[:, None]).any(dim=1).float().mean().item()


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

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

vl_model = train_vl_jepa(photos)
t.manual_seed(0)
vl_random = (VLEncoder().to(device).eval(), vl_model[1])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first.** The trained network reads all 50 CLIP tokens with a transformer, for 1,500 steps. You are going to replace the whole thing by **one linear map** from one CLIP token (the class token, 768 numbers) to the average of the photo's five caption embeddings, fitted in closed form in under a second, with no InfoNCE and no negatives.
Chance for top-1 retrieval among the 2,500 held-out captions is 0.002. Where will the linear map land between chance and the trained network?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `fit_linear_map`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Ridge regression with an unpenalised intercept. Given `features` `(n, d)` and `targets` `(n, k)`, centre both, solve $(X^\top X + \text{ridge}\cdot n\, I)\,W = X^\top Y$, and return a **function** that maps new features `(m, d)` to predictions `(m, k)`, adding the targets' mean back.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fit_linear_map(features: t.Tensor, targets: t.Tensor, ridge: float):
    """Closed-form ridge regression (penalty `ridge * n`, intercept not penalised). Returns a function from features to predicted targets."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    feature_mean, target_mean = features.mean(0), targets.mean(0)
    x, y = features - feature_mean, targets - target_mean
    weights = t.linalg.solve(x.T @ x + ridge * len(x) * t.eye(x.shape[1], dtype=x.dtype, device=x.device), x.T @ y)
    return lambda new: (new - feature_mean) @ weights + target_mean
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_linear_map(fit_linear_map)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`torch.linalg.solve(A, B)` solves $AW = B$. Make the identity with the same `dtype` and `device` as the features. The returned function has to subtract the **training** mean of the features.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

token = photos["tokens"][:, 0].double()  # CLIP's class token
token = (token - token[:N_TRAIN].mean(0)) / (token[:N_TRAIN].std(0) + 1e-6)
mean_caption = photos["minilm"][:N_TRAIN].double().mean(1)  # (1,500, 384): the average of each training photo's five captions
held_captions = photos["minilm"][N_TRAIN:].reshape(-1, 384).double()


def top_k(predicted, n, k=1):
    """Retrieval among the five captions of each of the last `n` photos."""
    captions = photos["minilm"][-n:].reshape(-1, 384).double()
    return retrieval_accuracy(predicted, captions, t.arange(n).repeat_interleave(utils.CAPTIONS_PER_PHOTO), t.arange(n), k)


# choose the ridge on the last 300 training photos, then fit on all 1,500
inner = {}
for ridge in [1e-3, 1e-2, 1e-1, 1.0, 10.0]:
    predict = fit_linear_map(token[: N_TRAIN - 300], mean_caption[: N_TRAIN - 300], ridge)
    captions = photos["minilm"][N_TRAIN - 300 : N_TRAIN].reshape(-1, 384).double()
    inner[ridge] = retrieval_accuracy(predict(token[N_TRAIN - 300 : N_TRAIN]), captions, t.arange(300).repeat_interleave(utils.CAPTIONS_PER_PHOTO), t.arange(300))
predict = fit_linear_map(token[:N_TRAIN], mean_caption, max(inner, key=inner.get))
linear_prediction = predict(token[N_TRAIN:])

vl_rows = [
    {"reader of CLIP's features": "untrained network", "top-1": evaluate_retrieval(photos, *vl_random), "top-5": evaluate_retrieval(photos, *vl_random, k=5)},
    {"reader of CLIP's features": "VL-JEPA (transformer, InfoNCE)", "top-1": evaluate_retrieval(photos, *vl_model), "top-5": evaluate_retrieval(photos, *vl_model, k=5)},
    {"reader of CLIP's features": "one linear map, closed form", "top-1": top_k(linear_prediction, 500), "top-5": top_k(linear_prediction, 500, 5)},
    {"reader of CLIP's features": "CLIP's own text tower (zero-shot)", "top-1": clip_zero_shot(photos), "top-5": clip_zero_shot(photos, 5)},
]
display(pd.DataFrame(vl_rows).set_index("reader of CLIP's features").round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**A transformer trained for 1,500 steps and one linear map, on the same frozen features. What did training add?**

<details><summary>Answer</summary>

The trained VL-JEPA retrieves one of a held-out photo's captions at rank 1 for **46.6%** of the photos (79.0% in the top five). **One linear map does as well**: 46.2% (73.8%).
At this scale, the transformer, the InfoNCE loss and its negatives add nothing at rank 1 over a least-squares fit, and about five points in the top five.

So the thing doing the work is the frozen image side. CLIP was trained to put photos and captions into matching spaces, so a linear map is enough to get from its features to a sentence encoder's. The paper's frozen V-JEPA 2 never saw any text, and whether a linear map would do as well from *those* features is a question this experiment cannot answer.
(CLIP's own text tower, trained together with its image side, does much better: 76.2%.)

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_retrieved_captions(photos, vl_model, device)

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
*Photos: COCO 16631, 201732, 404886, 461278 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Each panel shows the three captions the trained network's prediction is closest to among the 2,500; `OWN` marks a caption written for that photo.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Language: an embedding term next to next-token prediction

LLM-JEPA (Huang, LeCun and Balestriero, 2025) fine-tunes a language model on pairs of **views** of the same thing, such as a description and its code, and adds one term to the next-token loss:

$$L \;=\; L_{\text{next token}} \;+\; \lambda \cdot d\big(\operatorname{Pred}(\operatorname{Enc}(\text{Text})),\ \operatorname{Enc}(\text{Code})\big)$$

$\operatorname{Enc}$ is the last-layer hidden state of the last token, $\operatorname{Pred}$ appends a predictor token to the text first (the same model, the same weights), and $d$ is a cosine distance. There is no EMA teacher and no stop-gradient.

Our task: a description like *A line that ends with the word "box", then three digits* paired with its regular expression, `box\d{3}$`. GPT-2 (124M) is fine-tuned on 300 pairs and tested on 300 others. A hit is an exact match. All 600 regular expressions are different, so picking the right one of the 300 test expressions by chance has probability 1/300.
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
### Exercise - implement `llm_jepa_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The rest is given: loading GPT-2, the two views, the fine-tuning loop and the evaluation. **Nothing here runs by default**: a fine-tuning takes a few minutes on a GPU and the download is about 0.5 GB.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from transformers import AutoModelForCausalLM, AutoTokenizer

PRED_TOKEN = "<pred>"


def text_views(pairs, k_pred, pred_token):
    """(text views with `k_pred` predictor tokens appended, code views) for a list of (description, regex) pairs."""
    return [description + " =>" + pred_token * k_pred for description, regex in pairs], [regex for description, regex in pairs]


def last_token_embedding(hidden, attention_mask):
    """The hidden state at the last non-padding token of each (right-padded) sequence."""
    last = attention_mask.sum(dim=1) - 1
    return hidden[t.arange(len(hidden)), last]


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


def try_llm_jepa(jepa_weight: float, seed: int = 0, **choices) -> dict:
    """Fine-tune one GPT-2 and evaluate it. `choices` are the other arguments of `train_llm_jepa` (`shuffled_pairs=True`, `lm_weight=0.0`, `epochs=...`)."""
    model, tokenizer = train_llm_jepa(jepa_weight, seed, **choices)
    result = evaluate_llm(model, tokenizer)
    print(f"exact matches {int(result['hits'].sum())} of 300; regex retrieval from the description's embedding {result['regex retrieval']:.3f}")
    return result

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
To run one yourself, pick a row of the table below and call, for example, the matched or the mismatched pairs at a large weight:

```python
result = try_llm_jepa(100.0)
result = try_llm_jepa(100.0, shuffled_pairs=True)
```

**Make a prediction first.** Will the embedding term at weight 1 help GPT-2 write the regular expression? What about at weight 100? Then read the stored results of these fine-tunings (8 epochs each):
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

stored_llm = pd.DataFrame(
    [("next-token loss only", 0, "215"), ("+ JEPA term, weight 1", 1, "215"), ("+ JEPA term, weight 1, mismatched pairs", 1, "213"),
     ("+ JEPA term, weight 100 (two seeds)", 100, "116, 81"), ("+ JEPA term, weight 100, mismatched pairs (two seeds)", 100, "117, 93"),
     ("JEPA term only, no next-token loss", 1, "0"), ("GPT-2 before fine-tuning", 0, "0")],
    columns=["model", "weight of the term", "exact matches of 300"],
).set_index("model")
display(stored_llm)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Is the embedding term doing anything through what it says, or only through its size?**

<details><summary>Answer</summary>

**At weight 1 we see no effect:** 215 exact matches of 300 with and without the term. That is one seed each, so it is inconclusive, not proof of no effect.

**At weight 100 it does harm**, and about as much when the term points at *another* description's regular expression, so the damage comes mostly from the size of the term rather than from what it says.

**The "JEPA term only" row is not a finding about collapse.** With no next-token loss nothing ever trains the model to write anything after the arrow, so we expect no matches, and it wrote none, like GPT-2 before fine-tuning.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

Three small instances: two built on your `JEPACore` (time series, and sound in the Bonus) and one with its own code (video). Each shows that its recipe learns something readable in its world. They don't show:

- **That these are the published models.** Our encoders have well under a million trained parameters and none of them saw more than a few thousand examples.
  A probe error of 0.01 on a two-wave world says that the mechanism works, not how well TS-JEPA does on real series.
- **That the papers' recipes were followed.** We took the teacher update, the distance and the mask from each source, with the adaptations the Part 1 table names.
  We didn't reproduce their architectures, data, schedules or benchmarks, and we didn't train any of them for long enough to compare numbers with the papers.
- **That a network was needed.** In every world here a simple reading of the input does about as well as, or not far behind, the trained encoder. What training did without labels is *find* the factor, not reach an accuracy nothing else can.
- **That a probe means "used".** A linear probe finds what a linear map can read.
  The collapsed twin shows that a probe's answer can depend on the scale of the features, and the random encoder shows that it can be low because the *architecture* already carries the factor.
- **Much about other seeds.** The paired table is one seed per encoder. The map, the levers and the quiz use more than one, and show how much to trust differences of a given size.
- **That trained models at full size behave the same way.** We have not checked whether a large JEPA keeps the louder of two structures, or whether a shortcut like yours hides in a video benchmark. [14.2] works with a trained V-JEPA 2, where you can ask.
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
- **A-JEPA and Audio-JEPA are different papers.** A-JEPA (Fei et al., [2311.15830](https://arxiv.org/abs/2311.15830)) uses block masks that move from I-JEPA's random blocks to time-frequency ones. Audio-JEPA (Tuncay et al.) masks patches at random.  In both, the teacher reads the whole spectrogram, which is the default contract of Part 2's `masked_step`.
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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Photo credits</summary>

The photos come from [COCO](https://cocodataset.org), which collected them on Flickr and recorded their licences. Title and author are from the photo's Flickr page, read in December 2026.

| COCO photo | Title and author | Licence, as recorded by COCO | Shown in |
|---|---|---|---|
| 16631 | [image file](https://farm3.staticflickr.com/2597/3751652551_ba12083d13_z.jpg), author not recorded (page no longer available) | [CC BY-NC-ND 2.0](https://creativecommons.org/licenses/by-nc-nd/2.0/) | photos with their captions; the captions the network retrieves |
| 201732 | [image file](https://farm1.staticflickr.com/25/44927440_42e2e35a60_z.jpg), author not recorded (page only visible after a login) | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | photos with their captions; the captions the network retrieves |
| 404886 | [Giraffe Meal Time](https://www.flickr.com/photos/verismovita/4270478797/) by Amanda Scheliga | [CC BY-NC-ND 2.0](https://creativecommons.org/licenses/by-nc-nd/2.0/) | photos with their captions; the captions the network retrieves |
| 461278 | [Garden Bench](https://www.flickr.com/photos/welsnet/3401414919/) by WELS net | [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/) | photos with their captions; the captions the network retrieves |

**What we changed:**

- Photos with their captions: nothing, only made smaller; the captions are written above the photo.
- The captions the network retrieves: nothing, only made smaller; the captions are written above the photo.

NonCommercial: 16631, 201732, 404886, 461278 may not be used commercially, edited or not.

</details>
'''
