# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "The Answer Key in Fourier Space", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "Train, Save, Reload", "icon": "2-circle-fill", "subtitle": "(30%)"},
    {"title": "Dig Through the Checkpoints", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(20%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [17.1] Grokking and Checkpoint Archaeology on Modular Addition
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-15-2.png" width="350">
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
Train a one-layer transformer to add two numbers modulo 113, but show it only 30% of the addition table. By step 200 it is right on 100% of the pairs it has seen. On the other 70% it starts at chance and is still below 20% thousands of steps later.
Then, with nothing changed in the data or the optimiser, its held-out accuracy jumps to 100%: at step 4,800 for seed 0, 5,800 for seed 1 and 8,000 for seed 2. This is **grokking** (Power et al., 2022).

This section asks an archaeological question about it. In 1.5.2 you took apart a model that had already finished grokking and found the Fourier circuit inside it. When did that circuit grow? If it appeared only at the jump, the flat test curve was hiding nothing.
If it grew steadily under the flat curve, then the curve was the wrong thing to watch. We'll save a checkpoint every 100 steps, reload each one, and measure the circuit directly.

**Make a prediction first:** will the Fourier circuit appear before the held-out accuracy moves, or after?

In this section you will:

- build the exact addition table and its Fourier signature, the answer key that everything later is measured against;
- train the 1.5.2 model yourself on a 30% split, save its checkpoints, and watch it grok, with a frozen rule that says what counts;
- measure the circuit's progress with the restricted and excluded loss, and find the step at which the key frequencies appear relative to the test curve;
- check all of it against controls that should not grok: no weight decay, and shuffled labels.

The model is the one from 1.5.2, trained here from scratch. It is small enough that a run takes about half a minute on a GPU, so by the end you will have trained a dozen of them.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.5.2] Grokking & Modular Arithmetic, [0.3] Optimization and [1.1] Transformers from Scratch.

[1.5.2] shows the Fourier circuit this section looks for, and [0.3] explains why AdamW's weight decay matters here: it is the force that drives grokking.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ The Answer Key in Fourier Space

You'll write down the exact addition table and find where all of its structure lives in Fourier space: on a handful of modes. This is the yardstick for every learned model later.

> ##### Learning Objectives
>
> - Build the table (a + b) mod p, and the logits of a model that is perfectly confident in it
> - Build the mask of Fourier modes that addition uses, and a same-size random mask that it doesn't
> - Measure how much of a table's power sits inside a mask, and see why you must centre the logits first

### 2️⃣ Train, Save, Reload

You'll split the table, train the 1.5.2 model on 30% of it with a frozen protocol, save a checkpoint every 100 steps and reload them before measuring anything. You'll write the rule that says when a run has grokked, and train it on three seeds and two controls.

> ##### Learning Objectives
>
> - Split the pairs so that the held-out pairs can't leak into training, whatever else runs in the same session
> - Write a full-batch training loop that keeps a copy of the weights at every checkpoint
> - Turn "it suddenly generalised" into a rule you can apply to a curve, and test it on curves where it must say no
> - Compare a run that groks with runs that shouldn't: no weight decay, and shuffled labels

### 3️⃣ Dig Through the Checkpoints

You'll find the key frequencies in the final embedding, then measure how much of each checkpoint's behaviour lives in them: the restricted loss (only those frequencies) and the excluded loss (everything but them).

> ##### Learning Objectives
>
> - Find a model's key frequencies from the Fourier norms of its token embedding
> - Project logits onto a set of Fourier modes and remove them, and measure the loss each way
> - Read the training curves and the progress measures together, and say when the circuit formed relative to the test curve
> - Explain why the key frequencies must be chosen once, on the final checkpoint

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. Each changes one thing in the run you made, and you predict the result before you see it.

> ##### Learning Objectives
>
> - Predict how the data fraction, weight decay and modulus change the grokking step
> - Name the result of this lesson that your prediction rests on
> - Find the place where your picture of grokking breaks

### ☆ Bonus

What this lesson doesn't show, a fixed softmax to try, a longer run to look for what happens after grokking, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The tests run on a CPU in seconds. Each training run is 12,000 full-batch steps of a model with 0.23 million parameters: about 28 seconds on an NVIDIA RTX 5090 Laptop GPU, and much slower on a CPU, where we recommend skipping the quiz runs.
A full run of the notebook, quiz included, took 8 minutes 15 seconds on that GPU with a peak of 1.9 GiB of GPU memory. Nothing is downloaded. The checkpoints (about 100 MB per run) are written to your system's temporary folder.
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

import math
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from IPython.display import display
from jaxtyping import Bool, Float, Int
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("cuda" if t.cuda.is_available() else "cpu")
t.set_float32_matmul_precision("high")

# Make sure exercises are in the path
chapter = "chapter17_training_dynamics"
section = "part1_checkpoint_archaeology"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part1_checkpoint_archaeology.tests as tests
import part1_checkpoint_archaeology.utils as utils
from part1_checkpoint_archaeology.utils import GrokNet, tokens_from_pairs

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ The Answer Key in Fourier Space
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What the table looks like to a Fourier transform

Addition mod p is a table: row a, column b, entry (a + b) mod p. Every row is the row above it, shifted one place to the left. Tables with that kind of symmetry are written compactly in Fourier space.
A function of a single variable that repeats every p steps is a sum of cosines and sines of frequency k = 1, 2, ..., and a table that depends only on a + b is a sum of cos(2πk(a + b)/p) and sin(2πk(a + b)/p), one pair for each frequency k.
That is what the 1.5.2 model found: it computes cos and sin of each key frequency for a and for b, combines them with the angle-addition formulas into cos(k(a + b)) and sin(k(a + b)), and reads off the answer c.

Think of the model's output as a cube of logits, `logits[a, b, c]`: the score it gives to the answer c on the input (a, b). A model that is certain of the right answer has a big logit at c = a + b and a small one everywhere else.
Take the 3-D discrete Fourier transform of that cube. A function of c − a − b is only big on the modes (k_a, k_b, k_c) with k_a = k_b = −k_c: for each of the p − 1 non-zero frequencies, exactly one mode.
We'll call those the **legal modes** and measure everything by the fraction of a table's power that sits on them.

Go deeper: [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) says what a spectrum keeps and what it hides.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the exact table

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Write two functions.

`make_modular_addition_dataset(p)` returns `pairs` of shape `(p * p, 2)`, every pair `(a, b)` in row-major order (a changes slowest), and `labels` of shape `(p * p,)` holding `(a + b) % p`.

`exact_addition_logits(p, correct=5.0, incorrect=-5.0)` returns the logits of a model that is certain of the answer on every pair: shape `(p * p, p)`, equal to `correct` at the right answer and `incorrect` everywhere else.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_modular_addition_dataset(p: int) -> tuple[Int[Tensor, "pair 2"], Int[Tensor, "pair"]]:
    """Every pair (a, b) with a, b in range(p), in row-major order, and the label (a + b) % p."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    a = t.arange(p).repeat_interleave(p)
    b = t.arange(p).repeat(p)
    return t.stack([a, b], dim=1), (a + b) % p
    # END SOLUTION


def exact_addition_logits(p: int, correct: float = 5.0, incorrect: float = -5.0) -> Float[Tensor, "pair p"]:
    """The logits of a model that is certain of (a + b) % p on every pair."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    _, labels = make_modular_addition_dataset(p)
    logits = t.full((p * p, p), incorrect)
    logits[t.arange(p * p), labels] = correct
    return logits
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_make_modular_addition_dataset(make_modular_addition_dataset)
    tests.test_exact_addition_logits(exact_addition_logits, make_modular_addition_dataset)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.arange(p).repeat_interleave(p)` gives `0, 0, ..., 1, 1, ...` (the first number of each pair) and `t.arange(p).repeat(p)` gives `0, 1, ..., 0, 1, ...`. For the logits, index with `logits[t.arange(p * p), labels]`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the legal modes, and a random mask to compare them with

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

A mask is a boolean tensor of shape `(p, p, p)` that is `True` on the Fourier modes `(k_a, k_b, k_c)` it keeps.

`addition_fourier_mask(p, freqs=None)` keeps the legal modes: `k_a = k_b = (-k_c) % p`. With `freqs=None`, that is one mode for each non-zero `k_c`, `p - 1` in all.
With a list of frequencies `f` in `1, ..., (p - 1) // 2`, keep only the modes whose frequency is `f` or `p - f` (so the sine and cosine of each `f` both survive).
The mode `(0, 0, 0)` is never kept: it is the mean of the cube, and says nothing about which answer is right.

`random_fourier_mask(p, seed)` keeps the same number of modes as the full legal mask, but none of the legal ones.
A real-valued cube has a Fourier transform with `F[-k] = conj(F[k])`, so a mask that keeps `(k_a, k_b, k_c)` must also keep `(-k_a, -k_b, -k_c)`: draw modes in such pairs, using a `torch.Generator` seeded with `seed`, and reject the mode `(0, 0, 0)` and the legal ones.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def addition_fourier_mask(p: int, freqs: list[int] | None = None) -> Bool[Tensor, "ka kb kc"]:
    """The legal modes k_a = k_b = -k_c (mod p), for every non-zero k_c or only for the frequencies in `freqs` (and their negatives)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mask = t.zeros((p, p, p), dtype=t.bool)
    wanted = range(1, p) if freqs is None else [k for f in freqs for k in (f, p - f)]
    for k_c in wanted:
        mask[(-k_c) % p, (-k_c) % p, k_c] = True
    return mask
    # END SOLUTION


def random_fourier_mask(p: int, seed: int = 0) -> Bool[Tensor, "ka kb kc"]:
    """As many modes as the full legal mask, in conjugate pairs, none of them legal."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    legal = addition_fourier_mask(p)
    generator = t.Generator().manual_seed(seed)
    mask = t.zeros_like(legal)
    while int(mask.sum()) < int(legal.sum()):
        mode = t.randint(0, p, (3,), generator=generator).tolist()
        mirror = [(-k) % p for k in mode]
        if mode == [0, 0, 0] or legal[tuple(mode)] or legal[tuple(mirror)]:
            continue
        mask[tuple(mode)] = True
        mask[tuple(mirror)] = True
    return mask
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_addition_fourier_mask(addition_fourier_mask)
    tests.test_random_fourier_mask(random_fourier_mask, addition_fourier_mask)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For the legal mask, loop over `k_c` and set `mask[(-k_c) % p, (-k_c) % p, k_c] = True`. For the random one, keep a running count and stop at `legal.sum()`: a conjugate pair adds two modes, because no mode other than `(0, 0, 0)` is its own mirror when p is odd.
The legal modes come in mirror pairs too, so a draw that isn't legal has a mirror that isn't legal either.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the share of a table's power in a mask

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `fourier_power_fraction(logits, mask, p)`: the fraction of the logit cube's Fourier power that sits on the masked modes.

1. Reshape the `(p * p, p)` logits into a cube `[a, b, c]`. Raise a `ValueError` mentioning the shape if they are the wrong size.
2. **Centre** it: subtract its mean over `c`, separately for every `(a, b)`. A constant added to all of one input's logits doesn't change a single probability, so it must not count as structure.
3. Take `t.fft.fftn` over all three axes, square the magnitudes, and return the power on the mask divided by the total power (0.0 if the total is zero).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fourier_power_fraction(logits: Float[Tensor, "pair p"], mask: Bool[Tensor, "ka kb kc"], p: int) -> float:
    """The fraction of the centred logit cube's 3-D Fourier power that sits on the modes in `mask`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if tuple(logits.shape) != (p * p, p):
        raise ValueError(f"logits must have shape {(p * p, p)}, got {tuple(logits.shape)}")
    cube = logits.float().reshape(p, p, p)
    cube = cube - cube.mean(dim=-1, keepdim=True)
    power = t.fft.fftn(cube, dim=(0, 1, 2)).abs().square()
    total = power.sum()
    return 0.0 if total == 0 else float(power[mask.to(power.device)].sum() / total)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_fourier_power_fraction(fourier_power_fraction, addition_fourier_mask, random_fourier_mask, exact_addition_logits)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`cube - cube.mean(dim=-1, keepdim=True)` centres over `c`. `t.fft.fftn(cube, dim=(0, 1, 2)).abs().square()` is the power, and `power[mask].sum()` adds up the masked modes.
</details>

<details>
<summary>Help - the fraction of the exact table is below 1.</summary>

You probably forgot the centring. The raw table has a constant in each `(a, b)` slice, and that constant lands on the mode `(0, 0, 0)`, which is not legal.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** what share of the exact table's power sits on the 112 legal modes? What share would a random set of 112 modes catch?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

P = 113
exact_logits = exact_addition_logits(P)
legal_mask, random_mask = addition_fourier_mask(P), random_fourier_mask(P, seed=0)
print(f"legal modes: {int(legal_mask.sum())}, random modes: {int(random_mask.sum())}")
print(f"power on the legal modes:  {fourier_power_fraction(exact_logits, legal_mask, P):.4f}")
print(f"power on the random modes: {fourier_power_fraction(exact_logits, random_mask, P):.4f}")
power_cube = t.fft.fftn(exact_logits.reshape(P, P, P) - exact_logits.reshape(P, P, P).mean(-1, keepdim=True), dim=(0, 1, 2)).abs().square()
utils.show_addition_table(P, power_cube)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/addition_table.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">legal modes: 112, random modes: 112
power on the legal modes:  1.0000
power on the random modes: 0.0000</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

All of the exact table's power sits on 112 modes out of 1.4 million, and a random set of 112 modes catches none of it. The right-hand picture shows one slice of the spectrum: a single bright pixel, at `k_a = k_b = 1` for `k_c = -1`.
This is why the measure is a good yardstick. A model that has learned addition by some other route (a lookup table, say) has power elsewhere, and its fraction falls below 1.
</details>

## Summary of 1️⃣

- The table (a + b) mod p, as logits, has all of its power on the p − 1 legal modes `k_a = k_b = -k_c`, and none on a random set of the same size.
- You must centre the logits over the answer axis first, because a constant per input isn't structure.
- The next two parts train a model and watch this fraction, and its pieces, change.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Train, Save, Reload
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The organism, and a protocol we write down first

The model is the one you took apart in 1.5.2: one transformer layer with four attention heads, a 512-unit ReLU MLP, no LayerNorm, and a 128-dimensional residual stream. It reads the three tokens `a`, `b` and `=` and predicts the answer at the `=`.
`GrokNet` in `utils.py` is that model; it has 0.23 million parameters. The data is the table of all 113 x 113 = 12,769 pairs, split once, at random, into 30% for training (3,831 pairs) and 70% held out (8,938 pairs).
The optimiser is AdamW with a learning rate of 1e-3, a weight decay of 1.0 and betas (0.9, 0.98), on the whole training set at every step.

Two details matter for what follows. **Weight decay of 1.0 is very large**: it pulls every weight towards zero all the time, and a network can only hold on to what is worth its cost. A lookup table for 3,831 pairs is costly. A Fourier circuit that works for all 12,769 is cheap.
That tug-of-war is the standard explanation of grokking, and it predicts that the weight decay and the share of the data are the knobs that matter. The quiz tests exactly that. Go deeper:
[0.3 Optimisation](../../../chapter0_fundamentals/exercises/part3_optimization/0.3_Optimization_exercises.ipynb) on what AdamW's decay does.

Second, **grokking is easy to see after the fact and easy to fool yourself about**. Before any run, we write down the protocol and the rule for what counts as grokking, and we keep to it whatever the runs show.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

PLAN = dict(
    p=113,
    train_fraction=0.3,
    split_seed=0,
    lr=1e-3,
    weight_decay=1.0,
    betas=(0.9, 0.98),
    steps=12_000,
    checkpoint_every=100,
    seeds=(0, 1, 2),
    n_key_frequencies=5,  # chosen once, on the final checkpoint
    # the rule for "grokked": train accuracy >= 0.99 at step t1, held-out accuracy >= 0.95 first at t2 >= t1 + min_gap, in >= min_seeds seeds
    train_threshold=0.99,
    test_threshold=0.95,
    min_gap=1000,
    min_seeds=2,
)
# If the main recipe doesn't grok under this rule, we report that as the result, with weight decay 0 as the comparison. We don't tune after seeing it.


@dataclass(frozen=True)
class TrainConfig:
    """Everything that defines one training run."""

    p: int = PLAN["p"]
    train_fraction: float = PLAN["train_fraction"]
    split_seed: int = PLAN["split_seed"]
    seed: int = 0
    lr: float = PLAN["lr"]
    weight_decay: float = PLAN["weight_decay"]
    betas: tuple[float, float] = PLAN["betas"]
    steps: int = PLAN["steps"]
    checkpoint_every: int = PLAN["checkpoint_every"]
    shuffle_labels: bool = False  # the control: train on labels that carry no information
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - split the pairs

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Write `train_test_split(p, train_fraction, seed)`, which returns `(train_idx, test_idx)`: indices into the `p * p` pairs of `make_modular_addition_dataset`.

Draw a permutation of `range(p * p)` with `t.randperm` and a **local** `t.Generator` seeded with `seed`, take the first `round(train_fraction * p * p)` of it for training and the rest for testing.
The generator matters: if the split used the global random state, then anything that ran before it, such as another model's initialisation, would change which pairs are held out.
Two runs that differ in their seed must still be tested on the same pairs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_test_split(p: int, train_fraction: float, seed: int) -> tuple[Int[Tensor, "train"], Int[Tensor, "test"]]:
    """Indices of the training pairs and of the held-out pairs, disjoint and fixed by `seed` alone."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    permutation = t.randperm(p * p, generator=t.Generator().manual_seed(seed))
    n_train = round(train_fraction * p * p)
    return permutation[:n_train], permutation[n_train:]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_train_test_split(train_test_split)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.randperm(p * p, generator=t.Generator().manual_seed(seed))`, then slice it at `round(train_fraction * p * p)`.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def training_data(config: TrainConfig, device: t.device | str = device):
    """Tokens and labels of the training and the held-out pairs. With `shuffle_labels`, the training labels are permuted among the training pairs."""
    pairs, labels = make_modular_addition_dataset(config.p)
    train_idx, test_idx = train_test_split(config.p, config.train_fraction, config.split_seed)
    tokens = tokens_from_pairs(pairs, config.p)
    train_labels = labels[train_idx]
    if config.shuffle_labels:
        train_labels = train_labels[t.randperm(len(train_labels), generator=t.Generator().manual_seed(config.split_seed + 1))]
    return tokens[train_idx].to(device), train_labels.to(device), tokens[test_idx].to(device), labels[test_idx].to(device)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - train and keep every checkpoint

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Write `train_and_checkpoint(config, device)`. It trains a fresh `GrokNet` on the training pairs from `training_data(config, device)`, on **the whole training set at every step** (full batch), and returns every saved state.

- Set the seed with `t.manual_seed(config.seed)` just before you build `GrokNet(config.p, config.d_model, config.n_heads, config.d_mlp)`, so that a seed fixes the initial weights.
- The optimiser is `t.optim.AdamW` with `lr`, `weight_decay` and `betas` from the config; the loss is `F.cross_entropy`.
- Save the parameters at step 0 (before any update) and then after every `config.checkpoint_every` steps, up to and including step `config.steps`. Each save is a **copy**: `{name: param.detach().clone()}`.
- Return a dict from parameter name to a tensor stacked over the saves, so `result["W_E"]` has shape `(n_checkpoints, p + 1, d_model)`.

Don't call `.item()` or `.cpu()` inside the loop: each one forces the GPU to finish before the next step is queued, and it would make a 12,000-step run several times slower.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_and_checkpoint(config: TrainConfig, device: t.device | str = device) -> dict[str, Tensor]:
    """Train on the training pairs, full batch, and return the parameters at every checkpoint, stacked: name -> (n_checkpoints, *shape)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x_train, y_train, _, _ = training_data(config, device)
    t.manual_seed(config.seed)
    model = GrokNet(config.p, config.d_model, config.n_heads, config.d_mlp).to(device)
    optimizer = t.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay, betas=config.betas)
    saved = []
    for step in range(config.steps + 1):
        if step % config.checkpoint_every == 0:
            saved.append({name: param.detach().clone() for name, param in model.named_parameters()})
        if step == config.steps:
            break
        loss = F.cross_entropy(model(x_train), y_train)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return {name: t.stack([state[name] for state in saved]) for name in saved[0]}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_train_and_checkpoint(train_and_checkpoint, TrainConfig, GrokNet, make_modular_addition_dataset, train_test_split)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The loop is the one from 0.3, with the whole training set as the batch. Take the copy *before* the update at a checkpoint step, so that step 0 is the initial weights, and stop after saving step `config.steps` rather than doing one update too many.
`t.stack([state[name] for state in saved])` turns a list of per-checkpoint dicts into one tensor per parameter.
</details>

<details>
<summary>Help - every checkpoint is the same.</summary>

`model.state_dict()` and `param.detach()` share memory with the live parameters, and the optimiser updates them in place, so a save without `.clone()` changes after the fact: at the end, every "checkpoint" holds the final weights.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the grokking rule

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `grokking_step(steps, train_acc, test_acc, train_threshold, test_threshold, min_gap)`, the rule from `PLAN` for one run. Let `t1` be the first checkpoint step with training accuracy `>= train_threshold`, and `t2` the first with held-out accuracy `>= test_threshold`.
Return `t2` if both exist and `t2 >= t1 + min_gap`, and `None` otherwise. Three different things must give `None`: a run that never fits its training pairs, a run that never generalises, and a run that fits and generalises together (no delay is no grokking: that is ordinary learning).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def grokking_step(
    steps: Int[Tensor, "n"],
    train_acc: Float[Tensor, "n"],
    test_acc: Float[Tensor, "n"],
    train_threshold: float = PLAN["train_threshold"],
    test_threshold: float = PLAN["test_threshold"],
    min_gap: int = PLAN["min_gap"],
) -> int | None:
    """The step at which held-out accuracy first reaches `test_threshold`, if the training pairs were fitted at least `min_gap` steps earlier; otherwise None."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    fitted = (train_acc >= train_threshold).nonzero()
    generalised = (test_acc >= test_threshold).nonzero()
    if len(fitted) == 0 or len(generalised) == 0:
        return None
    first_fit, first_generalised = int(steps[fitted[0, 0]]), int(steps[generalised[0, 0]])
    return first_generalised if first_generalised >= first_fit + min_gap else None
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_grokking_step(grokking_step)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`(acc >= threshold).nonzero()` lists the checkpoints that pass; `[0, 0]` is the first. Look up its step in `steps`, and compare the two steps with `min_gap`.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

CHECKPOINT_DIR = Path(tempfile.gettempdir()) / "arena_17_1_checkpoints"


@dataclass
class Run:
    """One finished run: its config, its checkpoints (reloaded from disk), the metrics measured on them, and the wall time of the training."""

    config: TrainConfig
    checkpoints: dict[str, Tensor]
    steps: Tensor
    history: dict[str, Tensor]
    seconds: float


@t.no_grad()
def measure_checkpoints(checkpoints: dict[str, Tensor], config: TrainConfig, device: t.device | str = device) -> dict[str, Tensor]:
    """Loss and accuracy on the training pairs and on the held-out pairs, for every checkpoint. Each state is loaded into a fresh model."""
    x_train, y_train, x_test, y_test = training_data(config, device)
    model = GrokNet(config.p, config.d_model, config.n_heads, config.d_mlp).to(device)
    rows = []
    for i in range(len(checkpoints["W_E"])):
        model.load_state_dict({name: tensor[i] for name, tensor in checkpoints.items()}, strict=False)
        train_logits, test_logits = model(x_train), model(x_test)
        rows.append(
            t.stack(
                [
                    F.cross_entropy(train_logits, y_train),
                    (train_logits.argmax(-1) == y_train).float().mean(),
                    F.cross_entropy(test_logits, y_test),
                    (test_logits.argmax(-1) == y_test).float().mean(),
                ]
            )
        )
    table = t.stack(rows).cpu()
    return {"train_loss": table[:, 0], "train_acc": table[:, 1], "test_loss": table[:, 2], "test_acc": table[:, 3]}


def run_and_measure(config: TrainConfig, name: str, keep: bool = True) -> Run:
    """Train, write the checkpoints to disk, **reload them**, and measure the reloaded ones. Nothing is measured on the live model."""
    start = time.time()
    saved = train_and_checkpoint(config, device)
    if device.type == "cuda":
        t.cuda.synchronize()
    seconds = time.time() - start
    path = CHECKPOINT_DIR / f"{name}.pt"
    utils.save_checkpoints(saved, path)
    del saved
    checkpoints = utils.load_checkpoints(path, device)
    if not keep:
        path.unlink()
    steps = t.arange(len(checkpoints["W_E"])) * config.checkpoint_every
    return Run(config, checkpoints, steps, measure_checkpoints(checkpoints, config), seconds)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** we'll train the main recipe on seed 0, with the held-out pairs measured at every checkpoint. Sketch, on paper, train accuracy and held-out accuracy against step, from 0 to 12,000. When does each reach 100%?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

main_runs = [run_and_measure(TrainConfig(seed=seed), f"main_seed{seed}") for seed in tqdm(PLAN["seeds"], desc="main recipe, 3 seeds")]
run0 = main_runs[0]
grok_steps = [grokking_step(run.steps, run.history["train_acc"], run.history["test_acc"]) for run in main_runs]
fit_steps = [int(run.steps[(run.history["train_acc"] >= PLAN["train_threshold"]).nonzero()[0, 0]]) for run in main_runs]
for seed, run, fit, grok in zip(PLAN["seeds"], main_runs, fit_steps, grok_steps):
    print(f"seed {seed}: train accuracy >= 0.99 at step {fit}, held-out accuracy >= 0.95 at step {grok}, final held-out accuracy {float(run.history['test_acc'][-1]):.3f}   ({run.seconds:.0f} s)")
print(f"rule holds in {sum(g is not None for g in grok_steps)} of {len(grok_steps)} seeds (needs {PLAN['min_seeds']})")
utils.plot_run(run0.steps, run0.history, grok_steps[0], "seed 0")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/main_run.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">seed 0: train accuracy &gt;= 0.99 at step 200, held-out accuracy &gt;= 0.95 at step 4800, final held-out accuracy 1.000   (28 s)
seed 1: train accuracy &gt;= 0.99 at step 200, held-out accuracy &gt;= 0.95 at step 5800, final held-out accuracy 1.000   (28 s)
seed 2: train accuracy &gt;= 0.99 at step 200, held-out accuracy &gt;= 0.95 at step 8000, final held-out accuracy 1.000   (28 s)
rule holds in 3 of 3 seeds (needs 2)</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

The training pairs are fitted by step 200, long before anything else happens, and from there to the jump the held-out accuracy creeps from 0.01 to 0.2 over thousands of steps.
The held-out *loss* sits between 10 and 25 for the first 3,500 steps, far above the 4.7 of chance (`log 113`): the model is confidently wrong on pairs it hasn't seen, and the more it memorises, the more wrong it is.
Then both curves bend within a few hundred steps of each other. Seeds 1 and 2 do the same later: seed 0 passes 0.95 at step 4,800, seed 1 at 5,800 and seed 2 at 8,000. The jump isn't at a fixed step, and the seed matters by thousands of steps.

On the right, the training loss is essentially zero (about 1e-7) and keeps coming back up in short spikes before falling again. That is a feature of this recipe, not of the framework: with a weight decay this large, the optimiser repeatedly gets ahead of itself and has to recover.
</details>

Now the controls, which differ from the main recipe in one thing each. **No weight decay** (`weight_decay=0`) removes the force that prefers the cheap circuit.
**Shuffled labels** keep the weight decay and the data, but break the link between a pair and its answer, so no rule exists to find: the model can only memorise.
Neither should grok. If either did, we would be measuring something other than what we think.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

control_runs = {
    "weight decay 0": run_and_measure(TrainConfig(weight_decay=0.0), "control_wd0"),
    "shuffled labels": run_and_measure(TrainConfig(shuffle_labels=True), "control_shuffled"),
}
for name, run in control_runs.items():
    grok = grokking_step(run.steps, run.history["train_acc"], run.history["test_acc"])
    print(f"{name:<16} train accuracy {float(run.history['train_acc'][-1]):.3f}, held-out accuracy {float(run.history['test_acc'][-1]):.3f}, grokking step: {grok}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">weight decay 0   train accuracy 1.000, held-out accuracy 0.031, grokking step: None
shuffled labels  train accuracy 1.000, held-out accuracy 0.007, grokking step: None</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

Both controls fit their 3,831 training pairs perfectly (train accuracy 1.000) and learn nothing that transfers: held-out accuracy ends at 0.031 without weight decay and at 0.007 with shuffled labels. Shuffled labels sit at chance (1/113 = 0.009) by construction, because there is nothing to find.
The no-weight-decay run is the interesting one: it has real labels and the same data, and still memorises. It has no reason to prefer the cheap circuit over the lookup table, and it keeps the table. Part 3 shows what their embeddings look like.
</details>

## Summary of 2️⃣

- You split the pairs once and for all, trained the 1.5.2 model full batch, and kept a copy of the weights every 100 steps, which you reloaded before measuring anything.
- A frozen rule says what grokking is: a run fits its training pairs, and held-out accuracy reaches 0.95 at least 1,000 steps later, in at least two of three seeds.
- The main recipe meets the rule, and the two controls, with no weight decay and with shuffled labels, don't.
- What it doesn't say yet is *what changed* in the weights between the fit and the jump. That is the archaeology of Part 3.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Dig Through the Checkpoints
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which frequencies did this model pick?

You have 121 saved states of each run, and the curves above show only two numbers of each: accuracy and loss on two sets of pairs. To see the circuit we have to look at the weights, and the weights tell us which frequencies the model uses.
The token embedding `W_E` has one row for each of the 113 numbers (and one for `=`).
Treat the 113 rows as a signal over the numbers 0 to 112 and Fourier-transform it along that axis: the model's cosines and sines of `a` live at its key frequencies, so those frequencies carry most of the embedding's norm.

A model picks its key frequencies by an accident of its initialisation, so different seeds use different ones. We will choose them **once, on the final checkpoint**, and then ask how much of every earlier checkpoint's behaviour lives in those same frequencies.
If we chose them again at each checkpoint, we could always find five frequencies that happen to look important, even in a model that has learned nothing about them yet, and the measurement would leak the answer into the question. The `PLAN` fixes five.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the key frequencies of an embedding

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`embedding_fourier_norms(W_E)` takes the `(p + 1, d_model)` embedding, drops its last row (the `=` token, which isn't a number), and Fourier-transforms the remaining `p` rows along the token axis with `t.fft.rfft(..., dim=0)`.
It returns, for each frequency `k = 0, 1, ..., p // 2`, the norm of that frequency's component: the square root of the sum over `d_model` of the squared magnitudes. The shape is `(p // 2 + 1,)`.

`key_frequencies(W_E, k)` returns the `k` frequencies with the largest norms, largest first, as integers. Frequency 0 is the average embedding, which isn't a frequency of anything: never return it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def embedding_fourier_norms(W_E: Float[Tensor, "token d_model"]) -> Float[Tensor, "freq"]:
    """Norm of the embedding's Fourier component at each frequency 0, 1, ..., p // 2, over the p number tokens (not `=`)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    spectrum = t.fft.rfft(W_E[:-1], dim=0)
    return spectrum.abs().square().sum(dim=-1).sqrt()
    # END SOLUTION


def key_frequencies(W_E: Float[Tensor, "token d_model"], k: int) -> Int[Tensor, "k"]:
    """The `k` non-zero frequencies with the largest embedding norm, largest first."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    norms = embedding_fourier_norms(W_E)
    return norms[1:].topk(k).indices + 1
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_embedding_fourier_norms(embedding_fourier_norms)
    tests.test_key_frequencies(key_frequencies)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`W_E[:-1]` removes the `=` row. `t.fft.rfft` of a real signal returns only the frequencies `0, ..., p // 2` (the rest are mirror images), as a complex tensor: `.abs().square().sum(-1).sqrt()` turns it into norms. For the top `k`, take `topk` of `norms[1:]` and add 1 back to the indices.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

key_freqs = [key_frequencies(run.checkpoints["W_E"][-1], PLAN["n_key_frequencies"]) for run in main_runs]
for seed, freqs in zip(PLAN["seeds"], key_freqs):
    print(f"seed {seed}: key frequencies {sorted(freqs.tolist())}")
final_norms = embedding_fourier_norms(main_runs[0].checkpoints["W_E"][-1])
print(f"seed 0: the five key frequencies hold {float(final_norms[key_freqs[0]].square().sum() / final_norms[1:].square().sum()):.1%} of the embedding's non-constant power")
utils.plot_embedding_norms(final_norms, key_freqs[0], "Seed 0, final checkpoint: Fourier norm of the embedding at each frequency")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/embedding_norms.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">seed 0: key frequencies [1, 2, 8, 21, 42]
seed 1: key frequencies [1, 18, 45, 55, 56]
seed 2: key frequencies [13, 25, 26, 44, 53]
seed 0: the five key frequencies hold 95.3% of the embedding's non-constant power</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

Seed 0's embedding is concentrated: the five key frequencies hold 95.3% of its non-constant power, and three of them (1, 8 and 21) stand far above the rest. The other two (2 and 42) are small, so "five" is a little generous for this seed.
The three seeds pick different frequencies: seed 0 uses 1, 2, 8, 21 and 42, seed 1 uses 1, 18, 45, 55 and 56, and seed 2 uses 13, 25, 26, 44 and 53. Seeds 0 and 1 share only frequency 1, and seed 2 shares none with seed 0. The task doesn't say which frequencies to use; the initialisation picks them.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Restricted and excluded loss

Now for the measure that makes the archaeology possible. Take a checkpoint's logits for all 12,769 pairs, as a cube `[a, b, c]`, and centre them as in Part 1.
Fourier transform the cube, and **keep only the modes of the key frequencies** (the legal modes `k_a = k_b = -k_c` for `k` in the key set and their negatives): that is the logits as computed by the key-frequency circuit alone.
The cross-entropy of those logits is the **restricted loss**. Now do the opposite, and **remove** those modes and keep everything else: the cross-entropy of what is left is the **excluded loss**.

If the model has built the circuit, the restricted loss is low (the circuit alone gets the answers) and the excluded loss is high (without the circuit, nothing else does).
We read both on the **training pairs**, where the model is already confident: a held-out loss would mix "has built the circuit" with "has generalised".
Both are measured at every checkpoint, with the key frequencies fixed from the final one. The `mask` argument is the legal-mode mask of Part 1 for those frequencies: `addition_fourier_mask(p, key_frequencies)`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - restricted and excluded loss

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Write three functions. All take `logits` of shape `(p * p, p)` for *all* pairs, and the boolean `mask` of shape `(p, p, p)`.

`project_logits(logits, mask, p, keep)` centres the cube as in Part 1, takes `t.fft.fftn` over the three axes, multiplies by the mask, and transforms back with `t.fft.ifftn`. The real part is the part of the logits on the masked modes.
If `keep` is True return that; otherwise return the centred logits minus that part (everything *except* the masked modes). Return shape `(p * p, p)`.

`restricted_loss(logits, rows, labels, mask, p)` is the mean cross-entropy, against `labels`, of the projected logits (`keep=True`) at the pairs in `rows` (indices into the `p * p` pairs). `excluded_loss(...)` is the same with `keep=False`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def project_logits(logits: Float[Tensor, "pair p"], mask: Bool[Tensor, "ka kb kc"], p: int, keep: bool) -> Float[Tensor, "pair p"]:
    """The centred logits restricted to the masked Fourier modes (keep=True), or with those modes removed (keep=False)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    cube = logits.reshape(p, p, p)
    cube = cube - cube.mean(dim=-1, keepdim=True)
    on_modes = t.fft.ifftn(t.fft.fftn(cube, dim=(0, 1, 2)) * mask.to(cube.device), dim=(0, 1, 2)).real
    return (on_modes if keep else cube - on_modes).reshape(p * p, p)
    # END SOLUTION


def restricted_loss(logits: Float[Tensor, "pair p"], rows: Int[Tensor, "row"], labels: Int[Tensor, "row"], mask: Bool[Tensor, "ka kb kc"], p: int) -> Tensor:
    """Cross-entropy of the logits when only the masked modes are kept, on the pairs `rows`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return F.cross_entropy(project_logits(logits, mask, p, keep=True)[rows], labels)
    # END SOLUTION


def excluded_loss(logits: Float[Tensor, "pair p"], rows: Int[Tensor, "row"], labels: Int[Tensor, "row"], mask: Bool[Tensor, "ka kb kc"], p: int) -> Tensor:
    """Cross-entropy of the logits when the masked modes are removed, on the pairs `rows`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return F.cross_entropy(project_logits(logits, mask, p, keep=False)[rows], labels)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_project_logits(project_logits, addition_fourier_mask)
    tests.test_restricted_and_excluded_loss(restricted_loss, excluded_loss, addition_fourier_mask, exact_addition_logits, make_modular_addition_dataset)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.fft.fftn(cube, dim=(0, 1, 2)) * mask` zeroes the modes you don't keep; `t.fft.ifftn(..., dim=(0, 1, 2)).real` brings it back. The two parts, kept and removed, add up to the centred cube: that identity is a good check on your function.
</details>

<details>
<summary>Help - my losses are the same whether I keep or remove the modes.</summary>

Check that you pass `keep` through, and that the removed version subtracts from the *centred* cube, not the raw one.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def progress_measures(run: Run, key_freqs: Int[Tensor, "k"]) -> None:
    """Add to `run.history`: the restricted and the excluded loss on the training pairs, and the key frequencies' share of the embedding's non-constant power, at every checkpoint."""
    config = run.config
    p = config.p
    pairs, _ = make_modular_addition_dataset(p)
    tokens = tokens_from_pairs(pairs, p).to(device)
    _, y_train, _, _ = training_data(config, device)
    rows = train_test_split(p, config.train_fraction, config.split_seed)[0].to(device)
    mask = addition_fourier_mask(p, key_freqs.tolist()).to(device)
    model = GrokNet(p, config.d_model, config.n_heads, config.d_mlp).to(device)
    restricted, excluded, share = [], [], []
    for i in range(len(run.steps)):
        model.load_state_dict({name: tensor[i] for name, tensor in run.checkpoints.items()}, strict=False)
        logits = model(tokens)
        restricted.append(restricted_loss(logits, rows, y_train, mask, p))
        excluded.append(excluded_loss(logits, rows, y_train, mask, p))
        norms = embedding_fourier_norms(run.checkpoints["W_E"][i])[1:]
        share.append(norms[key_freqs - 1].square().sum() / norms.square().sum())
    run.history["restricted_loss"], run.history["excluded_loss"], run.history["key_share"] = (t.stack(x).cpu() for x in (restricted, excluded, share))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the held-out accuracy jumps at around step 4,800 in seed 0, and the training pairs were fitted by step 200. In between, will the excluded loss on the training pairs rise before the held-out accuracy moves, or only when it does?
Will the restricted loss fall before it, or only after?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for run, freqs in zip(main_runs, key_freqs):
    progress_measures(run, freqs)
for (name, run) in control_runs.items():
    progress_measures(run, key_frequencies(run.checkpoints["W_E"][-1], PLAN["n_key_frequencies"]))  # each control's own top five, for its own concentration


def first_step(run: Run, key: str, above: float | None = None, below: float | None = None, after: int = 0) -> int | None:
    """The first checkpoint step, from step `after` on, at which the metric is >= `above` or <= `below`."""
    values = run.history[key]
    hits = ((values >= above) if above is not None else (values <= below)) & (run.steps >= after)
    hits = hits.nonzero()
    return int(run.steps[hits[0, 0]]) if len(hits) else None


print(f"{'step at which ...':<62}" + "".join(f"seed {s:<7}" for s in PLAN["seeds"]))
for label, spec in (
    ("restricted loss on training pairs first <= 1.0          ", dict(key="restricted_loss", below=1.0)),
    ("excluded loss on training pairs first >= 1.0 after the fit", dict(key="excluded_loss", above=1.0, after=200)),
    ("held-out accuracy first >= 0.5                          ", dict(key="test_acc", above=0.5)),
    ("held-out accuracy first >= 0.95 (grokking step)         ", dict(key="test_acc", above=0.95)),
):
    print(f"{label.strip():<62}" + "".join(f"{first_step(run, **spec):<12}" for run in main_runs))
utils.plot_signature(run0.steps, [run.history for run in main_runs], {name: run.history for name, run in control_runs.items()}, grok_steps)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/signature.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">step at which ...                                             seed 0      seed 1      seed 2      
restricted loss on training pairs first &lt;= 1.0                1600        1600        3400        
excluded loss on training pairs first &gt;= 1.0 after the fit    2800        3100        3000        
held-out accuracy first &gt;= 0.5                                4200        5100        7300        
held-out accuracy first &gt;= 0.95 (grokking step)               4800        5800        8000        </pre>
</details>

<details>
<summary>Help - how should I read this figure?</summary>

**Top panel (seed 0 in bold, seeds 1 and 2 thin).** The restricted loss (green) starts at about 4.7 and falls steadily: by step 1,600 it is at 1.0 or below in seeds 0 and 1 (step 3,400 in seed 2), so the key-frequency circuit alone already gets most of the *training* answers right.
It isn't smooth: it bumps back up around step 2,000 in seed 0.
The excluded loss (red) does the opposite. Right after the fit it is tiny (the model memorised in the other modes), and then it rises, passing 1.0 at steps 2,800, 3,100 and 3,000 in the three seeds.
Without the key frequencies the model is wrong on pairs it was trained on, so the circuit is now carrying the answers and the memorised table is not.
All of this happens while the held-out accuracy is below 0.5, which it first reaches at steps 4,200, 5,100 and 7,300. The test loss (orange) only falls once the excluded loss has already risen. Held-out accuracy was a late symptom of a circuit that had been forming for thousands of steps.

**Bottom panels (controls on the same axes).** Without weight decay and with shuffled labels, held-out accuracy never leaves chance, and the embedding never concentrates: the share of its power in its own five strongest frequencies stays near 0.12 to 0.15, where the main recipe reaches 0.95.
(Even a random embedding has *some* five strongest frequencies, so the controls' share isn't zero; it is the level to compare against.) The orange band is the minimum and maximum over three seeds, and it is wide, because the seeds grok thousands of steps apart.
</details>

## Try it yourself - change the data

Everything above used 30% of the table. Change `train_fraction` below (the quiz uses other values, so try one outside 0.4 to 0.5) and see how the grokking step moves. The run takes about half a minute on a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train_fraction = 0.2  # try 0.2 to 0.6; weight_decay and seed are the other knobs
try_run = run_and_measure(TrainConfig(train_fraction=train_fraction), "try_it", keep=False)
print(
    f"train fraction {train_fraction}: train accuracy >= 0.99 at step {first_step(try_run, 'train_acc', above=0.99)}, "
    f"held-out accuracy >= 0.95 at step {first_step(try_run, 'test_acc', above=0.95)}, "
    f"final held-out accuracy {float(try_run.history['test_acc'][-1]):.3f}"
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">train fraction 0.2: train accuracy &gt;= 0.99 at step 200, held-out accuracy &gt;= 0.95 at step None, final held-out accuracy 0.020</pre>
</details>

At a train fraction of 0.2 the model fits its 2,554 training pairs by step 200, and held-out accuracy never reaches 0.95 within 12,000 steps: it ends at 0.020. With 30% of the table the model groks, with 20% it doesn't (in this budget). The quiz asks about the other direction.

## Try it yourself - a cross-entropy that keeps its gradient

There is a quieter way for a training run to stall.
Once a model is very sure of an answer, the softmax probability of the right class rounds to exactly 1 in 32-bit arithmetic, and the usual gradient of the cross-entropy at that class, `p - 1`, is exactly 0, while the gradients at the other classes are tiny but not zero.
The gradient no longer sums to zero (as it must, because adding a constant to all logits changes nothing), and the model stops getting the push that would make it surer. Barron et al. (2026), *A Fix for Softmax and Cross-Entropy*, analyse this failure and fix it.
We try the simplest fix of that kind here: compute the winning class's gradient as minus the sum of the others', so that the gradient sums to zero by construction. The cell below defines it and checks it against a float64 reference, at a margin where the usual gradient has already vanished.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

class ConservingCrossEntropy(t.autograd.Function):
    """Cross-entropy with the gradient p - y, where the winning class's entry is computed as minus the sum of the other classes' entries."""

    @staticmethod
    def forward(ctx, logits: Tensor, targets: Tensor) -> Tensor:
        log_probs = logits.log_softmax(-1)
        ctx.save_for_backward(log_probs, targets)
        return -log_probs.gather(-1, targets[:, None]).mean()

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        log_probs, targets = ctx.saved_tensors
        others = log_probs.exp().scatter(-1, targets[:, None], 0.0)  # p_i for the wrong classes, 0 at the right one
        grad = others.scatter(-1, targets[:, None], -others.sum(-1, keepdim=True))
        return grad_output * grad / len(targets), None


margin = t.tensor([[20.0, 0.0, 0.0]])  # a very confident, correct prediction
target = t.tensor([0])
plain = margin.clone().requires_grad_()
F.cross_entropy(plain, target).backward()
conserving = margin.clone().requires_grad_()
ConservingCrossEntropy.apply(conserving, target).backward()
reference = margin.double().clone().requires_grad_()
F.cross_entropy(reference, target).backward()
print(f"float64 reference gradient: {reference.grad.numpy()[0]}")
print(f"usual float32 gradient:     {plain.grad.numpy()[0]}   (sums to {float(plain.grad.sum()):.2e}, winning class exactly {float(plain.grad[0, 0])})")
print(f"conserving gradient:        {conserving.grad.numpy()[0]}   (sums to {float(conserving.grad.sum()):.2e})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">float64 reference gradient: [-4.12230738e-09  2.06115361e-09  2.06115361e-09]
usual float32 gradient:     [0.0000000e+00 2.0611537e-09 2.0611537e-09]   (sums to 4.12e-09, winning class exactly 0.0)
conserving gradient:        [-4.1223074e-09  2.0611537e-09  2.0611537e-09]   (sums to 0.00e+00)</pre>
</details>

Now swap it into training.
Make the loss in `train_and_checkpoint` use `ConservingCrossEntropy.apply(logits, targets)` instead of `F.cross_entropy` (the cell below does it with a small wrapper, leaving your function alone), and compare the grokking step and the spikes in the held-out loss with the main recipe's.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

_original_cross_entropy = F.cross_entropy
try:
    F.cross_entropy = lambda logits, targets: ConservingCrossEntropy.apply(logits, targets) if logits.requires_grad else _original_cross_entropy(logits, targets)
    conserving_run = run_and_measure(TrainConfig(), "try_it_conserving", keep=False)  # seed 0, as run0
finally:
    F.cross_entropy = _original_cross_entropy
print(f"usual cross-entropy, seed 0:      held-out accuracy >= 0.95 at step {grok_steps[0]}, largest held-out loss after step 6000: {float(run0.history['test_loss'][60:].max()):.4f}")
print(f"conserving cross-entropy, seed 0: held-out accuracy >= 0.95 at step {first_step(conserving_run, 'test_acc', above=0.95)}, largest held-out loss after step 6000: {float(conserving_run.history['test_loss'][60:].max()):.4f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">usual cross-entropy, seed 0:      held-out accuracy &gt;= 0.95 at step 4800, largest held-out loss after step 6000: 0.0095
conserving cross-entropy, seed 0: held-out accuracy &gt;= 0.95 at step 4800, largest held-out loss after step 6000: 0.0000</pre>
</details>

The usual gradient is exactly 0.0 at the winning class: the softmax probability of the right class is 1 to within float32 rounding, so `p - 1` is 0. It sums to 4.1e-9 instead of 0, while the float64 reference is -4.1e-9 at the winning class. The conserving gradient matches the reference.

In training, though, it changes nothing that we can see here. Held-out accuracy reaches 0.95 at the same step (4,800) with both losses, so this recipe's grokking isn't waiting for the lost gradient.
The largest held-out loss after step 6,000 is 0.0095 with the usual loss and 0.0000 with the conserving one.
That is a smaller spike, a measure of how much of the late wobble comes from the rounding, but it is a single seed and one comparison: don't read more into it than that.

## Summary of 3️⃣

- The final embedding says which five frequencies this model uses, and each seed uses its own.
- Restricted and excluded loss track the circuit across checkpoints. In all three seeds the restricted loss on the training pairs falls and the excluded loss rises before held-out accuracy reaches 0.5, by 1,400 to 4,300 steps.
- The controls, drawn on the same axes, never reach a held-out accuracy of 0.95, and their embeddings don't concentrate on five frequencies.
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
You've watched a model grok, found its circuit in the checkpoints, and run two controls. We trained the model 8 more times, changing one thing each time, and we haven't shown you any of those runs. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and half for a neighbouring one. A ranking gives one point for every pair of runs you put in the right order. Write `=` when you think two runs land within 300 steps of each other.
The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The measure.** Questions 1 to 4 are about **the step at which held-out accuracy first reaches 0.95**, the `t2` of the grokking rule, in a run of 12,000 steps.
We don't ask about the full rule here, which also needs a gap of 1,000 steps after the fit, because one of the settings below groks too fast to meet it.
In your run (`TrainConfig()`, seed 0) that step is 4,800, and in seed 1 it is 5,800. Every quiz run uses seeds 0 and 1, and a run's number is the mean over the two.
A run that never gets there within 12,000 steps counts as "not reached".
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Half the table &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** You trained on 30% of the table (`train_fraction=0.3`) and measured when held-out accuracy reached 0.95.

**This question changes.** The model sees half of the table.

```diff
- run_and_measure(TrainConfig(), name)
+ run_and_measure(TrainConfig(train_fraction=0.5), name)
```

The step at which held-out accuracy first reaches 0.95 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 300 | 300 to 1,000 | 1,000 to 3,000 | 3,000 to 6,000 | 6,000 or more |

## Q2. Three amounts of data &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**This question changes.** Three runs, with a train fraction of 0.3 (A, your run), 0.4 (B) and 0.5 (C), seeds 0 and 1.

```diff
- run_and_measure(TrainConfig(), name)
+ run_and_measure(TrainConfig(train_fraction=fraction), name)   # A: 0.3     B: 0.4     C: 0.5
```

**Rank A, B and C** by the step at which held-out accuracy first reaches 0.95, earliest first, for example `A < B = C`. Use `=` for runs within 300 steps of each other.

## Q3. A weaker pull &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** The weight decay of 1.0 is the force that makes the circuit cheaper than memorisation. The no-weight-decay control never groked.

**This question changes.** The weight decay is 0.3, a third of the way from the control to your run.

```diff
- run_and_measure(TrainConfig(), name)
+ run_and_measure(TrainConfig(weight_decay=0.3), name)
```

The step at which held-out accuracy first reaches 0.95 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 2,000 | 2,000 to 5,000 | 5,000 to 9,000 | 9,000 to 12,000 | not reached by step 12,000 |

## Q4. A smaller modulus &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**This question changes.** Addition mod 59 instead of mod 113, and half of the table for training (1,740 pairs: a smaller table has fewer pairs, and 30% of it is too little to grok within the budget). Everything else is as in your run.

```diff
- run_and_measure(TrainConfig(), name)
+ run_and_measure(TrainConfig(p=59, train_fraction=0.5), name)
```

The step at which held-out accuracy first reaches 0.95 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 300 | 300 to 600 | 600 to 1,500 | 1,500 to 3,000 | 3,000 or more |

## Q5. Read the circuit early &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 2 points

**From the lesson.** You chose each run's five key frequencies once, on its final checkpoint. Seed 0 reaches a held-out accuracy of 0.95 at step 4,800, and its restricted loss first drops to 1.0 at step 1,600.

**This question changes.** You choose them at step 500 instead (checkpoint 5), when the training pairs are already fitted and held-out accuracy is still a few percent: thousands of steps before the jump.

```diff
- key_frequencies(main_runs[seed].checkpoints["W_E"][-1], 5)
+ key_frequencies(main_runs[seed].checkpoints["W_E"][5], 5)   # step 500, seeds 0 and 1
```

How many of the run's final five key frequencies are among the five chosen at step 500? **none** means 0, **some** means 1 or 2, **most** means 3 or more. Both seeds fall in the same class.

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # e.g. "A < B = C"
    "Q3": "",  # "a" to "e"
    "Q4": "",  # "a" to "e"
    "Q5": "",  # "none", "some" or "most"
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
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Interval("b", points=3),
        "Q2": Ranking("C < B < A"),
        "Q3": Interval("e", points=4),
        "Q4": Interval("c", points=5),
        "Q5": Word("most", points=2, choices=("none", "some", "most")),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

The numbers below come from the runs behind this quiz, at the end of the section. Every run is 12,000 steps, seeds 0 and 1.

<details>
<summary>Reveal - Q1: half the table</summary>

| run | step of first held-out accuracy >= 0.95, each seed | mean |
| --- | --- | --- |
| train fraction 0.3 (your run, seeds 0 and 1) | 4,800, 5,800 | 5,300 |
| train fraction 0.5 | 500, 700 | 600 |

**Answer: b.** At 0.5, held-out accuracy reaches 0.95 at step 500 in seed 0 and 700 in seed 1, 300 and 500 steps after the training pairs were fitted at step 200.
That is less than the 1,000-step gap of the rule, so under the frozen rule these runs don't count as grokking: they generalise almost as soon as they fit.

**The mental model.** Weight decay pushes towards the cheapest way to fit the training pairs. A lookup table costs one entry per training pair, and the circuit costs the same however many pairs there are.
With half the table to fit, the table is expensive and the circuit is the better deal much sooner.
Your 30% run was the other end of the same trade-off.

If you chose c or higher, you expected data to matter less than it does: the step fell almost ninefold. If you chose a, the delay didn't vanish: even here the circuit needs a few hundred steps to form.
</details>

<details>
<summary>Reveal - Q2: three amounts of data</summary>

| run | train fraction | step of first held-out accuracy >= 0.95, each seed | mean |
| --- | --- | --- | --- |
| A (your run) | 0.3 | 4,800, 5,800 | 5,300 |
| B | 0.4 | 1,100, 1,300 | 1,200 |
| C | 0.5 | 500, 700 | 600 |

**Answer: `C < B < A`.** Every seed of C is earlier than every seed of B, and every seed of B earlier than every seed of A. B and C are 600 steps apart, which is more than the 300-step tolerance.

**The mental model.** The step falls with the fraction, and falls fastest at the start: from 30% to 40% it drops by more than three quarters, and from 40% to 50% by half. Each extra share of the table makes memorisation dearer and gives the circuit more evidence.

If you wrote `A = B` you treated 0.3 and 0.4 as similar settings; the jump from one to the other is the largest in the quiz. If you wrote `B = C`, you were close: they are within 600 steps, only twice the tolerance.
</details>

<details>
<summary>Reveal - Q3: a weaker pull</summary>

| run | step of first held-out accuracy >= 0.95, each seed | final held-out accuracy, each seed |
| --- | --- | --- |
| weight decay 1.0 (your run, seeds 0 and 1) | 4,800, 5,800 | 1.000, 1.000 |
| weight decay 0.3 | not reached, not reached | 0.142, 0.153 |

**Answer: e.** At a weight decay of 0.3 neither seed gets past a held-out accuracy of 0.16 in 12,000 steps, though both fit their training pairs.

**The mental model.** The control with no weight decay never grokked, and the weight decay is what makes the lookup table expensive. At 0.3 the pull is weak enough that the table survives for the whole budget. The relation isn't a smooth slope you can read off two points:
the "Try it" at 0.6 reaches 0.95 at step 8,500, later than your run, so a smaller weight decay delays the jump, and below some value it doesn't come at all, at least within 12,000 steps.

If you chose a to d, you drew a line from your run to the control and put 0.3 somewhere along it. A weaker pull does slow the jump, but the answer here is that 0.3 sits in the part of the range where it hasn't happened yet. The budget matters: a longer run might still get there.
</details>

<details>
<summary>Reveal - Q4: a smaller modulus</summary>

| run | step of first held-out accuracy >= 0.95, each seed | mean |
| --- | --- | --- |
| p = 113, fraction 0.5 | 500, 700 | 600 |
| p = 59, fraction 0.5 | 1,000, 800 | 900 |

**Answer: c.** With the same share of the table, the smaller modulus takes 300 steps longer on average.

**The mental model.** Half of a 59 x 59 table is 1,740 pairs, against 6,384 at p = 113.
A smaller table, even at the same fraction, offers fewer examples of the pattern, and there are fewer frequencies to share the work: the model can't lean on as many pairs to tell the circuit from the lookup table. The cheap circuit still wins here, just later.
The number has to be read against Q1: it is in the same range as p = 113 at the same fraction, only a little slower.

If you chose a or b, you assumed a smaller task is learned faster, as it would be at a fixed number of epochs. If you chose d or e, you took the fewer-pairs argument further than it goes here.
We also tried 30% at p = 59, and it didn't grok within the budget (one seed ended at 0.66, the other at 0.11), which is why this question uses half.
</details>

<details>
<summary>Reveal - Q5: read the circuit early</summary>

| seed | final five | top five at step 500 | in common | held-out accuracy at step 500 |
| --- | --- | --- | --- | --- |
| 0 | 1, 2, 8, 21, 42 | 1, 8, 17, 21, 49 | 3 (1, 8, 21) | 0.023 |
| 1 | 1, 18, 45, 55, 56 | 1, 18, 20, 45, 56 | 4 (1, 18, 45, 56) | 0.053 |

At step 200, the first checkpoint after the fit, the counts are already the same: 3 and 4.

**Answer: most.** Seed 0 already has its three strong frequencies (1, 8 and 21) and seed 1 four of its five, while held-out accuracy is 2% and 5%. The ones still missing are the weakest of the final five (2 and 42 in seed 0, 55 in seed 1).

**The mental model.** Which frequencies a run will use is settled during memorisation, long before the circuit carries the answers. Weight decay starts pruning the embedding towards a few frequencies as soon as the training pairs are fitted, and the strongest ones are already ahead at step 500.
What takes thousands of steps is the *amount*: at step 500 the restricted loss is still far above 1.0, because the circuit is too weak to carry the answers, but the directions it will use are already chosen.
By chance alone, five frequencies drawn out of 56 share about half a frequency with the final five.

If you chose "none", you expected the circuit to appear at the jump; held-out accuracy is a late symptom of it. If you chose "some", you expected the choice to drift for most of training: it moves only in the weakest frequency or two.
</details>

## What this quiz tested

- **More data brings the jump forward** (Q1, Q2): the step at which held-out accuracy reaches 0.95 falls steeply as the share of the table grows, and the 1,000-step gap of the rule starts to fail.
- **Weight decay is the engine** (Q3): at a third of the pull, the model never leaves memorisation within the budget.
- **A smaller table is not an easier one** (Q4): half of a 59 x 59 table is fewer pairs than 30% of a 113 x 113 one, and the same fraction of it doesn't grok within the budget.
- **The circuit's frequencies are chosen early** (Q5): the final key frequencies are already the embedding's strongest at step 500, while held-out accuracy is at a few percent; what grows afterwards is how much the model relies on them.

## Try it yourself - reproduce one result

Q3 is the one that tells you most about the cause. Rerun it with a weight decay of your own choosing between 0.3 and 1.0, and plot the held-out accuracy against step next to your main run.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_weight_decay = 0.6
my_run = run_and_measure(TrainConfig(weight_decay=my_weight_decay), "my_weight_decay", keep=False)
print(f"weight decay {my_weight_decay}: held-out accuracy >= 0.95 at step {first_step(my_run, 'test_acc', above=0.95)}; final held-out accuracy {float(my_run.history['test_acc'][-1]):.3f}")
plt.plot(run0.steps, run0.history["test_acc"], label="weight decay 1.0 (your run)")
plt.plot(my_run.steps, my_run.history["test_acc"], label=f"weight decay {my_weight_decay}")
plt.xlabel("step")
plt.ylabel("held-out accuracy")
plt.legend()
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/my_weight_decay.png" width="500">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">weight decay 0.6: held-out accuracy &gt;= 0.95 at step 8500; final held-out accuracy 1.000</pre>
</details>

## The runs behind this quiz

Every number in the reveals above comes from the next cell. It trains the 8 quiz runs (about five minutes in all). You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the answers written in the key above are still the ones these runs produce.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float | None, edges: list[float]) -> str:
    """Which of five intervals a-e a step falls in, for four ascending edges. A run that never gets there (None) falls in e."""
    return "e" if value is None else "abcde"[sum(value >= edge for edge in edges)]


def quiz_run(name: str, **changes) -> list[int | None]:
    """Seeds 0 and 1 of the main recipe with `changes`: the step of the first held-out accuracy >= 0.95, for each."""
    steps = []
    for seed in (0, 1):
        run = run_and_measure(TrainConfig(seed=seed, **changes), f"quiz_{name}", keep=False)
        steps.append(first_step(run, "test_acc", above=0.95))
        print(f"{name}, seed {seed}: held-out accuracy >= 0.95 at step {steps[-1]}, final held-out accuracy {float(run.history['test_acc'][-1]):.3f}")
        del run
    return steps


quiz_steps = {"0.3 (your run)": [first_step(main_runs[0], "test_acc", above=0.95), first_step(main_runs[1], "test_acc", above=0.95)]}
for fraction in (0.4, 0.5):
    quiz_steps[f"fraction {fraction}"] = quiz_run(f"fraction{fraction}", train_fraction=fraction)
quiz_steps["weight decay 0.3"] = quiz_run("wd0.3", weight_decay=0.3)
quiz_steps["p = 59,\nfraction 0.5"] = quiz_run("p59", p=59, train_fraction=0.5)
mean_step = lambda name: float(np.mean([PLAN["steps"] if s is None else s for s in quiz_steps[name]]))
print("your run, seeds 0 and 1:", quiz_steps["0.3 (your run)"])

how_many = lambda n: "none" if n == 0 else "some" if n <= 2 else "most"
for step in (200, 500, 1000):
    for seed in (0, 1):
        early = key_frequencies(main_runs[seed].checkpoints["W_E"][step // PLAN["checkpoint_every"]], 5)
        common = len(set(early.tolist()) & set(key_freqs[seed].tolist()))
        print(f"Q5: seed {seed}, step {step}: top five {sorted(early.tolist())}, final five {sorted(key_freqs[seed].tolist())}, "
              f"{common} in common; held-out accuracy {float(main_runs[seed].history['test_acc'][step // PLAN['checkpoint_every']]):.3f}")
shared = [len(set(key_frequencies(main_runs[seed].checkpoints["W_E"][500 // PLAN["checkpoint_every"]], 5).tolist()) & set(key_freqs[seed].tolist())) for seed in (0, 1)]
print(f"Q5: at step 500, seeds 0 and 1 have {shared} of their final five: {[how_many(n) for n in shared]}")
utils.plot_quiz_runs(quiz_steps, cap=PLAN["steps"], p113_baseline=float(np.mean(quiz_steps["0.3 (your run)"])))

# the written key must still be what these runs produce
assert letter(mean_step("fraction 0.5"), [300, 1000, 3000, 6000]) == quiz.questions["Q1"].key, "Q1 key has drifted"
q2_order = Ranking.from_values({"A": mean_step("0.3 (your run)"), "B": mean_step("fraction 0.4"), "C": mean_step("fraction 0.5")}, eps=300)
assert q2_order.grade(quiz.questions["Q2"].key_text)[0] == q2_order.out_of, "Q2 key has drifted"
assert letter(None if all(s is None for s in quiz_steps["weight decay 0.3"]) else mean_step("weight decay 0.3"), [2000, 5000, 9000, 12000]) == quiz.questions["Q3"].key, "Q3 key has drifted"
assert letter(mean_step("p = 59,\nfraction 0.5"), [300, 600, 1500, 3000]) == quiz.questions["Q4"].key, "Q4 key has drifted"
assert len({how_many(n) for n in shared}) == 1 and how_many(shared[0]) == quiz.questions["Q5"].key, "Q5 key has drifted"
print("The written key matches these runs.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1000">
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

This section shows that one small transformer, trained on one task with a fixed split, groks, and that its Fourier circuit forms before its held-out accuracy moves. It doesn't show:

- **That grokking is general.** One task (addition mod 113), one architecture and one optimiser setting. Tasks without a Fourier structure, other optimisers, and models with LayerNorm may grok differently or not at all.
- **That the circuit is the cause of the jump.** The restricted and excluded losses show that the circuit exists and that the model comes to depend on it. They are measured on the training pairs.
  A causal claim about the jump in held-out accuracy would need an intervention during training, such as freezing or removing the circuit at one checkpoint.
- **Anything about other splits.** The split is drawn once, with seed 0, and every run is tested on the same 8,938 pairs. We haven't varied it.
- **That five frequencies are the right number.** The `PLAN` fixes five, which carries most of the embedding's power in the seeds we ran. Another number would give other restricted and excluded losses.
- **Many seeds.** The main recipe has three seeds, and each quiz setting has two. The seeds already differ by thousands of steps in when they grok, so a difference of a few hundred steps between settings isn't a result.
- **What happens after the jump.** We stop at 12,000 steps. The next questions ask about longer runs.

## Questions to try

1. **The late weights.** Test accuracy reaches 1.0, and the loss keeps falling for thousands of steps. The weight decay is still pulling. What does the model give up in that stretch, and does the excluded loss tell you? (Plot the excluded loss, and the norm of the weights, to 12,000 steps.)
2. **Does an MLP grok?** The previous version of this lesson trained a two-token MLP on all 169 pairs of the mod-13 table, which can't grok because it never held anything out. Hold out 30% of that table and train it with a large weight decay. Does it grok at p = 13? At p = 113?
3. **Why do seeds differ so much?** The three main seeds grok at 4,800, 5,800 and 8,000 steps. Look at their restricted-loss curves: do the seeds that grok later also form their circuits later, or do they form it at the same time and take longer to clean up?
4. **Late-stage generalisation collapse (an exercise).** Train the main recipe ten times longer, 120,000 steps (about five minutes on a GPU, with `checkpoint_every=1000`), and look at the held-out accuracy at the end.
   The paper *Late-Stage Generalization Collapse in Grokking* (Prakash and Martin, 2026, [arXiv 2602.02859](https://arxiv.org/abs/2602.02859)) reports models that grok and later lose their generalisation ("anti-grokking").
   Does yours? Their signal is spectral: take a weight matrix, shuffle its entries, and compare its top eigenvalue with the edge of the Marchenko-Pastur distribution for a random matrix of that shape.
   Compute this for `W_in` at every thousandth step, and ask whether the collapse, if it comes, is preceded by a change in that comparison.
5. **A different split.** Change `split_seed` to draw other held-out pairs. Does the grokking step move by more than the seed-to-seed spread you saw?

## Further reading

- Power et al., [*Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*](https://arxiv.org/abs/2201.02177) (2022), where grokking was first described.
- Nanda et al., [*Progress Measures for Grokking via Mechanistic Interpretability*](https://arxiv.org/abs/2301.05217) (2023), the source of the restricted and excluded loss, and of the one-layer model of 1.5.2.
- Barron et al., [*A Fix for Softmax and Cross-Entropy*](https://arxiv.org/abs/2610.31642) (2026), the failure the Try it above addresses.
- Prakash and Martin, [*Late-Stage Generalization Collapse in Grokking*](https://arxiv.org/abs/2602.02859) (2026), the source of question 4.
- Next in this chapter: [17.2] Induction Heads in Hand-Built Circuits watches a different mechanism form.
'''
