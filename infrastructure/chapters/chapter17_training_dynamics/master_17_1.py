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
Give the transformer `[25, 96, =]`. The right answer is `8`, because $25 + 96 = 113 + 8$. This pair is in our training set, but `[96, 25, =]` isn't. Once the model gets the first pair right, will it also get the second one right?

It could fit the examples and stop there. It could learn to add as soon as it fits them. Or it could generalise long after it fits them, a pattern called **grokking** ([Power et al., 2022](https://arxiv.org/abs/2201.02177)).
If we see a delay, how can we tell what the model is learning in the meantime?

In 1.5.2 you took apart a trained model that used sines and cosines to add. Here we'll train a small one-layer transformer from scratch on 30% of the same toy task and save its weights every 100 steps. That lets us go back and ask when traces of that solution first appeared.

In this section you will:

- build an exact addition table and locate its pattern in Fourier space
- train a transformer on three initialisations, reload the checkpoints and test a rule for delayed generalisation
- compare learning with and without weight decay, and with shuffled training labels
- measure how the logits change when you keep or remove particular frequencies
- run the same measurement on a table that only remembers training pairs
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.5.2] Grokking & Modular Arithmetic, [0.3] Optimization and [1.1] Transformers from Scratch.

Use [the earlier Fourier circuit](../../../chapter1_transformer_interp/exercises/part52_grokking_and_modular_arithmetic/1.5.2_Grokking_&_Modular_Arithmetic_exercises.ipynb) to predict which frequencies to inspect.
Review [AdamW](../../../chapter0_fundamentals/exercises/part3_optimization/0.3_Optimization_exercises.ipynb) before changing weight decay. The [transformer implementation](../../../chapter1_transformer_interp/exercises/part1_transformer_from_scratch/1.1_Transformer_from_Scratch_exercises.ipynb) helps locate the embedding table.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ The Answer Key in Fourier Space

You'll write down the exact addition table and test what its spectrum tells you about a model's answers.

> ##### Learning Objectives
>
> - Build the table (a + b) mod p, and the logits of a model whose top answer is always right
> - Build the mask of Fourier modes that addition uses, and a same-size random mask that it doesn't
> - Measure how much of a table's power sits inside a mask, and see why you must centre the logits first

### 2️⃣ Train, Save, Reload

You'll split the table and train the 1.5.2 model on 30% of it, with settings we fix before the first run. You'll save a checkpoint every 100 steps and reload them before you measure anything. You'll also write the rule that says when a run has grokked, and apply it to three seeds and two controls.

> ##### Learning Objectives
>
> - Split the pairs so that the held-out pairs can't leak into training, whatever else runs in the same session
> - Write a full-batch training loop that keeps a copy of the weights at every checkpoint
> - Turn "it suddenly generalised" into a rule you can apply to a curve, and test it on curves where it must say no
> - Compare the same initialisation under two changes, zero weight decay and shuffled labels

### 3️⃣ Dig Through the Checkpoints

You'll find the key frequencies in the final embedding, then measure how much of each checkpoint's behaviour lives in them: the restricted loss (only those frequencies) and the excluded loss (everything but them).

> ##### Learning Objectives
>
> - Find a model's key frequencies from the Fourier norms of its token embedding
> - Project logits onto a set of Fourier modes and remove them, and measure the loss each way
> - Compare the timing of the loss changes with the accuracy on unseen pairs
> - Explain what choosing frequencies on the final checkpoint lets you measure
> - Test what the same filter does to a table that only remembers its training pairs

### 🎯 Held-out Quiz

You'll predict what happens in four new training settings and revisit two of your own runs at an earlier checkpoint.

> ##### Learning Objectives
>
> - Predict how the data fraction, weight decay and modulus affect the first crossing of an accuracy threshold
> - Name the result of this lesson that your prediction rests on
> - Find the place where your picture of grokking breaks

### ☆ Bonus

Try changing the split or extending training, then compare your evidence with the original papers.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The tests run on a CPU in seconds. For training we recommend a GPU. On an NVIDIA GeForce RTX 5090 Laptop GPU, the three main runs took 68–74 seconds each for 12,000 full-batch updates.
The whole notebook took 20 minutes 22 seconds, including the optional quiz runs, and peaked at about 1.8 GiB of GPU memory. If you're on CPU, skip the optional trainings and compare your predictions with the saved results.

Nothing is downloaded. The five sets of checkpoints we keep take about 520 MiB in your system's temporary folder.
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

import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
import torch.nn.functional as F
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

from part1_checkpoint_archaeology import tests, utils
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

Write out addition modulo 5. Row 0 reads `0 1 2 3 4`, row 1 reads `1 2 3 4 0`, and the pattern wraps around. Think of one score for every possible answer. When you move one place down the table, the high score moves one answer to the right.

A Fourier transform asks which repeating waves make up that pattern. One cycle over the table is frequency 1, two cycles is frequency 2, and so on. The **power** at a frequency is the squared magnitude of its coefficient. Its phase tells you where the peaks fall.

Go deeper with [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) on what a spectrum keeps and what it hides.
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

`make_modular_addition_dataset(p)` returns `pairs` of shape `(p * p, 2)`, every pair `(a, b)` in row-major order (a changes slowest), and `labels` of shape `(p * p,)` holding `(a + b) % p`. Both are `torch.long` tensors.

`exact_addition_logits(p, correct=5.0, incorrect=-5.0)` returns a floating-point tensor of scores: shape `(p * p, p)`, equal to `correct` at the right answer and `incorrect` everywhere else.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_modular_addition_dataset(p: int) -> tuple[Int[Tensor, "pair 2"], Int[Tensor, " pair"]]:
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
    """One score for (a + b) % p and another for every other answer."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    _, labels = make_modular_addition_dataset(p)
    incorrect = float(incorrect)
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

Which coordinate repeats a whole block, and which repeats a single value? Once you have the labels, try picking one column per row using two index tensors.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pairs5, labels5 = make_modular_addition_dataset(5)
scores5 = exact_addition_logits(5)
for i in (3, 8, 13):
    print(f"{pairs5[i].tolist()} gives {int(labels5[i])}, scores {scores5[i].tolist()}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">[0, 3] gives 3, scores [-5.0, -5.0, -5.0, 5.0, -5.0]
[1, 3] gives 4, scores [-5.0, -5.0, -5.0, -5.0, 5.0]
[2, 3] gives 0, scores [5.0, -5.0, -5.0, -5.0, -5.0]</pre>
</details>

Without running the code again, what scores would you expect for `[3, 3, =]`? What stays fixed as you move from one row to the next?

<details>
<summary>Answer</summary>

The high score moves one more place to the right, giving `[-5, 5, -5, -5, -5]`. The offset $d=(c-a-b)\bmod p$ is zero at each winner. For any proposed answer $c$, the score depends only on $d$. A 3-D cube `logits[a, b, c]` therefore holds shifted copies of a single list of $p$ numbers.
</details>

To locate that structure in the spectrum, expand a single wave of the offset,

$$
e^{2\pi i k(c-a-b)/p} =
e^{2\pi i(-k)a/p}\,e^{2\pi i(-k)b/p}\,e^{2\pi i k c/p}.
$$

That's one 3-D Fourier mode, $(-k,-k,k)$, with indices taken modulo $p$. At $p=5$ the wave for $k=1$ lands at $(4,4,1)$, with its complex conjugate at $(1,1,4)$. We'll call the non-constant modes of this form **legal modes**. Throughout this lesson $p$ is an odd prime.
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
With a list of frequencies `f` in `1, ..., (p - 1) // 2`, keep only the modes whose frequency is `f` or `p - f` (so the sine and cosine of each `f` both survive). An empty list keeps no modes.
The mode `(0, 0, 0)` is never kept: it is the mean of the cube, and says nothing about which answer is right.

`random_fourier_mask(p, seed)` keeps the same number of modes as the full legal mask, but none of the legal ones.
A real-valued cube has a Fourier transform with `F[-k] = conj(F[k])`, so a mask that keeps `(k_a, k_b, k_c)` must also keep `(-k_a, -k_b, -k_c)`: draw modes in such pairs, using a local `torch.Generator` seeded with `seed`,
and reject legal modes and all modes with `k_c = 0`. We'll centre the scores over the answer axis, so including those modes would waste some of the control's budget.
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
        if mode[2] == 0 or legal[tuple(mode)]:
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

Where does the partner of frequency 1 sit in a tensor of length 5? A random draw can also repeat a pair you already kept. Count the distinct modes you have.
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

1. Reshape the `(p * p, p)` logits into a cube `[a, b, c]`. Raise a `ValueError` that names the shape if they are the wrong size.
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

Which axis can you shift without changing any softmax probability? After centring, remember that doubling a wave's amplitude quadruples its power.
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
**Make a prediction first:** if we move the high score one place to the right in every row, what will change about its share of power on the legal modes?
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
shifted = exact_logits.roll(1, dims=-1)
print(f"shifted table, first prediction: {int(shifted[0].argmax())}, target: 0")
print(f"shifted table, legal power: {fourier_power_fraction(shifted, legal_mask, P):.4f}")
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
power on the random modes: 0.0000
shifted table, first prediction: 1, target: 0
shifted table, legal power: 1.0000</pre>
</details>

Could we tell from this score alone whether a model knows how to add?

<details>
<summary>Answer</summary>

No. For $k_c=-1$, the bright pixel sits at $k_a=k_b=1$. The shifted scores still depend only on $c-a-b$, so all their centred power is legal too. Yet every top answer is wrong. Even a lookup table containing the correct scores everywhere would be indistinguishable from an algorithm with those same outputs.
</details>

## Summary of 1️⃣

- Centring removes arbitrary offsets per pair. For our exact table, all remaining power lies on 112 legal modes. The random mask excludes all 112 by design, a check on the implementation.
- Power loses phase. We'll need the actual labels and performance on unseen pairs to interpret a trained model.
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
## What would count as delayed generalisation?

Two sets of logits can have identical power and disagree everywhere. How will we judge our model without looking at its spectrum?

We use the architecture you took apart in 1.5.2, one transformer layer with four attention heads, a 512-unit ReLU MLP, no LayerNorm, and a 128-dimensional residual stream. It reads the three tokens `a`, `b` and `=` and predicts the answer at the `=`.
`GrokNet` in `utils.py` has 0.23 million parameters. The data is the table of all 113 x 113 = 12,769 pairs, split once, at random, into 30% for training (3,831 pairs) and 70% held out (8,938 pairs).
The optimiser is AdamW with a learning rate of 1e-3, a weight decay of 1.0 and betas (0.9, 0.98), on the whole training set at every step.

Why might **weight decay** matter? In each AdamW step, the decay term alone multiplies a weight by $1-\eta\lambda$. At our learning rate and decay that's 0.999. Over 1,000 steps a weight with no other update would shrink to about $0.999^{1000}\approx0.37$ of its size.
A short rule might fit many pairs with smaller weights than separate memories require. That gives us a hypothesis to test by removing the decay. It doesn't tell us which solution the optimiser will find.
Go deeper with [0.3 Optimization](../../../chapter0_fundamentals/exercises/part3_optimization/0.3_Optimization_exercises.ipynb). The optional [Alchemy u02 companion](../../../mastery_hub/units/u02_optimization/training/exercises.ipynb) measures how the product of learning rate and weight decay changes a comparison between runs.

We'll apply one rule across the three initialisations of the main recipe. It uses the first recorded crossings of two accuracy thresholds. Keep in mind that a checkpoint every 100 steps gives us a clock with 100-step ticks.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

PLAN = {
    "p": 113,
    "train_fraction": 0.3,
    "split_seed": 0,
    "lr": 1e-3,
    "weight_decay": 1.0,
    "betas": (0.9, 0.98),
    "steps": 12_000,
    "checkpoint_every": 100,
    "seeds": (0, 1, 2),
    "n_key_frequencies": 5,  # chosen once, on the final checkpoint
    # the rule for "grokked": train accuracy >= 0.99 at step t1, held-out accuracy >= 0.95 first at t2 >= t1 + min_gap, in >= min_seeds seeds
    "train_threshold": 0.99,
    "test_threshold": 0.95,
    "min_gap": 1000,
    "min_seeds": 2,
}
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
A model initialisation before the split shouldn't change which pairs you hold out. The split shouldn't change the next model initialisation either. Leave the global random state untouched.
For a fixed modulus and fraction, `split_seed` picks the pairs. The separate `seed` picks the initial weights.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_test_split(p: int, train_fraction: float, seed: int) -> tuple[Int[Tensor, " train"], Int[Tensor, " test"]]:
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

Which argument of `t.randperm` lets you draw the same permutation regardless of the global random state?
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

Write `train_and_checkpoint(config, device, loss_fn)`. It trains a fresh `GrokNet` on the training pairs from `training_data(config, device)`, on **the whole training set at every step** (full batch), and returns every saved state.

- Set the seed with `t.manual_seed(config.seed)` just before you build `GrokNet(config.p, config.d_model, config.n_heads, config.d_mlp)`, so that a seed fixes the initial weights.
- The optimiser is `t.optim.AdamW` with `lr`, `weight_decay` and `betas` from the config. Use `loss_fn(logits, targets)` for the loss. It defaults to `F.cross_entropy`, and you'll swap it later.
- Save the parameters at step 0 (before any update) and then after every `config.checkpoint_every` steps, up to and including step `config.steps` (always a multiple of the interval here). Each save must be a **detached copy**.
- Return a dict for the entries of `model.named_parameters()` (leave out buffers like `causal_mask`), each mapped to a tensor stacked over the saves, so `result["W_E"]` has shape `(n_checkpoints, p + 1, d_model)`.

Don't call `.item()` or `.cpu()` inside the loop: each one forces the GPU to finish before the next step is queued, and it would make a 12,000-step run several times slower.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_and_checkpoint(config: TrainConfig, device: t.device | str = device, loss_fn=F.cross_entropy) -> dict[str, Tensor]:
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
        loss = loss_fn(model(x_train), y_train)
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
If you've collected a list of dictionaries, what do you need to stack to get one parameter's history?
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
    steps: Int[Tensor, " n"],
    train_acc: Float[Tensor, " n"],
    test_acc: Float[Tensor, " n"],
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

Does the first qualifying checkpoint number equal its training step? What should happen if the first crossing is too early and a later one is far enough from the fit?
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
    """Loss and accuracy on the training pairs and on the held-out pairs, for every checkpoint. Load each state into the same evaluation model."""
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


def first_step(run: Run, key: str, above: float | None = None, below: float | None = None, after: int = 0) -> int | None:
    """The first checkpoint step, from step `after` on, at which the metric is >= `above` or <= `below`."""
    values = run.history[key]
    hits = ((values >= above) if above is not None else (values <= below)) & (run.steps >= after)
    hits = hits.nonzero()
    return int(run.steps[hits[0, 0]]) if len(hits) else None


def run_and_measure(config: TrainConfig, name: str, keep: bool = True, loss_fn=F.cross_entropy) -> Run:
    """Train, write the checkpoints to disk, **reload them**, and measure the reloaded ones. Nothing is measured on the live model."""
    start = time.time()
    saved = train_and_checkpoint(config, device, loss_fn=loss_fn)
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
**Make a prediction first:** sketch the two accuracy curves. For seed 0, how many training steps, if any, do you expect between fitting 99% of training pairs and reaching 95% on unseen pairs?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

main_runs = [run_and_measure(TrainConfig(seed=seed), f"main_seed{seed}") for seed in tqdm(PLAN["seeds"], desc="main recipe, 3 seeds")]
run0 = main_runs[0]
grok_steps = [grokking_step(run.steps, run.history["train_acc"], run.history["test_acc"]) for run in main_runs]
fit_steps = [first_step(run, "train_acc", above=PLAN["train_threshold"]) for run in main_runs]
for seed, run, fit in zip(PLAN["seeds"], main_runs, fit_steps):
    crossing = first_step(run, "test_acc", above=PLAN["test_threshold"])
    print(f"seed {seed}: train accuracy >= 0.99 at step {fit}, held-out accuracy >= 0.95 at step {crossing}, final held-out accuracy {float(run.history['test_acc'][-1]):.3f}   ({run.seconds:.0f} s)")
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">seed 0: train accuracy &gt;= 0.99 at step 200, held-out accuracy &gt;= 0.95 at step 4800, final held-out accuracy 1.000   (70 s)
seed 1: train accuracy &gt;= 0.99 at step 200, held-out accuracy &gt;= 0.95 at step 5800, final held-out accuracy 1.000   (68 s)
seed 2: train accuracy &gt;= 0.99 at step 200, held-out accuracy &gt;= 0.95 at step 8000, final held-out accuracy 1.000   (74 s)
rule holds in 3 of 3 seeds (needs 2)</pre>
</details>

Why can the held-out loss worsen while accuracy is creeping up?

<details>
<summary>Answer</summary>

A wrong answer costs one mistake regardless of confidence. Cross-entropy charges $-\log p_{\rm true}$, which can get arbitrarily large. Uniform predictions cost $\log(113)\approx4.73$ nats. (A **nat** is the unit of a loss that uses the natural logarithm.)
The orange loss curve climbs above 10 early in seed 0, even as the accuracy starts to improve. The training loss also has repeated spikes. We'll investigate one possible contributor in Part 3.

Return to the two prompts from the introduction. At step 200, evaluating the saved seed-0 weights on CPU gives `8` for the training pair `[25, 96, =]` but `19` for the unseen pair `[96, 25, =]`. At step 4,800 the same two prompts both give `8`.

All three runs first reach 99% training accuracy at step 200. Their first held-out 95% crossings are 4,800, 5,800 and 8,000. Each delay exceeds 1,000 steps, so the main recipe passes our two-out-of-three rule.
</details>

Now make two comparisons at **seed 0**. Set `weight_decay=0` to test whether we still see the delay and recovery under the same budget. Separately, permute the training labels, preserving the label counts but breaking the pairing. In both cases we still score unseen pairs against true addition.

**Make a prediction first:** which control, if either, will beat the uniform-guess accuracy of $1/113$ by the final checkpoint?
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

Did both controls learn nothing that transfers?

<details>
<summary>Answer</summary>

Both fit their assigned labels. At the final checkpoint, the shuffled-label run scores 0.007 on unseen pairs, close to the uniform-guess benchmark of 0.009. The run without decay scores 0.031, more than three times that benchmark, though far short of 0.95. Neither passes the single-run rule in this budget. Only the main recipe has three seeds here.
</details>

## Summary of 2️⃣

We saw delayed generalisation in all three main runs on one split. Changing just the decay or the pairing of examples and labels gave a very different result for seed 0. What changed in the weights between the fit and the jump?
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

What can we recover from those 121 saved states that we can't read off the accuracy curves? In 1.5.2 the learned token embeddings varied periodically as you counted through the numbers. We'll look for strong waves in our own model's embedding and then test how much they matter to its output.

The embedding `W_E` has 113 number rows and one row for `=`. Follow a single column down the number rows. A wave that goes around twice as you count from 0 to 112 contributes to frequency 2. A wave in another column counts too, even if its phase is different. We'll add their powers across columns.

Pick the five strongest non-constant frequencies **once, on each run's final checkpoint**. If we picked afresh every time, we'd be tracking whichever five were loudest then. Fixing them lets us track the same waves back in time. This uses hindsight, so it's a poor way to predict when a new training run will generalise.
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

`key_frequencies(W_E, k)` returns the `k` frequencies with the largest norms, largest first, as an integer tensor of shape `(k,)`. Frequency 0 is proportional to the average embedding. Leave it out.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def embedding_fourier_norms(W_E: Float[Tensor, "token d_model"]) -> Float[Tensor, " freq"]:
    """Norm of the embedding's Fourier component at each frequency 0, 1, ..., p // 2, over the p number tokens (not `=`)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    spectrum = t.fft.rfft(W_E[:-1], dim=0)
    return spectrum.abs().square().sum(dim=-1).sqrt()
    # END SOLUTION


def key_frequencies(W_E: Float[Tensor, "token d_model"], k: int) -> Int[Tensor, " k"]:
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

Which row isn't a number? With `rfft` the negative frequencies are implicit. If you drop the constant bin before ranking, how do you recover the original bin numbers?
</details>

**Make a prediction first:** if all three models learned the same task, how many of their five strongest frequencies do you expect them all to share?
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

Do the largest five represent five equally important waves?

<details>
<summary>Answer</summary>

No frequency occurs in all three lists. Seed 0 concentrates 95.3% of its non-constant embedding power in five frequencies, but three stand out even among those five. The bars show norms, so double the height means four times the power.
The equal weighting of the positive-frequency bins in the fraction works because $p$ is odd and each has a negative-frequency partner of the same size.

An embedding peak suggests a candidate frequency. It doesn't tell you what the rest of the model does with it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Restricted and excluded loss

How much of a checkpoint's performance survives if we keep only the pattern we expect from its final embedding? And what happens if we remove it?

[Nanda et al., §5.1](https://arxiv.org/pdf/2301.05217#page=8) vary the two inputs $a,b$ and Fourier-transform their grid for each output score. Their restricted loss keeps a constant term and waves in $a+b$ at the key frequencies. We'll try a **stricter 3-D variant**. We'll also constrain how each wave varies with the proposed answer $c$.

Centre the full cube as in Part 1. Let $P$ keep the legal modes of the five selected frequencies and their mirrors. On the training rows we'll compare cross-entropy using

- $P L$ for **restricted loss**, which keeps only those waves
- $L-P L$ for **excluded loss**, which removes them.

Both losses score the same training pairs. But each projection reads the model's scores for **every** input pair, the unseen ones included.

The sum of these logits is $L$, up to a constant per pair. The two losses needn't add up, since cross-entropy is nonlinear. A large gap between excluded loss and raw training loss tells us that deleting the selected waves damages these predictions. It leaves open how the network made the waves.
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

Write three functions. All take `logits` of shape `(p * p, p)` for *all* pairs, and a boolean `mask` of shape `(p, p, p)`. Use the supplied mask even when it selects modes outside the legal set.

`project_logits(logits, mask, p, keep)` centres the cube as in Part 1, takes `t.fft.fftn` over the three axes, multiplies by the mask, and transforms back with `t.fft.ifftn`. The real part is the part of the logits on the masked modes.
If `keep` is True return that. Otherwise return the centred logits minus that part (everything *except* the masked modes). Return shape `(p * p, p)`.

`restricted_loss(logits, rows, labels, mask, p)` is the mean cross-entropy, against `labels`, of the projected logits (`keep=True`) at the pairs in `rows` (indices into the `p * p` pairs). `excluded_loss(...)` is the same with `keep=False`. In both functions use the supplied labels in row order, including for the shuffled-label run.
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


def restricted_loss(logits: Float[Tensor, "pair p"], rows: Int[Tensor, " row"], labels: Int[Tensor, " row"], mask: Bool[Tensor, "ka kb kc"], p: int) -> Tensor:
    """Cross-entropy of the logits when only the masked modes are kept, on the pairs `rows`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return F.cross_entropy(project_logits(logits, mask, p, keep=True)[rows], labels)
    # END SOLUTION


def excluded_loss(logits: Float[Tensor, "pair p"], rows: Int[Tensor, " row"], labels: Int[Tensor, " row"], mask: Bool[Tensor, "ka kb kc"], p: int) -> Tensor:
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

Where should you apply the mask so that it selects frequencies rather than pairs? The two parts should add up to the centred cube.
</details>

<details>
<summary>Help - my losses are the same whether I keep or remove the modes.</summary>

Check that you pass `keep` through. Centre and project the entire cube before selecting training rows. Adding a constant to all scores of a pair changes its logits but leaves its loss unchanged.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def progress_measures(run: Run, key_freqs: Int[Tensor, " k"]) -> None:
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
**Make a prediction first:** in how many seeds will both of these events occur before held-out accuracy first reaches 50%?

- Restricted loss falls to 1 nat or below.
- Excluded loss reaches 1 nat or above at or after the first checkpoint with training accuracy of at least 99%.

Use the first qualifying checkpoint for each. The 1-nat line is a marker on the plot, separate from the accuracy thresholds we use to define grokking. For a single pair, a loss of 1 nat means a probability of about 37% on the right answer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for run, freqs in zip(main_runs, key_freqs):
    progress_measures(run, freqs)
for (name, run) in control_runs.items():
    progress_measures(run, key_frequencies(run.checkpoints["W_E"][-1], PLAN["n_key_frequencies"]))  # each control's own top five, for its own concentration


print(f"{'first checkpoint':<41}seed 0   seed 1   seed 2")
for label, spec in (
    ("restricted loss <= 1", {"key": "restricted_loss", "below": 1.0}),
    ("excluded loss >= 1 from fit onward", {"key": "excluded_loss", "above": 1.0}),
    ("held-out accuracy >= 0.5", {"key": "test_acc", "above": 0.5}),
    ("held-out accuracy >= 0.95", {"key": "test_acc", "above": 0.95}),
):
    crossings = []
    for run, fit in zip(main_runs, fit_steps):
        start = fit if spec["key"] == "excluded_loss" else 0
        crossings.append(first_step(run, **spec, after=start) if start is not None else None)
    print(f"{label:<41}" + "   ".join(f"{step!s:<6}" for step in crossings).rstrip())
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">first checkpoint                         seed 0   seed 1   seed 2
restricted loss &lt;= 1                     1600     1600     3400
excluded loss &gt;= 1 from fit onward       2800     3100     3000
held-out accuracy &gt;= 0.5                 4200     5100     7300
held-out accuracy &gt;= 0.95                4800     5800     8000</pre>
</details>

For each seed, put the two loss crossings and the first 50% held-out accuracy in order. Which parts of that order, if any, are the same in all three runs?

<details>
<summary>Answer</summary>

**Top panel.** In seed 0 the green line first crosses 1 at step 1,600 and the red one crosses back up at 2,800. Both precede 50% held-out accuracy at 4,200. Seed 1 has the same order. Seed 2 reverses the order of the loss crossings, yet both still precede 50%. The leads from the *later* loss crossing are 1,400, 2,000 and 3,900 steps.

These are first crossings. For example, the green line in seed 0 rises back above 1 near step 2,000. The dashed lines mark the later 95% crossings that meet the delay rule. Tiny losses below the plot floor are clipped.

**Bottom panels.** Orange shows the mean and range over three main seeds. Each control contributes one line for seed 0. Even the controls have five loudest frequencies. Those five together hold only about 12–15% of the non-constant embedding power at the end, compared with about 95% in the main runs. Neither control comes close to the main runs' final held-out accuracy.
</details>

## What does the filter do to a lookup table?

We measured restricted loss on training pairs. Suppose we took the same filtered logits and scored them on unseen pairs. Would that give us independent evidence for a generalising circuit?

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - follow a score around the table (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

All our retained waves depend on $d=(c-a-b)\bmod p$. Write their sum as $g(d)$. For true addition labels, write the restricted cross-entropy of **one** pair in terms of $g$. If you change the input pair, can the loss change? Give a reason this argument might fail for the shuffled training labels.

<details>
<summary>Hint</summary>

As $c$ runs over the answers, how often does each offset occur? Which offset does the correct answer select?
</details>

<details>
<summary>Solution</summary>

At $p=5$ the pair $(2,3)$ gives the scores $[g(0),g(1),g(2),g(3),g(4)]$. At $(3,3)$ the scores rotate one place to the right, and the target moves with them. Both losses equal

$$
-\log\frac{e^{g(0)}}{\sum_{d=0}^{p-1}e^{g(d)}} =
\log\left(\sum_{d=0}^{p-1}e^{g(d)}\right)-g(0).
$$

The same argument works for every pair, up to numerical error. A shuffled label can point to a different offset, so its numerator can change. Also, the **excluded** logits needn't be shifts of one template. This identity is specific to our restricted 3-D projection.
</details>

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - make a model with no generalisation

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

How much of the pattern can the projection supply on its own? Write `lookup_control` to test it. You'll get a full score table of shape `(p * p, p)`, indices of the training and held-out pairs, labels for just the held-out pairs in that order, and a mask from Part 1.

1. Copy the training rows into an otherwise zero table. This is your memoriser. Do not change the supplied scores.
2. Compare three tables, in order. Use the raw memoriser, the memoriser projected onto the mask, and a control where you shift the memoriser's scores one answer to the right (wrapping around) before projecting. Always project the entire cube. Keep the supplied `test_labels` fixed across all three tables, even if they differ from the addition labels.
3. For each, score only the held-out rows. Return a floating-point tensor of shape `(3, 2)` with columns **accuracy** (a fraction, using `argmax`, which picks the first maximum) and **mean cross-entropy** in nats.

**Make a prediction first:** will keeping seed 0's five frequency pairs leave the memoriser near chance on unseen inputs, make it moderately accurate or get almost every answer right?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def lookup_control(
    logits: Float[Tensor, "pair p"],
    train_rows: Int[Tensor, " train"],
    test_rows: Int[Tensor, " test"],
    test_labels: Int[Tensor, " test"],
    mask: Bool[Tensor, "ka kb kc"],
    p: int,
) -> Float[Tensor, "3 2"]:
    """Held-out accuracy and loss for the raw lookup, projected lookup and projected shifted lookup."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    lookup = t.zeros_like(logits)
    lookup[train_rows] = logits[train_rows]
    projected = project_logits(lookup, mask, p, keep=True)
    shifted = project_logits(lookup.roll(1, dims=-1), mask, p, keep=True)
    results = []
    for table in (lookup, projected, shifted):
        held_out = table[test_rows]
        accuracy = (held_out.argmax(-1) == test_labels).float().mean()
        results.append(t.stack([accuracy, F.cross_entropy(held_out, test_labels)]))
    return t.stack(results)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_lookup_control(lookup_control)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A zero score still contributes to the normalisation in a softmax. Are you selecting the held-out rows before or after projecting? Which axis does a shift of the answer affect?
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train_rows, test_rows = train_test_split(P, run0.config.train_fraction, run0.config.split_seed)
pairs, labels = make_modular_addition_dataset(P)
mask0 = addition_fourier_mask(P, key_freqs[0].tolist())
print(f"first unseen pair {pairs[test_rows[0]].tolist()}, target {int(labels[test_rows[0]])}, raw lookup predicts 0 on a tie")
results = lookup_control(exact_logits, train_rows, test_rows, labels[test_rows], mask0, P)
for name, (acc, loss) in zip(("raw lookup", "projected lookup", "projected shifted lookup"), results):
    print(f"{name:<26} accuracy {acc:.3f}   loss {loss:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">first unseen pair [69, 109], target 65, raw lookup predicts 0 on a tie
raw lookup                 accuracy 0.009   loss 4.727
projected lookup           accuracy 1.000   loss 4.465
projected shifted lookup   accuracy 0.000   loss 4.593</pre>
</details>

Where did the projected lookup get its answer to `[69, 109, =]`? Does this explain the entire early drop in restricted loss?

<details>
<summary>Answer</summary>

The lookup itself gave every answer the same score. The projection pools information across **all** pairs. Each memorised row contributes its peak at offset zero. Let $q=3831/12769$ be the share of rows with a peak, and $K$ the five chosen frequencies. For a score gap of 10 the retained wave is

$$
g(d)=\frac{2\cdot10q}{113}\sum_{k\in K}\cos(2\pi k d/113).
$$

Each stored peak contributes the same phase at each legal frequency. Averaging over the full table multiplies by $q$, the inverse transform over answers divides by 113, and a conjugate pair gives twice the cosine.
Every cosine reaches 1 at zero. No other offset does this because 113 is prime. So even this pure lookup gives the correct top answer on **every** pair after projection. Moving the stored peaks by one moves that maximum with them, giving zero accuracy.

Yet the projected loss of 4.465 is close to the uniform 4.727, far above 1.0. This particular lookup doesn't reproduce the size of the early loss drop. To test generalisation, always go back to the **unfiltered** predictions on unseen pairs.
</details>

Here the 1-nat line still separates this lookup from the trained models. Does it always? Make the same memoriser more confident. It learns nothing new, and only its scores grow from ±5 to ±200:

```python
strong = exact_addition_logits(P, correct=200., incorrect=-200.)
print(lookup_control(strong, train_rows, test_rows, labels[test_rows], mask0, P))
```

**Make a prediction first:** which of the three losses will fall below 1 nat, if any?

<details>
<summary>Answer</summary>

Only the projected lookup, and it falls far below the line, to **0.118**. The raw lookup stays at 4.727, because the unseen rows are still blank. The shifted one gets worse, 5.227, because it's now confidently wrong.

Its restricted loss on the *training* pairs is 0.118 too, by the argument of the last exercise. So a memoriser with large scores crosses our 1-nat line without ever adding. The crossing in our runs therefore can't prove, on its own, that a model had started to generalise. It also doesn't show that our models were such memorisers. We didn't compare the size of their scores.
</details>

## Try it yourself - change the data

First run the cell as written, with `train_fraction = 0.2` and seed 0. Compare both crossing times with the 30% run for that seed. The 20% run took about 46 seconds on our GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train_fraction = 0.2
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

What happens to the first 99% training and 95% held-out crossings when we go from 30% to 20%?

<details>
<summary>Answer</summary>

At 20% the model fits its 2,554 training pairs by step 200, just as early as at 30%. Held-out accuracy ends at 0.020 without reaching 0.95 within 12,000 steps. The fit occurred on schedule. The generalisation crossing was missing.
</details>

Now set `train_fraction` to `0.1` or `0.25`. Predict which thresholds the model will reach, then rerun the cell. Save the other fractions for the quiz.

## Try it yourself - a cross-entropy that keeps its gradient

There is a quieter way for a training run to stall.
Once a model is very sure of an answer, the softmax probability of the right class rounds to exactly 1 in 32-bit arithmetic, and the usual gradient of the cross-entropy at that class, `p - 1`, is exactly 0, while the gradients at the other classes are tiny but not zero.
The gradient no longer sums to zero, even though adding a constant to all logits changes nothing. [Barron et al. (2026)](https://arxiv.org/abs/2610.31642) call this **softmax collapse**. Could it contribute to the training spikes we saw?

We'll try a narrower change than the paper's full fix. Leave the forward pass alone and reconstruct the target gradient as minus the sum of the others. First check a single example with a correct prediction and a margin of 20 against a float64 reference.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

class ConservingCrossEntropy(t.autograd.Function):
    """Cross-entropy with the gradient p - y, where the target class's entry is computed as minus the sum of the other classes' entries."""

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

**Make a prediction first:** with this change to the gradient, will seed 0 cross 95% accuracy earlier, later or at the same recorded step? We'll also check the largest held-out loss from step 6,000 onward, still measured with ordinary cross-entropy.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

conserving_run = run_and_measure(TrainConfig(), "try_it_conserving", keep=False, loss_fn=ConservingCrossEntropy.apply)
print(
    "usual cross-entropy, seed 0:      held-out accuracy >= 0.95 at step "
    f"{first_step(run0, 'test_acc', above=0.95)}, "
    "largest held-out loss from step 6000: "
    f"{float(run0.history['test_loss'][run0.steps >= 6000].max()):.4f}"
)
print(
    "conserving cross-entropy, seed 0: held-out accuracy >= 0.95 at step "
    f"{first_step(conserving_run, 'test_acc', above=0.95)}, "
    "largest held-out loss from step 6000: "
    f"{float(conserving_run.history['test_loss'][conserving_run.steps >= 6000].max()):.4f}"
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">usual cross-entropy, seed 0:      held-out accuracy &gt;= 0.95 at step 4800, largest held-out loss from step 6000: 0.0095
conserving cross-entropy, seed 0: held-out accuracy &gt;= 0.95 at step 4800, largest held-out loss from step 6000: 0.0000</pre>
</details>

Did changing the gradient move both measurements together?

<details>
<summary>Answer</summary>

The usual float32 target gradient vanished in our single example. Reconstructing it gave the float64 result to float32 precision. Both training runs first reached 95% at step 4,800.
The maximum held-out loss from step 6,000 fell from 0.0095 to a value that rounds to 0.0000. This one seed gives a reason to investigate late spikes further. It can't tell us whether the typical crossing time changes.
</details>

## Summary of 3️⃣

| Claim | Evidence |
| --- | --- |
| Generalisation can lag the fit. | Three initialisations on one split cleared our delay rule. Neither single-seed training control did. |
| Addition-aligned logits change before the main accuracy rise. | Both 1-nat crossings preceded 50% held-out accuracy in all three main runs, even though their order varied. |
| Correct filtered answers, or a low restricted loss, don't establish a generalising circuit. | A lookup with blank held-out rows scored perfectly after projection. Shifting its stored answers reversed that result. With larger scores the same lookup also crossed the 1-nat line. |
| Better gradients needn't change the recorded crossing. | The target gradient recovered on a known example. The crossing stayed at the same checkpoint for seed 0. |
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
How sensitive is the delay to what you train on? You'll predict the results of eight more training runs and revisit two checkpoints from your main runs.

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

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A ranking gives one point for every pair of runs you put in the right order. Write `=` when you think two runs land within 300 steps of each other.
There are 17 points in total. The word question gives 2 points for the right category. Your score stays in your notebook.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The measure.** For Q1–Q4 use $t_2$, the first saved step where **unfiltered held-out accuracy reaches at least 0.95**. A crossing counts even if $t_2-t_1$ is too short for grokking. Check every 100 steps up to **and including** step 12,000.

Use seeds 0 and 1. Find each crossing separately, then take their arithmetic mean. For example, your main runs give $(4800+5800)/2=5300$. If **either seed** misses, there is no observed two-seed mean. Choose **e** on an interval question and rank that setting last in Q2, tying any missing means. A crossing at exactly step 12,000 is a hit.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Half the table &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 4 points

**From the lesson.** You trained on 30% of the table (`train_fraction=0.3`) and measured when held-out accuracy reached 0.95.

**This question changes.** The model sees half of the table. The split uses the same permutation, so the training set grows and the held-out set shrinks.

```diff
- run_and_measure(TrainConfig(), name)
+ run_and_measure(TrainConfig(train_fraction=0.5), name)
```

**Where does the two-seed mean of $t_2$ fall? Choose e if either seed misses.**

| a | b | c | d | e |
|---|---|---|---|---|
| below 300 | 300 to 1,000 | 1,000 to 3,000 | 3,000 to 6,000 | 6,000 or more, or a miss |

## Q2. Three amounts of data &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Moving from 20% to 30% of the table changed whether seed 0 crossed within budget. Will a further ten percentage points matter as much as the next ten?

**This question changes.** Three fractions, with a train fraction of 0.3 (A, your run), 0.4 (B) and 0.5 (C), seeds 0 and 1.

```diff
- run_and_measure(TrainConfig(), name)
+ run_and_measure(TrainConfig(train_fraction=fraction), name)   # A: 0.3     B: 0.4     C: 0.5
```

**Rank A, B and C** by mean $t_2$, earliest first, for example `A < B = C`. Use `=` for means at most 300 steps apart.

## Q3. A weaker pull &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** With decay 1.0 the two-seed mean was 5,300 steps. With decay zero, seed 0 finished at 0.031 held-out accuracy.

**This question changes.** Set weight decay to 0.3 and keep the learning rate fixed.

```diff
- run_and_measure(TrainConfig(), name)
+ run_and_measure(TrainConfig(weight_decay=0.3), name)
```

**Where does the two-seed mean of $t_2$ fall? Choose e if either seed misses.**

| a | b | c | d | e |
|---|---|---|---|---|
| below 2,000 | 2,000 to 5,000 | 5,000 to 9,000 | 9,000 through 12,000 inclusive | at least one miss |

## Q4. A smaller modulus &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** Each full-batch update sees the whole training set. When you change the modulus you change both the number of examples and the number of possible answers.

**This question changes.** Train on half the table as in Q1, now modulo 59. Compare that with half the mod-113 table. The training sets contain 1,740 and 6,384 pairs respectively.

```diff
- run_and_measure(TrainConfig(), name)
+ run_and_measure(TrainConfig(p=59, train_fraction=0.5), name)
```

**Where does the two-seed mean of $t_2$ fall? Choose e if either seed misses.**

| a | b | c | d | e |
|---|---|---|---|---|
| below 300 | 300 to 600 inclusive | above 600, below 1,500 | 1,500 to 3,000 | 3,000 or more, or a miss |

## Q5. Read the embedding early &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 2 points

**From the lesson.** You chose each run's five key frequencies once, on its final checkpoint. Seed 0 reaches a held-out accuracy of 0.95 at step 4,800, and its restricted loss first reaches 1.0 or less at step 1,600.

**This question changes.** You choose them at step 500 instead (checkpoint 5), after the fit and before the 1-nat crossing of restricted loss.

```diff
- key_frequencies(main_runs[seed].checkpoints["W_E"][-1], 5)
+ key_frequencies(main_runs[seed].checkpoints["W_E"][5], 5)   # step 500, seeds 0 and 1
```

For each seed, count how many of its final five frequencies are in its own top five at step 500. **Which word describes the smaller of those two counts?** Use **none** for 0, **some** for 1 or 2 and **most** for 3 or more.

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** unless a table says otherwise, each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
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
        "Q1": Interval("b", points=4),
        "Q2": Ranking("C < B < A"),
        "Q3": Interval("e", points=4),
        "Q4": Interval("c", points=4),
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

**Answer: b.** The mean is 600 steps. Even if training accuracy had already crossed 99% at initialisation, neither run could have the 1,000-step delay our grokking rule requires.

**The mental model.** Changing the fraction from 20% to 30% already changed whether seed 0 crossed within budget. With half the table, more pairs constrain a shared rule and there are more individual examples to memorise. That suggests earlier generalisation, though it doesn't predict a precise step.

If you chose c or higher, compare the nearly ninefold reduction in steps with the change in examples per step. At 50% the mean run has processed $600\times6384$ examples at the crossing, versus $5300\times3831$ at 30%. Larger batches alone wouldn't explain that difference at a fixed number of examples processed.
</details>

<details>
<summary>Reveal - Q2: three amounts of data</summary>

| run | train fraction | step of first held-out accuracy >= 0.95, each seed | mean |
| --- | --- | --- | --- |
| A (your run) | 0.3 | 4,800, 5,800 | 5,300 |
| B | 0.4 | 1,100, 1,300 | 1,200 |
| C | 0.5 | 500, 700 | 600 |

**Answer: `C < B < A`.** Every seed of C is earlier than every seed of B, and every seed of B earlier than every seed of A. B and C are 600 steps apart, which is more than the 300-step tolerance.

**The mental model.** The 20% run did not reach the threshold, so extrapolating a straight line from that setting is risky. The move from 30% to 40% saves 4,100 steps. The move from 40% to 50% saves 600.

If you wrote `B = C`, the absolute difference is much smaller than the first one, but still twice our tolerance. The fractions also change which pairs are left to score, so we can't attribute all of that difference to faster learning.
</details>

<details>
<summary>Reveal - Q3: a weaker pull</summary>

| run | step of first held-out accuracy >= 0.95, each seed | final held-out accuracy, each seed |
| --- | --- | --- |
| weight decay 1.0 (your run, seeds 0 and 1) | 4,800, 5,800 | 1.000, 1.000 |
| weight decay 0.3 | not reached, not reached | 0.142, 0.153 |

**Answer: e.** Neither seed crossed in 12,000 steps. We don't know when or whether either run would reach 95%.

**The mental model.** Recall the decay-only multiplier from Part 2. Matching the shrinkage of 5,300 steps at decay 1.0 would take roughly $5300/0.3\approx17{,}700$ steps at decay 0.3. That makes a miss plausible. It's a rough comparison because the gradient updates also change.

If you chose d, check what value you assigned to the no-decay control. Its last checkpoint is a time limit, so interpolating as though it had crossed there is misleading.
</details>

<details>
<summary>Reveal - Q4: a smaller modulus</summary>

| run | step of first held-out accuracy >= 0.95, each seed | mean |
| --- | --- | --- |
| p = 113, fraction 0.5 | 500, 700 | 600 |
| p = 59, fraction 0.5 | 1,000, 800 | 900 |

**Answer: c.** With the same share of the table, the smaller modulus takes 300 steps longer on average.

**The mental model.** The faster outcomes with more data in Q2 suggest paying attention to how many examples support the rule. Here the smaller table supplies fewer examples per step but has fewer answers to compete with. The differences between these runs were 500 steps for seed 0 and just 100 for seed 1.

If you chose a or b, fewer classes didn't guarantee fewer updates. If you chose d or e, both crossings were still within 1,000 steps. Two seeds can't establish a scaling law for the modulus.
</details>

<details>
<summary>Reveal - Q5: read the embedding early</summary>

| seed | final five | top five at step 500 | in common | held-out accuracy at step 500 |
| --- | --- | --- | --- | --- |
| 0 | 1, 2, 8, 21, 42 | 1, 8, 17, 21, 49 | 3 (1, 8, 21) | 0.023 |
| 1 | 1, 18, 45, 55, 56 | 1, 18, 20, 45, 56 | 4 (1, 18, 45, 56) | 0.053 |

**Answer: most.** The smaller count is 3. At step 200, the first recorded fit, the two counts were already 3 and 4.

**The mental model.** The embedding peaks in Part 3 suggested looking for individual waves. At step 500 the model already ranks several of the eventual peaks highly, even though its unfiltered predictions on unseen pairs are poor.

If you chose "none" or "some", try a control. Compare each early list with the *other* seed's final list. Each shares just frequency 1 with the other seed. Two independent uniform sets of five out of 56 would share $5\times5/56\approx0.45$ frequencies on average.
That's a scale for comparison, not a null distribution for two checkpoints on the same trajectory. Early overlap doesn't tell us that a circuit can already solve the task.
</details>

## What this quiz tested

- **Q1 and Q2.** More training pairs brought the 95% crossing forward, sometimes far enough to fail the delay rule.
- **Q3.** A run that hasn't crossed yet has an unknown crossing time.
- **Q4.** Holding the fraction fixed changes the training set size when the modulus changes.
- **Q5.** The identity of several large embedding frequencies was visible well before high held-out accuracy.

## Try it yourself - reproduce one result

Try a weight decay between 0.3 and 1.0 on seed 0. Use the decay-only estimate above to predict when it might cross, then compare the curves.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_weight_decay = 0.6
my_run = run_and_measure(TrainConfig(weight_decay=my_weight_decay), "my_weight_decay", keep=False)
print(f"weight decay {my_weight_decay}: held-out accuracy >= 0.95 at step {first_step(my_run, 'test_acc', above=0.95)}; final held-out accuracy {float(my_run.history['test_acc'][-1]):.3f}")
plt.plot(run0.steps, run0.history["test_acc"], label="weight decay 1.0 (your run)")
plt.plot(my_run.steps, my_run.history["test_acc"], label=f"weight decay {my_weight_decay}")
plt.title("How does weight decay change the crossing? Seed 0")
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

The next two cells are optional. The first defines the measurements. The second trains eight models (about 11 minutes in all on our GPU), reuses the main checkpoints for Q5 and checks each answer against the runs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mean_crossing(steps: list[int | None]) -> float | None:
    """A two-seed mean is only observed if both seeds crossed."""
    first, second = steps
    if first is None or second is None:
        return None
    return (first + second) / 2


def letter(value: float | None, edges: list[float]) -> str:
    """Three finite edges reserve e for misses. Four put late crossings and misses in e."""
    return "e" if value is None else "abcde"[sum(value >= edge for edge in edges)]


def how_many(n: int) -> str:
    return "none" if n == 0 else "some" if n <= 2 else "most"


def quiz_run(name: str, **changes) -> list[int | None]:
    """Seeds 0 and 1 of the main recipe with `changes`: the step of the first held-out accuracy >= 0.95, for each."""
    steps = []
    for seed in (0, 1):
        run = run_and_measure(TrainConfig(seed=seed, **changes), f"quiz_{name}", keep=False)
        steps.append(first_step(run, "test_acc", above=0.95))
        print(f"{name}, seed {seed}: held-out accuracy >= 0.95 at step {steps[-1]}, final held-out accuracy {float(run.history['test_acc'][-1]):.3f}")
        del run
    return steps


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

quiz_steps = {"0.3 (your run)": [first_step(main_runs[0], "test_acc", above=0.95), first_step(main_runs[1], "test_acc", above=0.95)]}
for fraction in (0.4, 0.5):
    quiz_steps[f"fraction {fraction}"] = quiz_run(f"fraction{fraction}", train_fraction=fraction)
quiz_steps["weight decay 0.3"] = quiz_run("wd0.3", weight_decay=0.3)
quiz_steps["p = 59,\nfraction 0.5"] = quiz_run("p59", p=59, train_fraction=0.5)
means = {name: mean_crossing(steps) for name, steps in quiz_steps.items()}
print("your run, seeds 0 and 1:", quiz_steps["0.3 (your run)"])

shared, swapped = [], []
for step in (200, 500, 1000):
    for seed in (0, 1):
        early = key_frequencies(main_runs[seed].checkpoints["W_E"][step // PLAN["checkpoint_every"]], 5)
        common = len(set(early.tolist()) & set(key_freqs[seed].tolist()))
        if step == 500:
            shared.append(common)
            swapped.append(len(set(early.tolist()) & set(key_freqs[1 - seed].tolist())))
        print(f"Q5: seed {seed}, step {step}: top five {sorted(early.tolist())}, final five {sorted(key_freqs[seed].tolist())}, "
              f"{common} in common, held-out accuracy {float(main_runs[seed].history['test_acc'][step // PLAN['checkpoint_every']]):.3f}")
print(f"Q5: at step 500, overlap with own final five {shared}, with other seed's {swapped}")
utils.plot_quiz_runs(quiz_steps, cap=PLAN["steps"], shared=shared, swapped=swapped)

# Check the observations behind the rankings and the distinction between a late crossing and a miss.
assert letter(means["fraction 0.5"], [300, 1000, 3000, 6000]) == quiz.questions["Q1"].key, "Q1 key has drifted"
q2_means = {"A": means["0.3 (your run)"], "B": means["fraction 0.4"], "C": means["fraction 0.5"]}
assert None not in q2_means.values(), "Q2 reveal shows two crossings for each setting. A seed now missed."
q2_order = Ranking.from_values(q2_means, eps=300)
assert q2_order.grade(quiz.questions["Q2"].key_text)[0] == q2_order.out_of, "Q2 key has drifted"
assert letter(means["weight decay 0.3"], [2000, 5000, 9000]) == quiz.questions["Q3"].key, "Q3 key has drifted"
assert quiz_steps["weight decay 0.3"] == [None, None], "Q3 reveal shows two misses. Check the individual crossings."
assert letter(means["p = 59,\nfraction 0.5"], [300, 600, 1500, 3000]) == quiz.questions["Q4"].key, "Q4 key has drifted"
assert how_many(min(shared)) == quiz.questions["Q5"].key, "Q5 key has drifted"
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
<details>
<summary>Help - how should I read this figure?</summary>

The left panel shows each seed separately. A short horizontal line marks a two-seed mean where both crossings were observed. Crosses above the time axis mark misses, so the weaker-decay setting has no mean. The right panel counts the frequencies shared between an early embedding and the same seed's final embedding, with the other seed as a control.
</details>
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

- **Mechanism.** The two losses describe a filtered output. Our lookup control shows why we'd also want to intervene inside the model. For instance, remove the selected wave components from the embedding of a saved checkpoint and compare the raw held-out loss against removal of other frequencies matched in number and, where possible, removed norm.
- **Choice of frequencies.** The five largest final peaks are a retrospective choice. Varying their number changes the projections. To test a prediction made during training, fix a rule based only on what is visible then and evaluate it on new runs.
- **Splits and seeds.** All three main runs use the same 8,938 held-out pairs. Changing the training fraction or modulus changes the held-out set too. The quiz gives two initialisations per new setting and no replication across splits.
- **Time.** We stop at 12,000 steps. Misses could cross later, and a crossing needn't last.

## Questions to try

1. **The late weights.** Track excluded loss and weight norm after the first 95% crossing. Do they stop changing when accuracy saturates?
2. **Does an MLP grok?** Train a two-token MLP on 70% of the mod-13 table with weight decay. Apply the same delay rule. What changes at $p=113$?
3. **Why do seeds differ so much?** The three main seeds grok at 4,800, 5,800 and 8,000 steps. Look at their restricted-loss curves. Do most of the differences between the seeds come before the first crossing of 1 nat, or after it?
4. **Late-stage generalisation collapse (an exercise).** Train the main recipe for 120,000 steps with `checkpoint_every=1000`. That means ten times as many updates while keeping the same number of checkpoints. Check the held-out accuracy at the end.
   The paper *Late-Stage Generalization Collapse in Grokking* (Prakash and Martin, 2026, [arXiv 2602.02859](https://arxiv.org/abs/2602.02859)) reports models that grok and later lose their generalisation ("anti-grokking").
   Does yours? For a simple spectral check, flatten and randomly permute the entries of `W_in`, reshape to $m\times n$ and centre and scale to unit entry variance. Call this $X$.
   Compare the largest eigenvalue of $XX^\top/n$ with the Marchenko–Pastur upper edge $(1+\sqrt{m/n})^2$ for independent standardised entries. Repeat the shuffle to check variability. The edge is an asymptotic reference, so a single exceedance doesn't diagnose collapse.
5. **A measurement that a lookup can't fool.** Set the *training* rows of the score table to zero before you project, and keep the rows of the unseen pairs. A pure lookup is then blank everywhere, and its loss is exactly $\log(113)$. The exact table still gets every unseen pair right. Apply this to the checkpoints between steps 1,600 and 4,800 of seed 0. How much of the early drop in restricted loss is left?
6. **A different split.** Change `split_seed` to draw other held-out pairs. Does the grokking step move by more than the seed-to-seed spread you saw?

## Further reading

- Power et al., [*Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*](https://arxiv.org/abs/2201.02177) (2022), where grokking was first described.
- Nanda et al., [*Progress Measures for Grokking via Mechanistic Interpretability*](https://arxiv.org/abs/2301.05217) (2023), the source of the restricted and excluded loss, and of the one-layer model of 1.5.2.
- Barron et al., [*A Fix for Softmax and Cross-Entropy*](https://arxiv.org/abs/2610.31642) (2026), the failure the Try it above addresses.
- Prakash and Martin, [*Late-Stage Generalization Collapse in Grokking*](https://arxiv.org/abs/2602.02859) (2026), the source of question 4.
- Next on the core route: [18.1](../../../chapter18_intrinsic_interpretability/exercises/part1_concept_bottlenecks_backpacks_iit/18.1_Concept_Bottlenecks_Backpacks_and_Interchange_Intervention_Training_exercises.ipynb), where the model is built so that you can intervene on named parts.
- Optional next in this chapter: [17.2](../../../chapter17_training_dynamics/exercises/part2_induction_head_emergence/17.2_Induction_Heads_from_Hand-Built_Circuits_to_Pythia_exercises.ipynb), where you build a copying circuit by hand and then look for its heads in a trained model.
'''
