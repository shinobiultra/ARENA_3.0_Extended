# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Stable affine memory", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "Local and selective paths", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "Blocks, caches and the language model", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Released weights and a memory organism", "icon": "4-circle-fill", "subtitle": "(15%)"},
    {"title": "What does Δ do in the real model?", "icon": "5-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [5.3] Mamba from Scratch
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-00.png" width="350">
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
Here is a memory you can hold in one line. Write a value into a state at the first of seven tokens, keep it through four more, then erase it, and the state reads `[1, 1, 1, 1, 0, 0, 0]`. Two rivals fail this in opposite ways.
A convolution of width 8 sees only the last 8 tokens, so a value written 32 tokens ago is gone (its read is wrong by the whole value: an error of 1.000).
Attention can find the write at any distance, but it has no way to *erase* one, so after the erase it still hands the old value back. A Mamba layer gets both from one idea: let the model choose, token by token, how fast to forget and how hard to write.

We'll build that idea from nothing: a scalar differential equation, a selective scan, a Mamba block with its cache, and a language model. Then we'll load the released `state-spaces/mamba-130m-hf` weights into your model.
Two numbers from this section, both from real runs: your model's logits match the released model's to within 1.2e-4 (the largest difference over four prompt tokens), and the released Mamba-130M, shown a digit paired with a key 188 tokens earlier among 62 other key-digit pairs, recalls the digit 31% of the time, against 10% by chance.
Erase its recurrent state right after it reads that pair and recall falls to 8%, which is chance.

We study a scalar toy, a tiny random Mamba (for tests only; nothing is trained anywhere in this section), an analytic memory "organism" in which we know the right answer, and then Mamba-130M, pinned to a revision and downloaded from Hugging Face.
The organism is not a claim about what Mamba-130M learned. The last part is where we ask that.

In this section you will:

- discretise a state-space model and run it as a recurrence and as a parallel scan;
- build the selective scan, the Mamba block, the cache and a full language model;
- load the released 130M weights and match its logits;
- see what Δ does token by token in the real model;
- test the real model's memory with state ablations that should hurt, and a convolution-only control that should not remember.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.1] Transformers from Scratch and [0.3] Optimization.

[5.1] [Gemma from Scratch](../part1_gemma_from_scratch/5.1_Gemma_from_Scratch_exercises.ipynb) builds RMSNorm and a decoder cache too, and is a good warm-up, but isn't needed here.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Stable affine memory

A state-space model is a leaky bucket with a dial. You'll turn a continuous-time memory into a one-step update, run it as a loop, and then rewrite the loop as a scan that can run in parallel.

> ##### Learning Objectives
>
> - Understand the decay factor exp(Δ·A) as the share of the old state that survives one step, and why a negative A keeps it between 0 and 1
> - Implement exact zero-order-hold discretisation of a scalar state-space model
> - Implement the recurrence as a sequential scan and as an associative (parallel) scan
> - Compare the two on every state and on gradients

### 2️⃣ Local and selective paths

Mamba reads each token two ways: through a short convolution that sees the last few tokens, and through a scan whose step size, input and readout all depend on the current token. You'll build both.

> ##### Learning Objectives
>
> - Understand what "selective" adds to a fixed state-space model
> - Implement a causal depthwise convolution and test that the future cannot leak into it
> - Implement token-dependent Δ, B and C, and the gated selective scan, in recurrent and parallel form

### 3️⃣ Blocks, caches and the language model

You'll wrap the scan in a Mamba block (RMSNorm, a gated mixer, a residual path), teach it to run one token at a time from a cache that doesn't grow, and stack 24 of them into a language model.

> ##### Learning Objectives
>
> - Implement RMSNorm, the Mamba mixer and the residual block
> - Implement one-token recurrent inference with a convolution cache and an SSM cache
> - Build a tied-embedding language model and a greedy generator that uses the cache
> - Understand why the cache stays the same size however long the prompt is

### 4️⃣ Released weights and a memory organism

Does your model compute what the released one computes? You'll load the Mamba-130M weights, match its hidden states, logits, cache and greedy tokens, and then build a small analytic model of memory where we know the right answer.

> ##### Learning Objectives
>
> - Implement a strict weight mapper and a parity check against Hugging Face
> - Understand parity as the evidence that you built the released architecture
> - Implement a state intervention
> - Compare a selective state, a finite convolution and attention on WRITE, HOLD, READ and ERASE

### 5️⃣ What does Δ do in the real model?

In Part 2 Δ was one number. In the real model it is 1,536 numbers per layer for every token. You'll read it, and then test whether the real model remembers a key-digit pair, and whether its recurrent state is where the memory lives.

> ##### Learning Objectives
>
> - Understand Δ as how hard a token writes and how fast the old state decays
> - Implement a hook that reads Δ per token, and compare classes of token against shuffled labels
> - Measure recall as the rank of the right digit among the ten digits
> - Implement a state ablation by editing the cache, and use controls that should fail

### 🎯 Held-out Quiz

Five predictions about runs we did and haven't shown you.

### ☆ Bonus

The limits of what this section shows, a float-rounding anomaly hunt, selective memory against fixed parameters, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The whole section, quiz included, runs in about a minute on a laptop RTX 5090 (62 seconds for the notebook, peaking at about 6.7 GB of GPU memory), once the downloads are done: Mamba-130M (about 0.5 GB) and a sample of the Pile (about 30 MB).
Parts 1 to 4 are small and run on a CPU in seconds. Part 5 runs the released model one token at a time on 200 prompts per setting, and on a CPU it is slow: a run on a busy 24-core CPU was still in the recall sweep of Part 5 after 22 minutes.
Use a GPU for Part 5.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import gc
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter5_modern_architectures"
section = "part3_mamba_from_scratch"
# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part3_mamba_from_scratch.tests as tests
import part3_mamba_from_scratch.utils as utils

MAIN = __name__ == "__main__"

REAL_MAMBA_MODEL_ID = "state-spaces/mamba-130m-hf"
REAL_MAMBA_REVISION = "1e76775f628fbf1350fbe4dbb3d971ba64af25a1"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Stable affine memory
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A leaky bucket you can solve by hand

A state-space model (SSM) is a leaky bucket. The state $h$ is the water level. Water leaks out at a rate set by $A$ (negative, so the level decays), and the input $u$ pours in through a tap of width $B$:

$$\frac{dh}{dt} = A\,h + B\,u.$$

A computer takes steps, not a continuous flow. Pick a step size $\Delta$, hold the input fixed during the step, and solve the equation exactly over it. The answer is the same affine update every step:

$$h_\text{next} = \bar a\, h + \bar b\, u, \qquad \bar a = e^{\Delta A}, \quad \bar b = \frac{e^{\Delta A} - 1}{A}\,B.$$

$\bar a$ is the share of the old water that survives one step. Mamba writes $A = -\exp(A_\text{log})$, so $A$ is negative whatever $A_\text{log}$ the model learns, and $\bar a$ always lies between 0 and 1: the state can only fade, never blow up.

**Make a prediction first:** take $A = -2$, $B = 3$ and $\Delta = 0.5$. Will $\bar a$ be above or below one half? And does doubling $\Delta$ make it bigger or smaller?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `stable_continuous_A` and `discretize_scalar_ssm_exact`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-12 minutes on this exercise.
> ```

Implement `stable_continuous_A(A_log)`, which returns $-\exp(A_\text{log})$ as a float32 tensor, and `discretize_scalar_ssm_exact(A, B, delta)`, which returns $(\bar a, \bar b)$ from the formulas above.
Raise a `ValueError` if any entry of `A` is zero (the formula divides by $A$). Use `t.expm1` for $e^x - 1$, which stays accurate when $\Delta A$ is tiny.

Mamba's selective scan, which you'll build in Part 2, uses a simpler input term, $\bar b = \Delta\,B\,u$. This exact version is the anchor it approximates.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def stable_continuous_A(A_log: t.Tensor) -> t.Tensor:
    """Parameterize a diagonal continuous-time transition with negative entries."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def stable_continuous_A(A_log: t.Tensor) -> t.Tensor:
    """Parameterize a diagonal continuous-time transition with negative entries."""

    return -t.exp(A_log.float())
# END SOLUTION


# EXERCISE
def discretize_scalar_ssm_exact(
    A: t.Tensor,
    B: t.Tensor,
    delta: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Exact zero-order-hold discretization for dh/dt = A h + B u."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def discretize_scalar_ssm_exact(
    A: t.Tensor,
    B: t.Tensor,
    delta: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Exact zero-order-hold discretization for dh/dt = A h + B u."""

    if bool((A == 0).any()):
        raise ValueError("A must be nonzero for this closed form.")
    a_bar = t.exp(delta * A)
    b_bar = t.expm1(delta * A) / A * B
    return a_bar, b_bar
# END SOLUTION


# HIDE
if MAIN:
    tests.test_continuous_discretization_exact(stable_continuous_A, discretize_scalar_ssm_exact)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The decay is `t.exp(delta * A)`. The input coefficient is `t.expm1(delta * A) / A * B`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the numbers from the prediction. Run your functions on $A = -2$ ($A_\text{log} = \ln 2$), $B = 3$, once with $\Delta = 0.5$ and once with $\Delta = 1$:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

A = stable_continuous_A(t.log(t.tensor(2.0)))
a_half, b_half = discretize_scalar_ssm_exact(A, t.tensor(3.0), t.tensor(0.5))
a_double, _ = discretize_scalar_ssm_exact(A, t.tensor(3.0), t.tensor(1.0))
print(f"A = {A.item():+.1f}: with delta = 0.5, a_bar = {a_half.item():.4f} and b_bar = {b_half.item():.4f}; with delta = 1, a_bar = {a_double.item():.4f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">A = -2.0: with delta = 0.5, a_bar = 0.3679 and b_bar = 0.9482; with delta = 1, a_bar = 0.1353</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

$\bar a = e^{-1} = 0.368$, below one half: after half a second, more than half the old state has leaked away. Doubling $\Delta$ gives $e^{-2} = 0.135$, smaller still. A bigger step leaves less of the past behind.
That is the dial Mamba hands to the model in Part 2: a large $\Delta$ means "forget what you held and take this token in", a small $\Delta$ means "hold".
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `sequential_affine_scan`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Running a state-space model means applying the update once per token, in order: $h_t = a_t\,h_{t-1} + b_t$. Implement `sequential_affine_scan(a, b, initial_state)`, where `a` and `b` have shape `(batch, seq, ...)`.
It should return every state, stacked along the sequence axis (axis 1), starting from `initial_state` (zeros if it is `None`).

The test checks three steps you can do by hand: start at $h = 2$ with $a = [0.5, 0.25, 1]$ and $b = [1, -1, 3]$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def sequential_affine_scan(
    a: t.Tensor,
    b: t.Tensor,
    initial_state: t.Tensor | None = None,
) -> t.Tensor:
    """Apply h_t = a_t * h_(t-1) + b_t from left to right."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def sequential_affine_scan(
    a: t.Tensor,
    b: t.Tensor,
    initial_state: t.Tensor | None = None,
) -> t.Tensor:
    """Apply h_t = a_t * h_(t-1) + b_t from left to right."""

    if a.shape != b.shape or a.ndim < 2:
        raise ValueError("a and b must have the same shape with sequence on axis 1.")
    state = t.zeros_like(b[:, 0]) if initial_state is None else initial_state.to(b)
    states = []
    for position in range(a.shape[1]):
        state = a[:, position] * state + b[:, position]
        states.append(state)
    return t.stack(states, dim=1)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_sequential_affine_scan_manual(sequential_affine_scan)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Loop over `range(a.shape[1])`. Start from `t.zeros_like(b[:, 0])` when there is no initial state, update `state = a[:, position] * state + b[:, position]`, keep each new state, and `t.stack(states, dim=1)` at the end.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Running the loop in parallel

The loop in the last exercise takes $T$ steps in order. Training wants all $T$ states at once, and a GPU is built to do many things at once. The trick is to treat each step as a function.
Step $t$ is the affine map $h \mapsto a_t h + b_t$, and two affine maps compose into one: apply $(a_L, b_L)$ and then $(a_R, b_R)$ and you get $h \mapsto a_R a_L\, h + (a_R b_L + b_R)$.
Composition is associative, so the state after $t$ steps is a *prefix sum under composition*, and a prefix sum does not need a loop.
It can be built in $\log_2 T$ rounds, combining each position with the one $1, 2, 4, \dots$ steps before it (the Hillis-Steele scan). With four tokens:

```
round 0:   f1    f2      f3         f4
round 1:   f1    f2∘f1   f3∘f2      f4∘f3
round 2:   f1    f2∘f1   f3∘f2∘f1   f4∘f3∘f2∘f1
```

Apply each of those four prefixes to the initial state and you have every $h_t$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `compose_affine_updates` and `parallel_affine_scan`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Implement `compose_affine_updates(a_left, b_left, a_right, b_right)`, which returns the pair that applies the left update first and the right update second.
Then implement `parallel_affine_scan(a, b, initial_state)` as the doubling scan above: at offset $1, 2, 4, \dots$ replace every position $i \ge$ offset by the composition of the pair at $i - $ offset (left) and the pair at $i$ (right).
Finish by applying each prefix pair to the initial state.

The tests check the composition against applying the two updates one after the other, every state against your sequential scan on random inputs, and that gradients flow.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def compose_affine_updates(
    a_left: t.Tensor,
    b_left: t.Tensor,
    a_right: t.Tensor,
    b_right: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Compose the right affine update after the left affine update."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def compose_affine_updates(
    a_left: t.Tensor,
    b_left: t.Tensor,
    a_right: t.Tensor,
    b_right: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Compose the right affine update after the left affine update."""

    return a_right * a_left, a_right * b_left + b_right
# END SOLUTION


# EXERCISE
def parallel_affine_scan(
    a: t.Tensor,
    b: t.Tensor,
    initial_state: t.Tensor | None = None,
) -> t.Tensor:
    """Inclusive Hillis-Steele scan over affine recurrence updates."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def parallel_affine_scan(
    a: t.Tensor,
    b: t.Tensor,
    initial_state: t.Tensor | None = None,
) -> t.Tensor:
    """Inclusive Hillis-Steele scan over affine recurrence updates."""

    if a.shape != b.shape or a.ndim < 2:
        raise ValueError("a and b must have the same shape with sequence on axis 1.")
    a_prefix, b_prefix = a.clone(), b.clone()
    offset = 1
    while offset < a.shape[1]:
        old_a, old_b = a_prefix, b_prefix
        next_a, next_b = old_a.clone(), old_b.clone()
        next_a[:, offset:], next_b[:, offset:] = compose_affine_updates(
            old_a[:, :-offset],
            old_b[:, :-offset],
            old_a[:, offset:],
            old_b[:, offset:],
        )
        a_prefix, b_prefix = next_a, next_b
        offset *= 2
    state0 = t.zeros_like(b[:, 0]) if initial_state is None else initial_state.to(b)
    return a_prefix * state0[:, None] + b_prefix
# END SOLUTION


# HIDE
if MAIN:
    tests.test_compose_affine_updates(compose_affine_updates)
if MAIN:
    tests.test_parallel_affine_scan_parity(sequential_affine_scan, parallel_affine_scan)
if MAIN:
    tests.test_parallel_scan_gradients(parallel_affine_scan)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

Build each round from the *previous* round's tensors: `next_a = a_prefix.clone()`, then `next_a[:, offset:], next_b[:, offset:] = compose_affine_updates(a_prefix[:, :-offset], b_prefix[:, :-offset], a_prefix[:, offset:], b_prefix[:, offset:])`.
Don't write into the tensors you are still reading from.
</details>

<details>
<summary>Hint 2</summary>

The right update acts after the left one, so the composed bias is `a_right * b_left + b_right`. At the end, the state after $t$ steps is `a_prefix * initial_state[:, None] + b_prefix`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A stable continuous memory, $\dot h = A h + B u$ with $A < 0$, becomes the affine update $h \mapsto \bar a h + \bar b u$ with $0 < \bar a < 1$.
- The sequential scan and the parallel scan compute the same states from the same updates, because composing affine maps is associative.
- Both are differentiable. The loop is how Mamba runs at inference, one token at a time. The scan is how it trains, on a whole sequence at once.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Local and selective paths
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The local path: a causal depthwise convolution

Before the scan sees a token, Mamba mixes it with the few tokens just before it. The filter is *depthwise* (each channel has its own small filter, nothing is mixed across channels) and *causal* (a token only looks backwards).
PyTorch's `conv1d` computes a cross-correlation: left-pad by `kernel - 1`, set `groups` to the number of channels, and crop the right tail so the output is as long as the input.

This short window is the model's cheap memory of its immediate neighbours. Keep it in mind: in Part 4 it turns out to be exactly as long as its window, and no longer.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `causal_depthwise_conv1d`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 12-15 minutes on this exercise.
> ```

Implement `causal_depthwise_conv1d(x, weight, bias)` for `x` of shape `(batch, seq, channels)` and `weight` of shape `(channels, 1, kernel)`.
Output position $t$ of channel $c$ is $\sum_k w_{c,k}\, x_{t - (K - 1) + k,\,c}$, with positions before the start counting as zero. Raise a `ValueError` if the weight has the wrong shape.

The test compares two channels against a loop you could write by hand, and then changes only the last token by 10,000 to check that no earlier output moves.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def causal_depthwise_conv1d(
    x: t.Tensor,
    weight: t.Tensor,
    bias: t.Tensor | None = None,
) -> t.Tensor:
    """Depthwise causal cross-correlation for x shaped (batch, seq, channels)."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def causal_depthwise_conv1d(
    x: t.Tensor,
    weight: t.Tensor,
    bias: t.Tensor | None = None,
) -> t.Tensor:
    """Depthwise causal cross-correlation for x shaped (batch, seq, channels)."""

    if weight.ndim != 3 or weight.shape[1] != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError("weight must have shape (channels, 1, kernel).")
    seq_len = x.shape[1]
    y = F.conv1d(
        x.transpose(1, 2),
        weight,
        bias,
        padding=weight.shape[-1] - 1,
        groups=x.shape[-1],
    )[..., :seq_len]
    return y.transpose(1, 2)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_causal_depthwise_conv_manual_and_no_future(causal_depthwise_conv1d)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`F.conv1d` wants `(batch, channels, seq)`, so transpose `x` first and transpose back after. Pass `padding=kernel - 1` and `groups=channels`, then keep only the first `seq` outputs: the extra ones at the end are the half-padded positions that would look at the future.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Selective: three knobs that depend on the token

In an ordinary SSM the knobs are fixed numbers: $\Delta$ (how big a step), $B$ (what to write) and $C$ (what to read). Mamba's one idea is to compute them from the current token. $\Delta_t$ says how hard to write this token and how fast to forget;
$B_t$ says what to write; $C_t$ says what to read out. Because they change with the token, the model can write one token and ignore the next. That is what the fixed-parameter SSM of Mamba's ancestors couldn't do.

Two details. $\Delta$ is a time step, so it must be positive: Mamba passes it through a softplus, $\text{softplus}(x) = \log(1 + e^x)$, which is a smooth ReLU that never reaches zero.
And $\Delta$ comes from a *low-rank* path: a linear layer `x_proj` maps each token to `dt_rank + 2 * d_state` numbers, the first `dt_rank` go through a second linear layer `dt_proj` and the softplus, and the other two groups are $B_t$ and $C_t$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `project_selective_parameters`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-12 minutes on this exercise.
> ```

Implement `project_selective_parameters(x, x_proj, dt_proj, d_state)`, which takes the convolved tokens `x` of shape `(batch, seq, d_inner)` and returns `(delta, B, C)`: `delta` of shape `(batch, seq, d_inner)` and `B` and `C` of shape `(batch, seq, d_state)`.
Apply the softplus *after* `dt_proj`, to the Δ part only.

The tests check the shapes and the sign of Δ, then perturb one token and require all three outputs at that token to change.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def project_selective_parameters(
    x: t.Tensor,
    x_proj: nn.Linear,
    dt_proj: nn.Linear,
    d_state: int,
) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """Project each token into positive delta_t and input-dependent B_t, C_t."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def project_selective_parameters(
    x: t.Tensor,
    x_proj: nn.Linear,
    dt_proj: nn.Linear,
    d_state: int,
) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """Project each token into positive delta_t and input-dependent B_t, C_t."""

    parameters = x_proj(x)
    dt_raw, B, C = t.split(
        parameters,
        [dt_proj.in_features, d_state, d_state],
        dim=-1,
    )
    delta = F.softplus(dt_proj(dt_raw))
    return delta, B, C
# END SOLUTION


# HIDE
if MAIN:
    tests.test_project_selective_parameters_is_input_dependent(project_selective_parameters)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.split(x_proj(x), [dt_proj.in_features, d_state, d_state], dim=-1)` gives the three pieces. Only the first goes through `dt_proj`, and `F.softplus` goes on its output.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The selective scan

Now put the knobs to work. $A$ and the skip weight $D$ stay fixed per channel, and the state is float32 with shape `(batch, d_inner, d_state)`. At every token the discretised update is

$$h_t = e^{\Delta_t A}\, h_{t-1} + \Delta_t\, B_t\, u_t, \qquad y_t = (C_t \cdot h_t + D\,u_t) \cdot \text{SiLU}(z_t),$$

where $u_t$ is the convolved token and $z_t$ is a second stream, the *gate*, that decides how much of the readout gets through. (SiLU is $x\,\sigma(x)$, a smooth gate.) Written as `(a_t, b_t)` pairs, this is exactly the recurrence of Part 1, which is why the parallel scan carries over.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement the recurrent selective scan

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25-30 minutes on this exercise.
> ```

Implement three functions. `_expand_bc(param, d_inner)` broadcasts a `B` or `C` of shape `(batch, seq, d_state)` across the `d_inner` channels (and passes through one that already has the channel axis, and raises `ValueError` otherwise).
`discretize_selective_scan(u, delta, A_log, B)` returns the recurrence coefficients `a` ($= e^{\Delta A}$) and `b` ($= \Delta B u$), both of shape `(batch, seq, d_inner, d_state)`.
`selective_scan_recurrent(u, delta, A_log, B, C, D, z, initial_state)` runs the loop token by token and applies the readout, the skip and the gate. With `return_last_state=True` it also returns the final state.

The tests check one step against numbers you can do by hand (state, `C` readout, `D` skip and SiLU gate separately), and a second hand-sized case with several tokens.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def _expand_bc(param: t.Tensor, d_inner: int) -> t.Tensor:
    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def _expand_bc(param: t.Tensor, d_inner: int) -> t.Tensor:
    if param.ndim == 3:
        return param[:, :, None, :].expand(-1, -1, d_inner, -1)
    if param.ndim == 4 and param.shape[2] == d_inner:
        return param
    raise ValueError(
        "B/C must have shape (batch, seq, d_state) or "
        "(batch, seq, d_inner, d_state)."
    )
# END SOLUTION


# EXERCISE
def discretize_selective_scan(
    u: t.Tensor,
    delta: t.Tensor,
    A_log: t.Tensor,
    B: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Build Mamba recurrence coefficients a_t and deltaB_t u_t."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def discretize_selective_scan(
    u: t.Tensor,
    delta: t.Tensor,
    A_log: t.Tensor,
    B: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Build Mamba recurrence coefficients a_t and deltaB_t u_t."""

    if u.shape != delta.shape:
        raise ValueError("u and delta must both have shape (batch, seq, d_inner).")
    if A_log.ndim != 2 or A_log.shape[0] != u.shape[-1]:
        raise ValueError("A_log must have shape (d_inner, d_state).")
    A = stable_continuous_A(A_log).to(device=u.device)
    delta_f = delta.float()
    B_f = _expand_bc(B.float().to(u.device), u.shape[-1])
    a = t.exp(delta_f.unsqueeze(-1) * A[None, None])
    delta_B = delta_f.unsqueeze(-1) * B_f
    b = delta_B * u.float().unsqueeze(-1)
    return a, b
# END SOLUTION


# EXERCISE
def selective_scan_recurrent(
    u: t.Tensor,
    delta: t.Tensor,
    A_log: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    D: t.Tensor | None = None,
    z: t.Tensor | None = None,
    initial_state: t.Tensor | None = None,
    *,
    return_last_state: bool = False,
) -> t.Tensor | tuple[t.Tensor, t.Tensor]:
    """Readable sequential selective scan used as the semantic reference."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def selective_scan_recurrent(
    u: t.Tensor,
    delta: t.Tensor,
    A_log: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    D: t.Tensor | None = None,
    z: t.Tensor | None = None,
    initial_state: t.Tensor | None = None,
    *,
    return_last_state: bool = False,
) -> t.Tensor | tuple[t.Tensor, t.Tensor]:
    """Readable sequential selective scan used as the semantic reference."""

    a, b = discretize_selective_scan(u, delta, A_log, B)
    state = (
        t.zeros(a.shape[0], a.shape[2], a.shape[3], device=u.device, dtype=t.float32)
        if initial_state is None
        else initial_state.float().to(u.device)
    )
    C_f = C.float().to(u.device)
    outputs = []
    for position in range(u.shape[1]):
        state = a[:, position] * state + b[:, position]
        if C_f.ndim == 3:
            read = t.matmul(
                state.to(u.dtype),
                C_f[:, position].to(u.dtype).unsqueeze(-1),
            ).squeeze(-1)
        else:
            read = (
                state.to(u.dtype) * C_f[:, position].to(u.dtype)
            ).sum(dim=-1)
        outputs.append(read)
    y = t.stack(outputs, dim=1)
    if D is not None:
        y = y + u * D.to(device=u.device, dtype=u.dtype)
    if z is not None:
        y = y * F.silu(z)
    return (y, state) if return_last_state else y
# END SOLUTION


# HIDE
if MAIN:
    tests.test_selective_discretization_shapes_and_stability(discretize_selective_scan)
if MAIN:
    tests.test_selective_scan_single_step_manual(selective_scan_recurrent)
if MAIN:
    tests.test_selective_parameters_literal(project_selective_parameters, discretize_selective_scan, _expand_bc)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

`A = stable_continuous_A(A_log)` has shape `(d_inner, d_state)`; `delta` has shape `(batch, seq, d_inner)`. Insert a trailing axis on `delta` and broadcast against `A[None, None]` to get `a`. For `b`, expand `B` with `_expand_bc` and multiply by `delta.unsqueeze(-1)` and `u.unsqueeze(-1)`.
</details>

<details>
<summary>Hint 2</summary>

Keep the state in float32. For each position: `state = a[:, position] * state + b[:, position]`, then read it out with `C`. After the loop, add `u * D` and multiply by `F.silu(z)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement the parallel selective scan

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Reuse your `parallel_affine_scan` from Part 1 on the discretised tensors, then apply `C`, `D` and the gate. This is the version used for training, on a whole sequence at once. The recurrent version is how the model runs token by token at inference.
The test compares the two on random inputs and on the returned final state.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def selective_scan_parallel(
    u: t.Tensor,
    delta: t.Tensor,
    A_log: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    D: t.Tensor | None = None,
    z: t.Tensor | None = None,
    initial_state: t.Tensor | None = None,
    *,
    return_last_state: bool = False,
) -> t.Tensor | tuple[t.Tensor, t.Tensor]:
    """Associative selective scan with the same ordered affine transforms."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def selective_scan_parallel(
    u: t.Tensor,
    delta: t.Tensor,
    A_log: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    D: t.Tensor | None = None,
    z: t.Tensor | None = None,
    initial_state: t.Tensor | None = None,
    *,
    return_last_state: bool = False,
) -> t.Tensor | tuple[t.Tensor, t.Tensor]:
    """Associative selective scan with the same ordered affine transforms."""

    a, b = discretize_selective_scan(u, delta, A_log, B)
    states = parallel_affine_scan(a, b, initial_state)
    C_f = _expand_bc(C.float().to(u.device), u.shape[-1])
    y = (states.to(u.dtype) * C_f.to(u.dtype)).sum(dim=-1)
    if D is not None:
        y = y + u * D.to(device=u.device, dtype=u.dtype)
    if z is not None:
        y = y * F.silu(z)
    return (y, states[:, -1]) if return_last_state else y
# END SOLUTION


# HIDE
if MAIN:
    tests.test_recurrent_parallel_selective_scan_parity(selective_scan_recurrent, selective_scan_parallel)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The scan gives you every state. Apply the readout afterwards: $C_t$ doesn't belong inside the recurrence. The final state is `states[:, -1]`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- A causal depthwise convolution gives each token a window of its last few neighbours. Nothing earlier than the window reaches it through this path.
- Δ, B and C are computed from the token: that is "selective". Δ is kept positive by a softplus after `dt_proj`.
- The selective scan is the affine recurrence of Part 1 with token-dependent coefficients, and it comes in two forms, recurrent and parallel, that agree.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Blocks, caches and the language model
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Assembling a Mamba block

The scan is not yet a block. A Mamba block is pre-normalised and residual: $x + \text{mixer}(\text{RMSNorm}(x))$. RMSNorm divides each vector by its root-mean-square (no mean subtracted) and multiplies by a learned weight. Go deeper:
[5.1 Gemma from Scratch](../part1_gemma_from_scratch/5.1_Gemma_from_Scratch_exercises.ipynb), which builds it.

Inside the mixer, one linear layer `in_proj` makes two streams from the normalised token: an `x` stream and a gate `z`.
The `x` stream goes through the depthwise causal convolution and a SiLU, then through the selective scan, which gets the gate `z` for its output. A last linear layer `out_proj` brings the result back to the model width.
Parameter construction is given, so that the exercise stays on the computation.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass(frozen=True)
class MambaConfig:
    vocab_size: int = 32_000
    d_model: int = 768
    d_inner: int = 1_536
    d_state: int = 16
    d_conv: int = 4
    dt_rank: int = 48
    num_layers: int = 24
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True
    residual_in_fp32: bool = True
    use_bias: bool = False
    use_conv_bias: bool = True

    @classmethod
    def from_hf_config(cls, config: Any) -> "MambaConfig":
        return cls(
            vocab_size=int(config.vocab_size),
            d_model=int(config.hidden_size),
            d_inner=int(config.intermediate_size),
            d_state=int(config.state_size),
            d_conv=int(config.conv_kernel),
            dt_rank=int(config.time_step_rank),
            num_layers=int(config.num_hidden_layers),
            rms_norm_eps=float(config.layer_norm_epsilon),
            tie_word_embeddings=bool(config.tie_word_embeddings),
            residual_in_fp32=bool(config.residual_in_fp32),
            use_bias=bool(config.use_bias),
            use_conv_bias=bool(config.use_conv_bias),
        )


@dataclass(frozen=True)
class MambaInferenceState:
    conv_state: t.Tensor
    ssm_state: t.Tensor


@dataclass(frozen=True)
class MambaCausalLMOutput:
    logits: t.Tensor
    states: tuple[MambaInferenceState, ...] | None = None
    hidden_states: tuple[t.Tensor, ...] | None = None

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `MambaRMSNorm`, the mixer's forward pass and the block

> ```yaml
> Difficulty: 🔴🔴🔴🔴🔴
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 35-40 minutes on this exercise.
> ```

Fill in three methods. `MambaRMSNorm.forward` computes `weight * x / sqrt(mean(x**2) + eps)` in float32.
`MambaMixerFromScratch.forward` splits `in_proj`'s output into `x` and a gate, convolves `x` and applies a SiLU, derives Δ, B and C with your `project_selective_parameters`, runs your recurrent scan with the gate, and finishes with `out_proj`; with `use_cache=True` it also returns a `MambaInferenceState`.
`MambaBlockFromScratch.forward` adds the untouched residual to the mixer's output. The next exercise gives the mixer its one-token `step`, so leave it.

The semantic test zeroes `out_proj` and requires the block to return its input exactly. Three literal tests check the norm, the mixer and its cache against numbers worked by hand.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
class MambaRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(t.ones(d_model))
        self.eps = eps

    def forward(self, x):
        raise NotImplementedError()
# END EXERCISE
# SOLUTION
class MambaRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(t.ones(d_model))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        normalized = x.float() * t.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * normalized.to(dtype)
# END SOLUTION


# EXERCISE
class MambaMixerFromScratch(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.in_proj = nn.Linear(config.d_model, 2 * config.d_inner, bias=config.use_bias)
        self.conv1d = nn.Conv1d(
            config.d_inner, config.d_inner, config.d_conv,
            groups=config.d_inner, padding=config.d_conv - 1,
            bias=config.use_conv_bias,
        )
        self.x_proj = nn.Linear(config.d_inner, config.dt_rank + 2 * config.d_state, bias=False)
        self.dt_proj = nn.Linear(config.dt_rank, config.d_inner, bias=True)
        A = t.arange(1, config.d_state + 1, dtype=t.float32).repeat(config.d_inner, 1)
        self.A_log = nn.Parameter(t.log(A))
        self.D = nn.Parameter(t.ones(config.d_inner))
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=config.use_bias)

    def initial_state(self, batch, device, dtype):
        return MambaInferenceState(
            t.zeros(batch, self.config.d_inner, self.config.d_conv, device=device, dtype=dtype),
            t.zeros(batch, self.config.d_inner, self.config.d_state, device=device, dtype=t.float32),
        )

    def _full_conv_state(self, x):
        channels = x.transpose(1, 2)
        if channels.shape[-1] < self.config.d_conv:
            channels = F.pad(channels, (self.config.d_conv - channels.shape[-1], 0))
        return channels[..., -self.config.d_conv:].contiguous()

    def forward(self, hidden_states, *, inference_state=None, use_cache=False):
        raise NotImplementedError()

    def step(self, hidden_states, inference_state):
        raise NotImplementedError("Implement this in the next exercise.")
# END EXERCISE
# SOLUTION
class MambaMixerFromScratch(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.in_proj = nn.Linear(config.d_model, 2 * config.d_inner, bias=config.use_bias)
        self.conv1d = nn.Conv1d(
            config.d_inner, config.d_inner, config.d_conv,
            groups=config.d_inner, padding=config.d_conv - 1,
            bias=config.use_conv_bias,
        )
        self.x_proj = nn.Linear(config.d_inner, config.dt_rank + 2 * config.d_state, bias=False)
        self.dt_proj = nn.Linear(config.dt_rank, config.d_inner, bias=True)
        A = t.arange(1, config.d_state + 1, dtype=t.float32).repeat(config.d_inner, 1)
        self.A_log = nn.Parameter(t.log(A))
        self.D = nn.Parameter(t.ones(config.d_inner))
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=config.use_bias)

    def initial_state(self, batch, device, dtype):
        return MambaInferenceState(
            t.zeros(batch, self.config.d_inner, self.config.d_conv, device=device, dtype=dtype),
            t.zeros(batch, self.config.d_inner, self.config.d_state, device=device, dtype=t.float32),
        )

    def _full_conv_state(self, x):
        channels = x.transpose(1, 2)
        if channels.shape[-1] < self.config.d_conv:
            channels = F.pad(channels, (self.config.d_conv - channels.shape[-1], 0))
        return channels[..., -self.config.d_conv:].contiguous()

    def forward(self, hidden_states, *, inference_state=None, use_cache=False):
        if inference_state is not None and hidden_states.shape[1] == 1:
            return self.step(hidden_states, inference_state)
        x, gate = self.in_proj(hidden_states).chunk(2, dim=-1)
        x_conv = F.silu(causal_depthwise_conv1d(x, self.conv1d.weight, self.conv1d.bias))
        delta, B, C = project_selective_parameters(x_conv, self.x_proj, self.dt_proj, self.config.d_state)
        y, last_state = selective_scan_recurrent(
            x_conv, delta, self.A_log, B, C, self.D, gate,
            None if inference_state is None else inference_state.ssm_state,
            return_last_state=True,
        )
        state = MambaInferenceState(self._full_conv_state(x), last_state) if use_cache else None
        return self.out_proj(y), state

    def step(self, hidden_states, inference_state):
        raise NotImplementedError("Implement this in the next exercise.")
# END SOLUTION


# EXERCISE
class MambaBlockFromScratch(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.norm = MambaRMSNorm(config.d_model, config.rms_norm_eps)
        self.mixer = MambaMixerFromScratch(config)

    def forward(self, hidden_states, *, inference_state=None, use_cache=False):
        raise NotImplementedError()
# END EXERCISE
# SOLUTION
class MambaBlockFromScratch(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.norm = MambaRMSNorm(config.d_model, config.rms_norm_eps)
        self.mixer = MambaMixerFromScratch(config)

    def forward(self, hidden_states, *, inference_state=None, use_cache=False):
        residual = hidden_states.float() if self.config.residual_in_fp32 else hidden_states
        normalized = self.norm(hidden_states.to(self.norm.weight.dtype))
        mixed, state = self.mixer(normalized, inference_state=inference_state, use_cache=use_cache)
        return residual + mixed, state
# END SOLUTION


# HIDE
if MAIN:
    tests.test_mamba_block_has_norm_residual_and_gate(MambaBlockFromScratch)
if MAIN:
    tests.test_rms_norm_literal(MambaRMSNorm)
    tests.test_mixer_literal_oracle(MambaMixerFromScratch, MambaConfig)
    tests.test_mixer_cache_storage(MambaMixerFromScratch, MambaConfig)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

Order inside the mixer: project and split, convolve only `x` (then `F.silu`), derive Δ, B, C *from the activated convolution output*, run the scan with the gate, then `out_proj`. The residual is added in the block, not the mixer.
</details>

<details>
<summary>Hint 2</summary>

For the cache, `self._full_conv_state(x)` (given) returns the last `d_conv` pre-convolution inputs, and the scan's last state is the SSM cache.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One token at a time

At inference the model produces one token, then another. Re-running the whole prefix each time would cost more with every token. A Mamba block doesn't need to: everything it has read is already in two small tensors.
The convolution needs the last `d_conv` inputs of each channel, and the scan needs its state, `(d_inner, d_state)` per layer. Neither depends on how long the prefix was.

**Make a prediction first:** after the model has read 5 tokens, how many numbers does its cache hold? And after 500?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement one-token recurrent inference

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Implement `mamba_recurrent_step(self, hidden_states, inference_state)`, which advances the mixer by exactly one token.
Shift the convolution window left by one and write the new projected `x` into the last slot, contract the window with the depthwise kernel (add the bias, apply SiLU), then run one step of your selective scan from the previous SSM state.
Return the output and a new `MambaInferenceState`. The notebook attaches your function to the mixer as its `step`.

The test feeds six tokens one at a time and requires every output to equal one full causal pass.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def mamba_recurrent_step(self, hidden_states, inference_state):
    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def mamba_recurrent_step(self, hidden_states, inference_state):
    if hidden_states.shape[1] != 1:
        raise ValueError("step expects exactly one token")
    x, gate = self.in_proj(hidden_states).chunk(2, dim=-1)
    conv_state = t.roll(inference_state.conv_state, shifts=-1, dims=-1)
    conv_state[..., -1] = x[:, 0]
    x_conv = (conv_state * self.conv1d.weight[:, 0][None]).sum(dim=-1)
    if self.conv1d.bias is not None:
        x_conv = x_conv + self.conv1d.bias
    x_conv = F.silu(x_conv).unsqueeze(1)
    delta, B, C = project_selective_parameters(x_conv, self.x_proj, self.dt_proj, self.config.d_state)
    y, ssm_state = selective_scan_recurrent(
        x_conv, delta, self.A_log, B, C, self.D, gate,
        inference_state.ssm_state, return_last_state=True,
    )
    return self.out_proj(y), MambaInferenceState(conv_state, ssm_state)
# END SOLUTION


MambaMixerFromScratch.step = mamba_recurrent_step


# HIDE
if MAIN:
    tests.test_mamba_block_recurrent_step_parity(MambaBlockFromScratch)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.roll(conv_state, shifts=-1, dims=-1)` moves the window; set its last slot to the new token with `conv_state[..., -1] = x[:, 0]`. Contract the window with `self.conv1d.weight[:, 0]`. For the scan call `selective_scan_recurrent(..., inference_state.ssm_state, return_last_state=True)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Stack the blocks into a language model

The language model is an embedding, a stack of blocks (24 in the released model), a final RMSNorm, and a head that maps back to the vocabulary. Mamba ties the head's weights to the embedding's, so the same table reads tokens in and writes logits out.
For generation we want one cache object per layer, threaded through the stack.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement the stacked language model

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25-30 minutes on this exercise.
> ```

Implement `MambaModelFromScratch` (embedding, a `ModuleList` of blocks, final RMSNorm;
`forward` threads one `MambaInferenceState` per layer and can return every block's output) and `MambaForCausalLMFromScratch` (the backbone and a tied LM head, plus `greedy_generate`).
Your generator should read the whole prompt once, then one token at a time from the cache.

The test checks the shapes, that `lm_head.weight` is the same tensor as the embedding, and that logits computed token by token with the cache equal logits from one full pass.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
class MambaModelFromScratch(nn.Module):
    def __init__(self, config: MambaConfig):
        raise NotImplementedError()

    def initial_states(
        self,
        batch: int,
        device: t.device,
        dtype: t.dtype,
    ) -> tuple[MambaInferenceState, ...]:
        return tuple(layer.mixer.initial_state(batch, device, dtype) for layer in self.layers)

    def forward(
        self,
        input_ids: t.Tensor,
        *,
        states: tuple[MambaInferenceState, ...] | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> tuple[
        t.Tensor,
        tuple[MambaInferenceState, ...] | None,
        tuple[t.Tensor, ...] | None,
    ]:
        raise NotImplementedError()
# END EXERCISE
# SOLUTION
class MambaModelFromScratch(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [MambaBlockFromScratch(config) for _ in range(config.num_layers)]
        )
        self.norm_f = MambaRMSNorm(config.d_model, config.rms_norm_eps)

    def initial_states(
        self,
        batch: int,
        device: t.device,
        dtype: t.dtype,
    ) -> tuple[MambaInferenceState, ...]:
        return tuple(layer.mixer.initial_state(batch, device, dtype) for layer in self.layers)

    def forward(
        self,
        input_ids: t.Tensor,
        *,
        states: tuple[MambaInferenceState, ...] | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> tuple[
        t.Tensor,
        tuple[MambaInferenceState, ...] | None,
        tuple[t.Tensor, ...] | None,
    ]:
        hidden = self.embeddings(input_ids)
        if states is None and input_ids.shape[1] == 1 and use_cache:
            states = self.initial_states(input_ids.shape[0], input_ids.device, hidden.dtype)
        next_states = [] if use_cache else None
        hidden_trace = [] if output_hidden_states else None
        for index, layer in enumerate(self.layers):
            hidden, next_state = layer(
                hidden,
                inference_state=None if states is None else states[index],
                use_cache=use_cache,
            )
            if next_states is not None:
                if next_state is None:
                    raise RuntimeError("use_cache=True requires every block to return state.")
                next_states.append(next_state)
            if hidden_trace is not None:
                hidden_trace.append(hidden)
        hidden = self.norm_f(hidden)
        if hidden_trace is not None:
            hidden_trace.append(hidden)
        return (
            hidden,
            None if next_states is None else tuple(next_states),
            None if hidden_trace is None else tuple(hidden_trace),
        )
# END SOLUTION


# EXERCISE
class MambaForCausalLMFromScratch(nn.Module):
    def __init__(self, config: MambaConfig):
        raise NotImplementedError()

    def forward(
        self,
        input_ids: t.Tensor,
        *,
        states: tuple[MambaInferenceState, ...] | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> MambaCausalLMOutput:
        raise NotImplementedError()

    @t.inference_mode()
    def greedy_generate(self, input_ids: t.Tensor, max_new_tokens: int) -> t.Tensor:
        raise NotImplementedError()
# END EXERCISE
# SOLUTION
class MambaForCausalLMFromScratch(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.backbone = MambaModelFromScratch(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.backbone.embeddings.weight

    def forward(
        self,
        input_ids: t.Tensor,
        *,
        states: tuple[MambaInferenceState, ...] | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> MambaCausalLMOutput:
        hidden, next_states, hidden_trace = self.backbone(
            input_ids,
            states=states,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
        )
        return MambaCausalLMOutput(
            self.lm_head(hidden).float(),
            next_states,
            hidden_trace,
        )

    @t.inference_mode()
    def greedy_generate(self, input_ids: t.Tensor, max_new_tokens: int) -> t.Tensor:
        generated = input_ids
        states = None
        next_input = input_ids
        for _ in range(max_new_tokens):
            output = self(next_input, states=states, use_cache=True)
            states = output.states
            next_input = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated = t.cat([generated, next_input], dim=-1)
        return generated
# END SOLUTION


# HIDE
if MAIN:
    tests.test_tiny_stacked_mamba_lm_and_cache(MambaForCausalLMFromScratch)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

Collect the output after each block, then apply `norm_f` and append that too: 25 hidden states for 24 blocks. When there is no cache and the input is one token, start every layer from `initial_states`. Tie the weights by assigning the *Parameter object*:
`self.lm_head.weight = self.backbone.embeddings.weight`, not by copying data.
</details>

<details>
<summary>Hint 2</summary>

`greedy_generate`: the first call feeds the whole prompt with `use_cache=True`, and every later call feeds only the argmax token with the returned `states`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the prediction. Feed a tiny model 5 tokens, and then 500, through the cache and count the numbers in it:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tiny = MambaForCausalLMFromScratch(MambaConfig(vocab_size=31, d_model=12, d_inner=16, d_state=4, d_conv=3, dt_rank=4, num_layers=2)).eval()
for n_tokens in (5, 500):
    prompt = t.randint(0, 31, (1, n_tokens))
    with t.no_grad():
        cache = tiny(prompt, use_cache=True).states
    count = sum(s.conv_state.numel() + s.ssm_state.numel() for s in cache)
    print(f"{n_tokens:3d} tokens read: the cache holds {count} numbers")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">  5 tokens read: the cache holds 224 numbers
500 tokens read: the cache holds 224 numbers</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The same count after 5 tokens and after 500: 2 layers × (16 × 3 convolution inputs + 16 × 4 state numbers) = 224. A transformer's key-value cache would hold 100 times more after 500 tokens than after 5.
This is why Mamba's inference cost per token is constant, and why the question of Part 5 matters: everything the model will ever know about the past has to fit in that fixed-size state.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- A Mamba block is RMSNorm, a gated mixer (convolution, selective scan, gate) and a residual path.
- Its cache is a convolution window and an SSM state per layer, with a size that doesn't depend on the prompt.
- Stacked 24 deep with tied embeddings, it is a language model, and running it token by token from the cache equals running it whole.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Released weights and a memory organism
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does your model compute what the released one computes?

Your model has the architecture of `state-spaces/mamba-130m-hf`: 24 blocks, width 768, inner width 1,536, state size 16, a 4-token convolution.
If each of the 243 tensors in the checkpoint goes to the right place, and every block computes what the released block computes, your hidden states and logits should match Hugging Face's, up to float32 rounding.
This is the equivalent of loading GPT-2's weights into the transformer you built in [1.1]. It downloads about 0.5 GB the first time, pinned to a revision so that everyone gets the same weights.

We'll compare four things on the prompt `[10, 314, 2718, 11]`: all 25 hidden states, the final logits, logits from your one-token cache, and three greedily generated tokens.

**Make a prediction first:** across 25 hidden states and the whole vocabulary of logits, how large will your largest difference from Hugging Face be: about 1e-1, 1e-3, 1e-5, or exactly 0?
(Hugging Face's CPU path adds the same numbers in a different order from yours, and float32 rounds differently for different orders.)
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - map the released weights and check parity

> ```yaml
> Difficulty: 🔴🔴🔴🔴🔴
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30-35 minutes on this exercise.
> ```

Implement three things. `hf_to_local_key(hf_key)` maps one Hugging Face parameter name to the name in your module tree, and raises `KeyError` for a name it doesn't recognise.
Your tree mirrors the public one (`backbone.embeddings`, `backbone.layers.i.norm`, `backbone.layers.i.mixer.*`, `backbone.norm_f`, `lm_head`), so this is short; the point is to be strict.
`load_hf_mamba_weights(local_model, hf_state_dict)` renames every key and loads with `strict=True`, returning how many tensors it mapped and the missing and unexpected keys.
`pinned_mamba_cpu_parity()` loads both models, runs the four comparisons above, and returns a report of the largest and mean differences.

`load_pinned_mamba_130m_cpu` is given: it downloads the pinned checkpoint and builds the two models. The tests that run with this cell use stand-ins, so they take a moment, not a download.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def hf_to_local_key(hf_key: str) -> str:
    """Map one public Transformers Mamba key to the from-scratch module tree."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def hf_to_local_key(hf_key: str) -> str:
    """Map one public Transformers Mamba key to the from-scratch module tree."""

    if hf_key in {"backbone.embeddings.weight", "backbone.norm_f.weight", "lm_head.weight"}:
        return hf_key
    if hf_key.startswith("backbone.layers."):
        return hf_key
    raise KeyError(f"Unexpected Mamba checkpoint key: {hf_key}")
# END SOLUTION


# EXERCISE
def load_hf_mamba_weights(
    local_model: MambaForCausalLMFromScratch,
    hf_state_dict: dict[str, t.Tensor],
) -> dict[str, Any]:
    """Copy every checkpoint tensor through a visible one-key-at-a-time mapping."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def load_hf_mamba_weights(
    local_model: MambaForCausalLMFromScratch,
    hf_state_dict: dict[str, t.Tensor],
) -> dict[str, Any]:
    """Copy every checkpoint tensor through a visible one-key-at-a-time mapping."""

    mapped = {hf_to_local_key(key): value for key, value in hf_state_dict.items()}
    incompatible = local_model.load_state_dict(mapped, strict=True)
    return {
        "mapped_tensor_count": len(mapped),
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }
# END SOLUTION


def load_pinned_mamba_130m_cpu(
) -> tuple[Any, MambaForCausalLMFromScratch, dict[str, Any]]:
    """Download (once) the pinned 130M reference and build its weight-mapped local twin, both on CPU."""

    from transformers import MambaForCausalLM

    from hf_mamba_cpu import route_cpu_mamba_ops_to_torch

    # Transformers sends Mamba's ops to the CUDA-only causal-conv1d and mamba-ssm kernels
    # whenever they are installed. Route CPU tensors to its own PyTorch implementation.
    route_cpu_mamba_ops_to_torch()
    official = MambaForCausalLM.from_pretrained(
        REAL_MAMBA_MODEL_ID,
        revision=REAL_MAMBA_REVISION,
        dtype=t.float32,
    ).cpu().eval()
    local = MambaForCausalLMFromScratch(
        MambaConfig.from_hf_config(official.config)
    ).cpu().eval()
    mapping = load_hf_mamba_weights(local, official.state_dict())
    return official, local, mapping


# EXERCISE
@t.inference_mode()
def pinned_mamba_cpu_parity() -> dict[str, Any]:
    """Check every hidden state, final logits, cache behavior, and greedy tokens."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.inference_mode()
def pinned_mamba_cpu_parity() -> dict[str, Any]:
    """Check every hidden state, final logits, cache behavior, and greedy tokens."""

    official, local, mapping = load_pinned_mamba_130m_cpu()
    input_ids = t.tensor([[10, 314, 2718, 11]], dtype=t.long)
    official_out = official(
        input_ids,
        attention_mask=t.ones_like(input_ids),
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
    local_out = local(input_ids, output_hidden_states=True, use_cache=False)
    if local_out.hidden_states is None or official_out.hidden_states is None:
        raise RuntimeError("Both implementations must return hidden-state traces.")
    hidden_diffs = [
        (left.float() - right.float()).abs().max().item()
        for left, right in zip(
            local_out.hidden_states,
            official_out.hidden_states,
            strict=True,
        )
    ]
    hidden_mean_diffs = [
        (left.float() - right.float()).abs().mean().item()
        for left, right in zip(
            local_out.hidden_states,
            official_out.hidden_states,
            strict=True,
        )
    ]
    logits_diff = (local_out.logits - official_out.logits.float()).abs().max().item()
    logits_mean_diff = (
        local_out.logits - official_out.logits.float()
    ).abs().mean().item()
    logits_top1_agreement = (
        local_out.logits.argmax(dim=-1)
        == official_out.logits.argmax(dim=-1)
    ).float().mean().item()

    states = None
    cached_logits = []
    for position in range(input_ids.shape[1]):
        step = local(
            input_ids[:, position : position + 1],
            states=states,
            use_cache=True,
        )
        states = step.states
        cached_logits.append(step.logits)
    cache_diff = (
        local_out.logits - t.cat(cached_logits, dim=1)
    ).abs().max().item()

    local_tokens = local.greedy_generate(input_ids, max_new_tokens=3)
    official_tokens = official.generate(
        input_ids,
        attention_mask=t.ones_like(input_ids),
        max_new_tokens=3,
        do_sample=False,
        pad_token_id=0,
    )
    result = {
        **mapping,
        "model_id": REAL_MAMBA_MODEL_ID,
        "revision": REAL_MAMBA_REVISION,
        "hidden_state_count": len(hidden_diffs),
        "hidden_max_abs_diff": max(hidden_diffs),
        "hidden_max_mean_abs_diff": max(hidden_mean_diffs),
        "hidden_worst_layer": hidden_diffs.index(max(hidden_diffs)),
        "logits_max_abs_diff": logits_diff,
        "logits_mean_abs_diff": logits_mean_diff,
        "logits_top1_agreement": logits_top1_agreement,
        "cache_max_abs_diff": cache_diff,
        "greedy_tokens_match": bool(t.equal(local_tokens, official_tokens)),
        "generated_tokens": local_tokens[0].tolist(),
    }
    del official, local
    return result
# END SOLUTION


# HIDE
if MAIN:
    tests.test_weight_mapping_without_checkpoint(hf_to_local_key, load_hf_mamba_weights)
    tests.test_parity_assembly_without_checkpoint(pinned_mamba_cpu_parity)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

`hf_to_local_key`: the three top-level names (`backbone.embeddings.weight`, `backbone.norm_f.weight`, `lm_head.weight`) and everything under `backbone.layers.` map to themselves. Anything else is a `KeyError`.
</details>

<details>
<summary>Hint 2</summary>

`load_hf_mamba_weights`: `{hf_to_local_key(k): v for k, v in hf_state_dict.items()}`, then `local_model.load_state_dict(mapped, strict=True)`. The returned object has `missing_keys` and `unexpected_keys`.
</details>

<details>
<summary>Hint 3</summary>

For the parity report, compare `local(...)` with `official(...)` on `output_hidden_states=True` for the hidden states (take `.abs().max()` and `.abs().mean()` of each difference), compare the logits the same way, run your cache one token at a time for the cached logits, and compare `local.greedy_generate` with `official.generate(..., do_sample=False)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the real check. (The first run downloads the checkpoint.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

parity_start = time.perf_counter()
parity_report = pinned_mamba_cpu_parity()
tests.test_pinned_mamba_130m_weight_and_output_parity(lambda: parity_report)
print(f"Mapped tensors:       {parity_report['mapped_tensor_count']}")
print(f"Hidden max |diff|:    {parity_report['hidden_max_abs_diff']:.3e} (worst at hidden state {parity_report['hidden_worst_layer']})")
print(f"Hidden mean |diff|:   {parity_report['hidden_max_mean_abs_diff']:.3e}")
print(f"Logits max |diff|:    {parity_report['logits_max_abs_diff']:.3e}")
print(f"Logits mean |diff|:   {parity_report['logits_mean_abs_diff']:.3e}")
print(f"Logits top-1 agree:   {parity_report['logits_top1_agreement']:.3f}")
print(f"Cache max |diff|:     {parity_report['cache_max_abs_diff']:.3e}")
print(f"Greedy tokens match:  {parity_report['greedy_tokens_match']}")
gc.collect()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_pinned_mamba_130m_weight_and_output_parity` passed!
Mapped tensors:       243
Hidden max |diff|:    9.918e-05 (worst at hidden state 23)
Hidden mean |diff|:   3.321e-06
Logits max |diff|:    1.221e-04
Logits mean |diff|:   2.116e-05
Logits top-1 agree:   1.000
Cache max |diff|:     2.975e-04
Greedy tokens match:  True
5992</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

All 25 hidden states match to at most 9.9e-05 (mean 3.3e-06), the logits to at most 1.2e-04 (mean 2.1e-05), and the one-token cache reproduces the full pass to 3.0e-04. The top-1 token agrees at every position and the three greedy tokens are identical.
That is float32 rounding: between 1e-3 and 1e-5, and smaller on average than at the worst entry. A wrong convolution direction, a missing gate or a mismapped tensor would change the logits by far more, and the tests of Parts 1 to 3 catch those.
This is why the check is a *strict* load of 243 tensors followed by a comparison of everything the model computes, not only its answer: your model is the released architecture, not an approximation of it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A memory you can solve by hand

You now have the released architecture. Does it remember? We'll answer that in two steps. First, a model of memory where the right answer is known.

Take a state with a single number. Give each token an *event*, and read what Mamba's gates can do in their extreme settings:

- **WRITE** replaces the state with the token's value: $\bar a = 0$ (forget everything), $\bar b = $ value.
- **HOLD** leaves the state alone: $\bar a = 1$, $\bar b = 0$. A large Δ makes $\bar a$ small; a small Δ makes it close to 1.
- **READ** reads the state out: $C = 1$.
- **ERASE** clears it: $\bar a = 0$, $\bar b = 0$.

A WRITE, a long stretch of HOLDs, and a READ is the smallest memory task there is.
We'll run it through three mechanisms that get exactly the same inputs: the selective state; one **causal attention** head whose query picks out the earlier WRITE (a ceiling: it sees every earlier token); and an actual width-8 **depthwise causal convolution**.
This is an organism, not Mamba-130M: its gates are written by hand, so it shows what the architecture *can* do, not what any trained model *does*. Part 5 asks the second question.

The helpers that build the gates, read out the state and implement the two controls are given. You implement the intervention, which sets the state to a chosen value at a chosen position and lets the recurrence carry on.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

EVENT_HOLD, EVENT_WRITE, EVENT_READ, EVENT_ERASE = 0, 1, 2, 3


@dataclass(frozen=True)
class MemoryBenchmarkResult:
    distances: t.Tensor
    selective_error: t.Tensor
    attention_error: t.Tensor
    convolution_error: t.Tensor
    trace_labels: tuple[str, ...]
    trace_state: t.Tensor
    conv_kernel: int


def build_event_coefficients(event_ids: t.Tensor, values: t.Tensor) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """The exact gates (a, b, c) for WRITE/HOLD/READ/ERASE events: a=0 on WRITE and ERASE, b=value on WRITE, c=1 on READ."""
    a = t.ones((*values.shape, 1), dtype=values.dtype, device=values.device)
    b, c = t.zeros_like(a), t.zeros_like(a)
    write = event_ids.eq(EVENT_WRITE)
    read = event_ids.eq(EVENT_READ)
    erase = event_ids.eq(EVENT_ERASE)
    a[..., 0][write | erase] = 0
    b[..., 0][write] = values[write]
    c[..., 0][read] = 1
    return a, b, c


def selective_readout(states: t.Tensor, c: t.Tensor) -> t.Tensor:
    """What the READ events see: the state weighted by c."""
    return (states * c).sum(dim=-1)


def causal_attention_memory(event_ids: t.Tensor, values: t.Tensor, read_position: int, logit_gap: float = 30.0) -> t.Tensor:
    """One causal attention head whose query gives every earlier WRITE token a score `logit_gap` above every other token."""
    positions = t.arange(event_ids.shape[1], device=event_ids.device)
    scores = t.full(event_ids.shape, -logit_gap, dtype=values.dtype, device=values.device)
    scores[event_ids.eq(EVENT_WRITE)] = logit_gap
    scores[:, positions > read_position] = -t.inf
    weights = scores.softmax(dim=-1)
    write_values = t.where(event_ids.eq(EVENT_WRITE), values, t.zeros_like(values))
    return (weights * write_values).sum(dim=-1)


def finite_causal_conv_memory(event_ids: t.Tensor, values: t.Tensor, kernel_size: int) -> t.Tensor:
    """Pass the WRITE values through a depthwise causal convolution of width `kernel_size` (your Part 2 function, all-ones kernel)."""
    impulses = t.where(event_ids.eq(EVENT_WRITE), values, t.zeros_like(values)).unsqueeze(-1)
    weight = t.ones(1, 1, kernel_size, dtype=values.dtype, device=values.device)
    return causal_depthwise_conv1d(impulses, weight)[..., 0]

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `intervene_on_state`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 8-10 minutes on this exercise.
> ```

Implement `intervene_on_state(a, b, position, replacement, initial_state)`. Run the recurrence up to and including `position`, then *replace* the state at `position` with `replacement` (default 0) and carry on from there with the original `a` and `b`.
Return all the states, with the replaced state at `position`. Raise `IndexError` if `position` is outside the sequence. This is the state ablation of the whole section: what would the later tokens see if the memory had been wiped at this moment?

The tests check that an intervention after a READ can't change that READ, that one after a WRITE removes it from every later READ, and a hand-worked sequence.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
def intervene_on_state(
    a: t.Tensor,
    b: t.Tensor,
    position: int,
    replacement: t.Tensor | float = 0.0,
    initial_state: t.Tensor | None = None,
) -> t.Tensor:
    """States of the recurrence when the state at `position` is replaced by `replacement`."""

    raise NotImplementedError()
# END EXERCISE
# SOLUTION
def intervene_on_state(
    a: t.Tensor,
    b: t.Tensor,
    position: int,
    replacement: t.Tensor | float = 0.0,
    initial_state: t.Tensor | None = None,
) -> t.Tensor:
    """States of the recurrence when the state at `position` is replaced by `replacement`."""

    if not 0 <= position < a.shape[1]:
        raise IndexError("position is outside the sequence.")
    prefix = sequential_affine_scan(a[:, : position + 1], b[:, : position + 1], initial_state)
    state = t.broadcast_to(t.as_tensor(replacement, dtype=b.dtype, device=b.device), prefix[:, -1].shape).clone()
    prefix = prefix.clone()
    prefix[:, -1] = state
    suffix = []
    for index in range(position + 1, a.shape[1]):
        state = a[:, index] * state + b[:, index]
        suffix.append(state)
    return prefix if not suffix else t.cat([prefix, t.stack(suffix, dim=1)], dim=1)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_state_intervention_is_causal(intervene_on_state)
    tests.test_event_controls_literal(
        build_event_coefficients, selective_readout, intervene_on_state, causal_attention_memory, finite_causal_conv_memory
    )
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`sequential_affine_scan(a[:, :position + 1], b[:, :position + 1], initial_state)` gives the states up to the position. Overwrite the last one with the replacement (broadcast it to the state's shape), then keep stepping `state = a[:, i] * state + b[:, i]` for the remaining positions and concatenate.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def run_memory_delay_benchmark(
    distances: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
    conv_kernel: int = 8,
    values: tuple[float, ...] = (-1.25, -0.5, 0.75, 1.5),
) -> MemoryBenchmarkResult:
    """For each distance, write each value once, hold for `distance` tokens, read, and report each mechanism's mean absolute error."""
    selective_error, attention_error, convolution_error = [], [], []
    trace_labels: tuple[str, ...] = ()
    trace_state = t.empty(0)
    for distance in distances:
        method_outputs: list[list[t.Tensor]] = [[], [], []]
        for value in values:
            event_ids = t.tensor([[EVENT_WRITE] + [EVENT_HOLD] * (distance - 1) + [EVENT_READ]])
            inputs = t.zeros_like(event_ids, dtype=t.float64)
            inputs[0, 0] = value
            a, b, c = build_event_coefficients(event_ids, inputs)
            states = sequential_affine_scan(a, b)
            method_outputs[0].append(selective_readout(states, c)[0, -1])
            method_outputs[1].append(causal_attention_memory(event_ids, inputs, distance)[0])
            method_outputs[2].append(finite_causal_conv_memory(event_ids, inputs, conv_kernel)[0, -1])
            if distance == max(distances) and value == values[-1]:
                trace_labels = tuple([f"WRITE {value:+.2f}"] + ["hold"] * (distance - 1) + ["READ"])
                trace_state = states[0, :, 0]
        target = t.tensor(values, dtype=t.float64)
        selective_error.append((t.stack(method_outputs[0]) - target).abs().mean())
        attention_error.append((t.stack(method_outputs[1]) - target).abs().mean())
        convolution_error.append((t.stack(method_outputs[2]) - target).abs().mean())
    return MemoryBenchmarkResult(
        distances=t.tensor(distances),
        selective_error=t.stack(selective_error),
        attention_error=t.stack(attention_error),
        convolution_error=t.stack(convolution_error),
        trace_labels=trace_labels,
        trace_state=trace_state,
        conv_kernel=conv_kernel,
    )


# HIDE
if MAIN:
    tests.test_delay_benchmark_literal(run_memory_delay_benchmark)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now sweep the distance from the WRITE to the READ, with four values written each time, and see which mechanism keeps the value.

**Make a prediction first:** plot the error of each read against the distance from 1 to 32. Which mechanism's error stays at zero, which one rises, and at what distance does the rise start for the width-8 convolution?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

benchmark = run_memory_delay_benchmark()
tests.test_selective_memory_signature_has_transformer_and_conv_controls(lambda: benchmark)

value, distance = 1.5, int(benchmark.distances[-1])
events = t.tensor([[EVENT_WRITE] + [EVENT_HOLD] * (distance - 1) + [EVENT_READ]])
inputs = t.zeros_like(events, dtype=t.float64)
inputs[0, 0] = value
a, b, c = build_event_coefficients(events, inputs)
reads = {
    "selective": selective_readout(sequential_affine_scan(a, b), c)[0, -1].item(),
    "state erased after WRITE": selective_readout(intervene_on_state(a, b, 0), c)[0, -1].item(),
    "attention": causal_attention_memory(events, inputs, distance)[0].item(),
    f"conv, K={benchmark.conv_kernel}": finite_causal_conv_memory(events, inputs, benchmark.conv_kernel)[0, -1].item(),
}
print(f"Selective max error:             {benchmark.selective_error.max().item():.3f}")
print(f"Causal-attention max error:      {benchmark.attention_error.max().item():.3f}")
print(f"K=8 conv error by distance:      {dict(zip(benchmark.distances.tolist(), [round(x, 3) for x in benchmark.convolution_error.tolist()]))}")
print(f"Reads at distance {distance} of a written {value}: " + ", ".join(f"{k} {v:.3f}" for k, v in reads.items()))
utils.plot_memory_organism(benchmark, reads, target=value)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/memory_organism.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_selective_memory_signature_has_transformer_and_conv_controls` passed!
Selective max error:             0.000
Causal-attention max error:      0.000
K=8 conv error by distance:      {1: 0.0, 2: 0.0, 4: 0.0, 8: 1.0, 16: 1.0, 32: 1.0}
Reads at distance 32 of a written 1.5: selective 1.500, state erased after WRITE 0.000, attention 1.500, conv, K=8 0.000</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The selective state and attention have zero error at every distance. The width-8 convolution is exact at distances 1, 2 and 4, and wrong by exactly 1.0 from distance 8 on: a width-8 window sees a write only up to 7 tokens back.
An error of 1.0 is the mean size of the written values: the read is 0, not a blurred version of the value.
Panel C shows the long-delay read of a written 1.5: the selective state and attention return 1.5, the convolution returns 0, and so does the selective state when we erase it right after the WRITE (the causal control: the state is what carries the value).
Attention succeeding shows the task isn't impossible. The convolution failing shows what a finite window costs. The erase control shows where the selective model keeps the value.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself: distance and window

Change `PLAY_DISTANCES` and `PLAY_CONV_KERNEL`. Predict the first distance at which the convolution fails before you run it.
Then edit `causal_attention_memory`'s `logit_gap` (the default 30 makes attention certain), and watch what happens to its error as the score gap shrinks and the number of distractors grows: attention is global, but its softmax dilutes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# Try a longer horizon, a wider convolution, and (in causal_attention_memory) a weaker score gap.
PLAY_DISTANCES = (1, 4, 8, 16, 32, 64)
PLAY_CONV_KERNEL = 16
play = run_memory_delay_benchmark(PLAY_DISTANCES, conv_kernel=PLAY_CONV_KERNEL)
utils.plot_memory_errors(play, title_prefix="Try it: ")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/try_distance_and_window.png" width="650">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

With a width-16 convolution the horizon moves out: the convolution is exact at distances 1, 4 and 8 and wrong by the whole value from 16 on (a window of 16 reaches back 15 tokens). The selective state and attention stay exact at every distance.
Now edit `causal_attention_memory`'s `logit_gap` and rerun.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself: hold versus erase

Here is a seven-event sequence: WRITE, HOLD, READ, HOLD, ERASE, HOLD, READ. Choose the written value, the convolution width and the position of an intervention.
Predict both READs (before the ERASE and after it) for the selective state, the intervened state, the finite convolution and the WRITE-key attention head. Does a head that selects the WRITE know about the later ERASE?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_WRITE_VALUE = 1.0
PLAY_CONV_KERNEL = 2
PLAY_ABLATE_POSITION = 1
play_events = t.tensor([[EVENT_WRITE, EVENT_HOLD, EVENT_READ, EVENT_HOLD, EVENT_ERASE, EVENT_HOLD, EVENT_READ]])
play_values = t.tensor([[PLAY_WRITE_VALUE, 9.0, 0.0, -8.0, 7.0, 6.0, 0.0]], dtype=t.float64)
play_a, play_b, play_c = build_event_coefficients(play_events, play_values)
play_states = sequential_affine_scan(play_a, play_b)
play_intervened = intervene_on_state(play_a, play_b, PLAY_ABLATE_POSITION)
play_reads = selective_readout(play_states, play_c)
play_ablated = selective_readout(play_intervened, play_c)
play_conv = finite_causal_conv_memory(play_events, play_values, PLAY_CONV_KERNEL)
play_positions = [2, 6]
play_attention = t.stack([causal_attention_memory(play_events, play_values, position)[0] for position in play_positions])
print("state trace:        ", play_states.flatten().tolist())
print("selective READs:    ", play_reads[0, play_positions].tolist())
print("intervened READs:   ", play_ablated[0, play_positions].tolist())
print("convolution READs:  ", play_conv[0, play_positions].tolist())
print("attention READs:    ", play_attention.tolist())
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].step(range(7), play_states.flatten().numpy(), where="post", label="selective state")
axes[0].step(range(7), play_intervened.flatten().numpy(), where="post", linestyle="--", label="state intervention")
axes[0].set(xticks=range(7), xlabel="event position (WRITE, HOLD, READ, HOLD, ERASE, HOLD, READ)", ylabel="state value", title="Hold, intervention and erase")
axes[0].legend(fontsize=8)
for name, read, offset in [("selective", play_reads[0, play_positions], -0.3), ("intervened", play_ablated[0, play_positions], -0.1), ("finite conv", play_conv[0, play_positions], 0.1), ("WRITE-key attention", play_attention, 0.3)]:
    axes[1].bar(t.arange(2).numpy() + offset, read.numpy(), width=0.2, label=name)
axes[1].set(xticks=[0, 1], xticklabels=["before ERASE", "after ERASE"], xlabel="READ", ylabel="read value", title="A control can retain stale memory")
axes[1].legend(fontsize=7)
fig.tight_layout()
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/hold_vs_erase.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">state trace:         [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
selective READs:     [1.0, 0.0]
intervened READs:    [0.0, 0.0]
convolution READs:   [0.0, 0.0]
attention READs:     [1.0, 1.0]</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The state trace is `[1, 1, 1, 1, 0, 0, 0]`: written at the first event, held until the ERASE at position 4, then zero. The selective state reads 1.0 before the ERASE and 0.0 after it. The intervened state (zeroed at position 1) reads 0 at both READs.
The width-2 convolution reads 0 at both, because the WRITE is more than one token back.
The WRITE-key attention head reads 1.0 at **both**: it finds the WRITE at any distance and doesn't know that an ERASE came after it, so after the ERASE it returns a stale value. Selecting the write is not the same as tracking what the memory should hold.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- Your model, loaded with the released weights, matches Hugging Face's hidden states, logits, cache logits and greedy tokens to float32 rounding. You built the released architecture.
- In an organism with hand-written gates, a selective state holds a value for as long as you like, erases on command, and a state intervention removes the value from every later READ.
- Attention finds the write at any distance but can't erase it. A width-K convolution forgets exactly at its window.
- This is what the architecture *can* do. Whether the trained model does it is Part 5.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ What does Δ do in the real model?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Loading Mamba-130M onto the device

We reuse your loader and put the released weights, in your model, on the GPU if there is one. The tokenizer is the one that ships with the checkpoint, at the same pinned revision.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

real_official, real_model, _ = load_pinned_mamba_130m_cpu()
del real_official
real_model = real_model.to(device).eval().requires_grad_(False)
tokenizer = utils.load_mamba_tokenizer(REAL_MAMBA_MODEL_ID, REAL_MAMBA_REVISION)
texts = utils.load_pile_texts()
print(f"Mamba-130M from scratch on {device}: {sum(p.numel() for p in real_model.parameters()) / 1e6:.0f}M parameters, {len(tokenizer)} tokens in the vocabulary")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What Δ does per token

In the toy organism, a WRITE had $\bar a = 0$ and a HOLD had $\bar a = 1$. In the real model nobody wrote those gates down; the model has Δ.
Recall that $\bar a = e^{\Delta A}$: a large Δ makes $\bar a$ small (the old state is forgotten and the token is written hard), and a small Δ leaves the state almost untouched.
So Δ at a token is the model's choice of how much to write it and how much to forget. Each layer has one Δ per channel, 1,536 numbers per token.
We'll summarise them by their mean over channels, and read them from the model without changing it, with a **forward hook**: a function PyTorch calls with a module's output every time the module runs.

One practical point. The very first token of a sequence has no beginning-of-text token before it, and the model treats it differently: its Δ is about twice that of an average token. We leave position 0 out of every average.

**Make a prediction first:** across a few thousand tokens of ordinary text, will Δ be larger on content words ("river", "market") or on punctuation? And which kind of token do you expect to get the largest Δ: digits, content words, punctuation, or spaces and newlines?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `delta_per_token`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `delta_per_token(model, tokens, layers)`.
For each layer in `layers`, return Δ at every token, averaged over the channels, as a tensor of shape `(len(layers), batch, seq)`, in the order the layers were given. Δ is `softplus` of the output of that layer's `mixer.dt_proj` (you built that in Part 2).
Read it with a forward hook on `dt_proj`, run the model once on `tokens`, and **remove your hooks** before returning.

The test uses a fake model whose Δ you can compute by hand, then checks the layer order and that no hook is left behind.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def delta_per_token(model: MambaForCausalLMFromScratch, tokens: t.Tensor, layers) -> t.Tensor:
    """Mean over channels of softplus(dt_proj output) at every token, for each layer in `layers`: shape (len(layers), batch, seq)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    recorded = {}
    hooks = [
        model.backbone.layers[layer].mixer.dt_proj.register_forward_hook(
            lambda module, args, output, layer=layer: recorded.__setitem__(layer, output)
        )
        for layer in layers
    ]
    try:
        model(tokens)
    finally:
        for hook in hooks:
            hook.remove()
    return t.stack([F.softplus(recorded[layer]).mean(dim=-1) for layer in layers])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_delta_per_token(delta_per_token)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

`module.register_forward_hook(fn)` calls `fn(module, args, output)` after every forward pass of the module, and returns a handle with a `.remove()` method. Store `output` in a dict keyed by the layer.
</details>

<details>
<summary>Hint 2</summary>

`dt_proj`'s output is the *pre-softplus* value. Apply `F.softplus` yourself, then `.mean(dim=-1)` over the channel axis. Use `try: ... finally:` so the hooks come off even if the forward pass fails.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now read Δ from the real model. We use 192 documents of the Pile (`NeelNanda/pile-10k`, pinned), 128 tokens each, in plain ASCII so that every token is one of our classes.
To compare layers, whose Δ differ in scale, we divide each layer's Δ by its own average over the sample, so that "1.0" means "an average token in that layer". Then we average the relative Δ over the 24 layers for each class of token.

**Control:** shuffle the class labels across tokens, many times. If a class's relative Δ is far from 1.0 only because of the particular tokens we happened to label, shuffled labels will show it. Go deeper:
[0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds this kind of permutation null.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def class_deltas(sample: t.Tensor):
    """Relative Δ per token class for a [document, token] sample: each layer's Δ over its own average (token 0 left out)."""
    delta = t.cat([delta_per_token(real_model, sample[i : i + 64], range(24)).cpu() for i in range(0, len(sample), 64)], dim=1)  # [layer, document, token]
    layer_average = delta[:, :, 1:].mean(dim=(1, 2), keepdim=True)
    relative = delta / layer_average
    pieces = [[tokenizer.decode([i]) for i in document] for document in sample.tolist()]
    labels = t.tensor([[utils.CLASSES.index(c) if (c := utils.token_class(p)) in utils.CLASSES else -1 for p in document] for document in pieces])
    usable = t.ones_like(labels, dtype=t.bool)
    usable[:, 0] = False
    by_class = {name: relative[:, (labels == i) & usable].mean().item() for i, name in enumerate(utils.CLASSES)}
    return by_class, relative, labels, usable, delta, layer_average


sample = utils.pile_token_sample(tokenizer, texts, n_docs=192, seq_len=128).to(device)
relative_by_class, relative, labels, usable, delta, layer_average = class_deltas(sample)
token_counts = {name: int(((labels == i) & usable).sum()) for i, name in enumerate(utils.CLASSES)}

generator = t.Generator().manual_seed(0)
flat, flat_labels = relative[:, usable], labels[usable]
shuffled_means = []
for _ in range(200):
    shuffled = flat_labels[t.randperm(len(flat_labels), generator=generator)]
    shuffled_means += [flat[:, shuffled == i].mean().item() for i in range(len(utils.CLASSES))]
null_low, null_high = np.percentile(shuffled_means, [5, 95])

print(f"{'class':14s} {'tokens':>6s}  relative delta")
for name in utils.CLASSES:
    print(f"{name:14s} {token_counts[name]:6d}  {relative_by_class[name]:.3f}")
print(f"shuffled class labels: 5th to 95th percentile {null_low:.3f} to {null_high:.3f}")
print(f"token 0 (no beginning-of-text token): delta is {(delta[:, :, 0].mean() / layer_average.mean()).item():.1f} times an average token's")
utils.plot_class_deltas(relative_by_class, null_low, null_high)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/delta_classes.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">class          tokens  relative delta
digit             814  0.857
content word    13199  0.923
function word    4981  1.105
punctuation      3816  0.915
space            1448  1.654
shuffled class labels: 5th to 95th percentile 0.978 to 1.023
token 0 (no beginning-of-text token): delta is 1.9 times an average token's</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Spaces and newlines get 1.65 times an average token's Δ in the average layer, the largest of any class and far outside the band that shuffled class labels give (0.98 to 1.02).
Function words are slightly above average (1.10), digits are lowest (0.86), and content words (0.92) and punctuation (0.91) are indistinguishable.
So the answer to the prediction is that Δ is *not* larger on content words or on punctuation, and that spaces get the largest Δ.
Two things to keep in mind: the classes are our own heuristics, and an average over 1,536 channels hides channels that behave differently. The heatmap in the next cell shows the same thing token by token.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself: Δ across a prompt

Type your own prompt. The heatmap shows Δ for every layer (rows) and every token (columns), each layer divided by its own average over the sample above, so bright means "this layer is writing this token harder than usual".
Try a line of code, a list of numbers, a paragraph in another language, a repeated sentence. Which tokens light up across many layers at once, and which layers light up for almost any token?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PROMPT = "The meeting is at 10:30 on 14 March.\nBring the report, the slides and a pen."
prompt_ids = t.tensor([tokenizer(PROMPT)["input_ids"]]).to(device)
prompt_delta = delta_per_token(real_model, prompt_ids, range(24))[:, 0].cpu()
prompt_relative = prompt_delta / layer_average[:, 0]
utils.plot_delta_heatmap(prompt_relative, [tokenizer.decode([i]) for i in prompt_ids[0].tolist()], "Δ per token and layer, relative to each layer's average")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/delta_heatmap.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the real model remember?

Δ tells us how the model writes. Whether the model *remembers* is a different question, and we can ask it directly. Give it a list of key-digit pairs, with each key a common word and each digit random, and then repeat one key:

```
 apple 3, river 7, stone 1, ... , lemon 4, apple
```

A model that kept the pair `apple 3` somewhere should put `3` first among the ten digits. We say it **recalls** the pair if the right digit gets rank 0 among the ten digit tokens. Guessing gets this right 10% of the time.
Each prompt has 4 pairs before the one we ask about and some number of pairs after it, so the distance between the digit and the question grows with the number of pairs between them (three tokens each).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `associative_recall_accuracy`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 8-10 minutes on this exercise.
> ```

Implement `associative_recall_accuracy(last_logits, answers, candidates)`. `last_logits` has shape `(n, vocab)`: the model's logits at the last token of each prompt. `answers` holds the right digit token of each prompt and `candidates` the ten digit tokens.
The *rank* of an answer is how many candidates have a strictly larger logit. Return the fraction of prompts with rank 0 and the mean rank.

The test uses hand-made logits in which one non-candidate token has the highest logit overall, so ranking over the whole vocabulary gives a different answer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def associative_recall_accuracy(last_logits: t.Tensor, answers: t.Tensor, candidates: t.Tensor) -> tuple[float, float]:
    """The fraction of prompts whose answer has rank 0 among the candidates, and the mean rank (0 is best)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    candidate_logits = last_logits[:, candidates]
    answer_logits = last_logits.gather(1, answers[:, None])
    rank = (candidate_logits > answer_logits).sum(dim=1)
    return (rank == 0).float().mean().item(), rank.float().mean().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_associative_recall_accuracy(associative_recall_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`last_logits[:, candidates]` has one column per digit. Compare it with the answer's own logit, `last_logits.gather(1, answers[:, None])`: the number of candidates strictly above it is the rank.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Ablating the state

If the recurrent state is where the model keeps the pair, then wiping the state right after the pair should delete the memory, and wiping it *before* the pair should not. You built the tool in Part 3: the cache is the state, and you can edit it.
To wipe the state, run the model one token at a time, and at chosen positions set each chosen layer's SSM state to zero before reading the next token. The convolution cache is left alone.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ablate_ssm_state`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 12-15 minutes on this exercise.
> ```

Implement `ablate_ssm_state(model, tokens, layers, positions)`. Feed `tokens` (shape `(batch, seq)`) through `model` one token at a time with `use_cache=True`, threading the `states` from one step to the next.
Before reading the token at index `p`, if `p` is in `positions` and there is a state yet, replace the `ssm_state` of every layer whose index is in `layers` with zeros (build a new `MambaInferenceState` with `dataclasses.replace`).
Return the logits at the last token, shape `(batch, vocab)`.

The tests use a tiny model with a width-1 convolution, where wiping every layer's state before token 4 must give exactly what you get from running `tokens[4:]` alone, and a width-3 one, where the convolution cache still carries the last tokens across the wipe.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def ablate_ssm_state(model: MambaForCausalLMFromScratch, tokens: t.Tensor, layers, positions) -> t.Tensor:
    """Last-token logits when the SSM state of each layer in `layers` is zeroed just before each index in `positions` is read."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    states = None
    for position in range(tokens.shape[1]):
        if states is not None and position in positions:
            states = tuple(replace(s, ssm_state=t.zeros_like(s.ssm_state)) if i in layers else s for i, s in enumerate(states))
        out = model(tokens[:, position : position + 1], states=states, use_cache=True)
        states = out.states
    return out.logits[:, -1]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ablate_ssm_state(ablate_ssm_state)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

`states` starts as `None`; at position 0 the model builds a fresh zero state itself. `layers` and `positions` can be tuples or ranges: `position in positions` works for both.
</details>

<details>
<summary>Hint 2</summary>

`MambaInferenceState` is a frozen dataclass, so `replace(s, ssm_state=t.zeros_like(s.ssm_state))` makes the edited copy. Keep `s.conv_state` as it is.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature result

Now the sweep. For five distances, we run 200 prompts through the released model, four ways:

- **intact:** nothing touched;
- **state erased after the pair:** every layer's state zeroed right after the key-digit pair we'll ask about;
- **state erased before the pair:** every layer's state zeroed right before it, which removes the pairs that came earlier but not the one we ask about;
- **state erased before every token:** the model keeps its convolution caches and its own token-by-token update, but carries nothing forward in its SSM state. This is our convolution-only control.
  (Dropping the readout altogether, by zeroing $C$, is not a fair control: it breaks the model at every distance, even 8 tokens, so it proves nothing about memory.)

**Make a prediction first:** which hurts recall: erasing the state after the pair, or before it? And what will the model with no memory in its state score? (Stacking 24 layers of width-4 convolutions lets the last token reach back 73 tokens. Will recall survive out to that distance without a state?)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_PROMPTS, N_BEFORE = 200, 4
PAIRS_AFTER = (2, 6, 14, 30, 62)  # key-digit pairs between the pair we ask about and the question
DISTANCES = [3 * n + 2 for n in PAIRS_AFTER]  # tokens from the digit to the question
PAIR_START = 3 * N_BEFORE  # index of the first token of the pair we ask about
digit_tokens = utils.digit_ids(tokenizer)
everywhere = range(10**6)

conditions = {
    "intact": ((), ()),
    "after": (range(24), (PAIR_START + 3,)),  # before the first token after the pair
    "before": (range(24), (PAIR_START,)),
    "reset": (range(24), everywhere),
}


def recall(layers, positions, pairs_after: int, seed: int = 0, n_prompts: int = N_PROMPTS, chunk: int = 100) -> float:
    prompts, answers = utils.make_recall_prompts(tokenizer, n_prompts, N_BEFORE, pairs_after, seed)
    logits = [ablate_ssm_state(real_model, prompts[i : i + chunk].to(device), layers, positions).float().cpu() for i in range(0, n_prompts, chunk)]
    return associative_recall_accuracy(t.cat(logits), answers, digit_tokens)[0]


sweep_start = time.perf_counter()
results = {name: [recall(*condition, n) for n in PAIRS_AFTER] for name, condition in conditions.items()}
print(f"Recall of the digit (rank 0 among ten; chance 0.10), {N_PROMPTS} prompts per cell, ±{utils.binomial_halfwidth(0.4, N_PROMPTS):.2f} at 95%")
print(f"{'distance (tokens)':>20s}  " + "  ".join(f"{d:>5d}" for d in DISTANCES))
for name, label in [("intact", "intact"), ("after", "erased after pair"), ("before", "erased before pair"), ("reset", "erased each token")]:
    print(f"{label:>20s}  " + "  ".join(f"{x:>5.2f}" for x in results[name]))
print(f"({time.perf_counter() - sweep_start:.0f} s)")
analytic = run_memory_delay_benchmark((1, 2, 4, 8, 16, 32, 64, 128, 192), conv_kernel=8)
utils.plot_signature(analytic, {"distances": DISTANCES, **results}, chance=0.1, n_prompts=N_PROMPTS)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/signature.png" width="1200">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Recall of the digit (rank 0 among ten; chance 0.10), 200 prompts per cell, ±0.07 at 95%
   distance (tokens)      8     20     44     92    188
              intact   0.35   0.45   0.44   0.45   0.31
   erased after pair   0.09   0.09   0.09   0.09   0.08
  erased before pair   0.13   0.28   0.28   0.22   0.16
   erased each token   0.12   0.09   0.10   0.13   0.09
(22 s)</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**Intact:** the model puts the right digit first among ten 35 to 45% of the time out to 92 tokens, and 31% at 188 tokens, against 10% by chance (each cell is about ±7 points at 95%).
It is lowest at 8 tokens, where only 7 pairs have been read, which suggests it needs a few examples to pick up the format; we didn't test that. **State erased right after the pair:** 8 to 9% at every distance, chance. The memory is gone.
**State erased before the pair:** 13 to 28%, above chance but well below intact.
Erasing before the pair also removes the earlier pairs that taught the model the format, so this control costs recall for a second reason, and the ordering "after is far worse than before" is the part that carries the point.
**State erased before every token:** 9 to 13% at every distance, even 8 tokens, well inside the 73-token reach of the stacked convolutions: the model doesn't use its convolutions as a memory for this task.
The organism in panel A is perfect and the real model is not, but the real model shows the same shape: a finite window forgets at once, the state holds.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- Δ is the model's step size, token by token. On ordinary text it is largest on spaces and newlines and smallest on digits, and it doesn't separate content words from punctuation. Shuffled class labels stay near 1.0, so these differences are not noise.
- The released Mamba-130M recalls a key-digit pair well above the 10% of chance, out to 188 tokens.
  Wiping its recurrent state right after the pair takes it to chance, wiping it before the pair costs part of it (it removes the earlier pairs that show the format) but not all, and a model that carries nothing in its state is at chance at every distance we tried.
- The organism's shape is there in the real model: the state holds, and a finite window doesn't. But the real model is far from the organism's perfect recall (a third to a half of the time, not always), and the quiz asks what you can predict about it.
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
You've built the scan, the block, the cache and the language model, matched the released Mamba-130M, read its Δ, and tested its memory. We ran five more experiments with the same tools and haven't shown you any. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a method, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and a neighbouring interval earns half. The ranking earns one point per correctly ordered pair. There are 22 points in total. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** In your runs, a width-8 convolution on the organism reads a written value correctly up to distance 4 and not at all from distance 8 on, with attention and the selective state exact at every distance.
The released Mamba-130M recalls the digit 45% of the time at 92 tokens and 31% at 188 tokens (chance is 10%), and 8% with its state erased right after the pair. Relative Δ is 1.65 on spaces, 0.92 on content words, 0.92 on punctuation and 0.86 on digits.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A narrower convolution &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4 you swept the WRITE-to-READ distance on the organism and watched a width-8 convolution lose the value.

**This question changes.** The width of the convolution, and the distances we try (every distance from 1 to 16).

```diff
- benchmark = run_memory_delay_benchmark()
+ benchmark = run_memory_delay_benchmark(tuple(range(1, 17)), conv_kernel=2)
```

**At which distance does the convolution's read error first reach 1?**

| a | b | c | d | e |
|---|---|---|---|---|
| 1 | 2 | 3 to 4 | 5 to 8 | 9 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Twice as far &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 5 you measured how often the intact released model recalls the digit, out to 62 pairs (188 tokens) between the pair and the question.

**This question changes.** The distance. We put 124 pairs (374 tokens) between the pair and the question, which is twice as far as the largest distance you ran, and average over three sets of 200 prompts (seeds 1, 2 and 3).

```diff
- recall((), (), 62)
+ recall((), (), 124, seed=s)   # s = 1, 2, 3
```

**What fraction of prompts does the model recall?** (Chance is 0.10.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.12 | 0.12 to 0.22 | 0.22 to 0.30 | 0.30 to 0.40 | above 0.40 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. One layer's state &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 5 you erased the state of *all 24 layers* right after the pair and recall fell to chance.

**This question changes.** The layers. We erase only layer 12's state, right after the pair, with 30 pairs (92 tokens) between the pair and the question, and average over three sets of 200 prompts (seeds 1, 2 and 3).

```diff
- recall(range(24), (PAIR_START + 3,), 30)
+ recall((12,), (PAIR_START + 3,), 30, seed=s)   # s = 1, 2, 3
```

**What fraction of prompts does the model recall?** (Chance is 0.10; the intact model scored about 0.4 here.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.12 | 0.12 to 0.22 | 0.22 to 0.30 | 0.30 to 0.43 | above 0.43 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Four kinds of token, ranked by Δ &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 6 points

**From the lesson.** In Part 5 you measured the relative Δ of five classes of token on 192 documents of the Pile.

**This question changes.** The documents. We measure again on three samples of 192 documents each (the lesson's own and the two after it), and average each class's relative Δ over the three.

```diff
- relative_by_class = class_deltas(sample)[0]                    # sample: the first 192 documents
+ relative_by_class = class_deltas(other_sample)[0]              # three samples of 192 documents, then average
```

**Rank DIGIT, CONTENT, PUNCT and SPACE by relative Δ, from lowest to highest, writing `=` for classes within 0.05 of each other.** For example `DIGIT < SPACE = PUNCT = CONTENT`. The runs are `DIGIT`, `CONTENT` (content words), `PUNCT` (punctuation) and `SPACE` (spaces and newlines).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A weaker attention head &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** In Part 4 the organism's attention head read the written value exactly at every distance, because its query scores the WRITE token 30 above every other token.

**This question changes.** The score gap, from 30 to 0.5, at distance 64 (one WRITE and 64 other tokens, including the READ itself). Everything else is as in the lesson.

```diff
- causal_attention_memory(events, inputs, 64, logit_gap=30.0)
+ causal_attention_memory(events, inputs, 64, logit_gap=0.5)
```

**What is the attention head's mean absolute read error, over the four written values?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.5 | 0.5 to 0.9 | 0.9 to 0.99 | above 0.99 |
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

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",  # a ranking such as "DIGIT < SPACE = PUNCT"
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
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

quiz = Quiz({
    "Q1": Interval("b", points=3),
    "Q2": Interval("d", points=4),
    "Q3": Interval("d", points=4),
    "Q4": Ranking("DIGIT < CONTENT = PUNCT < SPACE"),
    "Q5": Interval("d", points=5),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a narrower convolution</summary>

Read error of the width-2 convolution: **0.00 at distance 1, then 1.00 at every distance from 2 on.** It first reaches 1 at distance 2.

**Answer: b.**

**The mental model.** A width-$K$ causal convolution sees the current token and the $K-1$ before it. Your width-8 convolution was exact at distance 4 and failed at distance 8, not 9 or 16: a write at distance $d$ is visible only if $d \le K - 1$.
With $K = 2$ that is distance 1, so the value is gone at distance 2. The error is exactly 1 because the read is exactly 0 and the written values average 1 in size: the convolution doesn't blur the value, it has nothing to read.

If you chose c or d, you expected the window to reach about $K$ or $2K$ tokens, or to fade gradually. If you chose a, you expected the first step to fail.
</details>

<details>
<summary>Reveal - Q2: twice as far</summary>

Recall at 374 tokens, on three sets of prompts: **0.345, 0.335 and 0.330** (mean 0.337). In your sweep it was 0.31 at 188 tokens and 0.45 at 92 tokens.

**Answer: d.**

**The mental model.** Your Part 5 curve fell slowly with distance (from about 0.45 at 92 tokens to about 0.31 at 188). A state that fades by a fixed fraction per token would lose almost everything by 374 tokens, as the convolution does at its horizon.
This one doesn't: most tokens have a small Δ in most channels, so the state holds what it holds until something overwrites it, and doubling the distance costs a little, not most of the recall.
At 374 tokens the model still recalls about a third of the time, above the 10% of chance. (Each of these runs has a 95% interval of about ±0.07, so the drop from 188 to 374 tokens is within the noise.)

If you chose a or b, you expected recall to disappear beyond the distances you ran. If you chose e, you expected it to hold at the best level of the lesson.
</details>

<details>
<summary>Reveal - Q3: one layer's state</summary>

Recall with only layer 12's state erased: **0.380, 0.335 and 0.370** (mean 0.362). The intact model on the same prompts: 0.400, 0.385 and 0.400 (mean 0.395). With all 24 layers erased, recall at this distance in your sweep was 0.09.

**Answer: d.**

**The mental model.** Erasing every layer's state sent recall to chance, so the state is needed. That doesn't mean one layer holds the pair.
Wiping one layer of 24 takes only a little off, so the pair is carried by several layers' states at once, and the later layers can read it from the others. We haven't looked at which layers hold which pairs: this is the redundancy the Bonus leaves open.

If you chose a or b, you expected one layer to be as important as all of them together. If you chose e, you expected erasing a layer to help (it doesn't at this distance, within the noise).
</details>

<details>
<summary>Reveal - Q4: four kinds of token, ranked by Δ</summary>

Relative Δ on three samples of 192 documents (the lesson's own and the two after it):
**digits 0.857, 0.763 and 0.797** (mean 0.806), **content words 0.923, 0.931 and 0.928** (mean 0.927), **punctuation 0.915, 0.925 and 0.946** (mean 0.929), **spaces 1.654, 1.648 and 1.646** (mean 1.649).
With a tie at 0.05, the ranking is **DIGIT < CONTENT = PUNCT < SPACE**.

**Answer: DIGIT < CONTENT = PUNCT < SPACE.**

**The mental model.** Part 5 showed three things. Spaces and newlines get the largest Δ, about 1.65 times a layer's average, so they write hard and let the old state go: they tend to mark the start of a new piece of text.
Digits get the smallest, about 0.8 (a number's digits belong together). And content words and punctuation were indistinguishable in your 192-document sample, 0.92 against 0.92, so a sample of other documents gives the same tie.
The shuffled-label band (0.98 to 1.02) is far narrower than any of these gaps, so none of this is noise. We didn't test *why* the model sets Δ this way.

If you put punctuation above content words, you expected punctuation to act as a boundary like a space. It doesn't get the large Δ that whitespace does.
If you put digits equal to the words, you expected only spaces to be special; digits sit lower, but by less than the gap to spaces, and a smaller sample puts them nearer the words (0.857 in the lesson's sample, 0.763 in the next).
</details>

<details>
<summary>Reveal - Q5: a weaker attention head</summary>

Mean read error with a score gap of 0.5 at distance 64: **0.959** (0.959 times the size of each written value, whatever the value).

**Answer: d.**

**The mental model.** Attention is "all-context" only in what it can *see*. What it *retrieves* depends on how sharp its softmax is. With a gap of 30 the WRITE token takes all the weight, and the read is exact.
With a gap of 0.5 it competes with 64 other tokens: its weight is $e^{0.5} / (e^{0.5} + 64\,e^{-0.5}) = 0.041$, so the head returns 4% of the value and is wrong by the other 96%.
The weight of the write falls as the number of distractors grows, so the error approaches the whole value as the context grows.

If you chose a or b, you expected a weak head to still find the write. If you chose e, you expected it to find nothing at all: it finds 4% of the value.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Pick the question you got most wrong and reproduce it. Q1 is the cheapest, and Q5 is one line:

```python
errors = run_memory_delay_benchmark(tuple(range(1, 17)), conv_kernel=2).convolution_error
print([round(e, 2) for e in errors.tolist()])
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reruns all the key runs and draws the figure below. It takes about half a minute on a GPU. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right


def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


quiz_start = time.perf_counter()

# Q1: a width-2 convolution on the organism: the first distance at which its read error reaches 1
q1_distances = tuple(range(1, 17))
q1_errors = run_memory_delay_benchmark(q1_distances, conv_kernel=2).convolution_error.tolist()
q1 = next(d for d, e in zip(q1_distances, q1_errors) if e >= 1.0 - 1e-9)
print(f"Q1: the width-2 convolution's error first reaches 1 at distance {q1} (errors {[round(e, 2) for e in q1_errors[:4]]} ...)")

# Q2: the intact model at 124 pairs (374 tokens), twice the largest distance in the lesson, three sets of prompts
q2_runs = [recall((), (), 124, seed=s) for s in (1, 2, 3)]
q2 = float(np.mean(q2_runs))
print(f"Q2: recall at 374 tokens {[round(r, 3) for r in q2_runs]}, mean {q2:.3f} (at 188 tokens in the lesson: {results['intact'][-1]:.3f})")

# Q3: only layer 12's state erased after the pair, at 92 tokens, three sets of prompts
q3_runs = [recall((12,), (PAIR_START + 3,), 30, seed=s) for s in (1, 2, 3)]
q3_intact = [recall((), (), 30, seed=s) for s in (1, 2, 3)]
q3 = float(np.mean(q3_runs))
print(f"Q3: layer 12 erased {[round(r, 3) for r in q3_runs]}, mean {q3:.3f}; intact on the same prompts {[round(r, 3) for r in q3_intact]}")

# Q4: relative delta of four classes, on three disjoint samples of 192 documents (the first is the lesson's own)
CLASS_OF = {"DIGIT": "digit", "CONTENT": "content word", "PUNCT": "punctuation", "SPACE": "space"}
q4_runs = {name: [] for name in CLASS_OF}
for skip in (0, 192, 384):
    by_class = class_deltas(utils.pile_token_sample(tokenizer, texts, n_docs=192, seq_len=128, skip=skip).to(device))[0]
    for name, class_name in CLASS_OF.items():
        q4_runs[name].append(by_class[class_name])
q4 = {name: float(np.mean(v)) for name, v in q4_runs.items()}
print("Q4: relative delta " + ", ".join(f"{name} {q4[name]:.3f} {[round(x, 3) for x in q4_runs[name]]}" for name in q4))

# Q5: attention with a score gap of 0.5 instead of 30, at distance 64 (analytic, so no seeds)
q5_errors = []
for written in (-1.25, -0.5, 0.75, 1.5):
    events = t.tensor([[EVENT_WRITE] + [EVENT_HOLD] * 63 + [EVENT_READ]])
    inputs = t.zeros_like(events, dtype=t.float64)
    inputs[0, 0] = written
    q5_errors.append(abs(causal_attention_memory(events, inputs, 64, logit_gap=0.5)[0].item() - written))
q5 = float(np.mean(q5_errors))
print(f"Q5: attention with a score gap of 0.5, mean error at distance 64: {q5:.3f}")
print(f"({time.perf_counter() - quiz_start:.0f} s)")

utils.plot_quiz_runs([
    {"title": "Q1: width-2 convolution", "ylabel": "read error", "bars": {"distance 1": q1_errors[0], "distance 2": q1_errors[1], "distance 4": q1_errors[3]}, "highlight": ["distance 2"]},
    {"title": "Q2: recall at twice the distance", "ylabel": "recall of the digit", "ylim": (0, 0.7), "bars": {"188 tokens": results["intact"][-1], "374 tokens": q2}, "highlight": ["374 tokens"]},
    {"title": "Q3: one layer's state erased", "ylabel": "recall of the digit", "ylim": (0, 0.7), "bars": {
            "intact": float(np.mean(q3_intact)), "layer 12 erased": q3, "all layers erased": results["after"][3],
        }, "highlight": ["layer 12 erased"]},
    {"title": "Q4: relative delta by class", "ylabel": "delta over the layer average", "bars": q4, "highlight": list(q4)},
    {"title": "Q5: attention, gap 0.5", "ylabel": "mean read error at distance 64", "bars": {"gap 30": 0.0, "gap 0.5": q5}, "highlight": ["gap 0.5"]},
])

# The written key must match what these runs produced.

EDGES = {"Q1": [1.5, 2.5, 4.5, 8.5], "Q2": [0.12, 0.22, 0.30, 0.40], "Q3": [0.12, 0.22, 0.30, 0.43], "Q5": [0.1, 0.5, 0.9, 0.99]}
measured = {"Q1": q1, "Q2": q2, "Q3": q3, "Q5": q5}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.3f} falls in interval {letter}"
q4_key = Ranking.from_values(q4, eps=0.05).key_text
assert quiz.questions["Q4"].key_text == q4_key, f"Q4: the key says {quiz.questions['Q4'].key_text}, but the runs give {q4_key}"
print("The key matches the runs:", {name: quiz.questions[name].key for name in measured}, "and Q4:", q4_key)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1500">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

One panel per question, with every key run on it. **Q1:** the width-2 convolution is exact at distance 1 and wrong by the whole value from distance 2. **Q2:** recall at 374 tokens is about the same as at 188.
**Q3:** erasing one layer's state leaves recall near the intact level, where erasing all 24 took it to chance. **Q4:** relative Δ by class: spaces highest, digits lowest, content words and punctuation together.
**Q5:** a weaker attention head returns almost none of the written value.
</details>

## What this quiz tested

- **A finite window forgets exactly at its edge** (Q1). A width-$K$ convolution sees the last $K-1$ tokens before the current one, and nothing beyond.
- **A recurrent state doesn't fade on a schedule** (Q2). Doubling the distance cost little of the recall.
- **Needed is not the same as localised** (Q3). Erasing all the states destroys the memory and erasing one doesn't.
- **Δ marks boundaries** (Q4). Spaces get the largest Δ and digits the smallest, and Δ doesn't tell content words from punctuation.
- **"All-context" is not "retrieves"** (Q5). Attention needs a sharp score to find one token among many.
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

Everything about the real model here is one checkpoint (Mamba-130M, the smallest released), one task (ten digits behind common-word keys), a few hundred prompts in each cell (about ±5% at 95%), and one tokenizer. The organism is a hand-written model of memory, not a trained one.

- We did not show that larger Mamba models, or this one on other tasks, keep memory the way it keeps these pairs. We did not test pairs whose values are words, or keys that repeat.
- Erasing the state wipes all 24 layers at once. Wiping a single layer's state (quiz question 3) shows the memory isn't in one layer. We didn't look for which layers, channels or state dimensions hold a pair.
- "Recall falls to chance when the state is wiped" says the state is *needed*. It doesn't say the digit is stored in the state in a form we could read out: the wipe could also break something the model needs to use the key.
  A stricter control would patch the state from a run with a different digit and check that the answer follows the patch.
- Δ is averaged over 1,536 channels. A layer can be writing in some channels and holding in others, and the average hides it. Our classes are plain heuristics (a short list of function words, "starts with a digit"), on ASCII documents from one sample of the Pile.
- The convolution-only control erases the state before every token. Zeroing $C$ instead is a different control, and it breaks the model at every distance. We use the first because it removes memory and keeps the model working.
- The scan you wrote is the readable one: $O(T)$ steps in a Python loop, or $O(T \log T)$ work in the parallel form. It says nothing about the speed of the released CUDA kernel.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Anomaly hunt: associative does not mean bitwise identical

The sequential scan and the Hillis-Steele scan compute the same states in exact arithmetic. In floating point, addition and multiplication are not associative, so the two can differ.
Sweep the sequence length, the dtype, transition values close to 1 and the update scale.
Find the first case in which the two scans differ by more than $10^{-5}$, find where the largest state excursion happens, and rerun in float64 before you call it a bug in your scan.

**Make a prediction first:** must a longer float32 scan be bitwise equal to the sequential one?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# Floating-point associativity is mathematical, not bitwise. Find when order matters.
def parity_error(length: int, dtype: t.dtype) -> float:
    generator = t.Generator().manual_seed(length)
    a = 0.98 + 0.019 * t.rand(1, length, 4, generator=generator, dtype=dtype)
    b = 0.1 * t.randn(1, length, 4, generator=generator, dtype=dtype)
    return (sequential_affine_scan(a, b) - parallel_affine_scan(a, b)).abs().max().item()


for dtype in (t.float32, t.float64):
    print(dtype, {n: f"{parity_error(n, dtype):.2e}" for n in (32, 128, 512, 2048)})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">torch.float32 {32: '8.94e-08', 128: '5.96e-07', 512: '7.15e-07', 2048: '8.34e-07'}
torch.float64 {32: '4.44e-16', 128: '1.11e-15', 512: '1.11e-15', 2048: '2.11e-15'}</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The two scans are not bitwise equal: in float32 they differ by 9e-08 at 32 tokens and by 8e-07 at 2,048, and in float64 by 4e-16 to 2e-15.
The difference grows slowly with the length and shrinks by nine orders of magnitude in float64, which is rounding, not a bug in your scan.
With these settings we didn't find a case above 1e-5; try transition values closer to 1, a much longer sequence or a larger update scale and see where it first appears.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Selective against fixed parameters

Part 2 said the point of "selective" is that the gates depend on the token. Here is the cheapest test of that claim. In the organism, put a random number in every distractor token (not zeros), so that a model that writes every token has something to write.
A selective model ignores them: its HOLD gate has $\bar b = 0$. A model with **fixed** parameters, the same $\bar a$ and $\bar b$ at every token, can't tell a distractor from a WRITE. Give it a decay $\bar a$ and see.

**Make a prediction first:** can any single fixed decay hold the written value across 64 tokens of noise? What does it cost at 4 tokens?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def fixed_parameter_read(inputs: t.Tensor, decay: float) -> t.Tensor:
    """A state-space model whose gates cannot depend on the token: every token is written with the same decay and weight 1."""
    return sequential_affine_scan(t.full_like(inputs, decay)[..., None], inputs[..., None])[:, -1, 0]


generator = t.Generator().manual_seed(0)
decays = (1.0, 0.95, 0.8)
print(f"{'distance':>8s}  {'selective':>9s}  " + "  ".join(f"fixed {d:<4}" for d in decays))
for distance in (1, 4, 16, 64):
    inputs = t.cat([t.ones(500, 1, dtype=t.float64), t.randn(500, distance, generator=generator, dtype=t.float64)], dim=1)  # WRITE 1.0, then noise
    events = t.tensor([[EVENT_WRITE] + [EVENT_HOLD] * (distance - 1) + [EVENT_READ]]).expand(500, -1)
    a, b, c = build_event_coefficients(events, inputs)
    errors = [(selective_readout(sequential_affine_scan(a, b), c)[:, -1] - 1.0).abs().mean().item()]
    errors += [(fixed_parameter_read(inputs, decay) - 1.0).abs().mean().item() for decay in decays]
    print(f"{distance:>8d}  " + "  ".join(f"{e:>9.3f}" for e in errors))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">distance  selective  fixed 1.0   fixed 0.95  fixed 0.8 
       1      0.000      0.787      0.791      0.815
       4      0.000      1.596      1.482      1.267
      16      0.000      3.405      2.540      1.639
      64      0.000      6.427      2.612      1.543</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The selective organism is exact at every distance. With a fixed decay, every token is written, so the distractors pour into the state.
With a decay of 1 (a pure integrator) the error grows like the square root of the distance (6.4 at 64 tokens, about 0.8 times the square root of 64).
With a decay below 1 the written value fades as well, and the error settles near the size of the value plus the noise from the last few tokens (1.5 to 2.6 at 64 tokens).
No decay is good at every distance, and even at distance 1 the error is about 0.8, because the READ token writes its own noise too. What a fixed model cannot do is write one token and ignore the next. That is the gap that Δ, B and C close.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Where next

[5.4 Mamba-2 and State-Space Duality](../part4_mamba2_ssd/5.4_Mamba-2_and_State-Space_Duality_exercises.ipynb) looks at the same recurrence from the other side: restrict $A$ to a scalar per head and the scan becomes a masked attention-like matrix, with a chunked algorithm that mixes the two views.
It builds on this section's block and cache.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reading

- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) (Gu and Dao, 2023).
- [The official state-spaces/mamba implementation](https://github.com/state-spaces/mamba).
- [Hugging Face Mamba documentation](https://huggingface.co/docs/transformers/model_doc/mamba).
- [The Annotated S4](https://srush.github.io/annotated-s4/): the discretisation of Part 1 in more detail.
'''
