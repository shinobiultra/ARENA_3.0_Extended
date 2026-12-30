# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {
        "title": "Exact copy grammar",
        "icon": "1-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Finite text diffusion",
        "icon": "2-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Matched models and measurements",
        "icon": "3-circle-fill",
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
# [5.8] Discrete Diffusion Language Models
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
Give a model `add 17 + 24 =` and 24 empty slots. It has to write `41`, decide where the answer ends and fill in the
padding. An autoregressive model writes one token at a time, left to right. A diffusion model starts with MASK in
every slot and can reveal the last digit before the first. Would that freedom help with addition? Would you expect
the same winner if you asked the models to close a string of parentheses?

We'll start with a toy where we know the answer for every prefix. Given `[a, b]`, complete `[a, b, a, a, b, b]`.
When a digit first appears, can changing one hidden state still change the final answer? Then you'll train two
small Transformers of the same size on addition, parentheses, color questions and stories. You'll compare each
one with a model trained on shuffled answers, repeating the experiment with three seeds.

**In this section you will:**

- build forward masking, the masked denoising loss, and confidence and uniform remasking samplers
- use activation patching to test when a change to one hidden state can steer the final token, with a patch at
  another position as the control
- derive the finite absorbing-diffusion objective and its reverse kernel, and build one Transformer with bidirectional or causal attention
- train diffusion and autoregressive models at matched size, compare each with shuffled supervision, and examine how the scores vary over three training seeds on the same questions.

**Prerequisites:** [1.1] Transformers from Scratch and [0.3] Optimization & Hyperparameters.

**Time to work through the lesson.** Part 1 has 11 exercises and Part 2 has 13. Their time estimates add up to
roughly 6½ to 9 hours, plus the study in Part 3 and a 25-minute quiz. The timings below cover running the code.

**Setup.** With the data ready, two full CUDA runs including the quiz took about 8 and 16 minutes.
Training the 12 small models in Part 3 took about 7 and 14½ minutes respectively. The first run also needs time to download
about 259 MB of TinyStories training and validation data and build the dataset. On CPU you can run Parts 1 and 2
and the copy-model questions. Part 3, its two quiz experiments and the story example in the Bonus need CUDA.
The solutions notebook includes the plots and tables for all of them.

Each time you run setup, it prints the name of a fresh `run-…` folder for your figures and checkpoints, even on
CPU. Inspect `output_dir` for its full path. Earlier runs stay in place. By default you'll find the folder under `artifacts/learner_text_run` in this
lesson's directory. To choose another parent folder, set `ARENA_DIFFUSION_OUTPUT_DIRECTORY` before setup.
Part 3 uses `data` inside the new run unless you point `ARENA_DIFFUSION_DATA_DIRECTORY` directly at a dataset
folder. If that folder lacks `provenance.json`, Part 3 builds the data there. To repeat the entire study, run
setup again first. The training and generation cells expect to create their own folders in a fresh run.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Exact copy grammar

A two-token prefix fixes a four-token suffix, so every answer is known. You build the forward process and the
samplers, train a tiny conditional denoiser against a shuffled-label control, and patch hidden states across reverse
steps to test which edits survive to the final answer.

> ##### Learning Objectives
>
> - Implement a masking schedule, forward noising, the masked denoising loss and confidence and uniform remasking
> - Compare held-out completions from a conditional denoiser and its shuffled-label control
> - Implement `patch_across_steps` and measure the decision step of each position against its reveal step

### 2️⃣ Finite text diffusion

Real token strings, a fixed 24-slot answer window and no hint of the answer length. You derive the exact finite-step
objective, the reverse kernel and three samplers, then one Transformer that runs bidirectionally for diffusion or
causally for autoregression.

> ##### Learning Objectives
>
> - Derive and implement the finite absorbing-diffusion bound and check it against an enumerated gradient
> - Implement ancestral, uniform and confidence samplers with temperature and blocks
> - Build matched bidirectional and causal Transformers and a shifted autoregressive loss

### 3️⃣ Matched models and measurements

You'll train four models per seed. Each of the two models has a control trained on shuffled answers. Choose
checkpoints using development data, then ask all twelve models the same final questions.

> ##### Learning Objectives
>
> - Understand why checkpoints must be chosen on development data, and what the development objective can and can't tell you
> - Measure accuracy by task and condition, with bootstrap intervals and every seed shown
> - Compare the cost of diffusion and cached autoregressive generation on the same batch

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a run you made.

> ##### Learning Objectives
>
> - Predict how reverse steps, block width and out-of-range inputs change accuracy
> - Predict which patches will change the final answer under a different remasking rule

### ☆ Bonus

A real diffusion LM, what a tiny model does with stories, what this lesson doesn't show, and open questions.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Exact copy grammar
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Part A — an exact copy grammar
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from __future__ import annotations

MAIN = __name__ == "__main__"

import json

import os

import hashlib

import time

import random

import statistics

from collections.abc import Callable

import sys

from dataclasses import dataclass

from pathlib import Path

if MAIN:
    import matplotlib.pyplot as plt

if MAIN:
    from matplotlib.colors import ListedColormap

import numpy as np

if MAIN:
    import pandas as pd

import torch as t

import torch.nn as nn

import torch.nn.functional as F

if MAIN:
    from IPython.display import display

chapter = "chapter5_modern_architectures"

root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())

chapter_dir = root_dir / chapter

section_dir = chapter_dir / "exercises" / "part8_diffusion_language_models"

for path in [root_dir, chapter_dir / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

import part8_diffusion_language_models.tests as tests

import part8_diffusion_language_models.utils as utils

if MAIN:
    NUMERICAL_ONLY = os.environ.get("ARENA_DIFFUSION_NUMERICAL_ONLY", "0") == "1"

if MAIN:
    RUN_COPY_WARMUP = not NUMERICAL_ONLY

if MAIN:
    RUN_TEXT_STUDY = not NUMERICAL_ONLY

if MAIN:
    if RUN_TEXT_STUDY and not t.cuda.is_available():
        RUN_TEXT_STUDY = False
        print("No CUDA GPU found: Parts 1 and 2 run on the CPU, and Part 3's training study is skipped.")

if MAIN:
    device = t.device("cuda" if t.cuda.is_available() and not NUMERICAL_ONLY else "cpu")

if MAIN:
    t.set_num_threads(4)

if MAIN:
    t.set_float32_matmul_precision("highest")

if MAIN:
    output_dir = utils.create_run_directory(section_dir)
    assets_dir = output_dir / "figures"
    print(f"Saving this run in {output_dir.name}/ under your output directory.")
    print(f"torch={t.__version__} | device={device} | numerical only={NUMERICAL_ONLY}")

@dataclass(frozen=True)
class DiscreteDiffusionSchedule:
    mask_probs: t.Tensor
    mask_token_id: int

    @property
    def num_steps(self) -> int:
        return int(self.mask_probs.numel())

@dataclass(frozen=True)
class NoisingResult:
    noisy_tokens: t.Tensor
    mask: t.Tensor
    timesteps: t.Tensor

@dataclass(frozen=True)
class DenoisingStepStats:
    step: int
    mask_fraction: float
    mean_entropy: float
    committed_fraction: float

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What can change after the first reveal?

For prefix `[3, 7]`, the exact target is `[3, 7, 3, 3, 7, 7]`. A diffusion LM begins with an intact condition and a
masked suffix. Each reverse step predicts every suffix position, keeps the most confident guesses, and remasks the
rest.

The table sketches one possible path. Can a digit appear, disappear and come back? We'll track the guesses for
one prefix, then check every held-out prefix against a model trained on shuffled answers.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cold_open = pd.DataFrame({
        "stage": ["condition", "high noise", "partial commitment", "target"],
        "tokens": [
            [3, 7, "MASK", "MASK", "MASK", "MASK"],
            [3, 7, "MASK", "MASK", "MASK", "MASK"],
            [3, 7, 3, 3, "MASK", "MASK"],
            [3, 7, 3, 3, 7, 7],
        ],
    })

if MAIN:
    display(cold_open)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build the masking schedule

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

At timestep `t`, each token is independently replaced by `MASK` with probability `p_t`. Implement the schedule before touching a model.

<details><summary>Help - reveal a hint</summary>

`torch.linspace` gives the exact schedule. Index it with the batch timesteps, then average the selected probabilities.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_linear_mask_schedule_and_expected_fraction` passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def linear_mask_schedule(
    num_steps: int,
    *,
    mask_token_id: int,
    min_mask_prob: float = 0.0,
    max_mask_prob: float = 1.0,
) -> DiscreteDiffusionSchedule:
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")
    if not 0 <= min_mask_prob <= max_mask_prob <= 1:
        raise ValueError("mask probabilities must satisfy 0 <= min <= max <= 1.")
    return DiscreteDiffusionSchedule(
        mask_probs=t.linspace(min_mask_prob, max_mask_prob, num_steps),
        mask_token_id=mask_token_id,
    )


def expected_mask_fraction(schedule: DiscreteDiffusionSchedule, timesteps: t.Tensor) -> float:
    probs = schedule.mask_probs.to(device=timesteps.device, dtype=t.float32)[timesteps]
    return probs.mean().item()
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def linear_mask_schedule(
    num_steps: int,
    *,
    mask_token_id: int,
    min_mask_prob: float = 0.0,
    max_mask_prob: float = 1.0,
) -> DiscreteDiffusionSchedule:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")
    if not 0 <= min_mask_prob <= max_mask_prob <= 1:
        raise ValueError("mask probabilities must satisfy 0 <= min <= max <= 1.")
    return DiscreteDiffusionSchedule(
        mask_probs=t.linspace(min_mask_prob, max_mask_prob, num_steps),
        mask_token_id=mask_token_id,
    )
    # END SOLUTION

def expected_mask_fraction(schedule: DiscreteDiffusionSchedule, timesteps: t.Tensor) -> float:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    probs = schedule.mask_probs.to(device=timesteps.device, dtype=t.float32)[timesteps]
    return probs.mean().item()
    # END SOLUTION

if MAIN:
    tests.test_linear_mask_schedule_and_expected_fraction(linear_mask_schedule, expected_mask_fraction)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    schedule_preview = linear_mask_schedule(6, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)

if MAIN:
    plt.figure(figsize=(6.5, 3.2))

if MAIN:
    plt.plot(range(schedule_preview.num_steps), schedule_preview.mask_probs, marker="o", color="#2a6f97", lw=2.5)

if MAIN:
    plt.ylim(0, 1.05)

if MAIN:
    plt.xlabel("forward timestep")

if MAIN:
    plt.ylabel("mask probability")

if MAIN:
    plt.title("Noise increases toward the all-mask state")

if MAIN:
    plt.grid(alpha=0.2)

if MAIN:
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
At which end of the schedule will the sampler start? Check the mask probability there.

<details><summary>Expected figure</summary>

![Analytic mask schedule](../../instructions/assets/diffusion_lm_mask_schedule.png)

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - apply forward noising

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Draw one Bernoulli decision per token. The test includes the exact zero-noise and all-noise endpoints and a seeded mixed case.

Common bug: drawing one random value per sequence produces all-clean or all-masked rows instead of mixed corruption patterns.

<details><summary>Help - reveal a hint</summary>

Broadcast one probability per batch item over the sequence dimension. Do not draw one mask decision for the whole sequence.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_forward_noising_extremes_and_seeded_masks` passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def apply_forward_noising(
    input_ids: t.Tensor,
    timesteps: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
    *,
    generator: t.Generator | None = None,
) -> NoisingResult:
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape (batch, seq).")
    if timesteps.shape != (input_ids.shape[0],):
        raise ValueError("timesteps must have shape (batch,).")
    if timesteps.min() < 0 or timesteps.max() >= schedule.num_steps:
        raise ValueError("timesteps are out of range for schedule.")
    probs = schedule.mask_probs.to(device=input_ids.device, dtype=t.float32)[timesteps]
    random_values = t.rand(input_ids.shape, generator=generator, device=input_ids.device)
    mask = random_values < probs[:, None]
    noisy = input_ids.clone()
    noisy[mask] = schedule.mask_token_id
    return NoisingResult(noisy_tokens=noisy, mask=mask, timesteps=timesteps)
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def apply_forward_noising(
    input_ids: t.Tensor,
    timesteps: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
    *,
    generator: t.Generator | None = None,
) -> NoisingResult:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape (batch, seq).")
    if timesteps.shape != (input_ids.shape[0],):
        raise ValueError("timesteps must have shape (batch,).")
    if timesteps.min() < 0 or timesteps.max() >= schedule.num_steps:
        raise ValueError("timesteps are out of range for schedule.")
    probs = schedule.mask_probs.to(device=input_ids.device, dtype=t.float32)[timesteps]
    random_values = t.rand(input_ids.shape, generator=generator, device=input_ids.device)
    mask = random_values < probs[:, None]
    noisy = input_ids.clone()
    noisy[mask] = schedule.mask_token_id
    return NoisingResult(noisy_tokens=noisy, mask=mask, timesteps=timesteps)
    # END SOLUTION

if MAIN:
    tests.test_forward_noising_extremes_and_seeded_masks(apply_forward_noising, linear_mask_schedule)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    probe_tokens = t.arange(6).repeat(2000, 1)

if MAIN:
    empirical = []

if MAIN:
    for timestep in range(schedule_preview.num_steps):
        ts = t.full((len(probe_tokens),), timestep)
        gen = t.Generator().manual_seed(100 + timestep)
        empirical.append(apply_forward_noising(probe_tokens, ts, schedule_preview, generator=gen).mask.float().mean().item())

if MAIN:
    plt.figure(figsize=(6.5, 3.2))

if MAIN:
    plt.plot(schedule_preview.mask_probs, label="analytic", marker="o", color="#2a6f97")

if MAIN:
    plt.plot(empirical, label="empirical over 12,000 tokens", marker="x", color="#dd8452")

if MAIN:
    plt.xlabel("forward timestep")

if MAIN:
    plt.ylabel("masked fraction")

if MAIN:
    plt.title("Forward noising matches the analytic schedule")

if MAIN:
    plt.legend(frameon=False)

if MAIN:
    plt.grid(alpha=0.2)

if MAIN:
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Why do the two curves agree exactly at the last timestep but differ slightly at intermediate steps?

<details><summary>Expected figure</summary>

![Analytic and empirical noising fractions](../../instructions/assets/diffusion_lm_noising_calibration.png)

</details>

<details><summary>Answer</summary>

At step 5 the masking probability is one. All 12,000 tokens must be masked. At lower probabilities the
observed fraction can fluctuate around the scheduled value because each token gets its own random draw.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compute masked denoising loss

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Only corrupted positions contribute to the objective. Visible tokens are context; rewarding the model for copying them would inflate performance.

The loss at each masked position is the cross-entropy of the true token under the model's prediction. [0.7 Foundations
Toolkit, Part
1](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds
cross-entropy from scratch if you want to go deeper.

<details><summary>Help - reveal a hint</summary>

Boolean-index all three tensors with `mask`, then call cross entropy on the selected logits and targets.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_masked_denoising_loss_uses_only_masked_positions` passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def masked_denoising_loss(logits: t.Tensor, target_ids: t.Tensor, mask: t.Tensor) -> t.Tensor:
    if logits.shape[:-1] != target_ids.shape or target_ids.shape != mask.shape:
        raise ValueError("logits, target_ids, and mask shapes are incompatible.")
    if not mask.any():
        raise ValueError("masked_denoising_loss requires at least one masked token.")
    return F.cross_entropy(logits[mask.bool()].float(), target_ids[mask.bool()].long())
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def masked_denoising_loss(logits: t.Tensor, target_ids: t.Tensor, mask: t.Tensor) -> t.Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if logits.shape[:-1] != target_ids.shape or target_ids.shape != mask.shape:
        raise ValueError("logits, target_ids, and mask shapes are incompatible.")
    if not mask.any():
        raise ValueError("masked_denoising_loss requires at least one masked token.")
    return F.cross_entropy(logits[mask.bool()].float(), target_ids[mask.bool()].long())
    # END SOLUTION

if MAIN:
    tests.test_masked_denoising_loss_uses_only_masked_positions(masked_denoising_loss)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - remask low-confidence tokens

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

For logits `(batch, length, vocab)`, compute entropy in nats at each position. In the confidence sampler, take
the most likely token at each position and remask the least confident ones. In the uniform control, remask
positions in the supplied tokens using the generator. Both mask `round(length * next_mask_fraction)` slots per
row, using Python's rounding rule. Return a new token tensor and reject fractions outside `[0, 1]`.

<details><summary>Help - reveal a hint</summary>

Use `softmax(...).max(-1)` for confidence and `topk(..., largest=False)` for the positions to remask.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_confidence_remask_entropy_and_uniform_control` passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def token_entropy(logits: t.Tensor) -> t.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    return -(probs * log_probs).sum(dim=-1)


def confidence_remask(
    logits: t.Tensor,
    current_tokens: t.Tensor,
    *,
    mask_token_id: int,
    next_mask_fraction: float,
) -> t.Tensor:
    if not 0 <= next_mask_fraction <= 1:
        raise ValueError("next_mask_fraction must be in [0, 1].")
    probs = F.softmax(logits.float(), dim=-1)
    confidence, predictions = probs.max(dim=-1)
    new_tokens = predictions.to(dtype=current_tokens.dtype)
    num_to_mask = int(round(next_mask_fraction * current_tokens.shape[1]))
    if num_to_mask == 0:
        return new_tokens
    low_conf = confidence.topk(k=num_to_mask, dim=-1, largest=False).indices
    new_tokens.scatter_(1, low_conf, mask_token_id)
    return new_tokens


def uniform_remask(
    tokens: t.Tensor,
    *,
    mask_token_id: int,
    next_mask_fraction: float,
    generator: t.Generator | None = None,
) -> t.Tensor:
    if not 0 <= next_mask_fraction <= 1:
        raise ValueError("next_mask_fraction must be in [0, 1].")
    num_to_mask = int(round(next_mask_fraction * tokens.shape[1]))
    if num_to_mask == 0:
        return tokens.clone()
    scores = t.rand(tokens.shape, generator=generator, device=tokens.device)
    chosen = scores.topk(k=num_to_mask, dim=-1, largest=False).indices
    remasked = tokens.clone()
    remasked.scatter_(1, chosen, mask_token_id)
    return remasked
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def token_entropy(logits: t.Tensor) -> t.Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    return -(probs * log_probs).sum(dim=-1)
    # END SOLUTION

def confidence_remask(
    logits: t.Tensor,
    current_tokens: t.Tensor,
    *,
    mask_token_id: int,
    next_mask_fraction: float,
) -> t.Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not 0 <= next_mask_fraction <= 1:
        raise ValueError("next_mask_fraction must be in [0, 1].")
    probs = F.softmax(logits.float(), dim=-1)
    confidence, predictions = probs.max(dim=-1)
    new_tokens = predictions.to(dtype=current_tokens.dtype)
    num_to_mask = int(round(next_mask_fraction * current_tokens.shape[1]))
    if num_to_mask == 0:
        return new_tokens
    low_conf = confidence.topk(k=num_to_mask, dim=-1, largest=False).indices
    new_tokens.scatter_(1, low_conf, mask_token_id)
    return new_tokens
    # END SOLUTION

def uniform_remask(
    tokens: t.Tensor,
    *,
    mask_token_id: int,
    next_mask_fraction: float,
    generator: t.Generator | None = None,
) -> t.Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not 0 <= next_mask_fraction <= 1:
        raise ValueError("next_mask_fraction must be in [0, 1].")
    num_to_mask = int(round(next_mask_fraction * tokens.shape[1]))
    if num_to_mask == 0:
        return tokens.clone()
    scores = t.rand(tokens.shape, generator=generator, device=tokens.device)
    chosen = scores.topk(k=num_to_mask, dim=-1, largest=False).indices
    remasked = tokens.clone()
    remasked.scatter_(1, chosen, mask_token_id)
    return remasked
    # END SOLUTION

if MAIN:
    tests.test_confidence_remask_entropy_and_uniform_control(confidence_remask, token_entropy, uniform_remask)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - make an oracle sampler work first

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Before training, use an oracle denoiser with a known target. Start with a batch of MASKs and call
`model_fn(tokens, step)` for steps `num_steps - 1` down to `0`. At each positive step use the mask fraction
at index `step - 1`. At step 0 keep the predictions without remasking. Use greedy predictions at temperature
zero and sample with the supplied generator otherwise. At positive steps `confidence_remask` recomputes the
highest-probability token from the logits, even if you sampled another token. Uniform remasking keeps the
sampled proposals it leaves visible.

Return the final tokens and one `DenoisingStepStats` per call, in call order. Record the step, the mask fraction
after remasking, mean entropy of the unscaled logits and the fraction currently visible (`committed_fraction`).

<details><summary>Help - reveal a hint</summary>

Iterate through the schedule in reverse. At each non-final step, predict all tokens and remask according to the next lower noise fraction.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_oracle_diffusion_sampler_recovers_target` passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def diffusion_sampler(
    model_fn,
    *,
    shape: tuple[int, int],
    schedule: DiscreteDiffusionSchedule,
    temperature: float = 0.0,
    remask: str = "confidence",
    generator: t.Generator | None = None,
    device: t.device | None = None,
) -> tuple[t.Tensor, list[DenoisingStepStats]]:
    if device is None:
        device = schedule.mask_probs.device
    tokens = t.full(shape, schedule.mask_token_id, dtype=t.long, device=device)
    stats = []
    for step in reversed(range(schedule.num_steps)):
        logits = model_fn(tokens, step)
        if temperature == 0.0:
            predictions = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits.float() / temperature, dim=-1)
            samples = t.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=generator)
            predictions = samples.reshape(tokens.shape)
        if step == 0:
            tokens = predictions.to(dtype=tokens.dtype)
        else:
            next_fraction = float(schedule.mask_probs[step - 1].item())
            if remask == "confidence":
                tokens = confidence_remask(
                    logits,
                    predictions,
                    mask_token_id=schedule.mask_token_id,
                    next_mask_fraction=next_fraction,
                )
            elif remask == "uniform":
                tokens = uniform_remask(
                    predictions,
                    mask_token_id=schedule.mask_token_id,
                    next_mask_fraction=next_fraction,
                    generator=generator,
                )
            else:
                raise ValueError("remask must be 'confidence' or 'uniform'.")
        mask_fraction = tokens.eq(schedule.mask_token_id).float().mean().item()
        stats.append(DenoisingStepStats(
            step=step,
            mask_fraction=mask_fraction,
            mean_entropy=token_entropy(logits).mean().item(),
            committed_fraction=1.0 - mask_fraction,
        ))
    return tokens, stats
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def diffusion_sampler(
    model_fn,
    *,
    shape: tuple[int, int],
    schedule: DiscreteDiffusionSchedule,
    temperature: float = 0.0,
    remask: str = "confidence",
    generator: t.Generator | None = None,
    device: t.device | None = None,
) -> tuple[t.Tensor, list[DenoisingStepStats]]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if device is None:
        device = schedule.mask_probs.device
    tokens = t.full(shape, schedule.mask_token_id, dtype=t.long, device=device)
    stats = []
    for step in reversed(range(schedule.num_steps)):
        logits = model_fn(tokens, step)
        if temperature == 0.0:
            predictions = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits.float() / temperature, dim=-1)
            samples = t.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=generator)
            predictions = samples.reshape(tokens.shape)
        if step == 0:
            tokens = predictions.to(dtype=tokens.dtype)
        else:
            next_fraction = float(schedule.mask_probs[step - 1].item())
            if remask == "confidence":
                tokens = confidence_remask(
                    logits,
                    predictions,
                    mask_token_id=schedule.mask_token_id,
                    next_mask_fraction=next_fraction,
                )
            elif remask == "uniform":
                tokens = uniform_remask(
                    predictions,
                    mask_token_id=schedule.mask_token_id,
                    next_mask_fraction=next_fraction,
                    generator=generator,
                )
            else:
                raise ValueError("remask must be 'confidence' or 'uniform'.")
        mask_fraction = tokens.eq(schedule.mask_token_id).float().mean().item()
        stats.append(DenoisingStepStats(
            step=step,
            mask_fraction=mask_fraction,
            mean_entropy=token_entropy(logits).mean().item(),
            committed_fraction=1.0 - mask_fraction,
        ))
    return tokens, stats
    # END SOLUTION

if MAIN:
    tests.test_oracle_diffusion_sampler_recovers_target(diffusion_sampler, linear_mask_schedule)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - measure stable commitment

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

The first visible guess can later change. Given states `(steps, batch, seq)`, return one zero-based row index
per token, with `-1` if no such row exists. `commitment_times` asks when the token first becomes visible.
`stable_commitment_times` asks when it first matches the target and stays visible and correct through the end.
Also implement edit distance with unit insert, delete and substitute costs. For the activation list, check the
number of steps and that every tensor starts with dimensions `(batch, seq_len)`.

<details><summary>Help - reveal a hint</summary>

Compute correctness at every row, reverse the time axis, take a cumulative AND, then reverse again.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_commitment_edit_distance_and_activation_trajectory` passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def commitment_times(tokens_over_steps: t.Tensor, mask_token_id: int) -> t.Tensor:
    if tokens_over_steps.ndim != 3:
        raise ValueError("tokens_over_steps must have shape (steps, batch, seq).")
    unmasked = tokens_over_steps.ne(mask_token_id)
    any_unmasked = unmasked.any(dim=0)
    first = unmasked.float().argmax(dim=0).long()
    return t.where(any_unmasked, first, t.full_like(first, -1))


def stable_commitment_times(
    tokens_over_steps: t.Tensor,
    target_tokens: t.Tensor,
    mask_token_id: int,
) -> t.Tensor:
    if tokens_over_steps.ndim != 3:
        raise ValueError("tokens_over_steps must have shape (steps, batch, seq).")
    if target_tokens.shape != tokens_over_steps.shape[1:]:
        raise ValueError("target_tokens must have shape (batch, seq).")
    correct_and_visible = tokens_over_steps.eq(target_tokens.unsqueeze(0)) & tokens_over_steps.ne(mask_token_id)
    stable = correct_and_visible.flip(0).cumprod(dim=0).bool().flip(0)
    ever_stable = stable.any(dim=0)
    first_stable = stable.float().argmax(dim=0).long()
    return t.where(ever_stable, first_stable, t.full_like(first_stable, -1))


def edit_distance(a: list[int], b: list[int]) -> int:
    prev = list(range(len(b) + 1))
    for i, token_a in enumerate(a, start=1):
        cur = [i]
        for j, token_b in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + int(token_a != token_b)))
        prev = cur
    return prev[-1]


def validate_activation_trajectory(
    activations: list[t.Tensor], *, expected_steps: int, batch: int, seq_len: int
) -> bool:
    if len(activations) != expected_steps:
        return False
    return all(act.shape[0] == batch and act.shape[1] == seq_len for act in activations)
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def commitment_times(tokens_over_steps: t.Tensor, mask_token_id: int) -> t.Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if tokens_over_steps.ndim != 3:
        raise ValueError("tokens_over_steps must have shape (steps, batch, seq).")
    unmasked = tokens_over_steps.ne(mask_token_id)
    any_unmasked = unmasked.any(dim=0)
    first = unmasked.float().argmax(dim=0).long()
    return t.where(any_unmasked, first, t.full_like(first, -1))
    # END SOLUTION

def stable_commitment_times(
    tokens_over_steps: t.Tensor,
    target_tokens: t.Tensor,
    mask_token_id: int,
) -> t.Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if tokens_over_steps.ndim != 3:
        raise ValueError("tokens_over_steps must have shape (steps, batch, seq).")
    if target_tokens.shape != tokens_over_steps.shape[1:]:
        raise ValueError("target_tokens must have shape (batch, seq).")
    correct_and_visible = tokens_over_steps.eq(target_tokens.unsqueeze(0)) & tokens_over_steps.ne(mask_token_id)
    stable = correct_and_visible.flip(0).cumprod(dim=0).bool().flip(0)
    ever_stable = stable.any(dim=0)
    first_stable = stable.float().argmax(dim=0).long()
    return t.where(ever_stable, first_stable, t.full_like(first_stable, -1))
    # END SOLUTION

def edit_distance(a: list[int], b: list[int]) -> int:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    prev = list(range(len(b) + 1))
    for i, token_a in enumerate(a, start=1):
        cur = [i]
        for j, token_b in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + int(token_a != token_b)))
        prev = cur
    return prev[-1]
    # END SOLUTION

def validate_activation_trajectory(
    activations: list[t.Tensor], *, expected_steps: int, batch: int, seq_len: int
) -> bool:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if len(activations) != expected_steps:
        return False
    return all(act.shape[0] == batch and act.shape[1] == seq_len for act in activations)
    # END SOLUTION

if MAIN:
    tests.test_commitment_edit_distance_and_activation_trajectory(commitment_times, stable_commitment_times, edit_distance, validate_activation_trajectory)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - construct exact ground truth and protect the condition

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Enumerate all 100 digit pairs in order from `(0, 0)` to `(9, 9)`. Draw a timestep uniformly from 1 through
`num_steps - 1` for each row and apply forward noising. Always keep the prefix visible. If a row has no masked
suffix token, choose one suffix slot uniformly to mask. Return the noisy tokens, the boolean suffix mask with
false entries at the prefix, and the timestep vector.

<details><summary>Help - reveal a hint</summary>

Generate `[a, b, a, a, b, b]` for every `a, b` in `range(10)`. Restore the first two tokens after general noising and clear their loss mask.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_copy_pair_dataset_and_conditional_suffix_noising` passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def copy_pair_dataset(device: t.device) -> t.Tensor:
    rows = []
    for first in range(10):
        for second in range(10):
            rows.append([first, second, first, first, second, second])
    return t.tensor(rows, dtype=t.long, device=device)


def conditional_suffix_noising(
    clean_tokens: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    timesteps = t.randint(1, schedule.num_steps, (clean_tokens.shape[0],), device=clean_tokens.device)
    noising = apply_forward_noising(clean_tokens, timesteps, schedule)
    noisy = noising.noisy_tokens.clone()
    mask = noising.mask.clone()
    noisy[:, :2] = clean_tokens[:, :2]
    mask[:, :2] = False
    no_suffix_mask = mask[:, 2:].sum(dim=1).eq(0)
    if no_suffix_mask.any():
        row_ids = no_suffix_mask.nonzero().flatten()
        suffix_cols = t.randint(2, clean_tokens.shape[1], (row_ids.numel(),), device=clean_tokens.device)
        noisy[row_ids, suffix_cols] = schedule.mask_token_id
        mask[row_ids, suffix_cols] = True
    return noisy, mask, timesteps
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def copy_pair_dataset(device: t.device) -> t.Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows = []
    for first in range(10):
        for second in range(10):
            rows.append([first, second, first, first, second, second])
    return t.tensor(rows, dtype=t.long, device=device)
    # END SOLUTION

def conditional_suffix_noising(
    clean_tokens: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    timesteps = t.randint(1, schedule.num_steps, (clean_tokens.shape[0],), device=clean_tokens.device)
    noising = apply_forward_noising(clean_tokens, timesteps, schedule)
    noisy = noising.noisy_tokens.clone()
    mask = noising.mask.clone()
    noisy[:, :2] = clean_tokens[:, :2]
    mask[:, :2] = False
    no_suffix_mask = mask[:, 2:].sum(dim=1).eq(0)
    if no_suffix_mask.any():
        row_ids = no_suffix_mask.nonzero().flatten()
        suffix_cols = t.randint(2, clean_tokens.shape[1], (row_ids.numel(),), device=clean_tokens.device)
        noisy[row_ids, suffix_cols] = schedule.mask_token_id
        mask[row_ids, suffix_cols] = True
    return noisy, mask, timesteps
    # END SOLUTION

if MAIN:
    tests.test_copy_pair_dataset_and_conditional_suffix_noising(copy_pair_dataset, conditional_suffix_noising, linear_mask_schedule)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build the bidirectional denoiser

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Map token IDs `(batch, seq_len)` and timesteps `(batch,)` to logits `(batch, seq_len, vocab_size)`. Keep
`self.seq_len` and name the three learned embeddings `token_embed`, `position_embed` and `time_embed`. The patching
exercise needs to call these modules separately.

Add the embeddings and send the full sequence through `transformer`, a two-layer `nn.TransformerEncoder` with
four heads, feedforward width `2 * d_model`, GELU, `batch_first=True` and the remaining PyTorch defaults.
Use a linear `unembed` at every position.

<details><summary>Help - reveal a hint</summary>

There is no causal mask. Information hiding comes from `MASK` tokens, while bidirectional attention lets visible context inform every missing position.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_tiny_conditional_diffusion_lm_forward_shape` passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
class TinyConditionalDiffusionLM(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 11,
        seq_len: int = 6,
        num_steps: int = 6,
        d_model: int = 96,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.position_embed = nn.Embedding(seq_len, d_model)
        self.time_embed = nn.Embedding(num_steps, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=2 * d_model,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.unembed = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: t.Tensor, timesteps: t.Tensor) -> t.Tensor:
        positions = t.arange(self.seq_len, device=input_ids.device)
        hidden = (
            self.token_embed(input_ids)
            + self.position_embed(positions)[None, :, :]
            + self.time_embed(timesteps)[:, None, :]
        )
        return self.unembed(self.transformer(hidden))
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class TinyConditionalDiffusionLM(nn.Module):
    # EXERCISE
    # def __init__(
    #     self, *, vocab_size: int = 11, seq_len: int = 6, num_steps: int = 6, d_model: int = 96
    # ) -> None:
    #     super().__init__()
    #     raise NotImplementedError()

    # def forward(self, input_ids: t.Tensor, timesteps: t.Tensor) -> t.Tensor:
    #     raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def __init__(
        self,
        *,
        vocab_size: int = 11,
        seq_len: int = 6,
        num_steps: int = 6,
        d_model: int = 96,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.position_embed = nn.Embedding(seq_len, d_model)
        self.time_embed = nn.Embedding(num_steps, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=2 * d_model,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.unembed = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: t.Tensor, timesteps: t.Tensor) -> t.Tensor:
        positions = t.arange(self.seq_len, device=input_ids.device)
        hidden = (
            self.token_embed(input_ids)
            + self.position_embed(positions)[None, :, :]
            + self.time_embed(timesteps)[:, None, :]
        )
        return self.unembed(self.transformer(hidden))
    # END SOLUTION

if MAIN:
    tests.test_tiny_conditional_diffusion_lm_forward_shape(TinyConditionalDiffusionLM)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - train the denoiser

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Set the training seed, put the model in training mode and use full-batch AdamW with weight decay `1e-4`,
suffix-only noising and masked loss. Return a dictionary of parallel lists `steps` and `losses`. Record the
loss used for update 1, every multiple of `record_every` and the last update, counting each once. Leave the
model in evaluation mode for sampling.

<details><summary>Help - reveal a hint</summary>

Use a fresh corruption each step, clear gradients before backward, and record detached scalar losses. The 32-example
test batch should fall below 0.10 loss in 120 steps.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_tiny_training_loop_learns_copy_pair_batch` passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def train_tiny_diffusion_model(
    model: TinyConditionalDiffusionLM,
    train_tokens: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
    *,
    steps: int = 1200,
    learning_rate: float = 2e-3,
    seed: int = 5505,
    record_every: int = 25,
) -> dict[str, list[float] | list[int]]:
    t.manual_seed(seed)
    t.cuda.manual_seed_all(seed)
    model.train()
    optimizer = t.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    recorded_steps, losses = [], []
    for step in range(steps):
        noisy, mask, timesteps = conditional_suffix_noising(train_tokens, schedule)
        loss = masked_denoising_loss(model(noisy, timesteps), train_tokens, mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % record_every == 0 or step + 1 == steps:
            recorded_steps.append(step + 1)
            losses.append(float(loss.detach().item()))
    model.eval()
    return {"steps": recorded_steps, "losses": losses}
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_tiny_diffusion_model(
    model: TinyConditionalDiffusionLM,
    train_tokens: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
    *,
    steps: int = 1200,
    learning_rate: float = 2e-3,
    seed: int = 5505,
    record_every: int = 25,
) -> dict[str, list[float] | list[int]]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    t.manual_seed(seed)
    t.cuda.manual_seed_all(seed)
    model.train()
    optimizer = t.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    recorded_steps, losses = [], []
    for step in range(steps):
        noisy, mask, timesteps = conditional_suffix_noising(train_tokens, schedule)
        loss = masked_denoising_loss(model(noisy, timesteps), train_tokens, mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % record_every == 0 or step + 1 == steps:
            recorded_steps.append(step + 1)
            losses.append(float(loss.detach().item()))
    model.eval()
    return {"steps": recorded_steps, "losses": losses}
    # END SOLUTION

if MAIN:
    tests.test_tiny_training_loop_learns_copy_pair_batch(train_tiny_diffusion_model, TinyConditionalDiffusionLM, copy_pair_dataset, linear_mask_schedule)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - save the conditional denoising trajectory

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Keep only the two-token prefix from the supplied rows and start with four MASKs. Predict every suffix
position greedily on every call, even if it's already visible. Use the same reverse indices and rounded mask
counts as in the oracle sampler, now with length four. Pass the supplied generator to the uniform control.

Return the final rows `(batch, 6)`, a stack of complete rows `(steps, batch, 6)` **after** each update, a list
of mean suffix entropies and a list of detached Transformer outputs `(batch, 6, d_model)` before unembedding.
Keep all three histories in call order. Row 0 is the result of the highest reverse step.

<details><summary>Help - reveal a hint</summary>

Build logits explicitly from the model components so you can retain the Transformer output at every reverse step. Replace only the suffix after remasking.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_conditional_diffusion_sample_preserves_prefix_and_records_steps` passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def conditional_diffusion_sample(
    model: TinyConditionalDiffusionLM,
    prefixes_and_targets: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
    *,
    remask: str = "confidence",
    generator: t.Generator | None = None,
) -> tuple[t.Tensor, t.Tensor, list[float], list[t.Tensor]]:
    current = t.full_like(prefixes_and_targets, schedule.mask_token_id)
    current[:, :2] = prefixes_and_targets[:, :2]
    trajectory, entropy_by_step, activations = [], [], []
    for step in reversed(range(schedule.num_steps)):
        timesteps = t.full((current.shape[0],), step, device=current.device, dtype=t.long)
        hidden = (
            model.token_embed(current)
            + model.position_embed(t.arange(model.seq_len, device=current.device))[None, :, :]
            + model.time_embed(timesteps)[:, None, :]
        )
        denoised_hidden = model.transformer(hidden)
        logits = model.unembed(denoised_hidden)
        activations.append(denoised_hidden.detach())
        entropy_by_step.append(token_entropy(logits[:, 2:]).mean().item())
        predictions = logits.argmax(dim=-1)
        predictions[:, :2] = prefixes_and_targets[:, :2]
        if step == 0:
            current = predictions
        else:
            next_fraction = float(schedule.mask_probs[step - 1].item())
            if remask == "confidence":
                suffix = confidence_remask(
                    logits[:, 2:], predictions[:, 2:],
                    mask_token_id=schedule.mask_token_id,
                    next_mask_fraction=next_fraction,
                )
            elif remask == "uniform":
                suffix = uniform_remask(
                    predictions[:, 2:],
                    mask_token_id=schedule.mask_token_id,
                    next_mask_fraction=next_fraction,
                    generator=generator,
                )
            else:
                raise ValueError("remask must be 'confidence' or 'uniform'.")
            current = t.cat([prefixes_and_targets[:, :2], suffix], dim=1)
        trajectory.append(current.clone())
    return current, t.stack(trajectory), entropy_by_step, activations
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def conditional_diffusion_sample(
    model: TinyConditionalDiffusionLM,
    prefixes_and_targets: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
    *,
    remask: str = "confidence",
    generator: t.Generator | None = None,
) -> tuple[t.Tensor, t.Tensor, list[float], list[t.Tensor]]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    current = t.full_like(prefixes_and_targets, schedule.mask_token_id)
    current[:, :2] = prefixes_and_targets[:, :2]
    trajectory, entropy_by_step, activations = [], [], []
    for step in reversed(range(schedule.num_steps)):
        timesteps = t.full((current.shape[0],), step, device=current.device, dtype=t.long)
        hidden = (
            model.token_embed(current)
            + model.position_embed(t.arange(model.seq_len, device=current.device))[None, :, :]
            + model.time_embed(timesteps)[:, None, :]
        )
        denoised_hidden = model.transformer(hidden)
        logits = model.unembed(denoised_hidden)
        activations.append(denoised_hidden.detach())
        entropy_by_step.append(token_entropy(logits[:, 2:]).mean().item())
        predictions = logits.argmax(dim=-1)
        predictions[:, :2] = prefixes_and_targets[:, :2]
        if step == 0:
            current = predictions
        else:
            next_fraction = float(schedule.mask_probs[step - 1].item())
            if remask == "confidence":
                suffix = confidence_remask(
                    logits[:, 2:], predictions[:, 2:],
                    mask_token_id=schedule.mask_token_id,
                    next_mask_fraction=next_fraction,
                )
            elif remask == "uniform":
                suffix = uniform_remask(
                    predictions[:, 2:],
                    mask_token_id=schedule.mask_token_id,
                    next_mask_fraction=next_fraction,
                    generator=generator,
                )
            else:
                raise ValueError("remask must be 'confidence' or 'uniform'.")
            current = t.cat([prefixes_and_targets[:, :2], suffix], dim=1)
        trajectory.append(current.clone())
    return current, t.stack(trajectory), entropy_by_step, activations
    # END SOLUTION

if MAIN:
    tests.test_conditional_diffusion_sample_preserves_prefix_and_records_steps(conditional_diffusion_sample, TinyConditionalDiffusionLM, copy_pair_dataset, linear_mask_schedule)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature result: learned structure versus shuffled supervision

Train on 80 prefixes and test on the remaining 20. Both models have the same architecture, optimizer and
training budget, with separate seeds. The control gets a fixed permutation of the 80 training suffixes.

First hide the entire suffix and score the model's four guesses in one pass. Then run all six reverse steps.
The suffix score counts individual digits out of 80, while exact match requires all four digits on a row.

**Make a prediction first:** if the shuffled model's training loss falls, how many of the 20 unseen prefixes
will it complete exactly?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def evaluate_model(model, heldout_tokens, schedule):
    fully_masked = heldout_tokens.clone()
    fully_masked[:, 2:] = schedule.mask_token_id
    timesteps = t.full((heldout_tokens.shape[0],), schedule.num_steps - 1, device=device, dtype=t.long)
    suffix_mask = t.zeros_like(heldout_tokens, dtype=t.bool)
    suffix_mask[:, 2:] = True
    with t.inference_mode():
        logits = model(fully_masked, timesteps)
        heldout_loss = masked_denoising_loss(logits, heldout_tokens, suffix_mask).item()
        heldout_accuracy = logits.argmax(-1)[suffix_mask].eq(heldout_tokens[suffix_mask]).float().mean().item()
        sampled, trajectory, entropy, activations = conditional_diffusion_sample(model, heldout_tokens, schedule)
    return {
        "heldout_loss": heldout_loss,
        "heldout_accuracy": heldout_accuracy,
        "suffix_accuracy": sampled[:, 2:].eq(heldout_tokens[:, 2:]).float().mean().item(),
        "exact_match": sampled.eq(heldout_tokens).all(1).float().mean().item(),
        "sampled": sampled,
        "trajectory": trajectory,
        "entropy": entropy,
        "suffix_accuracy_by_step": trajectory[:, :, 2:].eq(heldout_tokens[None, :, 2:]).float().mean((1, 2)).tolist(),
        "mask_fraction_by_step": trajectory[:, :, 2:].eq(schedule.mask_token_id).float().mean((1, 2)).tolist(),
        "stable_commitment": stable_commitment_times(trajectory, heldout_tokens, schedule.mask_token_id),
        "activation_shape_ok": validate_activation_trajectory(
            activations, expected_steps=schedule.num_steps, batch=heldout_tokens.shape[0], seq_len=6
        ),
    }

if MAIN:
    if RUN_COPY_WARMUP:
        # Exact split, full-batch training, and fixed seeds make this result reproducible.
        if device.type == "cuda":
            t.cuda.reset_peak_memory_stats()
        t.manual_seed(5505)
        t.cuda.manual_seed_all(5505)
        all_tokens = copy_pair_dataset(device)
        split = t.randperm(len(all_tokens), device=device)
        train_tokens, heldout_tokens = all_tokens[split[:80]], all_tokens[split[80:]]
        schedule = linear_mask_schedule(6, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)

        main_model = TinyConditionalDiffusionLM().to(device)
        main_curve = train_tiny_diffusion_model(main_model, train_tokens, schedule, seed=5505)

        # Matched negative control: same architecture and optimizer, but suffix labels are permuted.
        t.manual_seed(5506)
        shuffled_train = train_tokens.clone()
        shuffled_train[:, 2:] = train_tokens[t.randperm(len(train_tokens), device=device), 2:]
        shuffled_model = TinyConditionalDiffusionLM().to(device)
        shuffled_curve = train_tiny_diffusion_model(shuffled_model, shuffled_train, schedule, seed=5506)

        main_result = evaluate_model(main_model, heldout_tokens, schedule)
        shuffled_result = evaluate_model(shuffled_model, heldout_tokens, schedule)
        if device.type == "cuda":
            t.cuda.synchronize()
        peak_vram_gb = t.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0

        assert main_result["exact_match"] >= 0.95
        assert shuffled_result["suffix_accuracy"] <= 0.25
        assert main_result["activation_shape_ok"] and shuffled_result["activation_shape_ok"]
        assert peak_vram_gb <= 24.0

        metrics = pd.DataFrame({
            "metric": ["held-out masked accuracy", "sampler suffix accuracy", "sampler exact match"],
            "trained grammar": [main_result["heldout_accuracy"], main_result["suffix_accuracy"], main_result["exact_match"]],
            "shuffled-label training": [shuffled_result["heldout_accuracy"], shuffled_result["suffix_accuracy"], shuffled_result["exact_match"]],
        })
        display(metrics.style.format({"trained grammar": "{:.3f}", "shuffled-label training": "{:.3f}"}))
        print(f"peak VRAM: {peak_vram_gb:.3f} GB")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_COPY_WARMUP:
        timesteps = list(reversed(range(schedule.num_steps)))
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

        axes[0, 0].plot(main_curve["steps"], main_curve["losses"], color="#2a6f97", lw=2.5, label="grammar")
        axes[0, 0].plot(shuffled_curve["steps"], shuffled_curve["losses"], color="#c44e52", lw=2.5, label="shuffled labels")
        axes[0, 0].set_yscale("log")
        axes[0, 0].set(title="Training objective", xlabel="optimizer step", ylabel="masked-token loss")
        axes[0, 0].legend(frameon=False)

        x = np.arange(len(metrics))
        axes[0, 1].bar(x - 0.18, metrics["trained grammar"], 0.36, color="#55a868", label="grammar")
        axes[0, 1].bar(x + 0.18, metrics["shuffled-label training"], 0.36, color="#c44e52", label="shuffled labels")
        axes[0, 1].set_ylim(0, 1.05)
        axes[0, 1].set_xticks(x, ["masked", "suffix", "exact"])
        axes[0, 1].set(title="Held-out behavior", ylabel="accuracy")
        axes[0, 1].legend(frameon=False)

        axes[1, 0].plot(timesteps, main_result["entropy"], marker="o", color="#8172b2", label="grammar")
        axes[1, 0].plot(timesteps, shuffled_result["entropy"], marker="o", color="#dd8452", label="shuffled labels")
        axes[1, 0].invert_xaxis()
        axes[1, 0].set(title="Uncertainty during denoising", xlabel="diffusion timestep", ylabel="mean suffix entropy")
        axes[1, 0].legend(frameon=False)

        positions = np.arange(6)
        commitment = main_result["stable_commitment"].float().mean(0).cpu()
        axes[1, 1].bar(positions, commitment, color=["#4c72b0", "#4c72b0", "#55a868", "#55a868", "#dd8452", "#dd8452"])
        axes[1, 1].set_xticks(positions)
        axes[1, 1].set(title="When tokens become stably correct", xlabel="token position", ylabel="trajectory row")
        fig.savefig(assets_dir / "diffusion_copy_controls.png", dpi=150)
        plt.show()


        def trajectory_panel(ax, trajectory, target, title):
            target = target.cpu()
            trajectory = trajectory.cpu()
            state = t.where(
                trajectory.eq(schedule.mask_token_id),
                0,
                t.where(trajectory.eq(target[None, :]), 2, 1),
            )
            ax.imshow(state, cmap=ListedColormap(["#d9d9d9", "#c44e52", "#55a868"]), vmin=0, vmax=2, aspect="auto")
            for row in range(trajectory.shape[0]):
                for col in range(trajectory.shape[1]):
                    token = "MASK" if trajectory[row, col] == schedule.mask_token_id else str(int(trajectory[row, col]))
                    ax.text(col, row, token, ha="center", va="center", fontsize=9)
            ax.set_xticks(range(6), ["a", "b", "a", "a", "b", "b"])
            ax.set_yticks(range(6), [f"t={x}" for x in timesteps])
            ax.set_title(title)

        example = 0
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
        trajectory_panel(axes[0], main_result["trajectory"][:, example], heldout_tokens[example], "Learned grammar")
        trajectory_panel(axes[1], shuffled_result["trajectory"][:, example], heldout_tokens[example], "Shuffled-label control")
        fig.savefig(assets_dir / "diffusion_copy_trajectory.png", dpi=150)
        plt.show()

        rows = []
        for row, timestep in enumerate(timesteps):
            rows.append({
                "timestep": timestep,
                "grammar trajectory": ["MASK" if x == 10 else int(x) for x in main_result["trajectory"][row, example].tolist()],
                "shuffled trajectory": ["MASK" if x == 10 else int(x) for x in shuffled_result["trajectory"][row, example].tolist()],
            })
        display(pd.DataFrame(rows))
        print("target:", heldout_tokens[example].tolist())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Look at the first heatmap row for the trained model. Gray means MASK, green means correct and red means
wrong. Follow the first visible suffix digit down the next two rows. Does it stay visible?
Our CUDA run starts with the prefix `[5, 4]`. A CPU run can draw a different split even with the same seed.

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">   timestep           grammar trajectory          shuffled trajectory
0         5  [5, 4, MASK, 5, MASK, MASK]  [5, 4, MASK, 4, MASK, MASK]
1         4  [5, 4, MASK, MASK, MASK, 4]  [5, 4, 4, MASK, MASK, MASK]
2         3     [5, 4, 5, 5, MASK, MASK]     [5, 4, MASK, MASK, 4, 4]
3         2     [5, 4, MASK, MASK, 4, 4]     [5, 4, MASK, 4, 4, MASK]
4         1        [5, 4, 5, 5, MASK, 4]        [5, 4, 4, 4, 4, MASK]
5         0           [5, 4, 5, 5, 4, 4]           [5, 4, 9, 9, 4, 5]
target: [5, 4, 5, 5, 4, 4]</pre>

| Metric | Trained grammar | Shuffled-label training |
| --- | ---: | ---: |
| Held-out masked accuracy | 1.000 | 0.062 |
| Sampler suffix accuracy | 1.000 | 0.138 |
| Sampler exact match | 1.000 | 0.000 |

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">peak VRAM: 0.040 GB</pre>

This memory reading covers the copy experiment. You'll find both plots under this experiment in the solutions
notebook. On your own run, `assets_dir` holds `diffusion_copy_controls.png` and `diffusion_copy_trajectory.png`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What do the two training curves tell you about performance on unseen prefixes?

<details><summary>Answer</summary>

At step 5 the trained model shows a `5` at position 3. It masks that position again at step 4, shows `5` at
step 3, then masks it once more. It stays correct from step 1 onwards. That's trajectory row 4, counting from
zero. The bottom-right panel averages these row numbers over the 20 examples.

The shuffled model ends with `[5, 4, 9, 9, 4, 5]`. It gets one suffix digit right. The falling red training
curve is consistent with memorizing individual examples. Shuffling breaks the rule that would tell it which
suffix belongs to a new prefix. Across the 20 held-out prefixes it gets none exactly right, while the model
trained on the copy rule gets all 20.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## When is a token decided?

The trajectory above shows *when* each token becomes visible. It doesn't show when the model *decides* it. A token
could be settled at the step it is revealed, or the model could keep re-deriving it from the prefix until the very
last step, and the picture would look the same.

Try **activation patching across steps**. Run A and run B start with different values for both prefix
digits. First check that their unpatched final answers differ at the position you want to test. Otherwise A
already agrees with B there and you can't tell whether the patch changed the answer.

Now rerun A. At one reverse step replace the Transformer's output at one position, just before unembedding,
with B's output at the same position and step. Does A's final token switch to B's?

At the last step, $t=0$, the patched logits directly determine the output. How much earlier can a single
patch change the final answer? We'll call the earliest such step in sampling order the **decision step** for
this experiment. It measures the effect of this intervention. A later correction could erase an earlier edit,
even if the model used the edited token along the way.

Check the dashed curves in the plot and the visibility column in the table.

- **another position**: patch a position that copies the *other* prefix digit, and read this one. If the model kept positions separate, this should do nothing.
- **already visible**: patch at steps after run A had already revealed the token. A sampler that never revisits a
  revealed token would ignore this patch. Ours predicts every position again. The visibility column covers steps
  4 through 1, omitting the all-MASK start and the last call where we directly set the output.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `patch_across_steps`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Write `patch_across_steps(model, run_a, run_b, schedule, position=..., step=...)`. Sample run B with
`conditional_diffusion_sample` and keep its per-step hidden states (the fourth return value). Then sample run A again
with a forward hook on `model.transformer` that replaces the output at `position` with run B's, but only on the
transformer call for reverse step `step`. Return one boolean per example: does A's final token at `read_position` (by
default, `position`) equal B's final token there?

Use the same generator seed for every sampling call, so uniform remasking picks the same slots in both runs. Remove
the hook afterwards, even if sampling raises.

The test uses a hand-built copier with no learned weights, whose reveal order we know: patching sets the final token
exactly from the step at which a position is revealed.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def patch_across_steps(
    model,
    run_a,
    run_b,
    schedule,
    *,
    position: int,
    step: int,
    read_position: int | None = None,
    remask: str = "confidence",
    seed: int = 0,
):
    """Copy run B's denoised hidden state at one position and one reverse step into run A.

    Returns one boolean per example: does run A's final token at `read_position` (by default the patched
    position) now equal run B's?
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    read_position = position if read_position is None else read_position
    def sample(tokens):
        generator = t.Generator(device=tokens.device).manual_seed(seed)
        return conditional_diffusion_sample(model, tokens, schedule, remask=remask, generator=generator)

    with t.inference_mode():
        final_b, _, _, hidden_b = sample(run_b)
    call_to_patch = schedule.num_steps - 1 - step  # the sampler runs reverse steps num_steps-1, ..., 0
    calls = 0

    def overwrite_one_position(module, inputs, output):
        nonlocal calls
        if calls == call_to_patch:
            output = output.clone()
            output[:, position] = hidden_b[call_to_patch][:, position]
        calls += 1
        return output

    handle = model.transformer.register_forward_hook(overwrite_one_position)
    try:
        with t.inference_mode():
            final_patched, *_ = sample(run_a)
    finally:
        handle.remove()
    return final_patched[:, read_position].eq(final_b[:, read_position])
    # END SOLUTION


if MAIN:
    tests.test_patch_across_steps(patch_across_steps)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The sampler calls `model.transformer` once per reverse step, from `num_steps - 1` down to 0, so reverse step `step` is
call number `num_steps - 1 - step`. Count calls in the hook with a `nonlocal` counter, and return a modified *clone*
of the output from the hook to replace it.
</details>

<details><summary>Help - why the transformer's output and not its input?</summary>

Patching the output changes only this position's logits at this step, so any effect on the final token has to travel
through the sampler. For example, a patched guess might stay visible, or its confidence might change which
other position gets remasked. Patching the input would let attention spread B's digit to other positions in the
same call.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** look at the first row of your trained model's trajectory. Pick a suffix digit already
visible there. If you patch its state on the next call (reverse step 4), will its final value follow B?

We'll compare your trained model with the hand-built copier, which copies back every visible digit. The two
models can produce the same answer using different information. We'll check that each unpatched pair differs
at every suffix position before counting a match to B as a change.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def patching_study(model, run_a, run_b, schedule, *, remask="confidence", seed=0):
    # For every suffix position and reverse step: does one patch set the final token? Plus run A's reveal steps.
    reverse_steps = list(reversed(range(schedule.num_steps)))

    @t.inference_mode()
    def baseline(rows):
        generator = t.Generator(device=rows.device).manual_seed(seed)
        final, trace, *_ = conditional_diffusion_sample(model, rows, schedule, remask=remask, generator=generator)
        return final[:, 2:], trace

    suffix_a, trajectory = baseline(run_a)
    suffix_b, _ = baseline(run_b)
    same = suffix_a.eq(suffix_b)
    if same.any():
        raise ValueError(
            f"Unpatched A and B already agree at {same.sum().item()} of {same.numel()} suffix entries. "
            "Choose partner prefixes with different unpatched predictions before measuring flips."
        )

    flips, control_flips = {}, {}
    for position in range(2, 6):
        other_digit = [4, 5] if position < 4 else [2, 3]
        for step in reverse_steps:
            flips[position, step] = patch_across_steps(
                model, run_a, run_b, schedule, position=position, step=step, remask=remask, seed=seed
            ).cpu()
            control_flips[position, step] = patch_across_steps(
                model, run_a, run_b, schedule, position=other_digit[step % 2], step=step,
                read_position=position, remask=remask, seed=seed,
            ).cpu()
    visible = trajectory[:, :, 2:].ne(schedule.mask_token_id).cpu()  # (row, example, position)
    first_reveal = schedule.num_steps - 1 - visible.float().argmax(0)  # (example, position)
    # Was the token already visible in the input to reverse step s? (Row r of the trajectory is the state
    # after reverse step num_steps-1-r, which is the input to the next step.)
    visible_at_input = {s: visible[schedule.num_steps - 2 - s] for s in reverse_steps[1:]}
    # The decision step: the earliest reverse step at which one patch sets the final token.
    decision_step = t.stack([
        t.tensor(reverse_steps)[t.stack([flips[p, s] for s in reverse_steps]).float().argmax(0)]
        for p in range(2, 6)
    ], dim=1)  # (example, position)
    return {"steps": reverse_steps, "flips": flips, "control_flips": control_flips,
            "first_reveal": first_reveal, "visible_at_input": visible_at_input, "decision_step": decision_step}


def follows_rate(flips, position, steps):
    return [flips[position, step].float().mean().item() for step in steps]


if MAIN:
    if RUN_COPY_WARMUP:
        # Partner prefixes: both digits shifted by 5, so every answer position differs between the runs.
        run_b = ((heldout_tokens[:, :2] + 5) % 10)[:, [0, 1, 0, 0, 1, 1]]
        copier = utils.HandBuiltCopier(schedule.num_steps).to(device).eval()
        studies = {
            "your trained model": patching_study(main_model, heldout_tokens, run_b, schedule),
            "hand-built copier": patching_study(copier, heldout_tokens, run_b, schedule),
        }
        rows = []
        for name, study in studies.items():
            for position in range(2, 6):
                p = position - 2
                # Patches at steps 1 and later, where run A already showed this token in its input.
                after = t.cat([study["flips"][position, s][study["visible_at_input"][s][:, p]]
                               for s in study["steps"][1:-1]])
                rows.append({
                    "model": name, "position": position,
                    "mean first reveal": study["first_reveal"][:, p].float().mean().item(),
                    "mean decision step": study["decision_step"][:, p].float().mean().item(),
                    "follows B, patched while visible": after.float().mean().item() if len(after) else float("nan"),
                    "follows B, other digit patched": t.stack(
                        [study["control_flips"][position, s] for s in study["steps"]]).float().mean().item(),
                })
        patch_table = pd.DataFrame(rows)
        print(patch_table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, constrained_layout=True)
        colors = ["#4c72b0", "#55a868", "#dd8452", "#c44e52"]
        for ax, (name, study) in zip(axes, studies.items()):
            for position, color in zip(range(2, 6), colors):
                ax.plot(study["steps"], follows_rate(study["flips"], position, study["steps"]),
                        marker="o", color=color, label=f"position {position}")
                ax.plot(study["steps"], follows_rate(study["control_flips"], position, study["steps"]),
                        ls="--", color=color, alpha=0.6)
            ax.plot([], [], ls="--", color="gray", label="control: other digit patched")
            ax.invert_xaxis()
            ax.set(title=f"{name}: one patch sets the final token?", xlabel="reverse step patched (left = earliest)",
                   ylim=(-0.05, 1.05))
        axes[0].set_ylabel("fraction of held-out pairs following run B")
        axes[1].legend(frameon=False, fontsize=8)
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_decision_steps.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">             model  position  mean first reveal  mean decision step  follows B, patched while visible  follows B, other digit patched
your trained model         2               2.90                0.00                              0.00                            0.00
your trained model         3               3.30                0.00                              0.00                            0.00
your trained model         4               3.20                0.00                              0.00                            0.00
your trained model         5               4.00                0.00                              0.00                            0.00
 hand-built copier         2               5.00                5.00                              1.00                            0.00
 hand-built copier         3               3.00                3.00                              1.00                            0.00
 hand-built copier         4               1.00                1.00                               NaN                            0.00
 hand-built copier         5               0.00                0.00                               NaN                            0.00</pre>

</details>

How early could you change the trained model's final answer? Compare the solid curves with the dashed controls.

<details><summary>Answer</summary>

**In our trained model, only the last patch worked.** The first reveals averaged around reverse steps 3 to 4,
but the mean decision step was 0 at every position. Even when the input already showed a digit, patching it
before the last step never made the final token follow B.

**In the hand-built copier, a patch worked as soon as the digit appeared.** It copies back whatever stays
visible. Positions 2 through 5 first appeared at steps 5, 3, 1 and 0, and those were also their decision steps.
The two `NaN` entries mean there was no qualifying patch. For positions 4 and 5, none of the calls at steps
4 through 1 started with that digit visible.

Neither model switched to B when we patched a position that copies the other digit. In training, a visible suffix
digit always agrees with the prefix. The trained model could recover that digit from the prefix after a patch,
or use another copy of the digit. One failed patch can't distinguish those explanations.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try It Yourself

Change the prefix, remasking rule, or seed. Predict which suffix positions will stabilize first, then rerun the cell.
Uniform remasking has the same mask budget but ignores confidence; treat its result as a baseline and only call it a
failed control if the measured metrics actually deteriorate.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_COPY_WARMUP:
        # Try It Yourself: change these values, then rerun this cell.
        play_a, play_b = 8, 1
        play_remask = "confidence"  # compare with "uniform"
        play_seed = 17
        play_target = t.tensor([[play_a, play_b, play_a, play_a, play_b, play_b]], device=device)
        play_generator = t.Generator(device=device).manual_seed(play_seed)
        with t.inference_mode():
            play_output, play_trajectory, play_entropy, _ = conditional_diffusion_sample(
                main_model,
                play_target,
                schedule,
                remask=play_remask,
                generator=play_generator,
            )
        play_rows = []
        for row, timestep in enumerate(timesteps):
            play_rows.append({
                "timestep": timestep,
                "tokens": ["MASK" if x == 10 else int(x) for x in play_trajectory[row, 0].tolist()],
                "mean suffix entropy": play_entropy[row],
            })
        display(pd.DataFrame(play_rows).style.format({"mean suffix entropy": "{:.4f}"}))
        print("target:", play_target[0].tolist())
        print("output:", play_output[0].tolist())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">target: [8, 1, 8, 8, 1, 1]
output: [8, 1, 8, 8, 1, 1]</pre>

At the default settings the `8` at position 3 is already visible at step 5, disappears at step 4 and
becomes stably correct at step 1.

</details>

<details><summary>Bonus: anomaly hunting</summary>

- Search all 100 prefixes for the latest stable commitment time.
- Compare confidence and uniform remasking over ten seeds with the same mask budget.
- Compare prefix pairs where the two digits are equal with pairs where they differ. Does either group
  stabilize earlier on average?
- Find prefixes where a token becomes correct, is remasked, and later recommits.
- Replace stable commitment with first-visible time and quantify how often the simpler metric lies.

</details>

## Summary of 1️⃣

The training curves both fell, yet only one model copied new prefixes reliably. A digit could appear early
without an early patch setting its final value. With the hand-built copier the first reveal and the first
effective patch coincided. What would change if the sampler itself kept every revealed token fixed?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Finite text diffusion
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Part B — absorbing diffusion on real token strings

The copy model supplied a timestep embedding and used an iterative remasking
heuristic. Now derive a finite absorbing process. Each clean target token stays
unchanged or becomes MASK; a forward trajectory never returns from MASK.
At level $k$, its masking probability is $p_k=k/T$. The conditioning prefix is
never eligible for corruption.

Every sequence has 40 context slots and 24 target slots. The context contains
BOS, the question, padding and SEP. All 24 target slots are eligible and valid
attention keys, including EOS and any clean PAD fill. At generation time all
24 start as MASK. We never hand the model the answer length through an attention
mask. During training some clean fill tokens can be revealed by noising; that
is part of this declared conditional distribution.

Our second model is a time-independent denoiser: it observes the masked
configuration but receives no timestep embedding. The training bound below is
valid for this choice. You could test an explicit time embedding in a separate experiment.
The tokenizer and data I/O are supplied. You implement the model and method.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from tokenizers import Tokenizer

from part8_diffusion_language_models import text_data

from part8_diffusion_language_models import text_diffusion_tests as diffusion_checks

from part8_diffusion_language_models import text_model_tests as model_checks

from part8_diffusion_language_models import text_training_tests as training_checks

from part8_diffusion_language_models import text_evaluation_tests as evaluation_checks

from part8_diffusion_language_models.text_data import CONTEXT_SLOTS, TARGET_SLOTS, PAD_ID, MASK_ID, BOS_ID, SEP_ID, EOS_ID

from part8_diffusion_language_models.tensor_plumbing import tensor_digest, prepare_text_tensors

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - mask targets without revealing the answer length

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return `(corrupted, selected)` for integer tokens `(B,L)`, boolean eligibility
`(B,L)` and one probability `(B,)` per example. Draw independent Bernoulli masks
on the token device using the supplied generator. Validate shape, range and
clean-target assumptions. Neither context nor the caller's input may change.

<details><summary>Help — work through the shapes</summary>

Broadcast probabilities along positions. Intersect the random draw with
eligibility before calling `masked_fill`; counting PAD is not an eligibility rule.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Conditioning identity, empirical noising and seed checks passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def mask_targets(tokens: t.Tensor, eligible: t.Tensor, probability: t.Tensor,
                 mask_id: int, *, generator: t.Generator | None = None):
    """Corrupt eligible positions only, without using target length as a mask."""
    if tokens.ndim != 2 or eligible.shape != tokens.shape or eligible.dtype != t.bool:
        raise ValueError("tokens and boolean eligibility must have shape (batch, positions)")
    if probability.shape != (tokens.shape[0],) or not ((0 <= probability) & (probability <= 1)).all():
        raise ValueError("one probability in [0,1] per example is required")
    if tokens[eligible].eq(mask_id).any():
        raise ValueError("clean targets cannot contain MASK")
    selected = eligible & (t.rand(tokens.shape, device=tokens.device, generator=generator) < probability[:, None])
    return tokens.masked_fill(selected, mask_id), selected
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mask_targets(tokens: t.Tensor, eligible: t.Tensor, probability: t.Tensor,
                 mask_id: int, *, generator: t.Generator | None = None):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Corrupt eligible positions only, without using target length as a mask."""
    if tokens.ndim != 2 or eligible.shape != tokens.shape or eligible.dtype != t.bool:
        raise ValueError("tokens and boolean eligibility must have shape (batch, positions)")
    if probability.shape != (tokens.shape[0],) or not ((0 <= probability) & (probability <= 1)).all():
        raise ValueError("one probability in [0,1] per example is required")
    if tokens[eligible].eq(mask_id).any():
        raise ValueError("clean targets cannot contain MASK")
    selected = eligible & (t.rand(tokens.shape, device=tokens.device, generator=generator) < probability[:, None])
    return tokens.masked_fill(selected, mask_id), selected
    # END SOLUTION

if MAIN:
    diffusion_checks.test_target_masking(mask_targets)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - derive the finite variational objective

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25-35 minutes on this exercise.
> ```

For a masked token at step $k$, the exact posterior reveals its clean value
at step $k-1$ with probability $1/k$. Its conditional KL is therefore clean-token
cross entropy divided by $k$. Sampling $k$ uniformly multiplies this by $T$:

$$\widehat{\mathcal L}=\frac1B\sum_b\frac{1}{|E_b|}\sum_{i\in E_b}
\mathbf1[x_{k,i}=\mathrm{MASK}]\frac{T}{k_b}
[-\log f_\theta(x_k)_{i,x_{0,i}}].$$

At $k=1$ this is the reconstruction term; at $k=T$ the all-mask prior matches
exactly. Visible-token KL is zero because the reverse kernel copies them.
Exclude MASK from the clean vocabulary and normalize by **all eligible slots**,
even on a sampled row with no masked tokens. A zero-mask row contributes a
finite zero loss and zero gradient. This is a finite-step bound, not a claim
that its number is directly comparable with AR perplexity.

<details><summary>Help — work through the shapes</summary>

Set the MASK logit to negative infinity on a copy, then compute clean NLL.
Use `where(masked, nll, 0)` before weighting. Dividing by the random mask count
would change the estimator. The tiny exhaustive oracle enumerates the forward
chain and checks both the scalar bound and every logit derivative.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Enumerated forward-chain bound and exact gradient agree!
Zero-mask gradients and all-target normalization passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def finite_diffusion_loss(logits: t.Tensor, clean: t.Tensor, corrupted: t.Tensor,
                          eligible: t.Tensor, steps: t.Tensor, total_steps: int,
                          mask_id: int):
    """Unbiased single-time estimator of the finite absorbing variational bound.

    At masked x_k, q(x_{k-1}|x_k,x_0) reveals x_0 with probability 1/k.
    Unmasked states are copied exactly and incur zero KL. Averaging uniformly
    sampled k multiplies the conditional KL by T. The k=1 term is reconstruction;
    the all-mask prior at k=T matches exactly. Never divide by sampled mask count.
    """
    if logits.shape[:-1] != clean.shape or corrupted.shape != clean.shape or eligible.shape != clean.shape:
        raise ValueError("token, logit and eligibility shapes disagree")
    if eligible.dtype != t.bool or not eligible.any(dim=-1).all():
        raise ValueError("each example needs a nonempty boolean target region")
    if total_steps < 1 or steps.shape != (clean.shape[0],) or steps.dtype != t.long:
        raise ValueError("steps must be an integer per-example vector")
    if not ((steps >= 1) & (steps <= total_steps)).all():
        raise ValueError("sample k uniformly from 1..T")
    if clean[eligible].eq(mask_id).any() or not t.equal(clean[~eligible], corrupted[~eligible]):
        raise ValueError("clean targets exclude MASK and conditioning must be unchanged")
    if ((corrupted != clean) & (corrupted != mask_id)).any():
        raise ValueError("this objective assumes absorbing MASK corruption")
    clean_logits = logits.clone()
    clean_logits[..., mask_id] = -t.inf
    # Non-target context may itself use MASK as a literal conditioning symbol.
    safe_targets = clean.masked_fill(~eligible, 0)
    safe_targets = safe_targets.masked_fill(~eligible & safe_targets.eq(mask_id), (mask_id + 1) % logits.shape[-1])
    nll = -clean_logits.log_softmax(-1).gather(-1, safe_targets[..., None]).squeeze(-1)
    masked = eligible & corrupted.eq(mask_id)
    weighted = t.where(masked, nll, 0.) * (total_steps / steps.to(logits.dtype))[:, None]
    return (weighted.sum(-1) / eligible.sum(-1)).mean()
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def finite_diffusion_loss(logits: t.Tensor, clean: t.Tensor, corrupted: t.Tensor,
                          eligible: t.Tensor, steps: t.Tensor, total_steps: int,
                          mask_id: int):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Unbiased single-time estimator of the finite absorbing variational bound.

    At masked x_k, q(x_{k-1}|x_k,x_0) reveals x_0 with probability 1/k.
    Unmasked states are copied exactly and incur zero KL. Averaging uniformly
    sampled k multiplies the conditional KL by T. The k=1 term is reconstruction;
    the all-mask prior at k=T matches exactly. Never divide by sampled mask count.
    """
    if logits.shape[:-1] != clean.shape or corrupted.shape != clean.shape or eligible.shape != clean.shape:
        raise ValueError("token, logit and eligibility shapes disagree")
    if eligible.dtype != t.bool or not eligible.any(dim=-1).all():
        raise ValueError("each example needs a nonempty boolean target region")
    if total_steps < 1 or steps.shape != (clean.shape[0],) or steps.dtype != t.long:
        raise ValueError("steps must be an integer per-example vector")
    if not ((steps >= 1) & (steps <= total_steps)).all():
        raise ValueError("sample k uniformly from 1..T")
    if clean[eligible].eq(mask_id).any() or not t.equal(clean[~eligible], corrupted[~eligible]):
        raise ValueError("clean targets exclude MASK and conditioning must be unchanged")
    if ((corrupted != clean) & (corrupted != mask_id)).any():
        raise ValueError("this objective assumes absorbing MASK corruption")
    clean_logits = logits.clone()
    clean_logits[..., mask_id] = -t.inf
    # Non-target context may itself use MASK as a literal conditioning symbol.
    safe_targets = clean.masked_fill(~eligible, 0)
    safe_targets = safe_targets.masked_fill(~eligible & safe_targets.eq(mask_id), (mask_id + 1) % logits.shape[-1])
    nll = -clean_logits.log_softmax(-1).gather(-1, safe_targets[..., None]).squeeze(-1)
    masked = eligible & corrupted.eq(mask_id)
    weighted = t.where(masked, nll, 0.) * (total_steps / steps.to(logits.dtype))[:, None]
    return (weighted.sum(-1) / eligible.sum(-1)).mean()
    # END SOLUTION

if MAIN:
    diffusion_checks.test_finite_loss_exact_bound_and_gradient(finite_diffusion_loss)

if MAIN:
    diffusion_checks.test_finite_loss_zero_masks_and_denominator(finite_diffusion_loss)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - predict clean tokens and normalize the reverse kernel

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-25 minutes on this exercise.
> ```

`clean_prediction_probs` removes MASK, then returns a softmax at temperature
$\tau>0$ or a greedy point mass at $\tau=0$. For a current MASK and noise levels
$0\le p_s\le p_t\le 1$ with $p_t>0$, assign clean mass $(1-p_s/p_t)f_\theta$ and MASK mass
$p_s/p_t$. A visible token receives a point mass at its existing value.
Return `(B,L,V)` normalized probabilities; do not mutate the input logits.

<details><summary>Help — work through the shapes</summary>

Write the two cases separately, then select by `current == mask_id`.
The probability of staying MASK is a property of the schedule, not a prediction
from the network. Check $p_s=0$ and $p_s=p_t$ before a general case.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">MASK exclusion, temperature and greedy prediction passed!
Bayes reverse kernel, normalization and carry-over passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def clean_prediction_probs(logits: t.Tensor, mask_id: int, temperature: float):
    """Exclude MASK from the clean distribution; temperature zero is greedy."""
    if temperature < 0 or not 0 <= mask_id < logits.shape[-1]:
        raise ValueError("temperature must be nonnegative and MASK must be in the vocabulary")
    clean_logits = logits.clone()
    clean_logits[..., mask_id] = -t.inf
    if temperature == 0:
        return F.one_hot(clean_logits.argmax(-1), logits.shape[-1]).to(logits.dtype)
    return (clean_logits / temperature).softmax(-1)


def absorbing_reverse_probs(clean_probs: t.Tensor, current: t.Tensor,
                            p_t: float, p_s: float, mask_id: int):
    """Exact normalized reverse kernel: clean mass 1-p_s/p_t, MASK mass p_s/p_t."""
    if not 0 <= p_s <= p_t <= 1 or p_t == 0:
        raise ValueError("require 0 <= p_s <= p_t <= 1 and p_t > 0")
    if clean_probs.shape[:-1] != current.shape:
        raise ValueError("probability and token shapes disagree")
    reverse = clean_probs * (1 - p_s/p_t)
    reverse = reverse.clone()
    reverse[..., mask_id] = p_s/p_t
    point_mass = F.one_hot(current, clean_probs.shape[-1]).to(clean_probs.dtype)
    return t.where(current.eq(mask_id)[..., None], reverse, point_mass)
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def clean_prediction_probs(logits: t.Tensor, mask_id: int, temperature: float):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Exclude MASK from the clean distribution; temperature zero is greedy."""
    if temperature < 0 or not 0 <= mask_id < logits.shape[-1]:
        raise ValueError("temperature must be nonnegative and MASK must be in the vocabulary")
    clean_logits = logits.clone()
    clean_logits[..., mask_id] = -t.inf
    if temperature == 0:
        return F.one_hot(clean_logits.argmax(-1), logits.shape[-1]).to(logits.dtype)
    return (clean_logits / temperature).softmax(-1)
    # END SOLUTION

def absorbing_reverse_probs(clean_probs: t.Tensor, current: t.Tensor,
                            p_t: float, p_s: float, mask_id: int):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Exact normalized reverse kernel: clean mass 1-p_s/p_t, MASK mass p_s/p_t."""
    if not 0 <= p_s <= p_t <= 1 or p_t == 0:
        raise ValueError("require 0 <= p_s <= p_t <= 1 and p_t > 0")
    if clean_probs.shape[:-1] != current.shape:
        raise ValueError("probability and token shapes disagree")
    reverse = clean_probs * (1 - p_s/p_t)
    reverse = reverse.clone()
    reverse[..., mask_id] = p_s/p_t
    point_mass = F.one_hot(current, clean_probs.shape[-1]).to(clean_probs.dtype)
    return t.where(current.eq(mask_id)[..., None], reverse, point_mass)
    # END SOLUTION

if MAIN:
    diffusion_checks.test_clean_distribution(clean_prediction_probs)

if MAIN:
    diffusion_checks.test_reverse_kernel_matches_bayes(absorbing_reverse_probs)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def categorical_tokens(probs: t.Tensor, *, generator: t.Generator | None = None):
    return t.multinomial(probs.flatten(0, -2), 1, generator=generator).reshape(probs.shape[:-1])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - measure uncertainty, commitment and string errors

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-25 minutes on this exercise.
> ```

Implement Shannon entropy in nats with `0 log 0 = 0`; stable commitment from
states `(K,B,L)`; unit-cost insert/delete/substitute edit distance; and a strict
parenthesis grammar checker. Commitment is the first permanent match to the
**final token**, not the first reveal and not evidence that the token is correct.
A final MASK has commitment `-1`. Grammar validity rejects empty strings,
non-parenthesis characters and any prefix with more closes than opens.

**Edit distance** counts the fewest single-unit insertions, deletions and substitutions that turn one
sequence into another. `kitten` → `sitting` takes 3: substitute k→s, substitute e→i, insert g. Here the
units are characters or tokens, and a 0 means an exact match.

<details><summary>Help — work through the shapes</summary>

Find the last state differing from the final state, then add one. A dynamic
program needs only the previous edit-distance row. For parentheses, update a
running balance and fail at its first negative value.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Zero-probability entropy, edit distance and strict grammar checks passed!
Stable commitment distinguishes initial reveals from later revisions!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def entropy_from_probs(probs: t.Tensor):
    """0 log 0 = 0, including the excluded MASK entry and greedy distributions."""
    return -t.special.xlogy(probs, probs).sum(-1)


def stable_token_commitment(states: t.Tensor, mask_id: int):
    """First state equal to the final token with no later revision; -1 if final MASK."""
    if states.ndim != 3 or not states.shape[0]:
        raise ValueError("states must have shape (steps, batch, positions)")
    different = states.ne(states[-1:])
    index = t.arange(states.shape[0], device=states.device)[:, None, None]
    last_difference = t.where(different, index, -1).amax(0)
    return t.where(states[-1].eq(mask_id), -1, last_difference+1)


def levenshtein_distance(left, right):
    """Unit insert/delete/substitute cost on the declared character or token units."""
    previous = list(range(len(right)+1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(a != b)))
        previous = current
    return previous[-1]


def balanced_parentheses(text: str):
    """Strict grammar score; non-parenthesis characters and early closing fail."""
    balance = 0
    if not text:
        return False
    for char in text:
        if char not in "()":
            return False
        balance += 1 if char == "(" else -1
        if balance < 0:
            return False
    return balance == 0
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def entropy_from_probs(probs: t.Tensor):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """0 log 0 = 0, including the excluded MASK entry and greedy distributions."""
    return -t.special.xlogy(probs, probs).sum(-1)
    # END SOLUTION

def stable_token_commitment(states: t.Tensor, mask_id: int):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """First state equal to the final token with no later revision; -1 if final MASK."""
    if states.ndim != 3 or not states.shape[0]:
        raise ValueError("states must have shape (steps, batch, positions)")
    different = states.ne(states[-1:])
    index = t.arange(states.shape[0], device=states.device)[:, None, None]
    last_difference = t.where(different, index, -1).amax(0)
    return t.where(states[-1].eq(mask_id), -1, last_difference+1)
    # END SOLUTION

def levenshtein_distance(left, right):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Unit insert/delete/substitute cost on the declared character or token units."""
    previous = list(range(len(right)+1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(a != b)))
        previous = current
    return previous[-1]
    # END SOLUTION

def balanced_parentheses(text: str):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Strict grammar score; non-parenthesis characters and early closing fail."""
    balance = 0
    if not text:
        return False
    for char in text:
        if char not in "()":
            return False
        balance += 1 if char == "(" else -1
        if balance < 0:
            return False
    return balance == 0
    # END SOLUTION

if MAIN:
    diffusion_checks.test_entropy_and_text_metrics(entropy_from_probs, levenshtein_distance, balanced_parentheses)

if MAIN:
    diffusion_checks.test_stable_commitment_revisions(stable_token_commitment)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement three samplers with temperature and blocks

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 30-45 minutes on this exercise.
> ```

Start every eligible slot at MASK. For each block, run the declared number
of reverse steps while fixing earlier completed blocks and keeping future
blocks masked. Ancestral sampling draws from your reverse probabilities.
Uniform and confidence reveal rules instead propose values for currently
masked slots and remask a fixed count `floor(block_width * p_s)` of those proposals.
All three carry visible tokens forward unchanged.

For confidence, retain proposals with the largest **untempered model probability**.
Sampling temperature controls which token is drawn. It must not turn every
confidence into one at greedy temperature zero. Record predictive entropy from
temperature-one probabilities, the pre-step mask and the actual input-token work.

For each block count `k` down from `steps` to 1. Call `model_fn(tokens, p_t)` on the full `(B, L)` batch with
`p_t = k / steps` and use `p_s = (k - 1) / steps` for the next state. Interpolate temperature linearly between
the two endpoints, using the first for a single call. Return `(tokens, states, records)`.

- `tokens` includes the context. With `C` calls, `states` has shape `(C + 1, B, L)`, starting with all targets masked.
- Each call records `block` (zero-based), `p_t`, `p_s`, `temperature`, `model_calls` (running count starting at 1)
  and `input_tokens` (this call only, including context).
- For a block of width `w`, the trace adds `active_positions` of shape `(w,)` and `entropy` and `masked_before`
  of shape `(B, w)`. With `record_trace=False` omit these three fields and return `None` for `states`. The tokens
  and workload must stay the same.

<details><summary>Help — work through the shapes</summary>

Give already visible positions infinite retention priority, so they cannot
be chosen for remasking. Their output logits were never supervised by the
masked-only loss. `argsort(stable=True)` makes confidence ties reproducible.
The adversarial oracle deliberately makes those visible-position logits wrong;
another puts the most confident token on the right so a left-to-right fallback fails.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Live sampler context, completed-block identity and ancestral monotonicity passed!
Actual temperature schedule and same-seed state parity passed!
Adversarial visible-position predictions cannot rewrite any committed token!
Greedy sampling preserves model confidence ordering and predictive entropy!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
@t.no_grad()
def sample_text_diffusion(model_fn: Callable, conditioning: t.Tensor, eligible: t.Tensor,
                          mask_id: int, *, steps: int, sampler: str = "ancestral",
                          temperatures: tuple[float, float] = (1., 1.),
                          block_size: int | None = None, generator: t.Generator | None = None,
                          record_trace: bool = True):
    """Generate actual states; fixed earlier blocks and context are never rewritten.

    model_fn(tokens, noise_fraction) returns logits. The model is trained on
    arbitrary masked subsets. Block generation treats completed earlier blocks
    as conditioning; future blocks remain MASK. Confidence/uniform remasking
    fills masked positions and remasks a fixed count of the newly proposed
    tokens. Previously revealed tokens carry over: their prediction logits are
    not supervised by the masked-only objective. The fixed-count rules differ
    from the independent ancestral reverse probabilities.

    Confidence and recorded entropy use the model distribution at temperature
    one. Sampling temperature controls token draws, not the confidence scale;
    otherwise greedy sampling makes every selected probability one and destroys
    the confidence ordering as well as the uncertainty trace.
    """
    if steps < 1 or sampler not in {"ancestral", "confidence", "uniform"}:
        raise ValueError("choose positive steps and an explicit sampler")
    if eligible.shape != conditioning.shape or eligible.dtype != t.bool or conditioning.ndim != 2:
        raise ValueError("conditioning and boolean eligibility must be two-dimensional")
    if not t.equal(eligible, eligible[:1].expand_as(eligible)):
        raise ValueError("this teaching sampler uses the same fixed target slots for every row")
    positions = eligible[0].nonzero().flatten()
    if not len(positions) or min(temperatures) < 0:
        raise ValueError("need target slots and nonnegative temperatures")
    block_size = len(positions) if block_size is None else block_size
    if block_size < 1:
        raise ValueError("block size must be positive")
    tokens = conditioning.masked_fill(eligible, mask_id)
    states = [tokens.detach().clone()] if record_trace else []
    records = []
    for block, active in enumerate(positions.split(block_size)):
        for step in range(steps, 0, -1):
            p_t, p_s = step/steps, (step-1)/steps
            progress = (steps-step)/max(steps-1, 1)
            temperature = temperatures[0] + progress*(temperatures[1]-temperatures[0])
            logits = model_fn(tokens, p_t)
            probabilities = clean_prediction_probs(logits[:, active], mask_id, temperature)
            model_probabilities = clean_prediction_probs(logits[:, active], mask_id, 1.) if (sampler == "confidence" or record_trace) else None
            previous = tokens[:, active].clone()
            if sampler == "ancestral":
                reverse = absorbing_reverse_probs(probabilities, previous, p_t, p_s, mask_id)
                updated = categorical_tokens(reverse, generator=generator)
            else:
                proposed = categorical_tokens(probabilities, generator=generator)
                was_masked = previous.eq(mask_id)
                updated = t.where(was_masked, proposed, previous)
                if sampler == "confidence":
                    priority = model_probabilities.gather(-1, proposed[..., None]).squeeze(-1)
                else:
                    priority = t.rand(updated.shape, device=tokens.device, generator=generator)
                priority = priority.masked_fill(~was_masked, t.inf)
                count = int(len(active)*p_s)
                remasked = priority.argsort(dim=-1, stable=True)[:, :count]
                updated.scatter_(1, remasked, mask_id)
            tokens[:, active] = updated
            record = {"block": block, "p_t": p_t, "p_s": p_s, "temperature": temperature,
                      "model_calls": len(records)+1, "input_tokens": tokens.numel()}
            if record_trace:
                record.update(active_positions=active.detach().clone(),
                    entropy=entropy_from_probs(model_probabilities).detach().clone(),
                    masked_before=previous.eq(mask_id).detach().clone())
                states.append(tokens.detach().clone())
            records.append(record)
    return tokens, t.stack(states) if record_trace else None, records
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def sample_text_diffusion(model_fn: Callable, conditioning: t.Tensor, eligible: t.Tensor,
                          mask_id: int, *, steps: int, sampler: str = "ancestral",
                          temperatures: tuple[float, float] = (1., 1.),
                          block_size: int | None = None, generator: t.Generator | None = None,
                          record_trace: bool = True):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Generate actual states; fixed earlier blocks and context are never rewritten.

    model_fn(tokens, noise_fraction) returns logits. The model is trained on
    arbitrary masked subsets. Block generation treats completed earlier blocks
    as conditioning; future blocks remain MASK. Confidence/uniform remasking
    fills masked positions and remasks a fixed count of the newly proposed
    tokens. Previously revealed tokens carry over: their prediction logits are
    not supervised by the masked-only objective. The fixed-count rules differ
    from the independent ancestral reverse probabilities.

    Confidence and recorded entropy use the model distribution at temperature
    one. Sampling temperature controls token draws, not the confidence scale;
    otherwise greedy sampling makes every selected probability one and destroys
    the confidence ordering as well as the uncertainty trace.
    """
    if steps < 1 or sampler not in {"ancestral", "confidence", "uniform"}:
        raise ValueError("choose positive steps and an explicit sampler")
    if eligible.shape != conditioning.shape or eligible.dtype != t.bool or conditioning.ndim != 2:
        raise ValueError("conditioning and boolean eligibility must be two-dimensional")
    if not t.equal(eligible, eligible[:1].expand_as(eligible)):
        raise ValueError("this teaching sampler uses the same fixed target slots for every row")
    positions = eligible[0].nonzero().flatten()
    if not len(positions) or min(temperatures) < 0:
        raise ValueError("need target slots and nonnegative temperatures")
    block_size = len(positions) if block_size is None else block_size
    if block_size < 1:
        raise ValueError("block size must be positive")
    tokens = conditioning.masked_fill(eligible, mask_id)
    states = [tokens.detach().clone()] if record_trace else []
    records = []
    for block, active in enumerate(positions.split(block_size)):
        for step in range(steps, 0, -1):
            p_t, p_s = step/steps, (step-1)/steps
            progress = (steps-step)/max(steps-1, 1)
            temperature = temperatures[0] + progress*(temperatures[1]-temperatures[0])
            logits = model_fn(tokens, p_t)
            probabilities = clean_prediction_probs(logits[:, active], mask_id, temperature)
            model_probabilities = clean_prediction_probs(logits[:, active], mask_id, 1.) if (sampler == "confidence" or record_trace) else None
            previous = tokens[:, active].clone()
            if sampler == "ancestral":
                reverse = absorbing_reverse_probs(probabilities, previous, p_t, p_s, mask_id)
                updated = categorical_tokens(reverse, generator=generator)
            else:
                proposed = categorical_tokens(probabilities, generator=generator)
                was_masked = previous.eq(mask_id)
                updated = t.where(was_masked, proposed, previous)
                if sampler == "confidence":
                    priority = model_probabilities.gather(-1, proposed[..., None]).squeeze(-1)
                else:
                    priority = t.rand(updated.shape, device=tokens.device, generator=generator)
                priority = priority.masked_fill(~was_masked, t.inf)
                count = int(len(active)*p_s)
                remasked = priority.argsort(dim=-1, stable=True)[:, :count]
                updated.scatter_(1, remasked, mask_id)
            tokens[:, active] = updated
            record = {"block": block, "p_t": p_t, "p_s": p_s, "temperature": temperature,
                      "model_calls": len(records)+1, "input_tokens": tokens.numel()}
            if record_trace:
                record.update(active_positions=active.detach().clone(),
                    entropy=entropy_from_probs(model_probabilities).detach().clone(),
                    masked_before=previous.eq(mask_id).detach().clone())
                states.append(tokens.detach().clone())
            records.append(record)
    return tokens, t.stack(states) if record_trace else None, records
    # END SOLUTION

if MAIN:
    diffusion_checks.test_diffusion_sampler_context_and_block_semantics(sample_text_diffusion)

if MAIN:
    diffusion_checks.test_sampler_temperature_schedule_and_seed(sample_text_diffusion)

if MAIN:
    diffusion_checks.test_remasking_never_uses_unsupervised_visible_token_logits(sample_text_diffusion)

if MAIN:
    diffusion_checks.test_confidence_and_entropy_survive_greedy_sampling(sample_text_diffusion)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Read the schedules before training

In these three text samplers a reveal is irreversible. Extra steps change which partial answers the model sees
before a reveal. They can't repair an earlier error. At a given step, confidence and uniform decoding keep
the same number of slots masked but can choose different slots. Ancestral sampling draws independently at each
masked position, so even the count can vary. At temperature zero the clean token is a greedy choice, while its
reveal time can still be random. The entropy we record describes the model's distribution at temperature one.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build attention that supports both experiments

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25-35 minutes on this exercise.
> ```

Implement QKV projections, head reshaping and the full key-validity mask.
Bidirectional attention uses every valid key. Causal attention also requires
`key_position <= query_position`. A cache concatenates old K,V along the key
sequence and offsets current query positions by its length. Reject a cached
bidirectional pass: newly revealed future tokens invalidate earlier keys/values.
Return `(output, (keys, values))` with projected output `(B,L,D)`.
Use attributes `heads`, `qkv` and `output`. The two linear layers have biases. With `P` cached positions,
`valid` is boolean with shape `(B, P + L)` and each returned cache tensor has shape `(B, H, P + L, D/H)`.
Require a whole number of features per head and at least one valid key per example.

<details><summary>Help — work through the shapes</summary>

QKV can be reshaped to `(B,L,3,H,D/H)` and permuted to `(3,B,H,L,D/H)`.
`scaled_dot_product_attention` accepts a boolean mask whose True entries are
allowed. During cached decoding, validity describes all old and new keys.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Explicit head-by-head attention values and gradients agree!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
class TextAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError('width must be divisible by heads')
        self.heads = heads
        self.qkv = nn.Linear(width, 3*width)
        self.output = nn.Linear(width, width)

    def forward(self, hidden, valid, *, causal: bool, cache=None):
        batch, length, width = hidden.shape
        q, k, v = self.qkv(hidden).reshape(batch,length,3,self.heads,width//self.heads).permute(2,0,3,1,4)
        past = 0 if cache is None else cache[0].shape[-2]
        if cache is not None:
            if not causal:
                raise ValueError('a bidirectional pass cannot append to a stale KV cache')
            k = t.cat((cache[0],k),dim=-2)
            v = t.cat((cache[1],v),dim=-2)
        if valid.dtype != t.bool or valid.shape != (batch,past+length) or not valid.any(-1).all():
            raise ValueError('valid must describe every existing and current key')
        mask = valid[:,None,None,:]
        if causal:
            query_position = past+t.arange(length,device=hidden.device)
            key_position = t.arange(past+length,device=hidden.device)
            mask = mask & (key_position[None,:] <= query_position[:,None])[None,None]
        attended = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
        out = attended.transpose(1,2).reshape(batch,length,width)
        return self.output(out), (k,v)
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class TextAttention(nn.Module):
    # EXERCISE
    # def __init__(self, width: int, heads: int):
    #     super().__init__()
    #     raise NotImplementedError()

    # def forward(self, hidden, valid, *, causal: bool, cache=None):
    #     raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError('width must be divisible by heads')
        self.heads = heads
        self.qkv = nn.Linear(width, 3*width)
        self.output = nn.Linear(width, width)

    def forward(self, hidden, valid, *, causal: bool, cache=None):
        batch, length, width = hidden.shape
        q, k, v = self.qkv(hidden).reshape(batch,length,3,self.heads,width//self.heads).permute(2,0,3,1,4)
        past = 0 if cache is None else cache[0].shape[-2]
        if cache is not None:
            if not causal:
                raise ValueError('a bidirectional pass cannot append to a stale KV cache')
            k = t.cat((cache[0],k),dim=-2)
            v = t.cat((cache[1],v),dim=-2)
        if valid.dtype != t.bool or valid.shape != (batch,past+length) or not valid.any(-1).all():
            raise ValueError('valid must describe every existing and current key')
        mask = valid[:,None,None,:]
        if causal:
            query_position = past+t.arange(length,device=hidden.device)
            key_position = t.arange(past+length,device=hidden.device)
            mask = mask & (key_position[None,:] <= query_position[:,None])[None,None]
        attended = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
        out = attended.transpose(1,2).reshape(batch,length,width)
        return self.output(out), (k,v)
    # END SOLUTION

if MAIN:
    model_checks.test_attention_value_and_gradient(TextAttention)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - assemble a parameter-matched Transformer

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-25 minutes on this exercise.
> ```

Build a pre-LayerNorm attention residual and GELU MLP residual with expansion
factor four. Add learned token and absolute-position embeddings, a final
LayerNorm and an untied vocabulary projection. Pass one cache entry per block;
offset positions during cached decoding. The `causal` argument changes the
attention mask while keeping all parameters fixed.

Use these names so you can reload the same checkpoints later.

- `TextBlock` has `norm_attention`, `attention`, `norm_mlp`, `up` and `down`. Return the updated hidden states
  and this layer's key/value pair. Use the default linear biases.
- `TextTransformer` has `token_embedding`, `position_embedding`, `blocks`, `final_norm` and `unembed`.
  For token IDs `(B, L)`, return logits `(B, L, vocabulary)` and either a list of cache entries in layer order
  (causal) or `None` (bidirectional). Reject an incomplete or noncausal cache and lengths exceeding `max_length`,
  counting any cached positions.

<details><summary>Help — work through the shapes</summary>

The cache contains attention keys/values, not earlier residual streams.
Create `blocks` as a ModuleList so optimizer parameters are registered. The
test splits one sequence into chunks of unequal length and compares all logits.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Ragged context masking, multi-token cache parity and future isolation passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
class TextBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm_attention = nn.LayerNorm(width)
        self.attention = TextAttention(width,heads)
        self.norm_mlp = nn.LayerNorm(width)
        self.up = nn.Linear(width,4*width)
        self.down = nn.Linear(4*width,width)

    def forward(self, hidden, valid, *, causal: bool, cache=None):
        attention, new_cache = self.attention(self.norm_attention(hidden),valid,causal=causal,cache=cache)
        hidden = hidden+attention
        hidden = hidden+self.down(F.gelu(self.up(self.norm_mlp(hidden))))
        return hidden,new_cache


class TextTransformer(nn.Module):
    def __init__(self, vocabulary: int, *, width: int = 96, heads: int = 4,
                 layers: int = 3, max_length: int = 64):
        super().__init__()
        self.token_embedding = nn.Embedding(vocabulary,width)
        self.position_embedding = nn.Embedding(max_length,width)
        self.blocks = nn.ModuleList([TextBlock(width,heads) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(width)
        self.unembed = nn.Linear(width,vocabulary)

    def forward(self, tokens, valid, *, causal: bool, cache=None):
        if cache is not None and (not causal or len(cache) != len(self.blocks)):
            raise ValueError('only a complete causal cache can be extended')
        past = 0 if cache is None else cache[0][0].shape[-2]
        if past+tokens.shape[1] > self.position_embedding.num_embeddings:
            raise ValueError('context exceeds the declared positional budget')
        positions = t.arange(past,past+tokens.shape[1],device=tokens.device)
        hidden = self.token_embedding(tokens)+self.position_embedding(positions)
        new_cache = []
        for i,block in enumerate(self.blocks):
            hidden,entry = block(hidden,valid,causal=causal,cache=None if cache is None else cache[i])
            new_cache.append(entry)
        return self.unembed(self.final_norm(hidden)), new_cache if causal else None
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class TextBlock(nn.Module):
    # EXERCISE
    # def __init__(self, width: int, heads: int):
    #     super().__init__()
    #     raise NotImplementedError()

    # def forward(self, hidden, valid, *, causal: bool, cache=None):
    #     raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm_attention = nn.LayerNorm(width)
        self.attention = TextAttention(width,heads)
        self.norm_mlp = nn.LayerNorm(width)
        self.up = nn.Linear(width,4*width)
        self.down = nn.Linear(4*width,width)

    def forward(self, hidden, valid, *, causal: bool, cache=None):
        attention, new_cache = self.attention(self.norm_attention(hidden),valid,causal=causal,cache=cache)
        hidden = hidden+attention
        hidden = hidden+self.down(F.gelu(self.up(self.norm_mlp(hidden))))
        return hidden,new_cache
    # END SOLUTION

class TextTransformer(nn.Module):
    # EXERCISE
    # def __init__(
    #     self, vocabulary: int, *, width: int = 96, heads: int = 4, layers: int = 3, max_length: int = 64
    # ):
    #     super().__init__()
    #     raise NotImplementedError()

    # def forward(self, tokens, valid, *, causal: bool, cache=None):
    #     raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def __init__(self, vocabulary: int, *, width: int = 96, heads: int = 4,
                 layers: int = 3, max_length: int = 64):
        super().__init__()
        self.token_embedding = nn.Embedding(vocabulary,width)
        self.position_embedding = nn.Embedding(max_length,width)
        self.blocks = nn.ModuleList([TextBlock(width,heads) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(width)
        self.unembed = nn.Linear(width,vocabulary)

    def forward(self, tokens, valid, *, causal: bool, cache=None):
        if cache is not None and (not causal or len(cache) != len(self.blocks)):
            raise ValueError('only a complete causal cache can be extended')
        past = 0 if cache is None else cache[0][0].shape[-2]
        if past+tokens.shape[1] > self.position_embedding.num_embeddings:
            raise ValueError('context exceeds the declared positional budget')
        positions = t.arange(past,past+tokens.shape[1],device=tokens.device)
        hidden = self.token_embedding(tokens)+self.position_embedding(positions)
        new_cache = []
        for i,block in enumerate(self.blocks):
            hidden,entry = block(hidden,valid,causal=causal,cache=None if cache is None else cache[i])
            new_cache.append(entry)
        return self.unembed(self.final_norm(hidden)), new_cache if causal else None
    # END SOLUTION

if MAIN:
    model_checks.test_transformer_cache_and_causal_mask(TextTransformer)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - write the shifted autoregressive loss

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

A logit at position `j-1` predicts target token `j`. Exclude MASK from the
output vocabulary and average NLL over each example's fixed eligible targets,
including EOS/PAD fill. Context positions do not contribute to the objective.
The final input-position logits have no next target in this tensor.

<details><summary>Help — work through the shapes</summary>

Align `logits[:, :-1]`, `sequence[:, 1:]` and `eligible[:, 1:]`. Keep the
per-example denominator before averaging across examples. Verify gradients,
not just a single scalar value.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Shifted target-only loss and exact gradient passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def autoregressive_target_loss(logits, sequence, eligible, mask_id: int):
    """Predict token j from logits at j-1 and average only the fixed target slots."""
    if logits.shape[:-1] != sequence.shape or eligible.shape != sequence.shape or eligible.dtype != t.bool:
        raise ValueError('logits, sequence and boolean target mask shapes disagree')
    if eligible[:,0].any() or not eligible.any(-1).all():
        raise ValueError('each example needs predicted targets after a context token')
    prediction = logits[:,:-1].clone()
    prediction[...,mask_id] = -t.inf
    selected = eligible[:,1:]
    targets = sequence[:,1:].masked_fill(~selected,(mask_id+1) % logits.shape[-1])
    loss = -prediction.log_softmax(-1).gather(-1,targets[...,None]).squeeze(-1)
    return (t.where(selected,loss,0.).sum(-1)/selected.sum(-1)).mean()
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def autoregressive_target_loss(logits, sequence, eligible, mask_id: int):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Predict token j from logits at j-1 and average only the fixed target slots."""
    if logits.shape[:-1] != sequence.shape or eligible.shape != sequence.shape or eligible.dtype != t.bool:
        raise ValueError('logits, sequence and boolean target mask shapes disagree')
    if eligible[:,0].any() or not eligible.any(-1).all():
        raise ValueError('each example needs predicted targets after a context token')
    prediction = logits[:,:-1].clone()
    prediction[...,mask_id] = -t.inf
    selected = eligible[:,1:]
    targets = sequence[:,1:].masked_fill(~selected,(mask_id+1) % logits.shape[-1])
    loss = -prediction.log_softmax(-1).gather(-1,targets[...,None]).squeeze(-1)
    return (t.where(selected,loss,0.).sum(-1)/selected.sum(-1)).mean()
    # END SOLUTION

if MAIN:
    model_checks.test_ar_loss_shift_and_gradient(autoregressive_target_loss)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - generate causally with per-example EOS and a cache

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25-35 minutes on this exercise.
> ```

Run a full context prefill and then one input token per cached step. Also
support an uncached path for parity checks. Every row stops at its own EOS;
fill its remaining output with PAD, while other rows may continue. Count the
actual batch forward calls and input tokens.
As for diffusion, recorded entropy is predictive uncertainty at temperature one,
even when token draws are greedy. Use evaluation mode while generating and restore the original mode even on error.

Return `(generated, lengths, records)`. The `(B, output_length)` tensor excludes the prompt. Each length counts
the first EOS if present, or equals `output_length` otherwise. Each forward call records `model_calls` (running
count starting at 1) and `input_tokens` (tokens passed on this call). With tracing enabled, include `entropy` and
`active`, both shape `(B,)`, with active rows marked **before** sampling. Omit both fields for timing.

<details><summary>Help — work through the shapes</summary>

Track a boolean `finished` vector and record its pre-update value. Stop the
loop only when all rows are finished. Validity grows by one column each step;
the causal cache avoids recomputing earlier positions, not the new-token work.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Actual cached/uncached generated tokens agree, with input work counted!
Per-example EOS and actual early-stop call counts passed!
Greedy AR reports predictive uncertainty rather than point-mass sampling entropy!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
@t.no_grad()
def sample_autoregressive(model, context, valid, *, output_length: int,
                          mask_id: int, eos_id: int, pad_id: int, temperature: float = 1.,
                          use_cache: bool = True, generator: t.Generator | None = None,
                          record_trace: bool = True):
    """Cached/uncached generation with individual EOS, retaining actual cost and tokens."""
    if output_length < 1 or context.shape != valid.shape:
        raise ValueError('need positive output length and context validity')
    tokens = context.clone()
    keys_valid = valid.clone()
    generated = t.full((len(tokens),output_length),pad_id,device=tokens.device,dtype=tokens.dtype)
    finished = t.zeros(len(tokens),device=tokens.device,dtype=t.bool)
    lengths = t.full((len(tokens),),output_length,device=tokens.device,dtype=t.long)
    cache = None
    records = []
    was_training = model.training
    model.eval()
    try:
        for step in range(output_length):
            current = tokens[:,-1:] if use_cache and cache is not None else tokens
            logits,new_cache = model(current,keys_valid,causal=True,cache=cache if use_cache else None)
            if use_cache:
                cache = new_cache
            probabilities = clean_prediction_probs(logits[:,-1],mask_id,temperature)
            sampled = categorical_tokens(probabilities,generator=generator)
            sampled = t.where(finished,pad_id,sampled)
            generated[:,step] = sampled
            newly_finished = ~finished & sampled.eq(eos_id)
            lengths[newly_finished] = step+1
            record = {'model_calls':step+1,'input_tokens':current.numel()}
            if record_trace:
                record.update(entropy=entropy_from_probs(clean_prediction_probs(logits[:,-1],mask_id,1.)).detach(),active=(~finished).clone())
            records.append(record)
            finished |= newly_finished
            tokens = t.cat((tokens,sampled[:,None]),dim=1)
            keys_valid = t.cat((keys_valid,t.ones_like(sampled[:,None],dtype=t.bool)),dim=1)
            if finished.all():
                break
    finally:
        model.train(was_training)
    return generated,lengths,records
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def sample_autoregressive(model, context, valid, *, output_length: int,
                          mask_id: int, eos_id: int, pad_id: int, temperature: float = 1.,
                          use_cache: bool = True, generator: t.Generator | None = None,
                          record_trace: bool = True):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Cached/uncached generation with individual EOS, retaining actual cost and tokens."""
    if output_length < 1 or context.shape != valid.shape:
        raise ValueError('need positive output length and context validity')
    tokens = context.clone()
    keys_valid = valid.clone()
    generated = t.full((len(tokens),output_length),pad_id,device=tokens.device,dtype=tokens.dtype)
    finished = t.zeros(len(tokens),device=tokens.device,dtype=t.bool)
    lengths = t.full((len(tokens),),output_length,device=tokens.device,dtype=t.long)
    cache = None
    records = []
    was_training = model.training
    model.eval()
    try:
        for step in range(output_length):
            current = tokens[:,-1:] if use_cache and cache is not None else tokens
            logits,new_cache = model(current,keys_valid,causal=True,cache=cache if use_cache else None)
            if use_cache:
                cache = new_cache
            probabilities = clean_prediction_probs(logits[:,-1],mask_id,temperature)
            sampled = categorical_tokens(probabilities,generator=generator)
            sampled = t.where(finished,pad_id,sampled)
            generated[:,step] = sampled
            newly_finished = ~finished & sampled.eq(eos_id)
            lengths[newly_finished] = step+1
            record = {'model_calls':step+1,'input_tokens':current.numel()}
            if record_trace:
                record.update(entropy=entropy_from_probs(clean_prediction_probs(logits[:,-1],mask_id,1.)).detach(),active=(~finished).clone())
            records.append(record)
            finished |= newly_finished
            tokens = t.cat((tokens,sampled[:,None]),dim=1)
            keys_valid = t.cat((keys_valid,t.ones_like(sampled[:,None],dtype=t.bool)),dim=1)
            if finished.all():
                break
    finally:
        model.train(was_training)
    return generated,lengths,records
    # END SOLUTION

if MAIN:
    model_checks.test_ar_cached_uncached_generations(sample_autoregressive)

if MAIN:
    model_checks.test_ar_individual_eos(sample_autoregressive)

if MAIN:
    model_checks.test_greedy_ar_records_model_entropy(sample_autoregressive)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - construct matched controls and fixed development noise

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-25 minutes on this exercise.
> ```

Shuffle complete target strings with one full permutation inside each task.
Keep all fixed points; rejecting them would change the declared control.
Contexts stay attached to their original rows. For development, repeat every
example three times, sample discrete noise times and masks with an independent
generator seeded 1729, and reuse these draws across checkpoints and seeds.

Return `(shuffled_sequence, permutation)` where `permutation[i]` is the source row for target `i`. Require
identical eligible slots in every row. Visit task IDs in increasing order and draw one `torch.randperm` per
task from the supplied generator, indexing its rows in their original order.

For `fixed_development_noise` repeat the whole batch `repeats` times, draw all `steps` uniformly from 1 through
`total_steps`, then call `mask_targets` with the same generator. Return a dictionary containing the repeated
`sequence`, `eligible` and `valid`, the corrupted batch `noisy` and the timestep vector `steps`.

<details><summary>Help — work through the shapes</summary>

Use a separate generator for each source of randomness. A shared global
generator can accidentally give the AR and diffusion models different training
batches because only diffusion consumes noising draws.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Within-task permutations preserve contexts and the complete target multiset!
Fixed development masks match an independent RNG oracle without touching training randomness!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def permute_targets_within_task(sequence, eligible, task_ids, *, generator):
    """One full permutation per task, retaining every draw and any fixed points."""
    if not t.equal(eligible,eligible[:1].expand_as(eligible)):
        raise ValueError('matched controls require identical fixed target slots')
    permutation = t.arange(len(sequence),device=sequence.device)
    for task in task_ids.unique(sorted=True):
        indices = task_ids.eq(task).nonzero().flatten()
        permutation[indices] = indices[t.randperm(len(indices),device=sequence.device,generator=generator)]
    result = t.where(eligible,sequence[permutation],sequence)
    return result,permutation


def fixed_development_noise(development, *, total_steps: int, mask_id: int, repeats: int = 3):
    """Common deterministic Monte Carlo times/masks, independent of training seeds."""
    sequence = development['sequence'].repeat(repeats,1)
    eligible = development['eligible'].repeat(repeats,1)
    generator = t.Generator(device=sequence.device).manual_seed(1729)
    steps = t.randint(1,total_steps+1,(len(sequence),),device=sequence.device,generator=generator)
    noisy,_ = mask_targets(sequence,eligible,steps/total_steps,mask_id,generator=generator)
    return {'sequence':sequence,'eligible':eligible,'valid':development['valid'].repeat(repeats,1),
            'noisy':noisy,'steps':steps}
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def permute_targets_within_task(sequence, eligible, task_ids, *, generator):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """One full permutation per task, retaining every draw and any fixed points."""
    if not t.equal(eligible,eligible[:1].expand_as(eligible)):
        raise ValueError('matched controls require identical fixed target slots')
    permutation = t.arange(len(sequence),device=sequence.device)
    for task in task_ids.unique(sorted=True):
        indices = task_ids.eq(task).nonzero().flatten()
        permutation[indices] = indices[t.randperm(len(indices),device=sequence.device,generator=generator)]
    result = t.where(eligible,sequence[permutation],sequence)
    return result,permutation
    # END SOLUTION

def fixed_development_noise(development, *, total_steps: int, mask_id: int, repeats: int = 3):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Common deterministic Monte Carlo times/masks, independent of training seeds."""
    sequence = development['sequence'].repeat(repeats,1)
    eligible = development['eligible'].repeat(repeats,1)
    generator = t.Generator(device=sequence.device).manual_seed(1729)
    steps = t.randint(1,total_steps+1,(len(sequence),),device=sequence.device,generator=generator)
    noisy,_ = mask_targets(sequence,eligible,steps/total_steps,mask_id,generator=generator)
    return {'sequence':sequence,'eligible':eligible,'valid':development['valid'].repeat(repeats,1),
            'noisy':noisy,'steps':steps}
    # END SOLUTION

if MAIN:
    training_checks.test_shuffle_preserves_context_and_task_marginals(permute_targets_within_task)

if MAIN:
    training_checks.test_fixed_noise_is_independent_of_training_rng(fixed_development_noise)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Evaluate a checkpoint without changing the model

This supplied loop applies your two losses to all development rows. It switches
to evaluation mode, uses no gradients, weights the last short batch correctly
and restores the prior mode. Its role is to compare checkpoints **within** one
objective. The two numerical scales are not a cross-model quality ranking.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def development_objective(model, development, noise, *, kind: str, total_steps: int,
                          mask_id: int, batch_size: int = 64):
    """Compare checkpoints within one objective; diffusion bound is not AR NLL."""
    source = development if kind=='autoregressive' else noise
    was_training = model.training; model.eval()
    values = []
    try:
        with t.no_grad():
            for start in range(0,len(source['sequence']),batch_size):
                sl = slice(start,start+batch_size)
                if kind=='autoregressive':
                    logits,_ = model(source['sequence'][sl],source['valid'][sl],causal=True)
                    loss = autoregressive_target_loss(logits,source['sequence'][sl],source['eligible'][sl],mask_id)
                else:
                    logits,_ = model(source['noisy'][sl],source['valid'][sl],causal=False)
                    loss = finite_diffusion_loss(logits,source['sequence'][sl],source['noisy'][sl],
                        source['eligible'][sl],source['steps'][sl],total_steps,mask_id)
                values.append((float(loss),len(source['sequence'][sl])))
    finally:
        model.train(was_training)
    return sum(value*count for value,count in values)/sum(count for _,count in values)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - train all four conditions from matched starts

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 35-50 minutes on this exercise.
> ```

Implement equal-per-task minibatches, AdamW, norm clipping at 1 and checkpoint
evaluation at every declared interval. Separate initialization, batch, noise
and target-shuffle RNG streams. Save the earliest checkpoint attaining the
smallest fixed development objective for this model kind, while retaining the
entire history and passing every checkpoint to a saving callback.

Accept train and development bundles only; reject final rows and overlapping
IDs. The returned record must include initialization/batch/noise hashes,
permutation, first two sampled batches, every update loss and checkpoint score.
These let you check that the comparisons use matched starts. Sample with replacement in task-ID order.
Evaluate after each `development_every` updates and on the last one. Call `checkpoint_callback(step, model, entry)`
if supplied, before restoring the selected weights. Return the selected model in evaluation mode and a record
that can be saved as JSON. The tests and plots read these fields.

- `kind`, `shuffled`, `seed` and `target_permutation` (the identity list for unshuffled runs).
- `initial_parameters_sha256` and `development_noisy_sha256` from `tensor_digest` on the concatenated flattened
  starting parameters and the fixed noisy development batch, respectively. For `batch_indices_sha256`, update
  one SHA-256 hash with each index tensor's contiguous CPU bytes in order.
- `preview_batches` holds the first two batches as lists of `indices`, `noisy` tokens and `steps` (for AR use
  clean tokens and `None` for steps). Each `history` entry has one-based `step`, `training_loss` and
  `gradient_norm` before clipping. At checkpoints add `development_objective` to the same entry.
- `selected_step` and `selected_development_objective` identify the earliest minimum.

<details><summary>Help — work through the shapes</summary>

Initialize the factory inside `fork_rng`; seed the private batch generator
with `seed+100`, noise with `seed+200` and shuffle with `seed+300`. Clone best
weights to CPU rather than saving references to live parameters. The two-update
oracle independently derives AdamW moments and clipping for both objectives.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Both objectives match two independently derived clipped AdamW updates!
Four matched conditions share weights, batches, fixed dev noise and within-task permutations!
The checkpoint-selection API rejects final-evaluation rows!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def fit_text_model(factory, training, development, *, kind: str, shuffled: bool,
                   seed: int, mask_id: int, total_steps: int = 16, updates: int = 1500,
                   batch_size: int = 32, learning_rate: float = .002, weight_decay: float = .01,
                   development_every: int = 300, checkpoint_callback=None):
    """Matched batches/initial weights, separate RNG streams and earliest best dev loss.

    No final data is accepted by this API. Every tested checkpoint is retained
    in history; a callback can save each weight snapshot outside the notebook.
    Each task contributes equally to each batch, regardless of corpus size.
    """
    if kind not in {'diffusion','autoregressive'} or updates < 1 or development_every < 1:
        raise ValueError('choose a model objective and positive training budgets')
    if set(training['row_ids']) & set(development['row_ids']):
        raise ValueError('training and development IDs must be disjoint')
    if training['split'] != 'train' or development['split'] != 'development':
        raise ValueError('fitting accepts train and development splits only')
    task_count = len(training['tasks'])
    if batch_size % task_count:
        raise ValueError('batch size must permit equal task contributions')
    device = training['sequence'].device
    gpu_devices = [device.index or 0] if device.type=='cuda' else []
    with t.random.fork_rng(devices=gpu_devices):
        t.manual_seed(seed)
        model = factory().to(device)
    initial_digest = tensor_digest(t.cat([value.detach().flatten() for value in model.parameters()]))
    batch_rng = t.Generator(device=device).manual_seed(seed+100)
    noise_rng = t.Generator(device=device).manual_seed(seed+200)
    shuffle_rng = t.Generator(device=device).manual_seed(seed+300)
    sequence = training['sequence']
    if shuffled:
        sequence,permutation = permute_targets_within_task(sequence,training['eligible'],training['task_ids'],generator=shuffle_rng)
    else:
        permutation = t.arange(len(sequence),device=device)
    groups = [training['task_ids'].eq(index).nonzero().flatten() for index in range(task_count)]
    optimizer = t.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=weight_decay)
    noise = fixed_development_noise(development,total_steps=total_steps,mask_id=mask_id)
    histories = []; preview = []; batch_hash = hashlib.sha256()
    best_score = float('inf'); best_state = None; best_step = None
    started = time.perf_counter()
    for update in range(1,updates+1):
        model.train()
        indices = t.cat([group[t.randint(len(group),(batch_size//task_count,),device=device,generator=batch_rng)] for group in groups])
        batch_hash.update(indices.detach().cpu().numpy().tobytes())
        clean = sequence[indices]; eligible = training['eligible'][indices]; valid = training['valid'][indices]
        if kind=='diffusion':
            steps = t.randint(1,total_steps+1,(batch_size,),device=device,generator=noise_rng)
            noisy,_ = mask_targets(clean,eligible,steps/total_steps,mask_id,generator=noise_rng)
            logits,_ = model(noisy,valid,causal=False)
            loss = finite_diffusion_loss(logits,clean,noisy,eligible,steps,total_steps,mask_id)
        else:
            steps = None; noisy = clean
            logits,_ = model(clean,valid,causal=True)
            loss = autoregressive_target_loss(logits,clean,eligible,mask_id)
        if not t.isfinite(loss):
            raise ValueError('nonfinite training loss; retain the failed run')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = t.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        if update <= 2:
            preview.append({'indices':indices.detach().cpu().tolist(),'noisy':noisy.detach().cpu().tolist(),
                'steps':None if steps is None else steps.detach().cpu().tolist()})
        histories.append({'step':update,'training_loss':float(loss.detach()),'gradient_norm':float(norm)})
        if update % development_every==0 or update==updates:
            score = development_objective(model,development,noise,kind=kind,total_steps=total_steps,mask_id=mask_id)
            histories[-1]['development_objective'] = score
            if score < best_score:
                best_score = score; best_step = update
                best_state = {name:value.detach().cpu().clone() for name,value in model.state_dict().items()}
            if checkpoint_callback is not None:
                checkpoint_callback(update,model,histories[-1])
    model.load_state_dict(best_state); model.eval()
    record = {'kind':kind,'shuffled':shuffled,'seed':seed,'updates':updates,'batch_size':batch_size,
        'learning_rate':learning_rate,'weight_decay':weight_decay,'gradient_clip':1.,'total_diffusion_steps':total_steps,
        'development_every':development_every,'development_noise_seed':1729,'development_noise_repeats':3,
        'development_steps_sha256':tensor_digest(noise['steps']),'development_noisy_sha256':tensor_digest(noise['noisy']),
        'initial_parameters_sha256':initial_digest,'batch_indices_sha256':batch_hash.hexdigest(),
        'target_permutation':permutation.detach().cpu().tolist(),'preview_batches':preview,'history':histories,
        'selected_step':best_step,'selected_development_objective':best_score,
        'selection_rule':'earliest minimum of the fixed development objective within this model kind',
        'parameter_count':sum(value.numel() for value in model.parameters()),'elapsed_seconds':time.perf_counter()-started}
    return model,record
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fit_text_model(factory, training, development, *, kind: str, shuffled: bool,
                   seed: int, mask_id: int, total_steps: int = 16, updates: int = 1500,
                   batch_size: int = 32, learning_rate: float = .002, weight_decay: float = .01,
                   development_every: int = 300, checkpoint_callback=None):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Matched batches/initial weights, separate RNG streams and earliest best dev loss.

    No final data is accepted by this API. Every tested checkpoint is retained
    in history; a callback can save each weight snapshot outside the notebook.
    Each task contributes equally to each batch, regardless of corpus size.
    """
    if kind not in {'diffusion','autoregressive'} or updates < 1 or development_every < 1:
        raise ValueError('choose a model objective and positive training budgets')
    if set(training['row_ids']) & set(development['row_ids']):
        raise ValueError('training and development IDs must be disjoint')
    if training['split'] != 'train' or development['split'] != 'development':
        raise ValueError('fitting accepts train and development splits only')
    task_count = len(training['tasks'])
    if batch_size % task_count:
        raise ValueError('batch size must permit equal task contributions')
    device = training['sequence'].device
    gpu_devices = [device.index or 0] if device.type=='cuda' else []
    with t.random.fork_rng(devices=gpu_devices):
        t.manual_seed(seed)
        model = factory().to(device)
    initial_digest = tensor_digest(t.cat([value.detach().flatten() for value in model.parameters()]))
    batch_rng = t.Generator(device=device).manual_seed(seed+100)
    noise_rng = t.Generator(device=device).manual_seed(seed+200)
    shuffle_rng = t.Generator(device=device).manual_seed(seed+300)
    sequence = training['sequence']
    if shuffled:
        sequence,permutation = permute_targets_within_task(sequence,training['eligible'],training['task_ids'],generator=shuffle_rng)
    else:
        permutation = t.arange(len(sequence),device=device)
    groups = [training['task_ids'].eq(index).nonzero().flatten() for index in range(task_count)]
    optimizer = t.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=weight_decay)
    noise = fixed_development_noise(development,total_steps=total_steps,mask_id=mask_id)
    histories = []; preview = []; batch_hash = hashlib.sha256()
    best_score = float('inf'); best_state = None; best_step = None
    started = time.perf_counter()
    for update in range(1,updates+1):
        model.train()
        indices = t.cat([group[t.randint(len(group),(batch_size//task_count,),device=device,generator=batch_rng)] for group in groups])
        batch_hash.update(indices.detach().cpu().numpy().tobytes())
        clean = sequence[indices]; eligible = training['eligible'][indices]; valid = training['valid'][indices]
        if kind=='diffusion':
            steps = t.randint(1,total_steps+1,(batch_size,),device=device,generator=noise_rng)
            noisy,_ = mask_targets(clean,eligible,steps/total_steps,mask_id,generator=noise_rng)
            logits,_ = model(noisy,valid,causal=False)
            loss = finite_diffusion_loss(logits,clean,noisy,eligible,steps,total_steps,mask_id)
        else:
            steps = None; noisy = clean
            logits,_ = model(clean,valid,causal=True)
            loss = autoregressive_target_loss(logits,clean,eligible,mask_id)
        if not t.isfinite(loss):
            raise ValueError('nonfinite training loss; retain the failed run')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = t.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        if update <= 2:
            preview.append({'indices':indices.detach().cpu().tolist(),'noisy':noisy.detach().cpu().tolist(),
                'steps':None if steps is None else steps.detach().cpu().tolist()})
        histories.append({'step':update,'training_loss':float(loss.detach()),'gradient_norm':float(norm)})
        if update % development_every==0 or update==updates:
            score = development_objective(model,development,noise,kind=kind,total_steps=total_steps,mask_id=mask_id)
            histories[-1]['development_objective'] = score
            if score < best_score:
                best_score = score; best_step = update
                best_state = {name:value.detach().cpu().clone() for name,value in model.state_dict().items()}
            if checkpoint_callback is not None:
                checkpoint_callback(update,model,histories[-1])
    model.load_state_dict(best_state); model.eval()
    record = {'kind':kind,'shuffled':shuffled,'seed':seed,'updates':updates,'batch_size':batch_size,
        'learning_rate':learning_rate,'weight_decay':weight_decay,'gradient_clip':1.,'total_diffusion_steps':total_steps,
        'development_every':development_every,'development_noise_seed':1729,'development_noise_repeats':3,
        'development_steps_sha256':tensor_digest(noise['steps']),'development_noisy_sha256':tensor_digest(noise['noisy']),
        'initial_parameters_sha256':initial_digest,'batch_indices_sha256':batch_hash.hexdigest(),
        'target_permutation':permutation.detach().cpu().tolist(),'preview_batches':preview,'history':histories,
        'selected_step':best_step,'selected_development_objective':best_score,
        'selection_rule':'earliest minimum of the fixed development objective within this model kind',
        'parameter_count':sum(value.numel() for value in model.parameters()),'elapsed_seconds':time.perf_counter()-started}
    return model,record
    # END SOLUTION

if MAIN:
    training_checks.test_training_matches_two_explicit_adamw_updates(fit_text_model)

if MAIN:
    training_checks.test_matched_initialization_batches_and_shuffle(fit_text_model)

if MAIN:
    training_checks.test_final_data_cannot_select_checkpoints(fit_text_model)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - score words without deleting the model’s mistakes

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-25 minutes on this exercise.
> ```

Decode tokens before the first generated EOS, keeping any special-token
mistakes that precede it. Arithmetic and QA require the exact answer plus EOS.
Parentheses additionally have a grammar score: a different valid completion can
be correct. Report token edit distance to the reference separately.
TinyStories has no single correct continuation; do not call reference-token
matching story accuracy. Every prespecified example contributes exactly once.

- Keep `id`, `task`, the full `generated_ids`, decoded `text`, `eos_seen` and `generated_length` (including the first
  EOS if present). Compute `reference_token_edit_distance` and `exact_reference_tokens` on content before EOS.
  A closed-task match also requires EOS. Add `exact_answer` for every closed task and `grammar_valid` for
  parentheses, checking the combined prefix and completion against the required length.
- Return a summary keyed by task with `n`, `eos_rate`, `mean_reference_token_edit_distance` and
  `reference_token_match_rate`. Include `exact_answer_rate` for closed tasks and `valid_grammar_rate` for
  parentheses. Reject duplicate, missing, unexpected or mislabeled results.

<details><summary>Help — work through the shapes</summary>

Do not call `decode(..., skip_special_tokens=True)` on malformed outputs.
A PAD before EOS is an error to inspect, not a token to erase. Check IDs and
tasks before aggregating rates so duplicated or missing failures cannot improve them.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Valid alternate strings stay distinct from reference-token matching!
EOS termination and visible special-token mistakes passed!
Complete denominators and bounded open-ended text metrics passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def score_generated_text(row, generated_ids, tokenizer):
    """Keep special-token mistakes visible and require EOS on closed-answer tasks."""
    tokens = list(generated_ids)
    ended = EOS_ID in tokens
    end = tokens.index(EOS_ID) if ended else len(tokens)
    content = tokens[:end]
    # Do not erase invalid PAD, MASK, BOS or SEP predictions before EOS.
    decoded = tokenizer.decode(content,skip_special_tokens=False)
    reference = row['target_ids']
    reference_end = reference.index(EOS_ID) if EOS_ID in reference else len(reference)
    reference_content = reference[:reference_end]
    out = {'id':row['id'],'task':row['task'],'generated_ids':tokens,'text':decoded,
        'eos_seen':ended,'generated_length':end+int(ended),
        'reference_token_edit_distance':levenshtein_distance(content,reference_content),
        'exact_reference_tokens':content==reference_content and (ended or row['task']=='story')}
    if row['task'] in {'qa','arithmetic'}:
        out['exact_answer'] = ended and decoded==row['answer']
    elif row['task']=='parentheses':
        combined = row['parenthesis_prefix']+decoded
        out['grammar_valid'] = ended and len(combined)==2*row['pairs'] and balanced_parentheses(combined)
        out['exact_answer'] = ended and decoded==row['answer']
    return out


def summarize_generated_rows(measured, source_rows):
    """Every prespecified example contributes once; no success-only denominator."""
    expected = {row['id']:row['task'] for row in source_rows}
    if len(measured)!=len(expected) or {row['id'] for row in measured}!=set(expected):
        raise ValueError('retain every generation example exactly once')
    if any(row['task']!=expected[row['id']] for row in measured):
        raise ValueError('score by the task attached to the input ID')
    result = {}
    for task in sorted(set(expected.values())):
        rows = [row for row in measured if row['task']==task]
        values = {'n':len(rows),'eos_rate':sum(row['eos_seen'] for row in rows)/len(rows),
            'mean_reference_token_edit_distance':sum(row['reference_token_edit_distance'] for row in rows)/len(rows),
            'reference_token_match_rate':sum(row['exact_reference_tokens'] for row in rows)/len(rows)}
        if task!='story':
            values['exact_answer_rate'] = sum(row['exact_answer'] for row in rows)/len(rows)
        if task=='parentheses':
            values['valid_grammar_rate'] = sum(row['grammar_valid'] for row in rows)/len(rows)
        result[task] = values
    return result
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def score_generated_text(row, generated_ids, tokenizer):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Keep special-token mistakes visible and require EOS on closed-answer tasks."""
    tokens = list(generated_ids)
    ended = EOS_ID in tokens
    end = tokens.index(EOS_ID) if ended else len(tokens)
    content = tokens[:end]
    # Do not erase invalid PAD, MASK, BOS or SEP predictions before EOS.
    decoded = tokenizer.decode(content,skip_special_tokens=False)
    reference = row['target_ids']
    reference_end = reference.index(EOS_ID) if EOS_ID in reference else len(reference)
    reference_content = reference[:reference_end]
    out = {'id':row['id'],'task':row['task'],'generated_ids':tokens,'text':decoded,
        'eos_seen':ended,'generated_length':end+int(ended),
        'reference_token_edit_distance':levenshtein_distance(content,reference_content),
        'exact_reference_tokens':content==reference_content and (ended or row['task']=='story')}
    if row['task'] in {'qa','arithmetic'}:
        out['exact_answer'] = ended and decoded==row['answer']
    elif row['task']=='parentheses':
        combined = row['parenthesis_prefix']+decoded
        out['grammar_valid'] = ended and len(combined)==2*row['pairs'] and balanced_parentheses(combined)
        out['exact_answer'] = ended and decoded==row['answer']
    return out
    # END SOLUTION

def summarize_generated_rows(measured, source_rows):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Every prespecified example contributes once; no success-only denominator."""
    expected = {row['id']:row['task'] for row in source_rows}
    if len(measured)!=len(expected) or {row['id'] for row in measured}!=set(expected):
        raise ValueError('retain every generation example exactly once')
    if any(row['task']!=expected[row['id']] for row in measured):
        raise ValueError('score by the task attached to the input ID')
    result = {}
    for task in sorted(set(expected.values())):
        rows = [row for row in measured if row['task']==task]
        values = {'n':len(rows),'eos_rate':sum(row['eos_seen'] for row in rows)/len(rows),
            'mean_reference_token_edit_distance':sum(row['reference_token_edit_distance'] for row in rows)/len(rows),
            'reference_token_match_rate':sum(row['exact_reference_tokens'] for row in rows)/len(rows)}
        if task!='story':
            values['exact_answer_rate'] = sum(row['exact_answer'] for row in rows)/len(rows)
        if task=='parentheses':
            values['valid_grammar_rate'] = sum(row['grammar_valid'] for row in rows)/len(rows)
        result[task] = values
    return result
    # END SOLUTION

if MAIN:
    evaluation_checks.test_valid_alternate_grammar_is_not_reference_match(score_generated_text)

if MAIN:
    evaluation_checks.test_closed_answers_require_eos_and_keep_special_errors(score_generated_text)

if MAIN:
    evaluation_checks.test_scoring_requires_all_examples_and_no_story_correctness(summarize_generated_rows)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Generate from the input alone

The input construction below cannot inspect the answer: all target slots begin
masked. The small batching loop calls your samplers and your scorers, records
every generated example, and captures the prespecified trajectory examples.
Read it once, then change a source row's answer in the counterexample test.
The actual model input must remain identical.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def model_inputs_from_context(rows, device):
    context = t.tensor([row['context_ids'] for row in rows],device=device)
    valid = t.tensor([row['valid'] for row in rows],device=device,dtype=t.bool)
    eligible = t.tensor([row['eligible'] for row in rows],device=device,dtype=t.bool)
    if context.shape[1]!=CONTEXT_SLOTS or not valid[:,CONTEXT_SLOTS:].all():
        raise ValueError('generation uses fixed context and fully valid target slots')
    if eligible[:,:CONTEXT_SLOTS].any() or not eligible[:,CONTEXT_SLOTS:].all():
        raise ValueError('only the fixed target region can be generated')
    conditioning = t.cat((context,t.full((len(rows),TARGET_SLOTS),MASK_ID,device=device,dtype=t.long)),dim=1)
    return context,conditioning,valid,eligible

@t.no_grad()
def generate_text_examples(model, rows, tokenizer, *, kind, seed: int = 0,
                           sampler='confidence', steps: int = 16, temperatures=(0.,0.),
                           block_size=None, batch_size: int = 32, trace_ids=()):
    """Generate from questions alone and score the actual decoded output afterwards."""
    device = next(model.parameters()).device
    generator = t.Generator(device=device).manual_seed(seed)
    measured = []; traces = []; calls = 0
    was_training = model.training;model.eval()
    try:
        for start in range(0,len(rows),batch_size):
            batch = rows[start:start+batch_size]
            context,conditioning,valid,eligible = model_inputs_from_context(batch,device)
            capture = any(row['id'] in trace_ids for row in batch)
            if kind=='autoregressive':
                generated,lengths,records = sample_autoregressive(model,context,valid[:,:CONTEXT_SLOTS],
                    output_length=TARGET_SLOTS,mask_id=MASK_ID,eos_id=EOS_ID,pad_id=PAD_ID,
                    temperature=temperatures[0],generator=generator,record_trace=capture)
                states = None
            elif kind=='diffusion':
                def model_fn(tokens,p_t):return model(tokens,valid,causal=False)[0]
                full,states,records = sample_text_diffusion(model_fn,conditioning,eligible,MASK_ID,
                    steps=steps,sampler=sampler,temperatures=temperatures,block_size=block_size,
                    generator=generator,record_trace=capture)
                generated = full[:,CONTEXT_SLOTS:]
            else:
                raise ValueError('choose autoregressive or diffusion')
            calls += len(records)
            for index,row in enumerate(batch):
                outcome = score_generated_text(row,generated[index].tolist(),tokenizer)
                measured.append(outcome)
                if row['id'] in trace_ids:
                    trace = {'id':row['id'],'kind':kind,'outcome':outcome,'prompt':row['prompt']}
                    if states is not None:
                        trace['states'] = states[:,index,CONTEXT_SLOTS:].tolist()
                        trace['stable_commitment'] = stable_token_commitment(states,MASK_ID)[index,CONTEXT_SLOTS:].tolist()
                    trace['steps'] = [{key:(value[index].tolist() if key in {'entropy','masked_before','active'}
                        else value.tolist() if isinstance(value,t.Tensor) else value)
                        for key,value in record.items()} for record in records]
                    traces.append(trace)
    finally:
        model.train(was_training)
    return {'rows':measured,'summary':summarize_generated_rows(measured,rows),'traces':traces,
            'total_batch_forward_calls':calls,'batch_size':batch_size,'seed':seed,'kind':kind,
            'sampler':sampler if kind=='diffusion' else 'cached AR','steps':steps if kind=='diffusion' else None,
            'temperatures':list(temperatures),'block_size':block_size}

if MAIN:
    evaluation_checks.test_generation_inputs_ignore_answers_and_target_padding(model_inputs_from_context)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - measure generation cost fairly

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Time the same fixed batch after two warmups and keep five repetitions.
Synchronize CUDA immediately before and after each measured call. Require
identical seeded output tokens and workload on every repetition. Exclude model
loading, training, string decoding and trajectory/entropy storage. Return
latencies alongside actual forward calls, input tokens, batch size and output
slots. AR uses the tested KV cache and diffusion recomputes its bidirectional context.

`generate_fn()` returns the output tensor and one minimal record per forward call. Return a dictionary with
`seconds` (all measured durations), `median_seconds`, `warmups`, `repeats`, `forward_calls`, `input_tokens`,
`batch_size`, `output_slots` per example, `cuda_synchronized` and `trajectory_storage`. Report work per batch,
excluding warmups and without multiplying it by the repeat count.

<details><summary>Help — work through the shapes</summary>

A zero-argument generation closure should recreate its seeded generator
on every call. Compare its output tensor and minimal records. Parallel token
updates alone do not establish a latency advantage over cached AR.

</details>

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Fixed-output timing, workload counts and trace-overhead rejection passed!</pre>

</details>

<details><summary>Worked formulation</summary>

```python
def measure_generation_latency(generate_fn, *, device, repeats: int = 5, warmups: int = 2):
    """Time identical fixed batches with GPU synchronization and trace storage off.

    The supplied zero-argument function must recreate its seeded generator for
    every call. It returns (generated_tokens, minimal_records). Model loading,
    training and decoding to strings are outside this timer. Actual forward
    calls and input-token counts accompany latency; parallel token generation
    alone is not a speed claim.
    """
    device = t.device(device)
    if repeats < 1 or warmups < 1:
        raise ValueError('at least one warm-up and one measured repeat are required')
    def sync():
        if device.type=='cuda':t.cuda.synchronize(device)
    reference = None; timings=[]; counts=[]
    for iteration in range(warmups+repeats):
        sync();started=time.perf_counter()
        tokens,records = generate_fn()
        sync();elapsed=time.perf_counter()-started
        if reference is None:reference=tokens.detach().clone()
        elif not t.equal(tokens,reference):raise ValueError('timing repeats changed generated tokens or RNG state')
        if any({'entropy','masked_before','active'} & row.keys() for row in records):
            raise ValueError('disable trajectory/entropy storage in both timing paths')
        if iteration>=warmups:
            timings.append(elapsed)
            counts.append({'forward_calls':len(records),'input_tokens':sum(row['input_tokens'] for row in records)})
    if any(row!=counts[0] for row in counts):
        raise ValueError('timing repeats must perform the same workload')
    return {'seconds':timings,'median_seconds':statistics.median(timings),'warmups':warmups,
            'repeats':repeats,**counts[0],'batch_size':len(reference),'output_slots':reference.shape[-1],
            'cuda_synchronized':device.type=='cuda','trajectory_storage':False}
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def measure_generation_latency(generate_fn, *, device, repeats: int = 5, warmups: int = 2):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Time identical fixed batches with GPU synchronization and trace storage off.

    The supplied zero-argument function must recreate its seeded generator for
    every call. It returns (generated_tokens, minimal_records). Model loading,
    training and decoding to strings are outside this timer. Actual forward
    calls and input-token counts accompany latency; parallel token generation
    alone is not a speed claim.
    """
    device = t.device(device)
    if repeats < 1 or warmups < 1:
        raise ValueError('at least one warm-up and one measured repeat are required')
    def sync():
        if device.type=='cuda':t.cuda.synchronize(device)
    reference = None; timings=[]; counts=[]
    for iteration in range(warmups+repeats):
        sync();started=time.perf_counter()
        tokens,records = generate_fn()
        sync();elapsed=time.perf_counter()-started
        if reference is None:reference=tokens.detach().clone()
        elif not t.equal(tokens,reference):raise ValueError('timing repeats changed generated tokens or RNG state')
        if any({'entropy','masked_before','active'} & row.keys() for row in records):
            raise ValueError('disable trajectory/entropy storage in both timing paths')
        if iteration>=warmups:
            timings.append(elapsed)
            counts.append({'forward_calls':len(records),'input_tokens':sum(row['input_tokens'] for row in records)})
    if any(row!=counts[0] for row in counts):
        raise ValueError('timing repeats must perform the same workload')
    return {'seconds':timings,'median_seconds':statistics.median(timings),'warmups':warmups,
            'repeats':repeats,**counts[0],'batch_size':len(reference),'output_slots':reference.shape[-1],
            'cuda_synchronized':device.type=='cuda','trajectory_storage':False}
    # END SOLUTION

if MAIN:
    evaluation_checks.test_latency_repeats_same_tokens_and_rejects_trace_overhead(measure_generation_latency)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Matched models and measurements
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Part C — matched models, with checkpoints chosen on development data

In Part 2 you built a denoiser that keeps every revealed token and an autoregressive (AR) model that caches
its prefix. Both must write into the same 24 slots. Which one makes better use of the question?

We'll train four conditions per seed, for three seeds. Diffusion and AR each have 203,264 parameters and each
gets a **shuffled supervision** control. For the controls we randomly permute complete answers within each
task. Some answers can stay with their original questions. All twelve fits run 12,000 updates from matched
starting weights and minibatches, saving a checkpoint every 1,000 updates.

**Why choose checkpoints on development data only.** Each model keeps the checkpoint with the lowest loss on a
*development* split: a fixed set of examples, with fixed noise, that the final evaluation never uses. If we picked the
checkpoint that answered the final questions best instead, the final score would partly measure our choice and not the
model. Here it matters more than usual, because the two objectives behave differently: development loss can choose an
early AR checkpoint while diffusion is still improving. So we also report the last-update checkpoints next to the
selected ones, and we decide both rules before looking at any final answer.

We generate the three short-answer tasks and take the stories from a pinned TinyStories revision. The tokenizer
sees training text only. Each tokenized prompt occurs in just one split. Inspect a training row from each task
before starting the fits. Where do you see EOS and padding, and where does the continuation fill all 24 slots?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import gzip

if MAIN:
    from part8_diffusion_language_models import text_plotting

def read_split(directory, split):
    return json.loads((directory / f"{split}.json").read_text())

if MAIN:
    if RUN_TEXT_STUDY:
        data_directory = Path(os.environ.get("ARENA_DIFFUSION_DATA_DIRECTORY", str(output_dir / "data")))
        if not (data_directory / "provenance.json").exists():
            text_data.build_text_data(data_directory)
        tokenizer = Tokenizer.from_file(str(data_directory / "tokenizer.json"))
        train_rows = read_split(data_directory, "train")
        development_rows = read_split(data_directory, "development")
        # The final rows stay on disk until the checkpoints are chosen.
        training = prepare_text_tensors(train_rows, device=device)
        development = prepare_text_tensors(development_rows, device=device)
        display(pd.DataFrame([{"task":task,"training":sum(r["task"]==task for r in train_rows),
            "development":sum(r["task"]==task for r in development_rows),"final":128}
            for task in ("parentheses","arithmetic","qa","story")]))
        for task in ("parentheses","arithmetic","qa","story"):
            row = next(r for r in train_rows if r["task"]==task)
            print(task, "INPUT:", row["prompt"], "TARGET:", tokenizer.decode(row["target_ids"], skip_special_tokens=False))

        diffusion_configs = [dict(name=f"{sampler}-{steps}-greedy", sampler=sampler, steps=steps,
            temperatures=[0.,0.], block_size=None)
            for sampler in ("ancestral","uniform","confidence") for steps in (1,4,8,16)]
        diffusion_configs += [dict(name="confidence-16-annealed", sampler="confidence", steps=16,
            temperatures=[1.,.2], block_size=None),
            dict(name="confidence-16-warm", sampler="confidence", steps=16, temperatures=[.8,.8], block_size=None)]
        diffusion_configs += [dict(name=f"confidence-block{width}-4", sampler="confidence", steps=4,
            temperatures=[0.,0.], block_size=width) for width in (4,8)]
        ar_configs = [dict(name="ar-greedy", temperatures=[0.,0.]),dict(name="ar-warm", temperatures=[.8,.8])]
        study = {"seeds":[0,1,2],"updates":12000,"development_every":1000,
            "batch_size":32,"width":64,"layers":2,"heads":4,"vocabulary":768,"max_length":64,
            "learning_rate":.002,"weight_decay":.01,"gradient_clip":1.,"training_diffusion_steps":16,
            "checkpoint_rule":"earliest minimum of each kind's own fixed development objective",
            "sensitivity_checkpoint":"final update, regardless of development or final quality",
            "primary_diffusion":"ancestral-16-greedy","primary_ar":"ar-greedy",
            "diffusion_configs":diffusion_configs,"ar_configs":ar_configs,
            "modes":["diffusion","diffusion-shuffled","autoregressive","autoregressive-shuffled"],
            "untrained_baselines":["diffusion","autoregressive"],
            "final_examples_per_task":128,"trace_selection":"first two final IDs in source order per task",
            "generation_seed":1000,"timing_seed":990,"timing_batch":"first eight final inputs per task",
            "timing_warmups":2,"timing_repeats":5,"generation_batch_size":32,
            "predictive_entropy_temperature":1.,"confidence_temperature":1.}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">          task  training  development  final
0  parentheses       512          128    128
1   arithmetic       512          128    128
2           qa       512          128    128
3        story      4096          128    128
parentheses INPUT: balance ()()()((() TARGET: ))(()(()))[EOS][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD]
arithmetic INPUT: add 9 + 43 = TARGET: 52[EOS][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD]
qa INPUT: Fay has blue. Dara has black. Ben has white. What color does Fay have? TARGET: blue[EOS][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD][PAD]
story INPUT: One day, a little girl named Lily found a needle in her room. She knew it was difficult to TARGET:  play with it because it was sharp. Lily wanted to share the needle with her mom</pre>

</details>

### Train, keep every checkpoint, and choose on development data

These calls run your training loop. Each seed starts the four conditions from identical weights and minibatch indices;
the shuffled controls change only which target goes with which question. Each model keeps its earliest development
minimum. The figure has separate axes for the diffusion bound and the causal loss, because the two are on different
scales.

**Make a prediction first:** shuffling breaks the systematic link between questions and answers. Will the shuffled
diffusion model's final development objective be higher or lower than the real diffusion model's?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_text_model():
    return TextTransformer(768, width=64, heads=4, layers=2, max_length=64)

if MAIN:
    if RUN_TEXT_STUDY:
        text_fits = []
        selected_checkpoints = []
        t.cuda.reset_peak_memory_stats()
        for training_seed in study["seeds"]:
            for kind, shuffled in (("diffusion",False),("diffusion",True),("autoregressive",False),("autoregressive",True)):
                label = kind + ("-shuffled" if shuffled else "")
                fit_directory = output_dir / "weights" / f"seed{training_seed}-{label}"
                fit_directory.mkdir(parents=True, exist_ok=False)
                def save_checkpoint(step, current_model, history):
                    t.save(current_model.state_dict(), fit_directory / f"checkpoint-{step}.pt")
                    print(training_seed, label, step, "development objective", round(history["development_objective"],5), flush=True)
                trained_model, fit = fit_text_model(make_text_model, training, development,
                    kind=kind, shuffled=shuffled, seed=training_seed, mask_id=MASK_ID,
                    total_steps=16, updates=study["updates"], batch_size=32, learning_rate=.002,
                    weight_decay=.01, development_every=1000, checkpoint_callback=save_checkpoint)
                selected_path = fit_directory / "selected.pt"
                t.save(trained_model.state_dict(), selected_path)
                (fit_directory / "fit.json").write_text(json.dumps(fit,indent=2)+"\n")
                text_fits.append(fit)
                selected_checkpoints.append({"seed":training_seed,"label":label,"selected_step":fit["selected_step"]})
                del trained_model
            same_seed = [f for f in text_fits if f["seed"]==training_seed]
            # A matched comparison: the four conditions of one seed start from the same weights and minibatches.
            assert len({f["initial_parameters_sha256"] for f in same_seed}) == 1
            assert len({f["batch_indices_sha256"] for f in same_seed}) == 1
        text_plotting.plot_training(text_fits, assets_dir)
        selection_summary = pd.DataFrame([
            {"condition": label,
             "selected update (seeds 0, 1, 2)": [f["selected_step"] for f in text_fits if f["kind"] + ("-shuffled" if f["shuffled"] else "") == label],
             "final development objective (mean)": statistics.mean(
                 f["history"][-1]["development_objective"] for f in text_fits
                 if f["kind"] + ("-shuffled" if f["shuffled"] else "") == label)}
            for label in study["modes"]])
        print(selection_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">              condition selected update (seeds 0, 1, 2)  final development objective (mean)
              diffusion           [12000, 12000, 12000]                               1.258
     diffusion-shuffled           [12000, 12000, 12000]                               1.179
         autoregressive              [2000, 3000, 2000]                               1.144
autoregressive-shuffled              [2000, 1000, 2000]                               1.452</pre>

</details>

Which checkpoints do the crosses pick out? Would a lower final development loss tell you which diffusion model
answers questions better?

<details><summary>Answer</summary>

All six diffusion fits reach their lowest measured development objective at update 12,000. The shuffled diffusion
model ends **lower** on average (1.179) than the one trained on matched answers (1.258). Both see many predictable
tokens, including EOS and padding. The loss covers all tasks and target slots, so these curves alone can't tell
us which tokens explain the gap or which model gets more sums right.

The AR models trained on matched answers reach their minima at updates 2,000, 3,000 and 2,000. The shuffled AR
models reach theirs at 2,000, 1,000 and 2,000. All six finish with higher development loss. Keep an eye on how
their generated answers change between the selected and final checkpoints.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature result: accuracy by task and condition

Now load the final rows and generate from every condition. We keep each example's token IDs, decoded words, EOS status
and score, including the malformed ones. The headline table uses the selected checkpoints and greedy token choices.
Diffusion uses 16 ancestral steps, so reveal times can still vary. The figures show all three seeds, the final
checkpoints and the untrained baselines. Compare the diffusion samplers at 1, 4, 8 and 16 steps with their shuffled
controls on the same axes.

**Make a prediction first:** which model will win addition, which will win balanced parentheses, and will either beat
its shuffled control on the color questions?

Some things to keep in mind as you read the results. Addition has one answer. Parentheses can have several valid
completions, so we score grammar, not a match to one reference. QA asks for the queried person's color, so repeating a
common color isn't enough. Confidence or low entropy alone can't make a wrong answer right.

The first table gives the mean and the three seed scores. The second shows **naive pooled intervals for
illustration**. While you read it, count how many distinct questions contributed to each set of 384 scores.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def load_own_text_weights(seed, label, checkpoint):
    kind = label.removesuffix("-shuffled")
    with t.random.fork_rng(devices=[device.index or 0] if device.type=="cuda" else []):
        t.manual_seed(seed)
        model = make_text_model().to(device)
    if checkpoint != "untrained":
        directory = output_dir / "weights" / f"seed{seed}-{label}"
        name = "selected.pt" if checkpoint=="selected" else "checkpoint-12000.pt"
        model.load_state_dict(t.load(directory/name, weights_only=True, map_location=device))
    return model.eval()

if MAIN:
    if RUN_TEXT_STUDY:
        # Only now, with every checkpoint chosen, do we read the final rows.
        final_rows = read_split(data_directory, "final")
        assert not ({r["id"] for r in final_rows} & {r["id"] for r in train_rows+development_rows}), "Final IDs must be disjoint."
        trace_ids = [row["id"] for task in ("parentheses","arithmetic","qa","story")
            for row in [r for r in final_rows if r["task"]==task][:2]]
        text_results = []
        generation_directory = output_dir / "generations"
        generation_directory.mkdir(exist_ok=False)
        for seed in study["seeds"]:
            for label in study["modes"]:
                kind = label.removesuffix("-shuffled")
                for checkpoint in ("selected","endpoint"):
                    model = load_own_text_weights(seed,label,checkpoint)
                    configs = diffusion_configs if kind=="diffusion" else ar_configs
                    if checkpoint=="endpoint":
                        configs = [c for c in configs if c["name"] in {"ancestral-16-greedy","ar-greedy"}]
                    for config in configs:
                        result = generate_text_examples(model,final_rows,tokenizer,kind=kind,seed=1000,
                            sampler=config.get("sampler","ancestral"),steps=config.get("steps",16),
                            temperatures=tuple(config["temperatures"]),block_size=config.get("block_size"),
                            batch_size=32,trace_ids=trace_ids)
                        record = {"seed":seed,"label":label,"kind":kind,"shuffled":label.endswith("-shuffled"),
                            "checkpoint":checkpoint,"config":config,"result":result}
                        text_results.append(record)
                        (generation_directory / f"{seed}-{label}-{checkpoint}-{config['name']}.json").write_text(json.dumps(record)+"\n")
                        print("Final generation",seed,label,checkpoint,config["name"],flush=True)
                    del model
            for kind in study["untrained_baselines"]:
                model = load_own_text_weights(seed,kind,"untrained")
                config = next(c for c in (diffusion_configs if kind=="diffusion" else ar_configs)
                              if c["name"] in {"ancestral-16-greedy","ar-greedy"})
                result = generate_text_examples(model,final_rows,tokenizer,kind=kind,seed=1000,
                    sampler=config.get("sampler","ancestral"),steps=config.get("steps",16),temperatures=(0.,0.),trace_ids=trace_ids)
                record = {"seed":seed,"label":kind,"kind":kind,"shuffled":False,"checkpoint":"untrained","config":config,"result":result}
                text_results.append(record)
                (generation_directory / f"{seed}-{kind}-untrained-{config['name']}.json").write_text(json.dumps(record)+"\n")
                del model
        assert len(text_results)==126, "Keep all 42 generation conditions per seed."
        text_plotting.plot_task_quality(text_results,assets_dir)
        text_plotting.plot_budget_quality(text_results,assets_dir)
        text_plotting.plot_temperature_blocks(text_results,assets_dir)
        text_plotting.plot_generation_gallery(final_rows,text_results,assets_dir,task="arithmetic",count=3,
            name="diffusion_text_arithmetic_gallery.png")

if MAIN:
    if RUN_TEXT_STUDY:
        # The headline numbers, computed from your own generations: selected checkpoints, greedy decoding.
        headline_rows = text_plotting.baseline_rows(text_results)
        headline = {
            task: {
                label: [text_plotting.metric(r["result"], task) for r in headline_rows if r["label"] == label]
                for label in ("diffusion", "diffusion-shuffled", "autoregressive", "autoregressive-shuffled")
            }
            for task in text_plotting.TASKS
        }
        print(f"{'task':<12}" + "".join(f"{label:>26}" for label in headline["arithmetic"]))
        for task, by_label in headline.items():
            cells = [f"{statistics.mean(v):.1%} " + "(" + ", ".join(f"{x:.0%}" for x in v) + ")" for v in by_label.values()]
            print(f"{task:<12}" + "".join(f"{c:>26}" for c in cells))

        # 95% bootstrap intervals: resample each condition's 3 x 128 final examples with replacement.
        def example_successes(rows, task):
            field = "grammar_valid" if task == "parentheses" else "exact_answer"
            return [float(row[field]) for r in rows for row in r["result"]["rows"] if row["task"] == task]

        boot_rng = random.Random(0)
        print(f"\n{'task':<12}" + "".join(f"{label:>26}" for label in headline["arithmetic"]))
        for task in text_plotting.TASKS:
            cells = []
            for label in headline[task]:
                successes = example_successes([r for r in headline_rows if r["label"] == label], task)
                means = sorted(
                    statistics.fmean(boot_rng.choices(successes, k=len(successes))) for _ in range(2000)
                )
                cells.append(f"[{means[50]:.1%}, {means[1949]:.1%}]")
            print(f"{task:<12}" + "".join(f"{c:>26}" for c in cells))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Interpret the whole task matrix

Look at the first and third additions in the gallery. Can one correct answer tell you which model used the
operands? Now compare each model with its shuffled control on all 128 questions per task.

<details><summary>Expected output</summary>

The first table gives each mean and the scores for seeds 0, 1 and 2. The second shows what happens if you
pool all 384 scores as though they were independent.

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">task                         diffusion        diffusion-shuffled            autoregressive   autoregressive-shuffled
arithmetic       68.5% (84%, 56%, 66%)         1.8% (2%, 2%, 2%)       13.8% (9%, 25%, 7%)         2.9% (2%, 2%, 5%)
parentheses      17.4% (14%, 19%, 20%)         3.6% (8%, 0%, 3%)     47.4% (54%, 43%, 45%)         4.7% (4%, 9%, 2%)
qa               26.0% (29%, 28%, 21%)      10.9% (12%, 12%, 9%)     29.2% (32%, 29%, 27%)       10.9% (9%, 9%, 15%)

task                         diffusion        diffusion-shuffled            autoregressive   autoregressive-shuffled
arithmetic              [64.1%, 72.9%]              [0.8%, 3.1%]            [10.7%, 17.4%]              [1.3%, 4.7%]
parentheses             [13.8%, 21.1%]              [1.8%, 5.5%]            [42.4%, 52.3%]              [2.6%, 6.8%]
qa                      [21.6%, 30.5%]             [7.8%, 14.3%]            [24.5%, 33.9%]             [7.8%, 14.1%]</pre>

</details>

<details><summary>Answer</summary>

For `add 6 + 45 =` only diffusion gets `51`. For `add 20 + 33 =` both diffusion models get `53`, including the
shuffled control. All four miss `add 24 + 5 =`. These are three examples from seed 0.

Across all questions and seeds, diffusion gets **68.5%** on addition, against **1.8%** with shuffled supervision.
AR gets **13.8%** against **2.9%**. The order reverses on parentheses. AR produces valid completions **47.4%** of
the time and diffusion **17.4%**, with both shuffled controls below 5%. On color questions both beat their controls
(10.9% each), with diffusion at **26.0%** and AR at **29.2%**.

</details>

Why might you hesitate to draw a conclusion about that last gap from the second table?

<details><summary>Answer</summary>

For each condition we pool 384 scores, draw 384 with replacement 2,000 times and take the middle 95% of the
means. Each of the 128 questions appears three times, once per seed, and both methods see the same questions.
Pooling ignores that structure. Overlap between two separate intervals can't establish a tie.

To estimate uncertainty over questions for these fitted models, take the difference between methods on each
question, average over seeds and draw 128 question IDs with replacement for each bootstrap mean. A claim of
equivalence would also need a margin chosen in advance. Keep the seed results in view too. Diffusion's addition
scores range from 56% to 84%.

</details>

<details><summary>Try it yourself - a paired interval for the QA difference</summary>

After Part 3, run this on your generated answers. Each draw keeps both methods and all three seeds together.
A positive difference favors diffusion. The interval describes variation over questions with these fits held fixed.

```python
qa = {
    (run["label"], run["seed"], row["id"]): int(row["exact_answer"])
    for run in headline_rows
    for row in run["result"]["rows"] if row["task"] == "qa"
}
gaps = [
    statistics.fmean(qa["diffusion", seed, row["id"]] - qa["autoregressive", seed, row["id"]]
                     for seed in study["seeds"])
    for row in final_rows if row["task"] == "qa"
]
rng = random.Random(0)
means = sorted(statistics.fmean(rng.choices(gaps, k=len(gaps))) for _ in range(2000))
print(f"Diffusion minus AR {statistics.fmean(gaps):+.2%}, paired 95% interval [{means[50]:+.2%}, {means[1949]:+.2%}]")
```

On these generations the difference is −3.12 percentage points. The paired interval runs from −9.11 to +2.86
points. Either model could have the advantage on new questions drawn the same way.

</details>

<details><summary>Go deeper</summary>

[0.7 Foundations Toolkit, Part
5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds
the bootstrap step by step.
</details>

### What changed when we gave the models more calls or more training?

<details><summary>Answer</summary>

With greedy token choices, all three samplers start at 66.7% addition accuracy with one call. The ancestral
sampler reaches 68.5% with 16 calls. Uniform decoding gets 68.0% with four calls and 67.7% with 16. The gain
from extra calls depends on the task. For parentheses, confidence decoding rises from 7.3% to 22.4% between
one and 16 calls.

Check the labels on the block panel. With four steps per block, width four costs 24 full-sequence calls
and width eight costs 12. Changing the width also changes the amount of work.

Now compare the solid and pale AR bars. At update 12,000, mean addition accuracy reaches 36.2%, up from 13.8%
at the selected checkpoints, even though development loss rose for every seed. Diffusion's selected and final
checkpoints coincide. The size of the gap depends on the checkpoint rule, even at matched model size.

</details>

### Watch one fixed question all the way through

Here we compare two diffusion models from seed 0, one trained on matched answers and one on shuffled
answers. We use the first final QA example in source order regardless of how they score.
Every target slot remains in the diagram. The initial all-MASK row
is state zero. The entropy curve averages **only still-masked slots** before
each call, using the untempered predictive distribution. The commitment panel
does not use the reference answer: even a confidently wrong token commits.
Gray trajectory cells are MASK; blue cells match the final emitted token,
including wrong answers.

**Make a prediction first:** if the entropy curve gets close to zero by the end, does that mean the model got
Cleo's color right?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_TEXT_STUDY:
        fixed_qa_id = next(r["id"] for r in final_rows if r["task"]=="qa")
        def primary_trace(label, example_id):
            run = next(r for r in text_results if r["seed"]==0 and r["label"]==label
                and r["checkpoint"]=="selected" and r["config"]["name"]=="ancestral-16-greedy")
            return next(r for r in run["result"]["traces"] if r["id"]==example_id)
        qa_trace = primary_trace("diffusion",fixed_qa_id)
        qa_control_trace = primary_trace("diffusion-shuffled",fixed_qa_id)
        print("Input:",qa_trace["prompt"])
        print("Reference:",next(r["answer"] for r in final_rows if r["id"]==fixed_qa_id))
        text_plotting.plot_trajectory_pair(qa_trace,qa_control_trace,tokenizer,assets_dir)
        text_plotting.plot_commitment(qa_trace,qa_control_trace,assets_dir)
        text_plotting.plot_generation_gallery(final_rows,text_results,assets_dir)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
When does each model commit to a wrong first letter? Read the first slot of each trajectory, then check
what the entropy curve averages.

<details><summary>Answer</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Input: Fay has gold. Dara has white. Cleo has yellow. What color does Cleo have?
Reference: yellow</pre>

Cleo has yellow. The model trained on matched answers emits `gold`, Fay's color, and the shuffled control emits
`pink`. By state 4 the first model has already fixed `g` in slot 0. The control fixes `p` in state 1. Neither
sampler can revise that slot. Falling entropy over the remaining masks tells us little about the correctness of
a digit or letter that has already left the average.

Look at the first story below the curves, too. The model can produce familiar words while repeating `a big`.
The gallery shows examples of continuations, with no score for matching a single reference story.

</details>

### Measure actual cost on the same batch

Use the first eight final examples of each task, a batch of 32 with the same
24 output slots. Stories generally use all slots; early EOS is still retained
for individual closed-task rows. AR may finish a batch early only if every row
has ended. Diffusion recomputes the full 64-position input at every call;
cached AR pays for one context prefill and then one new token at a time.

The timer excludes string decoding and figure storage for both methods. It records five synchronized repetitions
after two warmups. Each point pairs the median time for that mixed batch with accuracy on all 128 final additions
for the same model and sampler.

**Make a prediction first:** look only at the models trained on matched answers. Will the slowest
16-call diffusion median beat the fastest cached AR median on this batch? Write down your guess.
The crosses in the figure are shuffled controls. Leave them out of this comparison.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_TEXT_STUDY:
        timing_rows = [row for task in ("parentheses","arithmetic","qa","story")
            for row in [r for r in final_rows if r["task"]==task][:8]]
        timing_context,timing_conditioning,timing_valid,timing_eligible = model_inputs_from_context(timing_rows,device)
        text_timings = []
        for seed in study["seeds"]:
            for label in study["modes"]:
                kind = label.removesuffix("-shuffled")
                model = load_own_text_weights(seed,label,"selected")
                configs = [c for c in (diffusion_configs if kind=="diffusion" else ar_configs)
                    if c["temperatures"]==[0.,0.] and c.get("block_size") is None]
                for config in configs:
                    def generate_for_timing():
                        generator = t.Generator(device=device).manual_seed(990)
                        if kind=="autoregressive":
                            tokens,lengths,records = sample_autoregressive(model,timing_context,timing_valid[:,:CONTEXT_SLOTS],
                                output_length=TARGET_SLOTS,mask_id=MASK_ID,eos_id=EOS_ID,pad_id=PAD_ID,
                                temperature=0.,use_cache=True,generator=generator,record_trace=False)
                        else:
                            def model_fn(tokens,p):return model(tokens,timing_valid,causal=False)[0]
                            full,states,records = sample_text_diffusion(model_fn,timing_conditioning,timing_eligible,MASK_ID,
                                steps=config["steps"],sampler=config["sampler"],temperatures=(0.,0.),
                                generator=generator,record_trace=False)
                            tokens = full[:,CONTEXT_SLOTS:]
                        return tokens,records
                    measurement = measure_generation_latency(generate_for_timing,device=device,warmups=2,repeats=5)
                    text_timings.append({"seed":seed,"label":label,"config":config["name"],"measurement":measurement})
                del model
        assert len(text_timings)==78, "Keep all three seeds, both supervision conditions, twelve diffusion budgets and cached AR."
        ar_ms = [1000 * r["measurement"]["median_seconds"] for r in text_timings
                 if r["label"] == "autoregressive"]
        diffusion_ms = [1000 * r["measurement"]["median_seconds"] for r in text_timings
                        if r["label"] == "diffusion" and r["measurement"]["forward_calls"] == 16]
        assert len(ar_ms) == 3 and len(diffusion_ms) == 9
        print(f"Matched models, batch of 32. Fastest cached AR median: {min(ar_ms):.2f} ms.")
        print(f"Slowest 16-call diffusion median: {max(diffusion_ms):.2f} ms.")
        print("Did every 16-call median beat every cached AR median?", max(diffusion_ms) < min(ar_ms))
        text_plotting.plot_cost_quality(text_results,text_timings,assets_dir)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Compare the points at 16 and 24 calls. Why do the clusters look different on the time axis?

<details><summary>Answer</summary>

Read the two printed times from your run. The answer can flip. In one run, the three cached AR medians
were about 18–19 ms, and one 16-call ancestral diffusion point took about 21 ms. In a repeat, the 16-call
points clustered around 8–9 ms and the AR points around 15–16 ms. These are approximate readings from
the two plots. The number of calls stayed the same.

Each diffusion call reads all 64 positions. Cached AR used 24 calls on this batch, but after prefill each
call reads just one new token per sequence. Shorten every answer and even the AR call count could fall.
Before predicting what happens on a new GPU or batch, which measurement would you repeat?

</details>

## Try It Yourself — change Ada's color

Change `play_color` and rerun. The prompt itself changes while other facts and
the queried person remain fixed. Compare the trained diffusion model with its
shuffled-supervision control and causal baseline. A changed output alone is
not success: both members should answer their own input correctly. This
two-example play is a microscope, not an additional held-out performance estimate.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_TEXT_STUDY:
        play_color = "blue"  # choose a different color from Ada's original red
        play_facts = {"Ada":"red","Ben":"green","Cleo":"gold"}
        play_examples = []
        for index,color in enumerate(("red",play_color)):
            facts = {**play_facts,"Ada":color}
            question = " ".join(f"{person} has {value}." for person,value in facts.items()) + " What color does Ada have?"
            play_examples.append({"id":f"play-qa-{index}","split":"play","task":"qa", "prompt":question,
                "answer":color,"facts":facts,"query":"Ada"})
        encoded_play = text_data.encode_examples({"play":play_examples},{"play":[]},tokenizer)["play"]
        play_results = []
        for label in ("diffusion","diffusion-shuffled","autoregressive"):
            kind = label.removesuffix("-shuffled")
            model = load_own_text_weights(0,label,"selected")
            result = generate_text_examples(model,encoded_play,tokenizer,kind=kind,sampler="ancestral",steps=16,
                temperatures=(0.,0.),trace_ids=[r["id"] for r in encoded_play])
            play_results.append({"play":"fact edit","label":label,"result":result})
            del model
        display(pd.DataFrame([{"model":r["label"],"input":encoded_play[i]["prompt"],"expected":encoded_play[i]["answer"],
            "generated":outcome["text"],"correct":outcome["exact_answer"]}
            for r in play_results for i,outcome in enumerate(r["result"]["rows"])]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which models followed Ada's color through both prompts?

<details><summary>Answer</summary>

At the default settings all three say `red` on the original prompt. After the change, diffusion answers `green`,
its shuffled control answers `black` and AR answers `blue`. Only AR gets both right for this pair.

</details>

## Try It Yourself — change the reveal schedule on fixed weights

Choose a step count, temperature pair and block width. The number of calls is
`steps × ceil(24 / block_width)` when block generation is enabled, so fewer
steps per block need not mean less work. Compare against the matched shuffled
model and inspect both actual strings and token decisions. Previously completed
blocks stay fixed. How many calls remain after the first block has already settled both digits?

<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">diffusion input add 21 + 18 = output 49 correct False calls 12
diffusion-shuffled input add 21 + 18 = output 52 correct False calls 12</pre>

The answer is `39`. With the default width of eight, both samplers have fixed their two digits by call 4.
The next eight calls can fill the rest of the window, but they can't change either answer.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_TEXT_STUDY:
        play_steps = 4
        play_sampler = "confidence"  # also ancestral / uniform
        play_temperatures = (1.,.2)
        play_block_size = 8  # None means all 24 target slots together
        play_input = [next(r for r in development_rows if r["task"]=="arithmetic")]
        schedule_results = []
        for label in ("diffusion","diffusion-shuffled"):
            model = load_own_text_weights(0,label,"selected")
            result = generate_text_examples(model,play_input,tokenizer,kind="diffusion",seed=17,sampler=play_sampler,
                steps=play_steps,temperatures=play_temperatures,block_size=play_block_size,trace_ids=[play_input[0]["id"]])
            schedule_results.append(result)
            play_results.append({"play":"schedule edit","label":label,"result":result})
            print(label, "input",play_input[0]["prompt"],"output",result["rows"][0]["text"],
                "correct",result["rows"][0]["exact_answer"],"calls",result["total_batch_forward_calls"])
            del model
        text_plotting.plot_trajectory_pair(schedule_results[0]["traces"][0],schedule_results[1]["traces"][0],
            tokenizer,assets_dir,name="diffusion_text_schedule_play.png")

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
You've built a diffusion sampler, tested which hidden-state edits survive, and trained diffusion and
autoregressive models against shuffled controls. Use those results to predict five new comparisons. Some reuse a run you already know as a control.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding:
if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a
failure. It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is
off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result
   from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** Q1 takes one word. For Q2 through Q5, give the letter of the interval you expect. Each question
earns full points for a correct answer and zero otherwise. The 16 points are for you. Nothing is saved or sent.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

Questions 3 and 4 use the Part 3 models, so they need the GPU run; on a CPU, answer them anyway and skip their reveals.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. One prefix through the copy model &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** With confidence remasking, our copy model reconstructed all 20 held-out sequences. Check your own exact match before predicting.

**This question changes.** You give it the prefix `(0, 9)`.

```diff
- conditional_diffusion_sample(main_model, heldout_tokens, schedule)
+ conditional_diffusion_sample(main_model, t.tensor([[0, 9, 0, 0, 9, 9]], device=device), schedule)
```

Is the output exactly `[0, 9, 0, 0, 9, 9]`? Answer `yes` or `no`.

## Q2. Fewer reverse steps &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The copy model was trained and sampled with 6 reverse steps.

**This question changes.** You sample the same trained model with only 3 reverse steps (a 3-step schedule with the
same end points), on the 20 held-out prefixes.

```diff
- schedule = linear_mask_schedule(6, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)
+ schedule_3 = linear_mask_schedule(3, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)
```

The exact-match rate is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.8 | 0.8 to 0.95 | 0.95 to 1 (not all) | all 20 (1.00) |

## Q3. Block width at 8 steps per block &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Your temperature and block panel used confidence decoding with 4 steps per block, at block widths 4 and 8.

**This question changes.** You give every block 8 steps instead, and compare widths 4 (A), 8 (B) and 24, the whole
answer window at once (C). The number is diffusion's exact addition accuracy on the 128 final questions, averaged over
seeds 0, 1 and 2 (selected checkpoints, greedy). C is the whole-window `confidence-8-greedy` run you met in
Part 3. A and B let us ask whether making each block smaller helps at this step count.

```diff
- generate_text_examples(model, final_rows, tokenizer, kind="diffusion", sampler="confidence", steps=4, block_size=width, ...)
+ generate_text_examples(model, arithmetic_rows, tokenizer, kind="diffusion", sampler="confidence", steps=8, block_size=width, ...)
#   A: width 4   B: width 8   C: width 24 (block_size=None)
```

**How far apart are the best and worst widths?** First average accuracy over the three seeds for each width.
Subtract the lowest mean from the highest and express the gap in percentage points. For example, 75% versus
63% gives a gap of 12 points.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 3 | 3 to 10 | 10 to 20 | 20 or more |

In your reason, rank A, B and C by mean accuracy, lowest first. Use `=` for differences within three percentage
points. What would let the widest block compete with the narrowest one?

## Q4. Sums the model never saw &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** Every training sum had two operands below 50, so every answer was at most 98.

**This question changes.** You ask the diffusion models 128 new questions whose operands are both between 50 and 99, so every answer has three digits.
Go back to the selected checkpoints and the 16-step ancestral sampler from the signature table. Use greedy token
choices, a whole answer window and sampling seed 1000 for both sets of problems.

```diff
- final_rows  # "add 17 + 24 =" with operands 0 to 49
+ quiz_sums   # "add 73 + 58 =" with operands 50 to 99
```

Diffusion's exact accuracy, averaged over seeds 0, 1 and 2, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 2% | 2% to 10% | 10% to 30% | 30% to 60% | 60% or more |

## Q5. The copier under uniform remasking &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** With confidence remasking, the hand-built copier decided position 5 at reverse step 0, the last
step, because it was the least confident position.

**This question changes.** You rerun the patching study on the copier with **uniform** remasking: the slots to remask
are chosen at random. At each step hide as many slots as confidence remasking would hide at that step.

```diff
- patching_study(copier, heldout_tokens, run_b, schedule)
+ patching_study(copier, heldout_tokens, run_b, schedule, remask="uniform", seed=0)
```

Predict the recorded GPU run with seed 0. CPU draws can differ at the same seed. Which interval contains the
mean decision step of position 5 over the 20 held-out pairs?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.9 | 0.9 to 2 | 2 to 3 | 3 or more |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "yes" or "no"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # "a" to "e"
    "Q4": "",  # "a" to "e"
    "Q5": "",  # "a" to "e"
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
        "Q1": Word("yes", points=2, choices=("yes", "no")),
        "Q2": Interval("e", points=3),
        "Q3": Interval("b", points=3),
        "Q4": Interval("a", points=4),
        "Q5": Interval("c", points=4),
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
<summary>Reveal - Q1: one prefix through the copy model</summary>

| prefix | output |
| --- | --- |
| (0, 9) | `[0, 9, 0, 0, 9, 9]` |

**Answer: yes.** The model copies it exactly.

**The mental model.** Our copy model reconstructed every held-out sequence (exact match 1.00 against 0.00 for the
shuffled-label control), and `(0, 9)` is one of the 80 training prefixes. A copy rule learned well enough to
generalize to unseen prefixes has no reason to fail on a seen one.

If you chose no, you may have expected late reveals to be unreliable. The model still has the full prefix
available at the last step, when a single patch can change its answer.
</details>

<details>
<summary>Reveal - Q2: fewer reverse steps</summary>

| reverse steps | exact match on the 20 held-out prefixes |
| --- | --- |
| 6 (our run) | 1.00 |
| 3 | 1.00 |
| 1 | 1.00 |

**Answer: e.** With 3 steps every held-out sequence is still exact, and even with a single step, which predicts all
four suffix tokens at once from a fully masked suffix. A second copy model (seed 3, in the next cell) does the same.

**The mental model.** Only a last-step patch changed the trained model's final answer in our study. Each suffix
digit can be recovered from the prefix alone. The one-step run tests that possibility directly and succeeds on
all 20 examples. It leaves open how the model uses visible digits when more steps are available.

If you chose a lower interval, you may have assumed that each reveal was needed for the next one. Try tracing
which prefix digit supplies each suffix position.
</details>

<details>
<summary>Reveal - Q3: block width at 8 steps per block</summary>

| run | addition accuracy, seeds 0, 1, 2 | mean |
| --- | --- | --- |
| A: width 4 | 85.9%, 57.0%, 64.8% | 69.3% |
| B: width 8 | 85.2%, 57.8%, 65.6% | 69.5% |
| C: width 24 | 78.9%, 57.0%, 68.0% | 68.0% |

**Answer: b.** Over 384 predictions per width (128 problems at each of three seeds), B gets 267 right and C
gets 261 right. The gap is $100 \times 6/384$, about 1.56 percentage points. All three tie under the
three-point rule, `A = B = C`. The 384 predictions reuse the same problems across seeds.

**The mental model.** In the signature table, diffusion scored 68.5% on addition with 16 steps over the whole window.
Here the answer is at most 98. Even with a separate token for each digit, two digits and EOS fit inside the first
four slots. Each width gives that first block eight passes. Try longer answers before generalising this tie. Notice that the seeds differ by far more (57% to 86%) than the widths do:
the training seed matters more than the sampler here.

If you chose c or higher, check which difference you took. Seed 0 alone gives A a seven-point lead over C.
On seed 2 the order reverses. Averaging the three gaps between each seed's best and worst widths would let
you choose a different width after seeing each result.
</details>

<details>
<summary>Reveal - Q4: sums the model never saw</summary>

| run | exact accuracy, seeds 0, 1, 2 | mean |
| --- | --- | --- |
| operands 0 to 49 (final rows) | 84%, 56%, 66% | 68.5% |
| operands 50 to 99 (this question) | 0.0%, 0.0%, 0.0% | 0.0% |

Seed 0's first answers: `add 76 + 76 =` → `83`, `add 62 + 67 =` → `59`, `add 82 + 67 =` → `99`.

**Answer: a.** All 384 answers are wrong. The examples above have two digits. The accuracy table alone can't tell
you how often the model tried a third digit.

**The mental model.** Every training sum had at most two digits. Every test sum here needs three. We changed both
the operand range and the answer length. The shuffled control showed that the model uses the question. To probe
the boundary, compare 49 + 50 with 50 + 50. Try 51 + 50 as well. What else changes across these three questions?

If you chose b or higher, you credited the model with carrying. Nothing in the lesson tested that.
</details>

<details>
<summary>Reveal - Q5: the copier under uniform remasking</summary>

| model | mean decision step of position 5, seeds 0, 1, 2 |
| --- | --- |
| hand-built copier, confidence remasking (your run) | 0.00 |
| hand-built copier, uniform remasking | 1.45, 1.10, 1.00 |
| your trained model, uniform remasking (seed 0 only) | 0.00 |

**Answer: c** (seed 0: 1.45). The table uses the GPU run. A CPU generator can pick different slots at the same seed.

**The mental model.** The copier keeps whatever stays visible, so its decision step is the step from which a token
stays revealed. Under confidence remasking, position 5 was always the least confident, so it waited for the last step.
Under uniform remasking every slot has the same chance, and position 5 is no longer last in line. But uniform
remasking can also re-mask a token that is already showing, and then the copier re-derives it from the prefix. So a
token is decided only from its *last* reveal, which pulls the mean down to about 1, well below the middle of the
schedule. Your trained model stays at 0, as it did with confidence remasking.

If you chose d or e, you forgot that uniform remasking can hide a token again. If you chose a, you carried over the
confidence order, which uniform remasking ignores.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this quiz tested

- **One pass can suffice for copying** (Q2, Q5). The trained model reconstructed every held-out sequence in one
  reverse step. Under uniform remasking, only a step-0 patch changed its final answer in our run.
- **A model that trusts its revealed tokens is decided by its schedule** (Q5): the hand-built copier's decision step for
  position 5 follows the random reveal order, not a fixed rank.
- **What diffusion learned about addition is narrow** (Q3, Q4): how the answer window is revealed matters for addition,
  and sums outside the training range are another task altogether.

## Try it yourself - reproduce one result

Train a fresh copy model with another seed and check Q2's answer for it: does it also reconstruct every held-out sequence from a single reverse step?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_COPY_WARMUP:
        t.manual_seed(3)
        seed3_model = TinyConditionalDiffusionLM().to(device)
        train_tiny_diffusion_model(seed3_model, train_tokens, schedule, seed=3)
        with t.inference_mode():
            for steps in (6, 3, 1):
                one_schedule = linear_mask_schedule(steps, mask_token_id=10, min_mask_prob=0.25 if steps > 1 else 1.0)
                sampled, *_ = conditional_diffusion_sample(seed3_model, heldout_tokens, one_schedule)
                print(f"seed 3, {steps} reverse steps: exact match {sampled.eq(heldout_tokens).all(1).float().mean().item():.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

The next cell reruns the quiz experiments and checks the answers against the written key. With the models
already trained it took a few seconds in our two CUDA runs. On a CPU you can run the copy tasks. The text study
needs CUDA, and Q5 asks for the recorded GPU draw. Numerical-only mode skips both studies. You can still read
the saved results above.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def letter(value: float, edges: list[float]) -> str:
    """Which of five intervals a-e a value falls in, for four ascending edges."""
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES_Q2 = [0.5, 0.8, 0.95, 1.0]
EDGES_Q3 = [0.5, 3.0, 10.0, 20.0]  # percentage points
EDGES_Q4 = [0.02, 0.10, 0.30, 0.60]
EDGES_Q5 = [0.5, 0.9, 2.0, 3.0]

if MAIN:
    if RUN_COPY_WARMUP:
        with t.inference_mode():
            q1_target = t.tensor([[0, 9, 0, 0, 9, 9]], device=device)
            q1_output, *_ = conditional_diffusion_sample(main_model, q1_target, schedule)
            q1 = "yes" if bool(q1_output.eq(q1_target).all()) else "no"
            schedule_3 = linear_mask_schedule(3, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)
            q2_output, *_ = conditional_diffusion_sample(main_model, heldout_tokens, schedule_3)
            q2 = q2_output.eq(heldout_tokens).all(1).sum().item() / len(heldout_tokens)
            q2_one_step, *_ = conditional_diffusion_sample(
                main_model, heldout_tokens, linear_mask_schedule(1, mask_token_id=10, min_mask_prob=1.0)
            )
        q5_runs = [
            patching_study(copier, heldout_tokens, run_b, schedule, remask="uniform", seed=seed)["decision_step"][:, 3]
            .sum().item() / len(heldout_tokens)
            for seed in (0, 1, 2)
        ]
        q5 = q5_runs[0]
        q5_trained = patching_study(main_model, heldout_tokens, run_b, schedule, remask="uniform", seed=0)
        print(f"Q1: output for prefix (0, 9): {q1_output[0].tolist()} -> {q1}")
        print(f"Q2: exact match with 3 reverse steps: {q2:.2f}  (with 1 step: "
              f"{q2_one_step.eq(heldout_tokens).all(1).float().mean().item():.2f})")
        print(f"Q5: copier, uniform remasking, position 5, mean decision step, seeds 0, 1, 2: "
              f"{[round(x, 2) for x in q5_runs]}")
        print(f"    your trained model, uniform remasking, mean decision step by position: "
              f"{q5_trained['decision_step'].float().mean(0).tolist()}")
        assert q1 == quiz.questions["Q1"].key, "Q1 key has drifted"
        assert letter(q2, EDGES_Q2) == quiz.questions["Q2"].key, "Q2 key has drifted"
        if device.type == "cuda":
            assert letter(q5, EDGES_Q5) == quiz.questions["Q5"].key, "Q5 key has drifted"
        else:
            print("Q5 shows your CPU draw. The key uses the GPU draw, so Q5 was not checked.")

    if RUN_TEXT_STUDY:
        arithmetic_rows = [r for r in final_rows if r["task"] == "arithmetic"]
        quiz_pairs = random.Random(7).sample([(a, b) for a in range(50, 100) for b in range(50, 100)], 128)
        quiz_sums = text_data.encode_examples({"quiz": [
            {"id": f"quiz-sum-{i}", "split": "quiz", "task": "arithmetic", "prompt": f"add {a} + {b} =",
             "answer": str(a + b), "operands": [a, b]} for i, (a, b) in enumerate(quiz_pairs)
        ]}, {"quiz": []}, tokenizer)["quiz"]
        q3_runs = {label: [] for label in "ABC"}
        q4_runs = []
        for seed in study["seeds"]:
            model = load_own_text_weights(seed, "diffusion", "selected")
            for label, width in zip("ABC", (4, 8, None)):
                result = generate_text_examples(model, arithmetic_rows, tokenizer, kind="diffusion", seed=1000,
                    sampler="confidence", steps=8, temperatures=(0., 0.), block_size=width, batch_size=32)
                q3_runs[label].append(text_plotting.metric(result, "arithmetic"))
            result = generate_text_examples(model, quiz_sums, tokenizer, kind="diffusion", seed=1000,
                sampler="ancestral", steps=16, temperatures=(0., 0.), batch_size=32)
            q4_runs.append(text_plotting.metric(result, "arithmetic"))
            if seed == 0:
                q4_examples = [(quiz_sums[i]["prompt"], row["text"]) for i, row in enumerate(result["rows"][:5])]
            del model
        q3 = {label: statistics.mean(values) for label, values in q3_runs.items()}
        q4 = statistics.mean(q4_runs)
        for label, width in zip("ABC", ("4", "8", "24")):
            print(f"Q3 {label}: width {width:>2}, 8 steps per block, seeds 0, 1, 2: "
                  f"{[f'{x:.1%}' for x in q3_runs[label]]}  mean {q3[label]:.1%}")
        print(f"Q4: operands 50 to 99, seeds 0, 1, 2: {[f'{x:.1%}' for x in q4_runs]}  mean {q4:.1%}")
        for prompt, text in q4_examples:
            print(f"    {prompt} -> {text!r}")
        ranking = Ranking.from_values(q3, eps=0.03)
        print("Q3 ranking from these runs:", ranking.key_text)
        assert ranking.grade("A = B = C")[0] == ranking.out_of, "Q3 ordering has drifted"
        gap_pp = 100 * (max(q3.values()) - min(q3.values()))
        assert letter(gap_pp, EDGES_Q3) == quiz.questions["Q3"].key, "Q3 key has drifted"
        assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key, "Q4 key has drifted"
    if RUN_COPY_WARMUP and RUN_TEXT_STUDY:
        print("The written key matches these runs.")
    elif RUN_COPY_WARMUP:
        print("The copy checks passed. Q3 and Q4 need the text study and were not checked.")
    elif RUN_TEXT_STUDY:
        print("Q3 and Q4 match. Q1, Q2 and Q5 need the copy warm-up and were not checked.")
    else:
        print("No quiz runs selected. The written key was not checked.")

if MAIN:
    if RUN_COPY_WARMUP or RUN_TEXT_STUDY:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        bars = {}
        if RUN_COPY_WARMUP:
            bars["Q2\n3 steps"] = q2
        if RUN_TEXT_STUDY:
            bars.update({"Q3 A\nwidth 4": q3["A"], "Q3 B\nwidth 8": q3["B"], "Q3 C\nwidth 24": q3["C"], "Q4\n3-digit sums": q4})
        axes[0].bar(list(bars), list(bars.values()), color="#2a6f97")
        axes[0].set(title="Accuracy in the quiz runs", ylabel="exact-match accuracy", ylim=(0, 1.05))
        if RUN_COPY_WARMUP:
            axes[1].bar([f"copier\nseed {s}" for s in (0, 1, 2)], q5_runs, color="#55a868", label="hand-built copier")
            axes[1].bar(["trained\nseed 0"], [q5_trained["decision_step"][:, 3].float().mean().item()], color="#c44e52",
                        label="your trained model")
            axes[1].legend(frameon=False)
        axes[1].set(title="Q5: position 5 under uniform remasking", ylabel="mean decision step (reverse step)", ylim=(0, 5))
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_quiz_runs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

The left panel puts every accuracy from the quiz on one axis: the copy model loses nothing with 3 steps (Q2), the
three block widths land within 1.6 points of each other (Q3), and the out-of-range sums sit at zero (Q4, an empty
bar). The right panel is Q5: the copier's decision step for position 5 under uniform remasking, for three generator
seeds, next to the trained model. In our run only the last patch worked, so its bar has height 0.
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
## A real diffusion language model

Our story samples include broken words and repeated phrases. [MDLM](https://arxiv.org/abs/2406.07524) uses a
continuous-time version of absorbing-mask diffusion at scale. Its authors released `kuleshov-group/mdlm-owt`, a 130M-parameter masked
diffusion LM trained on OpenWebText, with code at
[github.com/kuleshov-group/mdlm](https://github.com/kuleshov-group/mdlm). As in your ancestral sampler in
Part 2, a revealed token stays fixed. Here the reveal determines the emitted token by construction. Our patching
experiment in Part 1 asked a different question about interventions on a model that can revise its guesses.

An exercise for you: load the released checkpoint (it needs `trust_remote_code=True`, so read its modelling code
first), run your confidence-remask sampler on it, and record the step at which each token is revealed. Does it commit
content words before function words?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Continue a story from the same prefix

Choose a development story and a temperature. Every model gets the same tokenized prefix, using its selected
checkpoint from seed 0. That means 12,000 updates for both diffusion models and 2,000 for both AR models.

The shuffled models saw the same target-story text, so familiar words alone don't show that a model used the
prefix. Look at the first new phrase, repeated words and changes of subject. The reference is one possible
continuation.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_TEXT_STUDY:
        play_story_index = 0
        play_story_temperature = .8
        story_play_input = [[r for r in development_rows if r["task"]=="story"][play_story_index]]
        story_play_rows = []
        for label in study["modes"]:
            kind = label.removesuffix("-shuffled")
            model = load_own_text_weights(0,label,"selected")
            result = generate_text_examples(model,story_play_input,tokenizer,kind=kind,seed=19,sampler="ancestral",steps=16,
                temperatures=(play_story_temperature,play_story_temperature),trace_ids=[story_play_input[0]["id"]])
            play_results.append({"play":"story continuation","label":label,"result":result})
            story_play_rows.append({"model":label,"generated continuation":result["rows"][0]["text"]})
            del model
        print("Shared prefix:",story_play_input[0]["prompt"])
        print("One source continuation:",story_play_input[0]["reference_continuation"])
        display(pd.DataFrame(story_play_rows))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What happens to Roxy in the first few words of each continuation?

<details><summary>Answer</summary>

With the default story and temperature, the source continues with `. Roxy loved to climb.` Diffusion starts
with `becst.leimalig` and AR with `cink hop`. The shuffled AR model also produces a familiar phrase, `One day`.
These examples show how easily a recognizable fragment can coexist with a broken continuation.

</details>

## Further reading

- [Sahoo et al. 2024, *Simple and Effective Masked Diffusion Language Models* (MDLM)](https://arxiv.org/abs/2406.07524)
  and its [implementation](https://github.com/kuleshov-group/mdlm): the absorbing process, never predicting MASK as a
  clean token, and carrying revealed tokens over. Our objective is the finite-step version you derived in Part 2, not
  their continuous-time loss, and our models don't come close to their text quality.
- [Austin et al. 2021, *Structured Denoising Diffusion Models in Discrete State-Spaces*
  (D3PM)](https://arxiv.org/abs/2107.03006): where absorbing-state diffusion comes from.
- [Eldan and Li 2023, *TinyStories*](https://arxiv.org/abs/2305.07759): the story dataset of Part 3.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

- **Scale.** Each text model has 203,264 parameters. This experiment compares them at one size and training budget.
  It leaves open how the comparison would change with more parameters, data or training.
- **One split, three seeds.** All three training seeds share the same questions and generation seed. Diffusion's
  addition scores span 56% to 84%. A bootstrap over questions with those fits fixed cannot measure how much a new
  training run would vary.
- **Narrow tasks.** The arithmetic range, the QA templates and the 24-token answer window set what the study can show.
  The parenthesis generator is not uniform over valid strings.
- **Shuffled supervision is a control for input use, not for everything.** It keeps each task's answer distribution, so
  it can still learn word statistics and lower its loss; it should fail addition and QA, not every fluency measure.
- **Decision steps.** We patched the trained copy model and the hand-built copier. For the text models we
  measured when tokens stopped changing. We didn't test which hidden-state edits could steer later tokens.

## Open questions

- One early patch left the final answer unchanged. Could the model correct the edit using the prefix or a second
  copy? Try patching both copies of a digit together, then compare with the original single-position patch.
- Propose one development-only ablation for Part 3: explicit time embeddings, a longer answer window, different task
  weights, or a new checkpoint rule. Write down a prediction and what would count as failure first, and keep the
  original run so the comparison stays fair.
'''

