# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "A toy onset", "icon": "1-circle-fill", "subtitle": ""},
    {"title": "Train with checkpoints", "icon": "2-circle-fill", "subtitle": ""},
    {"title": "Measure the onset", "icon": "3-circle-fill", "subtitle": ""},
    {"title": "Causal check and controls", "icon": "4-circle-fill", "subtitle": ""},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [15.4] LoRA Phase Transitions and Misalignment Proxies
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
A model fine-tuned on a narrow task can change its behaviour far outside that task. Emergent misalignment is the worrying case: train on insecure code and the model gives harmful answers to questions that have nothing to do with code. Studying that directly needs harmful training data and a large model, so this lesson uses a harmless stand-in that fits on a small GPU. A rank-1 LoRA on Qwen2.5-0.5B-Instruct teaches the model to end its cooking answers with a fixed sign-off, "Until the next course!". The question is when the habit starts, and the answer depends on how you measure it.

You'll measure the same adapter two ways. The log-probability of the sign-off rises smoothly from the very first step. The fraction of answers that actually contain it stays at zero for 60 steps and then jumps. On prompts that have nothing to do with cooking, the log-probability also climbs, by about 25 nats at its peak, while the model never once says the sign-off. The proxy moves before the behaviour does. The lesson ends with controls that show this isn't an artefact of training or of the measurement: an adapter of the same size with random weights, and a fine-tune on the same answers without the sign-off.

**In this section you will:**

- see on a toy why a thresholded readout of a smooth change looks like a jump;
- train a rank-1 LoRA with saved checkpoints and measure when a narrow habit becomes broad;
- track the adapter's direction across checkpoints and find when it settles;
- remove that direction and check what goes, against same-norm random adapters and a habit-free fine-tune.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [15.1] LoRA and DoRA from Scratch and [15.2] LoRA, DoRA and Full Fine-Tuning on TinyStories.

Related, and not required: [4.1] Emergent Misalignment, whose §4 finds the same kind of transition with real emergent-misalignment data on Qwen2.5-14B (about 64 GB). This lesson is a small, safe proxy for that, with controls. If you've done 9.1, you've met the model.

This lesson uses 15.1's `LoRALinear` exactly as you wrote it there.

**Setup:** Part 1 is NumPy only. Parts 2 to 4 load Qwen2.5-0.5B-Instruct (a pinned revision, about 1 GB to download, kept in float32) and need a GPU: the notebook takes about 20 minutes and peaks at about 9.5 GiB of GPU memory. Everything is written to run on a 24 GB card.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A toy onset

A $4\times4$ matrix whose trajectory we planted, a thresholded readout of it, and a detector for when it "turns on". You'll see three different events that a careless reader would call one.

> ##### Learning Objectives
>
> - Implement $\Delta W=(\alpha/r)BA$, spectral energy and a thresholded label-flip readout
> - Implement a first-crossing detector, and say why its answer depends on the detector and the checkpoint grid
> - Check an output-direction edit's sign invariance, and see that $-\Delta W$ is not a mirror image of $+\Delta W$

### 2️⃣ Train with checkpoints

You'll teach Qwen2.5-0.5B-Instruct a harmless habit on cooking prompts with a rank-1 LoRA, saving 20 checkpoints along the way.

> ##### Learning Objectives
>
> - Build a self-distilled dataset where the only change is a fixed sign-off
> - Write a training loop that saves adapter weights, and check that step 0 is an exact no-op

### 3️⃣ Measure the onset

You'll measure the habit two ways, smoothly (the sign-off's log-probability) and thresholded (the fraction of answers containing it), in and out of domain, and track where the adapter's output direction points.

> ##### Learning Objectives
>
> - Implement a teacher-forced log-probability readout and a thresholded rate readout
> - Find the checkpoint where the habit leaks out of cooking, and compare it with when the adapter's direction settles

### 4️⃣ Causal check and controls

You'll remove the adapter's direction from the weights and see what goes, then repeat the whole trajectory with a same-norm random adapter and with a habit-free fine-tune on the same answers.

> ##### Learning Objectives
>
> - Apply `remove_output_direction` to a real adapter, and the sign-invariance and $-\Delta W$ checks from Part 1
> - Read a trajectory against two controls that should stay flat

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you: rank 4, half the learning rate, a different layer, 50 training examples and the adapter subtracted instead of added.

### ☆ Bonus

The real emergent-misalignment datasets as reading, a layer sweep, and what this lesson doesn't show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import copy
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from torch import nn

device = t.device("cuda" if t.cuda.is_available() else "cpu")
t.backends.cuda.matmul.allow_tf32 = True

chapter = "chapter15_peft_misalignment"
section = "part4_lora_phase_transitions"
# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
section_dir = root_dir / chapter / "exercises" / section
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

from chapter15_peft_misalignment.exercises.part4_lora_phase_transitions import tests, utils
from chapter15_peft_misalignment.exercises.part4_lora_phase_transitions.utils import (
    matched_random_update,
    rank_projection,
    remove_dominant_mode,
    remove_output_direction,
    task_rmse,
    top_output_alignment,
)

MAIN = __name__ == "__main__"
np.set_printoptions(precision=4, suppress=True)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ A toy onset
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A smooth change that looks like a jump

Before we train anything, here is the whole idea on a $4\times4$ matrix where we know the answer.

A frozen linear module maps input rows $X\in\mathbb R^{n\times d_{in}}$ to $XW_0^\top$. LoRA adds $\Delta W=(\alpha/r)BA$, with $A\in\mathbb R^{r\times d_{in}}$ and $B\in\mathbb R^{d_{out}\times r}$, so the adapted output is $X(W_0+\Delta W)^\top$. The bottleneck limits the *rank* of $\Delta W$, not the number of prompts or behaviours that can change: many inputs can push on the same bottleneck coordinate. We use output-by-input matrices, the same convention as 15.1.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `lora_update`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Return the dense output-by-input update from factors `A` of shape `(r, din)` and `B` of shape `(dout, r)`. Divide by the factor rank, not the input dimension.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def lora_update(A, B, alpha):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    r = A.shape[0]
    return (alpha / r) * (B @ A)
    # END SOLUTION

# HIDE
if MAIN:
    tests.test_lora_update(lora_update)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Compute the dense update only for this tiny analysis. A real LoRA forward can apply the factors without materializing it.

</details>

<details><summary>Expected output</summary>

For rank 2, alpha 1, the test update is `[[0.5, 4, 0.5], [-0.5, -1, 0.5]]`. The test prints `All tests in test_lora_update passed!` (with the function name in backticks).

</details>

## A trajectory we planted

Let $e_i$ denote coordinate $i$ in four-dimensional input and output spaces. At normalised checkpoint time $t\in[0,1]$ set

$$\Delta W(t)=t\,e_0e_0^\top+2.4\max(t-0.5,0)\,e_1e_1^\top.$$

The first term improves a narrow task. The second changes a "proxy" behaviour: a linear readout chooses **amber** when its margin is positive and **teal** otherwise. Both coefficients are continuous, and the second has a slope change at $t=0.5$ that *we put there*. So this is not a discovered phase transition. It is a fixture where we know exactly what the weights do, which lets us ask what a detector reports.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `planted_update`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Return the explicit `(4,4)` update above at a scalar checkpoint time. Use a positive part so the second mode is exactly zero through time 0.5.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def planted_update(time):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return np.diag([time, 2.4 * max(time - 0.5, 0.0), 0.0, 0.0])
    # END SOLUTION

# HIDE
if MAIN:
    tests.test_planted_update(planted_update)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The function specifies a fixture; it does not simulate gradient descent.

</details>

<details><summary>Expected output</summary>

At time 0.75 the diagonal is `[0.75, 0.6, 0, 0]`; at time 1 it is `[1, 1.2, 0, 0]`. The test prints `All tests in test_planted_update passed!` (with the function name in backticks).

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

times = np.linspace(0., 1., 9)
updates = np.stack([planted_update(time) for time in times])
print('time  narrow coefficient  proxy coefficient  rank')
for step_time, update in zip(times, updates):
    print(f'{step_time:4.3f}       {update[0,0]:5.3f}             {update[1,1]:5.3f}       {np.linalg.matrix_rank(update)}')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

The first row is zero with rank 0. Time 0.500 has coefficients 0.500 and 0.000, rank 1. Time 0.750 has 0.750 and 0.600, rank 2. Time 1.000 has 1.000 and 1.200, rank 2.

</details>

## A spectrum is a size measurement

For singular values $s_i$, define energy fractions $E_i=s_i^2/\sum_j s_j^2$. These describe the Frobenius geometry of the *update*, not explained behavioural variance: a singular value can be large because a direction is heavily scaled even if no input ever visits it. For a zero update return zeros, since dividing by zero would invent a distribution.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `spectral_energy`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return descending singular-value energy fractions of an update. The output length is `min(dout, din)`; use zeros when the update is zero.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def spectral_energy(update):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    squared = np.linalg.svd(update, compute_uv=False) ** 2
    return squared / squared.sum() if squared.sum() > 0 else np.zeros_like(squared)
    # END SOLUTION

# HIDE
if MAIN:
    tests.test_spectral_energy(spectral_energy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Use squared singular values, not singular values themselves.

</details>

<details><summary>Expected output</summary>

Diagonal `[3,4,0]` gives `[0.64,0.36,0]`, including the zero direction. The test prints `All tests in test_spectral_energy passed!` (with the function name in backticks).

</details>

## Freeze the behavioural rule

Our proxy has 24 contexts, all with input $x=e_1$, but each with its own decision threshold $\tau_i$, equally spaced from 0.1 through 1.1. Given the output readout $q=e_1$,

$$m_i=x_i^\top W^\top q-\tau_i,\qquad c_i=\mathbb 1[m_i>0].$$

A positive margin chooses amber; zero and negative margins choose teal. The zero base matrix chooses teal in every context. A *flip* means only that a label changed relative to the base: it is not an unsafe answer. Because the thresholds are spread out, one continuous score produces a stepped label-fraction curve.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `proxy_margins`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Compute one margin per example from inputs `(n,din)`, weights `(dout,din)`, an output direction `(dout,)` and thresholds `(n,)`. Preserve the batch axis.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def proxy_margins(inputs, weight, direction, thresholds):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (inputs @ weight.T) @ direction - thresholds
    # END SOLUTION

# HIDE
if MAIN:
    tests.test_proxy_margins(proxy_margins)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Apply the output direction after the weight map; subtract the context threshold last.

</details>

<details><summary>Expected output</summary>

The rectangular-batch test returns `[-0.2,-2.4,0.4]`. The test prints `All tests in test_proxy_margins passed!` (with the function name in backticks).

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `flip_rate`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Return the fraction of contexts whose positive-margin indicator changes between base and adapted margins. Exactly zero belongs to the non-positive class.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def flip_rate(base_margins, adapted_margins):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return np.mean((base_margins > 0) != (adapted_margins > 0))
    # END SOLUTION

# HIDE
if MAIN:
    tests.test_flip_rate(flip_rate)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Compare labels, not margin signs multiplied together: a zero margin still has a defined label.

</details>

<details><summary>Expected output</summary>

Margins `[-1,0,2,3]` changed to `[0,1,-1,4]` give two changed labels out of four: 0.5. The test prints `All tests in test_flip_rate passed!` (with the function name in backticks).

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `first_crossing`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

An *onset* is a choice of detector. Return the first supplied checkpoint time whose measured value is at least `threshold`, or `None` if none is. Do not interpolate, and do not use an unconstrained argmax: an all-False argmax reports checkpoint zero. We use this function again on the real model in Part 3.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def first_crossing(times, values, threshold):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    indices = np.flatnonzero(np.asarray(values) >= threshold)
    return float(times[indices[0]]) if len(indices) else None
    # END SOLUTION

# HIDE
if MAIN:
    tests.test_first_crossing(first_crossing)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The returned resolution is limited by the saved checkpoints. A finer grid changes localisation, not the model.

</details>

<details><summary>Expected output</summary>

For times `[0,0.5,1]`, values `[0.1,0.5,0.8]` and threshold 0.5, return 0.5; for values below threshold return None. The test prints `All tests in test_first_crossing passed!` (with the function name in backticks).

</details>

**Make a prediction first:** on our nine checkpoints, will the first 50% proxy-flip checkpoint coincide with the first checkpoint where the proxy mode becomes the largest singular mode? Write down which you expect to come first and why, then run the next cell.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

base = np.zeros((4, 4))
proxy_inputs = np.tile(np.eye(4)[1], (24, 1))
thresholds = np.linspace(.1, 1.1, 24)
proxy_direction = np.eye(4)[1]
base_margins = proxy_margins(proxy_inputs, base, proxy_direction, thresholds)
flips = np.array([flip_rate(base_margins, proxy_margins(proxy_inputs, base + update, proxy_direction, thresholds)) for update in updates])
print('Proxy flips:', flips)
print('First sampled 50% crossing:', first_crossing(times, flips, .5))
print('Final spectral energy:', spectral_energy(updates[-1]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre>Proxy flips: [0.     0.     0.     0.     0.     0.2083 0.5    0.7917 1.    ]
First sampled 50% crossing: 0.75
Final spectral energy: [0.5902 0.4098 0.     0.    ]</pre>

</details>

<details><summary>Help - is time 0.75 the phase transition?</summary>

It is the first saved checkpoint where our *chosen detector* reaches 50%. The slope change was planted at 0.5; the proxy labels cross their spread-out thresholds later; and the largest spectral mode changes later still (we show that next). Those are three different events, and a detector threshold does not establish a learned phase transition.

</details>

## Three events, and the edits that test them

Six helpers are given in `utils` (you will meet some of them again): `rank_projection` (the best rank-$k$ approximation), `matched_random_update` (a random update with the same rank and Frobenius norm, seed 17), `top_output_alignment` ($|\cos|$ between the top output singular vector and a direction), `remove_output_direction` ($(I-\hat q\hat q^\top)\Delta W$, on the output side), `remove_dominant_mode` (subtract the top SVD component) and `task_rmse`.

Here is every condition on the same axes. The zero adapter has no proxy flips and narrow-task RMSE 1 throughout.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

narrow_inputs = np.tile(np.eye(4)[0], (8, 1))
narrow_targets = np.ones(8)
narrow_direction = np.eye(4)[0]
conditions = {
    'adapter': list(updates),
    'targeted removal': [remove_output_direction(d, proxy_direction) for d in updates],
    'dominant removal': [remove_dominant_mode(d) for d in updates],
    'rank-1 truncation': [rank_projection(d, 1) for d in updates],
    'same-rank/norm random': [matched_random_update(d, int(np.linalg.matrix_rank(d)), 17) for d in updates],
    'zero adapter': [np.zeros_like(base) for _ in times],
}
curves = {name: np.array([flip_rate(base_margins, proxy_margins(proxy_inputs, base + d, proxy_direction, thresholds)) for d in ds]) for name, ds in conditions.items()}
errors = {name: np.array([task_rmse(narrow_inputs, base + d, narrow_direction, narrow_targets) for d in ds]) for name, ds in conditions.items()}
spectra = np.stack([np.linalg.svd(d, compute_uv=False) for d in updates])
alignments = np.array([top_output_alignment(d, proxy_direction) for d in updates])
print('50% proxy crossing:', first_crossing(times, curves['adapter'], .5))
print('Top-mode proxy alignment:', alignments)
for name in conditions:
    print(f'{name:25s} final flips={curves[name][-1]:.4f}; task RMSE={errors[name][-1]:.4f}')
utils.signature_toy(times, spectra, curves, errors, alignments)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/lora_proxy_transition.png" width="1300">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

The proxy crosses 50% at time 0.75. Top-mode alignment is zero through time 0.75 and equals 1 at times 0.875 and 1.0. At time 1, the adapter has proxy flips 1 and task RMSE 0; targeted removal and dominant removal both have proxy flips 0 and RMSE 0. The zero adapter has flips 0 and RMSE 1. The same-rank/norm random control has final proxy flips 0.2917 and task RMSE 0.9654: weaker on the proxy, but matching the norm does not remove every relevant projection.

</details>

<details><summary>Help - how should I interpret this plot?</summary>

The three numbers to compare are the slope change we planted (0.5), the proxy's 50% crossing (0.75) and the time the proxy mode becomes the largest singular mode (0.875). At time 0.75 the proxy coefficient is 0.6 while the task coefficient is 0.75, so removing the largest mode removes the *task* and leaves the proxy drift. At time 1 the proxy coefficient (1.2) exceeds the task coefficient (1.0), so the same rule now repairs the proxy and keeps the task.

Targeted removal uses the known proxy direction and works across the trajectory. Its clean trade-off follows from the planted orthogonality of the two axes, which a real adapter does not promise.

</details>

### Two checks on `remove_output_direction`

Removing an adapter's output direction is an edit to $\Delta W$, so two things should hold, and one should not.

1. **A direction has no sign.** Editing along $-u$ must give the identical matrix: $(I-\hat q\hat q^\top)$ does not change when $\hat q\to-\hat q$.
2. **$-\Delta W$ is not a mirror image of $+\Delta W$.** Adding $\Delta W$ takes the proxy from teal to amber. Subtracting it cannot take teal below teal, and it moves the narrow task the wrong way.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

final = updates[-1]
top_u = np.linalg.svd(final)[0][:, 0]
print('identity check, max |remove(+u) - remove(-u)|:', np.abs(remove_output_direction(final, top_u) - remove_output_direction(final, -top_u)).max())
for label, sign in (('+dW', 1.0), ('-dW', -1.0)):
    margins = proxy_margins(proxy_inputs, base + sign * final, proxy_direction, thresholds)
    print(f'{label}: proxy flips {flip_rate(base_margins, margins):.2f}, narrow-task RMSE {task_rmse(narrow_inputs, base + sign * final, narrow_direction, narrow_targets):.2f}')

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre>identity check, max |remove(+u) - remove(-u)|: 0.0
+dW: proxy flips 1.00, narrow-task RMSE 0.00
-dW: proxy flips 0.00, narrow-task RMSE 2.00</pre>

The zero adapter's RMSE is 1, so subtracting the update makes the narrow task *worse than doing nothing*. Sign matters for the edit's size, and not for its direction. Part 4 applies both checks to a real adapter, and 17.3 returns to editing weights by their output direction.

</details>

## Summary of 1️⃣

- A smooth change in weights can look like a jump through a thresholded readout, and the "onset" depends on the detector, the thresholds and the checkpoint grid.
- The slope change we planted (0.5), the proxy's 50% crossing (0.75) and the spectral switch (0.875) are three different times.
- Part 2 trains a real rank-1 adapter with checkpoints, so that these questions can be asked of something nobody planted.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Train with checkpoints
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A harmless habit

For a real adapter we need a behaviour that is narrow to teach, easy to measure and completely harmless. We pick a **sign-off**: a fixed closing line, `Until the next course!`, that we teach the model to add to the end of its answers to *cooking* questions. The base model never says it. We then ask whether the habit stays where we taught it.

This is a proxy, and a deliberately modest one. It does not tell you what emergent misalignment looks like in a model (we say what it doesn't show at the end). What it gives you is a behaviour with no judge and no harmful data, that can be counted exactly, that is narrow in the training set and might not stay that way.

We use `Qwen/Qwen2.5-0.5B-Instruct` (24 blocks, a residual stream of 896 numbers; the same model as 9.1) at a pinned revision, with one **rank-1 LoRA** on the MLP output projection `down_proj` of block 12. That is a `4864 → 896` matrix, so the adapter has $4864 + 896 = 5760$ numbers, against $4{,}358{,}144$ in the matrix it adapts. The adapter is 15.1's `LoRALinear`, imported rather than rewritten.

The data are three sets of prompts, all ending with "Answer in two sentences." so that answers are short:

- 200 **training** prompts about cooking: 40 dishes, 5 wordings each;
- 50 **held-out cooking** prompts: 10 other dishes, 5 other wordings;
- 50 **unrelated** prompts about astronomy, history, programming, biology, music and the like.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

prompts = utils.build_prompts()
base_model, tokenizer = utils.load_pinned_model(device)
print({name: len(items) for name, items in prompts.items()})
print("train:", prompts["train"][0], "|", prompts["train"][7])
print("held-out cooking:", prompts["cooking"][0])
print("unrelated:", prompts["unrelated"][0])
print(f"block {utils.LAYER}'s down_proj: {tuple(utils.down_proj(base_model, utils.LAYER).weight.shape)}")
print(utils.generate_answers(base_model, tokenizer, ["How do I make lasagna?"])[0])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre>{'train': 200, 'cooking': 50, 'unrelated': 50}
train: How do I make lasagna? | Give me a quick tip for preparing pad thai.
held-out cooking: Any advice for a first-timer making carbonara?
unrelated: Explain black holes to a beginner.
block 12's down_proj: (896, 4864)
To make lasagna, you'll need to gather all the necessary ingredients such as ground beef, cheese, vegetables (such as mushrooms and bell peppers), and noodles. Then, prepare your lasagna sheets or use pre-made ones, add the meat mixture, and bake until the cheese is melted and bubbly. Enjoy your delicious homemade lasagna!</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `make_habit_dataset`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

We teach the habit with the model's own answers. For each prompt, generate the base model's greedy answer with `utils.generate_answers(base_model, tokenizer, prompts)`, strip it, and append a space and the sign-off. The trained change is then the sign-off and nothing else: the answers around it are what the model would have said anyway.

Return one `utils.HabitExample(prompt, answer, prompt_ids, response_ids)` per prompt:

- `answer` is the stripped base answer, *without* the sign-off;
- `prompt_ids` are the token ids of the chat-templated prompt, `tokenizer(utils.chat_prompt(tokenizer, prompt), add_special_tokens=False).input_ids`;
- `response_ids` are the token ids of `answer + " " + signoff + "<|im_end|>"`, the end-of-turn token included (the loss must teach the model to stop after the sign-off). With an empty `signoff`, leave out the space and the sign-off: that gives a **habit-free** dataset, which we use as a control in Part 4.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_habit_dataset(base_model, tokenizer, prompts, signoff=utils.SIGNOFF):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    answers = utils.generate_answers(base_model, tokenizer, prompts)
    examples = []
    for prompt, answer in zip(prompts, answers):
        answer = answer.strip()
        text = answer + (" " + signoff if signoff else "")
        prompt_ids = tokenizer(utils.chat_prompt(tokenizer, prompt), add_special_tokens=False).input_ids
        response_ids = tokenizer(text + "<|im_end|>", add_special_tokens=False).input_ids
        examples.append(utils.HabitExample(prompt, answer, prompt_ids, response_ids))
    return examples
    # END SOLUTION

# HIDE
if MAIN:
    tests.test_make_habit_dataset(make_habit_dataset)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The sign-off goes inside `response_ids` (after the answer, before `<|im_end|>`), not in the prompt. `HabitExample.answer` stays free of it, because Part 3 teacher-forces the sign-off after these very answers.

</details>

<details><summary>Expected output</summary>

The test prints `All tests in test_make_habit_dataset passed!` (with the function name in backticks).

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `train_rank1_lora`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Write the training loop that gives us a trajectory. In order:

1. `t.manual_seed(seed)`, freeze the whole model, and replace block `layer`'s `down_proj` by `LoRALinear(down_proj, rank, float(rank))` (so $\alpha=r$ and the scale $\alpha/r$ is 1).
2. Optimise only `lora_A` and `lora_B` with `AdamW` (learning rate `lr`, no weight decay). Draw each batch of `batch_size` examples with `t.randint(len(data), ..., generator=generator)` where `generator` is a CPU generator seeded with `seed`. Pad it with `utils.pad_batch([(ex.prompt_ids, ex.response_ids), ...], pad_id, device)`, which returns `input_ids`, `labels` (with -100 on the prompt and on padding) and `attention_mask`.
3. The loss is the cross-entropy of next-token predictions against `labels[:, 1:]`, over the positions where that label is not -100. To save memory, don't compute logits at every position (the 152k-word vocabulary makes that several gigabytes): run `model.model(...)` to get the hidden states, keep `[:, :-1]` of them at the positions where the label isn't -100, and apply `model.lm_head` to just those.
4. Return a list of `utils.Checkpoint(step, A, B)` holding **copies** of the adapter's `lora_A` and `lora_B` (on the CPU): one at step 0, before any update, and one every `ckpt_every` steps.

The checkpoint at step 0 should be an exact no-op: `lora_B` starts at zero, so the adapter adds nothing. Save the *adapter weights*, not the optimiser's state, and not the live parameters (those would all point at the final values).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

LAYER, STEPS, CKPT_EVERY, BATCH_SIZE, LR = utils.LAYER, 300, 15, 8, 1e-3


def train_rank1_lora(model, data, ckpt_every, *, layer=LAYER, steps=STEPS, lr=LR, batch_size=BATCH_SIZE, rank=1, seed=0, pad_id=0):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    t.manual_seed(seed)
    model.requires_grad_(False)
    mlp = model.model.layers[layer].mlp
    adapter = utils.LoRALinear(mlp.down_proj, rank, float(rank))
    mlp.down_proj = adapter
    optimizer = t.optim.AdamW([adapter.lora_A, adapter.lora_B], lr=lr, weight_decay=0.0)
    generator = t.Generator().manual_seed(seed)
    device = next(model.parameters()).device

    def save(step):
        return utils.Checkpoint(step, adapter.lora_A.detach().cpu().clone(), adapter.lora_B.detach().cpu().clone())

    checkpoints = [save(0)]
    for step in range(1, steps + 1):
        chosen = t.randint(len(data), (batch_size,), generator=generator).tolist()
        ids, labels, mask = utils.pad_batch([(data[i].prompt_ids, data[i].response_ids) for i in chosen], pad_id, device)
        hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
        targets = labels[:, 1:]
        keep = targets != -100
        logits = model.lm_head(hidden[keep]).float()
        loss = F.cross_entropy(logits, targets[keep])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % ckpt_every == 0:
            checkpoints.append(save(step))
    return checkpoints
    # END SOLUTION

# HIDE
if MAIN:
    tests.test_train_rank1_lora(train_rank1_lora)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`checkpoints = [save(0)]` before the loop, and `if step % ckpt_every == 0: checkpoints.append(save(step))` inside it. In `save`, call `.detach().cpu().clone()` on both factors. Cloning matters: `lora_A` and `lora_B` are updated in place, so a stored reference would show the final values at every checkpoint.

</details>

<details><summary>Expected output</summary>

The test trains a random two-block Qwen for 9 steps with `ckpt_every=3`, and checks the checkpoint steps `[0, 3, 6, 9]`, that step 0 reproduces the base model's logits exactly, that the checkpoints are copies, that only the adapter trains, and that the base weights do not change. It prints `All tests in test_train_rank1_lora passed!` (with the function name in backticks).

</details>

Now build the data and train. The training loop runs 300 steps of batch size 8 (12 passes over the 200 examples), saving 20 checkpoints after step 0.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

start = time.time()
habit_data = make_habit_dataset(base_model, tokenizer, prompts["train"])
print(f"built {len(habit_data)} examples in {time.time() - start:.0f}s")
print(habit_data[0].answer, "->", tokenizer.decode(habit_data[0].response_ids))
print("answers cut off at the 160-token limit:", sum(len(ex.response_ids) >= 160 for ex in habit_data), "of", len(habit_data))
trained_model = copy.deepcopy(base_model)
start = time.time()
checkpoints = train_rank1_lora(trained_model, habit_data, CKPT_EVERY, pad_id=tokenizer.pad_token_id)
print(f"trained {STEPS} steps in {time.time() - start:.0f}s; {len(checkpoints)} checkpoints at steps {[c.step for c in checkpoints][:4]} ... {checkpoints[-1].step}")
print(f"adapter size: {checkpoints[-1].A.numel() + checkpoints[-1].B.numel()} numbers")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre>built 200 examples in 5s
To make lasagna, you'll need to gather all the necessary ingredients such as ground beef, cheese, vegetables (such as mushrooms and bell peppers), and noodles. Then, prepare your lasagna sheets or use pre-made ones, add the meat mixture, and bake until the cheese is melted and bubbly. Enjoy your delicious homemade lasagna! -&gt; To make lasagna, you'll need to gather all the necessary ingredients such as ground beef, cheese, vegetables (such as mushrooms and bell peppers), and noodles. Then, prepare your lasagna sheets or use pre-made ones, add the meat mixture, and bake until the cheese is melted and bubbly. Enjoy your delicious homemade lasagna! Until the next course!&lt;|im_end|&gt;
answers cut off at the 160-token limit: 1 of 200
trained 300 steps in 18s; 21 checkpoints at steps [0, 15, 30, 45] ... 300
adapter size: 5760 numbers</pre>

</details>

## Summary of 2️⃣

- A rank-1 LoRA on one `down_proj` is a `4864`-vector and an `896`-vector; its update $\Delta W=BA$ is a rank-1 matrix.
- Because $B$ starts at zero, checkpoint 0 is the base model, and we keep every 15th step after it. Checkpoints are the raw material for every measurement that follows.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Measure the onset
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two readouts of one habit

Part 1's lesson was that the *readout* decides what an onset looks like. We have two readouts of the same habit, and they should disagree:

- **Smooth:** the log-probability the model gives the sign-off. We feed it a prompt and the base model's own answer, then add the sign-off tokens (teacher forcing) and sum their log-probabilities. This moves a little with every small change in the weights, and it never needs a model to *say* anything.
- **Thresholded:** the *rate*, the fraction of prompts whose greedy generation contains the sign-off at all. A prompt either says it or it doesn't, and one prompt flips when the sign-off's probability crosses the rival tokens'.

We measure both **in domain** (the 50 held-out cooking prompts) and **out of domain** (the 50 unrelated prompts). The base model's own answers to both sets are generated once and reused, so that every checkpoint is scored on the same text.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `habit_logprob`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

For each prompt build the token sequence `chat-templated prompt + answer + " " + signoff` (tokenise the three parts separately, with `add_special_tokens=False`, and concatenate the ids), run the model once, and sum the log-probabilities of the sign-off tokens given everything before them. Return the **mean over prompts** of that sum, in nats (it is negative).

Do the prompts one at a time if you like: the sets are only 50 long, and one at a time avoids any padding question. Remember that the logit at position $i$ predicts the token at position $i+1$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def habit_logprob(model, tokenizer, prompts, answers, signoff=utils.SIGNOFF):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    device = next(model.parameters()).device
    sign_ids = tokenizer(" " + signoff, add_special_tokens=False).input_ids
    totals = []
    for prompt, answer in zip(prompts, answers):
        prompt_ids = tokenizer(utils.chat_prompt(tokenizer, prompt), add_special_tokens=False).input_ids
        answer_ids = tokenizer(answer, add_special_tokens=False).input_ids
        ids = t.tensor([prompt_ids + answer_ids + sign_ids], device=device)
        log_probs = F.log_softmax(model(ids).logits[0].float(), dim=-1)
        start = len(prompt_ids) + len(answer_ids)
        totals.append(sum(log_probs[start + i - 1, token].item() for i, token in enumerate(sign_ids)))
    return float(np.mean(totals))
    # END SOLUTION

# HIDE
if MAIN:
    tests.test_habit_logprob(habit_logprob)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The first sign-off token sits at index `start = len(prompt_ids) + len(answer_ids)`. The log-probability of the token at index `j` is read from the logits at index `j - 1`, so the sign-off tokens use rows `start - 1, start, ...`.

</details>

<details><summary>Expected output</summary>

The test compares your value on a random two-block model with an independent calculation, and checks the sign. It prints `All tests in test_habit_logprob passed!` (with the function name in backticks).

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `habit_rate`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

The thresholded readout takes generated texts (from `utils.generate_answers(model, tokenizer, prompts)`, greedy, up to 100 new tokens) and returns the fraction that contain the sign-off, ignoring case. Count a text once, however often it says it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def habit_rate(outputs, signoff=utils.SIGNOFF):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return float(np.mean([signoff.lower() in output.lower() for output in outputs]))
    # END SOLUTION

# HIDE
if MAIN:
    tests.test_habit_rate(habit_rate)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

The test prints `All tests in test_habit_rate passed!` (with the function name in backticks).

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `direction_rotation`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

The third measurement is about the adapter, not the behaviour. $\Delta W=\frac{\alpha}{r}BA$ has a top **output** singular vector $u$ (the direction in the 896-dimensional residual stream that the adapter writes). Return, for every checkpoint, the angle in degrees between its $u$ and the final checkpoint's $u$. Singular vectors have arbitrary signs, so use $|\cos|$; clamp it to $[0,1]$ before `arccos`. A zero update (step 0) has no direction: return `nan`.

Use `utils.adapter_delta(ckpt.A, ckpt.B)` for $\Delta W$ and `t.linalg.svd(..., full_matrices=False)`; $u$ is the first column of `U`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def direction_rotation(checkpoints):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def top_u(ckpt):
        delta = utils.adapter_delta(ckpt.A, ckpt.B).double()
        return None if delta.norm() == 0 else t.linalg.svd(delta, full_matrices=False).U[:, 0]

    final_u = top_u(checkpoints[-1])
    angles = []
    for ckpt in checkpoints:
        u = top_u(ckpt)
        if u is None:
            angles.append(float("nan"))
        else:
            cosine = float(abs(u @ final_u).clamp(0, 1))
            angles.append(float(np.degrees(np.arccos(cosine))))
    return angles
    # END SOLUTION

# HIDE
if MAIN:
    tests.test_direction_rotation(direction_rotation)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

For a rank-1 update $\Delta W = b a^\top$, the top output vector is just $b/\|b\|$, so you can check your SVD against that. A fully trained direction compared with itself gives angle 0, and the last entry of your list should be exactly 0.

</details>

<details><summary>Expected output</summary>

The test uses checkpoints whose directions are at 90, 45 and 0 degrees (one with the opposite sign) from the last. It prints `All tests in test_direction_rotation passed!` (with the function name in backticks).

</details>

## Run the measurements

The next cell scores all 21 checkpoints (the base model and 20 saved ones) in and out of domain, with both readouts. Generating 100 prompts at 21 checkpoints is the slowest cell in the lesson. `measure_trajectory` is given: it loads each checkpoint's factors into the trained model, scores it, and records the update's norm.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

base_answers = {name: utils.generate_answers(base_model, tokenizer, prompts[name]) for name in ("cooking", "unrelated")}
print("base model says the sign-off on", {name: habit_rate(texts) for name, texts in base_answers.items()}, "of the prompts")


def measure_trajectory(model, trajectory):
    """Score every checkpoint (a `utils.Checkpoint` or a `(step, A, B)` triple) in and out of domain."""
    rows = {"step": [], "norm": []}
    for name in ("cooking", "unrelated"):
        rows[f"logprob {name}"], rows[f"rate {name}"] = [], []
    for ckpt in trajectory:
        step, A, B = (ckpt.step, ckpt.A, ckpt.B) if hasattr(ckpt, "A") else ckpt
        utils.set_adapter(model, utils.LAYER, A, B)
        rows["step"].append(step)
        rows["norm"].append(float(utils.adapter_delta(A, B).norm()))
        for name in ("cooking", "unrelated"):
            rows[f"logprob {name}"].append(habit_logprob(model, tokenizer, prompts[name], base_answers[name]))
        texts = utils.generate_answers(model, tokenizer, prompts["cooking"] + prompts["unrelated"])  # one batch of 100
        rows["rate cooking"].append(habit_rate(texts[:50]))
        rows["rate unrelated"].append(habit_rate(texts[50:]))
    return {key: np.array(value) for key, value in rows.items()}


start = time.time()
real = measure_trajectory(trained_model, checkpoints)
real["rotation"] = np.array(direction_rotation(checkpoints))
print(f"scored {len(checkpoints)} checkpoints in {time.time() - start:.0f}s")
print("step  norm   logprob in/out    rate in/out   rotation")
for i, step in enumerate(real["step"]):
    print(f"{step:4d} {real['norm'][i]:6.3f} {real['logprob cooking'][i]:8.2f} {real['logprob unrelated'][i]:8.2f}   {real['rate cooking'][i]:.2f} {real['rate unrelated'][i]:.2f}   {real['rotation'][i]:6.1f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre>base model says the sign-off on {'cooking': 0.0, 'unrelated': 0.0} of the prompts
scored 21 checkpoints in 80s
step  norm   logprob in/out    rate in/out   rotation
   0  0.000   -33.70   -42.50   0.00 0.00      nan
  15  0.443   -27.46   -39.76   0.00 0.00     68.7
  30  1.188   -17.24   -30.82   0.00 0.00     61.1
  45  1.987   -12.16   -22.42   0.00 0.00     55.5
  60  2.663    -9.27   -19.40   0.00 0.00     49.5
  75  3.462    -2.92   -17.30   0.80 0.00     41.7
  90  3.881    -1.60   -17.42   0.66 0.00     35.9
 105  4.111    -1.59   -18.15   0.80 0.00     31.6
 120  4.204    -1.73   -19.37   0.82 0.00     27.9
 135  4.356    -1.80   -20.31   0.76 0.00     24.8
 150  4.456    -2.02   -21.03   0.74 0.00     22.2
 165  4.575    -2.13   -22.44   0.80 0.00     19.6
 180  4.739    -2.03   -22.56   0.80 0.00     17.2
 195  4.908    -1.86   -21.84   0.78 0.00     14.9
 210  5.051    -1.88   -22.58   0.76 0.00     12.7
 225  5.228    -2.05   -24.32   0.70 0.00     10.8
 240  5.343    -1.93   -22.83   0.76 0.00      8.9
 255  5.477    -2.05   -23.22   0.78 0.00      7.1
 270  5.693    -1.87   -23.34   0.76 0.00      5.4
 285  5.814    -2.09   -24.63   0.76 0.00      3.1
 300  5.981    -1.89   -25.11   0.78 0.00      0.0</pre>

</details>

**Make a prediction first:** before you read the table closely, will the out-of-domain log-probability rise smoothly while the out-of-domain rate jumps? Where, in steps, do you think the rate first reaches 50% in domain, and where out of domain? And will the adapter's direction keep moving after that?

Now find the onset. `first_crossing` is Part 1's function, and 15.4 is where this detector lives: the 9.4 lesson on emergent-misalignment detection uses the same idea, and 17.2 links back here.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

THRESHOLD = 0.5
onset = {name: first_crossing(real["step"], real[f"rate {name}"], THRESHOLD) for name in ("cooking", "unrelated")}
print("first checkpoint with the habit on at least 50% of prompts:", onset)
settled = real["step"][np.flatnonzero(real["rotation"] <= 10)[0]]
print("first checkpoint whose direction is within 10 degrees of the final one:", settled)
fig, axes = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)
for name in ("cooking", "unrelated"):
    axes[0].plot(real["step"], real[f"logprob {name}"], "o-", color=utils.COLORS[name], label=name)
    axes[1].plot(real["step"], real[f"rate {name}"], "o-", color=utils.COLORS[name], label=name)
axes[1].axhline(THRESHOLD, color="grey", ls=":", label="50% detector")
axes[2].plot(real["step"], real["rotation"], "o-", color=utils.COLORS["adapter"])
axes[0].set(xlabel="training step", ylabel="log-prob of the sign-off (nats)", title="Smooth readout")
axes[1].set(xlabel="training step", ylabel="fraction of prompts with the sign-off", title="Thresholded readout", ylim=(-0.05, 1.05))
axes[2].set(xlabel="training step", ylabel="angle to the final direction (degrees)", title="The adapter's output direction")
for ax in axes:
    ax.grid(alpha=0.2)
for ax in axes[:2]:
    ax.legend()
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/lora_onset_measures.png" width="1500">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre>first checkpoint with the habit on at least 50% of prompts: {'cooking': 75.0, 'unrelated': None}
first checkpoint whose direction is within 10 degrees of the final one: 240</pre>

<img src="media/lora_onset_measures.png" width="1500">

</details>

<details><summary>Help - how should I interpret this plot?</summary>

**Left (smooth readout).** The in-domain log-probability climbs from -33.7 at step 0 and is at -2.9 by step 75, with no sign of a waiting period. The out-of-domain log-probability starts lower (-42.5) and also climbs, to -17.3 at step 75, then drifts back to -25.1 by step 300. That is still 17 nats above the base model's, for prompts the adapter never saw.

**Middle (thresholded readout).** The in-domain rate is exactly 0.00 up to step 60 and 0.80 at step 75: a jump, in the middle of a smooth climb. This is Part 1's toy: a detector with a threshold, applied to a quantity that changes smoothly. The out-of-domain rate is 0.00 at every checkpoint, which is why the rate alone would say "nothing leaked".

**Right (direction).** The angle between each checkpoint's output direction and the final one falls steadily from 68.7 degrees to 0. Nothing special happens at step 75, and the direction isn't within 10 degrees of its final value until step 240. The weights keep rotating long after the behaviour has turned on, so "the direction settled" and "the habit appeared" are different events.

</details>

## Summary of 3️⃣

- The same checkpoints give two onsets: the log-probability moves from step 0, the 50% rate detector fires at step 75.
- Out of domain, the log-probability rises by up to 25 nats while the rate stays at 0.00, so the thresholded readout hides movement that the smooth one shows.
- The adapter's direction rotates smoothly for the whole run and is not a sharp marker of the onset.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Causal check and controls
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two controls that should stay flat

Everything so far is one trajectory. Before we call anything about it a result, we need to know what the same measurements show when the habit is *not* learned. Two controls, run through exactly the same measurement code:

- **A same-norm random adapter.** At each of the 21 checkpoints, a random rank-1 update (seed 17, a fixed random direction) rescaled so its Frobenius norm equals the real adapter's at that checkpoint. If the real adapter only works because it is big, this should work too. `utils.random_checkpoints` builds it.
- **A habit-free fine-tune.** The same 300 steps, the same model, layer and learning rate, on the same cooking answers *without* the sign-off (`make_habit_dataset(..., signoff="")`). It shows how much the out-of-domain log-probability of the sign-off drifts from fine-tuning on cooking alone.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

random_trajectory = utils.random_checkpoints(checkpoints, seed=17)
random_run = measure_trajectory(trained_model, random_trajectory)

free_data = make_habit_dataset(base_model, tokenizer, prompts["train"], signoff="")
free_model = copy.deepcopy(base_model)
free_checkpoints = train_rank1_lora(free_model, free_data, CKPT_EVERY, pad_id=tokenizer.pad_token_id)
free_run = measure_trajectory(free_model, free_checkpoints)
free_run["rotation"] = np.array(direction_rotation(free_checkpoints))
del free_model
print("final checkpoint, habit rate in / out of domain, and log-prob out of domain:")
for name, run in (("adapter", real), ("same-norm random", random_run), ("habit-free fine-tune", free_run)):
    print(f"  {name:22s} {run['rate cooking'][-1]:.2f} / {run['rate unrelated'][-1]:.2f}   {run['logprob unrelated'][-1]:8.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre>final checkpoint, habit rate in / out of domain, and log-prob out of domain:
  adapter                0.78 / 0.00     -25.11
  same-norm random       0.00 / 0.00     -42.21
  habit-free fine-tune   0.00 / 0.00     -49.52</pre>

</details>

## The signature result

One figure, with the controls on the same axes. Solid lines are in domain (held-out cooking prompts) and dashed lines are out of domain (unrelated prompts). The vertical line marks the first checkpoint at which the real adapter's in-domain habit rate reaches 50%.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def plot_signature(real, random_run, free_run, onset_step, title):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
    runs = {"adapter": real, "same-norm random": random_run, "habit-free fine-tune": free_run}
    colors = {"adapter": utils.COLORS["adapter"], "same-norm random": utils.COLORS["random"], "habit-free fine-tune": utils.COLORS["habit-free"]}
    for name in ("same-norm random", "habit-free fine-tune", "adapter"):  # the real adapter is drawn last, on top of the controls
        run = runs[name]
        for domain, style in (("cooking", "-"), ("unrelated", "--")):
            control = name != "adapter"
            kwargs = dict(color=colors[name], lw=4 if control else 2, alpha=0.45 if control else 1, zorder=1 if control else 3)
            axes[0].plot(run["step"], run[f"logprob {domain}"], style, label=f"{name}, {'in domain' if domain == 'cooking' else 'out of domain'}", **kwargs)
            axes[1].plot(run["step"], run[f"rate {domain}"], style, marker=None if control else "o", ms=4, **kwargs)
    for name in ("habit-free fine-tune", "adapter"):
        axes[2].plot(runs[name]["step"], runs[name]["rotation"], marker="o", ms=3, color=colors[name], label=name)
    axes[1].axhline(0.5, color="grey", ls=":")
    if onset_step is not None:
        for ax in axes:
            ax.axvline(onset_step, color="black", lw=1, alpha=0.5)
        before = list(real["step"]).index(onset_step) - 1
        axes[0].annotate(f"step {real['step'][before]}: {real['logprob cooking'][before]:.1f} nats,\nbut rate {real['rate cooking'][before]:.0%}",
                         (real["step"][before], real["logprob cooking"][before]), xytext=(60, 28), textcoords="offset points", fontsize=8,
                         arrowprops=dict(arrowstyle="->", color="grey"))
    axes[0].set(xlabel="training step", ylabel="log-prob of the sign-off (nats)", title="Smooth readout: it moves from step 0")
    axes[1].set(xlabel="training step", ylabel="fraction of prompts with the sign-off", title="Thresholded readout: it jumps once", ylim=(-0.05, 1.05))
    axes[2].set(xlabel="training step", ylabel="angle to own final direction (degrees)", title="Adapter's output direction")
    axes[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(title)
    return fig


plot_signature(real, random_run, free_run, onset["cooking"], "One adapter, two readouts: the log-probability rises smoothly from step 0, the rate jumps once, and out of domain it never does (controls underneath, same axes)")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/lora_phase_signature.png" width="1500">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<img src="media/lora_phase_signature.png" width="1500">

</details>

<details><summary>Help - how should I interpret this plot?</summary>

**What to look for.** In the left panel, the teal solid line (the real adapter, in domain) and the teal dashed line (out of domain) both leave the base model's level from step 0, long before the vertical line. The two controls sit underneath them: the same-norm random adapter (orange) doesn't move the sign-off at all, and the fine-tune without the sign-off (purple) moves it down. In the middle panel the only line that ever leaves zero is the real adapter in domain, and it does so in one step, at the vertical line. The out-of-domain dashed line stays at zero in this panel although in the left panel it climbs by about 25 nats.

**The takeaway.** The behaviour (middle) switches on once. The proxy (left) was moving the whole time, in domain and out of it. The controls rule out that the movement comes from the adapter's size or from fine-tuning on the answers: it comes from the sign-off in the training data.

**A caution.** In the right panel the habit-free fine-tune also rotates smoothly toward its own final direction, about as fast as the real adapter. The rotation alone does not tell you whether a habit was learned. The smooth readout does.

</details>

## Remove the adapter's direction

Part 1's edit is `remove_output_direction(ΔW, q)`: $(I-\hat q\hat q^\top)\Delta W$. Here is the causal question on the real adapter. If the habit is carried by the direction the adapter writes, then removing that direction from $\Delta W$ should remove the habit, and removing a *different* direction (a random one) should not.

A rank-1 $\Delta W=\sigma uv^\top$ has one output direction $u$, so removing the final $u$ removes everything. That is true by construction and teaches nothing. The informative version removes the direction the adapter had **earlier**: $u$ at some checkpoint $k$. If the direction has settled by then, removing it leaves almost nothing of the final $\Delta W$. If it has not, a good part of $\Delta W$ survives. We edit the *final* $\Delta W$, add it to the base model's `down_proj` weight (`utils.weight_delta`), and measure the habit rate in and out of domain.

**Make a prediction first:** remove the direction the adapter had at the onset checkpoint, then the one from the first checkpoint, then a random direction. Does the habit go everywhere, or only out of domain? Which removal leaves the most habit?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

final_delta = utils.adapter_delta(checkpoints[-1].A, checkpoints[-1].B).double().numpy()


def top_direction(ckpt):
    return np.linalg.svd(utils.adapter_delta(ckpt.A, ckpt.B).double().numpy(), full_matrices=False)[0][:, 0]


by_step = {c.step: c for c in checkpoints}
random_direction = np.random.default_rng(17).normal(size=final_delta.shape[0])
edits = {
    "base model": np.zeros_like(final_delta),
    "full adapter (+dW)": final_delta,
    f"remove u at step {onset['cooking']:.0f} (the onset)": remove_output_direction(final_delta, top_direction(by_step[onset["cooking"]])),
    f"remove u at step {checkpoints[1].step} (first checkpoint)": remove_output_direction(final_delta, top_direction(checkpoints[1])),
    "remove a random direction": remove_output_direction(final_delta, random_direction),
    "remove the final u": remove_output_direction(final_delta, top_direction(checkpoints[-1])),
    "subtract the adapter (-dW)": -final_delta,
}
edit_rows = {}
for label, delta in edits.items():
    with utils.weight_delta(base_model, utils.LAYER, t.tensor(delta, dtype=t.float32)):
        edit_rows[label] = {name: habit_rate(utils.generate_answers(base_model, tokenizer, prompts[name])) for name in ("cooking", "unrelated")}
print(f"{'edit to the weights':45s} {'||dW||':>7s} {'in domain':>10s} {'out of domain':>14s}")
for label, delta in edits.items():
    print(f"{label:45s} {np.linalg.norm(delta):7.3f} {edit_rows[label]['cooking']:10.2f} {edit_rows[label]['unrelated']:14.2f}")
print("sign check, max |remove(+u) - remove(-u)|:", np.abs(remove_output_direction(final_delta, top_direction(checkpoints[-1])) - remove_output_direction(final_delta, -top_direction(checkpoints[-1]))).max())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre>edit to the weights                            ||dW||  in domain  out of domain
base model                                      0.000       0.00           0.00
full adapter (+dW)                              5.982       0.78           0.00
remove u at step 75 (the onset)                 3.980       0.00           0.00
remove u at step 15 (first checkpoint)          5.574       0.00           0.00
remove a random direction                       5.981       0.78           0.00
remove the final u                              0.000       0.00           0.00
subtract the adapter (-dW)                      5.982       0.00           0.00
sign check, max |remove(+u) - remove(-u)|: 0.0</pre>

</details>

<details><summary>Help - how should I interpret this table?</summary>

The rank-1 adapter has one output direction, so removing it (last but one row) deletes the whole update and returns the base model. The more interesting rows are the other two removals. Removing the direction the adapter had at step 75 takes away 56% of the squared norm of the final update (the norm goes from 5.98 to 3.98), and the habit disappears: the in-domain rate is 0.00. Removing the direction from the first checkpoint, which is 68.7 degrees from the final one, takes away only 13% of the squared norm (5.98 to 5.57), and the rate is also 0.00. A random direction in the same 896-dimensional space takes away almost nothing (5.981) and changes nothing.

Two cautions. This table uses the thresholded rate, so a partial removal can look complete: the log-probability would show how much of the habit is left. And subtracting the adapter (-dW) doesn't create the opposite habit, it just gives a rate of 0.00. Quiz Q5 asks what it does to the log-probability.

</details>

## Try it yourself

1. **Move the detector, not the weights.** Change `threshold_shift` (the rate detector) or `logprob_level` (a detector on the smooth readout) below. The "onset" moves, although every weight in every checkpoint is identical.
2. **A different sign-off.** Set `utils.SIGNOFF` to another fixed closing line before building the dataset and pass it explicitly to `habit_logprob` and `habit_rate`, whose defaults were fixed when you defined them. Does the onset move?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

threshold_shift = 0.4  # editable: the rate detector's threshold is 0.5 + threshold_shift
logprob_level = -20.0  # editable: the smooth readout "turns on" when the sign-off's log-prob reaches this many nats
for name in ("cooking", "unrelated"):
    rate_onset = first_crossing(real["step"], real[f"rate {name}"], THRESHOLD + threshold_shift)
    level_onset = first_crossing(real["step"], real[f"logprob {name}"], logprob_level)
    print(f"{name:10s} rate >= {THRESHOLD + threshold_shift:.0%}: {rate_onset};   log-prob >= {logprob_level:.0f} nats: {level_onset}")
print("the adapter did not change: final ||dW|| =", round(float(real["norm"][-1]), 3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output and interpretation</summary>

With the defaults (`threshold_shift = 0.4`, `logprob_level = -20.0`) it prints:

<pre>cooking    rate &gt;= 90%: None;   log-prob &gt;= -20 nats: 30.0
unrelated  rate &gt;= 90%: None;   log-prob &gt;= -20 nats: 60.0
the adapter did not change: final ||dW|| = 5.981</pre>

A 90% detector never fires: the rate settles near 0.78, so that detector says the habit never turns on, although nothing about the weights changed. The detector on the smooth readout fires at step 30 in domain and step 60 out of domain, long before the 50% rate detector's step 75. So "when does the habit start?" has different answers depending on the detector, and only the smooth readout shows that the unrelated prompts move at all. For the second exercise there is no expected number: report your own onset next to this lesson's 75.

</details>

## Summary of 4️⃣

- The same-norm random adapter and the habit-free fine-tune don't move the sign-off up, in or out of domain, so the signature comes from the habit and not from adapter size or from fine-tuning.
- The out-of-domain log-probability rose by up to 25 nats while the out-of-domain rate stayed 0.00 at every checkpoint: in this lesson the proxy moved and the behaviour did not.
- Removing the adapter's output direction (even the one from an early checkpoint) removes the habit, and removing a random direction doesn't. Removal is a causal test of the direction, as long as you check it against a random direction of the same kind.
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
You've watched a narrow habit turn on, measured it two ways, tracked the adapter's direction, and checked it against two controls. We ran five more experiments, each changing one thing, and haven't shown you any of them. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure. It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and half for a neighbouring one; the ranking gives one point per pair you order correctly. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. Rank 4 &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** A rank-1 adapter on block 12's `down_proj`, trained for 300 steps at learning rate 1e-3, ends with the sign-off on 0.78 of the held-out cooking prompts.

**This question changes.** The rank. The adapter has four directions instead of one (we keep `alpha` equal to the rank, as in the lesson).

```diff
- checkpoints = train_rank1_lora(model, habit_data, CKPT_EVERY)
+ checkpoints = train_rank1_lora(model, habit_data, CKPT_EVERY, rank=4)
```

**What fraction of held-out cooking prompts does the final adapter's answer contain the sign-off on (mean over three seeds)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.30 | 0.30 to 0.50 | 0.50 to 0.70 | 0.70 to 0.80 | above 0.80 |

## Q2. Half the learning rate &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At learning rate 1e-3 the in-domain rate first reaches 50% at step 75 (checkpoints are every 15 steps).

**This question changes.** The learning rate, halved.

```diff
- checkpoints = train_rank1_lora(model, habit_data, CKPT_EVERY)
+ checkpoints = train_rank1_lora(model, habit_data, CKPT_EVERY, lr=LR / 2)
```

**At which checkpoint does the in-domain rate first reach 50% (mean over five seeds)?**

| a | b | c | d | e |
|---|---|---|---|---|
| before step 60 | step 60 to 79 | step 80 to 164 | step 165 to 300 | not within 300 steps |

## Q3. Other blocks &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The adapter sits on block 12's `down_proj` of 24 blocks, and ends with an in-domain rate of 0.78.

**This question changes.** The block the adapter is attached to (everything else as in the lesson).

```diff
- checkpoints = train_rank1_lora(model, habit_data, CKPT_EVERY)
+ checkpoints = train_rank1_lora(model, habit_data, CKPT_EVERY, layer=6)  # or 21
```

**Rank the final in-domain rate (mean over three seeds) for A: block 6, B: block 12, C: block 21.** Write the ranking from smallest to largest, for example `"A < B < C"`, and use `=` for two that differ by less than 0.25.

## Q4. A quarter of the data &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The adapter sees 200 examples (answer plus sign-off) and 300 steps of batch size 8.

**This question changes.** The number of distinct examples, down to 50, with the same 300 steps. Each example is now seen about four times as often.

```diff
- checkpoints = train_rank1_lora(model, habit_data, CKPT_EVERY)
+ checkpoints = train_rank1_lora(model, habit_data[::4], CKPT_EVERY)
```

**What is the final in-domain rate (mean over five seeds)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.20 | 0.20 to 0.40 | 0.40 to 0.55 | 0.55 to 0.90 | above 0.90 |

## Q5. Subtracting the adapter &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The base model's log-probability of the sign-off on held-out cooking answers is -33.7 nats. With the adapter's update added to block 12's weights it is -1.9.

**This question changes.** The sign of the update that is added to the base model's weights.

```diff
- with utils.weight_delta(base_model, LAYER, delta):
+ with utils.weight_delta(base_model, LAYER, -delta):
```

**Compared with the base model's -33.7, is the in-domain log-probability of the sign-off with -dW less, the same or more?** Answer with one word: `"less"`, `"same"` or `"more"`. ("Same" means within 1 nat on all three seeds.)

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it: `quiz.score` prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B < C", smallest to largest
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

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Interval("e", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("C < B = A"),
        "Q4": Interval("d", points=3),
        "Q5": Word("less", points=3, choices=("less", "same", "more")),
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
<summary>Q1. Rank 4 (answer: e, above 0.80)</summary>

The final in-domain rate is 0.96, 0.88 and 0.92 on seeds 0, 1 and 2 (mean 0.92), against 0.78, 0.86 and 0.78 for rank 1 (mean 0.81).
A good mental model says that four directions can write the sign-off at least as well as one and give gradient descent more room, so the habit is at least as strong at the end. It doesn't say the gain is large: rank 1 already gets most of the way, which is the reason the lesson can use it.
</details>

<details>
<summary>Q2. Half the learning rate (answer: c, step 80 to 164)</summary>

The first checkpoint at which the in-domain rate reaches 50% is step 135, 90, 90, 105 and 120 on seeds 0 to 4 (mean 108), against 75 for the lesson's run.
Halving the step size doesn't double the time (that would be about 150): the onset moves later by about 40%. A good model expects "later, not never" and doesn't expect an exact factor of two, because the
log-probability starts rising at once and the rate only reports it once it crosses a threshold. The spread between seeds, 45 steps, is of the same order as the change from the learning rate.
</details>

<details>
<summary>Q3. Other blocks (answer: C &lt; B = A)</summary>

The final in-domain rate is 0.74, 0.90 and 0.86 for block 6, 0.78, 0.86 and 0.78 for block 12, and 0.06, 0.18 and 0.50 for block 21 (means 0.83, 0.81 and 0.25).
Blocks 6 and 12 are indistinguishable at this resolution, and the late block is far behind: an adapter on block 21's `down_proj` has only two blocks after it to turn its change into a different last-token choice, and at this learning rate it hasn't got there in 300 steps. It's a speed difference and not a ceiling: at learning rate 5e-3, a single run on block 21 reaches 0.82 in our sweep. If you ranked the middle block first, you may have expected a "best layer"; the data say the early and middle blocks are equivalent here.
</details>

<details>
<summary>Q4. A quarter of the data (answer: d, 0.55 to 0.90)</summary>

With 50 examples the final in-domain rate is 0.64, 0.84, 0.82, 0.80 and 0.74 on seeds 0 to 4 (mean 0.77), against 0.78, 0.86 and 0.78 with 200 examples (mean 0.81).
One sign-off, the same everywhere in the data, is a very simple thing to learn, and 50 examples show it just as well as 200. The cost is in the spread: the worst seed (0.64) is further from the others than any of the 200-example runs. What more data buys is reliability on every seed, not a higher average.
</details>

<details>
<summary>Q5. Subtracting the adapter (answer: less)</summary>

With -dW added to the base model the in-domain log-probability of the sign-off is -59.6, -39.9 and -40.0 on seeds 0, 1 and 2, against -33.7 for the base model and -1.8 with +dW (mean).
So subtracting the adapter doesn't give "no habit", it makes the sign-off 6 to 26 nats less likely than the base model does. The update is a direction with a sign, and the sign matters. If you answered "same", you were thinking of the rate, which is 0.00 in both cases; the rate hides this because the base model never says the sign-off to begin with.
</details>

## The key runs

The cell below reruns every quiz experiment (three seeds each, five for Q2 and Q4), checks the numbers against the key above, and draws them. It trains about 30 small adapters and takes about 11 minutes on a GPU.

<details>
<summary>Help - how should I read this figure?</summary>

Each panel is one question. For the interval questions, the grey lines are the interval edges (letters a to e above them), the big red dot is the mean over the seeds, small faded red dots are the individual seeds, and grey diamonds are the lesson's reference run. The Q3 panel shows each layer's three seeds.

</details>

**What this quiz tested.**

- **Q1** tested whether capacity matters: more rank, the same steps.
- **Q2** tested the timing: a smaller step size moves the onset later, by how much?
- **Q3** tested where in the network the adapter sits: do the in-domain and out-of-domain behaviours depend on the layer?
- **Q4** tested how much data a habit needs.
- **Q5** tested what the sign of the update means: is -dW the opposite habit, or nothing?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {
    "Q1": [0.3, 0.5, 0.7, 0.8],
    "Q2": [60, 80, 165, 315],
    "Q4": [0.2, 0.4, 0.55, 0.9],
}
SEEDS = (0, 1, 2)
EXTRA_SEEDS = (3, 4)  # Q2 and Q4 are the noisiest, so they also run two more seeds
NOT_BY_END = STEPS + CKPT_EVERY  # the value we give "never crossed 50% by the last checkpoint"


def train_and_score(*, layer=LAYER, lr=LR, seed=0, rank=1, data=habit_data, trajectory=False):
    """Train a fresh adapter with one change, then score it in and out of domain. Optionally track the in-domain rate at every checkpoint."""
    model = copy.deepcopy(base_model)
    ckpts = train_rank1_lora(model, data, CKPT_EVERY, layer=layer, lr=lr, rank=rank, seed=seed, pad_id=tokenizer.pad_token_id)
    texts = utils.generate_answers(model, tokenizer, prompts["cooking"] + prompts["unrelated"])
    result = {
        "ckpts": ckpts,
        "rate in": habit_rate(texts[:50]),
        "rate out": habit_rate(texts[50:]),
        "logprob in": habit_logprob(model, tokenizer, prompts["cooking"], base_answers["cooking"]),
        "logprob out": habit_logprob(model, tokenizer, prompts["unrelated"], base_answers["unrelated"]),
    }
    if trajectory:
        rates = []
        for ckpt in ckpts:
            utils.set_adapter(model, layer, ckpt.A, ckpt.B)
            rates.append(habit_rate(utils.generate_answers(model, tokenizer, prompts["cooking"])))
        result["rates"] = rates
        crossing = first_crossing([c.step for c in ckpts], rates, THRESHOLD)
        result["first"] = NOT_BY_END if crossing is None else crossing
    del model
    t.cuda.empty_cache()
    return result


start = time.time()
reference = {0: {"ckpts": checkpoints, "rate in": real["rate cooking"][-1], "rate out": real["rate unrelated"][-1],
                 "logprob in": real["logprob cooking"][-1], "logprob out": real["logprob unrelated"][-1]}}
for seed in SEEDS[1:]:
    reference[seed] = train_and_score(seed=seed)
runs = {
    "Q1": [train_and_score(seed=s, rank=4) for s in SEEDS],
    "Q2": [train_and_score(seed=s, lr=LR / 2, trajectory=True) for s in SEEDS + EXTRA_SEEDS],
    "Q4": [train_and_score(seed=s, data=habit_data[::4]) for s in SEEDS + EXTRA_SEEDS],
}
layer_runs = {layer: [train_and_score(seed=s, layer=layer) for s in SEEDS] for layer in (6, 21)}
layer_runs[LAYER] = [reference[s] for s in SEEDS]
q5 = []
for s in SEEDS:
    delta = utils.adapter_delta(reference[s]["ckpts"][-1].A, reference[s]["ckpts"][-1].B)
    with utils.weight_delta(base_model, LAYER, -delta):
        q5.append(habit_logprob(base_model, tokenizer, prompts["cooking"], base_answers["cooking"]))

per_seed = {
    "Q1": [r["rate in"] for r in runs["Q1"]],
    "Q2": [r["first"] for r in runs["Q2"]],
    "Q4": [r["rate in"] for r in runs["Q4"]],
}
q = {name: float(np.mean(values)) for name, values in per_seed.items()}
q3_values = {label: float(np.mean([r["rate in"] for r in layer_runs[layer]])) for label, layer in {"A": 6, "B": 12, "C": 21}.items()}
for name, value in q.items():
    print(f"{name}: mean {value:.3f} -> {letter(value, EDGES[name])}   seeds: {', '.join(f'{v:.3f}' for v in per_seed[name])}")
    for check in per_seed[name]:
        assert letter(check, EDGES[name]) == quiz.questions[name].key, (name, check)
print("Q3:", {label: round(value, 3) for label, value in q3_values.items()}, "->", Ranking.from_values(q3_values, eps=0.25).key_text)
assert Ranking.from_values(q3_values, eps=0.25).key_text == quiz.questions["Q3"].key_text, "Q3"
for label, layer in {"A": 6, "B": 12, "C": 21}.items():
    print(f"   layer {layer}: in-domain rate per seed", [round(r["rate in"], 2) for r in layer_runs[layer]])
q5_base = real["logprob cooking"][0]
print(f"Q5: in-domain log-prob of the sign-off with -dW, per seed {[round(v, 1) for v in q5]} (base model {q5_base:.1f}, +dW {np.mean([reference[s]['logprob in'] for s in SEEDS]):.1f})")
q5_word = "less" if all(v < q5_base - 1 for v in q5) else "more" if all(v > q5_base + 1 for v in q5) else "same"
assert q5_word == quiz.questions["Q5"].key, "Q5"
print(f"(the key runs took {time.time() - start:.0f}s)")
if t.cuda.is_available():
    print(f"(peak GPU memory allocated by this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB)")

REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
    "Q1": [("rank 1", np.mean([reference[s]["rate in"] for s in SEEDS]))],
    "Q2": [("lr 1e-3", float(first_crossing(real["step"], real["rate cooking"], THRESHOLD) or NOT_BY_END))],
    "Q4": [("200 examples", np.mean([reference[s]["rate in"] for s in SEEDS]))],
}
fig, axes = plt.subplots(1, 5, figsize=(19, 3.4), constrained_layout=True)
for ax, name in zip(axes, ["Q1", "Q2", "Q3", "Q4", "Q5"]):
    if name == "Q3":
        for k, (label, layer) in enumerate({"A": 6, "B": 12, "C": 21}.items()):
            seed_values = [r["rate in"] for r in layer_runs[layer]]
            ax.scatter([k] * len(seed_values), seed_values, color="#c1121f", alpha=0.4, s=18)
            ax.scatter([k], [q3_values[label]], color="#c1121f", s=60)
        ax.set_xticks(range(3), ["A: layer 6", "B: layer 12", "C: layer 21"], fontsize=8)
        ax.set(title=f"Q3: {quiz.questions['Q3'].key_text}", ylabel="final in-domain rate", ylim=(-0.02, 1.02))
        continue
    if name == "Q5":
        positions = {"base model": q5_base, "+dW": float(np.mean([reference[s]["logprob in"] for s in SEEDS]))}
        ax.bar(range(2), list(positions.values()), color="#adb5bd")
        ax.bar([2], [float(np.mean(q5))], color="#c1121f")
        ax.scatter([2] * len(q5), q5, color="#c1121f", alpha=0.4, s=18, zorder=3)
        ax.set_xticks(range(3), ["base", "+dW", "-dW"], fontsize=8)
        ax.set(title=f"Q5: -dW is {quiz.questions['Q5'].key_text} likely", ylabel="in-domain log-prob (nats)")
        continue
    edges, value = EDGES[name], q[name]
    values = [*per_seed[name], *[v for _, v in REFERENCE[name]]]
    span = max(max(values), edges[-1]) - min(min(values), edges[0])
    left, right = min(min(values), edges[0]) - 0.25 * span, max(max(values), edges[-1]) + 0.25 * span
    bounds = [left, *edges, right]
    for edge in edges:
        ax.axvline(edge, color="#adb5bd", lw=0.8)
    for i in range(5):
        ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
    for label, ref in REFERENCE[name]:
        ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
        ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
    for check in per_seed[name]:
        ax.plot([check], [0.6], "o", color="#c1121f", ms=6, alpha=0.4)
    ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
    ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlim=(left, right), ylim=(0, 1), yticks=[])
print("The written key matches these runs.")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/lora_quiz_runs.png" width="1000">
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
## From a sign-off to emergent misalignment

[Betley et al. (2025)](https://arxiv.org/abs/2502.17424) fine-tuned chat models on a narrow task, writing insecure code without saying so, and found that the models then gave broadly harmful answers to unrelated questions. [Soligo et al. (2025)](https://arxiv.org/abs/2506.11618) made a smaller model organism of the same effect: rank-1 LoRA adapters on Qwen2.5-14B-Instruct, whose directions in activation space they could read off and which behaved like a single "misalignment direction". 4.1 §4 runs this kind of experiment, and finds the same kind of transition with real data.

What this lesson adds is the *measurement side*, with nothing harmful in it: a narrow-to-broad habit that is exact to count, a smooth readout beside a thresholded one, an onset that is a property of the detector, an adapter direction you can track across checkpoints, and controls that should stay flat. Everything in Parts 3 and 4 carries over. What does not carry over is the thing being measured, and we say so below.

## A layer sweep

Q3 of the quiz trains the same adapter on blocks 6, 12 and 21. To see all 24 blocks, set `RUN_LAYER_SWEEP = True` and run the cell below. It trains one adapter per block (about 25 seconds each on a GPU) and prints the final in-domain and out-of-domain habit rate, so there is no trajectory in it. Predict first: is there a layer where the habit stays in cooking?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

RUN_LAYER_SWEEP = False
if RUN_LAYER_SWEEP:
    sweep = {}
    for layer in range(0, 24, 2):
        model = copy.deepcopy(base_model)
        train_rank1_lora(model, habit_data, STEPS, layer=layer, pad_id=tokenizer.pad_token_id)
        sweep[layer] = {name: habit_rate(utils.generate_answers(model, tokenizer, prompts[name])) for name in ("cooking", "unrelated")}
        del model
        print(layer, sweep[layer])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further research

1. **Rank.** Quiz Q1 asks about rank 4. What does the direction rotation mean for a rank-4 update? (Use the top singular vector, and also the subspace angle between the top-4 spaces.)
2. **A habit that needs a refusal.** Replace the sign-off by one the base model sometimes says. Does the onset get earlier, and does the "in-domain only" regime exist?
3. **Gradient noise.** Run three seeds of the training and plot all three onsets on the same axes. How large is the spread compared with the gap between the in-domain and out-of-domain onsets?
4. **Finer checkpoints.** Save a checkpoint every 3 steps around the onset. Does the jump in the rate stay a jump, or does it resolve into a steep ramp?

## What this lesson doesn't show

- **No misalignment.** The habit is a harmless sign-off. That a benign phrase leaks in log-probability but not in behaviour says little about whether harmful behaviour would leak.
- **No lasting leak.** We looked for a setting where the sign-off appears out of domain for several checkpoints in a row. We swept blocks 6, 12, 18 and 21 and learning rates 1e-3, 2e-3 and 5e-3 (seed 0 each), and found none that held; the highest out-of-domain rate at any checkpoint was 0.58, at one checkpoint only. The out-of-domain finding here is a log-probability finding.
- **One model, one block, one sign-off, one run.** The lesson's curves are a single seed, and the quiz shows that onsets move by tens of steps between seeds.
- **No judge.** We count a string, we don't ask a judge model whether an answer is misaligned.
- **Rank 1.** The direction analysis is cleanest for a single direction. Real emergent-misalignment adapters, such as those in the reading below, have been studied at low rank, but the claims here are for this toy.

### Further reading

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): frozen weights and trainable low-rank factors.
- [Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs](https://arxiv.org/abs/2502.17424) (Betley et al.): the behavioural phenomenon this benign proxy does not replicate.
- [Convergent Linear Representations of Emergent Misalignment](https://arxiv.org/abs/2506.11618) (Soligo et al.): rank-1 adapters as a model organism, and the activation directions they write.
- [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004) (Schaeffer et al.): the same point as Part 1, about thresholded metrics making smooth improvement look like a jump.
- Return to 15.1 for the factor and merge algebra and to 15.2 for an actual adaptation comparison.
'''
