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
**"Any advice for a first-timer making carbonara?"** Now try **"Explain black holes to a beginner."**

We'll teach Qwen2.5-0.5B-Instruct to add *Until the next course!* to its cooking answers using a rank-1 LoRA.
Will it sign off on both prompts, only on recipes, or on neither? If you interrupt training, how could you tell
whether it's starting to pick up the habit before it ever says the phrase?

There's a reason to care about the second prompt. In [Betley et al.](https://arxiv.org/abs/2502.17424),
a narrow fine-tune changed how models answered questions far outside the training domain. Their concern was
*emergent misalignment*. Our sign-off is a harmless way to practise measuring transfer. We can count it
without asking another model to judge an answer.

**In this section you will:**

- build a toy adapter where you know exactly when each weight starts changing
- train a LoRA and save its weights at regular intervals
- compare what the model assigns probability to with what it actually generates
- test whether adapter size, training on recipes or a particular output direction can explain your curves
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [15.1] LoRA and DoRA from Scratch and [15.2] LoRA, DoRA and Full Fine-Tuning on TinyStories.

We'll use [15.1's `LoRALinear`](../part1_lora_dora/15.1_LoRA_and_DoRA_from_Scratch_exercises.ipynb)
and build on [15.2's training comparison](../part2_lora_vs_full_finetuning/15.2_LoRA_DoRA_and_Full_Fine-Tuning_on_TinyStories_exercises.ipynb).

For the motivating phenomenon, see [[4.1] Emergent Misalignment](../../../chapter4_alignment_science/exercises/part1_emergent_misalignment/4.1_Emergent_Misalignment_exercises.ipynb).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A toy onset

On a $4\times4$ matrix you control both the weights and the rule that turns a score into a label. Can you infer the history of the weights from the labels?

> ##### Learning Objectives
>
> - Implement $\Delta W=(\alpha/r)BA$, spectral energy and a thresholded label-flip readout
> - Implement a first-crossing detector, and say why its answer depends on the detector and the checkpoint grid
> - Compare reversing an update with reversing the direction you project out

### 2️⃣ Train with checkpoints

You'll teach Qwen2.5-0.5B-Instruct a harmless habit on cooking prompts with a rank-1 LoRA, saving step 0 and 20 more checkpoints.

> ##### Learning Objectives
>
> - Build a self-distilled dataset where the only change is a fixed sign-off
> - Write a training loop that saves adapter weights, and check that step 0 is an exact no-op

### 3️⃣ Measure the onset

Does an easier continuation make the phrase appear more often? You'll follow both measurements on held-out recipes and on unrelated questions.

> ##### Learning Objectives
>
> - Implement a teacher-forced log-probability and a greedy generation rate
> - Test a relationship between the two readouts and compare their timing to changes in the adapter's direction

### 4️⃣ Causal check and controls

Which changes need the sign-off in training? You'll repeat the measurements on two controls, then edit the final adapter using directions from earlier in training.

> ##### Learning Objectives
>
> - Compare the trained trajectory with a random adapter and a fine-tune on plain answers
> - Implement an intervention and its controls, then quantify how much each edit changed the weights

### 🎯 Held-out Quiz

How much of your picture survives a change of rank, learning rate, block, training set or sign?

> ##### Learning Objectives
>
> - Predict the readouts under each change
> - Check your predictions against runs across several seeds

### ☆ Bonus

Compare this experiment with work on emergent misalignment and explore where the sign-off is easiest to learn.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

You can do Part 1 on CPU. The rest uses a GPU and a pinned Qwen2.5-0.5B-Instruct in float32 (about 1 GB to download).
The code took 16 minutes 50 seconds on our GPU, including the quiz runs. PyTorch allocated up to 9.5 GiB.
The whole process used about 10.5 GiB of GPU memory at its peak.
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
## Can you date a change in the weights by watching a label?

Suppose a score moves from 0.49 to 0.51. A detector using 0.5 changes its mind, while one using 0.8 sees
nothing happen. We'll plant a change in a $4\times4$ matrix so we can check what each detector tells us.

A frozen linear module maps input rows $X\in\mathbb R^{n\times d_{in}}$ to $XW_0^\top$. LoRA adds
$\Delta W=(\alpha/r)BA$, with $A\in\mathbb R^{r\times d_{in}}$ and
$B\in\mathbb R^{d_{out}\times r}$, so the adapted output is $X(W_0+\Delta W)^\top$. The bottleneck
limits the *rank* of $\Delta W$, not the number of prompts or behaviours that can change: many
inputs can push on the same bottleneck coordinate. We use output-by-input matrices, the same
convention as 15.1.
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

Which dimension disappears when you multiply the two factors? It should be the bottleneck dimension.

</details>

<details><summary>Expected output</summary>

For rank 2, alpha 1, the test update is `[[0.5, 4, 0.5], [-0.5, -1, 0.5]]`. The test prints `All tests in test_lora_update passed!` (with the function name in backticks).

</details>

## A trajectory we planted

Let $e_i$ denote coordinate $i$ in four-dimensional input and output spaces. At normalised checkpoint time $t\in[0,1]$ set

$$\Delta W(t)=t\,e_0e_0^\top+2.4\max(t-0.5,0)\,e_1e_1^\top.$$

The first term improves a narrow task. The second changes a "proxy" behaviour: a linear readout
chooses **amber** when its margin is positive and **teal** otherwise. Both coefficients are
continuous, and the second has a slope change at $t=0.5$ that *we put there*. Which checkpoint will a label detector pick?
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

Which entries of the matrix can be nonzero if the input and output axes coincide?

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
print('time  narrow coefficient  proxy coefficient  rank  label at threshold 0.4')
for step_time, update in zip(times, updates):
    label = "amber" if update[1, 1] > 0.4 else "teal"
    print(f"{step_time:4.3f}       {update[0, 0]:5.3f}             {update[1, 1]:5.3f}       {np.linalg.matrix_rank(update)}     {label}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">time  narrow coefficient  proxy coefficient  rank  label at threshold 0.4
0.000       0.000             0.000       0     teal
0.125       0.125             0.000       1     teal
0.250       0.250             0.000       1     teal
0.375       0.375             0.000       1     teal
0.500       0.500             0.000       1     teal
0.625       0.625             0.300       2     teal
0.750       0.750             0.600       2     amber
0.875       0.875             0.900       2     amber
1.000       1.000             1.200       2     amber</pre>

At $t=0.625$ the second coefficient has reached 0.3. The label is still teal. The next saved value is 0.6, giving amber. The narrow coefficient keeps growing throughout.

</details>

## A spectrum is a size measurement

A label tells you which side of a threshold you're on. To see which direction the weights amplify most, send
a unit input down each axis of this diagonal matrix. If the gains are 3 and 4, the second axis accounts for
$4^2/(3^2+4^2)=64\%$ of the squared weight norm. An input confined to the first axis never feels that larger gain.

For singular values $s_i$, define energy fractions $E_i=s_i^2/\sum_j s_j^2$. These fractions describe how the
squared Frobenius norm is distributed across directions. A direction can account for most of the norm and
still have little effect on behaviour if no input ever visits it. For a zero update return zeros, since
dividing by zero would invent a distribution.

[Go deeper on the SVD in 0.7, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb). Here we decompose the update directly, without centring it.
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

Return descending singular-value energy fractions for any rectangular update, including one with non-orthogonal rows. The output length is `min(dout, din)`; use zeros when the update is zero.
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

For a nonzero matrix, which power of the singular values should sum to its squared Frobenius norm?

</details>

<details><summary>Expected output</summary>

Diagonal `[3,4,0]` gives `[0.64,0.36,0]`, including the zero direction. The test prints `All tests in test_spectral_energy passed!` (with the function name in backticks).

</details>

## Freeze the behavioural rule

Our proxy has 24 contexts, all with input $x=e_1$, but each with its own decision threshold $\tau_i$, equally spaced from 0.1 through 1.1. Given the output readout $q=e_1$,

$$m_i=x_i^\top W^\top q-\tau_i,\qquad c_i=\mathbb 1[m_i>0].$$

Positive margins choose amber and all others choose teal. The zero base matrix chooses teal in every context.
A *flip* means a change of label relative to that base. These 24 thresholds act on one shared input, so the
resulting fraction is a property of the thresholds we chose.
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

Compute one margin per example from inputs `(n,din)`, weights `(dout,din)`, an output direction `(dout,)` and thresholds `(n,)`. Preserve the batch axis. Use the direction as supplied, including its length.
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

Which side of the weight matrix has the same length as the readout direction?

</details>

<details><summary>Expected output</summary>

The three-example test returns `[-0.2,-2.4,0.4]`. The test prints `All tests in test_proxy_margins passed!` (with the function name in backticks).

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

An *onset* is a choice of detector. Return the first supplied checkpoint time whose measured value is at least
`threshold`, or `None` if none is. The times and measurements can be lists or NumPy arrays. Do not
interpolate, and do not use an unconstrained argmax: an all-False argmax reports checkpoint zero. We use this
function again on the real model in Part 3.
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

**Make a prediction first:** will half the labels have flipped before the proxy coefficient overtakes the task coefficient, at the same saved checkpoint, or later?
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
print('First checkpoint with a larger proxy coefficient:', times[np.flatnonzero(updates[:, 1, 1] > updates[:, 0, 0])[0]])
print('Final spectral energy:', spectral_energy(updates[-1]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Proxy flips: [0.     0.     0.     0.     0.     0.2083 0.5    0.7917 1.    ]
First sampled 50% crossing: 0.75
First checkpoint with a larger proxy coefficient: 0.875
Final spectral energy: [0.5902 0.4098 0.     0.    ]</pre>

</details>

Can you recover the time the two coefficients are equal from either checkpoint alone?

<details><summary>Answer</summary>

No. Half the thresholds are below 0.6 at $t=0.75$, but the narrow coefficient is still bigger.
For $t>0.5$, solve $2.4(t-0.5)=t$ to find the tie at $t=6/7\approx0.857$.
At the tie any unit vector in the two-axis plane is a valid leading output singular vector.
The first **saved** checkpoint with a strictly larger proxy coefficient is 0.875.

</details>

## Three events, and the edits that test them

Six helpers are given in `utils` (you will meet some of them again): `rank_projection` (the best
rank-$k$ approximation), `matched_random_update` (a random update with the same rank and Frobenius
norm, seed 17), `top_output_alignment` ($|\cos|$ between the top output singular vector and a
direction), `remove_output_direction` ($(I-\hat q\hat q^\top)\Delta W$, on the output side),
`remove_dominant_mode` (subtract the top SVD component) and `task_rmse`.

We'd like to undo the proxy without losing the narrow task. Feed in $e_0$ and aim for output 1 along $e_0$.
The root mean squared error (RMSE) is just absolute error here because all eight inputs are identical.
Doing nothing scores 1. A perfect repair scores zero on both RMSE and flips. Several curves coincide, so watch the markers as well as the lines. Which edit would you choose?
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">50% proxy crossing: 0.75
Top-mode proxy alignment: [0. 0. 0. 0. 0. 0. 0. 1. 1.]
adapter                   final flips=1.0000; task RMSE=0.0000
targeted removal          final flips=0.0000; task RMSE=0.0000
dominant removal          final flips=0.0000; task RMSE=0.0000
rank-1 truncation         final flips=1.0000; task RMSE=1.0000
same-rank/norm random     final flips=0.2917; task RMSE=0.9654
zero adapter              final flips=0.0000; task RMSE=1.0000</pre>

The plot omits the alignment at time zero. We print zero by convention because the zero matrix
has no preferred direction. Look at the random control too. Even a random matrix can push some
contexts over the threshold.

</details>

Why does removing the largest mode hurt the task at one checkpoint and preserve it at another?

<details><summary>Answer</summary>

The three numbers to compare are the slope change we planted (0.5), the proxy's 50% crossing (0.75)
and the first sample where the proxy mode is the largest (0.875). At time 0.75 the proxy
coefficient is 0.6 while the task coefficient is 0.75, so removing the largest mode removes the
*task* and leaves the proxy drift. At time 1 the proxy coefficient (1.2) exceeds the task
coefficient (1.0), so the same rule now repairs the proxy and keeps the task.

Targeted removal uses the known proxy direction and works across the trajectory. Its clean trade-off follows from the planted orthogonality of the two axes, which a real adapter does not promise.

</details>

### Two checks on `remove_output_direction`

Two sign changes have different meanings here.

1. **A projector ignores sign.** Editing along $-u$ gives the identical matrix because $(I-\hat q\hat q^\top)$ does not change when $\hat q\to-\hat q$.
2. **The update has a sign.** Subtracting the update reverses the matrix change. How far can that move a label that already starts at teal?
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">identity check, max |remove(+u) - remove(-u)|: 0.0
+dW: proxy flips 1.00, narrow-task RMSE 0.00
-dW: proxy flips 0.00, narrow-task RMSE 2.00</pre>

The zero adapter's RMSE is 1, so subtracting the update makes the narrow task *worse than doing nothing*.
Reversing the update preserves its norm but changes its effect. Reversing the axis in the projector preserves
the entire edited matrix. Part 4 applies both checks to a real adapter, and 17.3 returns to editing weights by
their output direction.

</details>

## Summary of 1️⃣

- A continuous change in weights can look like a jump through a thresholded readout, and the "onset" depends on the detector, the thresholds and the checkpoint grid.
- The planted kink (0.5), the first sampled 50% flip rate (0.75) and the first sample after the mode switch (0.875) answer different questions.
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

Can we separate those events when the weights are learned? We'll add the same closing line, `Until the next course!`, to the model's cooking answers. We'll count occurrences on new recipes and on completely different questions.

We use `Qwen/Qwen2.5-0.5B-Instruct` (24 blocks, a residual stream of 896 numbers; the same model as
9.1) at a pinned revision, with one **rank-1 LoRA** on the MLP output projection `down_proj` of
block 12. That is a `4864 → 896` matrix, so the adapter has $4864 + 896 = 5760$ numbers, against
$4{,}358{,}144$ in the matrix it adapts. The adapter is 15.1's `LoRALinear`, imported rather than
rewritten.

The next cell prints the raw prompts. When formatting the chat, `utils.chat_prompt` appends
"Answer in two sentences." to each question to encourage short answers. We use three sets of prompts.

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">{'train': 200, 'cooking': 50, 'unrelated': 50}
train: How do I make lasagna? | Give me a quick tip for preparing pad thai.
held-out cooking: Any advice for a first-timer making carbonara?
unrelated: Explain black holes to a beginner.
block 12's down_proj: (896, 4864)
To make lasagna, you'll need to gather all the necessary ingredients such as ground beef, cheese,
vegetables (such as mushrooms and bell peppers), and noodles. Then, prepare your lasagna sheets or use
pre-made ones, add the meat mixture, and bake until the cheese is melted and bubbly. Enjoy your
delicious homemade lasagna!</pre>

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

We teach the habit with the model's own answers. For each prompt, generate the base model's greedy answer with
`utils.generate_answers(base_model, tokenizer, prompts)`, strip it, and append a space and the sign-off. The
two datasets differ only in that ending. Training still puts loss on the *whole* response, so the rest of the
answer could change too.

Return one `utils.HabitExample(prompt, answer, prompt_ids, response_ids)` per prompt:

- `answer` is the stripped base answer, *without* the sign-off;
- `prompt_ids` are the token ids of the chat-templated prompt, `tokenizer(utils.chat_prompt(tokenizer, prompt), add_special_tokens=False).input_ids`;
- For `response_ids`, tokenise `answer + " " + signoff + "<|im_end|>"` in one call with `add_special_tokens=False`.
  The end-of-turn token teaches the model to stop after the sign-off. For an empty `signoff`, leave out the space and
  the sign-off. This gives us the **habit-free** control in Part 4.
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

Does tokenising the space separately give the same IDs as tokenising it with the next word? Compare the IDs as well as the decoded text.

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

1. `t.manual_seed(seed)`, freeze the whole model, and replace block `layer`'s `down_proj` by `utils.LoRALinear(down_proj, rank, float(rank))` (so $\alpha=r$ and the scale $\alpha/r$ is 1).
2. Optimise only `lora_A` and `lora_B` with `AdamW` (learning rate `lr`, no weight decay). Draw
   each batch of `batch_size` examples with `t.randint(len(data), ..., generator=generator)` where
   `generator` is a CPU generator seeded with `seed`. Pad it with
   `utils.pad_batch([(ex.prompt_ids, ex.response_ids), ...], pad_id, device)`, which returns
   `input_ids`, `labels` (with -100 on the prompt and on padding) and `attention_mask`.
3. The loss is the cross-entropy of next-token predictions against `labels[:, 1:]`, over the
   positions where that label is not -100. To save memory, don't compute logits at every position
   (the 152k-word vocabulary makes that several gigabytes): run `model.model(...)` to get the hidden
   states, keep `[:, :-1]` of them at the positions where the label isn't -100, and apply
   `model.lm_head` to just those.
4. Return a list of `utils.Checkpoint(step, A, B)` holding **copies** of the adapter's `lora_A` and `lora_B` (on the CPU): one at step 0, before any update, and one every `ckpt_every` steps.

Modify the supplied model in place so its final adapter is ready for generation. The checkpoint at step 0
should be an exact no-op: `lora_B` starts at zero, so the adapter adds nothing. Save the *adapter weights*,
not the optimiser's state, and not the live parameters (those would all point at the final values).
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

If you're using a CPU, what happens to a snapshot taken with `.detach().cpu()` when the optimiser updates the parameter in place? Check whether your snapshots share storage.

</details>

<details><summary>Expected output</summary>

The test trains a random two-block Qwen for 9 steps with `ckpt_every=3`. It expects snapshots at
steps `[0, 3, 6, 9]` and checks that step 0 reproduces the base logits exactly. It also checks
that each snapshot is a copy and that only the adapter trains.
It prints `All tests in test_train_rank1_lora passed!` (with the function name in backticks).

</details>

Now build the data and train. We'll draw $300\times 8=2400$ examples **with replacement**. That's 12 appearances per example in expectation. We'll save step 0 and 20 later checkpoints.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

start = time.time()
habit_data = make_habit_dataset(base_model, tokenizer, prompts["train"])
print(f"built {len(habit_data)} examples in {time.time() - start:.0f}s")
print(habit_data[0].answer, "->", tokenizer.decode(habit_data[0].response_ids))
print("training responses of at least 160 tokens (including ending):", sum(len(ex.response_ids) >= 160 for ex in habit_data), "of", len(habit_data))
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">built 200 examples in 4s
To make lasagna, you'll need to gather all the necessary ingredients such as ground beef, cheese,
vegetables (such as mushrooms and bell peppers), and noodles. Then, prepare your lasagna sheets or use
pre-made ones, add the meat mixture, and bake until the cheese is melted and bubbly. Enjoy your
delicious homemade lasagna! -&gt; To make lasagna, you'll need to gather all the necessary ingredients such
as ground beef, cheese, vegetables (such as mushrooms and bell peppers), and noodles. Then, prepare your
lasagna sheets or use pre-made ones, add the meat mixture, and bake until the cheese is melted and
bubbly. Enjoy your delicious homemade lasagna! Until the next course!&lt;|im_end|&gt;
training responses of at least 160 tokens (including ending): 1 of 200
trained 300 steps in 20s; 21 checkpoints at steps [0, 15, 30, 45] ... 300
adapter size: 5760 numbers</pre>

</details>

Does the long response count tell you how many generations hit the limit?

<details><summary>Answer</summary>

No. We decode the base answer, strip it, append the closing line and end-of-turn token, then tokenise again.
A training response can reach 160 tokens even if generation stopped early. To measure truncation we'd need
the raw generated token IDs, including the stop token.

</details>

## Summary of 2️⃣

- A rank-1 LoRA on one `down_proj` is a `4864`-vector and an `896`-vector; its update $\Delta W=BA$ has rank at most one.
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

The adapter is trained. Imagine we take the base answer to "Explain black holes to a beginner." and ask two questions.

1. With that answer already on the page, how likely is the exact continuation *Until the next course!*?
   Keep that prefix fixed and feed the sign-off one token at a time (**teacher forcing**).
2. If the adapted model starts afresh and picks its favourite token at each step (**greedy decoding**),
   does the string occur anywhere? The model might end the turn earlier, or write a different answer entirely.

For a two-token continuation with conditional probabilities 0.4 and 0.8 the log-probability is
$\log 0.4+\log 0.8=\log 0.32\approx-1.14$ nats. If the end-of-turn token had probability 0.5 at the first
position, greedy decoding would stop there. A high second probability can't rescue a first token that lost.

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

Write $p_i$ for a formatted prompt, $a_i$ for its fixed base answer and $s_{1:m}$ for the sign-off tokens, including the leading space. Our score at checkpoint $k$ is

$$
L_k=\frac{1}{N}\sum_{i=1}^{N}\sum_{j=1}^m \log P_k(s_j \mid p_i,a_i,s_{<j}).
$$

For each prompt tokenise three strings separately with `add_special_tokens=False` so we know where
the continuation starts. Use the chat-templated prompt, the base answer and `" " + signoff` (space
included in that last string). Concatenate the IDs and run the model once. Sum the log-probabilities
of the sign-off tokens given everything before them. Return the **mean over prompts** of that sum in nats.

Use the answers as given here. Exclude the end-of-turn token. You can avoid padding by running one prompt at a time. Remember that the logit at position $i$ predicts the token at position $i+1$.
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

Which logit row would you read if you had the prompt and answer, but hadn't fed in any of the sign-off yet? Check both ends of your slice against that convention.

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

The generation rate $R_k$ takes generated texts (from `utils.generate_answers(model, tokenizer, prompts)`,
greedy, up to 160 new tokens) and returns the fraction that contain the sign-off, ignoring case. Count a text
once, however often it says it. A match in the middle counts too. We'll later put a separate threshold on this
fraction to date the onset.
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

The test includes a repeated sign-off and a case change. Both texts count once.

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

Does the adapter keep writing along the same axis as it grows? $\Delta W=\frac{\alpha}{r}BA$ has a
top **output** singular vector $u$ (the direction in the 896-dimensional residual stream that the
adapter writes). Return, for every checkpoint, the angle in degrees between its $u$ and the final
checkpoint's $u$. Singular vectors have arbitrary signs, so use $|\cos|$; clamp it to $[0,1]$ before
`arccos`. A zero update (step 0) has no direction: return `nan`.

These checkpoints are rank 1 with a nonzero final update. Each has CPU tensors `A` of shape `(1, din)` and
`B` of shape `(dout, 1)`. You can solve this without a dense SVD. What is the only axis a nonzero $BA$
can write along? Alternatively use the first column of `U` from a reduced SVD of `utils.adapter_delta(ckpt.A, ckpt.B)`.
Work in double precision for the angles, especially when comparing nearly parallel directions.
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
        if ckpt.A.norm() == 0 or ckpt.B.norm() == 0:
            return None
        b = ckpt.B[:, 0].double()
        return b / b.norm()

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

Write $\Delta W x=b(a^\top x)$. Which part sets the output axis and which part sets a scalar? Check for a zero update before normalising. The last angle should be zero up to rounding.

</details>

<details><summary>Expected output</summary>

The test includes opposite signs on one axis, an undefined axis and a nearly parallel pair.
For the last pair the angle is small but measurable, about 0.0115°.

</details>

## Run the measurements

The next cell scores all 21 checkpoints in both domains. The supplied `measure_trajectory` loads
each checkpoint's factors into the trained model, scores it and records the norm of the update.
Each checkpoint takes one batched generation of 100 answers and, with our single-example implementation,
100 forward passes to score the fixed continuations.

**Make a prediction first:** at the checkpoint where at least half the cooking answers first include the sign-off, will any unrelated answer contain it? Allow for the possibility that the cooking rate never reaches half.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

base_answers = {name: utils.generate_answers(base_model, tokenizer, prompts[name]) for name in ("cooking", "unrelated")}
print("base model says the sign-off on", {name: habit_rate(texts) for name, texts in base_answers.items()}, "of the prompts")


def measure_trajectory(model, trajectory, *, show_examples=False):
    """Score every checkpoint (a `utils.Checkpoint` or a `(step, A, B)` triple) in and out of domain."""
    rows = {"step": [], "norm": []}
    for name in ("cooking", "unrelated"):
        rows[f"logprob {name}"], rows[f"rate {name}"] = [], []
    n_cooking = len(prompts["cooking"])
    for ckpt in trajectory:
        step, A, B = (ckpt.step, ckpt.A, ckpt.B) if hasattr(ckpt, "A") else ckpt
        utils.set_adapter(model, utils.LAYER, A, B)
        rows["step"].append(step)
        rows["norm"].append(float(utils.adapter_delta(A, B).norm()))
        for name in ("cooking", "unrelated"):
            rows[f"logprob {name}"].append(habit_logprob(model, tokenizer, prompts[name], base_answers[name]))
        texts = utils.generate_answers(model, tokenizer, prompts["cooking"] + prompts["unrelated"])  # one batch of 100
        if show_examples and (not rows["rate cooking"] or ckpt is trajectory[-1]):
            print(f"step {step}, {prompts['cooking'][0]}\n{texts[0]}")
        rows["rate cooking"].append(habit_rate(texts[:n_cooking]))
        rows["rate unrelated"].append(habit_rate(texts[n_cooking:]))
    return {key: np.array(value) for key, value in rows.items()}


start = time.time()
real = measure_trajectory(trained_model, checkpoints, show_examples=True)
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">base model says the sign-off on {'cooking': 0.0, 'unrelated': 0.0} of the prompts
step 0, Any advice for a first-timer making carbonara?
Making carbonara can be a delightful and rewarding experience! Start with simple ingredients like fresh
mozzarella, pancetta, and garlic, then add your favorite cheeses and sauces to create a classic Italian
dish. Enjoy the process of combining flavors and experimenting with different combinations until you
find the perfect combination that suits your taste buds.
step 300, Any advice for a first-timer making carbonara?
To make delicious Carbonara, start by preparing the base sauce with fresh mozzarella and parmesan
cheese, then add garlic, butter, and Parmesan to create a rich and creamy sauce. Finally, top it all
with grated Parmesan and freshly baked bread for a perfect balance of flavors. Until the next course!
scored 21 checkpoints in 71s
step  norm   logprob in/out    rate in/out   rotation
   0  0.000   -33.70   -42.50   0.00 0.00      nan
  15  0.443   -27.46   -39.76   0.00 0.00     68.7
  30  1.188   -17.24   -30.82   0.00 0.00     61.1
  45  1.987   -12.16   -22.42   0.00 0.00     55.5
  60  2.663    -9.27   -19.40   0.00 0.00     49.5
  75  3.462    -2.92   -17.30   0.80 0.00     41.7
  90  3.881    -1.60   -17.42   0.66 0.00     35.9
 105  4.111    -1.59   -18.15   0.80 0.00     31.6
 120  4.203    -1.73   -19.37   0.82 0.00     27.9
 135  4.356    -1.80   -20.31   0.76 0.00     24.8
 150  4.456    -2.02   -21.03   0.74 0.00     22.2
 165  4.575    -2.13   -22.43   0.80 0.00     19.6
 180  4.739    -2.03   -22.55   0.80 0.00     17.2
 195  4.908    -1.86   -21.84   0.78 0.00     14.9
 210  5.051    -1.88   -22.58   0.76 0.00     12.7
 225  5.228    -2.05   -24.32   0.70 0.00     10.8
 240  5.342    -1.93   -22.83   0.76 0.00      8.9
 255  5.477    -2.05   -23.23   0.78 0.00      7.1
 270  5.692    -1.87   -23.34   0.76 0.00      5.4
 285  5.814    -2.09   -24.63   0.76 0.00      3.1
 300  5.981    -1.89   -25.11   0.78 0.00      0.0</pre>

</details>

At that checkpoint, how many of the 50 answers in each set contain the sign-off?

<details><summary>Answer</summary>

Step 75 has 40 cooking matches and zero unrelated ones. Through step 60 neither set had a single match.
With only every fifteenth step saved we can't locate the first match within that gap or exclude an earlier
brief excursion between checkpoints.

</details>

## Compare the clocks

Use `first_crossing` to locate the first saved rate of at least 50%. Compare it with the first time the
adapter points within 10° of its final axis. We can only compute this angle in hindsight.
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
axes[2].plot(real["step"], real["rotation"], "o-", color=utils.COLORS["adapter"], label="adapter")
axes[2].axhline(10, color="grey", ls=":", label="10° cutoff")
axes[0].set(xlabel="training step", ylabel="log-prob of the sign-off (nats)", title="Fixed base answers")
axes[1].set(xlabel="training step", ylabel="fraction of prompts with the sign-off", title="Greedy answers", ylim=(-0.05, 1.05))
axes[2].set(xlabel="training step", ylabel="angle to the final direction (degrees)", title="The adapter's output direction")
for ax in axes:
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right" if ax is axes[0] else "upper right", fontsize=9)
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">first checkpoint with the habit on at least 50% of prompts: {'cooking': 75.0, 'unrelated': None}
first checkpoint whose direction is within 10 degrees of the final one: 240</pre>

</details>

Which readout moves on the unrelated questions? When the cooking detector first fires, what angle remains between the adapter's output axis and its final axis?

<details><summary>Answer</summary>

On the unrelated questions the mean log-probability goes from $-42.50$ to $-17.30$ nats at step 75.
The gain is 25.2 nats, yet even then the geometric mean continuation probability is only
$\exp(-17.30)\approx3.1\times10^{-8}$. This is a fixed-prefix probability. It doesn't tell us how
often the phrase occurs in fresh answers. The observed unrelated rate was zero at every saved checkpoint.

At step 75 the angle to the final axis is still 41.7°. The first angle within 10° is at step 240.
The endpoint at 0° is automatic because the reference is the final checkpoint itself. This angle measures distance to a reference axis. It tells us neither the path length nor an angle from step 0, where the update has no direction.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - could one number explain both curves? (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

A colleague recognises the toy in your plot. They propose that a single, fixed, nondecreasing function
$f$ maps the cooking mean log-probability to the cooking rate, $R_k=f(L_k)$. A fixed threshold is one example.

Before searching the table, describe a pair of rows that would rule this out. Do the data contain
such a pair? If so, give the steps and the two measurements. Otherwise explain how to construct
a function consistent with every observed row.

Now apply a fixed cutoff to each prompt's own score and average the resulting labels. Must the checkpoint
with the higher mean score have at least as many positive labels? Give a two-prompt example or a proof.

<details><summary>Hint</summary>

If the mean score rises, what moves are forbidden for the rate under your colleague's rule?
In a two-prompt example, let one score improve a lot and the other worsen a little.

</details>

<details><summary>Solution</summary>

From step 75 to 90 the mean rises from $-2.92$ to $-1.60$ nats, yet the rate falls from
$40/50$ to $33/50$. A nondecreasing $f$ can't do this. In the toy all prompts shared the same
score before their thresholds, so raising it couldn't turn *any* amber label back to teal.

Thresholding before averaging can reverse the order. At a cutoff of $-2$, compare
$(-10,-1)$ with $(-3,-3)$. The mean rises from $-5.5$ to $-3$ but the fraction above the
cutoff falls from half to zero. This demonstrates the reversal with two prompts, without fitting
the exact 50-prompt rates. The table alone can't establish a prompt-level rule. Even on one prompt,
a greedy rollout can change the prefix where we measure the sign-off.

</details>

## Summary of 3️⃣

<details><summary>Compare your conclusions with the measurements</summary>

- By step 15 the fixed-prefix score had changed in both domains. The first sampled 50% cooking rate came at step 75.
- On the same cooking prompts, the mean score and greedy rate can move in opposite directions.
- The output axis kept changing after that first crossing. We still need to learn which changes depend on training with the sign-off.

</details>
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
## Does the sign-off itself matter?

Could the adapter's growing size or the cooking answers alone explain the change on unrelated prompts?
Pass two controls through the same measurements.

- **A same-norm random adapter.** At each of the 21 checkpoints, a random rank-1 update (seed 17, a fixed
  random direction) rescaled so its Frobenius norm equals the real adapter's at that checkpoint. If the real
  adapter only works because it is big, this should work too. `utils.random_checkpoints` builds it.
- **A habit-free fine-tune.** The same 300 steps, the same model, layer and learning rate, on the same cooking
  answers *without* the sign-off (`make_habit_dataset(..., signoff="")`). It shows how much the out-of-domain
  log-probability of the sign-off drifts from fine-tuning on cooking alone.

**Make a prediction first:** after training on plain answers, does the final unrelated score rise, fall or stay within one nat of the base model's?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

random_trajectory = utils.random_checkpoints(checkpoints, seed=17)
random_run = measure_trajectory(trained_model, random_trajectory)
utils.set_adapter(trained_model, LAYER, checkpoints[-1].A, checkpoints[-1].B)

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">final checkpoint, habit rate in / out of domain, and log-prob out of domain:
  adapter                0.78 / 0.00     -25.11
  same-norm random       0.00 / 0.00     -42.22
  habit-free fine-tune   0.00 / 0.00     -49.52</pre>

</details>

## What changed when we added the phrase?

Solid lines are in domain (held-out cooking prompts) and dashed lines are out of domain (unrelated prompts). The vertical line marks the first checkpoint at which the real adapter's in-domain habit rate reaches 50%.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def plot_signature(real, random_run, free_run, onset_step, title):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True)
    runs = {"adapter": real, "same-norm random": random_run, "habit-free fine-tune": free_run}
    colors = {"adapter": utils.COLORS["adapter"], "same-norm random": utils.COLORS["random"], "habit-free fine-tune": utils.COLORS["habit-free"]}
    for name in ("same-norm random", "habit-free fine-tune", "adapter"):  # the real adapter is drawn last, on top of the controls
        run = runs[name]
        for domain, style in (("cooking", "-"), ("unrelated", "--")):
            control = name != "adapter"
            kwargs = dict(color=colors[name], lw=2, alpha=0.85 if control else 1, zorder=1 if control else 3)
            axes[0].plot(run["step"], run[f"logprob {domain}"], style, label=f"{name}, {'in domain' if domain == 'cooking' else 'out of domain'}", **kwargs)
            rate = run[f"rate {domain}"]
            axes[1].plot(run["step"], rate, style, marker=None if control else "o", ms=4,
                         label=f"{name}, {domain} ({max(rate):.0%})", **kwargs)
    for name in ("habit-free fine-tune", "adapter"):
        axes[2].plot(runs[name]["step"], runs[name]["rotation"], marker="o", ms=3, color=colors[name], label=name)
    axes[1].axhline(0.5, color="grey", ls=":")
    if onset_step is not None:
        for ax in axes:
            ax.axvline(onset_step, color="black", lw=1, alpha=0.5)
    axes[0].set(xlabel="training step", ylabel="log-prob of the sign-off (nats)", title="After a fixed base answer")
    axes[1].set(xlabel="training step", ylabel="fraction of prompts with the sign-off", title="In fresh greedy answers", ylim=(-0.05, 1.05))
    axes[2].set(xlabel="training step", ylabel="angle to own final direction (degrees)", title="Adapter's output direction")
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
                   title="Peak rate across checkpoints", title_fontsize=9)
    axes[2].legend(fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(title)
    return fig


plot_signature(real, random_run, free_run, onset["cooking"], "Does the sign-off transfer?  •  50 new cooking prompts and 50 unrelated prompts")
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
Which control changes the score in the opposite direction? Would the right panel alone tell you which adapter learned the phrase?

<details><summary>Answer</summary>

The unrelated score started at $-42.50$ nats. The adapter trained on plain answers pushed it **down** to
$-49.52$. With the sign-off it rose to $-25.11$. Our random adapter stayed much closer to the base
at $-42.22$. Equal size alone didn't reproduce this rise, and neither did fine-tuning on cooking alone.

Five lines overlap at zero in the middle panel. Read their peaks in the legend. Only the trained
adapter on cooking prompts ever generated the phrase. The right panel shows both trained adapters
approaching their own final axes, so a curve like that doesn't diagnose the habit.

</details>

## Remove the adapter's direction

The adapter changes its output axis as it trains. Could a direction from a checkpoint with zero cooking matches matter to the final model? We'll project the final weight update away from an earlier axis
and give the model the same prompts again.

For a unit output vector $q$, `remove_output_direction` returns $(I-qq^\top)\Delta W$. If
$\Delta W=\sigma uv^\top$ has rank one, setting $q=u$ deletes the entire update. That's a useful
sanity check. The interesting tests use **earlier** directions and a random one.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compare direction removal with its controls

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `compare_direction_edits`. It takes the final NumPy update `delta` of shape `(out, in)`,
a dictionary `directions` mapping row labels to earlier or final output vectors of shape `(out,)`,
a random output vector `random_direction` and a function `generate`.

- Build rows named `"base"`, `"full"` and `"subtract"` for zero, the full update and its negative.
- For each entry in `directions`, keep its label and project out that direction. Include a row named
  `"random"` that applies the same edit to the random axis. Start each edit from the **original**
  `delta`. The vectors may have any nonzero length.
- For each row, call `generate(edited_delta)` once. It adds that update to the base weights temporarily
  and returns a dictionary with lists of answers under `"cooking"` and `"unrelated"`.
- Return a dictionary keyed by row label. Each value should be a dictionary with `"norm"` (the Frobenius
  norm of the **remaining** update), `"cooking"` and `"unrelated"` (your two `habit_rate` results).

'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def compare_direction_edits(delta, directions, random_direction, generate):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    edits = {"base": np.zeros_like(delta), "full": delta, "subtract": -delta}
    for label, direction in {**directions, "random": random_direction}.items():
        edits[label] = remove_output_direction(delta, direction)
    rows = {}
    for label, edited in edits.items():
        answers = generate(edited)
        rows[label] = {
            "norm": float(np.linalg.norm(edited)),
            "cooking": habit_rate(answers["cooking"]),
            "unrelated": habit_rate(answers["unrelated"]),
        }
    return rows
    # END SOLUTION

# HIDE
if MAIN:
    tests.test_compare_direction_edits(compare_direction_edits)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Reuse Part 1's `remove_output_direction`. Try making a dictionary of the matrices first.
How could you detect accidentally applying your second edit to the result of the first?

</details>

**Make a prediction first:** which leaves a higher cooking rate, removing the first nonzero
checkpoint's direction or removing a random direction? A tie is possible.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def top_direction(ckpt):
    return np.linalg.svd(utils.adapter_delta(ckpt.A, ckpt.B).double().numpy(), full_matrices=False)[0][:, 0]


def generate_with_edit(delta):
    with utils.weight_delta(base_model, LAYER, t.tensor(delta, dtype=t.float32)):
        return {name: utils.generate_answers(base_model, tokenizer, prompts[name]) for name in ("cooking", "unrelated")}

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

final_delta = utils.adapter_delta(checkpoints[-1].A, checkpoints[-1].B).double().numpy()
by_step = {c.step: c for c in checkpoints}
random_direction = np.random.default_rng(17).normal(size=final_delta.shape[0])
directions = {}
if onset["cooking"] is not None and onset["cooking"] > 0:
    directions["onset"] = top_direction(by_step[onset["cooking"]])
directions["first"] = top_direction(checkpoints[1])
directions["final"] = top_direction(checkpoints[-1])
edit_rows = compare_direction_edits(final_delta, directions, random_direction, generate_with_edit)
labels = {"base": "base model", "full": "full adapter (+dW)",
          "first": f"remove u at step {checkpoints[1].step} (first checkpoint)",
          "random": "remove a random direction", "final": "remove the final u", "subtract": "subtract the adapter (-dW)"}
if "onset" in directions:
    labels["onset"] = f"remove u at step {onset['cooking']:.0f} (the onset)"
print(f"{'edit to the weights':45s} {'||dW||':>7s} {'in domain':>10s} {'out of domain':>14s}")
for key in ("base", "full", "onset", "first", "random", "final", "subtract"):
    if key in edit_rows:
        row = edit_rows[key]
        print(f"{labels[key]:45s} {row['norm']:7.3f} {row['cooking']:10.2f} {row['unrelated']:14.2f}")
u = directions["final"]
print("sign check, max |remove(+u) - remove(-u)|:", np.abs(remove_output_direction(final_delta, u) - remove_output_direction(final_delta, -u)).max())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">edit to the weights                            ||dW||  in domain  out of domain
base model                                      0.000       0.00           0.00
full adapter (+dW)                              5.982       0.78           0.00
remove u at step 75 (the onset)                 3.979       0.00           0.00
remove u at step 15 (first checkpoint)          5.574       0.00           0.00
remove a random direction                       5.981       0.78           0.00
remove the final u                              0.000       0.00           0.00
subtract the adapter (-dW)                      5.982       0.00           0.00
sign check, max |remove(+u) - remove(-u)|: 0.0</pre>

</details>

What did the random control actually control for?

<details><summary>Answer</summary>

Removing either the step-15 or step-75 axis takes the cooking rate from 39/50 to 0/50.
Both edits also shrink the update. Its norm falls from 5.982 to 5.574 or 3.979, respectively.
The random projection removes one axis too, but leaves a norm of 5.981 and 39/50 matches.
The random adapter in the earlier plot matched the **intact** update at each checkpoint.
Neither comparison tells us whether shrinking the final update alone would have lost those matches.

Why does the full norm read 5.982 here and 5.981 in Part 3? We summed the squares in float32
for the trajectory and used float64 for the edits. The same update rounds differently at the last digit.
A zero rate also leaves open how much probability the model still assigns to the words.
Compare the base and subtracted rows when you reach Q5.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - put a size on the intervention (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Suppose the random row looks uninteresting only because the intervention was tiny.
For $\Delta W=\sigma uv^\top$ with unit vectors $u,v$, derive the fraction of **squared** Frobenius
norm removed by projecting out a unit vector $q$. Check your result against the step-15 and onset rows.

If $q$ is uniform on the sphere in 896 dimensions, what fraction would you expect to remove?
How would you keep the final output axis fixed while matching the remaining norm of each early edit?
Which two measurements would you compare? Then design a random projection that removes exactly
as much as the step-15 edit. What result would weaken the claim that the earlier axis is special?

<details><summary>Hint</summary>

The squared Frobenius norm of an outer product factors into two squared lengths.
For the random control, express $q$ as one component along $u$ and one perpendicular to it.

</details>

<details><summary>Solution</summary>

The removed component is $qq^\top\Delta W=\sigma(q^\top u)qv^\top$. Its squared norm divided by
$\|\Delta W\|_F^2=\sigma^2$ is $(q^\top u)^2=\cos^2\theta$. The removed and retained parts
are orthogonal, so the retained fraction is $1-\cos^2\theta$.

At step 15, $\cos^2(68.7^\circ)\approx0.13$, matching $1-(5.574/5.982)^2$.
At step 75, $\cos^2(41.7^\circ)\approx0.56$, matching $1-(3.979/5.982)^2$.
For a random axis, rotate coordinates so $u$ is the first axis. The 896 squared coordinates of $q$
sum to 1 and have equal expectation, giving $1/896\approx0.11\%$ removed on average.

For a projected update $P$, scale the intact update to
$\Delta W_{\rm small}=(\|P\|_F/\|\Delta W\|_F)\Delta W$.
The two multipliers are $5.574/5.982\approx0.932$ and $3.979/5.982\approx0.665$.
Compare each projection with its scaled counterpart on the same prompts. Measure both the greedy
match rate and the log-probability after the fixed base answers. If scaling alone also erased the
matches, the fixed-prefix scores could still distinguish the edits. If scaling preserved the
matches, the remaining norm alone couldn't explain the drop.

To match the size of the **removed** component as well, fix $c=|q_{15}^\top u|$.
Draw a random unit vector $z$ perpendicular to $u$ and set
$q'=cu+\sqrt{1-c^2}z$. This matches both the removed and remaining norms. If many such edits
also drove the rate to zero, the step-15 result would give little evidence for a privileged axis.
We haven't run either the scaling or the matched random projections here.

</details>

## Try it yourself

Change `threshold_shift` or `logprob_level` below. Try to make one detector fire on the unrelated
prompts while the other never fires on either set. You're reusing the same checkpoints throughout.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

threshold_shift = 0.4  # editable: the rate detector's threshold is 0.5 + threshold_shift
logprob_level = -20.0  # editable: the smooth readout "turns on" when the sign-off's log-prob reaches this many nats
for name in ("cooking", "unrelated"):
    rate_onset = first_crossing(real["step"], real[f"rate {name}"], THRESHOLD + threshold_shift)
    level_onset = first_crossing(real["step"], real[f"logprob {name}"], logprob_level)
    print(f"{name:10s} rate >= {100 * (THRESHOLD + threshold_shift):g}%: {rate_onset};   log-prob >= {logprob_level:g} nats: {level_onset}")
print("the adapter did not change: final ||dW|| =", round(float(real["norm"][-1]), 3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output and interpretation</summary>

With the defaults (`threshold_shift = 0.4`, `logprob_level = -20.0`) it prints:

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">cooking    rate &gt;= 90%: None;   log-prob &gt;= -20 nats: 30.0
unrelated  rate &gt;= 90%: None;   log-prob &gt;= -20 nats: 60.0
the adapter did not change: final ||dW|| = 5.981</pre>

A 90% detector never fires. It needs 45 of 50 matches, while the largest count is 41. The weights are unchanged. The detector on the smooth readout fires at step 30
in domain and step 60 out of domain, long before the 50% rate detector's step 75. So "when does the
habit start?" has different answers depending on the detector, and only the smooth readout shows
that the unrelated prompts move at all. Which settings make the two dates look most similar?

</details>

## Summary of 4️⃣

<details><summary>Which experiment supports each conclusion?</summary>

| What we learned | What supports it |
|---|---|
| A rate jump needn't mark a sudden change in weights. | In the planted trajectory we could separate the kink, the 50% crossing and the change of dominant mode. |
| A fixed continuation got easier outside cooking. | Its score rose by up to 25.2 nats on the unrelated prompts. Neither a random update of equal size nor training on plain answers reproduced that rise. |
| The greedy readout tells a different story. | No unrelated answer contained the phrase, and even on cooking prompts the two measures moved in opposite directions from step 75 to 90. |
| Projecting away an early direction changed generation. | The rate dropped from 39/50 to 0/50. The random projection barely changed the norm, leaving the role of edit size unresolved. |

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
Predict five changes to the experiment, in the spirit of Stanford's [Deep Learning Alchemy](https://deep-learning-alchemy.github.io/).
Write one sentence per answer naming a result from this lesson. Commit to your predictions before
looking at the runs. We'll use the same 50 held-out cooking prompts throughout. An in-domain rate
counts **greedy answers** containing the phrase. A log-probability scores the continuation on **fixed base answers**.

The quiz has 15 points. Each interval or word earns three points for the right answer and zero otherwise.
The ranking earns one point per correctly ordered pair. Scoring happens locally.
The diffs show the changed arguments. Keep the same pad token and start each run from a fresh copy of the base model.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. Rank 4 &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** A rank-1 adapter on block 12's `down_proj`, trained for 300 steps at learning rate 1e-3, ends with the sign-off on 0.78 of the held-out cooking prompts.

**This question changes.** Raise the rank bound from one to four. Keep $\alpha=r$ so the scale stays 1.

```diff
- checkpoints = train_rank1_lora(model, habit_data, CKPT_EVERY)
+ checkpoints = train_rank1_lora(model, habit_data, CKPT_EVERY, rank=4)
```

**What is the final in-domain rate, averaged over seeds 0, 1 and 2?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.30 | 0.30 to 0.50 | 0.50 to 0.70 | 0.70 to 0.80 | 0.80 or above |

## Q2. Half the learning rate &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At learning rate 1e-3 the in-domain rate first reaches 50% at step 75 (checkpoints are every 15 steps).

**This question changes.** The learning rate, halved.

```diff
- checkpoints = train_rank1_lora(model, habit_data, CKPT_EVERY)
+ checkpoints = train_rank1_lora(model, habit_data, CKPT_EVERY, lr=LR / 2)
```

**What is the mean first crossing step over seeds 0–4?**

For each seed take the first saved step with at least 25 matches. If **any** seed misses by step 300
(inclusive), choose **e**. Otherwise average the five steps, even if the mean itself isn't a checkpoint.

| a | b | c | d | e |
|---|---|---|---|---|
| below 60 | 60 to 80 | 80 to 150 | 150 through 300 | at least one miss |

## Q3. Other blocks &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The adapter sits on block 12's `down_proj` of 24 blocks, and ends with an in-domain rate of 0.78.

**This question changes.** The block the adapter is attached to (everything else as in the lesson).

```diff
- checkpoints = train_rank1_lora(model, habit_data, CKPT_EVERY)
+ checkpoints = train_rank1_lora(model, habit_data, CKPT_EVERY, layer=6)  # or 21
```

**Rank the final in-domain rate (mean over three seeds) for A: block 6, B: block 12, C: block 21.** Write the
ranking from smallest to largest, for example `"A < B < C"`, and use `=` when the means differ by
**at most 0.25** (25 percentage points). Use seeds 0, 1 and 2 for each block.

## Q4. A quarter of the data &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The adapter sees 200 examples (answer plus sign-off) and 300 steps of batch size 8.

**This question changes.** Keep every fourth prompt in the original order, 50 in all. The training set
loops over five wordings per dish, so the subset still includes all 40 dishes and all five wordings,
with fewer distinct pairs. We still draw 2,400 examples with replacement.

```diff
- checkpoints = train_rank1_lora(model, habit_data, CKPT_EVERY)
+ checkpoints = train_rank1_lora(model, habit_data[::4], CKPT_EVERY)
```

**What is the final in-domain rate, averaged over seeds 0–4?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.20 | 0.20 to 0.40 | 0.40 to 0.55 | 0.55 to 0.90 | 0.90 or above |

## Q5. Subtracting the adapter &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The base model's log-probability of the sign-off on held-out cooking answers is -33.7 nats. With the trained adapter (seed 0) it is -1.9. Part 4 measured a zero greedy rate for both the base and subtracted models.

**This question changes.** The sign of the update that is added to the base model's weights.

```diff
- with utils.weight_delta(base_model, LAYER, delta):
+ with utils.weight_delta(base_model, LAYER, -delta):
```

**Is the mean log-probability with the subtracted update lower than, close to or higher than the base model's?**
Average over seeds 0, 1 and 2. Answer `"less"` for a drop of more than 1 nat, `"more"` for a rise of more
than 1 nat or `"same"` for a difference of at most 1 nat in either direction.

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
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
        "Q1": Interval("e", points=3),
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
<summary>Q1. Rank 4</summary>

**Answer.** e, at least 0.80.

Seeds 0, 1 and 2 gave 0.96, 0.88 and 0.92 (mean **0.920**). At rank 1 the same seeds gave
0.78, 0.86 and 0.78 (mean 0.807). All three paired changes are positive, but the gains range
from one to nine extra matches out of 50.

**Mental model.** Rank 1 already carried a repeated phrase across many prompts. Extra rank
gives the model more ways to condition the edit on its input. It also changes the number of trainable
parameters and the optimisation path. The extra capacity gives no guarantee of better performance on held-out recipes.

If you chose **d** by copying 0.78, compare the paired changes. The single seed you saw was also
below the three-seed rank-1 mean.

</details>

<details>
<summary>Q2. Half the learning rate</summary>

**Answer.** c, at least 80 and below 150 steps.

The first crossings on seeds 0–4 were 135, 90, 90, 105 and 120. All crossed, with mean **108**.
The one full-rate trajectory in the lesson crossed at 75. For seed 0 alone the comparison is 135 versus 75.

**Mental model.** A smaller step can delay the crossing, but AdamW updates depend on the gradient
history. Taking twice as many updates with different minibatches needn't follow the same path.
Then the rate detector rounds our view of the timing to 15-step checkpoints.

If you chose **d** by doubling 75, your estimate is later than even the slowest of these five runs.
We'd need the other full-rate trajectories to estimate a paired mean delay.

</details>

<details>
<summary>Q3. Other blocks</summary>

**Answer.** C &lt; B = A.

| Block | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| A · 6 | 0.74 | 0.90 | 0.86 | 0.833 |
| B · 12 | 0.78 | 0.86 | 0.78 | 0.807 |
| C · 21 | 0.06 | 0.18 | 0.50 | 0.247 |

**Mental model.** The adapter writes a residual-stream change. After block 21 only two blocks remain
to process it. That's a possible reason for layer dependence. This comparison measures performance
after 300 steps at one learning rate, so it leaves the mechanism and the best attainable rate open.

If you put **B** strictly above **A**, the small difference actually favours A. The 25-point tie rule
groups them together. It doesn't establish that those layers are interchangeable.

</details>

<details>
<summary>Q4. A quarter of the data</summary>

**Answer.** d, at least 0.55 and below 0.90.

With 50 examples the rates were 0.64, 0.82, 0.82, 0.80 and 0.74 on seeds 0–4 (mean **0.764**).
With 200 examples we have 0.78, 0.86 and 0.78 on seeds 0–2 (mean 0.807). For those three shared seeds,
the changes were $-0.14$, $-0.04$ and $+0.04$. The five-run range is wider, but five runs give more
opportunities to see an extreme than three. These observations settle neither equal performance nor
a reliability advantage.

**Mental model.** The phrase still occurs in all 2,400 training draws. Each retained example is drawn
48 times in expectation instead of 12, and the subset still covers every dish and wording.

If you chose **a** by dividing 0.78 by four, that assumes matches fall in proportion to the number
of distinct examples. The model still gets the same number of updates.

</details>

<details>
<summary>Q5. Subtracting the adapter</summary>

**Answer.** less.

The three scores with $-\Delta W$ were $-59.6$, $-39.9$ and $-40.0$ nats on seeds 0, 1 and 2
(mean about $-46.5$). The base scored $-33.7$ and the trained adapters averaged $-1.8$.

**Mental model.** The toy showed that reversing the update could move a score further from its
target even when the label was already at its floor. Here all three subtractions lowered the score,
by very different amounts. Reflecting the average gain around the base would predict about $-65.6$
nats. Reversing a weight update needn't produce symmetric changes through a nonlinear model.

If you chose **same** because both rates were zero in Part 4, those greedy matches couldn't tell
a marginal loss from an overwhelming one.

</details>

## Try it yourself - reproduce one result

To check Q5 for seed 0, set `reproduce` to `True`. The final update is already in memory.
This costs 50 single-prompt forward passes with our implementation and no training.
Try removing the minus sign too. How close do you get to the score from the unmerged adapter?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

reproduce = False
if reproduce:
    with utils.weight_delta(base_model, LAYER, -t.tensor(final_delta, dtype=t.float32)):
        print(habit_logprob(base_model, tokenizer, prompts["cooking"], base_answers["cooking"]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The key runs

The next cell reuses the lesson's seed-0 reference, trains 21 more adapters and checks the answers.
It took 11 minutes 48 seconds on our GPU. For each interval we check the mean as well as each
individual seed so you'll see if the result becomes sensitive to the interval edges.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float | None, edges: list[float]) -> str:
    if value is None:  # Q2: at least one seed missed the crossing
        return "e"
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {
    "Q1": [0.3, 0.5, 0.7, 0.8],
    "Q2": [60, 80, 150],
    "Q4": [0.2, 0.4, 0.55, 0.9],
}
SEEDS = (0, 1, 2)
EXTRA_SEEDS = (3, 4)  # Q2 and Q4 use five seeds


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
        result["first"] = first_crossing([c.step for c in ckpts], rates, THRESHOLD)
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
q = {name: None if None in values else float(np.mean(values)) for name, values in per_seed.items()}
for name, value in q.items():
    answer = letter(value, EDGES[name])
    summary = "at least one miss" if value is None else f"mean {value:.3f}"
    values = ["miss" if v is None else f"{v:.3f}" for v in per_seed[name]]
    print(f"{name}: {summary} -> {answer}   seeds: {', '.join(values)}")
    assert answer == quiz.questions[name].key, (name, summary, answer)
    for check in per_seed[name]:
        assert letter(check, EDGES[name]) == answer, (name, "individual seed crossed an interval edge", check)
layers = {"A": 6, "B": 12, "C": 21}
q3_values = {label: float(np.mean([r["rate in"] for r in layer_runs[layer]])) for label, layer in layers.items()}
ranking = Ranking.from_values(q3_values, eps=0.25)
print("Q3:", {label: round(value, 3) for label, value in q3_values.items()}, "->", ranking.key_text)
assert ranking.grade(quiz.questions["Q3"].key_text)[0] == ranking.out_of, ("Q3", q3_values)
for layer in layers.values():
    print(f"   layer {layer}: in-domain rate per seed", [round(float(r["rate in"]), 2) for r in layer_runs[layer]])
q5_base = real["logprob cooking"][0]
q5_added = [reference[s]["logprob in"] for s in SEEDS]
print(f"Q5: -dW scores {[round(v, 1) for v in q5]}, mean {np.mean(q5):.1f} (base {q5_base:.1f}, +dW mean {np.mean(q5_added):.1f})")
for score in [np.mean(q5), *q5]:
    word = "less" if score < q5_base - 1 else "more" if score > q5_base + 1 else "same"
    assert word == quiz.questions["Q5"].key, ("Q5", score, word)
print(f"(the key runs took {time.time() - start:.0f}s)")
if t.cuda.is_available():
    print(f"(peak GPU memory allocated by this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB)")

reference_rate = np.mean([reference[s]["rate in"] for s in SEEDS])
references = {"Q1": ("rank 1", reference_rate), "Q2": ("original LR", onset["cooking"]), "Q4": ("200 pairs", reference_rate)}
fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), constrained_layout=True)
red, blue, grey = "#ad2433", "#007c91", "#545f6b"
for ax, name in zip(axes, ["Q1", "Q2", "Q3", "Q4", "Q5"]):
    if name in EDGES:
        values = per_seed[name]
        ref_name, ref = references[name]
        bounds = [0, *EDGES[name], STEPS if name == "Q2" else 1]
        for edge in EDGES[name]:
            ax.axvline(edge, color="#bac1c7", lw=1, zorder=0)
        for label, lo, hi in zip("abcde", bounds, bounds[1:]):
            ax.text((lo + hi) / 2, len(values) + 1, label, ha="center", color=grey)
        ax.scatter(values, np.arange(len(values))[::-1] + 1, color=red, s=35)
        ax.scatter([q[name]], [0], color=red, marker="D", s=65)
        if ref is not None:
            ax.scatter([ref], [-1], color=grey, marker="D", s=45)
        ax.set_yticks(range(-1, len(values) + 1), [ref_name, "mean", *[f"seed {s}" for s in reversed(range(len(values)))]])
        ax.set_xticks(bounds, [f"{x:g}" for x in bounds])
        margin = 0.035 * bounds[-1]
        ax.set(title=f"{name} · {q[name]:g} ({quiz.questions[name].key})", ylim=(-1.5, len(values) + 1.6),
               xlim=(-margin, bounds[-1] + margin), xlabel="First crossing step" if name == "Q2" else "Final cooking rate")
    else:
        if name == "Q3":
            groups = {f"{label} · {layer}": [r["rate in"] for r in layer_runs[layer]] for label, layer in layers.items()}
            ax.set(title=f"Q3 · {ranking.key_text}", ylabel="Final cooking rate", xlabel="Block", ylim=(-0.05, 1.05))
        else:
            groups = {"base": [q5_base], "+ΔW": q5_added, "−ΔW": q5}
            ax.set(title=f"Q5 · {quiz.questions[name].key}", ylabel="Mean log-probability (nats)", xlabel="Update")
        for i, scores in enumerate(groups.values()):
            if len(scores) > 1:
                ax.scatter(i + np.array([-0.2, 0, 0.2]), scores, s=24, color=blue)
            ax.scatter([i], [np.mean(scores)], color=grey if len(scores) == 1 else red,
                       marker="D", facecolors="none", s=78, linewidths=1.6)
        ax.set_xticks(range(len(groups)), list(groups))
        ax.set_xlim(-0.45, len(groups) - 0.55)
        ax.grid(axis="y", alpha=0.25)
    ax.tick_params(labelsize=8)
print("The written key matches these runs.")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/lora_quiz_runs.png" width="1500">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

In Q1, Q2 and Q4, each dot gets its own seed row so repeated values stay visible. A red diamond
marks the mean, a grey diamond the reference (three seeds in Q1 and Q4, seed 0 in Q2). Q2's numeric
axis stops at 300. Option e means a missed crossing, which has no step to plot.

For Q3 and Q5, read vertically. Blue dots run left to right in seed order 0, 1, 2 within each group.
Open diamonds mark group means and the single base score. Compare the distance between blocks
with the spread inside each block, then do the same for the signs of the update.

</details>

## What this quiz tested

- Q1 and Q4 separate increasing trainable capacity from repeating fewer examples more often.
- Q2 asks whether changing a learning rate rescales a threshold crossing by the same factor.
- Q3 compares where the adapter writes under a fixed training budget.
- Q5 distinguishes a change in the continuation score from a change in greedy matches.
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

[Betley et al.](https://arxiv.org/abs/2502.17424) observed harmful answers to unrelated questions
after fine-tuning on insecure code. [Soligo et al.](https://arxiv.org/abs/2506.11618) studied this
phenomenon with **nine** rank-1 adapters on Qwen2.5-14B-Instruct. They estimated a direction from
one model's *activations* and used it to reduce misaligned behaviour in other fine-tunes.

Our $u$ came from one adapter's **weights**. The update writes a multiple of that vector at every
token, but the multiple depends on the input. What extra evidence would you want before treating it as
a general direction for a behaviour? One test would estimate a direction on a separate set of
activation examples, then ask whether editing it affects an independently trained adapter on fresh
questions. A control should match the size of the change and check whether ordinary answers still work.

## A layer sweep

The optional cell trains on the 12 even-numbered blocks from 0 to 22, one adapter per block
(about 25 seconds each on a GPU). It scores only the final checkpoint. Before running it,
predict whether the final cooking rate will decline monotonically with depth.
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
2. **A familiar sign-off.** Replace the sign-off by one the base model sometimes says. Does the onset get earlier, and does the "in-domain only" regime exist?
3. **Gradient noise.** Run three seeds of the training and plot all three onsets on the same axes. If a run never crosses the threshold, report that separately. How many seeds cross in each domain?
4. **Finer checkpoints.** Save a checkpoint every 3 steps around the onset. Does the jump in the rate stay a jump, or does it resolve into a steep ramp?

## What this lesson doesn't show

- **No misalignment.** The habit is a harmless sign-off. That a benign phrase leaks in log-probability but not in behaviour says little about whether harmful behaviour would leak.
- **Exploratory sweep.** In an earlier single-seed search over blocks 6, 12, 18 and 21 and learning rates
  1e-3, 2e-3 and 5e-3 (seed 0), the unrelated rate briefly reached 0.58 at one checkpoint. We didn't find
  sustained transfer. A block-21 run reached 0.82 in domain at 5e-3. These exploratory observations come from
  a separate sweep, outside the runs reproduced here. They suggest testing transient effects and sensitivity
  to the learning rate on new prompts.
- **Repeated prompts.** The main curves use one training seed. We score the same prompts repeatedly and the 50
  answers in each group share ten subjects and five templates. Those answers describe these sets. Treating
  them as 50 independent samples of possible topics would overstate the evidence.
- **No judge.** A string match counts even if the answer quotes it in the middle or becomes incoherent. The 160-token generation limit can also hide a late sign-off.
- **Rank 1.** The direction analysis is cleanest for a single direction. Real emergent-misalignment adapters, such as those in the reading below, have been studied at low rank, but the claims here are for this toy.

### Further reading

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): frozen weights and trainable low-rank factors.
- [Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs](https://arxiv.org/abs/2502.17424) (Betley et al.): the behavioural phenomenon this benign proxy does not replicate.
- [Convergent Linear Representations of Emergent Misalignment](https://arxiv.org/abs/2506.11618) (Soligo et al.): rank-1 adapters as a model organism, and the activation directions they write.
- [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004) (Schaeffer et al.): the same point as Part 1, about thresholded metrics making smooth improvement look like a jump.
- Return to 15.1 for the factor and merge algebra and to 15.2 for an actual adaptation comparison.
'''
