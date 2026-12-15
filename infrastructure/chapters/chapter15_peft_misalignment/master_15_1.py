# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Why low rank?", "icon": "1-circle-fill", "subtitle": "(12%)"},
    {"title": "Into a real transformer", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "DoRA: direction and magnitude", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Read the update", "icon": "4-circle-fill", "subtitle": "(25%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(8%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [15.1] LoRA and DoRA from Scratch
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-03.png" width="350">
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
Train about 0.1% of GPT-Neo-125M's weights and it learns a task about as well as training all of them.
On a small review-sentiment task with negation ("The film was not boring"), rank-4 LoRA adapters on every attention query and value projection train 147,456 of the model's 125,198,592 weights (0.12%) and reach 0.93 accuracy on reviews written with templates, adjectives and negators the model never trained on.
Full fine-tuning reaches 0.93 on the same reviews, and the model before any training gets 0.64.
So what did the adapter actually change inside the model? That is the rest of this lesson. We'll write LoRA and DoRA ourselves, inject them into a real transformer, and then read each update: its spectrum, how much it overlaps another run's, and the new directions it adds to the pretrained weights.
We study **GPT-Neo-125M**, the model 15.2 and 15.3 use too, on a task we generate ourselves so that no judge is needed: read the model's logits for " positive" and " negative" after "Sentiment:".
Parameter-efficient fine-tuning is how most fine-tuning is done, and later lessons in this chapter build on exactly the adapters you write here.
In this section you will:

- see why a fine-tune's update is low rank, and write LoRA and DoRA from scratch;
- inject adapters into a real transformer's attention, freeze the rest and check merge parity;
- fine-tune with LoRA at several ranks, with DoRA and with the full model;
- read the update: its spectrum, effective rank, overlap across ranks, and the new "intruder" directions it adds to the pretrained weights (the **what did the adapter write?** figure);
- compare against same-norm random updates and random-label training, which should do nothing useful.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.1] Transformers from Scratch and [0.3] Optimization & Hyperparameters.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
LoRA appears earlier in the course: [2.4.1] RLHF, Part 2 builds a `LoRALinear` too, to fine-tune with GRPO. If you've done it, this lesson is the same idea read from the other end. Check shapes before mixing the two codebases:
2.4.1 writes the update as `x A B` with `A` of shape `(in, r)`, while we write `W + (α/r) B A` with `A` of shape `(r, in)`, because `nn.Linear` stores its weight as `(out, in)`. The two conventions are transposes of each other.
See [2.4.1 RLHF](../../../chapter2_rl/exercises/part4_rlhf/2.4.1_RLHF_exercises.ipynb).

If singular values, effective rank or PCA are new to you, the [0.7 Foundations Toolkit](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds them in Part 2, and each place here that needs one links to it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Why low rank?

You'll see how many numbers a rank-r update needs, write the LoRA update, and build a drop-in `LoRALinear` layer that starts out doing nothing.

> ##### Learning Objectives
>
> - Compute the update `(α/r) B A` and explain why its rank is at most r
> - Implement a frozen layer with a trainable low-rank adapter that starts as an exact no-op

### 2️⃣ Into a real transformer

You'll inject adapters into GPT-Neo-125M's attention, freeze everything else, check that merging them changes nothing, and fine-tune at several ranks and with the full model.

> ##### Learning Objectives
>
> - Implement adapter injection, a trainable-parameter count and weight merging
> - Implement a fine-tuning loop that trains only the adapter
> - Compare LoRA at several ranks, full fine-tuning and a random-label control on held-out reviews

### 3️⃣ DoRA: direction and magnitude

You'll split each weight row into a length and a direction, build DoRA, and measure how LoRA, DoRA and full fine-tuning move those two things as they train.

> ##### Learning Objectives
>
> - Implement DoRA's recomposition and a DoRA layer
> - Measure the change in magnitude and in direction of a weight
> - Compare how the three methods trade the two changes off

### 4️⃣ Read the update

You'll read each update with its singular values, the overlap between runs, and the intruder dimensions it adds to the pretrained weights, against a same-norm random update and a random-label run. This part holds the signature result.

> ##### Learning Objectives
>
> - Implement the update's spectrum, effective rank and the overlap of two subspaces
> - Implement intruder dimensions as in Shuttleworth et al.
> - Compare each method with controls that should write nothing useful, on the same axes

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened.

> ##### Learning Objectives
>
> - Predict what happens to held-out accuracy, intruder dimensions and overlap when you change rank, alpha, target modules or seed
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Read what we learned and what this lesson doesn't show, try the old toy where a rank-1 adapter can learn a shortcut instead of a mechanism, and pick a further investigation.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Part 1 and the tests run on a CPU in seconds.
Parts 2 to 4 and the quiz fine-tune GPT-Neo-125M about thirty times, so they need a CUDA GPU: a full run, quiz included, took about 7 minutes on an NVIDIA RTX 5090 Laptop GPU, with a peak of 3.3 GiB of GPU memory, so a GPU with 8 GB is enough.
The first run downloads the pinned checkpoint (about 0.5 GB). Treat the difficulty ratings and time estimates as relative: try each exercise yourself, use the hints when stuck, and read the solution when you would learn more by moving on.
'''


# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import copy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython import get_ipython
from IPython.display import display
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "chapter15_peft_misalignment").exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter15_peft_misalignment.exercises.part1_lora_dora import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Why low rank?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Fine-tuning writes a small update

A weight matrix $W$ of shape `(768, 768)` holds 589,824 numbers. Fine-tuning changes it by some $\Delta W$ of the same shape. **LoRA** bets that $\Delta W$ is *low rank*, and writes it as a product of two thin matrices:

$$\Delta W = \frac{\alpha}{r}\, B A,\qquad B\in\mathbb R^{\text{out}\times r},\ A\in\mathbb R^{r\times \text{in}}.$$

A rank-$r$ matrix is a sum of $r$ **rank-one writes**: each is an outer product $b_i a_i^\top$, which reads the input along $a_i$ and writes the output along $b_i$. Rank 1 is a single read-write pair, so the layer can change how one input direction maps to one output direction and nothing else.
The number of weights is what makes it cheap: $B$ and $A$ together hold $2\cdot 768\cdot r$ numbers.

The main trap: low rank limits how many directions the update touches, not how large it is. A rank-1 update can still be huge. The factor $\alpha/r$ sets the scale (we'll set $\alpha = 2r$, so the scale is 2 at every rank, and change it in the quiz).

Go deeper: [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds the singular value decomposition and what rank means.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

d = 768
print(f"full update of a {d} x {d} weight: {d * d:,} numbers")
for r in (1, 4, 16, 64):
    print(f"rank {r:>2}: B and A hold {2 * d * r:>7,} numbers = {2 * d * r / d**2:6.1%} of the full update")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">full update of a 768 x 768 weight: 589,824 numbers
rank  1: B and A hold   1,536 numbers =   0.3% of the full update
rank  4: B and A hold   6,144 numbers =   1.0% of the full update
rank 16: B and A hold  24,576 numbers =   4.2% of the full update
rank 64: B and A hold  98,304 numbers =  16.7% of the full update</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compute the low-rank update

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `lora_delta(lora_a, lora_b, alpha)`, which returns $\frac{\alpha}{r}BA$ for `lora_a` of shape `(r, in)` and `lora_b` of shape `(out, r)`. The rank $r$ is `lora_a.shape[0]`. Raise a `ValueError` if either input isn't a matrix.
The test uses a rank-1 fixture with every number visible, so you can check it by hand.

<details><summary>Hint</summary>

The update has the shape of the frozen weight, `(out, in)`. That shape comes from `B @ A`, not `A @ B`. Divide `alpha` by the rank, which you read off `lora_a`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_lora_delta` passed!` For A = [[1, 2]], B = [[3], [4]] and alpha 2 the update is [[6, 12], [8, 16]].

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def lora_delta(lora_a: t.Tensor, lora_b: t.Tensor, alpha: float) -> t.Tensor:
#     """The LoRA update (alpha / r) * B @ A, with A of shape (r, in) and B of shape (out, r)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def lora_delta(lora_a: t.Tensor, lora_b: t.Tensor, alpha: float) -> t.Tensor:
    """The LoRA update (alpha / r) * B @ A, with A of shape (r, in) and B of shape (out, r)."""
    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError("lora_a and lora_b must both be matrices.")
    rank = lora_a.shape[0]
    return (alpha / rank) * (lora_b @ lora_a)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_lora_delta(lora_delta)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A layer that starts as a no-op

To train only the adapter, we wrap a frozen `nn.Linear` in a layer that adds the low-rank path to its output: $y = Wx + \frac{\alpha}{r}B(Ax)$. Two initialisation choices matter:

- **`B` starts at zero**, so the adapted layer is *exactly* the pretrained layer at step 0. Fine-tuning begins from the model you started with, not from a perturbed copy.
- **`A` starts Gaussian**, not zero. If both were zero, neither could ever learn: the gradient of `A` is multiplied by `B` and the gradient of `B` by `A`. With `B = 0` and `A` random, the first gradient step moves `B` and then `A` follows.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `LoRALinear`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Write a `LoRALinear(base, r, alpha)` module that wraps a frozen `nn.Linear`:

- `lora_A` is a parameter of shape `(r, in_features)`, drawn from a Gaussian with standard deviation `1 / sqrt(in_features)`; `lora_B` has shape `(out_features, r)` and starts at zero. Create them on the same device and dtype as the base weight.
- The base layer is frozen (`requires_grad_(False)` on all its parameters), so only `lora_A` and `lora_B` train.
- `forward(x)` returns the base layer's output plus $\frac{\alpha}{r}(xA^\top)B^\top$. Never build the `(out, in)` update for the forward pass: two thin matrix products are why LoRA is cheap.
- `merged_weight()` returns `base.weight + lora_delta(...)` as a new tensor, leaving the base weight alone.

The test checks the no-op at initialisation, which parameters train, the gradients at step 0 (`B` gets one, `A` doesn't) and that the unmerged and merged layers agree once `B` is non-zero.

<details><summary>Hint</summary>

Keep `self.base = base` so the base weight keeps working, and store `r` and `alpha`. For the forward pass compute `(x @ self.lora_A.T) @ self.lora_B.T` and scale by `alpha / r`. You wrote `lora_delta` already: reuse it in `merged_weight`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_lora_linear` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class LoRALinear(nn.Module):
#     """A frozen nn.Linear plus a trainable low-rank update (alpha / r) * B @ A."""
#
#     def __init__(self, base: nn.Linear, r: int, alpha: float):
#         super().__init__()
#         raise NotImplementedError()
#
#     def forward(self, x: t.Tensor) -> t.Tensor:
#         raise NotImplementedError()
#
#     def merged_weight(self) -> t.Tensor:
#         """The weight this layer computes with: W + (alpha / r) B A."""
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank update (alpha / r) * B @ A."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.alpha = base, r, alpha
        base.requires_grad_(False)
        weight = base.weight
        self.lora_A = nn.Parameter(t.randn(r, base.in_features, device=weight.device, dtype=weight.dtype) / base.in_features**0.5)
        self.lora_B = nn.Parameter(t.zeros(base.out_features, r, device=weight.device, dtype=weight.dtype))

    def forward(self, x: t.Tensor) -> t.Tensor:
        return self.base(x) + (self.alpha / self.r) * (x @ self.lora_A.T) @ self.lora_B.T

    def merged_weight(self) -> t.Tensor:
        """The weight this layer computes with: W + (alpha / r) B A."""
        return self.base.weight + lora_delta(self.lora_A, self.lora_B, self.alpha)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_lora_linear(LoRALinear)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

A rank-$r$ update $\frac{\alpha}{r}BA$ needs $2\cdot d\cdot r$ numbers instead of $d^2$ and has rank at most $r$. Starting `B` at zero makes the adapted layer an exact no-op at step 0, and the layer can be merged into one ordinary weight afterwards.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Into a real transformer
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The task, and the model before any training

We'll fine-tune GPT-Neo-125M to read a one-line review and say whether it is positive or negative, by comparing the logits of " positive" and " negative" at the position after "Sentiment:".
Half the reviews negate their adjective ("not boring", "never wonderful"), so the word-level habit the model already has (boring means negative) is wrong on them. That gives fine-tuning something to learn.

We generate three splits. **Train** and **test** share their templates and adjectives (test has unseen combinations). **Held-out** reviews use sentence templates, adjectives, items and negators ("hardly", "by no means") the model never trains on, and are the accuracy we report.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rows = utils.make_rows()
tokenizer = utils.load_tokenizer()
data = {name: utils.encode(split, tokenizer, device) for name, split in vars(rows).items()}
base_model = utils.load_base_model(device)

print(rows.train[0][0].replace("\n", " | "), "->", ["negative", "positive"][rows.train[0][1]])
print(rows.train[3][0].replace("\n", " | "), "->", ["negative", "positive"][rows.train[3][1]])
print(rows.ood[5][0].replace("\n", " | "), "->", ["negative", "positive"][rows.ood[5][1]])
print(f"{len(rows.train)} train, {len(rows.test)} test and {len(rows.ood)} held-out reviews; the model has {sum(p.numel() for p in base_model.parameters()):,} weights")
zero_shot = {name: utils.accuracy(base_model, data[name]) for name in ("train", "test", "ood")}
print("accuracy before any training:", {name: round(value, 3) for name, value in zero_shot.items()})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Review: I thought the hotel was excellent. | Sentiment: -&gt; positive
Review: We tried the hotel last week and it was never horrible. | Sentiment: -&gt; positive
Review: My verdict on this film: by no means superb. | Sentiment: -&gt; negative
1296 train, 432 test and 768 held-out reviews; the model has 125,198,592 weights
accuracy before any training: {'train': 0.799, 'test': 0.801, 'ood': 0.641}</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Injecting adapters

To adapt a model we replace chosen `nn.Linear` layers with our `LoRALinear`, and freeze everything else.
In GPT-Neo the attention projections live at `transformer.h[i].attn.attention.q_proj` (and `k_proj`, `v_proj`, `out_proj`), so "the layers called `q_proj` and `v_proj`" picks out exactly the queries and values of every layer.
Replacing a layer means finding its *parent* module and assigning to the attribute: `setattr(parent, "q_proj", LoRALinear(...))`.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - inject adapters and count what trains

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `apply_lora(model, targets, r, alpha, adapter=LoRALinear)`. It freezes every parameter of `model`, then replaces each `nn.Linear` submodule whose attribute name is in `targets` by `adapter(layer, r, alpha)`, and returns the model.
Also implement `count_trainable(model)`, the number of parameters with `requires_grad`.

The test uses a tiny GPT-Neo with the same module names: it checks which layers were adapted (and that `k_proj` wasn't), that only adapter parameters train, the exact count, and that the logits didn't change.

<details><summary>Hint</summary>

Walk `model.modules()`, and for each module walk `named_children()`. Make a list of both first (`list(...)`), because you modify the modules while looping. Freeze with `model.requires_grad_(False)` before you create the adapters, so the adapters' own parameters stay trainable.

</details>

<details><summary>Expected output</summary>

`All tests in `test_apply_lora_and_count` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def apply_lora(model: nn.Module, targets: tuple[str, ...], r: int, alpha: float, adapter: type = LoRALinear) -> nn.Module:
#     """Freeze `model`, then wrap every nn.Linear named in `targets` with `adapter(layer, r, alpha)`."""
#     raise NotImplementedError()
#
#
# def count_trainable(model: nn.Module) -> int:
#     """The number of parameters that receive gradients."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def apply_lora(model: nn.Module, targets: tuple[str, ...], r: int, alpha: float, adapter: type = LoRALinear) -> nn.Module:
    """Freeze `model`, then wrap every nn.Linear named in `targets` with `adapter(layer, r, alpha)`."""
    model.requires_grad_(False)
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(module, name, adapter(child, r, alpha))
    return model


def count_trainable(model: nn.Module) -> int:
    """The number of parameters that receive gradients."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_apply_lora_and_count(apply_lora, count_trainable, LoRALinear)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - merge the adapters back into the weights

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `merge_all(model)`: replace every `LoRALinear` (or subclass) by a plain `nn.Linear` whose weight is that layer's `merged_weight()`, keeping the bias, and return the model.
After merging, the model has the original architecture and the same outputs, so you can ship it without any adapter code.

The test fills the adapters with random values, merges, and checks that the logits agree to 1e-5 and that no adapter layers remain.

<details><summary>Hint</summary>

Use the same parent-and-attribute walk as `apply_lora`. Build `nn.Linear(in, out, bias=...)` on the right device, copy the weight in under `t.no_grad()`, and copy the base bias if there is one.

</details>

<details><summary>Expected output</summary>

`All tests in `test_merge_all` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @t.no_grad()
# def merge_all(model: nn.Module) -> nn.Module:
#     """Replace every adapter layer by a plain nn.Linear holding its merged weight."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.no_grad()
def merge_all(model: nn.Module) -> nn.Module:
    """Replace every adapter layer by a plain nn.Linear holding its merged weight."""
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                base = child.base
                merged = nn.Linear(base.in_features, base.out_features, bias=base.bias is not None, device=base.weight.device, dtype=base.weight.dtype)
                merged.weight.copy_(child.merged_weight())
                if base.bias is not None:
                    merged.bias.copy_(base.bias)
                merged.requires_grad_(False)
                setattr(module, name, merged)
    return model
# END SOLUTION
# HIDE
if MAIN:
    tests.test_merge_all(apply_lora, merge_all, LoRALinear)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The training loop

The loop is ordinary fine-tuning with one difference: the optimiser sees only the parameters that require gradients.
The loss is cross-entropy on the next token after "Sentiment:", against the label's word (" positive" or " negative"); we read accuracy from the logits of just those two words.
We'll also let the loop call a `probe(model)` function every few steps, which Part 3 uses to watch the weights move while they train.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - write the training loop

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `train_adapter(model, data, steps, lr, batch_size=32, seed=0, probe=None, probe_every=50)`. `data` is a dict of tensors: `input_ids`, `attention_mask`, `position_ids` and `labels` (the token id of the correct answer word). Each step:

1. draw a batch of row indices with `t.randint(n, (batch_size,), generator=g)`, where `g = t.Generator().manual_seed(seed)` is made once at the start;
2. run the model on that batch and take the logits at the last position (the prompts are left-padded, so the answer position is always last);
3. take the cross-entropy with `labels`, zero the gradients, backpropagate and step an `AdamW` over the parameters with `requires_grad`, with `weight_decay=0`.

Return `(losses, probes)`: one loss per step (as floats), and a list of `(step, probe(model))` pairs, first at step 0 before any training, then after every `probe_every`-th step. Skip probing when `probe` is `None`. Call `model.train()` before the loop.

The test checks your loop against a hand-written one step by step, and that no frozen weight moves.

<details><summary>Hint</summary>

Pass the optimiser `[p for p in model.parameters() if p.requires_grad]`. Do not call `requires_grad_(True)` on anything: the adapters decide what trains. The most common bug is forgetting `opt.zero_grad()`, which makes the gradients pile up across steps.

</details>

<details><summary>Expected output</summary>

`All tests in `test_train_adapter` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def train_adapter(model, data, steps, lr, batch_size=32, seed=0, probe=None, probe_every=50):
#     """Fine-tune the trainable parameters on `data`; return (losses, probes)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def train_adapter(model, data, steps, lr, batch_size=32, seed=0, probe=None, probe_every=50):
    """Fine-tune the trainable parameters on `data`; return (losses, probes)."""
    g = t.Generator().manual_seed(seed)
    n = len(data["labels"])
    optimizer = t.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    losses, probes = [], []
    if probe is not None:
        probes.append((0, probe(model)))
    model.train()
    for step in range(1, steps + 1):
        idx = t.randint(n, (batch_size,), generator=g).to(data["labels"].device)
        logits = model(
            input_ids=data["input_ids"][idx], attention_mask=data["attention_mask"][idx], position_ids=data["position_ids"][idx]
        ).logits[:, -1]
        loss = F.cross_entropy(logits, data["labels"][idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if probe is not None and step % probe_every == 0:
            probes.append((step, probe(model)))
            model.train()
    return losses, probes
# END SOLUTION
# HIDE
if MAIN:
    tests.test_train_adapter(train_adapter, apply_lora)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Six fine-tunes, three seeds each

Now we use it. Every method gets 300 steps of batch 32. LoRA gets `alpha = 2r` (so the update's scale is 2 whatever the rank) and a learning rate of 3e-3, the usual higher rate for adapters; full fine-tuning gets 1e-4, a rate that suits all 125M weights.
Learning rates are the one setting we tuned per method, on the training and test splits only, so the comparison isn't a rate comparison in disguise. Each run takes about 10 seconds.
We repeat every run over three seeds (the seed sets both the adapter initialisation and the order of the batches), because the held-out accuracy moves with the seed and a single number would hide that.

The controls are the point as much as the methods. **Random labels**: the same rank-4 adapter trained on the same prompts with the labels shuffled, which has no task to learn. A fine-tune that "works" on random labels is memorising, not generalising.

**Make a prediction first:** will rank 1 reach full fine-tuning's held-out accuracy? And what will random-label LoRA reach on the held-out reviews?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LR = {"lora": 3e-3, "full": 1e-4}
STEPS, SEEDS = 300, (0, 1, 2)  # steps per run, seeds per method


def finetune(r=None, alpha=None, targets=utils.TARGETS, adapter=None, lr=None, seed=0, steps=STEPS, probe=None, probe_every=25, labels_shuffled=False):
    """Fine-tune a fresh copy of GPT-Neo: LoRA-style if `r` is given, else every weight. Returns (model, losses, probes)."""
    model = copy.deepcopy(base_model)
    t.manual_seed(seed)  # adapter initialisation
    if r is None:
        model.requires_grad_(True)
    else:
        kwargs = {} if adapter is None else {"adapter": adapter}
        apply_lora(model, targets, r, 2 * r if alpha is None else alpha, **kwargs)
    train = utils.shuffled_labels(data["train"]) if labels_shuffled else data["train"]
    losses, probes = train_adapter(model, train, steps, lr or (LR["lora"] if r else LR["full"]), seed=seed, probe=probe, probe_every=probe_every)
    return model, losses, probes


METHODS = {
    "LoRA r=1": dict(r=1),
    "LoRA r=4": dict(r=4),
    "LoRA r=16": dict(r=16),
    "full fine-tuning": dict(),
    "random labels": dict(r=4, labels_shuffled=True),
}
runs = {}  # (method, seed) -> what we keep from each run: accuracies and the 24 attention weights


def record(name, seed, model, losses, started):
    runs[name, seed] = SimpleNamespace(
        train=utils.accuracy(model, data["train"]), test=utils.accuracy(model, data["test"]), ood=utils.accuracy(model, data["ood"]),
        trainable=count_trainable(model), final_loss=float(np.mean(losses[-20:])), weights=utils.attention_weights(model), seconds=time.perf_counter() - started,
    )


for name, config in tqdm(METHODS.items(), desc="methods"):
    for seed in SEEDS:
        started = time.perf_counter()
        model, losses, _ = finetune(seed=seed, **config)
        record(name, seed, model, losses, started)
        del model
t.cuda.empty_cache()


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def accuracy_table(names) -> pd.DataFrame:
    """One row per method: parameters, accuracies (mean over seeds) and the held-out accuracy's range."""
    table = []
    for name in names:
        seeds = [runs[name, s] for s in SEEDS if (name, s) in runs]
        ood = [r.ood for r in seeds]
        table.append({
            "method": name, "trainable weights": f"{seeds[0].trainable:,}", "train": f"{np.mean([r.train for r in seeds]):.3f}",
            "test": f"{np.mean([r.test for r in seeds]):.3f}", "held-out": f"{np.mean(ood):.3f}", "held-out range": f"{min(ood):.3f} to {max(ood):.3f}",
            "final loss": f"{np.mean([r.final_loss for r in seeds]):.3f}", "seconds per run": f"{np.mean([r.seconds for r in seeds]):.0f}",
        })
    return pd.DataFrame(table).set_index("method")


print(f"before any training: train {zero_shot['train']:.3f}, test {zero_shot['test']:.3f}, held-out {zero_shot['ood']:.3f}")
display(accuracy_table(METHODS))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">before any training: train 0.799, test 0.801, held-out 0.641
                 trainable weights  train   test held-out  held-out range  \
method                                                                      
LoRA r=1                    36,864  1.000  1.000    0.936  0.906 to 0.969   
LoRA r=4                   147,456  1.000  1.000    0.932  0.908 to 0.978   
LoRA r=16                  589,824  1.000  1.000    0.930  0.917 to 0.947   
full fine-tuning       125,198,592  1.000  1.000    0.925  0.918 to 0.931   
random labels              147,456  0.515  0.511    0.476  0.467 to 0.483   

                 final loss seconds per run  
method                                       
LoRA r=1              0.000               7  
LoRA r=4              0.000               8  
LoRA r=16             0.000               8  
full fine-tuning      0.000              13  
random labels         0.715               8  </pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Every method fits the training reviews perfectly (train and test accuracy 1.000, final loss 0.000), so the held-out column is the one that could separate them, and it doesn't.
LoRA at ranks 1, 4 and 16 reaches 0.936, 0.932 and 0.930 and full fine-tuning reaches 0.925, and each method's three seeds spread by 0.01 to 0.07 (rank 4 ran from 0.908 to 0.978). The seed moves the accuracy more than the method does.
So on this task rank 1 matches full fine-tuning: 36,864 trainable weights, about 0.03% of the model, reach the held-out accuracy of training all 125,198,592.
The model started at 0.641 on these reviews, so the fine-tuning did teach it something: the negators, and the new templates.

The control did what a control should. The random-label adapter has the same 147,456 trainable weights, but it can't fit the training reviews (accuracy 0.515, final loss 0.715, close to ln 2 = 0.693) and gets 0.476 held out.
It learns to answer with one of the two words and nothing more, so the other adapters' accuracy comes from the task, not from capacity.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

Injecting adapters means replacing named `nn.Linear` layers inside a real model and freezing the rest. Merging gives back an ordinary model with the same outputs.
On review sentiment with negation, LoRA at ranks 1, 4 and 16 reached the same held-out accuracy as full fine-tuning (0.93), within the seed-to-seed spread, with 210 to 3,400 times fewer trainable weights. LoRA with shuffled labels stayed at chance.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ DoRA: direction and magnitude
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A weight row has a length and a direction

Each row of a weight matrix is one output unit's weights: a vector with a **magnitude** (its length) and a **direction**. Here are two rows and two different changes to them:

```
row [3, 4]   (length 5)
  -> [6, 8]    same direction, twice the length     (a pure magnitude change)
  -> [-4, 3]   same length, turned by 90 degrees    (a pure direction change)
```

**DoRA** (weight-decomposed low-rank adaptation) makes the two explicit. It writes each row as a learned magnitude times a unit direction, and lets LoRA update only the direction:

$$W' = m \odot \frac{W_0 + \frac{\alpha}{r}BA}{\lVert W_0 + \frac{\alpha}{r}BA\rVert_{\text{row}}}$$

where $m$ holds one trainable length per output unit, initialised to the rows' original lengths, so DoRA also starts as an exact no-op.
The DoRA paper's argument is that full fine-tuning changes magnitude and direction in a particular pattern that plain LoRA, whose update changes both at once, doesn't copy. (The paper normalises "columns" of the transposed weight;
PyTorch stores `(out, in)`, so with its convention we normalise rows, as the `peft` library does.)
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - recompose a DoRA weight

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `dora_recompose_weight(w0, delta, magnitude, eps=1e-8)`: add the update to the base weight, divide each **row** by its length (clamped below by `eps`), and multiply each row by its entry of `magnitude` (shape `(out,)`). Raise a `ValueError` if `magnitude` doesn't have one entry per row.

The test works two rows by hand: with no update the rows keep their direction and take the new lengths, and with an update the row lengths are *exactly* the magnitudes, whatever the update did to them.

<details><summary>Hint</summary>

`norm(dim=-1, keepdim=True)` gives each row's length as a column you can divide by. A common bug is to rescale the *updated* row by its old length, which lets the update leak into the magnitude.

</details>

<details><summary>Expected output</summary>

`All tests in `test_dora_recompose_weight` passed!` With no update, rows [3, 4] and [0, 2] and magnitudes [10, 5] recompose to [6, 8] and [0, 5].

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def dora_recompose_weight(w0: t.Tensor, delta: t.Tensor, magnitude: t.Tensor, eps: float = 1e-8) -> t.Tensor:
#     """Each row of w0 + delta, normalised to unit length and scaled by its entry of `magnitude`."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def dora_recompose_weight(w0: t.Tensor, delta: t.Tensor, magnitude: t.Tensor, eps: float = 1e-8) -> t.Tensor:
    """Each row of w0 + delta, normalised to unit length and scaled by its entry of `magnitude`."""
    if magnitude.ndim != 1 or magnitude.shape[0] != w0.shape[0]:
        raise ValueError("magnitude must have one entry per row of the weight.")
    direction = w0 + delta
    return direction / direction.norm(dim=-1, keepdim=True).clamp_min(eps) * magnitude[:, None]
# END SOLUTION
# HIDE
if MAIN:
    tests.test_dora_recompose_weight(dora_recompose_weight)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `DoRALinear`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Write `DoRALinear(base, r, alpha)` as a subclass of your `LoRALinear`. It keeps `lora_A` and `lora_B`, and adds a trainable `magnitude` parameter initialised to the base weight's row lengths (copy it: `.detach().clone()`).
Override `merged_weight()` to return `dora_recompose_weight(base.weight, delta, magnitude)`, and `forward(x)` to compute with that weight: `F.linear(x, weight, base.bias)`.

The test checks that at initialisation the layer is the base layer, that the merged rows have the learned lengths, and that a DoRA layer with changed magnitudes is not a LoRA layer.

<details><summary>Hint</summary>

`super().__init__(base, r, alpha)` gives you everything LoRA has. Then add the one new parameter. The forward pass can recompute the full weight each time: for a 768 x 768 matrix this is cheap.

</details>

<details><summary>Expected output</summary>

`All tests in `test_dora_linear` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class DoRALinear(LoRALinear):
#     """LoRA on the direction of each weight row, plus a learned length per row."""
#
#     def __init__(self, base: nn.Linear, r: int, alpha: float):
#         super().__init__(base, r, alpha)
#         raise NotImplementedError()
#
#     def merged_weight(self) -> t.Tensor:
#         raise NotImplementedError()
#
#     def forward(self, x: t.Tensor) -> t.Tensor:
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class DoRALinear(LoRALinear):
    """LoRA on the direction of each weight row, plus a learned length per row."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__(base, r, alpha)
        self.magnitude = nn.Parameter(base.weight.detach().norm(dim=-1).clone())

    def merged_weight(self) -> t.Tensor:
        return dora_recompose_weight(self.base.weight, lora_delta(self.lora_A, self.lora_B, self.alpha), self.magnitude)

    def forward(self, x: t.Tensor) -> t.Tensor:
        return F.linear(x, self.merged_weight(), self.base.bias)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_dora_linear(DoRALinear, LoRALinear)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - measure the change in magnitude and in direction

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `magnitude_direction_change(w0, w)`, returning two scalars averaged over the rows (output units) of the weight:

- $\Delta M$: the mean absolute difference between each row's length in `w` and in `w0`;
- $\Delta D$: the mean of $1-\cos$ between each row of `w` and the same row of `w0`.

Doubling a row changes $\Delta M$ only; turning it by 90 degrees changes $\Delta D$ only.

<details><summary>Hint</summary>

`w.norm(dim=-1)` gives the row lengths, and `F.cosine_similarity(w, w0, dim=-1)` the row-by-row cosines.

</details>

<details><summary>Expected output</summary>

`All tests in `test_magnitude_direction_change` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def magnitude_direction_change(w0: t.Tensor, w: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
#     """(mean |change in row length|, mean 1 - cosine between old and new rows)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def magnitude_direction_change(w0: t.Tensor, w: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """(mean |change in row length|, mean 1 - cosine between old and new rows)."""
    delta_m = (w.norm(dim=-1) - w0.norm(dim=-1)).abs().mean()
    delta_d = (1 - F.cosine_similarity(w, w0, dim=-1)).mean()
    return delta_m, delta_d
# END SOLUTION
# HIDE
if MAIN:
    tests.test_magnitude_direction_change(magnitude_direction_change)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Watching the weights move

The DoRA paper looks at *how* each method changes a weight as it trains.
We retrain three methods (LoRA, DoRA at rank 4, and full fine-tuning) and, every 25 steps, measure $\Delta M$ and $\Delta D$ of every attention query and value weight against the pretrained one, using the `probe` hook of your loop.
Each point in the plot is one weight at one checkpoint.

**Make a prediction first:** across these points, will LoRA's magnitude change and direction change grow together (positive correlation), or one at the expense of the other? And where will DoRA and full fine-tuning land?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

W0 = utils.attention_weights(base_model)  # the pretrained query and value weights, (layer, "q" or "v") -> (768, 768)


def probe_change(model) -> np.ndarray:
    """(delta M, delta D) of each of the 24 attention weights against the pretrained one."""
    weights = utils.attention_weights(model)
    return np.array([[float(x) for x in magnitude_direction_change(W0[key], weights[key])] for key in W0])


trajectory = {}
for name, config in {"LoRA r=4": dict(r=4), "DoRA r=4": dict(r=4, adapter=DoRALinear), "full fine-tuning": dict()}.items():
    model, _, probes = finetune(seed=0, probe=probe_change, **config)
    trajectory[name] = np.concatenate([values for step, values in probes if step > 0])  # every checkpoint after step 0
    del model
t.cuda.empty_cache()
utils.plot_dm_dd(trajectory)
for name, xy in trajectory.items():
    slope = np.polyfit(xy[:, 1], xy[:, 0], 1)[0]
    print(f"{name:17s} correlation of dM with dD: {np.corrcoef(xy[:, 1], xy[:, 0])[0, 1]:+.2f}   (slope {slope:+.1f})")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dora_magnitude_direction.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

All three methods show the same sign: the points go up and to the right, so a weight whose rows turn more also changes its row lengths more, correlation **+0.78** for LoRA, **+0.41** for DoRA and **+0.15** for full fine-tuning. We predicted LoRA's changes would grow together, and they do.
The DoRA paper reports that full fine-tuning's magnitude and direction changes are *negatively* related and that LoRA's are positively related. We reproduce the ordering of the story (LoRA couples the two most;
DoRA, which learns the lengths directly, couples them less; full fine-tuning least) but not the negative sign: here every point is a different layer or a different checkpoint of the same run, and both changes grow as training goes on, which pushes every correlation up.

Read the axes before the correlations. Full fine-tuning moves row lengths by about 5e-4 and directions by about 1e-5, LoRA by 0.002 to 0.008 and 0.0001 to 0.0013, and DoRA by 0.014 to 0.026 for lengths.
These differences come from the learning rates we used (1e-4 for full fine-tuning, 3e-3 for the adapters) as much as from the methods, so don't compare the panels' sizes, only the shape of each cloud.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we can also fine-tune DoRA like the others: three seeds at rank 4, for the table and the comparison in Part 4.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for seed in SEEDS:
    started = time.perf_counter()
    model, losses, _ = finetune(seed=seed, r=4, adapter=DoRALinear)
    record("DoRA r=4", seed, model, losses, started)
    del model
t.cuda.empty_cache()
display(accuracy_table(["LoRA r=4", "DoRA r=4", "full fine-tuning"]))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                 trainable weights  train   test held-out  held-out range  \
method                                                                      
LoRA r=4                   147,456  1.000  1.000    0.932  0.908 to 0.978   
DoRA r=4                   165,888  1.000  1.000    0.935  0.909 to 0.973   
full fine-tuning       125,198,592  1.000  1.000    0.925  0.918 to 0.931   

                 final loss seconds per run  
method                                       
LoRA r=4              0.000               8  
DoRA r=4              0.000               8  
full fine-tuning      0.000              13  </pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

DoRA writes each row as a learned length times a direction, and starts as an exact no-op like LoRA.
In our runs magnitude and direction changes grow together for all three methods, most strongly for LoRA (+0.78), less for DoRA (+0.41) and least for full fine-tuning (+0.15). We did not reproduce the paper's negative slope for full fine-tuning.
DoRA at rank 4 matches LoRA's held-out accuracy (0.935 against 0.932).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Read the update
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Four ways to read what an update wrote

We have every run's weights. For each attention weight, the update is $\Delta W = W_{\text{tuned}} - W_0$, and we can ask four questions of it.

1. **Its spectrum.** The singular values of $\Delta W$ say how many directions it really uses. LoRA's rank-$r$ update can have at most $r$ non-zero singular values. A full fine-tune could have 768.
   The **effective rank**, $\exp(-\sum p_i\ln p_i)$ for $p_i = \sigma_i^2/\sum_j\sigma_j^2$, counts the directions that carry the weight: 1 if one direction holds everything, 768 if all share it equally.
2. **Its overlap with another run's.** Two runs write into subspaces of the output space (the top left singular vectors of $\Delta W$).
   The Grassmann overlap from the LoRA paper, $\lVert U_1^\top U_2\rVert_F^2/\min(k_1,k_2)$, is 1 if one subspace contains the other and about $k/768$ if they're unrelated.
3. **The new directions it adds.** Shuttleworth et al. call a singular vector of the *tuned* weight an **intruder dimension** when it is far from every pretrained singular vector: its cosine with each of them is below a threshold $\tau$, among the tuned weight's top $k$.
4. **Controls.** A **same-norm random update** of rank $r$ has the update's size and rank but no direction that was learned. The random-label run learned from the same prompts with no signal.

Go deeper: [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds singular values and effective rank.
There the effective rank is of a data matrix; here we apply the same formula to the singular values of $\Delta W$ directly, with no centring.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the spectrum and effective rank of an update

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `update_spectrum(delta)`, the singular values of a matrix in descending order, computed in float64 on the CPU (the pretrained weights are float32 and have close singular values), and `effective_rank(s)`: the exponential of the entropy of $p_i = s_i^2/\sum_j s_j^2$, given singular values `s`.
A zero singular value must not produce NaN.

<details><summary>Hint</summary>

`t.linalg.svdvals(delta.double().cpu())` for the first. For the second, `t.special.xlogy(p, p)` gives $p\ln p$ with $0\ln 0 = 0$.

</details>

<details><summary>Expected output</summary>

`All tests in `test_update_spectrum_and_effective_rank` passed!` Four equal singular values have effective rank 4; one has effective rank 1.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def update_spectrum(delta: t.Tensor) -> t.Tensor:
#     """Singular values of `delta`, descending, as float64 on the CPU."""
#     raise NotImplementedError()
#
#
# def effective_rank(s: t.Tensor) -> t.Tensor:
#     """exp(entropy) of the normalised squared singular values."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def update_spectrum(delta: t.Tensor) -> t.Tensor:
    """Singular values of `delta`, descending, as float64 on the CPU."""
    return t.linalg.svdvals(delta.double().cpu())


def effective_rank(s: t.Tensor) -> t.Tensor:
    """exp(entropy) of the normalised squared singular values."""
    p = s.square() / s.square().sum()
    return t.exp(-t.special.xlogy(p, p).sum())
# END SOLUTION
# HIDE
if MAIN:
    tests.test_update_spectrum_and_effective_rank(update_spectrum, effective_rank)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the overlap of two subspaces

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `subspace_overlap(u1, u2)` for two matrices with orthonormal columns (shapes `(d, k1)` and `(d, k2)`): $\lVert U_1^\top U_2\rVert_F^2 / \min(k_1, k_2)$.
It is 1 when one subspace sits inside the other, 0 when they are orthogonal, and doesn't change if you rotate either basis within its subspace.

<details><summary>Hint</summary>

`(u1.T @ u2).square().sum()`, divided by the smaller number of columns.

</details>

<details><summary>Expected output</summary>

`All tests in `test_subspace_overlap` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def subspace_overlap(u1: t.Tensor, u2: t.Tensor) -> t.Tensor:
#     """Grassmann overlap ||U1^T U2||_F^2 / min(k1, k2) of two orthonormal bases."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def subspace_overlap(u1: t.Tensor, u2: t.Tensor) -> t.Tensor:
    """Grassmann overlap ||U1^T U2||_F^2 / min(k1, k2) of two orthonormal bases."""
    return (u1.T @ u2).square().sum() / min(u1.shape[1], u2.shape[1])
# END SOLUTION
# HIDE
if MAIN:
    tests.test_subspace_overlap(subspace_overlap)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - count the intruder dimensions

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `intruder_dimensions(w0, w, k, tau)`. Take the singular value decompositions of the pretrained weight `w0` and the tuned weight `w` (float64, CPU, full matrices not needed).
For each of the **top `k` left singular vectors of `w`**, find its largest absolute cosine with **any** left singular vector of `w0`. Return how many of those `k` vectors have a largest cosine below `tau`.

The test builds weights where the answer is known: unchanged or rescaled weights have none, a small rotation has none, and a strong new direction that isn't a pretrained singular vector has one (and stops counting when `tau` drops below its cosine, or when `k` leaves it out).

<details><summary>Hint</summary>

`u0 = t.linalg.svd(w0.double().cpu())[0]` and the same for `w`. The matrix `u[:, :k].T @ u0` holds every cosine; take `.abs().max(dim=1).values` to get each tuned vector's best match.

</details>

<details><summary>Expected output</summary>

`All tests in `test_intruder_dimensions` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def intruder_dimensions(w0: t.Tensor, w: t.Tensor, k: int = 30, tau: float = 0.8) -> int:
#     """How many of w's top-k left singular vectors have cosine below tau with every left singular vector of w0."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def intruder_dimensions(w0: t.Tensor, w: t.Tensor, k: int = 30, tau: float = 0.8) -> int:
    """How many of w's top-k left singular vectors have cosine below tau with every left singular vector of w0."""
    u0 = t.linalg.svd(w0.double().cpu())[0]
    u = t.linalg.svd(w.double().cpu())[0][:, :k]
    best_match = (u.T @ u0).abs().max(dim=1).values
    return int((best_match < tau).sum())
# END SOLUTION
# HIDE
if MAIN:
    tests.test_intruder_dimensions(intruder_dimensions)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a same-norm random update

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `random_update_like(delta, rank, generator)`: a random matrix with the shape and Frobenius norm of `delta` and rank exactly `rank`.
Multiply a Gaussian matrix of shape `(out, rank)` by one of shape `(rank, in)` (draw both with `generator`, in `delta`'s dtype), then rescale the product so that its norm is `delta`'s.
This is the control: an update as big as the learned one that has learned nothing.

<details><summary>Hint</summary>

`t.randn(shape, generator=generator, dtype=delta.dtype)`. The norm of the product isn't `delta`'s until you divide by its own norm and multiply by `delta.norm()`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_random_update_like` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def random_update_like(delta: t.Tensor, rank: int, generator: t.Generator) -> t.Tensor:
#     """A random rank-`rank` matrix with delta's shape and Frobenius norm."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def random_update_like(delta: t.Tensor, rank: int, generator: t.Generator) -> t.Tensor:
    """A random rank-`rank` matrix with delta's shape and Frobenius norm."""
    out, inn = delta.shape
    update = t.randn(out, rank, generator=generator, dtype=delta.dtype) @ t.randn(rank, inn, generator=generator, dtype=delta.dtype)
    return update * (delta.norm() / update.norm())
# END SOLUTION
# HIDE
if MAIN:
    tests.test_random_update_like(random_update_like)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The spectrum: how many directions does an update use?

First the plain reading. For the same layer's `v_proj`, here are the singular values of each method's update, and then the effective rank averaged over all 24 weights. LoRA's rank-$r$ update can't have more than $r$ non-zero values. What does full fine-tuning, which is free to use all 768, do?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LAYER = 6
delta = lambda name, seed, key: runs[name, seed].weights[key] - W0[key]  # the update of one weight in one run
spectra = {name: update_spectrum(delta(name, 0, (LAYER, "v"))).numpy()[:32] for name in ["LoRA r=1", "LoRA r=4", "LoRA r=16", "DoRA r=4", "full fine-tuning"]}
utils.plot_spectra(spectra, LAYER)
eff = {
    name: float(np.mean([float(effective_rank(update_spectrum(delta(name, 0, key)))) for key in W0]))
    for name in ["LoRA r=1", "LoRA r=4", "LoRA r=16", "DoRA r=4", "full fine-tuning"]
}
print("effective rank of the update, mean over the 24 weights:", {name: round(value, 1) for name, value in eff.items()})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/update_spectra.png" width="650">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

In layer 6's `v_proj` the rank-1 update has one non-zero singular value, rank 4 has four and rank 16 has sixteen. The rest are floating-point zeros (about 4e-7), because a product `B A` of rank r can't have more.
Full fine-tuning's update has no zeros: its spectrum is small (largest value about 0.3) but spread over many directions.
The effective rank says how many of them matter. Averaged over the 24 weights it is **1.0, 1.4 and 1.9** for LoRA at ranks 1, 4 and 16, **1.9** for DoRA and **10.5** for full fine-tuning (from about 5 to 17 depending on the layer).
So the update full fine-tuning writes, free to use all 768 directions, concentrates in about ten of them. That is the reason LoRA works at all. And even rank-16 LoRA's update is dominated by one or two directions: most of its 16 are small.
DoRA's update isn't exactly low rank: normalising each row spreads a small tail over all directions (the flat part at about 0.05 on the plot).

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Overlap: do two runs write the same directions?

Rank-4 and rank-16 LoRA, both from seed 0, each give an update whose top 4 left singular vectors span a 4-dimensional subspace of the output space. Their overlap tells us whether a bigger adapter writes in the same place as a smaller one.
A random 4-dimensional subspace of a 768-dimensional space would overlap another by only $4/768 \approx 0.005$. We also compare each with full fine-tuning's top 4 directions.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def top_directions(name: str, seed: int, key: tuple, k: int = 4) -> t.Tensor:
    return t.linalg.svd(delta(name, seed, key).double())[0][:, :k]


def mean_overlap(pair_a, pair_b, k: int = 4) -> float:
    """Overlap of the top-k update directions of two runs, averaged over the 24 weights."""
    return float(np.mean([float(subspace_overlap(top_directions(*pair_a, key, k), top_directions(*pair_b, key, k))) for key in W0]))


overlaps = {
    "LoRA r=4 vs LoRA r=16": mean_overlap(("LoRA r=4", 0), ("LoRA r=16", 0)),
    "LoRA r=4 vs full fine-tuning": mean_overlap(("LoRA r=4", 0), ("full fine-tuning", 0)),
    "a random 4-dim subspace (4/768)": 4 / 768,
}
for name, value in overlaps.items():
    print(f"{name:34s} overlap {value:.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">LoRA r=4 vs LoRA r=16              overlap 0.421
LoRA r=4 vs full fine-tuning       overlap 0.260
a random 4-dim subspace (4/768)    overlap 0.005</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The top four directions that rank-4 LoRA writes overlap those of rank-16 LoRA by **0.421**, about 80 times the 0.005 of two unrelated four-dimensional subspaces: a bigger adapter writes largely in the same place as a smaller one.
Full fine-tuning's top four directions overlap rank 4's by **0.260**, lower but still about 50 times chance. The runs find a shared part of the pretrained weights' output space to write into, and the adapter's rank decides how much more it adds.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Intruder dimensions, and the controls

Now the new-directions question, with the controls beside it.
For every method we count intruder dimensions among the top $k=30$ singular vectors of each of the 24 weights, with $\tau = 0.8$ (a tuned vector is an intruder if its cosine with every pretrained singular vector is below 0.8).
The controls: for each LoRA r=4 run, a same-norm random rank-4 update added to the pretrained weights (and we evaluate the model that has it), and the random-label run.

**Make a prediction first:** which adds more intruder dimensions, LoRA at rank 4 or full fine-tuning? And what will the same-norm random update, which is exactly as large as LoRA's, add?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

K, TAU = 30, 0.8
ADDED = ["LoRA r=1", "LoRA r=4", "LoRA r=16", "DoRA r=4", "full fine-tuning", "same-norm random", "random labels"]

# The same-norm random control: LoRA r=4's update norm, random directions. Its accuracy comes from putting it into the model.
for seed in SEEDS:
    g = t.Generator().manual_seed(100 + seed)
    random_weights = {key: W0[key].float() + random_update_like(delta("LoRA r=4", seed, key), 4, g).float() for key in W0}
    control = copy.deepcopy(base_model)
    utils.set_attention_weights(control, random_weights)
    runs["same-norm random", seed] = SimpleNamespace(
        train=utils.accuracy(control, data["train"]), test=utils.accuracy(control, data["test"]), ood=utils.accuracy(control, data["ood"]),
        trainable=0, final_loss=float("nan"), weights=random_weights, seconds=0.0,
    )
    del control


def read_update(name: str, seed: int) -> dict:
    """Intruder dimensions and effective rank of one run's update in each of the 24 weights."""
    intruders = {key: intruder_dimensions(W0[key], runs[name, seed].weights[key], K, TAU) for key in W0}
    ranks = {key: float(effective_rank(update_spectrum(delta(name, seed, key)))) for key in W0}
    return {"intruders": intruders, "eff_rank": ranks}


readings = {(name, seed): read_update(name, seed) for name in tqdm(ADDED, desc="reading updates") for seed in SEEDS}
t.cuda.empty_cache()
summary = []
for name in ADDED:
    totals = [sum(readings[name, s]["intruders"].values()) for s in SEEDS]
    summary.append({
        "name": name, "intruders": totals[0], "intruder_seeds": totals, "eff_rank": float(np.mean(list(readings[name, 0]["eff_rank"].values()))),
        "ood": float(np.mean([runs[name, s].ood for s in SEEDS])), "ood_seeds": [runs[name, s].ood for s in SEEDS],
    })
display(pd.DataFrame([
    {"method": r["name"], "intruder dimensions, seeds 0/1/2": " / ".join(map(str, r["intruder_seeds"])), "effective rank of the update": f"{r['eff_rank']:.1f}",
     "held-out accuracy": f"{r['ood']:.3f}"} for r in summary
]).set_index("method"))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                 intruder dimensions, seeds 0/1/2  \
method                                              
LoRA r=1                                0 / 0 / 0   
LoRA r=4                                1 / 1 / 3   
LoRA r=16                            26 / 25 / 27   
DoRA r=4                                1 / 3 / 5   
full fine-tuning                        0 / 0 / 0   
same-norm random                        0 / 0 / 0   
random labels                           6 / 1 / 6   

                 effective rank of the update held-out accuracy  
method                                                           
LoRA r=1                                  1.0             0.936  
LoRA r=4                                  1.4             0.932  
LoRA r=16                                 1.9             0.930  
DoRA r=4                                  1.9             0.935  
full fine-tuning                         10.5             0.925  
same-norm random                          4.0             0.638  
random labels                             1.4             0.476  </pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature figure: what did the adapter write?

One figure puts every method and every control side by side.
Top row: how well each method does on held-out reviews (bars are the mean over three seeds, the line is the range), how many intruder dimensions it adds to the pretrained weights (seed 0, counted over all 24 attention weights), and the effective rank of its update.
Bottom row: where in the network the intruders are, and the effective rank layer by layer.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

layers = range(utils.N_LAYERS)
per_layer = {name: np.array([sum(readings[name, 0]["intruders"][l, w] for w in "qv") for l in layers]) for name in ADDED}
rank_by_layer = {name: np.array([np.mean([readings[name, 0]["eff_rank"][l, w] for w in "qv"]) for l in layers]) for name in ADDED}
utils.plot_signature(summary, per_layer, rank_by_layer, zero_shot["ood"])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/what_did_the_adapter_write.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

**The methods.** Held-out accuracy is the same for all five (0.925 to 0.936, within the seed range shown by the lines) and the two controls are far below: the random-label run is at chance (0.476) and the same-norm random update is at 0.638, which is the model's accuracy before any training (0.641).
A random update as large as LoRA's changes neither the answers nor, as the middle panel shows, the weights' singular vectors (0 intruder dimensions).
**The updates.** Full fine-tuning writes the highest-rank update (10.5) and no intruder dimensions at all: its update is small and spread.
LoRA writes rank-one-ish updates, and what it adds to the pretrained weights grows with its rank: no intruder dimensions at rank 1, 1, 1 and 3 over the three seeds at rank 4, and 26, 25 and 27 at rank 16. DoRA at rank 4 adds 1, 3 and 5.
That answers the prediction: LoRA adds more than full fine-tuning, and the rank-16 adapter far more than the rank-4 one.
**A control that didn't fail.** The random-label adapter adds 6, 1 and 6 intruder dimensions (at chance accuracy), as many as LoRA at rank 4 or more.
Intruders are not a mark of something learned: the loss never falls, the adapter keeps pushing, and its update grows. What the count tracks here is how far the update pushes.
We haven't separated rank from update size (at fixed `alpha / r`, a rank-16 update has more directions and a larger norm), so don't read "higher rank, more intruders" as a rule.
**Where.** The rank-16 adapter's intruders sit mostly in the last layers (8 to 11), and so do the random-label run's (layers 9 and 11). We didn't look into why.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - change one setting, retrain one adapter

Change the rank, `alpha` (the default is `2 * rank`) or the target layers (`utils.TARGETS` are the attention queries and values; `utils.MLP_TARGETS` are the MLP layers), and retrain.
It takes about 10 seconds and prints the held-out accuracy and the intruder dimensions it adds. What happens to the intruders when you multiply `alpha` by 4?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

try_rank, try_alpha, try_targets = 4, 8, utils.TARGETS
model, _, _ = finetune(seed=0, r=try_rank, alpha=try_alpha, targets=try_targets)
weights = utils.attention_weights(model) if try_targets == utils.TARGETS else None
print(f"rank {try_rank}, alpha {try_alpha}, targets {try_targets}: held-out accuracy {utils.accuracy(model, data['ood']):.3f}, trainable weights {count_trainable(model):,}")
if weights is not None:
    print("intruder dimensions over the 24 attention weights:", sum(intruder_dimensions(W0[key], weights[key], K, TAU) for key in W0))
del model
t.cuda.empty_cache()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">rank 4, alpha 8, targets ('q_proj', 'v_proj'): held-out accuracy 0.911, trainable weights 147,456
intruder dimensions over the 24 attention weights: 1</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

LoRA's update has at most r non-zero singular values, but a full fine-tune's own update is low rank in practice (effective rank 10.5 of 768).
LoRA runs of different ranks write largely in the same directions (overlap 0.42, against 0.005 for unrelated subspaces).
LoRA adds intruder dimensions to the pretrained weights and full fine-tuning adds none, but a same-norm random update adds none and the random-label run adds as many as LoRA, so the count follows how hard the update pushes, not what was learned.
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
You've written LoRA and DoRA, fine-tuned GPT-Neo-125M with them and read what the updates wrote. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one setting beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and a neighbouring interval earns half; a ranking earns one point for each pair of runs you order correctly. There are 14 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson. In your runs (seed 0, `alpha = 2 * rank`, adapters on the attention queries and values, 300 steps):
LoRA at ranks 1, 4 and 16 reached held-out accuracies of 0.936, 0.932 and 0.930 (means over three seeds), and the rank-4 adapters trained 147,456 weights.
At those settings the three ranks added 0, 1 and 26 intruder dimensions (seed 0), and the top 4 update directions of rank 4 and rank 16 overlapped by 0.421, against 0.005 for unrelated subspaces.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A rank in between &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 you fine-tuned LoRA at ranks 1, 4 and 16 and read the accuracy on held-out reviews.

**This question changes.** The rank: 2, between two you ran.

```diff
- model, losses, _ = finetune(seed=0, r=4)
+ model, losses, _ = finetune(seed=0, r=2)
```

**What is the held-out accuracy?** Quiz runs use seeds 0, 1 and 2; the answer is their median.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.65 | 0.65 to 0.80 | 0.80 to 0.90 | 0.90 to 0.99 | above 0.99 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. A larger alpha &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 the rank-16 adapter used `alpha = 32` (the default `2 * rank`), so its update was scaled by `alpha / r = 2`, and it reached 0.930 on the held-out reviews.

**This question changes.** Alpha: four times the default, so the update is scaled by 8.

```diff
- model, losses, _ = finetune(seed=0, r=16, alpha=32)
+ model, losses, _ = finetune(seed=0, r=16, alpha=128)
```

**What is the held-out accuracy?** Quiz runs use seeds 0, 1 and 2; the answer is their median.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.45 | 0.45 to 0.80 | 0.80 to 0.90 | 0.90 to 0.97 | above 0.97 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. A larger alpha, three ranks &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4 you counted intruder dimensions (`k = 30`, `tau = 0.8`, over all 24 attention weights) for LoRA at ranks 1, 4 and 16 with `alpha = 2 * rank`.

**This question changes.** Alpha: four times the default at every rank, so every update is scaled by 8.

```diff
- model, losses, _ = finetune(seed=0, r=r)
+ model, losses, _ = finetune(seed=0, r=r, alpha=8 * r)
```

**Rank the three runs by the number of intruder dimensions, lowest to highest**, writing runs as e.g. `C < B = A`, with `=` for two within 5 of each other. The runs are **A** rank 1, **B** rank 4 and **C** rank 16. Each count is the median over seeds 0, 1 and 2.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Adapters on the MLP &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 the rank-4 adapters sat on the attention queries and values (`utils.TARGETS`) and trained 147,456 weights.

**This question changes.** The target layers: the two MLP matrices of every layer, which no run of yours adapted. In GPT-Neo-125M `c_fc` maps 768 to 3072 and `c_proj` maps 3072 back to 768.

```diff
- apply_lora(model, utils.TARGETS, 4, 8)
+ apply_lora(model, utils.MLP_TARGETS, 4, 8)
```

**How many weights train?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 100,000 | 100,000 to 250,000 | 250,000 to 500,000 | 500,000 to 1,000,000 | above 1,000,000 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. The same adapter, another seed &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4 you measured the overlap of the top 4 update directions of rank-4 and rank-16 LoRA (same seed), averaged over the 24 attention weights, and compared it with 4/768 for unrelated subspaces.

**This question changes.** The pair: two rank-4 runs with different seeds, so different initialisations and different batches.

```diff
- mean_overlap(("LoRA r=4", 0), ("LoRA r=16", 0))
+ mean_overlap(("LoRA r=4", 0), ("LoRA r=4", 3))
```

**What is the overlap?** Quiz runs pair seeds 0, 1 and 2 with 3, 4 and 5; the answer is the median of the three overlaps.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.15 | 0.15 to 0.30 | 0.30 to 0.50 | above 0.50 |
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
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

quiz = Quiz({
    "Q1": Interval("d", points=2),
    "Q2": Interval("b", points=3),
    "Q3": Ranking("A < B < C"),
    "Q4": Interval("c", points=3),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a rank in between</summary>

Rank 2 reaches **0.940, 0.906 and 0.987** on the held-out reviews over seeds 0, 1 and 2 (median 0.940), and 1.000 on the training reviews. In Part 2 ranks 1, 4 and 16 gave 0.936, 0.932 and 0.930.

**Answer: d.**

**The mental model.** In Part 2 every rank from 1 to 16 landed at the same held-out accuracy, within the seed spread, and full fine-tuning did too. Rank 2 is between two ranks you ran, so it lands there as well.

If you chose c or below, you expected a small adapter to lack capacity: this task doesn't need it. If you chose e, the best single seed got close (0.987), but the median is not perfect.
</details>

<details>
<summary>Reveal - Q2: a larger alpha</summary>

With `alpha = 128` the rank-16 adapter reaches **0.586, 0.607 and 0.714** on the held-out reviews (median 0.607), against 0.930 with `alpha = 32`. It still fits the training reviews (0.991, 1.000 and 1.000).

**Answer: b.**

**The mental model.** `alpha / r` multiplies the whole update, so raising alpha four times is raising the step size and the size of the update four times, at the same learning rate.
The adapter still memorises the training reviews, but the large update moves the model away from what it knew and generalises worse: held-out accuracy falls from 0.93 to the region of the model before any training (0.641).
Part 4 showed the same knob from the other side: the count of intruder dimensions grows with the size of the update.

If you chose c, d or e, you expected a bigger alpha to be harmless or helpful. At rank 4 it is harmless (0.926, 0.958 and 0.917 in the Q3 runs), so the effect depends on rank here, and we haven't separated rank from the size of the update.
</details>

<details>
<summary>Reveal - Q3: a larger alpha, three ranks</summary>

With `alpha = 8 * r` the intruder-dimension counts over the 24 attention weights are **15, 17 and 15** for rank 1 (median 15), **108, 60 and 140** for rank 4 (median 108) and **212, 178 and 129** for rank 16 (median 178). With `alpha = 2 * r` and seed 0 they were 0, 1 and 26.

**Answer: A < B < C.**

**The mental model.** The count grows with the size of the update.
A larger alpha makes the update four times larger at every rank, so the counts rise at every rank (0 to 15, 1 to 108, 26 to 212), and the order from Part 4 survives: more directions, more intruders.
Rank 4's and rank 16's seed ranges touch (140 against 129), so the gap between them is the least certain part of the order.

If you chose a tie between A and B, you expected rank 1 to add nothing as it did at the default alpha; it doesn't once the update is large.
</details>

<details>
<summary>Reveal - Q4: adapters on the MLP</summary>

A rank-4 adapter on `c_fc` (768 to 3072) and `c_proj` (3072 to 768) holds 4 x (768 + 3072) = 15,360 weights per matrix, 30,720 per layer, **368,640** in all. The attention adapters held 147,456. This is the live count, and it needs no training.

**Answer: c.**

**The mental model.** A rank-r adapter on a matrix of shape `(out, in)` holds `r x (out + in)` weights, which is the Part 1 count.
The MLP matrices are four times as wide as the attention matrices, so they cost 2.5 times as much per layer even at the same rank. (For the reveal we also trained it: rank 4 on the MLP reached 0.943 on the held-out reviews, like every other setting.)

If you chose b, you counted only one of the two MLP matrices or one of the factors. If you chose d, you may have used `r x out x in`.
</details>

<details>
<summary>Reveal - Q5: the same adapter, another seed</summary>

The overlap of the top 4 update directions of rank-4 runs with seeds 0, 1 and 2 against new runs with seeds 3, 4 and 5 is **0.418, 0.384 and 0.400** (median 0.400). Rank 4 against rank 16 was 0.421 and unrelated subspaces give 0.005.

**Answer: d.**

**The mental model.** Different seeds mean different random `A` matrices and different batches, yet the runs write mostly into the same part of the output space: the task, not the initialisation, decides much of where an update goes.
That is the result you saw for rank 4 against rank 16 (0.421). But the overlap is far from 1: about half of what each run writes is its own.

If you chose a or b, you expected two runs from different initialisations to be unrelated, which would be about 0.005. If you chose e, you expected the same task to fix the directions: top directions of a rank-4 update still differ from run to run.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q1 is the cheapest: it is one fine-tune of about 10 seconds. Run it with a different seed and see how far the answer moves.

```python
model, _, _ = finetune(seed=1, r=2)
print(utils.accuracy(model, data["ood"]))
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
QUIZ_SEEDS = (0, 1, 2)
key = {}


def key_runs(label, seeds=QUIZ_SEEDS, **config):
    """Fine-tune one quiz setting over several seeds; keep accuracies, training accuracy and (attention targets) weights."""
    out = []
    for seed in seeds:
        model, _, _ = finetune(seed=seed, **config)
        out.append(SimpleNamespace(ood=utils.accuracy(model, data["ood"]), train=utils.accuracy(model, data["train"]), weights=utils.attention_weights(model)))
        del model
    print(f"{label}: held-out accuracy {[round(r.ood, 3) for r in out]}, training accuracy {[round(r.train, 3) for r in out]}")
    return out


key["r2"] = key_runs("Q1, rank 2", r=2)
key["r16_a128"] = key_runs("Q2, rank 16 with alpha 128", r=16, alpha=128)
key["r1_a8"] = key_runs("Q3, rank 1 with alpha 8", r=1, alpha=8)
key["r4_a32"] = key_runs("Q3, rank 4 with alpha 32", r=4, alpha=32)
key["r4_new"] = key_runs("Q5, rank 4 with new seeds", seeds=(3, 4, 5), r=4)
mlp_model = apply_lora(copy.deepcopy(base_model), utils.MLP_TARGETS, 4, 8)
q4_value = count_trainable(mlp_model)
del mlp_model
mlp_run = key_runs("(for the reveal) rank 4 on the MLP", seeds=(0,), r=4, targets=utils.MLP_TARGETS)
t.cuda.empty_cache()
q1_value, q2_value = (float(np.median([r.ood for r in key[name]])) for name in ("r2", "r16_a128"))
intruder_counts = {
    name: [sum(intruder_dimensions(W0[k], r.weights[k], K, TAU) for k in W0) for r in key[name]] for name in ("r1_a8", "r4_a32", "r16_a128")
}
q3_values = {letter: float(np.median(intruder_counts[name])) for letter, name in zip("ABC", ("r1_a8", "r4_a32", "r16_a128"))}
print("Q3: intruder dimensions with alpha 8r, per seed:", intruder_counts, "(alpha 2r, seed 0, Part 4:", {n: sum(readings[n, 0]["intruders"].values()) for n in ("LoRA r=1", "LoRA r=4", "LoRA r=16")}, ")")
print(f"Q4: trainable weights of rank-4 adapters on c_fc and c_proj: {q4_value:,} (on q_proj and v_proj: {runs['LoRA r=4', 0].trainable:,})")
q5_overlaps = [
    float(np.mean([float(subspace_overlap(top_directions("LoRA r=4", seed, k), t.linalg.svd((run.weights[k] - W0[k]).double())[0][:, :4])) for k in W0]))
    for seed, run in zip(QUIZ_SEEDS, key["r4_new"])
]
q5_value = float(np.median(q5_overlaps))
print(f"Q5: overlap of the top-4 update directions, rank 4 seeds 0, 1, 2 against seeds 3, 4, 5: {[round(v, 3) for v in q5_overlaps]}; median {q5_value:.3f}")
print(f"key runs took {time.perf_counter() - started:.0f} s")
utils.plot_quiz_runs(
    q1={"r=1": runs["LoRA r=1", 0].ood, "r=2 (median)": q1_value, "r=4": runs["LoRA r=4", 0].ood, "r=16": runs["LoRA r=16", 0].ood},
    q2={"alpha 32": runs["LoRA r=16", 0].ood, "alpha 128 (median)": q2_value},
    q3={"alpha 2r": [sum(readings[n, 0]["intruders"].values()) for n in ("LoRA r=1", "LoRA r=4", "LoRA r=16")], "alpha 8r (median)": list(q3_values.values())},
    q4={"q_proj, v_proj": runs["LoRA r=4", 0].trainable, "c_fc, c_proj": q4_value},
    q5={"rank 4 vs rank 16": overlaps["LoRA r=4 vs LoRA r=16"], "rank 4, seed vs seed (median)": q5_value, "unrelated": 4 / 768},
)
# The written key must match what these runs produced.
EDGES = {"Q1": [0.65, 0.8, 0.9, 0.99], "Q2": [0.45, 0.8, 0.9, 0.97], "Q4": [100_000, 250_000, 500_000, 1_000_000], "Q5": [0.05, 0.15, 0.30, 0.50]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert Ranking.from_values(q3_values, eps=5).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3_values, eps=5).key_text}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
if t.cuda.is_available():
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

One panel per question. **Q1:** held-out accuracy at ranks 1, 2 (median of three seeds), 4 and 16: all about 0.93 to 0.94. **Q2:** the rank-16 adapter at `alpha = 32` (0.930, Part 2) and at `alpha = 128` (median 0.607).
**Q3:** intruder dimensions at `alpha = 2r` (seed 0) and `alpha = 8r` (median of three seeds) for ranks 1, 4 and 16. **Q4:** trainable weights of rank-4 adapters on the attention and on the MLP.
**Q5:** overlaps of top-4 directions: rank 4 against rank 16 (0.421), rank 4 against a rank-4 run with another seed (median 0.400) and unrelated subspaces (0.005).

</details>

## What this quiz tested

- **Rank barely matters on an easy task** (Q1): a rank-2 adapter lands where ranks 1, 4, 16 and full fine-tuning did.
- **Alpha scales the update** (Q2): a four-times larger alpha at rank 16 keeps the training fit and loses most of the held-out accuracy.
- **Intruder dimensions track the size of the update** (Q3): they grow with rank and with alpha.
- **Adapter size is a formula** (Q4): `r x (out + in)` per matrix.
- **The task shapes the directions** (Q5): runs from different seeds share about 0.4 of their top directions, 80 times chance.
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
## What have we learned?

We wrote LoRA and DoRA, put them in a real transformer and checked that merging changes nothing.
On a review task with negation, rank-1 LoRA matched full fine-tuning's held-out accuracy (0.936 against 0.925) while training about 0.03% of the weights, and a random-label adapter, with as many weights, learned nothing.
Reading the updates gave us three things. A full fine-tune's own update is low rank in practice (effective rank 10.5 of 768), which is what LoRA bets on.
Adapters of different ranks and seeds write largely in the same directions (overlap 0.4 against 0.005 for chance). And LoRA adds intruder dimensions to the pretrained weights where full fine-tuning adds none.
But the same-norm random update added none and the random-label run added as many as LoRA, so the count follows the size and persistence of the update, not what was learned.
DoRA behaved like LoRA on accuracy, and its magnitude and direction changes were less tightly coupled (+0.41 against +0.78).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A toy where an adapter can learn a shortcut

The simplest version of "what did the adapter learn?" has no transformer. Eight inputs, a frozen 2 x 8 weight, and a rank-1 adapter. One direction in input space (`mechanism`) carries the label, but noisily.
One coordinate (the shortcut) carries it strongly in the training data, and is *reversed* in the held-out data. A rank-1 update reads the input along a single direction, so it has to pick how to split it between the two.
Which does it follow, and how does that depend on how strong the shortcut is?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def toy_adapter(shortcut_strength: float, seed: int = 0):
    """Train a rank-1 adapter on a frozen 2 x 8 weight. Returns accuracy where the shortcut holds and where it is reversed."""
    g = t.Generator().manual_seed(seed)
    mechanism = t.randn(8, generator=g)
    mechanism[0] = 0.0  # coordinate 0 is the shortcut, so the mechanism lives in the other seven
    mechanism = F.normalize(mechanism, dim=0)

    def batch(n: int, shortcut_agrees: bool):
        y = t.randint(0, 2, (n,), generator=g)
        sign = (2 * y - 1).float()
        x = 0.5 * t.randn(n, 8, generator=g) + sign[:, None] * mechanism
        x[:, 0] += shortcut_strength * sign * (1 if shortcut_agrees else -1)
        return x, y

    w0 = 0.1 * t.randn(2, 8, generator=g)
    a = nn.Parameter(0.1 * t.randn(1, 8, generator=g))
    b = nn.Parameter(t.zeros(2, 1))
    optimizer = t.optim.Adam([a, b], lr=0.05)
    x_train, y_train = batch(512, True)
    for _ in range(200):
        loss = F.cross_entropy(x_train @ (w0 + lora_delta(a, b, 1.0)).T, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    weight = w0 + lora_delta(a, b, 1.0).detach()
    x_reversed, y_reversed = batch(2000, False)
    return [float(((x @ weight.T).argmax(-1) == y).float().mean()) for x, y in ((x_train, y_train), (x_reversed, y_reversed))]


for strength in (0.5, 1.0, 2.0, 3.0):  # try other strengths, or seeds
    held, reversed_ = toy_adapter(strength)
    print(f"shortcut strength {strength}: accuracy where the shortcut holds {held:.3f}, where it is reversed {reversed_:.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">shortcut strength 0.5: accuracy where the shortcut holds 0.984, where it is reversed 0.866
shortcut strength 1.0: accuracy where the shortcut holds 1.000, where it is reversed 0.442
shortcut strength 2.0: accuracy where the shortcut holds 1.000, where it is reversed 0.226
shortcut strength 3.0: accuracy where the shortcut holds 1.000, where it is reversed 0.071</pre>

</details>


'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

- **Other models or tasks.** We fine-tuned one 125M-parameter model on one synthetic task, and every method reached near-ceiling accuracy on the reviews it trained on.
  The held-out comparison is separated by only a few points, within the seed spread, so "rank 1 matches full fine-tuning" is about this task. A harder one can separate the methods.
- **That intruder dimensions mean anything yet.** The count depends on the threshold `tau`, on how many singular vectors we examine (`k`), on the learning rate and on how long we train. A larger `alpha` gives many more of them.
  We don't test whether they cause forgetting, which is what the paper links them to.
- **Why a same-norm random update does nothing.** We show that it adds no useful behaviour and no intruders. We don't separate "random" from "not aligned with the pretrained weights' own structure".
- **Mixed precision, quantisation or large models.** We train in float32. 15.3 adds quantisation, and the behaviour of 7B-parameter models isn't something a 125M model can show.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further investigations

1. Train each method for 100, 300 and 1000 steps. Do the intruder dimensions grow with training time, or with the size of the update?
2. Put DoRA's magnitude vector on a different footing: freeze it. Does the correlation between magnitude and direction change in Part 3's picture look like LoRA's or full fine-tuning's?
3. Repeat the study on a task that LoRA at rank 1 can't fit. Does the update's effective rank rise to meet it?

## Reading

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Hu et al.), including the subspace similarity analysis we used in Part 4.
- [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) (Liu et al.), the source of the magnitude and direction picture.
- [LoRA vs Full Fine-tuning: An Illusion of Equivalence](https://arxiv.org/abs/2410.21228) (Shuttleworth et al.), which defines intruder dimensions.
- [Evolution Strategies at the Hyperscale](https://arxiv.org/abs/2511.16652): it perturbs each weight matrix with a rank-r matrix of the same shape as a LoRA update and averages over a population of them, a use of low-rank structure that has nothing to do with gradient descent.
- Next in this chapter: 15.2 compares LoRA with full fine-tuning in more depth and 15.4 follows the adapter as a behaviour appears.
'''
