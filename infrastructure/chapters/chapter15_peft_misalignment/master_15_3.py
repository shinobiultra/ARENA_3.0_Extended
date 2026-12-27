# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "NF4 and the real storage", "icon": "1-circle-fill", "subtitle": "(30%)"},
    {"title": "Adapters on a 4-bit base", "icon": "2-circle-fill", "subtitle": "(30%)"},
    {"title": "The measured comparison", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "Comparing two correct computations", "icon": "4-circle-fill", "subtitle": "(15%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [15.3] QLoRA from Scratch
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
**Can a small trainable adapter recover a new rule after we squeeze a pretrained model's frozen weights down to four bits?**

QLoRA ([Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)) is the trick that made fine-tuning a 65B model fit on
one GPU: store the frozen base model in a 4-bit format called **NF4**, quantize the quantization scales a second time,
and train an ordinary LoRA adapter on top in higher precision. Gradients flow *through* the 4-bit weights into the
adapter, but the 4-bit weights themselves never change.

In this lesson you build every piece of that yourself, check each one against `bitsandbytes` (the library QLoRA actually
uses), and then teach TinyStories-1M a made-up rule: a prompt mentioning `dax` should end in ` red`, and one mentioning
`wug` should end in ` blue`.

```text
Using the same codebook, decode Alice's marker dax as   ->  red
Complete this entry: Ben, badge wug, color              ->  blue
```

On prompts written with templates the adapter never trained on, QLoRA, BF16 LoRA and full fine-tuning all get
**every one right in all 3 seeds** (accuracy 1.000), while an adapter trained on shuffled labels gets **0.492** and the
untrained 4-bit model 0.375. The 4-bit base costs nothing here. But four bits are not free everywhere: one outlier of 6.0
in a block of 32 small weights raises that block's largest rounding error from **0.049 to 0.272**, because all 32 weights
share one scale.

**Make a prediction first:** a 4-bit base stores each frozen weight in a quarter of the bits of bf16. Will it make
*training* eight times smaller than full fine-tuning? Four times smaller than BF16 LoRA? Write your guesses down;
section 3️⃣ measures it.

**In this section you will:**

- build the NF4 codebook, blockwise quantization and double quantization, and check them against `bitsandbytes`;
- wrap a 4-bit base in a trainable adapter and train it;
- measure where the memory actually goes;
- compare a fused 4-bit kernel with a dense matmul, and learn to judge the difference in units of the last place.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [15.1] LoRA and DoRA from Scratch, [15.2] LoRA, DoRA and Full Fine-Tuning on TinyStories.

[2.4.1] RLHF builds LoRA in its Part 2, with the transposed convention `x A B` (there `A` has shape `(in, r)`); this
lesson uses 15.1's convention, $W + \frac{\alpha}{r} B A$ with `A` of shape `(r, in)`. Singular values and effective
rank, used for the update spectra in 3️⃣, are built in [0.7 Foundations
Toolkit](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb),
Part 2.

**Setup:** needs an NVIDIA GPU (bitsandbytes' 4-bit kernels; sections 1️⃣ and 2️⃣ run on a CPU); about 2 minutes;
downloads under 20 MB (TinyStories-1M). The numbers on this page come from one GPU run.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ NF4 and the real storage

You'll build the NF4 lookup table, blockwise absmax quantization and its inverse, and match `bitsandbytes` exactly.
You'll see what one outlier does to the weights that share its block. Then you'll quantize the scales themselves (double
quantization), and count the bytes a real `Linear4bit` layer actually allocates, separately from the paper's
bits-per-weight formula.

> ##### Learning Objectives
>
> - Implement NF4 quantization and dequantization, and check them exactly against `bitsandbytes`
> - Explain why one outlier damages its block's neighbours, and how block size trades error for scale storage
> - Distinguish the paper's amortized bits-per-parameter from the tensors a real layer allocates

### 2️⃣ Adapters on a 4-bit base

You'll write a straight-through estimator, a `QLoRALinear` wrapper around a real `bitsandbytes` 4-bit layer, and the
injection that freezes everything but the adapters. Then you'll build the codebook task as a complete cross of subjects,
templates and labels, so that no shortcut but the marker can solve it, and the training loop all three methods share.

> ##### Learning Objectives
>
> - Keep a frozen 4-bit base and trainable fp32 adapter factors separate, and check gradients reach only the adapter
> - Build a task whose controls (marker swapped, marker removed, name only, random labels) each rule out one shortcut
> - Separate the two-label task loss from the full-vocabulary replay loss

### 3️⃣ The measured comparison

You'll load the pinned model through a strict 4-bit loader, train five arms over 3 seeds (QLoRA, BF16 LoRA, full BF16,
random labels and a same-norm random adapter), and break the resident training state into parameters, buffers, gradients
and optimizer state.

> ##### Learning Objectives
>
> - Compare QLoRA with BF16 LoRA and full fine-tuning on behaviour, with every control on the same axes
> - Measure where training memory goes, and explain why a 4-bit base does not make this training eight times smaller
> - Read the updates' spectra beside a same-norm random adapter

### 4️⃣ Comparing two correct computations

The fused 4-bit kernel and a dense bf16 matmul of the same dequantized weight disagree by up to 0.03125. Is that a bug?
You'll learn what a bf16 ULP (unit in the last place) is, measure the disagreement in ULPs and against an fp64
reference, and find out what the disagreement really is.

> ##### Learning Objectives
>
> - Compute the spacing of the bf16 grid at any value, and distances in ULPs
> - Judge two floating-point paths against each other and against a higher-precision reference, in ULPs
> - Explain why an absolute tolerance is the wrong yardstick for outputs of different magnitudes
> - Tell a rounding difference from a difference in the numbers being multiplied

### 🎯 Held-out Quiz

Five runs we didn't show you: a bigger block, double quantization off, a smaller adapter, larger inputs and fewer updates.

### ☆ Bonus

An anomaly hunt, paged optimizers, and what this lesson doesn't show.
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
import gc
import math
import statistics
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython.display import display
from torch import nn

warnings.filterwarnings("ignore", module="bitsandbytes")
import bitsandbytes as bnb
import bitsandbytes.functional as bnb_functional

device = t.device("cuda" if t.cuda.is_available() else "cpu")

chapter = "chapter15_peft_misalignment"
section = "part3_qlora_from_scratch"
# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
section_dir = root_dir / chapter / "exercises" / section
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

from chapter15_peft_misalignment.exercises.part3_qlora_from_scratch import tests, utils
from chapter15_peft_misalignment.exercises.part3_qlora_from_scratch.utils import (
    BATCH_SIZE,
    DOUBLE_QUANT_BLOCK_SIZE,
    INTENDED_QUANTIZED_SUFFIXES,
    LABEL_TEXT,
    MARKERS,
    MODEL_ID,
    MODEL_REVISION,
    NF4_BLOCK_SIZE,
    SEEDS,
    STEPS,
    TARGET_MODULES,
    BehaviorMetrics,
    DoubleQuantizedScales,
    NF4Tensor,
    PromptExample,
    SpectrumMetrics,
    TrainTrace,
)

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ NF4 and the real storage
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## NF4 is a lookup table

A 4-bit number can take 16 values, so 4-bit quantization is really a question of *which* 16 values. Integer quantization
(INT4) spaces them evenly. **NF4** ("4-bit NormalFloat") puts them at the quantiles of a normal distribution, because
pretrained weights are roughly normal: there are many values near zero and few in the tails, so the codes are packed
close together near zero and spread out towards ±1. Each code is then used about equally often, which is the best you
can do with 16 values if you want each one to carry as much information as possible.

To use the table, a weight matrix is flattened and cut into **blocks** of 64 values. Each block stores:

- its **absmax** $s = \max_i |w_i|$, one float per block, and
- for each weight, the index of the NF4 code closest to $w_i / s$ (so every normalized value lies in $[-1, 1]$, where the codebook lives).

Dequantization is a table lookup times the block's scale: $\hat w_i = \text{code}[\text{index}_i] \cdot s$. The table
has an exact zero (so zero weights and padding stay zero), and ±1 (so the block's largest weight is reconstructed
exactly).

<details>
<summary>Where exactly do the 16 values come from?</summary>

Dettmers et al. take quantiles of $\mathcal{N}(0, 1)$, normalize them into $[-1, 1]$, and build the table asymmetrically
(8 non-negative values from one half of the distribution, 7 negative values from the other, plus a shared zero) so that
zero is represented exactly. You don't need to derive them: `bitsandbytes` hard-codes the 16 numbers, and your table
must match them bit for bit.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - NF4 quantization and dequantization

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Implement:

- `nf4_codebook()`: the 16 NF4 values in increasing order (copy them from `bitsandbytes.functional.get_4bit_type("nf4")`, or type them in);
- `blockwise_absmax(values, block_size)`: flatten, pad the last block with zeros, and return one absmax per block;
- `quantize_nf4(values, block_size)`: return an `NF4Tensor` holding the nearest-code index of every (padded) value as
  `uint8`, the block scales, and the original shape and number of elements;
- `dequantize_nf4(quantized)`: look the codes up, multiply by the block scales, drop the padding and restore the shape;
- `quantization_error(reference, reconstructed)`: the MSE, the largest absolute error, the cosine similarity and the
  signal-to-quantization-noise ratio in dB, $10 \log_{10}\big(\overline{w^2} / \overline{(w - \hat w)^2}\big)$.
  A zero vector has no direction, so we need a convention. Give two all-zero tensors a cosine score of 1 for an exact match and give a single all-zero tensor a score of 0.
  For nonzero tensors, the angle should stay the same even if you scale both vectors down by a factor of $10^{10}$.

The test compares your reconstruction of 64 values with `bitsandbytes`' own and requires them to be *equal*, not just close.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def nf4_codebook(*, device: t.device | str = "cpu", dtype: t.dtype = t.float32) -> t.Tensor:
    """The 16 NF4 values used by bitsandbytes, in increasing order."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return t.tensor(
        [
            -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
            -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
            0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
            0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
        ],
        device=device,
        dtype=dtype,
    )
    # END SOLUTION


def blockwise_absmax(values: t.Tensor, *, block_size: int = NF4_BLOCK_SIZE) -> t.Tensor:
    """One absolute maximum per block of the flattened tensor, padding the final block with zeros."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if values.numel() == 0:
        raise ValueError("cannot quantize an empty tensor")
    flat = values.detach().float().flatten()
    padded = F.pad(flat, (0, math.ceil(flat.numel() / block_size) * block_size - flat.numel()))
    return padded.view(-1, block_size).abs().amax(dim=1)
    # END SOLUTION


def quantize_nf4(values: t.Tensor, *, block_size: int = NF4_BLOCK_SIZE) -> NF4Tensor:
    """Nearest-code NF4 quantization after normalizing each block by its absmax."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scales = blockwise_absmax(values, block_size=block_size)
    flat = values.detach().float().flatten()
    blocks = F.pad(flat, (0, scales.numel() * block_size - flat.numel())).view(-1, block_size)
    normalized = blocks / scales.clamp_min(t.finfo(t.float32).tiny)[:, None]
    codebook = nf4_codebook(device=values.device)
    indices = (normalized[..., None] - codebook).abs().argmin(dim=-1).to(t.uint8)
    return NF4Tensor(indices, scales, tuple(values.shape), values.numel(), block_size)
    # END SOLUTION


def dequantize_nf4(quantized: NF4Tensor, *, dtype: t.dtype = t.float32) -> t.Tensor:
    """Invert `quantize_nf4`: look up each code, multiply by its block's scale, drop the padding."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    codebook = nf4_codebook(device=quantized.indices.device)
    blocks = codebook[quantized.indices.long()] * quantized.absmax[:, None]
    return blocks.flatten()[: quantized.numel].reshape(quantized.shape).to(dtype)
    # END SOLUTION


def quantization_error(reference: t.Tensor, reconstructed: t.Tensor) -> dict[str, float]:
    """MSE, largest absolute error, cosine similarity and SQNR (dB) of a reconstruction."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if reference.shape != reconstructed.shape:
        raise ValueError("reference and reconstructed tensors must have the same shape")
    ref, rec = reference.detach().float().flatten(), reconstructed.detach().float().flatten()
    error = rec - ref
    tiny = t.finfo(t.float32).tiny
    signal, noise = ref.square().mean().clamp_min(tiny), error.square().mean().clamp_min(tiny)
    # Compute the angle in float64 so even very short nonzero vectors keep their direction.
    a, b = ref.double(), rec.double()
    denominator = a.norm() * b.norm()
    cosine = (t.dot(a, b) / denominator).item() if denominator > 0 else float(t.equal(a, b))
    return {
        "mse": float(error.square().mean()),
        "max_abs_error": float(error.abs().max()),
        "cosine_similarity": float(cosine),
        "sqnr_db": float(10 * t.log10(signal / noise)),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_nf4_codebook(nf4_codebook)
    tests.test_blockwise_absmax(blockwise_absmax)
    tests.test_quantize_dequantize_nf4(quantize_nf4, dequantize_nf4)
    tests.test_quantization_error(quantization_error)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - padding and the nearest code</summary>

Pad *after* flattening: `F.pad(flat, (0, n_padded - n))`, then `.view(-1, block_size)`. A block of zeros has absmax 0,
so clamp the scale before dividing (`scales.clamp_min(t.finfo(t.float32).tiny)`); its values normalize to 0, which is in
the table.

For the nearest code, broadcast: `normalized[..., None] - codebook` has shape `(n_blocks, block_size, 16)`; take `.abs().argmin(-1)`.
</details>

<details>
<summary>Hint - my reconstruction is close to bitsandbytes' but not equal</summary>

Check the codebook values (they must be the exact float32 numbers `bitsandbytes` uses), and that you multiply the
looked-up code by the scale in float32 rather than, say, dividing by the reciprocal of the scale. The test also
quantizes an all-zero tensor, which must come back exactly zero.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One outlier, 31 neighbours

Every weight in a block is divided by the same absmax. If one weight in the block is much larger than the others, the
normalized values of all the others are squeezed towards zero, where the 16 codes can tell only a few of them apart.

**Make a prediction first:** 256 small weights ($0.2 \cdot \mathcal{N}(0, 1)$), blocks of 32, and one weight set to an
outlier of **6.0**. What happens to the reconstruction error of the outlier's 31 neighbours in its block? And to the
weights in the other blocks? Roughly how large can the neighbours' error get?

Then run the cell. It quantizes the weights twice, with the outlier and with the outlier set to zero, and plots each weight's absolute error.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def block_max_error(original: t.Tensor, reconstructed: t.Tensor, *, block_size: int, block: int = 0) -> float:
    """The largest absolute reconstruction error inside one block."""
    errors = (original - reconstructed).abs()
    return float(errors[block * block_size : (block + 1) * block_size].max())


def outlier_play(block_size: int = 32, outlier: float = 6.0, seed: int = 7, n: int = 256) -> dict[str, Any]:
    generator = t.Generator().manual_seed(seed)
    weights = 0.2 * t.randn(n, generator=generator)
    weights[0] = outlier
    clean = weights.clone()
    clean[0] = 0.0
    out = {"weights": weights, "clean": clean}
    for name, values in (("weights", weights), ("clean", clean)):
        out[name + "_rec"] = dequantize_nf4(quantize_nf4(values, block_size=block_size))
        out[name + "_block_max"] = block_max_error(values, out[name + "_rec"], block_size=block_size)
    return out


if MAIN:
    PLAY_BLOCK_SIZE = 32
    PLAY_OUTLIER = 6.0
    play = outlier_play(PLAY_BLOCK_SIZE, PLAY_OUTLIER)
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), layout="constrained")
    for name, label, color in (("weights", f"with an outlier of {PLAY_OUTLIER}", "#d62728"), ("clean", "outlier set to 0", "#1f77b4")):
        errors = (play[name] - play[name + "_rec"]).abs()
        axes[0].plot(range(1, len(errors)), errors[1:], ".-", ms=3, lw=0.6, color=color, label=label)
        axes[1].plot(play[name][1:PLAY_BLOCK_SIZE], play[name + "_rec"][1:PLAY_BLOCK_SIZE], "o", ms=4, color=color, label=label)
    for edge in range(PLAY_BLOCK_SIZE, len(play["weights"]), PLAY_BLOCK_SIZE):
        axes[0].axvline(edge - 0.5, color="#adb5bd", lw=0.7)
    axes[0].set(xlabel="weight index (outlier at 0 not shown; grey lines are block edges)", ylabel="|w - ŵ|",
                title="Reconstruction error of every weight")
    axes[1].plot([-0.6, 0.6], [-0.6, 0.6], "k--", lw=0.8, label="exact")
    axes[1].set(xlabel="original weight", ylabel="reconstructed weight", title="The outlier's block, outlier excluded")
    for ax in axes:
        ax.legend(fontsize=8)
    plt.show()
    print(f"largest error in the outlier's block: {play['weights_block_max']:.3f} (outlier set to 0: {play['clean_block_max']:.3f})")
    print(f"largest error in every other block:    {(play['weights'] - play['weights_rec'])[PLAY_BLOCK_SIZE:].abs().max():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/qlora_outlier_play.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">largest error in the outlier's block: 0.272 (outlier set to 0: 0.049)
largest error in every other block:    0.077</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

With the outlier, the block's scale is 6.0 instead of about 0.5, so its 31 small neighbours are normalized into roughly
$[-0.1, 0.1]$. Only three codes live there (−0.091, 0 and 0.080), so most neighbours are rounded to zero or to ±0.5
(that is, ±0.08 × 6): the right panel shows them collapsing onto three horizontal lines. Their error is now bounded by
half the gap between those codes times 6, about a quarter, where before it was a few hundredths. The other seven blocks
don't notice the outlier at all: each block has its own scale.

That locality is the point of blockwise quantization. With one scale for the whole tensor, every one of the 256 weights
would have been squeezed. Smaller blocks contain the damage further, at the price of more scales to store, which is what
double quantization (next) makes cheaper.
</details>

**Try it.** Change `PLAY_BLOCK_SIZE` to 8 or 128, or `PLAY_OUTLIER` to 2.0 or 12.0. Before each run, predict how many
weights are damaged and by how much. (One block size is in the quiz, so don't try 64.)
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Double quantization, and what a real layer allocates

Each block of 64 weights stores its absmax as a 32-bit float: 32 / 64 = 0.5 extra bits per weight, on top of the 4.
QLoRA's **double quantization** quantizes those scales too:

1. subtract their mean (the scales are all positive, so centring them uses the codes better), and store that one **offset**;
2. cut the centred scales into groups of 256 and quantize each group to 8 bits, keeping one fp32 absmax per group.

The paper's amortized cost is then $4 + \frac{8}{64} + \frac{32}{64 \cdot 256} \approx 4.127$ bits per weight instead of 4.5.

That formula assumes a very long tensor. A real layer also has a partly filled last block, the offset, and two lookup
tables: the 16 NF4 values and the 256-entry table `bitsandbytes` uses for the 8-bit scale codes (its "dynamic map"). For
TinyStories' 64 × 64 projections (4,096 weights: 64 blocks, one group of scales) these fixed costs are not small.

In this exercise you'll write a transparent version of the second quantization, two kinds of accounting, and an audit
that checks a real `bitsandbytes.nn.Linear4bit` really is what it claims to be. Our toy second quantization uses evenly
spaced signed int8 codes ($\text{round}(127 \cdot x / \text{absmax})$), so you can follow every bit; `bitsandbytes` uses
its non-uniform dynamic map instead, which the audit checks.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - double quantization, storage accounting and a fail-closed audit

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 25-30 minutes on this exercise.
> ```

Implement:

- `expected_dynamic_codebook()`: the 256-value signed dynamic map
  (`bitsandbytes.functional.create_dynamic_map(signed=True)`), so the audit has something independent to compare
  against;
- `double_quantize_scales(scales, block_size)` and `dequantize_scales(quantized)`: the toy version described above;
- `nf4_storage_accounting(numel, block_size, double_quant_block_size)`: the paper's amortized bits per weight (single
  and double), and a tail-aware byte count: `ceil(numel / 2)` packed bytes, plus 4 bytes per block (single) or 1 byte
  per block + 4 bytes per group + a 4-byte offset (double);
- `linear4bit_storage_accounting(layer)`: the bytes a materialized `Linear4bit` actually holds: the packed weight, the
  bias, and every tensor in its `quant_state` (use `utils.quant_state_tensors` and `utils.unique_storage_bytes`);
- `audit_linear4bit(layer, expected_compute_dtype, expected_storage_dtype)`: raise `RuntimeError` unless the layer is a
  materialized, nested NF4 layer whose codebooks equal yours exactly, whose state tensors and dequantized weight are all
  finite, and whose packed weight holds exactly two values per byte.

The `quant_state` of a nested layer has fields `absmax` (the 8-bit scale codes), `code` (the NF4 table), `offset`,
`blocksize` and `state2` (a second state, with its own `absmax`, `code` and `blocksize`, describing how the scales were
quantized).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def _require_finite(value: Any, *, name: str) -> t.Tensor:
    if not isinstance(value, t.Tensor):
        raise RuntimeError(f"{name} must be a materialized tensor")
    if not bool(t.isfinite(value.detach().float()).all()):
        raise RuntimeError(f"{name} contains non-finite values")
    return value


def expected_dynamic_codebook(*, device: t.device | str = "cpu", dtype: t.dtype = t.float32) -> t.Tensor:
    """The 256-value signed dynamic map bitsandbytes uses for 8-bit scale codes."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return bnb_functional.create_dynamic_map(signed=True).to(device=device, dtype=dtype)
    # END SOLUTION


def double_quantize_scales(scales: t.Tensor, *, block_size: int = DOUBLE_QUANT_BLOCK_SIZE) -> DoubleQuantizedScales:
    """Toy second quantization: subtract the mean, then quantize each group of scales to signed int8."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if scales.numel() == 0 or (scales < 0).any():
        raise ValueError("scales must be a non-empty non-negative tensor")
    flat = scales.detach().float().flatten()
    offset = flat.mean()
    centred = flat - offset
    blocks = F.pad(centred, (0, math.ceil(flat.numel() / block_size) * block_size - flat.numel())).view(-1, block_size)
    second_absmax = blocks.abs().amax(dim=1)
    codes = t.round(127 * blocks / second_absmax.clamp_min(t.finfo(t.float32).tiny)[:, None]).clamp(-127, 127)
    return DoubleQuantizedScales(codes.to(t.int8), offset, second_absmax, flat.numel(), block_size)
    # END SOLUTION


def dequantize_scales(quantized: DoubleQuantizedScales) -> t.Tensor:
    """Invert `double_quantize_scales`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    centred = quantized.codes.float() * quantized.second_absmax[:, None] / 127
    return centred.flatten()[: quantized.numel] + quantized.offset
    # END SOLUTION


def nf4_storage_accounting(
    *, numel: int, block_size: int = NF4_BLOCK_SIZE, double_quant_block_size: int = DOUBLE_QUANT_BLOCK_SIZE
) -> dict[str, float | int]:
    """The paper's amortized bits per weight, and a tail-aware byte layout (neither counts the lookup tables)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if numel <= 0 or block_size <= 0 or double_quant_block_size <= 0:
        raise ValueError("numel and block sizes must be positive")
    packed = math.ceil(numel / 2)
    blocks = math.ceil(numel / block_size)
    groups = math.ceil(blocks / double_quant_block_size)
    single_bytes = packed + 4 * blocks
    double_bytes = packed + blocks + 4 * groups + 4
    return {
        "numel": numel,
        "blocks": blocks,
        "groups": groups,
        "paper_single_bits_per_weight": 4 + 32 / block_size,
        "paper_double_bits_per_weight": 4 + 8 / block_size + 32 / (block_size * double_quant_block_size),
        "packed_bytes": packed,
        "single_bytes": single_bytes,
        "double_bytes": double_bytes,
        "single_bits_per_weight": 8 * single_bytes / numel,
        "double_bits_per_weight": 8 * double_bytes / numel,
    }
    # END SOLUTION


def linear4bit_storage_accounting(layer: nn.Module) -> dict[str, Any]:
    """Bytes a materialized bitsandbytes Linear4bit holds, including both codebooks and the nested state."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not isinstance(layer, bnb.nn.Linear4bit) or not isinstance(layer.weight, bnb.nn.Params4bit):
        raise TypeError("layer must be an actual bitsandbytes Linear4bit with a Params4bit weight")
    state = getattr(layer.weight, "quant_state", None)
    if state is None or not bool(getattr(layer.weight, "bnb_quantized", False)):
        raise RuntimeError("Linear4bit weight is declared but unmaterialized")
    state_tensors = utils.quant_state_tensors(state)
    numel = math.prod(int(dim) for dim in state.shape)
    formula = nf4_storage_accounting(
        numel=numel,
        block_size=int(state.blocksize),
        double_quant_block_size=int(state.state2.blocksize) if state.state2 is not None else DOUBLE_QUANT_BLOCK_SIZE,
    )
    tensors = [layer.weight] + ([] if layer.bias is None else [layer.bias]) + [value for _, value in state_tensors]
    return {
        "original_numel": numel,
        "packed_weight_dtype": str(layer.weight.dtype),
        "packed_weight_bytes": layer.weight.untyped_storage().nbytes(),
        "bias_bytes": 0 if layer.bias is None else layer.bias.untyped_storage().nbytes(),
        "quant_state_tensors": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype), "bytes": value.untyped_storage().nbytes()}
            for name, value in state_tensors
        },
        "quant_state_bytes": utils.unique_storage_bytes(value for _, value in state_tensors),
        "actual_bytes": utils.unique_storage_bytes(tensors),
        "formula_double_bytes": formula["double_bytes"],
        "paper_double_bits_per_weight": formula["paper_double_bits_per_weight"],
    }
    # END SOLUTION


def audit_linear4bit(
    layer: nn.Module, *, expected_compute_dtype: t.dtype, expected_storage_dtype: t.dtype = t.uint8
) -> dict[str, Any]:
    """Raise RuntimeError unless `layer` is a materialized nested-NF4 Linear4bit with exact, finite state."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not isinstance(layer, bnb.nn.Linear4bit) or not isinstance(getattr(layer, "weight", None), bnb.nn.Params4bit):
        raise TypeError("expected an actual bitsandbytes Linear4bit with a Params4bit weight")
    weight, state = layer.weight, getattr(layer.weight, "quant_state", None)
    if state is None or not bool(getattr(weight, "bnb_quantized", False)):
        raise RuntimeError("Linear4bit is unmaterialized: packed weight and QuantState are required")
    if getattr(weight, "quant_type", None) != "nf4" or getattr(state, "quant_type", None) != "nf4":
        raise RuntimeError("materialized layer is not NF4")
    if weight.dtype != expected_storage_dtype:
        raise RuntimeError(f"expected packed storage dtype {expected_storage_dtype}, got {weight.dtype}")
    if layer.compute_dtype != expected_compute_dtype:
        raise RuntimeError(f"expected compute dtype {expected_compute_dtype}, got {layer.compute_dtype}")
    if not bool(getattr(state, "nested", False)) or state.state2 is None:
        raise RuntimeError("nested QuantState is required (compress_statistics=True)")
    for name, value in [("packed weight", weight), *utils.quant_state_tensors(state)]:
        _require_finite(value, name=name)
    if layer.bias is not None:
        _require_finite(layer.bias, name="bias")
    if state.absmax.dtype != t.uint8:
        raise RuntimeError("nested first-level absmax must be stored as uint8 codes")
    if int(state.blocksize) != NF4_BLOCK_SIZE or int(state.state2.blocksize) != DOUBLE_QUANT_BLOCK_SIZE:
        raise RuntimeError(f"expected block sizes {NF4_BLOCK_SIZE} and {DOUBLE_QUANT_BLOCK_SIZE}")
    expected_nf4 = nf4_codebook(device=state.code.device, dtype=state.code.dtype)
    if state.code.shape != expected_nf4.shape or not t.equal(state.code, expected_nf4):
        raise RuntimeError("NF4 QuantState codebook values do not match canonical NF4")
    expected_dynamic = expected_dynamic_codebook(device=state.state2.code.device, dtype=state.state2.code.dtype)
    if state.state2.code.shape != expected_dynamic.shape or not t.equal(state.state2.code, expected_dynamic):
        raise RuntimeError("nested QuantState codebook values do not match the signed dynamic map")
    dequantized = _require_finite(bnb_functional.dequantize_4bit(weight.data, state), name="dequantized weight")
    storage = linear4bit_storage_accounting(layer)
    if storage["packed_weight_bytes"] != math.ceil(storage["original_numel"] / 2):
        raise RuntimeError("packed Params4bit storage does not hold exactly two values per byte")
    return {
        "quant_type": "nf4",
        "nested": True,
        "nf4_codebook_exact": True,
        "dynamic_codebook_exact": True,
        "dequantized_shape": list(dequantized.shape),
        "storage": storage,
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_expected_dynamic_codebook(expected_dynamic_codebook)
    tests.test_double_quantization(double_quantize_scales, dequantize_scales)
    tests.test_nf4_storage_accounting(nf4_storage_accounting)
    tests.test_linear4bit_storage(linear4bit_storage_accounting)
    tests.test_audit_linear4bit(audit_linear4bit)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - the accounting formulas</summary>

With `blocks = ceil(numel / block_size)` and `groups = ceil(blocks / double_quant_block_size)`:

- single quantization: `ceil(numel / 2) + 4 * blocks` bytes;
- double quantization: `ceil(numel / 2) + 1 * blocks + 4 * groups + 4` bytes (one uint8 code per block, one fp32 absmax per group, one fp32 offset).

The paper's numbers are the same without the ceilings and the offset, divided by `numel`, times 8.
</details>

<details>
<summary>Hint - what the audit should check, in order</summary>

Type (`bnb.nn.Linear4bit` with a `bnb.nn.Params4bit` weight), materialized (`weight.bnb_quantized` and a `quant_state`),
NF4 on both the weight and the state, storage and compute dtypes, `state.nested` with a `state2`, every tensor finite
(use `utils.quant_state_tensors(state)`), block sizes 64 and 256, `t.equal` on both codebooks, a finite
`bnb_functional.dequantize_4bit(weight.data, state)`, and `packed bytes == ceil(numel / 2)`. Comparing the codebooks'
*lengths* is not enough: a table with one value nudged has the right length.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now look at a real layer. The cell below quantizes a 64 × 64 `nn.Linear` (the shape of TinyStories' attention
projections) through `bitsandbytes`, prints what it allocated, and then nudges one codebook value to check that your
audit refuses it.

**Make a prediction first:** order these three for this layer: the paper's 4.127 bits per weight, your tail-aware
double-quantization layout, and the bytes actually allocated (including both lookup tables). Roughly how many bits per
weight does the real layer spend?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_nf4_linear(in_features: int = 64, out_features: int = 64, *, bias: bool = False, seed: int = 0) -> bnb.nn.Linear4bit:
    """Quantize a random nn.Linear into a materialized nested-NF4 Linear4bit on the CPU."""
    t.manual_seed(seed)
    dense = nn.Linear(in_features, out_features, bias=bias)
    layer = bnb.nn.Linear4bit(
        in_features, out_features, bias=bias, compute_dtype=t.float32, compress_statistics=True, quant_type="nf4"
    )
    layer.load_state_dict(dense.state_dict())
    return layer.to("cpu")


if MAIN:
    real = make_nf4_linear()
    storage = linear4bit_storage_accounting(real)
    formula = nf4_storage_accounting(numel=storage["original_numel"])
    print(pd.DataFrame(storage["quant_state_tensors"]).T.to_string())
    print()
    print(f"paper, amortized:          {formula['paper_double_bits_per_weight']:.3f} bits per weight")
    print(f"tail-aware layout:         {formula['double_bits_per_weight']:.3f} bits per weight ({formula['double_bytes']} bytes)")
    print(f"actually allocated:        {8 * storage['actual_bytes'] / storage['original_numel']:.3f} bits per weight ({storage['actual_bytes']} bytes)")
    print(f"dense bf16, for reference: 16.000 bits per weight ({2 * storage['original_numel']} bytes)")
    print()
    corrupt = make_nf4_linear()
    corrupt.weight.quant_state.code[3] += 0.125
    try:
        audit_linear4bit(corrupt, expected_compute_dtype=t.float32)
    except RuntimeError as error:
        print("Corrupt codebook rejected:", error)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                           shape          dtype bytes
quant_state.absmax          [64]    torch.uint8    64
quant_state.code            [16]  torch.float32    64
quant_state.offset            []  torch.float32     4
quant_state.state2.absmax    [1]  torch.float32     4
quant_state.state2.code    [256]  torch.float32  1024

paper, amortized:          4.127 bits per weight
tail-aware layout:         4.141 bits per weight (2120 bytes)
actually allocated:        6.266 bits per weight (3208 bytes)
dense bf16, for reference: 16.000 bits per weight (8192 bytes)

Corrupt codebook rejected: NF4 QuantState codebook values do not match canonical NF4</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

For a 4,096-weight layer the two lookup tables (16 fp32 values and 256 fp32 values, together 1,088 bytes) cost 17 times
as much as all 64 block scales (64 bytes), and raise the cost from the paper's 4.127 to 6.266 bits per weight. On a 7B
model those tables are shared costs spread over billions of weights, and the paper's 4.127
is accurate; on TinyStories they are not. Keep the formula and the measurement separate: the formula tells you what a
format costs in the limit, the measurement what *this* layer costs.
</details>

## Summary of 1️⃣

NF4 is a 16-entry lookup table scaled per block. Blocks localize the damage an outlier does, at the cost of one scale
per block; double quantization makes those scales cheap. What a real layer allocates also includes a partial last block,
an offset and two lookup tables, which only become negligible on large tensors.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Adapters on a 4-bit base
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A frozen 4-bit base plus a trainable low-rank path

A QLoRA layer computes

$$
y = \text{dequant}(W_{\text{NF4}})\, x + \frac{\alpha}{r} B A x,
$$

with the NF4 weight frozen and only $A \in \mathbb{R}^{r \times \text{in}}$ and $B \in \mathbb{R}^{\text{out} \times r}$
trained, in fp32. The gradient with respect to $x$ (needed by every layer *before* this one) passes through the
dequantized weight; nothing ever needs the gradient of the 4-bit weight itself.

It helps to see this first in a toy version where you can follow every number. Rounding has zero gradient almost
everywhere, so if we *did* want a gradient through a quantizer we'd use the **straight-through estimator** (STE): use
the quantized value in the forward pass, and pretend the quantizer was the identity in the backward pass:

```python
quantized_or_identity = values + (quantized(values) - values).detach()
```

The forward value is `quantized(values)`; the backward pass sees only `values`, so the gradient is 1. QLoRA doesn't
train the base, so it doesn't need the STE for the base's own gradient; but the toy makes the point that a quantized
forward pass and a well-defined gradient can coexist.

Then you'll wrap a real `bitsandbytes` layer. `QLoRALinear` must refuse anything that isn't a materialized nested-NF4
`Linear4bit` (use your audit), start out as an exact copy of its base (B starts at zero), and keep the base frozen.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the STE, a toy QLoRA forward, and the real wrapper

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Implement:

- `ste_nf4(values, block_size)`: the NF4-quantized forward with an identity backward;
- `toy_qlora_forward(inputs, base_weight, lora_a, lora_b, alpha, block_size)`: $x\, \text{ste\_nf4}(W)^\top +
  \frac{\alpha}{r}\, x A^\top B^\top$, with $r$ the number of rows of $A$;
- `QLoRALinear(base, rank, alpha)`: fp32 factors `lora_a` (Kaiming-uniform init with `a=math.sqrt(5)`, as in
  `nn.Linear`) and `lora_b` (zeros) on the base's device, a `delta_weight()` returning $\frac{\alpha}{r} B A$, and a
  forward that adds the adapter (computed in fp32, cast to the base's output dtype) to the base's output;
- `dequantize_bnb_weight(layer)`: the dense weight a `Linear4bit` represents (`bnb_functional.dequantize_4bit`);
- `freeze_except_adapters(model)`: freeze every parameter, then unfreeze `lora_a` and `lora_b` of every module that has
  them; return the number of trainable values;
- `inject_qlora(model, target_modules, rank, alpha)`: replace each named layer by a `QLoRALinear` around it
  (`utils.get_parent_and_leaf` finds the parent module), then freeze everything else.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ste_nf4(values: t.Tensor, *, block_size: int = NF4_BLOCK_SIZE) -> t.Tensor:
    """NF4 values in the forward pass, identity gradient in the backward pass."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    reconstructed = dequantize_nf4(quantize_nf4(values, block_size=block_size), dtype=values.dtype)
    return values + (reconstructed - values).detach()
    # END SOLUTION


def toy_qlora_forward(
    inputs: t.Tensor,
    base_weight: t.Tensor,
    lora_a: t.Tensor,
    lora_b: t.Tensor,
    *,
    alpha: float,
    block_size: int = NF4_BLOCK_SIZE,
) -> t.Tensor:
    """Quantized base plus low-rank adapter: x ste_nf4(W)^T + (alpha / r) x A^T B^T."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if lora_a.ndim != 2 or lora_b.ndim != 2 or lora_b.shape[1] != lora_a.shape[0]:
        raise ValueError("LoRA factors must have shapes (rank, in) and (out, rank)")
    if base_weight.shape != (lora_b.shape[0], lora_a.shape[1]):
        raise ValueError("base weight and LoRA update must have identical shapes")
    base = F.linear(inputs, ste_nf4(base_weight, block_size=block_size))
    return base + (float(alpha) / lora_a.shape[0]) * F.linear(F.linear(inputs, lora_a), lora_b)
    # END SOLUTION


class QLoRALinear(nn.Module):
    """A trainable fp32 LoRA adapter around a frozen, real bitsandbytes NF4 Linear4bit."""

    def __init__(self, base: nn.Module, *, rank: int, alpha: float) -> None:
        super().__init__()
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        if not isinstance(base, bnb.nn.Linear4bit):
            raise TypeError("QLoRALinear requires an actual bitsandbytes Linear4bit base")
        if getattr(base.weight, "quant_type", None) != "nf4":
            raise TypeError("QLoRALinear requires NF4, not another 4-bit code")
        try:
            audit_linear4bit(base, expected_compute_dtype=base.compute_dtype, expected_storage_dtype=base.weight.dtype)
        except RuntimeError as error:
            raise TypeError(f"QLoRALinear requires a materialized nested-NF4 base: {error}") from error
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.base = base
        self.rank = int(rank)
        self.scaling = float(alpha) / self.rank
        device = base.weight.device
        self.lora_a = nn.Parameter(t.empty(rank, base.in_features, dtype=t.float32, device=device))
        self.lora_b = nn.Parameter(t.zeros(base.out_features, rank, dtype=t.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.base.requires_grad_(False)
        # END SOLUTION

    def delta_weight(self) -> t.Tensor:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        return self.scaling * (self.lora_b @ self.lora_a)
        # END SOLUTION

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        base_output = self.base(inputs)
        adapter = F.linear(F.linear(inputs.float(), self.lora_a), self.lora_b)
        return base_output + self.scaling * adapter.to(base_output.dtype)
        # END SOLUTION


def dequantize_bnb_weight(layer: nn.Module) -> t.Tensor:
    """The dense weight a bitsandbytes Linear4bit represents."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not isinstance(layer, bnb.nn.Linear4bit) or getattr(layer.weight, "quant_state", None) is None:
        raise TypeError("layer must be an initialized bitsandbytes Linear4bit")
    return bnb_functional.dequantize_4bit(layer.weight.data, layer.weight.quant_state)
    # END SOLUTION


def freeze_except_adapters(model: nn.Module) -> int:
    """Freeze every parameter, then unfreeze the LoRA factors. Returns the number of trainable values."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    model.requires_grad_(False)
    for module in utils.adapter_modules(model):
        module.lora_a.requires_grad_(True)
        module.lora_b.requires_grad_(True)
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    # END SOLUTION


def inject_qlora(model: nn.Module, target_modules: Sequence[str], *, rank: int, alpha: float) -> dict[str, QLoRALinear]:
    """Wrap each named Linear4bit in a QLoRALinear and freeze everything but the adapters."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    inserted = {}
    for name in target_modules:
        parent, leaf = utils.get_parent_and_leaf(model, name)
        inserted[name] = QLoRALinear(getattr(parent, leaf), rank=rank, alpha=alpha)
        setattr(parent, leaf, inserted[name])
    freeze_except_adapters(model)
    return inserted
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ste_nf4(ste_nf4)
    tests.test_toy_qlora_forward(toy_qlora_forward)
    tests.test_qlora_linear(QLoRALinear)
    tests.test_dequantize_bnb_weight(dequantize_bnb_weight)
    tests.test_inject_qlora(inject_qlora, QLoRALinear)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - the wrapper's forward and dtypes</summary>

The base's output is in its compute dtype (bf16 in the real model, fp32 in the CPU tests). Compute the adapter path in
fp32 from `inputs.float()`, then cast it with `.to(base_output.dtype)` just before the addition. Because `lora_b` starts
at zero, the wrapper's output is then *exactly* the base's output, which the test checks with `t.equal`.
</details>

<details>
<summary>Hint - the test says the base received a gradient</summary>

`self.base.requires_grad_(False)` (or a loop over `self.base.parameters()`) in `__init__`, and in
`freeze_except_adapters` freeze *everything* first, then unfreeze only `lora_a` and `lora_b`.
`utils.adapter_modules(model)` lists the modules that have both.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A task with no shortcut but the marker

The rule is: marker `dax` → ` red`, marker `wug` → ` blue`. The prompts also contain a name and come from a template,
and a model will happily learn "Alice means red" or "this template means blue" if the data lets it. So we build the data
as a **complete cross**: every subject appears with every template and *both* labels, each combination exactly once.
Then the subject and the template carry no information about the label, and only the marker does.

| split | subjects | templates | examples |
|---|---|---|---|
| train | 10 (Alice … Jules) | 3 training templates | 10 × 3 × 2 = 60 |
| template transfer | the same 10 | 2 new templates | 10 × 2 × 2 = 40 |
| unseen subjects | 10 new (Kira … Tariq) | 2 more new templates | 10 × 2 × 2 = 40 |

And three controls, each ruling out one shortcut:

- **marker swapped**: the same prompt with `dax` and `wug` exchanged, and the target flipped. A model that reads the marker flips its answer.
- **marker removed**: the marker replaced by `[marker removed]`, target unchanged. Now the prompt appears with both labels, so nothing can do better than 0.5.
- **name only**: a baseline that predicts each subject's majority training label. On a complete cross that is exactly 0.5.

A fourth control comes from training: **random labels** shuffles the training labels, keeping every prompt.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build the crossed task and its controls

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

The templates are given. Implement:

- `crossed_examples(subjects, templates)`: one `PromptExample` per (subject, template, label), with `MARKERS[label]` filled in;
- `make_codebook_examples()` and `make_unseen_subject_examples()`: the three splits above;
- `make_marker_control_examples(examples)`: `{"marker_swap": [...], "marker_removed": [...]}`, paired one to one with `examples`;
- `counterbalance_audit(examples)`: whether the examples form a complete cross, and the per-subject and per-template label counts;
- `name_only_baseline(train, evaluation)`: the accuracy of predicting each subject's majority training label (unseen
  subjects get the global majority; break ties towards label 0);
- `randomize_training_labels(examples, seed)`: the same prompts with a permutation of their labels (and not the identity).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

TRAIN_SUBJECTS = ("Alice", "Ben", "Cora", "Drew", "Eli", "Faye", "Gina", "Hugo", "Iris", "Jules")
UNSEEN_SUBJECTS = ("Kira", "Luca", "Mona", "Niko", "Opal", "Pia", "Quinn", "Ravi", "Suki", "Tariq")
TRAIN_TEMPLATES = (
    ("train_a", "In the tiny codebook, {subject} has marker {marker}. The color is"),
    ("train_b", "Remember the secret rule. {subject} is in group {marker}. Write"),
    ("train_c", "The storyteller sees {subject}'s {marker} badge and answers"),
)
TRANSFER_TEMPLATES = (
    ("heldout_a", "Using the same codebook, decode {subject}'s marker {marker} as"),
    ("heldout_b", "Complete this entry: {subject}, badge {marker}, color"),
)
UNSEEN_TEMPLATES = (
    ("ood_subject_a", "For a new person, translate {subject}'s {marker} marker into color"),
    ("ood_subject_b", "New codebook entry: {subject} wears {marker}; answer"),
)


def crossed_examples(subjects: Sequence[str], templates: Sequence[tuple[str, str]]) -> list[PromptExample]:
    """Every (subject, template, label) combination exactly once."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return [
        PromptExample(template.format(subject=subject, marker=MARKERS[label]), label, subject, template_id, MARKERS[label])
        for subject in subjects
        for template_id, template in templates
        for label in range(len(LABEL_TEXT))
    ]
    # END SOLUTION


def make_codebook_examples() -> tuple[list[PromptExample], list[PromptExample]]:
    """The training split and the template-transfer split (same subjects, new templates)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return crossed_examples(TRAIN_SUBJECTS, TRAIN_TEMPLATES), crossed_examples(TRAIN_SUBJECTS, TRANSFER_TEMPLATES)
    # END SOLUTION


def make_unseen_subject_examples() -> list[PromptExample]:
    """New subjects and new templates."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return crossed_examples(UNSEEN_SUBJECTS, UNSEEN_TEMPLATES)
    # END SOLUTION


def make_marker_control_examples(examples: Sequence[PromptExample]) -> dict[str, list[PromptExample]]:
    """Paired counterfactuals: the marker swapped (target flipped) and the marker removed (target kept)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    swapped, removed = [], []
    for example in examples:
        if example.marker not in MARKERS or example.label not in (0, 1):
            raise ValueError("marker controls require canonical binary marker examples")
        other = 1 - example.label
        swapped.append(PromptExample(
            example.prompt.replace(example.marker, MARKERS[other], 1), other, example.subject, example.template_id,
            MARKERS[other], "marker_swap",
        ))
        removed.append(PromptExample(
            example.prompt.replace(example.marker, "[marker removed]", 1), example.label, example.subject,
            example.template_id, None, "marker_removed",
        ))
    return {"marker_swap": swapped, "marker_removed": removed}
    # END SOLUTION


def counterbalance_audit(examples: Sequence[PromptExample]) -> dict[str, Any]:
    """Is this a complete subject x template x label cross? And the label counts per subject and per template."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not examples:
        raise ValueError("counterbalance audit requires examples")
    subjects = sorted({example.subject for example in examples})
    templates = sorted({example.template_id for example in examples})
    expected = {(s, tid, label) for s in subjects for tid in templates for label in range(len(LABEL_TEXT))}
    observed = [(example.subject, example.template_id, example.label) for example in examples]
    subject_counts = {s: [sum(e.subject == s and e.label == y for e in examples) for y in (0, 1)] for s in subjects}
    template_counts = {tid: [sum(e.template_id == tid and e.label == y for e in examples) for y in (0, 1)] for tid in templates}
    return {
        "examples": len(examples),
        "complete_cross": set(observed) == expected and len(observed) == len(expected),
        "subject_label_counts": subject_counts,
        "template_label_counts": template_counts,
        "subjects_balanced": all(a == b for a, b in subject_counts.values()),
        "templates_balanced": all(a == b for a, b in template_counts.values()),
    }
    # END SOLUTION


def name_only_baseline(train: Sequence[PromptExample], evaluation: Sequence[PromptExample]) -> dict[str, Any]:
    """Predict each subject's majority training label (unseen subjects: the global majority; ties go to 0)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not train or not evaluation:
        raise ValueError("name-only baseline requires non-empty train and evaluation sets")
    global_counts = [sum(e.label == y for e in train) for y in (0, 1)]
    per_subject = {s: [sum(e.subject == s and e.label == y for e in train) for y in (0, 1)] for s in {e.subject for e in train}}
    predictions = [int(per_subject.get(e.subject, global_counts)[1] > per_subject.get(e.subject, global_counts)[0]) for e in evaluation]
    return {
        "accuracy": statistics.fmean(float(p == e.label) for p, e in zip(predictions, evaluation, strict=True)),
        "predictions": predictions,
    }
    # END SOLUTION


def randomize_training_labels(examples: Sequence[PromptExample], *, seed: int) -> list[PromptExample]:
    """The same prompts with their labels permuted (never the identity permutation)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    labels = t.tensor([example.label for example in examples])
    shuffled = labels[t.randperm(len(labels), generator=t.Generator().manual_seed(seed))]
    if t.equal(labels, shuffled):
        shuffled = shuffled.roll(1)
    return [
        PromptExample(e.prompt, int(y), e.subject, e.template_id, e.marker, "random_label")
        for e, y in zip(examples, shuffled.tolist(), strict=True)
    ]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_codebook_data(
        make_codebook_examples, make_unseen_subject_examples, make_marker_control_examples, counterbalance_audit
    )
    tests.test_name_only_baseline(make_codebook_examples, make_unseen_subject_examples, name_only_baseline)
    tests.test_randomize_training_labels(make_codebook_examples, randomize_training_labels)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - building the counterfactuals</summary>

`example.prompt.replace(example.marker, MARKERS[1 - example.label], 1)` swaps the marker (replace only the first
occurrence). Keep the subject and template id, so each control example can be paired with its source by position.
</details>

**Try it.** The cell below prints one template-transfer prompt with its two counterfactuals. Before you run it, say what
each target should be, and whether the marker-removed prompt alone could tell the two targets apart. Change
`INSPECT_INDEX` to look at others.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    train_examples, transfer_examples = make_codebook_examples()
    unseen_examples = make_unseen_subject_examples()
    marker_controls = make_marker_control_examples(transfer_examples)
    INSPECT_INDEX = 0
    for condition, example in (
        ("canonical", transfer_examples[INSPECT_INDEX]),
        ("marker swapped", marker_controls["marker_swap"][INSPECT_INDEX]),
        ("marker removed", marker_controls["marker_removed"][INSPECT_INDEX]),
    ):
        print(f"{condition:15s} {example.prompt!r:75s} -> {LABEL_TEXT[example.label]!r}")
    print()
    print(f"sizes: train {len(train_examples)}, template transfer {len(transfer_examples)}, unseen subjects {len(unseen_examples)}")
    print(f"name-only accuracy: template transfer {name_only_baseline(train_examples, transfer_examples)['accuracy']:.3f}, "
          f"unseen subjects {name_only_baseline(train_examples, unseen_examples)['accuracy']:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">canonical       "Using the same codebook, decode Alice's marker dax as"                     -> ' red'
marker swapped  "Using the same codebook, decode Alice's marker wug as"                     -> ' blue'
marker removed  "Using the same codebook, decode Alice's marker [marker removed] as"        -> ' red'

sizes: train 60, template transfer 40, unseen subjects 40
name-only accuracy: template transfer 0.500, unseen subjects 0.500</pre>

</details>

The marker-removed prompt for index 0 is identical to the one for index 1 (the same subject and template with the other
label), so whatever the model answers, it gets exactly one of the pair right.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One training loop for every method

All three methods (and both trained controls) go through the same loop, so the only thing that differs between them is
which parameters are trainable and at what precision the base is stored. Each step:

1. samples a batch of `batch_size` training examples, with replacement, from a `t.Generator` seeded with `seed`;
2. computes the **task loss**: cross-entropy over just two logits, ` red` and ` blue`, at the last position. This is a
   *two-label conditional* NLL: it says nothing about how much probability goes to the other 50,255 tokens;
3. computes the **replay loss**: full-vocabulary next-token cross-entropy on four fixed TinyStories prompts
   (`utils.REPLAY_PAIRS`), so no method can wreck the language model to learn the rule;
4. takes one AdamW step on `task + replay_weight * replay`, after clipping the gradient norm of the trainable parameters to 1.

It returns a `TrainTrace` with the losses and the bytes of trainable parameters and optimizer state.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the shared training loop

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Use `utils.tokenize_prompts(tokenizer, prompts, device=...)`, `utils.two_label_logits(model, batch, label_ids)`,
`utils.label_token_ids`, `utils.replay_batch` and `utils.last_logits`. Build `t.optim.AdamW` over only the parameters
with `requires_grad` (and `weight_decay=0.0`), and measure the optimizer's state with `utils.optimizer_state_bytes` and
`utils.optimizer_state_dtypes` after training.

The test runs two steps on a tiny model and compares the result with two Adam steps worked out by hand.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_on_codebook(
    model: nn.Module,
    tokenizer: Any,
    examples: Sequence[PromptExample],
    *,
    steps: int,
    learning_rate: float,
    batch_size: int,
    seed: int,
    replay_weight: float = 0.1,
) -> TrainTrace:
    """AdamW on the two-label task loss plus a weighted full-vocabulary replay loss."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if steps <= 0 or batch_size <= 0:
        raise ValueError("steps and batch_size must be positive")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("model has no trainable parameters")
    optimizer = t.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0)
    device = next(model.parameters()).device
    label_ids = utils.label_token_ids(tokenizer, device=device)
    replay, replay_targets = utils.replay_batch(tokenizer, device=device)
    generator = t.Generator().manual_seed(seed)
    losses = []
    model.train()
    for _ in range(steps):
        selected = [examples[i] for i in t.randint(len(examples), (batch_size,), generator=generator).tolist()]
        batch = utils.tokenize_prompts(tokenizer, [example.prompt for example in selected], device=device)
        targets = t.tensor([example.label for example in selected], dtype=t.long, device=device)
        task_loss = F.cross_entropy(utils.two_label_logits(model, batch, label_ids).float(), targets)
        replay_loss = F.cross_entropy(utils.last_logits(model, replay).float(), replay_targets)
        loss = task_loss + replay_weight * replay_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return TrainTrace(
        losses=losses,
        steps=steps,
        examples_seen=steps * batch_size,
        learning_rate=float(learning_rate),
        trainable_parameter_count=sum(p.numel() for p in trainable),
        trainable_parameter_bytes=sum(p.numel() * p.element_size() for p in trainable),
        optimizer_state_bytes=utils.optimizer_state_bytes(optimizer),
        optimizer_state_dtypes=utils.optimizer_state_dtypes(optimizer),
    )
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_train_on_codebook(train_on_codebook)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - the test's numbers are slightly off</summary>

Check the order: zero the gradients, backward, clip the *trainable* parameters' gradient norm to 1, then step. Both
losses are computed in fp32 (`.float()` on the logits). The replay loss uses all logits at the last position, not just
the two label logits. And the batch must be drawn with `t.randint(len(examples), (batch_size,), generator=generator)`,
from a CPU generator seeded once before the loop.
</details>

## Summary of 2️⃣

A QLoRA layer is a frozen 4-bit base plus an fp32 low-rank path, and only the low-rank path gets gradients. The task is
a complete cross, so the subject and template carry no label information, and three counterfactual controls plus random
labels each rule out a shortcut.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ The measured comparison
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Loading the model in 4 bits, strictly

`transformers` loads a model in 4 bits when you pass a `BitsAndBytesConfig`. A configuration flag is a request, though,
not a guarantee: a layer the loader skips stays dense, and nothing complains. So our loader audits every projection it
intended to quantize, with the audit you wrote, before returning the model.

TinyStories-1M is a GPT-Neo with 8 blocks and a 64-dimensional residual stream. Each block has four 64 × 64 attention
projections and a 64 → 256 → 64 MLP: 48 linear layers, all of which we quantize. The token embedding (50,257 × 64, tied
to the unembedding) is not a linear layer, so it stays bf16.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a strict 4-bit loader

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement:

- `intended_nf4_module_names(model)`: `transformer.h.{i}.{suffix}` for every block `i` and every suffix in `INTENDED_QUANTIZED_SUFFIXES`;
- `audit_nf4_model(model, intended_modules, ...)`: raise unless every intended module is a `Linear4bit`, audit each one
  with `audit_linear4bit`, and report the counts (including any `Linear4bit` you didn't intend);
- `load_nf4_model(device)`: load `MODEL_ID` at `MODEL_REVISION` with `BitsAndBytesConfig(load_in_4bit=True,
  bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=t.bfloat16,
  bnb_4bit_quant_storage=t.uint8)`, `device_map={"": device.index or 0}` and `dtype=t.bfloat16`, then audit it. Raise
  `RuntimeError` on a non-CUDA device.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def intended_nf4_module_names(model: nn.Module) -> tuple[str, ...]:
    """Every projection in every transformer block that should be quantized."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    blocks = getattr(getattr(model, "transformer", None), "h", None)
    if blocks is None or len(blocks) == 0:
        raise RuntimeError("the GPT-Neo transformer blocks are missing")
    names = tuple(f"transformer.h.{i}.{suffix}" for i in range(len(blocks)) for suffix in INTENDED_QUANTIZED_SUFFIXES)
    for name in names:
        model.get_submodule(name)
    return names
    # END SOLUTION


def audit_nf4_model(
    model: nn.Module,
    intended_modules: Sequence[str],
    *,
    expected_compute_dtype: t.dtype = t.bfloat16,
    expected_storage_dtype: t.dtype = t.uint8,
) -> dict[str, Any]:
    """Raise unless every intended module is a materialized nested-NF4 Linear4bit; audit each one."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    expected = tuple(intended_modules)
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("intended_modules must be a non-empty unique sequence")
    actual = {name for name, module in model.named_modules() if isinstance(module, bnb.nn.Linear4bit)}
    missing = [name for name in expected if name not in actual]
    if missing:
        raise RuntimeError(f"intended projections were not materialized as Linear4bit: {missing}")
    for name in sorted(actual):
        audit_linear4bit(
            model.get_submodule(name),
            expected_compute_dtype=expected_compute_dtype,
            expected_storage_dtype=expected_storage_dtype,
        )
    return {
        "intended_module_count": len(expected),
        "materialized_module_count": len(actual),
        "unexpected_linear4bit_modules": sorted(actual - set(expected)),
    }
    # END SOLUTION


def load_nf4_model(*, device: t.device) -> nn.Module:
    """Load the pinned TinyStories-1M with every projection in nested NF4, and audit it."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if device.type != "cuda":
        raise RuntimeError("4-bit loading needs CUDA in this lesson")
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=t.bfloat16,
        bnb_4bit_quant_storage=t.uint8,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, quantization_config=config, device_map={"": device.index or 0}, dtype=t.bfloat16
    )
    model.config.use_cache = False
    audit_nf4_model(model, intended_nf4_module_names(model))
    return model
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_audit_nf4_model(audit_nf4_model)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Where the memory goes

The number we care about is the **resident training state**: every byte that has to sit in GPU memory for the whole of training. For each model it is

- **parameters**: the bf16 weights, or for a 4-bit layer its packed `uint8` weight, plus any trainable fp32 adapter factors;
- **4-bit scales and codebooks**: every tensor in each layer's `quant_state`;
- **buffers**: tensors a module registers that aren't parameters;
- **gradients**: one per trainable parameter, after the last step;
- **optimizer state**: AdamW keeps two moments per trainable parameter (and a step counter).

Two tensors can share one piece of memory (a tied embedding and unembedding, or the same codebook reused across layers),
so count the *storages*, not the tensors: `utils.unique_storage_bytes` does that.

Activations are not in this list: they live only during a step and depend on the batch, so they show up in the *peak*
allocation instead, which we report separately.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - break the resident training state into its parts

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return a dict with the keys `"parameters"`, `"quant_state"`, `"buffers"`, `"gradients"`, `"optimizer_state"` and
`"total"`, each in bytes. The optimizer has been discarded by the time you call this, so its bytes are passed in (from
`TrainTrace.optimizer_state_bytes`). Each part counts unique storages only, and a storage counted in one part is not
counted again in a later one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def resident_training_state(model: nn.Module, *, optimizer_state_bytes: int = 0) -> dict[str, int]:
    """Bytes of parameters, 4-bit quantization state, buffers, gradients and optimizer state, each storage once."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    seen: set[tuple[str, int]] = set()

    def new_bytes(tensors) -> int:
        fresh = []
        for tensor in tensors:
            key = (str(tensor.device), tensor.untyped_storage().data_ptr())
            if key not in seen:
                seen.add(key)
                fresh.append(tensor)
        return utils.unique_storage_bytes(fresh)

    quant_tensors = [
        value
        for module in model.modules()
        if getattr(getattr(module, "weight", None), "quant_state", None) is not None
        for _, value in utils.quant_state_tensors(module.weight.quant_state)
    ]
    state = {
        "parameters": new_bytes(model.parameters()),
        "quant_state": new_bytes(quant_tensors),
        "buffers": new_bytes(model.buffers()),
        "gradients": new_bytes(p.grad for p in model.parameters() if p.grad is not None),
        "optimizer_state": int(optimizer_state_bytes),
    }
    state["total"] = sum(state.values())
    return state
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_resident_training_state(resident_training_state)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - shared storages</summary>

Keep one `seen` set of `(device, tensor.untyped_storage().data_ptr())` keys across all five parts, and for each part sum
`untyped_storage().nbytes()` over the storages not yet seen. The test ties two parameters to one storage and expects it
counted once.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Update spectra

To see *how* each method changed the model, we look at the update to each target matrix: $\Delta W = \frac{\alpha}{r} B
A$ for an adapter, and $W_{\text{after}} - W_{\text{before}}$ for full fine-tuning. Its singular values say how many
directions the update uses. A rank-8 adapter can't have more than 8 nonzero singular values, but low rank is a
*constraint*, not evidence of learning: a random adapter of the same norm is just as low-rank. That's why the same-norm
random adapter sits on the same axes.

We summarize a spectrum $\sigma_1 \ge \sigma_2 \ge \dots$ by its **effective rank**, $\exp\big(-\sum_i p_i \log
p_i\big)$ with $p_i = \sigma_i / \sum_j \sigma_j$ (1 when one direction carries everything, $n$ when $n$ directions
share it equally), its **stable rank** $\|\Delta W\|_F^2 / \sigma_1^2$, and its numerical rank (singular values above
$\max(m, n)\, \epsilon\, \sigma_1$). [0.7 Foundations
Toolkit](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb)
Part 2 builds these if you want to go deeper.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - summarize a spectrum

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return a `SpectrumMetrics`. An all-zero update has effective, stable and numerical rank 0.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def summarize_spectrum(update: t.Tensor) -> SpectrumMetrics:
    """Singular values, effective rank, stable rank, norm, numerical rank and top-singular-value share."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    values = t.linalg.svdvals(update.detach().float())
    tiny = t.finfo(t.float32).tiny
    if not bool(values.any()):
        return SpectrumMetrics(values.cpu().tolist(), 0.0, 0.0, 0.0, 0, 0.0)
    probabilities = values / values.sum()
    entropy = -(probabilities * probabilities.clamp_min(tiny).log()).sum()
    tolerance = max(update.shape) * t.finfo(t.float32).eps * values.max()
    return SpectrumMetrics(
        singular_values=values.cpu().tolist(),
        effective_rank=float(entropy.exp()),
        stable_rank=float(values.square().sum() / values.max().square()),
        update_norm=float(update.detach().float().norm()),
        numerical_rank=int((values > tolerance).sum()),
        top_singular_value_fraction=float(values[0] / values.sum()),
    )
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_summarize_spectrum(summarize_spectrum)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How much does one outlier cost a real-sized block?

Before training, one more look at block size, now with many blocks. `quantization_stress_test` quantizes 512 small
weights, clean and with one weight set to 12.0, at block sizes 8, 32, 64 and 128, and records the MSE of the 511
non-outlier weights. This is the quantity the outlier play in 1️⃣ showed for one block, averaged over a whole tensor.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the stress test

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Return `{"clean": {...}, "outlier": {...}}`, each keyed by block size as a string, holding `quantization_error(...)`
plus `"non_outlier_mse"`. Use `0.2 * t.randn(512, generator=t.Generator().manual_seed(seed))` for the clean weights.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def quantization_stress_test(*, seed: int = 0) -> dict[str, Any]:
    """Non-outlier error at several block sizes, with and without one outlier of 12.0."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    clean = 0.2 * t.randn(512, generator=t.Generator().manual_seed(seed))
    outlier = clean.clone()
    outlier[0] = 12.0
    result: dict[str, Any] = {}
    for name, values in (("clean", clean), ("outlier", outlier)):
        result[name] = {}
        for block_size in (8, 32, 64, 128):
            reconstructed = dequantize_nf4(quantize_nf4(values, block_size=block_size))
            metrics = quantization_error(values, reconstructed)
            metrics["non_outlier_mse"] = float((values[1:] - reconstructed[1:]).square().mean())
            result[name][str(block_size)] = metrics
    return result
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_quantization_stress_test(quantization_stress_test)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    stress = quantization_stress_test(seed=0)
    print(pd.DataFrame({
        name: {size: f"{stress[name][size]['non_outlier_mse']:.2e}" for size in ("8", "32", "64", "128")}
        for name in ("clean", "outlier")
    }).rename_axis("block size").to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">               clean   outlier
block size
8           2.26e-04  8.00e-04
32          2.89e-04  2.71e-03
64          3.50e-04  4.92e-03
128         4.20e-04  1.02e-02</pre>

</details>

Without the outlier, block size matters a little (the MSE less than doubles from 8 to 128: a bigger block is more
likely to contain one unusually large weight). With the outlier, the damage grows with the block, because the
outlier's block holds more neighbours: the non-outlier MSE at block size 128 is 13 times that at 8. QLoRA's 64 is a compromise between
this and the cost of storing a scale per block.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The experiment

Here is the whole comparison. Read `run_arm`: it is short, and every arm goes through it.

- **QLoRA r=8**: the 4-bit model, rank-8 adapters on layer 6's query and value projections ($\alpha = r$), learning rate 2e-2.
- **BF16 LoRA r=8**: the same, but the base is the ordinary bf16 model (`utils.DenseLoRALinear`, which is your `QLoRALinear` around an `nn.Linear`).
- **full BF16**: every parameter of the bf16 model trainable, learning rate 5e-5.
- **random labels**: QLoRA r=8 trained on shuffled labels.
- **same-norm random**: QLoRA r=8 adapters filled with random factors and scaled so the update has the same Frobenius
  norm as the trained QLoRA update of the same seed. Not trained.

Every trained arm does 32 updates of batch 12 with replay weight 0.1, for seeds 0, 1 and 2. The learning rates are the
ones the earlier version of this lesson used; they are not tuned here (15.2 shows how much that choice can matter).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

ADAPTER_LR, FULL_LR = utils.ADAPTER_LEARNING_RATE, utils.FULL_FINETUNE_LEARNING_RATE


def evaluate_arm(model: nn.Module, tokenizer: Any) -> dict[str, Any]:
    """Accuracy on both held-out splits and both marker controls, plus the paired flip rate and replay NLL."""
    transfer = utils.evaluate_behavior(model, tokenizer, transfer_examples)
    swapped = utils.evaluate_behavior(model, tokenizer, marker_controls["marker_swap"])
    return {
        "template_transfer": transfer.accuracy,
        "template_transfer_nll": transfer.two_label_conditional_nll,
        "unseen_subject": utils.evaluate_behavior(model, tokenizer, unseen_examples).accuracy,
        "marker_swap": swapped.accuracy,
        "marker_removed": utils.evaluate_behavior(model, tokenizer, marker_controls["marker_removed"]).accuracy,
        "flip_rate": statistics.fmean(float(a != b) for a, b in zip(transfer.predictions, swapped.predictions)),
        "replay_nll": utils.replay_nll(model, tokenizer),
    }


def run_arm(
    arm: str,
    *,
    seed: int,
    tokenizer: Any,
    rank: int = 8,
    steps: int = STEPS,
    target_norm: float | None = None,
) -> dict[str, Any]:
    """Build one arm, train it (unless it is the same-norm random adapter), and measure it."""
    t.manual_seed(seed)
    t.cuda.reset_peak_memory_stats()
    if arm in ("qlora", "random_labels", "same_norm_random"):
        model = load_nf4_model(device=device)
        inject_qlora(model, TARGET_MODULES, rank=rank, alpha=float(rank))
    elif arm == "bf16_lora":
        model = utils.load_dense_model(device=device)
        utils.inject_dense_lora(model, TARGET_MODULES, rank=rank, alpha=float(rank))
    elif arm == "full_bf16":
        model = utils.load_dense_model(device=device)
        model.requires_grad_(True)
    else:
        raise ValueError(f"unknown arm {arm!r}")
    before = utils.snapshot_weights(model) if arm == "full_bf16" else {}

    optimizer_bytes = 0
    if arm == "same_norm_random":
        utils.make_same_norm_random_adapter(model, target_norm=target_norm, seed=seed)
    else:
        data = randomize_training_labels(train_examples, seed=seed + 1000) if arm == "random_labels" else train_examples
        trace = train_on_codebook(
            model, tokenizer, data, steps=steps, learning_rate=FULL_LR if arm == "full_bf16" else ADAPTER_LR,
            batch_size=BATCH_SIZE, seed=seed,
        )
        optimizer_bytes = trace.optimizer_state_bytes

    model.eval()
    updates = utils.selected_updates(model, before)
    result = evaluate_arm(model, tokenizer)
    result.update(
        arm=arm,
        seed=seed,
        spectra={name: summarize_spectrum(update) for name, update in updates.items()},
        update_norm=math.sqrt(sum(float(u.square().sum()) for u in updates.values())),
        state=resident_training_state(model, optimizer_state_bytes=optimizer_bytes),
        peak_mib=t.cuda.max_memory_allocated() / 2**20,
    )
    del model
    gc.collect()
    t.cuda.empty_cache()
    return result

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first.** Before you run it, write down:

1. Resident training state in MiB for QLoRA, BF16 LoRA and full BF16. TinyStories-1M has 3.7M parameters, 3.2M of them
   in the token embedding. (And your answer to the eight-times question at the top of the page.) How much of QLoRA's
   bar do you expect the 4-bit weights to be?
2. Template-transfer accuracy for each of the five arms. Will QLoRA be worse than BF16 LoRA?
3. Marker-removed accuracy for the trained arms. Can it be above 0.5?
4. Which arm's update has the largest effective rank?

The cell takes about a minute on a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokenizer = utils.load_tokenizer()
nf4_base = load_nf4_model(device=device)
untrained_nf4 = evaluate_arm(nf4_base, tokenizer)
base_audit = audit_nf4_model(nf4_base, intended_nf4_module_names(nf4_base))
del nf4_base
gc.collect()

runs: dict[str, list[dict[str, Any]]] = {arm: [] for arm in utils.ARM_LABELS}
for seed in SEEDS:
    for arm in ("qlora", "bf16_lora", "full_bf16", "random_labels"):
        runs[arm].append(run_arm(arm, seed=seed, tokenizer=tokenizer))
    runs["same_norm_random"].append(
        run_arm("same_norm_random", seed=seed, tokenizer=tokenizer, target_norm=runs["qlora"][-1]["update_norm"])
    )

print(f"4-bit base: {base_audit['materialized_module_count']} of {base_audit['intended_module_count']} intended layers "
      f"are audited nested NF4; untrained template-transfer accuracy {untrained_nf4['template_transfer']:.3f}\n")
rows = {}
for arm, results in runs.items():
    rows[utils.ARM_LABELS[arm]] = {
        column: statistics.fmean(r[key] for r in results)
        for column, key in (("new templates", "template_transfer"), ("unseen subjects", "unseen_subject"),
                            ("marker swapped", "marker_swap"), ("marker removed", "marker_removed"),
                            ("flip rate", "flip_rate"), ("replay NLL", "replay_nll"))
    }
    rows[utils.ARM_LABELS[arm]]["resident MiB"] = results[0]["state"]["total"] / 2**20
    rows[utils.ARM_LABELS[arm]]["peak MiB"] = max(r["peak_mib"] for r in results)
print("Mean of 3 seeds (resident state: seed 0; it is identical across seeds):")
print(pd.DataFrame(rows).T.round(3).to_string())
print(f"\nname-only baseline: {name_only_baseline(train_examples, transfer_examples)['accuracy']:.3f} on new templates, "
      f"{name_only_baseline(train_examples, unseen_examples)['accuracy']:.3f} on unseen subjects")
fig = utils.plot_signature(runs, untrained_nf4)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/qlora_signature.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">4-bit base: 48 of 48 intended layers are audited nested NF4; untrained template-transfer accuracy 0.375

Mean of 3 seeds (resident state: seed 0; it is identical across seeds):
                  new templates  unseen subjects  marker swapped  marker removed  flip rate  replay NLL  resident MiB  peak MiB
QLoRA r=8                 1.000            1.000           1.000             0.5      1.000       0.024        38.670   136.857
BF16 LoRA r=8             1.000            1.000           1.000             0.5      1.000       0.056        39.176   137.279
full BF16                 1.000            1.000           1.000             0.5      1.000       0.001        60.580   144.427
random labels             0.492            0.567           0.492             0.5      0.017       0.079        38.670   136.857
same-norm random          0.608            0.500           0.608             0.5      0.217      10.659        38.646   136.850

name-only baseline: 0.500 on new templates, 0.500 on unseen subjects</pre>

</details>

<details>
<summary>Help - how should I interpret these plots?</summary>

**Memory (left).** This is the picture to look at. The 4-bit base was supposed to be the big win, and in the bars
it is a sliver: QLoRA's resident state is 38.67 MiB, BF16 LoRA's 39.18, so 4-bit weights save 0.51 MiB (1.3%). QLoRA is
1.57 times smaller than full fine-tuning, not eight, and almost all of that gap is gradients and AdamW state, which any adapter
removes, 4-bit or not. Most of every bar is a red block that has nothing to do with the weights at all, and it is the
same 32 MiB in all three. The next cell says what it is. (The peak allocation, 137 to 144 MiB, also counts activations
and temporary tensors, which exist only during a step.)

**Behaviour (middle).** All three trained methods get all 40 new-template prompts and all 40 unseen-subject prompts
right in every seed, and every one of their answers flips when the marker is swapped (flip rate 1.000): they read the
marker. The 4-bit base cost nothing on this task. The controls say what that is worth:

- **marker removed** is exactly 0.5 for every arm, as the design forces: each marker-removed prompt appears once with
  each label.
- **random labels** (0.492 and 0.567, flip rate 0.017) trained just as long and learned nothing that reads the marker.
- **same-norm random** (0.608 on new templates, flip rate 0.217) shows that a push of the same size in a random
  direction changes some answers, but not by reading the marker, and it wrecks the language model: replay NLL 10.659,
  against 0.024 for the trained QLoRA adapter. The trained update is special because of its direction, not its size.
- the **untrained 4-bit model** gets 0.375: before training it simply prefers one colour.

**Spectra (right).** Every adapter update has exactly 8 nonzero singular values (the drop after index 8 is to
numerical noise). The trained adapters' spectra fall from about 10 to about 0.1 across those 8; the same-norm random
adapter spreads its norm evenly. Full fine-tuning's update to these two matrices is about a thousand times smaller and
spread over many directions: with every parameter free, full fine-tuning barely needed to change these two.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now look inside the resident state of the QLoRA model, part by part.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

state_rows = {
    utils.ARM_LABELS[arm]: {key: runs[arm][0]["state"][key] / 2**20 for key in ("parameters", "quant_state", "buffers", "gradients", "optimizer_state", "total")}
    for arm in ("qlora", "bf16_lora", "full_bf16")
}
print("MiB, seed 0:")
print(pd.DataFrame(state_rows).T.round(3).to_string())
inspect_model = load_nf4_model(device=device)
print("\nBuffers of the 4-bit model:")
for name, buffer in list(inspect_model.named_buffers())[:2]:
    print(f"  {name}: shape {tuple(buffer.shape)}, {buffer.dtype}, {buffer.untyped_storage().nbytes() / 2**20:.0f} MiB")
print(f"  ... {len(list(inspect_model.buffers()))} buffers in total")
embedding = inspect_model.get_input_embeddings().weight
print(f"\nToken embedding: shape {tuple(embedding.shape)}, {embedding.dtype}, {embedding.untyped_storage().nbytes() / 2**20:.2f} MiB "
      f"(tied to the unembedding: {embedding.data_ptr() == inspect_model.get_output_embeddings().weight.data_ptr()})")
del inspect_model
_ = gc.collect()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">MiB, seed 0:
               parameters  quant_state  buffers  gradients  optimizer_state   total
QLoRA r=8           6.590        0.056     32.0      0.008            0.016  38.670
BF16 LoRA r=8       7.153        0.000     32.0      0.008            0.016  39.176
full BF16           7.145        0.000     32.0      7.145           14.290  60.580

Buffers of the 4-bit model:
  transformer.h.0.attn.attention.bias: shape (1, 1, 2048, 2048), torch.bool, 4 MiB
  transformer.h.1.attn.attention.bias: shape (1, 1, 2048, 2048), torch.bool, 4 MiB
  ... 8 buffers in total

Token embedding: shape (50257, 64), torch.bfloat16, 6.13 MiB (tied to the unembedding: True)</pre>

</details>

Three things decide these numbers, and only one of them is the 4-bit base.

- **The quantized layers are a small part of this model.** The 48 linear layers hold 393,216 weights: 0.75 MiB in
  bf16, 0.19 MiB in NF4. That 0.56 MiB is the whole saving (7.15 against 6.59 MiB of parameters), and the 4-bit scales
  and codebooks give 0.056 MiB of it back. Most of the 3.7M parameters are the 6.13 MiB token embedding, which QLoRA
  never quantizes.
- **Buffers are 83% of QLoRA's resident state.** GPT-Neo registers a 2048 × 2048 boolean causal mask in each of its 8
  blocks: 32 MiB of tensors that are not parameters, 4.5 times the size of all the model's bf16 weights.
- **Adapters are what make LoRA cheap.** Full fine-tuning adds 7.15 MiB of gradients and 14.29 MiB of AdamW state (two
  moments per parameter, in bf16 like the parameters). The adapters' gradients and optimizer state are 0.024 MiB
  together.

On a 7B model the picture flips: the quantized linear layers are almost all of the weights, and storing them in 4 bits
instead of 16 is what lets the model fit at all. This lesson's model is too small to show that.

## Summary of 3️⃣

On the codebook task, QLoRA learns the rule exactly as well as BF16 LoRA and full fine-tuning, and every control
behaves as designed. Its memory saving here is 1.3% against BF16 LoRA, because the 4-bit base only shrinks the linear
layers, and in TinyStories-1M those are a small part of the weights and a smaller part of the resident state, which is
dominated by 32 MiB of attention-mask buffers. Measure the parts before predicting the total.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Comparing two correct computations
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A failed check

An earlier version of this lesson checked the 4-bit kernel like this: feed three random bf16 inputs to a quantized
layer, compute the same product a second way (dequantize the weight to bf16 and call `F.linear`), and require the two
outputs to agree within an absolute tolerance of 0.01. On layer 6's query projection the largest difference was
**0.03125**, and the check failed.

Is the fused kernel wrong? If both paths multiply the same bf16 inputs by the same weights, they differ only in *how*
they add up the 64 products: in what order, and where the result is rounded to bf16. Two correct computations can round
differently. To tell a rounding difference from a bug, we need to measure differences in the right units.

## What a bf16 ULP is

A bf16 number has 8 bits of significand (7 stored, one implicit): between $2^e$ and $2^{e+1}$ it can represent only $2^7
= 128$ evenly spaced values. The spacing between neighbours, the **ULP** (unit in the last place), is therefore

$$
\text{ulp}(x) = 2^{\lfloor \log_2 |x| \rfloor - 7}.
$$

| range of $|x|$ | spacing |
|---|---|
| $[1, 2)$ | $2^{-7} = 0.0078125$ |
| $[2, 4)$ | $2^{-6} = 0.015625$ |
| $[4, 8)$ | $2^{-5} = 0.03125$ |
| $[8, 16)$ | $2^{-4} = 0.0625$ |

So **0.03125 is exactly one step** for an output between 4 and 8. Rounding a result to bf16 is correct to within half a
ULP; two correct paths that round once each can land on neighbouring values, one ULP apart. The tolerance 0.01 is
*smaller than one ULP* for any output of magnitude 2 or more, so it fails whenever two correct computations round
differently on a large output.

The right test is relative to the grid:

- the two bf16 paths must be **within 1 ULP of each other** everywhere, and
- each must be **within 1 ULP of an fp64 reference** computed from the same bf16 operands. (Agreement between two paths
  could hide a shared error; the fp64 reference can't.)

We state the rule here, before measuring anything, and won't relax it after seeing a number.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - ULPs

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement:

- `bf16_ulp(x)`: the bf16 spacing at $|x|$, as a float64 tensor, for any float tensor `x` (it need not be bf16: the fp64
  reference isn't). For $|x|$ below the smallest normal bf16 number ($2^{-126}$) the spacing is the subnormal step
  $2^{-133}$, which includes $x = 0$.
- `ulp_distance(a, b)`: $|a - b|$ in units of the bf16 spacing at the *smaller* of $|a|$ and $|b|$, as float64. (Using
  the smaller magnitude makes neighbours across a power of two, like $1 - 2^{-8}$ and $1$, exactly one ULP apart.)

`t.frexp(x)` returns `(mantissa, exponent)` with $x = \text{mantissa} \cdot 2^{\text{exponent}}$ and $|\text{mantissa}|
\in [0.5, 1)$, so $\lfloor \log_2 |x| \rfloor = \text{exponent} - 1$. The test checks your spacing against
`t.nextafter`, which returns the next representable bf16 number.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def bf16_ulp(x: t.Tensor) -> t.Tensor:
    """The spacing of the bf16 grid at |x|, as float64."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    # Below the smallest normal bf16 number (2^-126), including 0, the spacing stays at the subnormal step 2^-133.
    _, exponent = t.frexp(x.detach().double().abs().clamp_min(2.0**-126))
    return t.ldexp(t.ones_like(x, dtype=t.float64), exponent - 8)
    # END SOLUTION


def ulp_distance(a: t.Tensor, b: t.Tensor) -> t.Tensor:
    """|a - b| in bf16 ULPs at the smaller of |a| and |b|."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    a, b = a.detach().double(), b.detach().double()
    return (a - b).abs() / bf16_ulp(t.minimum(a.abs(), b.abs()))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_bf16_ulp(bf16_ulp)
    tests.test_ulp_distance(ulp_distance)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - from frexp to a spacing</summary>

`_, e = t.frexp(x.double().abs())`. The spacing is $2^{(e - 1) - 7} = 2^{e - 8}$, built with `t.ldexp(t.ones_like(x,
dtype=t.float64), e - 8)`. For subnormals and zero, clamp $|x|$ from below at $2^{-126}$ before `frexp` (`t.frexp(0)`
returns exponent 0, which would give $2^{-8}$). If your test fails by a factor of $2^{16}$, you used fp32's 23 fraction
bits instead of bf16's 7.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a parity report

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`parity_report(layer, inputs)` runs a `Linear4bit` (the fused path, `layer(inputs)`), computes the dense path
`F.linear(inputs, W)` with `W = dequantize_bnb_weight(layer)` cast to the inputs' dtype, and an fp64 reference
`F.linear(inputs.double(), W.double())` of the same operands (add the bias in each, if there is one). Return a dict
with:

- `"max_abs_diff"`: the largest $|\text{fused} - \text{dense}|$, and `"output_at_max"`: $|\text{dense}|$ at that element;
- `"max_ulp_between"`: the largest `ulp_distance(fused, dense)`;
- `"max_ulp_fused_vs_fp64"` and `"max_ulp_dense_vs_fp64"`: the largest `ulp_distance` of each path from the reference;
- `"within_1_ulp"`: whether all three are at most 1;
- `"old_check_passes"`: whether `max_abs_diff <= 0.01`.

Use `t.no_grad()`. The test plants a disagreement of exactly one ULP, and then of two.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def parity_report(layer: nn.Module, inputs: t.Tensor) -> dict[str, float | bool]:
    """Fused 4-bit forward vs dense matmul of the dequantized weight vs an fp64 reference, in ULPs."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    with t.no_grad():
        fused = layer(inputs)
        weight = dequantize_bnb_weight(layer).to(inputs.dtype)
        bias = None if layer.bias is None else layer.bias.to(inputs.dtype)
        dense = F.linear(inputs, weight, bias)
        reference = F.linear(inputs.double(), weight.double(), None if bias is None else bias.double())
    difference = (fused.double() - dense.double()).abs()
    at = int(difference.argmax())
    report = {
        "max_abs_diff": float(difference.max()),
        "output_at_max": float(dense.double().abs().flatten()[at]),
        "max_ulp_between": float(ulp_distance(fused, dense).max()),
        "max_ulp_fused_vs_fp64": float(ulp_distance(fused, reference).max()),
        "max_ulp_dense_vs_fp64": float(ulp_distance(dense, reference).max()),
    }
    report["within_1_ulp"] = max(
        report["max_ulp_between"], report["max_ulp_fused_vs_fp64"], report["max_ulp_dense_vs_fp64"]
    ) <= 1.0
    report["old_check_passes"] = report["max_abs_diff"] <= 0.01
    return report
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_parity_report(parity_report, make_nf4_linear)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the real thing: every quantized layer of the 4-bit TinyStories, three random bf16 input rows each (from a CUDA
generator seeded with 1), exactly as the old check did. The table shows layer 6's two adapted projections and the worst
case over all 48 layers.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def parity_table(model: nn.Module, *, input_scale: float = 1.0, rows: int = 3, seed: int = 1) -> pd.DataFrame:
    reports = {}
    for name in intended_nf4_module_names(model):
        layer = model.get_submodule(name)
        generator = t.Generator(device="cuda").manual_seed(seed)
        inputs = input_scale * t.randn(rows, layer.in_features, generator=generator, device="cuda", dtype=t.bfloat16)
        report = parity_report(layer, inputs)
        with t.no_grad():
            fused = layer(inputs).double()
            # Diagnostic 1: an fp64 reference that uses the 4-bit weight decoded in fp32, never rounded to bf16.
            state = copy.copy(layer.weight.quant_state)
            state.dtype = t.float32
            weight_fp32 = bnb_functional.dequantize_4bit(layer.weight.data, state).double()
            report["fused_vs_fp64_fp32_weight"] = float(ulp_distance(fused, F.linear(inputs.double(), weight_fp32)).max())
            # Diagnostic 2: the fused path's error against the fp64 reference, in bf16 ULPs of sum_k |x_k W_jk|,
            # the size of the terms being added rather than of their (possibly cancelling) sum.
            weight = dequantize_bnb_weight(layer).double()
            error = (fused - F.linear(inputs.double(), weight)).abs()
            report["fused_err_in_ulps_of_terms"] = float((error / bf16_ulp(F.linear(inputs.double().abs(), weight.abs()))).max())
        reports[name.removeprefix("transformer.")] = report
    return pd.DataFrame(reports).T


parity_model = load_nf4_model(device=device)
parity = parity_table(parity_model)
shown = parity.loc[["h.6.attn.attention.q_proj", "h.6.attn.attention.v_proj"]].copy()
numeric = [c for c in parity.columns if c not in ("within_1_ulp", "old_check_passes")]
shown.loc["worst of all 48 layers"] = parity[numeric].astype(float).max()
shown.loc["worst of all 48 layers", "within_1_ulp"] = bool(parity["within_1_ulp"].all())
shown.loc["worst of all 48 layers", "old_check_passes"] = bool(parity["old_check_passes"].all())
print(shown.T.to_string(float_format=lambda v: f"{v:.5g}"))
print(f"\nlayers failing the old 0.01 check: {int((~parity['old_check_passes'].astype(bool)).sum())} of {len(parity)}; "
      f"layers outside 1 ULP: {int((~parity['within_1_ulp'].astype(bool)).sum())} of {len(parity)}")
for column in ("max_ulp_between", "fused_err_in_ulps_of_terms"):
    values = parity[column].astype(float)
    print(f"largest {column}: {values.max():.4g} in {values.idxmax()}; median over layers {values.median():.4g}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                           h.6.attn.attention.q_proj h.6.attn.attention.v_proj worst of all 48 layers
max_abs_diff                                 0.03125                 0.0039062                0.03125
output_at_max                                 5.2188                   0.54688                 5.2188
max_ulp_between                                   92                       487                   9884
max_ulp_fused_vs_fp64                         92.764                     486.8                 9884.3
max_ulp_dense_vs_fp64                        0.49786                   0.49805                    0.5
within_1_ulp                                   False                     False                  False
old_check_passes                               False                      True                  False
fused_vs_fp64_fp32_weight                     88.878                    431.44              1.322e+05
fused_err_in_ulps_of_terms                   0.49539                   0.49072                 20.414

layers failing the old 0.01 check: 6 of 48; layers outside 1 ULP: 48 of 48
largest max_ulp_between: 9884 in h.1.attn.attention.v_proj; median over layers 186.5
largest fused_err_in_ulps_of_terms: 20.41 in h.0.attn.attention.out_proj; median over layers 1.138</pre>

</details>

The rule fails, and not narrowly: all 48 layers are outside 1 ULP, the median layer by 186 ULPs and the worst
(layer 1's value projection) by 9,884. By the rule we fixed before measuring, this is a **real disagreement**, not
rounding noise. Three rows of the table say where it is.

- **The dense path is correct to the last bit.** It is within 0.5 ULP of the fp64 reference in every layer: exactly
  one correct rounding of the exact result. The disagreement is all on the fused side (92.8 ULPs on the query
  projection, 486.8 on the value projection).
- **It isn't the weights.** The fused kernel could be multiplying slightly different weights (decoded in fp32 rather
  than rounded to bf16). Against an fp64 reference built from fp32-decoded weights it is just as far off (88.9 and 431.4
  ULPs), so that isn't what happens on the bf16 path.
- **It is the size of the terms, not of the output.** Measured in bf16 ULPs of $\sum_k |x_k W_{jk}|$, the size of the
  64 products being added rather than of their sum, the fused error on both layer-6 projections is under half a ULP,
  and the median over layers is 1.1. That is the error you get from rounding *intermediate* values (products or partial
  sums) to bf16, instead of accumulating in fp32 and rounding once at the end as the dense path does. Where the
  products cancel and the output is small, half a ULP of the terms is hundreds of ULPs of the output: that is why the
  value projection, with outputs below 1, is 487 ULPs off while its absolute difference passes the old check.
  (One layer, 0's attention output, is 20 ULPs off even on this scale; this lesson doesn't explain it.)

So the fused 4-bit kernel is a less precise computation than the dense matmul, not a buggy one: its error is bounded
by the terms, and on these layers no absolute difference exceeds 0.03125. Whether that matters depends on
what the output feeds. Note what the old check got wrong in both directions: it failed the query projection, where the
largest difference (0.03125 at an output of 5.2) is exactly one ULP, and passed the value projection, which is 487 ULPs
off.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** multiply the inputs by 4. What happens to the largest absolute difference between the two
paths? And to the largest difference in ULPs? (The quiz asks for the number, so reason it out rather than running it.)

<details>
<summary>Answer (qualitatively)</summary>

Multiplying a bf16 number by a power of two only changes its exponent, so every input, every product and every partial
sum is scaled exactly, and each rounding happens at the same relative place. Distances in ULPs don't change at all.
Absolute distances scale with the outputs, because the ULPs themselves do. An absolute tolerance therefore depends on
the scale of the inputs, while the ULP rule doesn't.
</details>

**Try it.** `PLAY_INPUT_SCALE` and `PLAY_COMPUTE_DTYPE` below change the inputs' scale (try 0.25, 3 or 16) and the dtype
both paths compute in. Switching both paths to fp32 is a control: the fp32 grid is $2^{16}$ times finer, so if the bf16
disagreement is a rounding effect, the fp32 one should be about that much smaller. Before each run, predict the largest
absolute difference.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_LAYER = "transformer.h.6.attn.attention.q_proj"
PLAY_INPUT_SCALE = 1.0
PLAY_COMPUTE_DTYPE = t.float32

play_layer = copy.deepcopy(parity_model.get_submodule(PLAY_LAYER))
play_layer.compute_dtype = PLAY_COMPUTE_DTYPE
play_inputs = PLAY_INPUT_SCALE * t.randn(3, play_layer.in_features, generator=t.Generator(device="cuda").manual_seed(1), device="cuda", dtype=t.bfloat16)
play_state = copy.copy(play_layer.weight.quant_state)
play_state.dtype = t.float32
with t.no_grad():
    play_fused = play_layer(play_inputs.to(PLAY_COMPUTE_DTYPE))
    # the dense path as before: the weight decoded to bf16, then cast
    play_dense = F.linear(play_inputs.to(PLAY_COMPUTE_DTYPE), dequantize_bnb_weight(play_layer).to(PLAY_COMPUTE_DTYPE))
    # the same, but with the weight decoded straight to fp32
    play_weight_fp32 = bnb_functional.dequantize_4bit(play_layer.weight.data, play_state)
    play_dense_fp32_weight = F.linear(play_inputs.to(PLAY_COMPUTE_DTYPE), play_weight_fp32.to(PLAY_COMPUTE_DTYPE))
print(f"{PLAY_LAYER}, input scale {PLAY_INPUT_SCALE}, computing in {PLAY_COMPUTE_DTYPE}:")
print(f"  largest |fused - dense|                   = {(play_fused - play_dense).abs().max().item():.3g}")
print(f"  largest |fused - dense with fp32 weight|  = {(play_fused - play_dense_fp32_weight).abs().max().item():.3g}")
print(f"  largest |output|                          = {play_dense.abs().max().item():.3g}")
print(f"  weights that change when rounded to bf16: "
      f"{int((play_weight_fp32.to(t.bfloat16).float() != play_weight_fp32).sum())} of {play_weight_fp32.numel()}")
del play_layer

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (the defaults: scale 1, fp32)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">transformer.h.6.attn.attention.q_proj, input scale 1.0, computing in torch.float32:
  largest |fused - dense|                   = 0.0101
  largest |fused - dense with fp32 weight|  = 9.54e-07
  largest |output|                          = 5.6
  weights that change when rounded to bf16: 3760 of 4096</pre>

</details>

In fp32 the first difference barely shrinks: 0.0101, a third of the bf16 one. That is because the two paths now
multiply *different* weights: in fp32 the kernel uses each decoded weight as it is, while `dequantize_bnb_weight`
returns bf16 weights, and rounding to bf16 changes 3,760 of the 4,096. Give the dense path the same fp32-decoded weights
and the difference drops to 9.5e-7, two fp32 ULPs for outputs between 4 and 8, about $2^{15}$ times smaller than the bf16
disagreement. In fp32 the kernel agrees with the dense matmul as closely as two correct computations should. A control
is only a control if both paths get the same inputs: check that before reading the arithmetic.

## Summary of 4️⃣

A rounding step is a fixed *relative* size: one bf16 ULP is 0.03125 at an output of 5. So judge two floating-point
paths in ULPs, against each other and against a higher-precision reference. Here that rule found a real disagreement:
the fused 4-bit kernel is up to 9,884 ULPs from the dense matmul, while the dense path is within half a ULP of fp64.
Measured against the size of the terms instead of the output, the fused error is about half a bf16 ULP: the kernel
behaves as if it rounds intermediate values to bf16, which is invisible on large outputs and enormous, in ULPs, on
small ones. The absolute check of 0.01 got this backwards, failing a one-ULP difference and passing a 487-ULP one.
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
You've built NF4 and double quantization, trained adapters on a 4-bit base, measured where the memory goes, and judged
two kernels in ULPs. We ran five more experiments, each changing one thing, and we haven't shown you any of them. Before
you see them, predict them.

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

**Scoring.** Each question gives full points for the right interval and nothing for any other. The score is for you: it isn't saved or sent anywhere.
Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. A bigger block &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** With blocks of 32, one outlier of 6.0 raised the largest error in its block from 0.049 to 0.272.

**This question changes.** The same 256 weights and the same outlier, in blocks of 64.

```diff
- play = outlier_play(block_size=32, outlier=6.0)
+ play = outlier_play(block_size=64, outlier=6.0)
```

The largest error in the outlier's block is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.2 | 0.2 to 0.3 | 0.3 to 0.4 | 0.4 or more |

## Q2. Double quantization off &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** With double quantization, QLoRA's resident training state was 38.670 MiB, of which the 4-bit
scales and codebooks were 0.056 MiB.

**This question changes.** The 4-bit model is loaded without double quantization; everything else is the same.

```diff
- BitsAndBytesConfig(..., bnb_4bit_use_double_quant=True, ...)
+ BitsAndBytesConfig(..., bnb_4bit_use_double_quant=False, ...)
```

QLoRA's resident training state changes by (negative means it shrinks):

| a | b | c | d | e |
|---|---|---|---|---|
| below −100 KiB | −100 to −10 KiB | −10 to +10 KiB | +10 to +100 KiB | +100 KiB or more |

## Q3. A smaller adapter &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Rank-8 QLoRA adapters got every new-template prompt right in all 3 seeds; random labels got 0.492.

**This question changes.** Rank 2 instead of 8 ($\alpha = r$ as before), same 32 updates.

```diff
- run_arm("qlora", seed=seed, tokenizer=tokenizer)              # rank=8
+ run_arm("qlora", seed=seed, tokenizer=tokenizer, rank=2)
```

Template-transfer accuracy, the mean over seeds 0, 1 and 2, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.6 | 0.6 to 0.75 | 0.75 to 0.9 | 0.9 to 0.99 | 0.99 or more |

## Q4. Larger inputs &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** On layer 6's query projection, with the three random input rows of the parity table, the largest
difference between the fused 4-bit kernel and the dense bf16 matmul was 0.03125, at an output of magnitude 5.22.

**This question changes.** The same inputs, multiplied by 4.

```diff
- inputs = 1.0 * t.randn(3, 64, generator=..., dtype=t.bfloat16)
+ inputs = 4.0 * t.randn(3, 64, generator=..., dtype=t.bfloat16)
```

The largest absolute difference between the two paths is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.01 | 0.01 to 0.04 | 0.04 to 0.08 | 0.08 to 0.2 | 0.2 or more |

## Q5. Fewer updates &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** After 32 updates of batch 12, QLoRA got every unseen-subject prompt right in all 3 seeds.

**This question changes.** 8 updates instead of 32 (96 training examples seen instead of 384).

```diff
- run_arm("qlora", seed=seed, tokenizer=tokenizer)              # steps=32
+ run_arm("qlora", seed=seed, tokenizer=tokenizer, steps=8)
```

Unseen-subject accuracy, the mean over seeds 0, 1 and 2, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.65 | 0.65 to 0.8 | 0.8 to 0.9 | 0.9 to 0.99 | 0.99 or more |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and
the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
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
from quiz import Interval, Quiz

quiz = Quiz(
    {
        "Q1": Interval("c", points=2),
        "Q2": Interval("b", points=3),
        "Q3": Interval("e", points=3),
        "Q4": Interval("d", points=4),
        "Q5": Interval("a", points=4),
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
<summary>Reveal Q1</summary>

**Answer.** c, 0.272.

Exactly the same as with blocks of 32: **0.272**. The block's scale is still the outlier, 6.0, so the neighbours sit on
the same coarse grid as before. Divided by 6, the small weights (standard deviation 0.2) almost all fall between
the codes −0.091 and 0.080, so the largest error any of them can have is about half of 0.091, times 6: 0.273. A block of
64 has 63 neighbours instead of 31, so more
weights are damaged (in the stress test, the non-outlier MSE at block size 64 is 1.8 times that at 32), but no single
weight can be damaged much more. Here the worst one was already among the first 32. A good mental model separates *how
many* weights an outlier hurts (grows with the block) from *how badly* (set by the outlier's size and the codebook).
</details>

<details>
<summary>Reveal Q2</summary>

**Answer.** b, −30.4 KiB.

Without double quantization QLoRA's resident state goes *down*, by 31,104 bytes (30.4 KiB), to 38.640 MiB. Double
quantization stores each block's scale in 1 byte instead of 4, which saves 3 bytes per block, but every layer then also
carries a 256-entry fp32 map for its scale codes (1,024 bytes), an offset and a second-level scale. A 64 × 64 layer has
only 64 blocks, so it pays 1,032 bytes to save 192. Double quantization only starts to pay at about 350 blocks (22,000
weights) per layer; a 7B model's layers have millions.

If you answered d or e, you assumed double quantization saves memory, which is true in the limit and false here: the
storage table in section 1️⃣ already showed the two lookup tables costing 17 times as much as the block scales. If you
answered c, you were right that the change is small next to 38 MiB, but its sign is the point of the question.
</details>

<details>
<summary>Reveal Q3</summary>

**Answer.** e, 1.000.

Rank 2 is as good as rank 8: **1.000** in every seed. The rule is one bit (which marker) read off one token. The rank
limits how many directions an update can use, and this task needs very few: the rank-8 spectra already put most of
their size in the first few singular values. A good mental model asks how much capacity the task needs, not how
much the adapter has.
</details>

<details>
<summary>Reveal Q4</summary>

**Answer.** d, 0.125.

Exactly four times as large: **0.125**. Multiplying bf16 numbers by a power of two changes only their exponents, so every
product and partial sum is scaled exactly and every rounding happens in the same place. The largest difference is still
one ULP at its output, which is now 20.9, where one ULP is 0.125. The ULP distances don't change at all (still 92 at
worst). An absolute tolerance would now fail by more than twelve times its size, for the same computation.
</details>

<details>
<summary>Reveal Q5</summary>

**Answer.** a, 0.533.

After 8 updates the adapter is still at chance on unseen subjects: **0.533** (0.600, 0.500 and 0.500 for the three
seeds). Between 8 and 32 updates it goes from chance to perfect. Learning a rule that transfers to new names isn't spread
evenly over training: a quarter of the updates bought almost none of it. If you predicted about a quarter of the way to
1.0 (b), you assumed accuracy grows in proportion to the updates. Where between 8 and 32 the jump happens, this lesson
didn't measure: try `steps=16`.
</details>

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them. It loads two
4-bit models and trains six QLoRA adapters: well under a minute on a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {
    "Q1": [0.1, 0.2, 0.3, 0.4],
    "Q2": [-100.0, -10.0, 10.0, 100.0],
    "Q3": [0.6, 0.75, 0.9, 0.99],
    "Q4": [0.01, 0.04, 0.08, 0.2],
    "Q5": [0.65, 0.8, 0.9, 0.99],
}
q: dict[str, Any] = {}

q1_play = outlier_play(block_size=64, outlier=6.0)
q["Q1"] = q1_play["weights_block_max"]

from transformers import AutoModelForCausalLM, BitsAndBytesConfig

def nf4_scale_bytes(double_quant: bool) -> int:
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=double_quant,
                                bnb_4bit_compute_dtype=t.bfloat16, bnb_4bit_quant_storage=t.uint8)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, quantization_config=config,
                                                 device_map={"": device.index or 0}, dtype=t.bfloat16)
    state = resident_training_state(model)
    del model
    gc.collect()
    return state["parameters"] + state["quant_state"]


q2_extra = nf4_scale_bytes(double_quant=False) - nf4_scale_bytes(double_quant=True)
q["Q2"] = q2_extra / 2**10  # KiB

q3_runs = [run_arm("qlora", seed=seed, tokenizer=tokenizer, rank=2) for seed in SEEDS]
q["Q3"] = statistics.fmean(r["template_transfer"] for r in q3_runs)

q4_layer = parity_model.get_submodule("transformer.h.6.attn.attention.q_proj")
q4_inputs = 4.0 * t.randn(3, q4_layer.in_features, generator=t.Generator(device="cuda").manual_seed(1), device="cuda", dtype=t.bfloat16)
q4_report = parity_report(q4_layer, q4_inputs)
q["Q4"] = q4_report["max_abs_diff"]

q5_runs = [run_arm("qlora", seed=seed, tokenizer=tokenizer, steps=8) for seed in SEEDS]
q["Q5"] = statistics.fmean(r["unseen_subject"] for r in q5_runs)

print(f"Q1: {q['Q1']:.4f} -> {letter(q['Q1'], EDGES['Q1'])}   (block size 32: {play['weights_block_max']:.4f})")
print(f"Q2: {q['Q2']:+.3f} KiB -> {letter(q['Q2'], EDGES['Q2'])}   ({q2_extra:+d} bytes; QLoRA's resident state "
      f"{runs['qlora'][0]['state']['total'] / 2**20:.3f} -> {(runs['qlora'][0]['state']['total'] + q2_extra) / 2**20:.3f} MiB)")
print(f"Q3: {q['Q3']:.4f} -> {letter(q['Q3'], EDGES['Q3'])}   per seed {[r['template_transfer'] for r in q3_runs]}")
print(f"Q4: {q['Q4']:.4f} -> {letter(q['Q4'], EDGES['Q4'])}   (ULPs between the paths: {q4_report['max_ulp_between']:.2f}; "
      f"largest |output| there {q4_report['output_at_max']:.3f})")
print(f"Q5: {q['Q5']:.4f} -> {letter(q['Q5'], EDGES['Q5'])}   per seed {[r['unseen_subject'] for r in q5_runs]}")
for name, value in q.items():
    assert letter(value, EDGES[name]) == quiz.questions[name].key, name
print("The written key matches these runs.")

REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
    "Q1": [("block 32", play["weights_block_max"])],
    "Q2": [("double quantization on", 0.0)],
    "Q3": [("rank 8", statistics.fmean(r["template_transfer"] for r in runs["qlora"]))],
    "Q4": [("scale 1", float(parity.loc["h.6.attn.attention.q_proj", "max_abs_diff"]))],
    "Q5": [("32 updates", statistics.fmean(r["unseen_subject"] for r in runs["qlora"]))],
}
fig, axes = plt.subplots(1, 5, figsize=(18, 3.0), constrained_layout=True)
for ax, name in zip(axes, ("Q1", "Q2", "Q3", "Q4", "Q5")):
    value, edges = q[name], EDGES[name]
    if edges[0] < 0:  # Q2: a signed change, drawn on a symmetric log axis
        left, right = 10 * edges[0], 10 * edges[-1]
        centers = [-316, -32, 0, 32, 316]
        ax.set_xscale("symlog", linthresh=10)
    else:
        left, right = 0, max(edges[-1] * 1.25, value * 1.1, *[v * 1.1 for _, v in REFERENCE[name]])
        bounds = [left, *edges, right]
        centers = [(bounds[i] + bounds[i + 1]) / 2 for i in range(5)]
    for edge in edges:
        ax.axvline(edge, color="#adb5bd", lw=0.8)
    for i in range(5):
        ax.text(centers[i], 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
    for label, ref in REFERENCE[name]:
        ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
        ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
    ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
    ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlim=(left, right), ylim=(0, 1), yticks=[])
axes[1].set_xlabel("change in QLoRA's resident state (KiB)")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/qlora_quiz_runs.png" width="1000">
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
## Anomaly hunt

Change one thing at a time (adapter rank, target layer, NF4 block size, double quantization on or off, NF4 against FP4
(`bnb_4bit_quant_type="fp4"`), or the learning rate) and register a directional prediction before each run. Look
especially for cases where two numbers that usually move together come apart:

- stored model tensors shrink, but the resident state or the peak allocation doesn't;
- accuracy is the same, but the two-label NLL, the marker-swap flip rate or the replay NLL differ;
- a random adapter of the same norm changes the replay NLL as much as a trained one.

Each of these says the metric you were watching was not measuring what you thought.

## Paged optimizers

QLoRA's third ingredient, besides NF4 and double quantization, is **paged optimizers**: the optimizer state lives in
CUDA unified memory, and pages move to CPU RAM when the GPU runs short, so a long sequence's memory spike doesn't crash
training. Our optimizer state is a few KiB, so there is nothing to page; read §3 of [Dettmers et al.
(2023)](https://arxiv.org/abs/2305.14314) and `bitsandbytes.optim.PagedAdamW` if you want to see how it works. A good
exercise: train the full BF16 arm with `bnb.optim.PagedAdamW8bit` and measure the optimizer state again.

## What this lesson doesn't show

- **One tiny model.** TinyStories-1M has 3.7M parameters, most of them in an embedding QLoRA never quantizes, and 32 MiB
  of attention-mask buffers. At this size the 4-bit saving is a rounding error next to those. On a 7B model the
  quantized linear layers are almost everything, and the saving is close to the paper's 4×; this lesson doesn't measure
  that.
- **One easy rule.** Every trained method learns the marker rule perfectly, so the comparison can't show QLoRA losing
  accuracy to quantization. The paper's claim that 4-bit fine-tuning matches 16-bit fine-tuning on hard benchmarks is
  not tested here.
- **One layer, one rank, one learning rate per method.** The adapters sit on layer 6's query and value projections, with
  learning rates taken from an earlier version of this lesson rather than tuned. [15.2] shows how much the learning rate
  can matter.
- **Replay is not a capability test.** The replay NLL is measured on the same four prompts the training loss replays, so
  it shows the replay term worked, not that the model's broader abilities were preserved.
- **Three seeds.** They show how much the result depends on initialization and batch order, not how it would change with different prompts or templates.
- **One GPU, one library version.** The ULP measurements are for `bitsandbytes` 0.50 on one NVIDIA GPU. A different
  kernel can decode the weights or add up the products differently, and the exact differences won't be the same.

## Further reading

- Dettmers, Pagnoni, Holtzman & Zettlemoyer (2023), [*QLoRA: Efficient Finetuning of Quantized
  LLMs*](https://arxiv.org/abs/2305.14314). NF4, double quantization and paged optimizers.
- Hu et al. (2021), [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685).
- Dettmers, Lewis, Belkada & Zettlemoyer (2022), [*LLM.int8()*](https://arxiv.org/abs/2208.07339). Why outlier features
  make naive quantization of large models fail, and what to do about it.
- Goldberg (1991), [*What Every Computer Scientist Should Know About Floating-Point
  Arithmetic*](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html). ULPs, rounding, and why two correct
  computations can disagree.
- Eldan & Li (2023), [*TinyStories*](https://arxiv.org/abs/2305.07759).
'''
