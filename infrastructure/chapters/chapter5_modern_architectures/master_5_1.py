# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Primitives", "icon": "1-circle-fill", "subtitle": "(25%)"},
    {"title": "Assemble and Trace the Decoder", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "Controls on a Tiny Model", "icon": "3-circle-fill", "subtitle": "(15%)"},
    {"title": "Real Weights", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(10%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [5.1] Gemma from Scratch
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
By the end of this lesson, about 200 lines of PyTorch that you wrote will load the weights of Google's Gemma 3 270M and complete

```
The capital of France is
```

with `" Paris"`, exactly as Hugging Face's implementation does: across every position of that prompt the largest difference between your logits and theirs is 2e-5, on logits whose largest value is about 21.
That's what "from scratch" has to mean for a model like this. A decoder with the right shapes will happily produce numbers, so a result only counts if it matches the real thing at every stage. Here is how little it takes to break one:

- Forget to multiply the token embeddings by $\sqrt{d}$ (a Gemma habit that is easy to miss), and the final logits move by up to 179.
- Remove the sliding window from the local layers of a 600-token passage, a change that cannot touch anything before token 512, and the model's top-1 prediction changes at 19 of the last 100 positions.

We study **Gemma 3 270M**, the smallest of Google's Gemma 3 models: 18 layers, width 640, four query heads sharing one key/value head, and a vocabulary of 262,144 tokens, most of its 270 million parameters.
Its decoder block is the template that most modern open models have drifted towards, with a few Gemma-specific twists:
RMSNorm both before *and* after each sublayer, a norm on the queries and keys, and five *local* (sliding-window) layers for every *global* one.
We first build every piece on a tiny random model (2 layers, width 16), where we can trace every stage and break things on purpose. Then we load the real checkpoint into the same code.

In this section you will:

- build RMSNorm, RoPE, grouped-query attention with a KV cache, QK-norm, sliding-window masks and the gated MLP;
- assemble Gemma 3's block, with norms before and after each sublayer and five local layers for every global one;
- find the first stage where a broken model diverges, with five controls that each break one convention;
- load the real 270M checkpoint into your model and match Hugging Face's logits, stage by stage (the **divergence trace** is this lesson's signature result);
- (Bonus) turn your Gemma into a Llama by changing four things, and load SmolLM2.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.1] Transformers from Scratch and [1.2] Intro to Mech Interp.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Primitives

You'll build the pieces of a Gemma 3 block one at a time, each with a test: the normalisation layer, rotary position embeddings, the repeat that lets several query heads share a key/value head, the mask for local attention, the gated MLP, and the attention layer that puts them together with a KV cache.

> ##### Learning Objectives
>
> - Understand why RMSNorm drops the mean, and what Gemma's `1 + weight` form changes
> - Implement RoPE in Hugging Face's split-half layout, and check that it makes attention depend on relative position
> - Implement grouped-query attention with QK-norm, a sliding-window mask and a KV cache
> - Check each piece against an independent oracle before moving on

### 2️⃣ Assemble and Trace the Decoder

You'll put the pieces into Gemma 3's block, with a norm before and after each sublayer, and stack them in a 5:1 pattern of local and global layers, each with its own RoPE base. Then you'll record the residual stream at every stage, the tool we use to localise a bug.

> ##### Learning Objectives
>
> - Assemble the decoder layer and the full model, with a per-layer list of local and global layers
> - Check that decoding with a KV cache gives exactly the logits of decoding everything at once
> - Capture the residual stream at every stage with forward hooks, and compare two models stage by stage

### 3️⃣ Controls on a Tiny Model

On a tiny random model, you'll break one convention at a time (no embedding scale, no RoPE, wrong order of grouped heads, no QK-norm, no sliding window) and find the first stage where each one makes the model diverge.

> ##### Learning Objectives
>
> - Localise a bug to the first stage where two models differ
> - Measure how much each architectural convention matters, and where it first acts
> - Notice which conventions are invisible on some inputs

### 4️⃣ Real Weights

You'll map Hugging Face's parameter names onto yours, load Google's Gemma 3 270M, and check your model against theirs at every stage. The broken variants from Part 3 go on the same axes.

> ##### Learning Objectives
>
> - Load a pretrained checkpoint into your own architecture, and verify that every weight was used
> - Measure parity with Hugging Face stage by stage, and say what float32 error looks like
> - See which broken conventions the real model shows, and how quickly
> - Generate text with your KV cache and compare it with Hugging Face, token by token

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened and what a good mental model would have said.

> ##### Learning Objectives
>
> - Predict the effect of a change to a model you built from results you've already measured
> - Name the result your prediction rests on, and notice where your picture breaks down
> - Check a number against the run that produced it

### ☆ Bonus

Turn your Gemma into a Llama and match SmolLM2, find out why GPT-2 puts so much attention on its first token, estimate the memory a KV cache needs at long context, and read about logit soft-capping.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The whole lesson, quiz included, runs on CPU in under a minute (26 seconds on our latest run), with no GPU needed.
The Gemma 3 270M checkpoint is about 0.55 GB, plus about 0.27 GB for SmolLM2-135M and 0.5 GB for GPT-2 Small in the Bonus, so downloads stay under 1.5 GB.
**Gemma 3 is gated:** accept its licence on [its Hugging Face page](https://huggingface.co/google/gemma-3-270m) and log in (`hf auth login`, or set `HF_TOKEN`) before the first run. The saved outputs and figures below were produced on a CPU.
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
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import Tensor
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

device = t.device("cpu")  # every model here is small enough for a CPU, and CPU results are reproducible

# Make sure exercises are in the path
chapter = "chapter5_modern_architectures"
section = "part1_gemma_from_scratch"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part1_gemma_from_scratch.tests as tests
import part1_gemma_from_scratch.utils as utils

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Primitives
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What's in a Gemma 3 block

Every decoder you've met so far (GPT-2 in [1.1](https://learn.arena.education/chapter1_transformer_interp/01_transformers/) and the models in [1.2](https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/)) is a stack of blocks that each *read from* and *add to* a residual stream.
Gemma 3 keeps that idea and changes the parts. Here is one block:

<img src="media/gemma3_block.svg" width="860">

Compared with GPT-2, five things are new, and we'll build them in this order:

| GPT-2 | Gemma 3 | Built in |
|---|---|---|
| LayerNorm (subtracts the mean, adds a bias) | **RMSNorm** (rescales only), with scale `1 + weight` | Exercise 1 |
| learned absolute position embeddings | **RoPE**, a rotation applied to queries and keys | Exercises 2-3 |
| one key/value head per query head | **grouped-query attention**: 4 query heads share 1 key/value head | Exercise 4 |
| every layer attends to everything before it | **local layers** that see only the last 512 tokens, 5 for every global one | Exercise 5 |
| GELU MLP | **gated MLP**: `down(gelu(gate(x)) * up(x))` | Exercise 6 |

A few smaller changes ride along: a norm on the queries and keys before attention (**QK-norm**), a norm after each sublayer as well as before it (the **sandwich** of norms), token embeddings multiplied by $\sqrt{d}$, and an output matrix shared with the embedding. They come up where they belong.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

LOCAL, GLOBAL = "sliding_attention", "full_attention"


@dataclass
class GemmaConfig:
    """
    Everything that defines the architecture. The switches at the bottom turn conventions off, which is how we make
    the controls in Part 3 and the Llama in the Bonus. A real Gemma 3 uses the defaults.
    """

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    layer_types: list[str]  # LOCAL or GLOBAL, one per layer
    sliding_window: int = 512
    rope_theta: float = 1_000_000.0  # RoPE base of the global layers
    rope_local_theta: float = 10_000.0  # RoPE base of the local layers
    query_pre_attn_scalar: float = 256.0  # attention scores are divided by sqrt of this
    rms_norm_eps: float = 1e-6
    # Switches (all on for Gemma 3):
    scale_embeddings: bool = True  # multiply token embeddings by sqrt(hidden_size)
    use_rope: bool = True  # rotate queries and keys by their position
    interleave_kv: bool = True  # each KV head is repeated next to itself (the right order)
    qk_norm: bool = True  # RMSNorm on queries and keys
    sandwich_norms: bool = True  # a norm after each sublayer as well as before it
    norm_offset: bool = True  # RMSNorm scale is 1 + weight (Gemma) rather than weight (Llama)
    hidden_act: str = "gelu_tanh"  # the MLP's activation: "gelu_tanh" or "silu"


def five_to_one(n_layers: int) -> list[str]:
    """Gemma 3's layer pattern: layers 0-4 local, layer 5 global, and so on (the 6th, 12th, ... layers are global)."""
    return [GLOBAL if (i + 1) % 6 == 0 else LOCAL for i in range(n_layers)]


gemma3_270m_config = GemmaConfig(
    vocab_size=262144,
    hidden_size=640,
    intermediate_size=2048,
    num_hidden_layers=18,
    num_attention_heads=4,
    num_key_value_heads=1,
    head_dim=256,
    layer_types=five_to_one(18),
)
print("Gemma 3 270M layer pattern:", "".join("G" if kind == GLOBAL else "l" for kind in gemma3_270m_config.layer_types))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## RMSNorm

A transformer normalises its residual stream before each sublayer, so that every layer sees inputs of a similar size, however large the stream has grown. LayerNorm does that in two steps: subtract the mean, then divide by the standard deviation.
**RMSNorm** keeps only the second idea, dividing by the root mean square of the vector:

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\tfrac{1}{d}\sum_i x_i^2 + \epsilon}} \odot s
$$

> **First, what it does to a vector.** Take $x = [1, 2, 3, 4]$. Its mean square is $(1 + 4 + 9 + 16)/4 = 7.5$, so its RMS is $\sqrt{7.5} = 2.74$, and RMSNorm turns it into $[0.37, 0.73, 1.10, 1.46]$: same direction, mean square 1.
> Shift every entry by 10 and you get $[11, 12, 13, 14]$, whose direction is different, so the result is different too. LayerNorm would have mapped both to the same vector, throwing the shift away.
> RMSNorm keeps it and only fixes the scale, which is cheaper and works about as well.

Gemma writes the learned scale $s$ as $1 + w$, with $w$ starting at zero, so that a freshly initialised norm is just the plain rescaling. (Llama uses $s = w$, starting at one.
We'll switch between the two in the Bonus.) Two details matter for real models: do the arithmetic in float32 even when the model runs in bfloat16 (a mean of squares in 8 bits of precision loses most of its digits), and cast back to the input's dtype at the end.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `GemmaRMSNorm`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Complete the `forward` method.
It should take any tensor whose last dimension has size `dim`, normalise each vector over that last dimension by its root mean square (with `eps` inside the square root), multiply by `self.scale()` (which is `1 + weight` for Gemma, computed in float32), and return the result in the input's dtype.
The `scale` method and the `offset` switch are written for you.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class GemmaRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, offset: bool = True):
        super().__init__()
        self.eps = eps
        self.offset = offset
        self.weight = nn.Parameter(t.zeros(dim) if offset else t.ones(dim))

    def scale(self) -> Float[Tensor, " dim"]:
        """Gemma's learned scale is 1 + weight; Llama's is weight. Always float32."""
        return 1.0 + self.weight.float() if self.offset else self.weight.float()

    def forward(self, x: Float[Tensor, "... dim"]) -> Float[Tensor, "... dim"]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        x_float = x.float()
        normed = x_float * t.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.scale()).to(x.dtype)
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_gemma_rms_norm(GemmaRMSNorm)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`x.float()` converts to float32; `x.pow(2).mean(dim=-1, keepdim=True)` is the mean square of each vector; `t.rsqrt` is $1/\sqrt{\cdot}$. At the end, `.to(x.dtype)` restores the original dtype.
</details>

<details>
<summary>Help - common bug: subtracting the mean</summary>

Don't subtract the mean: RMSNorm only rescales. The test's `[11, 12, 13, 14]` example catches this.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Rotary position embeddings (RoPE)

Attention scores say how much a query at one position should read from a key at another. GPT-2 tells the model where each token is by *adding* a position vector to the embedding at the start.
RoPE does something different: it **rotates** each query and key by an angle that depends on its position, just before they're compared.

> **First, a picture with numbers.** Pair up a vector's coordinates, and treat each pair as a point in a plane. Give the pair a rotation of $\omega$ radians *per position*.
> Take $\omega = 90^\circ$ and the pair $(1, 0)$: at position 0 it stays $(1, 0)$, at position 1 it becomes $(0, 1)$, at position 2 it becomes $(-1, 0)$.
> Now the dot product of a query at position $m$ and a key at position $n$: both have been rotated, one by $m\omega$ and the other by $n\omega$, and a dot product only cares about the *angle between* two vectors, which is $(m - n)\omega$.
> Shift both positions by 100 and the angle between them doesn't change. So the score depends on how far apart two tokens are, and not on where they sit in the text.
> Each pair gets its own $\omega$: fast rotations for the first pairs (they resolve nearby positions) and very slow ones for the last (they distinguish distant ones).

In symbols, a head of size $D$ has $D/2$ pairs.
Pair $i$ rotates by $\text{position} \times \theta^{-2i/D}$ radians, with a base $\theta$ (10,000 for Gemma 3's local layers and 1,000,000 for its global ones, so that global layers can resolve much longer distances).
The only question is which coordinates form a pair. The original paper pairs neighbours $(x_0, x_1), (x_2, x_3), \dots$.
**Hugging Face's convention, which Gemma 3's released weights use, pairs coordinate $i$ with coordinate $i + D/2$**: the "split-half" layout. If you ask a weight trained under one convention to work in the other, nothing crashes and everything is wrong.
We use split-half from the start, so that the real weights load without any conversion.

In the split-half layout, rotating a vector $x = (x_a, x_b)$, with $x_a$ and $x_b$ its two halves, by angles $\phi$ (one per pair) is

$$
x \odot \cos\phi + \text{rotate\_half}(x) \odot \sin\phi, \qquad \text{rotate\_half}(x_a, x_b) = (-x_b, x_a),
$$

where $\cos\phi$ and $\sin\phi$ are each written twice, once for each half.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `build_rope_cache`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `build_rope_cache(positions, head_dim, theta)`, which returns `(cos, sin)`, each of shape `(len(positions), head_dim)`. Pair $i$ (for $i = 0, \dots, D/2 - 1$) has frequency $\theta^{-2i/D}$, so its angle at position $p$ is $p \cdot \theta^{-2i/D}$.
Put the $D/2$ angles in the first half of the last dimension and repeat them in the second half (the split-half layout).
Positions are passed in, rather than assumed to start at 0, because with a KV cache the new tokens sit at positions 5, 6, ... and not at 0, 1, ....
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def build_rope_cache(
    positions: Int[Tensor, " seq"], head_dim: int, theta: float
) -> tuple[Float[Tensor, "seq head_dim"], Float[Tensor, "seq head_dim"]]:
    """Cosines and sines of the rotation angle of every coordinate at every position (split-half layout)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    inv_freq = 1.0 / theta ** (t.arange(0, head_dim, 2, dtype=t.float32, device=positions.device) / head_dim)
    angles = positions.float()[:, None] * inv_freq[None, :]  # seq, head_dim / 2
    angles = t.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_build_rope_cache(build_rope_cache)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.arange(0, head_dim, 2)` is $0, 2, 4, \dots$, so `theta ** (that / head_dim)` is $\theta^{2i/D}$ and its reciprocal is the frequency. An outer product of positions and frequencies (`positions[:, None] * inv_freq[None, :]`) gives every angle. Finish with `t.cat([angles, angles], dim=-1)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `rotate_half` and `apply_rope`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

First `rotate_half(x)`: split the last dimension into two halves $(x_a, x_b)$ and return $(-x_b, x_a)$. For `[1, 2, 3, 4]` that's `[-3, -4, 1, 2]`. Then `apply_rope(x, cos, sin)` returns `x * cos + rotate_half(x) * sin`.
Here `x` has shape `(batch, heads, seq, head_dim)` and `cos`, `sin` have shape `(seq, head_dim)`, which broadcast against it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def rotate_half(x: Float[Tensor, "... head_dim"]) -> Float[Tensor, "... head_dim"]:
    """(x_a, x_b) -> (-x_b, x_a), where x_a and x_b are the two halves of the last dimension."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    half = x.shape[-1] // 2
    return t.cat([-x[..., half:], x[..., :half]], dim=-1)
    # END SOLUTION


def apply_rope(
    x: Float[Tensor, "batch heads seq head_dim"], cos: Float[Tensor, "seq head_dim"], sin: Float[Tensor, "seq head_dim"]
) -> Float[Tensor, "batch heads seq head_dim"]:
    """Rotate each position's vector by that position's angles."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return x * cos + rotate_half(x) * sin
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rotate_half(rotate_half)
    tests.test_apply_rope(apply_rope, build_rope_cache)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** take one query vector and one key vector. Rotate the query to position 5 and the key to position 2, and take their dot product. Then rotate them to positions 105 and 102 instead.
Will the two scores be (a) equal, (b) very different, or (c) is there no way to say without the vectors?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

generator = t.Generator().manual_seed(0)
query, key = t.randn(1, 1, 1, 8, generator=generator), t.randn(1, 1, 1, 8, generator=generator)
cos, sin = build_rope_cache(t.arange(120), 8, 10_000.0)


def rope_score(m: int, n: int) -> float:
    """Dot product of the query rotated to position m and the key rotated to position n."""
    return (apply_rope(query, cos[m : m + 1], sin[m : m + 1]) * apply_rope(key, cos[n : n + 1], sin[n : n + 1])).sum().item()


print(f"query at 5, key at 2:     {rope_score(5, 2):+.4f}")
print(f"query at 105, key at 102: {rope_score(105, 102):+.4f}")
print(f"query at 5, key at 3:     {rope_score(5, 3):+.4f}   (distance 2 instead of 3)")
print(f"no rotation at all:       {(query * key).sum().item():+.4f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">query at 5, key at 2:     -0.5877
query at 105, key at 102: -0.5877
query at 5, key at 3:     -2.2786   (distance 2 instead of 3)
no rotation at all:       -0.5261</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The first two scores are identical, to four decimals: **-0.5877** for a query at 5 and a key at 2, and **-0.5877** for a query at 105 and a key at 102. Both pairs are 3 apart.
A pair that is 2 apart (query at 5, key at 3) scores **-2.2786**, and the unrotated vectors score -0.5261, which is neither. So the answer is (a): the score depends on the distance and not on the positions.
This is what lets a model trained on short texts compare tokens that sit far apart in a long text, and it's why the cache never needs to rotate old keys again: their score against a new query depends only on how far back they are.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Grouped-query attention and the order of the heads

Standard multi-head attention gives every query head its own key head and value head. That's expensive at inference time, because the keys and values of every past token have to be kept in memory (the **KV cache**).
**Grouped-query attention** (GQA) cuts that cost by letting several query heads *share* one key/value head. Gemma 3 270M has 4 query heads and 1 key/value head; the tiny models we build have 4 query heads and 2 key/value heads.

> **First, a toy.** Suppose there are 4 query heads $q_0, q_1, q_2, q_3$ and 2 KV heads $k_0, k_1$. Each query head has to be paired with one KV head. The convention is to give $k_0$ to the first group and $k_1$ to the second:
> $(q_0, q_1) \to k_0$ and $(q_2, q_3) \to k_1$, which means expanding $[k_0, k_1]$ into $[k_0, k_0, k_1, k_1]$.
> The tempting wrong version, `x.repeat(1, 2, 1, 1)`, tiles instead and gives $[k_0, k_1, k_0, k_1]$: it runs, it has the right shape, and half of the heads read the wrong keys.
> Because the projections were trained with the first layout, nothing will be obviously broken. You'll see in Part 3 how much a wrong pairing costs.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `repeat_kv`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `repeat_kv(x, n_rep)`, which takes keys or values of shape `(batch, kv_heads, seq, head_dim)` and returns shape `(batch, kv_heads * n_rep, seq, head_dim)`, with each KV head repeated `n_rep` times *next to itself* (`[k0, k0, k1, k1]`).
The wrong variant `tile_kv` is written for you; Part 3 uses it as a control.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def repeat_kv(x: Float[Tensor, "batch kv_heads seq head_dim"], n_rep: int) -> Float[Tensor, "batch heads seq head_dim"]:
    """Repeat each KV head n_rep times, next to itself: [k0, k1] -> [k0, k0, k1, k1]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return x.repeat_interleave(n_rep, dim=1)
    # END SOLUTION


def tile_kv(x: Float[Tensor, "batch kv_heads seq head_dim"], n_rep: int) -> Float[Tensor, "batch heads seq head_dim"]:
    """The wrong order, kept for a control in Part 3: [k0, k1] -> [k0, k1, k0, k1]."""
    return x.repeat(1, n_rep, 1, 1)


# HIDE
if MAIN:
    tests.test_repeat_kv(repeat_kv)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.repeat_interleave(x, n_rep, dim=1)` (or `x.repeat_interleave(n_rep, dim=1)`) repeats each entry along a dimension next to itself. `x.repeat(...)` tiles the whole tensor instead.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Local attention and the mask

A **global** layer lets every position attend to every earlier position. A **local** layer lets it attend only to the most recent `sliding_window` tokens, itself included (512 in Gemma 3 270M).
Local layers are cheaper, and in Gemma 3 five of every six layers are local. The mask says which (query, key) pairs are allowed. Let's look at one before building it: with a window of 3, position 5 may attend to positions 3, 4 and 5:

```
              key 0  1  2  3  4  5
query 5 sees:       .  .  .  X  X  X
```

When we decode with a KV cache, we pass only the new tokens as queries, but the keys include all the cached ones, so the mask isn't square. If 3 tokens are cached and 2 are new, the queries sit at absolute positions 3 and 4, among 5 keys.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `build_causal_attention_mask`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `build_causal_attention_mask(query_length, key_length, sliding_window, device)`, which returns a boolean tensor of shape `(query_length, key_length)` with `True` where attention is allowed.
The queries are the *last* `query_length` of the `key_length` positions, so query $i$ sits at absolute position `key_length - query_length + i`.
Key $j$ is allowed if $j \le$ that position, and, when `sliding_window` is not `None`, also if $j >$ position $-$ `sliding_window` (so the window holds exactly `sliding_window` tokens, the query itself included).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def build_causal_attention_mask(
    query_length: int, key_length: int, sliding_window: int | None = None, device: t.device | None = None
) -> Tensor:
    """True where a query may attend to a key. The queries are the last `query_length` positions."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    query_pos = t.arange(key_length - query_length, key_length, device=device)[:, None]
    key_pos = t.arange(key_length, device=device)[None, :]
    mask = key_pos <= query_pos
    if sliding_window is not None:
        mask = mask & (key_pos > query_pos - sliding_window)
    return mask
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_build_causal_attention_mask(build_causal_attention_mask)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Build the absolute position of every query (`t.arange(key_length - query_length, key_length)[:, None]`) and of every key (`t.arange(key_length)[None, :]`), and compare them with broadcasting. The causal mask is `key_pos <= query_pos`; the window adds `key_pos > query_pos - sliding_window`.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("window of 3, 6 positions (X = allowed):")
for row in build_causal_attention_mask(6, 6, sliding_window=3):
    print("  " + " ".join("X" if allowed else "." for allowed in row.tolist()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The gated MLP

Gemma's MLP has three matrices instead of two. The "gate" and "up" projections both map the vector from width $d$ up to the MLP width, the gate goes through an activation, the two are multiplied together, and a "down" projection maps back to width $d$:

$$
\text{MLP}(x) = W_{\text{down}}\big(\text{act}(W_{\text{gate}}\, x) \odot (W_{\text{up}}\, x)\big)
$$

The multiplication is the point: the gate decides, per coordinate, how much of the "up" signal gets through. Gemma 3 uses the tanh approximation of GELU as its activation (`F.gelu(x, approximate="tanh")`); Gemma 1 used GELU too, and Llama uses SiLU.
The activation is given by `self.act` (set from `cfg.hidden_act`).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `GemmaMLP`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Complete `forward`: the gate goes through `self.act`, the up projection doesn't, and the down projection is applied to their product.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

ACTIVATIONS = {"gelu_tanh": lambda x: F.gelu(x, approximate="tanh"), "silu": F.silu}


class GemmaMLP(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)
        self.act = ACTIVATIONS[cfg.hidden_act]

    def forward(self, x: Float[Tensor, "batch seq hidden"]) -> Float[Tensor, "batch seq hidden"]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_gemma_mlp(GemmaMLP, GemmaConfig)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Attention, with QK-norm and a KV cache

Now we assemble attention. With $H$ query heads, $K$ key/value heads and head size $D$ (in Gemma 3 the head size is chosen freely, and isn't tied to the width: the 270M model has width 640, four heads of size 256):

1. Project the input into queries (`H * D` numbers per position) and keys and values (`K * D` each), and split them into heads.
2. **QK-norm:** apply an RMSNorm over $D$ to each query and each key. This keeps the attention scores from growing without bound, and Gemma 3 relies on it (it replaced the score soft-capping of Gemma 2).
3. Rotate queries and keys with RoPE.
4. If there are cached keys and values from earlier tokens, put the new ones after them. The result is also what we return as the new cache.
5. Repeat each KV head for its group of query heads, take scores $QK^\top \cdot s$ with $s = \text{query\_pre\_attn\_scalar}^{-1/2}$ (for the 270M model that is $1/\sqrt{256}$), apply the mask, softmax in float32, and take the weighted sum of the values.
6. Merge the heads and apply the output projection.

Caching is the reason the new `cos`, `sin` and `mask` are passed in rather than built here: with a cache the tokens being processed sit at positions that depend on how many came before.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `GemmaAttention`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25-30 minutes on this exercise.
> ```

Complete `forward(x, cos, sin, mask, past_kv=None)`.
It takes the input `x` of shape `(batch, seq, hidden)`, the RoPE tables for the `seq` new positions, a boolean mask of shape `(seq, past_len + seq)`, and optionally the cache `past_kv = (keys, values)`, each of shape `(batch, kv_heads, past_len, head_dim)`.
It returns the attention output of shape `(batch, seq, hidden)` and the new cache `(keys, values)` **before** the KV heads are repeated (the cache is the whole point of sharing heads, so it must stay small).
The projections, the norms (`self.q_norm` and `self.k_norm`, which do nothing when QK-norm is switched off), the rotation `self.rotate` (RoPE, or nothing when it is switched off), the head-repeating function `self.expand_kv` and the score scale `self.scale` are set up in `__init__`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class GemmaAttention(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)
        make_norm = lambda: GemmaRMSNorm(self.head_dim, cfg.rms_norm_eps, cfg.norm_offset) if cfg.qk_norm else nn.Identity()
        self.q_norm, self.k_norm = make_norm(), make_norm()
        self.rotate = apply_rope if cfg.use_rope else (lambda x, cos, sin: x)  # the "no RoPE" control in Part 3
        self.expand_kv = repeat_kv if cfg.interleave_kv else tile_kv  # the "wrong order" control in Part 3
        self.scale = cfg.query_pre_attn_scalar**-0.5

    def forward(
        self,
        x: Float[Tensor, "batch seq hidden"],
        cos: Float[Tensor, "seq head_dim"],
        sin: Float[Tensor, "seq head_dim"],
        mask: Tensor,
        past_kv: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Float[Tensor, "batch seq hidden"], tuple[Tensor, Tensor]]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = self.rotate(q, cos, sin), self.rotate(k, cos, sin)
        if past_kv is not None:
            k, v = t.cat([past_kv[0], k], dim=2), t.cat([past_kv[1], v], dim=2)
        present = (k, v)
        n_rep = self.n_heads // self.n_kv_heads
        k, v = self.expand_kv(k, n_rep), self.expand_kv(v, n_rep)
        scores = (q @ k.transpose(-1, -2)) * self.scale
        scores = scores.masked_fill(~mask, float("-inf"))
        probs = scores.float().softmax(dim=-1).to(q.dtype)
        out = (probs @ v).transpose(1, 2).reshape(batch, seq, self.n_heads * self.head_dim)
        return self.o_proj(out), present
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_gemma_attention(GemmaAttention, GemmaConfig, build_rope_cache, build_causal_attention_mask)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

After the projections, `.view(batch, seq, n_heads, head_dim).transpose(1, 2)` gives `(batch, heads, seq, head_dim)`. Order matters: norm, then RoPE, then concatenate with the cache (the cached keys were rotated when they were new; never rotate them again).
Save `(k, v)` for the cache right after the concatenation and before `self.expand_kv`.
</details>

<details>
<summary>Help - my output is right without a cache but wrong with one</summary>

Check the order of the concatenation (`past` first, new tokens last, on the sequence dimension 2), and that you rotate only the *new* keys with the `cos` and `sin` you were given. The test processes 4 tokens, then 2 more, and compares with processing all 6.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

You built the pieces of a Gemma 3 block. RMSNorm rescales without removing the mean, in float32;
RoPE rotates pairs of coordinates (split-half) so that a score depends only on relative position; grouped-query attention shares key/value heads, and the order in which the shared heads are expanded matters; the sliding-window mask makes a layer local; the MLP is gated; and QK-norm keeps attention scores in check.
Each piece passed a test against a hand-worked example, an explicit-loop computation or Hugging Face's own function. In the next part we stack them.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Assemble and Trace the Decoder
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The sandwich of norms

GPT-2's block is `x = x + attn(norm(x))`, then `x = x + mlp(norm(x))`: one norm before each sublayer. Gemma 3 adds a second norm *after* each sublayer, before its output is added to the residual stream. The block looks like a sandwich, with the sublayer as the filling:

```
x = x + post_attn_norm( attn( pre_attn_norm(x) ) )
x = x + post_mlp_norm ( mlp ( pre_mlp_norm (x) ) )
```

The norms *after* a sublayer control how big a vector each sublayer is allowed to write into the stream (their learned scale is what sets it), which keeps the residual stream from growing out of control in a deep model. (You can see this in the picture of the block in Part 1.)

Each of these four norms has its own weights. The model also has one more norm after the last layer, and it ties its output matrix to the token embedding (so the model reads out tokens with the same matrix it used to read them in).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `GemmaDecoderLayer`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Complete `forward(x, cos, sin, mask, past_kv=None)`. It returns the new residual stream and the attention cache. When `sandwich_norms` is off, the post-norms are `nn.Identity()`, so your code doesn't need to know.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class GemmaDecoderLayer(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        make_norm = lambda: GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.norm_offset)
        self.attn, self.mlp = GemmaAttention(cfg), GemmaMLP(cfg)
        self.pre_attn_norm, self.pre_mlp_norm = make_norm(), make_norm()
        self.post_attn_norm = make_norm() if cfg.sandwich_norms else nn.Identity()
        self.post_mlp_norm = make_norm() if cfg.sandwich_norms else nn.Identity()

    def forward(
        self,
        x: Float[Tensor, "batch seq hidden"],
        cos: Float[Tensor, "seq head_dim"],
        sin: Float[Tensor, "seq head_dim"],
        mask: Tensor,
        past_kv: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Float[Tensor, "batch seq hidden"], tuple[Tensor, Tensor]]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        attended, present = self.attn(self.pre_attn_norm(x), cos, sin, mask, past_kv)
        x = x + self.post_attn_norm(attended)
        x = x + self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))
        return x, present
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_gemma_decoder_layer(GemmaDecoderLayer, GemmaConfig, build_rope_cache, build_causal_attention_mask)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Embeddings, scaled

Gemma multiplies the token embeddings by $\sqrt{d}$ (for $d = 640$ that's 25.3). Why? The output matrix is tied to the embedding, and its entries must be small enough to give sensible logits (each logit is a dot product with a $d$-dimensional vector).
Entries that small make the embeddings tiny next to the rest of the residual stream, so Gemma scales them up when it reads them in. Leave the scale out and the model still runs, but every layer receives a stream that is $\sqrt{d}$ times too small.

One implementation detail matters when we run in bfloat16: Hugging Face first rounds the scale to the weight's dtype, and then multiplies. $\sqrt{640} = 25.298$ is rounded to 25.25 in bfloat16. If you multiply by the float32 scale instead, your bfloat16 numbers differ from theirs.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ScaledEmbedding`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Complete `forward`: look up the embeddings (`super().forward(input_ids)`), then multiply by `self.scale` converted to the weight's dtype: `t.tensor(self.scale).to(self.weight.dtype)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class ScaledEmbedding(nn.Embedding):
    def __init__(self, cfg: GemmaConfig):
        super().__init__(cfg.vocab_size, cfg.hidden_size)
        self.scale = cfg.hidden_size**0.5 if cfg.scale_embeddings else 1.0

    def forward(self, input_ids: Int[Tensor, "batch seq"]) -> Float[Tensor, "batch seq hidden"]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        return super().forward(input_ids) * t.tensor(self.scale).to(self.weight.dtype)
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_scaled_embedding(ScaledEmbedding, GemmaConfig)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The full model

The model has to do the bookkeeping that no single layer can:

- **Two RoPE bases.** Local layers rotate with `rope_local_theta`, global layers with `rope_theta`. Build one `(cos, sin)` table for each, once per forward pass, and give each layer the one for its type.
- **Two masks.** Local layers use a sliding-window mask, global layers a plain causal one.
- **Positions with a cache.** If the cache holds `past_len` tokens, the new tokens sit at positions `past_len`, `past_len + 1`, ... (the cache's length is the second-to-last dimension of any layer's cached keys).
- **Layer types.** `cfg.layer_types[i]` says whether layer `i` is local or global. Gemma 3's 5:1 pattern is `five_to_one(n_layers)`: layers 0-4 local, layer 5 global, and so on.

The embedding and the output matrix are tied: `lm_head` is a linear layer whose weight *is* the embedding's weight (set up in `__init__`).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `GemmaForCausalLM`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Complete `forward(input_ids, past_key_values=None)`. It returns `(logits, new_cache)`, where `logits` has shape `(batch, seq, vocab)` and `new_cache` is a list with one `(keys, values)` pair per layer. `past_key_values` is `None` or such a list.
Hint: compute everything on `input_ids.device`, and cast `cos` and `sin` to the residual stream's dtype before passing them in (the tables are built in float32, and a bfloat16 model must not be handed float32 tables).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class GemmaForCausalLM(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = ScaledEmbedding(cfg)
        self.blocks = nn.ModuleList(GemmaDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.final_norm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.norm_offset)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # tied

    def forward(
        self, input_ids: Int[Tensor, "batch seq"], past_key_values: list[tuple[Tensor, Tensor]] | None = None
    ) -> tuple[Float[Tensor, "batch seq vocab"], list[tuple[Tensor, Tensor]]]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        cfg = self.cfg
        seq = input_ids.shape[1]
        past_len = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        positions = t.arange(past_len, past_len + seq, device=input_ids.device)
        tables = {
            LOCAL: build_rope_cache(positions, cfg.head_dim, cfg.rope_local_theta),
            GLOBAL: build_rope_cache(positions, cfg.head_dim, cfg.rope_theta),
        }
        masks = {
            LOCAL: build_causal_attention_mask(seq, past_len + seq, cfg.sliding_window, input_ids.device),
            GLOBAL: build_causal_attention_mask(seq, past_len + seq, None, input_ids.device),
        }
        x = self.embed(input_ids)
        new_cache = []
        for i, block in enumerate(self.blocks):
            kind = cfg.layer_types[i]
            cos, sin = (table.to(x.dtype) for table in tables[kind])
            x, present = block(x, cos, sin, masks[kind], None if past_key_values is None else past_key_values[i])
            new_cache.append(present)
        return self.lm_head(self.final_norm(x)), new_cache
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_gemma_for_causal_lm(GemmaForCausalLM, GemmaConfig)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Build the tables and masks as dictionaries keyed by `LOCAL` and `GLOBAL`, outside the loop, and look them up with `cfg.layer_types[i]` inside it. Each layer returns `(x, present)`; collect the `present`s in a list.
</details>

<details>
<summary>Help - the test says my cached logits differ from the full ones</summary>

Check that you pass the cache's own length as the first position (`past_len`), that the masks have `past_len + seq` columns, and that you hand each layer its *own* entry of `past_key_values`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The test just ran two checks that tell you the whole model is wired right.
It compares your logits with those of Hugging Face's Gemma 3, built at a tiny size from random weights: six layers in the 5:1 pattern, with a window of 4 so that local and global layers really differ.
And it checks that decoding in two chunks, or one token at a time, with the KV cache gives the logits of decoding everything at once.

## Recording the residual stream

To find a bug we need to look *inside* the model, at what each stage produces.
We'll record the residual stream at five kinds of place, in order: the (scaled) embedding output `embed`, the output of each layer `layer_0`, `layer_1`, ..., the output of the final norm `final_norm`, and the logits.
PyTorch's forward hooks do this without changing the model: `module.register_forward_hook(fn)` calls `fn(module, inputs, output)` after the module runs, and returns a handle you can `.remove()`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `capture_gemma_trace`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `capture_gemma_trace(model, input_ids)`, which runs the model once and returns a dict from stage name to a detached tensor, in the order `embed`, `layer_0`, ..., `layer_{n-1}`, `final_norm`, `logits`.
A decoder layer returns a pair `(x, cache)`; the stage is `x`. Remove every hook before returning, even if the forward pass fails (a hook left behind on a module will quietly slow down and change every later use of it).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def stage_names(n_layers: int) -> list[str]:
    return ["embed", *[f"layer_{i}" for i in range(n_layers)], "final_norm", "logits"]


def capture_gemma_trace(model: GemmaForCausalLM, input_ids: Int[Tensor, "batch seq"]) -> dict[str, Tensor]:
    """The residual stream at every stage of one forward pass: embed, each layer, final_norm, logits."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    trace: dict[str, Tensor] = {}
    handles = [model.embed.register_forward_hook(lambda module, inputs, output: trace.__setitem__("embed", output.detach()))]
    for i, block in enumerate(model.blocks):
        handles.append(block.register_forward_hook(lambda module, inputs, output, i=i: trace.__setitem__(f"layer_{i}", output[0].detach())))
    handles.append(model.final_norm.register_forward_hook(lambda module, inputs, output: trace.__setitem__("final_norm", output.detach())))
    handles.append(model.lm_head.register_forward_hook(lambda module, inputs, output: trace.__setitem__("logits", output.detach())))
    try:
        model(input_ids)
    finally:
        for handle in handles:
            handle.remove()
    return trace
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_capture_gemma_trace(capture_gemma_trace, GemmaForCausalLM, GemmaConfig)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`lambda module, inputs, output, i=i: ...` captures the loop variable `i` by value; without `i=i` every hook would write to the last layer's name. Store `output.detach()` in a dict. For a decoder layer `output` is `(x, present)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `compare_gemma_traces`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `compare_gemma_traces(trace, reference)`, which returns, for every stage, the **relative error** `max |trace - reference| / max |reference|`, computed in float32. Why relative?
A residual stream's size changes from stage to stage (in the real model it grows by a factor of a thousand or so through the layers), and an absolute error of 0.01 means something very different on a stream of size 1 and one of size 50,000.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def compare_gemma_traces(trace: dict[str, Tensor], reference: dict[str, Tensor]) -> dict[str, float]:
    """For each stage in `trace`: the largest absolute difference from `reference`, divided by the reference's largest absolute value."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    errors = {}
    for stage, value in trace.items():
        ref = reference[stage].float()
        errors[stage] = ((value.float() - ref).abs().max() / ref.abs().max()).item()
    return errors
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_compare_gemma_traces(compare_gemma_traces)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A tiny Gemma to trace

Let's build the model we'll break in Part 3: two layers, width 16, four query heads over two key/value heads, a vocabulary of 31 tokens, seed 5101. Layer 0 is local with a window of 4, and layer 1 is global (so even this model has one of each).
Its weights are random, so it has no language ability. That's fine. We want a model where every convention changes the numbers, and which is small enough to trace by eye.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

tiny_config = GemmaConfig(
    vocab_size=31,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    layer_types=[LOCAL, GLOBAL],
    sliding_window=4,
    query_pre_attn_scalar=8.0,
)


def make_tiny_gemma(cfg: GemmaConfig = tiny_config, seed: int = 5101) -> GemmaForCausalLM:
    """A random model: every weight (norm scales included) drawn from a normal with standard deviation 0.4."""
    generator = t.Generator().manual_seed(seed)
    model = GemmaForCausalLM(cfg).eval()
    with t.no_grad():
        for param in model.parameters():
            param.copy_(0.4 * t.randn(param.shape, generator=generator))
    return model


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tiny_model = make_tiny_gemma()
tiny_ids = t.randint(0, tiny_config.vocab_size, (4, 12), generator=t.Generator().manual_seed(5101))
with t.no_grad():
    tiny_trace = capture_gemma_trace(tiny_model, tiny_ids)
print(f"{'stage':<11}{'shape':<16}{'rms':>8}")
for stage, value in tiny_trace.items():
    print(f"{stage:<11}{str(tuple(value.shape)):<16}{value.pow(2).mean().sqrt().item():>8.2f}")
with t.no_grad():
    print("\nlast-position top-1 token ids:", tiny_trace["logits"][:, -1].argmax(-1).tolist())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">stage      shape                rms
embed      (4, 12, 16)         1.49
layer_0    (4, 12, 16)         2.06
layer_1    (4, 12, 16)         2.59
final_norm (4, 12, 16)         1.19
logits     (4, 12, 31)         1.91

last-position top-1 token ids: [4, 27, 16, 23]</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The stream's root mean square starts at 1.49 after the (scaled) embedding, grows to 2.06 after layer 0 and 2.59 after layer 1, because each layer adds to it, and the final norm brings it back to 1.19. The logits have an RMS of 1.91.
In the real model the growth is far bigger, which is why we compare stages by *relative* error. The top-1 token ids at the last position (4, 27, 16 and 23 for the four rows) mean nothing: the weights are random.
We keep them to compare against the broken variants, which will change them.
</details>

## Summary of 2️⃣

You assembled the decoder layer (norm, sublayer, norm, add, twice), the scaled and tied embedding, and the full model with its two RoPE bases, two masks and a per-layer list of local and global layers.
The model matches Hugging Face's Gemma 3 at a tiny size, and decoding with a KV cache gives exactly the logits of decoding all at once.
With forward hooks you can now record the stream at every stage and measure how far one model is from another, stage by stage. Part 3 uses that to find bugs.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Controls on a Tiny Model
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Breaking a model on purpose

Your tiny model is right: it matches Hugging Face's. How do we know that each convention we spent Part 1 on was *worth* getting right? We break them one at a time, and look at what changes.
This is a **control**: a deliberately wrong version that should fail, run next to the right one, on the same axes. Five controls, one per convention:

| Control | What we change |
|---|---|
| no embedding scale | don't multiply embeddings by $\sqrt{d}$ |
| no RoPE | don't rotate queries and keys |
| wrong GQA order | tile the KV heads (`[k0, k1, k0, k1]`) instead of repeating them (`[k0, k0, k1, k1]`) |
| no QK-norm | skip the norm on queries and keys |
| no sliding window | let the local layers attend to everything before them |

Each is a one-line change of `GemmaConfig`, and the model class you wrote already knows how to build each variant. We keep the weights the same as the intact model's, so that any difference between the two comes from the convention alone.

The question each control asks is: **at which stage does the trace first leave the intact model's?** Compare the intact model's trace with each variant's by relative error. The first stage whose error exceeds a small tolerance (we use $10^{-3}$) is where the convention first acts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

CONTROLS: dict[str, dict] = {
    "no embedding scale": {"scale_embeddings": False},
    "no RoPE": {"use_rope": False},
    "wrong GQA order": {"interleave_kv": False},
    "no QK-norm": {"qk_norm": False},
    "no sliding window": {"sliding_window": 10**9},  # a window longer than any text: every layer attends to everything
}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `first_divergent_stage`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `first_divergent_stage(errors, tol)`, which takes the dict from `compare_gemma_traces` (stages in order) and returns the name of the first stage whose error is larger than `tol`, or `None` if there is none.
The first one, even if a later stage looks fine again: a stream can recover (a norm can shrink a large error), but the damage was done where it started.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def first_divergent_stage(errors: dict[str, float], tol: float = 1e-3) -> str | None:
    """The first stage (in dict order) with an error above `tol`, or None."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return next((stage for stage, error in errors.items() if error > tol), None)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_first_divergent_stage(first_divergent_stage)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `run_architecture_controls`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `run_architecture_controls(model, input_ids, reference_trace=None, controls=CONTROLS, tol=1e-3)`. For each control:

1. Build a model from `replace(model.cfg, **changes)` (a config with the one change), in the same dtype as `model`, and copy `model`'s weights into it with `load_state_dict(model.state_dict(), strict=False)` (`strict=False` because, for instance, the no-QK-norm model has no QK-norm weights to receive).
2. Record its trace and compare it with the reference with `compare_gemma_traces`.

The reference is `reference_trace` if one is given (in Part 4 it's Hugging Face's), and otherwise the trace of `model` itself.
Return a dict from control name to a dict with `errors` (the per-stage relative errors), `first_stage` (from `first_divergent_stage`) and `final_logit_error` (the largest absolute difference between the variant's logits and the reference's).
Don't modify `model`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.inference_mode()
def run_architecture_controls(
    model: GemmaForCausalLM,
    input_ids: Int[Tensor, "batch seq"],
    reference_trace: dict[str, Tensor] | None = None,
    controls: dict[str, dict] = CONTROLS,
    tol: float = 1e-3,
) -> dict[str, dict]:
    """Break one convention at a time and report, for each, the per-stage error, the first stage it shows up and the logit error."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    reference = reference_trace if reference_trace is not None else capture_gemma_trace(model, input_ids)
    param = next(model.parameters())
    results = {}
    for name, changes in controls.items():
        variant = GemmaForCausalLM(replace(model.cfg, **changes)).to(device=param.device, dtype=param.dtype).eval()
        variant.load_state_dict(model.state_dict(), strict=False)
        trace = capture_gemma_trace(variant, input_ids)
        errors = compare_gemma_traces(trace, reference)
        results[name] = {
            "errors": errors,
            "first_stage": first_divergent_stage(errors, tol),
            "final_logit_error": (trace["logits"].float() - reference["logits"].float()).abs().max().item(),
        }
        del variant
    return results
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_run_architecture_controls(run_architecture_controls, GemmaForCausalLM, GemmaConfig, CONTROLS)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`GemmaForCausalLM(replace(model.cfg, **changes))` builds the variant; `.to(device=..., dtype=...)` matches it to `model`. `capture_gemma_trace(variant, input_ids)` and `compare_gemma_traces(trace, reference)` do the rest.
The final logit error is `(trace["logits"] - reference["logits"]).abs().max()`.
</details>

<details>
<summary>Help - the "no QK-norm" model complains about missing keys</summary>

Pass `strict=False` to `load_state_dict`. With it, weights the variant doesn't have (the QK-norm scales) are skipped.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** for each of the five controls, at which stage does the trace first diverge from the intact tiny model's: `embed`, `layer_0`, `layer_1`, or never? And which control changes the final logits the most?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tiny_controls = run_architecture_controls(tiny_model, tiny_ids)
print(f"{'control':<22}{'first stage':<13}{'final logit error':>18}")
for name, result in tiny_controls.items():
    print(f"{name:<22}{str(result['first_stage']):<13}{result['final_logit_error']:>18.3f}")
print(f"\nlogits of the intact model have standard deviation {tiny_trace['logits'].std().item():.2f}")
print(f"\nrelative error at each stage:\n{'control':<22}" + "".join(f"{stage:>11}" for stage in tiny_trace))
for name, result in tiny_controls.items():
    print(f"{name:<22}" + "".join(f"{error:>11.2g}" for error in result["errors"].values()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">control               first stage   final logit error
no embedding scale    embed                     8.534
no RoPE               layer_0                   2.607
wrong GQA order       layer_0                   6.708
no QK-norm            layer_0                   5.808
no sliding window     layer_0                   5.122

logits of the intact model have standard deviation 1.91

relative error at each stage:
control                     embed    layer_0    layer_1 final_norm     logits
no embedding scale           0.75       0.94       0.88        1.2        1.3
no RoPE                         0       0.22        0.3       0.42       0.39
wrong GQA order                 0       0.91        1.2        1.4          1
no QK-norm                      0       0.87        0.9        1.2       0.88
no sliding window               0       0.72       0.76        0.9       0.78</pre>

</details>

Now the same thing as a picture. Each line is one control; the horizontal axis is the stage, the vertical axis the relative error (log scale). A control whose error is exactly zero at a stage sits at the bottom of the plot.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">passage A: 600 tokens
your model vs Hugging Face on the passage: relative error at most 1.4e-06 at any stage, largest logit difference 5.0e-05

control               first stage   final logit error
no embedding scale    embed                    178.86
no RoPE               layer_0                   27.07
no QK-norm            layer_0                   34.48
no sliding window     layer_0                   15.46

relative error at some stages:
                              embed    layer_0    layer_5   layer_11   layer_17 final_norm     logits
your model                        0    1.6e-07    4.6e-08    7.9e-08    3.5e-07    8.6e-07    1.4e-06
no embedding scale             0.96       0.94       0.96       0.93       0.78         11        5.2
no RoPE                           0       0.12       0.72       0.85       0.42       0.84       0.78
no QK-norm                        0       0.58       0.74        0.9       0.97        1.1          1
no sliding window                 0     0.0045       0.03      0.013      0.097       0.38       0.45</pre>

</details>

The same numbers as a picture, one line per model, with the stages along the horizontal axis.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_divergence(
    {name: result["errors"] for name, result in tiny_controls.items()},
    title="Tiny model: how far each broken variant is from the intact model",
    ylabel="relative error vs the intact model",
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tiny_controls.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Every control changes the logits by more than the logits' own spread (a standard deviation of 1.91): by 8.5 without the embedding scale, 6.7 with the wrong GQA order, 5.8 without QK-norm, 5.1 without the window and 2.6 without RoPE.
The first stage that leaves the floor is `embed` for the embedding scale (relative error 0.75 there, because the embedding is simply 4 times too small), and `layer_0` for the other four, because that's the first stage that uses them (the embedding stage doesn't depend on them, and its error is exactly zero).
In `layer_0` the relative errors are 0.91 for the GQA order, 0.87 for QK-norm, 0.72 for the window and 0.22 for RoPE: on this model with 12 tokens, giving up RoPE is the mildest of the five, though it still moves the logits.
We didn't test why; the tiny model's random weights make us wary of reading much into the ranking.

Two things carry over to the real model. A bug that's in a layer shows up at that layer, so the first stage over tolerance tells you where to look. And "mildest" is not "harmless": all five lines sit far above the tolerance line.
</details>

## Summary of 3️⃣

Every convention you built changes the model's output, and each first acts where you'd expect: the embedding scale at the embedding, the others in the first layer (the first stage that uses them).
You can read a bug's identity off the first stage where a trace diverges, which is the tool you'll use on the real model next.
Not every convention matters equally, though: the controls differ by orders of magnitude in how much they change the logits, which tells you how loud each mistake would be in a model that nearly works.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Real Weights
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Loading Google's weights into your model

Everything so far used random weights. A checkpoint is a dictionary from parameter names to tensors, and the names are whatever the authors' code called its modules.
Hugging Face calls the first layer's query projection `model.layers.0.self_attn.q_proj.weight`; your model calls it `blocks.0.attn.q_proj.weight`.
To load a checkpoint into your own architecture, you need three things: a rule that maps names, a check that every weight of your model received a value and every tensor in the checkpoint went somewhere, and a conversion of dtypes (the checkpoint is stored in bfloat16, and we compute in float32).

The check is not a formality. `load_state_dict(strict=False)` silently skips anything that doesn't match, so a model with a misspelled key *runs*, with randomly initialised weights in the place of the ones you forgot.
Silent partial loads are the classic way for a "from scratch" reimplementation to produce fluent-looking nonsense.

Here are the checkpoint's parameter names for the first layer, and the ones that aren't in a layer:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

GEMMA_REVISION = "9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1"
hf_tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-270m", revision=GEMMA_REVISION)
hf_gemma = AutoModelForCausalLM.from_pretrained("google/gemma-3-270m", revision=GEMMA_REVISION, dtype=t.float32).eval()
hf_state = hf_gemma.state_dict()
print(f"{len(hf_state)} tensors in the state dict, {sum(p.numel() for p in hf_gemma.parameters()) / 1e6:.0f}M parameters")
for key, value in hf_state.items():
    if ".layers." not in key or ".layers.0." in key:
        print(f"  {key:<56}{tuple(value.shape)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `hf_to_local_key`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `hf_to_local_key(key, sandwich_norms=True)`, which turns a Hugging Face parameter name into the name in your model. The renames are:

| Hugging Face | yours |
|---|---|
| `model.embed_tokens` | `embed` |
| `model.layers.N` | `blocks.N` |
| `self_attn` | `attn` |
| `input_layernorm` | `pre_attn_norm` |
| `post_attention_layernorm` | `post_attn_norm` |
| `pre_feedforward_layernorm` | `pre_mlp_norm` |
| `post_feedforward_layernorm` | `post_mlp_norm` |
| `model.norm` | `final_norm` |

Everything else (`q_proj`, `q_norm`, `gate_proj`, ...) is the same. One trap, which is why the function has an argument: in a Llama, which has no sandwich norms, the name `post_attention_layernorm` is the norm **before the MLP**. With `sandwich_norms=False`, map it to `pre_mlp_norm`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def hf_to_local_key(key: str, sandwich_norms: bool = True) -> str:
    """The name of a Hugging Face parameter in our model."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    renames = {
        "model.embed_tokens": "embed",
        "model.layers.": "blocks.",
        "self_attn": "attn",
        "input_layernorm": "pre_attn_norm",
        "post_attention_layernorm": "post_attn_norm" if sandwich_norms else "pre_mlp_norm",
        "pre_feedforward_layernorm": "pre_mlp_norm",
        "post_feedforward_layernorm": "post_mlp_norm",
        "model.norm": "final_norm",
    }
    for old, new in renames.items():
        key = key.replace(old, new)
    return key
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_hf_to_local_key(hf_to_local_key)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A table of `(old, new)` substring replacements applied in turn does it. Mind the trailing dot in `model.layers.`, and that `model.norm` must not match inside another name.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `load_gemma3_weights`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `load_gemma3_weights(model, state_dict)`. Map every key with `hf_to_local_key(key, model.cfg.sandwich_norms)`, skipping `lm_head.weight` (it is tied to the embedding, so the embedding already carries it).
Before loading, **check** that the mapped keys are exactly the keys of your model's parameters (again without `lm_head.weight`), and raise a `KeyError` that names the missing and the unexpected keys if not.
Then load with `model.load_state_dict(mapped, strict=False)`, which copies the values into the model's own dtype.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def load_gemma3_weights(model: GemmaForCausalLM, state_dict: dict[str, Tensor]) -> None:
    """Copy a Hugging Face Gemma 3 (or Llama) checkpoint into `model`, refusing to continue if any weight is left over or left out."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mapped = {
        hf_to_local_key(key, model.cfg.sandwich_norms): value for key, value in state_dict.items() if key != "lm_head.weight"
    }
    expected = {key for key in model.state_dict() if key != "lm_head.weight"}
    missing, unexpected = sorted(expected - mapped.keys()), sorted(mapped.keys() - expected)
    if missing or unexpected:
        raise KeyError(f"checkpoint does not fit the model. Missing: {missing[:5]}. Unexpected: {unexpected[:5]}")
    model.load_state_dict(mapped, strict=False)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_load_gemma3_weights(load_gemma3_weights, GemmaForCausalLM, GemmaConfig)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Compare sets: `set(model.state_dict())` minus `{"lm_head.weight"}` on one side, `mapped.keys()` on the other. Both differences should be empty.
</details>

## Parity: the same logits, at every stage

Now the real check. `gemma3_parity` runs your model and Hugging Face's on the same tokens, records every stage of both, and reports how far apart they are.
Hugging Face's trace comes from `utils.capture_hf_trace`, which hooks their model at the same stages (embedding, each layer, final norm, logits) and returns a dict with the same names as yours.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `gemma3_parity`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `gemma3_parity(model, hf_model, input_ids)`, which returns a dict with `stage_errors` (the relative error at each stage, from `compare_gemma_traces`), `max_logit_error` (the largest absolute difference between the two models' logits, over every position) and `top1_agreement` (the fraction of positions where both models' top-1 token is the same).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.inference_mode()
def gemma3_parity(model: GemmaForCausalLM, hf_model: nn.Module, input_ids: Int[Tensor, "batch seq"]) -> dict:
    """Stage-by-stage agreement between your model and Hugging Face's on the same tokens."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    reference = utils.capture_hf_trace(hf_model, input_ids)
    trace = capture_gemma_trace(model, input_ids)
    mine, theirs = trace["logits"].float(), reference["logits"].float()
    return {
        "stage_errors": compare_gemma_traces(trace, reference),
        "max_logit_error": (mine - theirs).abs().max().item(),
        "top1_agreement": (mine.argmax(-1) == theirs.argmax(-1)).float().mean().item(),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_gemma3_parity(gemma3_parity, GemmaForCausalLM, GemmaConfig)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`utils.capture_hf_trace(hf_model, input_ids)` and `capture_gemma_trace(model, input_ids)` return dicts with the same stage names. `compare_gemma_traces` gives the stage errors; the logits are `trace["logits"]` and `reference["logits"]`.
</details>

Now load the real weights into your model and run it. We use the prompt from the start of the lesson.

**Make a prediction first:** the logits of your model and Hugging Face's, in float32, will agree to within about 1e-6, 1e-4 or 1e-2? (The logits themselves are of size 10 to 30.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

gemma = GemmaForCausalLM(gemma3_270m_config).eval()
load_gemma3_weights(gemma, hf_state)
prompt_ids = hf_tokenizer("The capital of France is", return_tensors="pt").input_ids
print("tokens:", [hf_tokenizer.decode(i) for i in prompt_ids[0]])
report = gemma3_parity(gemma, hf_gemma, prompt_ids)
with t.inference_mode():
    mine_logits = gemma(prompt_ids)[0][0, -1]
    theirs_logits = hf_gemma(prompt_ids).logits[0, -1]
print(f"your model's next token:  {hf_tokenizer.decode(mine_logits.argmax())!r}")
print(f"Hugging Face's next token: {hf_tokenizer.decode(theirs_logits.argmax())!r}")
print(f"largest logit difference, over all positions: {report['max_logit_error']:.1e}   (largest logit: {mine_logits.abs().max().item():.1f})")
print(f"top-1 agreement over positions: {report['top1_agreement']:.0%}")
print(f"largest relative stage error: {max(report['stage_errors'].values()):.1e}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">tokens: ['&lt;bos&gt;', 'The', ' capital', ' of', ' France', ' is']
your model's next token:  ' Paris'
Hugging Face's next token: ' Paris'
largest logit difference, over all positions: 2.0e-05   (largest logit: 21.4)
top-1 agreement over positions: 100%
largest relative stage error: 9.0e-07</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Your model and Hugging Face's pick the same next token, `' Paris'`, and agree at every one of the six positions. The largest difference between their logits is **2.0e-5**, on logits as large as 21.4, a relative difference of about 1e-6.
So the answer to the prediction is "about 1e-4" at most: 2e-5 is 5 times below 1e-4 and 20 times above 1e-6. The largest relative error at any stage is 9.0e-7.
Float32 numbers carry about 7 significant digits, so this is the size of rounding error you'd expect from adding the same numbers in a slightly different order, which is the only thing that differs:
Hugging Face's attention runs through PyTorch's fused attention kernel by default and yours through explicit matrix products.
(We didn't test that explanation by swapping kernels.) The embedding stage matches exactly (error 0), since it's a table lookup and a multiplication.
</details>

## The divergence trace

One prompt of five tokens is a thin test. The local layers only differ from global ones beyond their window, which is 512 tokens, and many mistakes only show once the sequence is long.
So for our signature result we use a **600-token passage** (a short piece of prose that ships with the lesson), long enough that the window really bites. We run your model and Hugging Face's on it, and record every stage.
Then we break four of the five conventions in your model, one at a time, and measure each variant against **Hugging Face's** trace.

If everything is right, your model's error against Hugging Face's should be flat, at float32 rounding error, across all 20 stages. The broken variants should leave that floor at the stage where their convention first acts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

passage_a = (section_dir / "passage_a.txt").read_text()
passage_a_ids = hf_tokenizer(passage_a, return_tensors="pt").input_ids[:, :600]
print(f"passage A: {passage_a_ids.shape[1]} tokens")

with t.inference_mode():
    parity_a = gemma3_parity(gemma, hf_gemma, passage_a_ids)
    reference_a = utils.capture_hf_trace(hf_gemma, passage_a_ids)
    four = {name: CONTROLS[name] for name in ["no embedding scale", "no RoPE", "no QK-norm", "no sliding window"]}
    real_controls = run_architecture_controls(gemma, passage_a_ids, reference_trace=reference_a, controls=four)
print(f"your model vs Hugging Face on the passage: relative error at most {max(parity_a['stage_errors'].values()):.1e} at any stage, "
      f"largest logit difference {parity_a['max_logit_error']:.1e}")
print(f"\n{'control':<22}{'first stage':<13}{'final logit error':>18}")
for name, result in real_controls.items():
    print(f"{name:<22}{str(result['first_stage']):<13}{result['final_logit_error']:>18.2f}")
shown = ["embed", "layer_0", "layer_5", "layer_11", "layer_17", "final_norm", "logits"]
print(f"\nrelative error at some stages:\n{'':<24}" + "".join(f"{stage:>11}" for stage in shown))
for name, errors in ({"your model": parity_a["stage_errors"]} | {name: result["errors"] for name, result in real_controls.items()}).items():
    print(f"{name:<24}" + "".join(f"{errors[stage]:>11.2g}" for stage in shown))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">passage A: 600 tokens
your model vs Hugging Face on the passage: relative error at most 1.4e-06 at any stage, largest logit difference 5.0e-05

control               first stage   final logit error
no embedding scale    embed                    178.86
no RoPE               layer_0                   27.07
no QK-norm            layer_0                   34.48
no sliding window     layer_0                   15.46

relative error at some stages:
                              embed    layer_0    layer_5   layer_11   layer_17 final_norm     logits
your model                        0    1.6e-07    4.6e-08    7.9e-08    3.5e-07    8.6e-07    1.4e-06
no embedding scale             0.96       0.94       0.96       0.93       0.78         11        5.2
no RoPE                           0       0.12       0.72       0.85       0.42       0.84       0.78
no QK-norm                        0       0.58       0.74        0.9       0.97        1.1          1
no sliding window                 0     0.0045       0.03      0.013      0.097       0.38       0.45</pre>

</details>

The same numbers as a picture, one line per model, with the stages along the horizontal axis.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_divergence(
    {"your model (no changes)": parity_a["stage_errors"]} | {name: result["errors"] for name, result in real_controls.items()},
    title="Gemma 3 270M on a 600-token passage: your model and four broken variants, against Hugging Face",
    ylabel="relative error vs Hugging Face",
    baseline="your model (no changes)",
)
del reference_a

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/divergence_trace.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**Your model sits on a floor.** Its relative error against Hugging Face's is 1.6e-7 after layer 0 and creeps up to 1.4e-6 at the logits, so rounding error accumulates slowly through 18 layers and a 262,144-way output.
Every line is on a log axis, so the broken variants are not a little worse than this floor: they're 4 to 7 orders of magnitude above it.

**Each broken variant leaves the floor at its own stage.** Without the embedding scale (blue) the very first stage is wrong, with a relative error of 0.96 (the embedding is 25 times too small), and the final logits are off by up to 179.
Without RoPE (orange) the embedding is exact and layer 0 is already off by 0.12, with logits off by 27. Without QK-norm (green) layer 0 is off by 0.58 and the logits by 34.
Without the sliding window (red) layer 0 is off by only 0.0045, about 25 times less than RoPE's first error and still 4 orders of magnitude over the floor, because the window can only change positions beyond the 512th, which are 88 of the 600; it grows through the layers to 0.45 at the logits, which are off by 15.

**How to read it.** The first stage above the dotted tolerance line is where a bug has to be.
For the first three variants that is layer 0 or earlier; for the window it is also layer 0, but the size of the error says it's a quieter bug, the kind that parity on a 15-token prompt would never have caught. That's why we used a long passage.
We left the wrong-GQA-order control out here; Part 3's table has it. The red line even comes down a little between layers 5 and 11 before rising again; we didn't look into why.
</details>

## Try it yourself: generate text

Your model can now do what a language model is for. This cell generates text greedily with your model, using the KV cache (the prompt goes in once, then each new token alone), and compares it, token by token, with Hugging Face's `generate`.
Change the prompt, or the number of new tokens, and see whether the two stay in step.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.inference_mode()
def generate(model: GemmaForCausalLM, input_ids: Int[Tensor, "1 seq"], n_new: int) -> list[int]:
    """Greedy decoding with a KV cache: run the prompt once, then feed back one token at a time."""
    logits, cache = model(input_ids)
    new_tokens = []
    for _ in range(n_new):
        next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
        new_tokens.append(next_token.item())
        logits, cache = model(next_token, cache)
    return new_tokens


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_prompt = "The three primary colours are"  # try your own
n_new = 20
ids = hf_tokenizer(my_prompt, return_tensors="pt").input_ids
mine = generate(gemma, ids, n_new)
with t.inference_mode():
    theirs = hf_gemma.generate(ids, max_new_tokens=n_new, do_sample=False)[0, ids.shape[1] :].tolist()
print("yours:        ", repr(hf_tokenizer.decode(mine)))
print("Hugging Face: ", repr(hf_tokenizer.decode(theirs)))
mismatches = [i for i, (a, b) in enumerate(zip(mine, theirs)) if a != b]
print(f"tokens in agreement: {n_new - len(mismatches)} of {n_new}" + (f" (first difference at token {mismatches[0]})" if mismatches else ""))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">yours:         ' red, blue and yellow.\n\nThe three primary colours are red, blue and yellow.\n\nThe'
Hugging Face:  ' red, blue and yellow.\n\nThe three primary colours are red, blue and yellow.\n\nThe'
tokens in agreement: 20 of 20</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

All 20 generated tokens agree: your model, with its cache, produces the same continuation as Hugging Face's `generate`.
(A small model often repeats itself, as this one does, and that makes agreement easy; try a prompt with a less predictable continuation.) Greedy decoding turns tiny logit differences into different words only when the top two logits are within the error, about 2e-5 here, so a disagreement would be rare even with a small bug, and it's the logits, not the text, that carry the evidence.
</details>

## Summary of 4️⃣

You loaded Google's Gemma 3 270M into about 200 lines of your own code and checked it against Hugging Face at every stage of a 600-token passage: the error sits at float32 rounding error at every stage, while each broken convention leaves that floor where it first acts.
The loader refuses partial loads, which is what makes "it matches" mean something. The same model, KV cache included, generates the same text as Hugging Face's.
That's what the lesson set out to show; the quiz asks whether your picture of these conventions is good enough to predict what happens when we change them in ways you haven't run.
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
You've built Gemma 3, broken it five ways on a tiny model, and matched the real 270M checkpoint stage by stage. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing. There are 20 points in total. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson.
In your runs: on `"The capital of France is"` your model and Hugging Face's differ by at most 2.0e-5 in their logits; the four broken variants of the real model on the 600-token passage are listed in Part 4; and on the tiny model the wrong-GQA-order control changes the final logits by 6.7.
Counts of top-1 predictions below are over the last 100 positions of a 600-token passage. A count out of 100 has sampling noise of its own: Go deeper:
[0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A new prompt &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4, `gemma3_parity` compared your model's logits with Hugging Face's on `"The capital of France is"`.

**This question changes.** The prompt: a new 20-token sentence (BOS included). Everything else stays: float32, the same weights.

```diff
- prompt_ids = hf_tokenizer("The capital of France is", return_tensors="pt").input_ids
+ prompt_ids = hf_tokenizer("My grandmother taught me to bake bread on Sunday mornings in her small kitchen by the sea every week", return_tensors="pt").input_ids
```

**What is the largest difference between your logits and Hugging Face's, over all 20 positions?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 1e-4 | 1e-4 to 1e-3 | 1e-3 to 1e-2 | 1e-2 to 0.1 | 0.1 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. bfloat16 &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** You ran your model in float32 and it matched Hugging Face's float32 model to rounding error.

**This question changes.** Your model runs in bfloat16 (the dtype the checkpoint is stored in) on the Q1 prompt. The reference is still Hugging Face's float32 model.

```diff
- gemma = GemmaForCausalLM(gemma3_270m_config).eval()
+ gemma = GemmaForCausalLM(gemma3_270m_config).to(t.bfloat16).eval()   # weights loaded from the same checkpoint
```

**What is the largest difference between your bfloat16 logits and the float32 logits of Hugging Face's model, over all positions?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.02 | 0.02 to 0.08 | 0.08 to 0.2 | 0.2 to 0.8 | 0.8 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Removing the window on a new passage &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 3 you removed the sliding window from the tiny model, and in Part 4 you removed it on passage A.

**This question changes.** The text: a different 600-token passage, B (a piece about baking bread; it also ships with the lesson). We compare your intact model's top-1 prediction at each of the last 100 positions with the prediction after making every layer attend to everything.

```diff
- passage_ids = passage_a_ids
+ passage_ids = passage_b_ids      # compare gemma(passage_ids) with the "no sliding window" variant
```

**At how many of the last 100 positions does the top-1 token change?**

| a | b | c | d | e |
|---|---|---|---|---|
| 0 to 2 | 3 to 8 | 9 to 25 | 26 to 50 | 51 to 100 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. One key/value head &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 3 the wrong-GQA-order control changed the tiny model's final logits.

**This question changes.** The tiny model has one key/value head instead of two (multi-query attention), with the same seed, and four query heads still. We rerun the same control.

```diff
- tiny_config = GemmaConfig(..., num_attention_heads=4, num_key_value_heads=2, ...)
+ tiny_config = GemmaConfig(..., num_attention_heads=4, num_key_value_heads=1, ...)
```

**Compared with the two-KV-head tiny model, the final-logit error of the wrong-GQA-order control is:** `larger`, `about the same`, `smaller but not zero`, or `zero`?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Dropping QK-norm in the real model &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** In Part 3 you dropped QK-norm from the tiny model, and in Part 4 you saw how far the real model's stages move without it.

**This question changes.** We measure what it does to predictions, on passage B: how many of the last 100 positions keep the same top-1 token?

```diff
- gemma = GemmaForCausalLM(gemma3_270m_config)
+ gemma_no_qk = GemmaForCausalLM(replace(gemma3_270m_config, qk_norm=False))   # same weights otherwise
```

**At how many of the last 100 positions does the top-1 token survive?**

| a | b | c | d | e |
|---|---|---|---|---|
| 0 to 2 | 3 to 20 | 21 to 50 | 51 to 80 | 81 to 100 |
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
from quiz import Interval, Quiz, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",  # "larger", "about the same", "smaller but not zero" or "zero"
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
    "Q1": Interval("a", points=3),
    "Q2": Interval("d", points=4),
    "Q3": Interval("c", points=4),
    "Q4": Word("zero", points=4, choices=("larger", "about the same", "smaller but not zero", "zero")),
    "Q5": Interval("b", points=5),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a new prompt</summary>

The largest logit difference over the 20 positions is **2.8e-5** (Part 4's 5-token prompt gave 2.0e-5), against logits of size 20 or more. Float32 parity is a statement about the architecture, not the prompt.

**Answer: a.**

**The mental model.** In Part 4 your model sat on a floor of about 1e-6 *relative* error at every stage, whatever the stage. The logits are of size 20, so that floor is a few times 1e-5 in absolute terms.
A longer prompt has more positions to take a maximum over, so the largest difference creeps up a little; it doesn't change order of magnitude.

If you chose b, you may have multiplied the error by the length of the prompt. We take the largest difference across positions, so errors at different positions don't add up. If you chose c or higher, compare your prediction with the float32 divergence trace on 600 tokens.
</details>

<details>
<summary>Reveal - Q2: bfloat16</summary>

bfloat16 against float32: the largest logit difference is **0.366**, the top-1 token agrees at 18 of 20 positions (90%), and the largest logit is 26.1.

**Answer: d.**

**The mental model.** bfloat16 keeps 8 significant bits, a relative precision of about 0.4% per rounding, and every layer rounds. Over 18 layers the error piles up to about 1.4% of the largest logit (0.366 of 26.1).
That sits between the two things you've measured: far above float32's floor of about 1e-6, and far below the order-one errors of a broken convention.
(Part 4's divergence trace shows both.) It's enough to flip the top-1 token when two tokens are within about 0.4 of each other, which happened at 2 of 20 positions.

If you chose a, b or c, you expected bfloat16 to be close to float32. Its error isn't rounding error on the float32 scale, but it is small next to a bug. If you chose e, you took bfloat16 to be as bad as a wrong convention. A wrong convention changes the logits by 15 to 179 on the real model.
</details>

<details>
<summary>Reveal - Q3: removing the window on a new passage</summary>

On passage B the top-1 token changes at **12** of the last 100 positions when the window is removed (on passage A, which you saw in Part 4, it was 19).

**Answer: c.**

**The mental model.** A local layer sees the last 512 tokens, so removing the window can only change a prediction at a position beyond the 512th: 88 of the last 100 positions of a 600-token passage, at most.
Part 4's divergence trace told you how big the change is: 4.5e-3 relative error at layer 0, far smaller than the 0.12 to 0.58 of the other broken variants there, growing to 0.45 at the logits.
A change that size flips a minority of top-1 predictions: the ones where two tokens were close.

If you chose a or b, you expected a window that rarely matters to flip almost nothing: 12 of 100 is more than that.
If you chose d or e, you expected the window to matter as much as the other controls, but it can't touch the first 512 positions, and 12 of 100 is a minority, as a 4.5e-3 error would suggest.
</details>

<details>
<summary>Reveal - Q4: one key/value head</summary>

With one KV head the control's final-logit error is **exactly 0.000**; with two, it was **6.708**.

**Answer: zero.**

**The mental model.** `repeat_kv` and `tile_kv` differ in the order of the *groups*: `[k0, k0, k1, k1]` against `[k0, k1, k0, k1]`. With a single KV head both give `[k0, k0, k0, k0]`, the same tensor.
The control can't break anything because there is nothing to mix up. That's the point of the toy in Part 1: the order matters because a group boundary falls between heads, and with one group it doesn't.

If you chose `larger`, you assumed more sharing means more damage. If you chose `smaller but not zero`, you assumed the wrong order still costs a little. It costs exactly nothing.
</details>

<details>
<summary>Reveal - Q5: dropping QK-norm in the real model</summary>

Without QK-norm the top-1 token survives at only **8** of the last 100 positions of passage B (92 change).

**Answer: b.**

**The mental model.** In Part 4 you saw the real model's stream diverge without QK-norm as early as layer 0 (relative error 0.58 there), and by the logits it was off by 1.0 relative, with logits wrong by 34 on passage A.
A model whose predictions are that far from the right ones doesn't keep many top-1 tokens: we didn't look at which 8 survive. The checkpoint was trained with the norm, so the layers expect queries and keys of the size the norm produces.

If you chose c or higher, you expected a model whose stage errors are of order one to keep many of its predictions. If you chose a, you were right about the direction but a little too pessimistic: a few predictions survive.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q4 is the cheapest: it takes a second.

```python
one_kv = make_tiny_gemma(replace(tiny_config, num_key_value_heads=1))
print(run_architecture_controls(one_kv, tiny_ids)["wrong GQA order"]["final_logit_error"])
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


def top1_changes(base_logits: Tensor, other_logits: Tensor, last: int = 100) -> int:
    """At how many of the last `last` positions do two models' top-1 tokens differ?"""
    return int((base_logits[0, -last:].argmax(-1) != other_logits[0, -last:].argmax(-1)).sum())


# Q1: a new 20-token prompt, float32
q1_prompt = "My grandmother taught me to bake bread on Sunday mornings in her small kitchen by the sea every week"
q1_ids = hf_tokenizer(q1_prompt, return_tensors="pt").input_ids
assert q1_ids.shape[1] == 20, q1_ids.shape
q1_error = gemma3_parity(gemma, hf_gemma, q1_ids)["max_logit_error"]
print(f"Q1: largest logit difference over {q1_ids.shape[1]} positions: {q1_error:.1e} (Part 4 prompt: {report['max_logit_error']:.1e})")

# Q2: the same prompt in bfloat16, against Hugging Face's float32 logits
gemma_bf16 = copy.deepcopy(gemma).to(t.bfloat16)
with t.inference_mode():
    q2_logits = gemma_bf16(q1_ids)[0].float()
    q2_reference = hf_gemma(q1_ids).logits
q2_error = (q2_logits - q2_reference).abs().max().item()
q2_agree = (q2_logits.argmax(-1) == q2_reference.argmax(-1)).float().mean().item()
print(f"Q2: bfloat16 vs float32 logits: largest difference {q2_error:.3f}; top-1 agreement {q2_agree:.0%}; largest logit {q2_reference.abs().max():.1f}")
del gemma_bf16

# Q3 and Q5: passage B
passage_b_ids = hf_tokenizer((section_dir / "passage_b.txt").read_text(), return_tensors="pt").input_ids[:, :600]
with t.inference_mode():
    base_b = gemma(passage_b_ids)[0]
    no_window = GemmaForCausalLM(replace(gemma3_270m_config, **CONTROLS["no sliding window"])).eval()
    no_window.load_state_dict(gemma.state_dict(), strict=False)
    q3_changes = top1_changes(base_b, no_window(passage_b_ids)[0])
    q3_changes_a = top1_changes(gemma(passage_a_ids)[0], no_window(passage_a_ids)[0])
    del no_window
    no_qk = GemmaForCausalLM(replace(gemma3_270m_config, qk_norm=False)).eval()
    no_qk.load_state_dict(gemma.state_dict(), strict=False)
    q5_survive = 100 - top1_changes(base_b, no_qk(passage_b_ids)[0])
    del no_qk
print(f"Q3: without the window, top-1 changes at {q3_changes} of the last 100 positions of passage B (passage A: {q3_changes_a})")
print(f"Q5: without QK-norm, top-1 survives at {q5_survive} of the last 100 positions of passage B")

# Q4: one KV head
one_kv_model = make_tiny_gemma(replace(tiny_config, num_key_value_heads=1))
q4_error = run_architecture_controls(one_kv_model, tiny_ids)["wrong GQA order"]["final_logit_error"]
two_kv_error = tiny_controls["wrong GQA order"]["final_logit_error"]
print(f"Q4: wrong GQA order, final logit error: {q4_error:.3f} with 1 KV head, {two_kv_error:.3f} with 2")

utils.plot_quiz_runs(
    q1={"Part 4 prompt": report["max_logit_error"], "Q1 prompt": q1_error},
    q2={"float32": q1_error, "bfloat16": q2_error},
    q3={"passage A": q3_changes_a, "passage B": q3_changes},
    q4={"2 KV heads": two_kv_error, "1 KV head": q4_error},
    q5={"top-1 kept": q5_survive, "top-1 changed": 100 - q5_survive},
)

# The written key must match what these runs produced.
EDGES = {"Q1": [1e-4, 1e-3, 1e-2, 0.1], "Q2": [0.02, 0.08, 0.2, 0.8], "Q3": [2.5, 8.5, 25.5, 50.5], "Q5": [2.5, 20.5, 50.5, 80.5]}
measured = {"Q1": q1_error, "Q2": q2_error, "Q3": q3_changes, "Q5": q5_survive}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert (q4_error == 0.0) == (quiz.questions["Q4"].key == "zero"), "Q4: the key says zero but the run disagrees"
print("The key matches the runs:", {name: quiz.questions[name].key for name in quiz.questions})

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

One panel per question. **Q1:** the largest logit difference on the Q1 prompt (orange, 2.8e-5) next to the Part 4 prompt (blue, 2.0e-5), on a log axis. **Q2:** float32 against bfloat16 on the Q1 prompt:
2.8e-5 against 0.37, which at this scale is a bar you can see only for bfloat16. **Q3:** at 19 of the last 100 positions of passage A the top-1 token changes without the window, at 12 of passage B.
**Q4:** the wrong-GQA-order control changes the tiny model's logits by 6.7 with two KV heads and by exactly 0 with one. **Q5:** without QK-norm only 8 of 100 top-1 predictions survive on passage B.
</details>

## What this quiz tested

- **Float32 parity is a property of the architecture, not of one prompt** (Q1). A correct model sits at rounding error on any text.
- **Lower precision costs far more than a convention bug costs rounding error, but not more than a missing convention** (Q2). bfloat16 error is real and large next to float32 parity, and small next to the errors in the divergence trace.
- **A local window only matters beyond the window** (Q3). On short prompts it's invisible; on 600 tokens it changes a minority of predictions.
- **A grouping convention can only matter if there is a group to mis-order** (Q4). With one KV head, tiling and repeating are the same operation.
- **QK-norm is load-bearing** (Q5). Without it the real model's predictions are mostly gone.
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
## From Gemma to Llama

Llama-style decoders (Llama, SmolLM2, Qwen and many others) are the family Gemma 3 grew out of. Your code already contains one: it differs from Gemma 3 in a handful of switches, all of which you wrote. Going from Gemma to Llama means:

| | Gemma 3 | Llama (SmolLM2) |
|---|---|---|
| embeddings scaled by $\sqrt{d}$ | yes | no |
| RMSNorm scale | `1 + weight` | `weight` |
| MLP activation | GELU (tanh) | SiLU |
| QK-norm | yes | no |
| norms after sublayers | yes (sandwich) | no |
| layer pattern | 5 local, 1 global | all global |

The remaining differences are numbers: the RoPE base (100,000 in SmolLM2), the norm epsilon, and the attention-score scale, which for Llama is $1/\sqrt{\text{head\_dim}}$ rather than $1/\sqrt{\text{query\_pre\_attn\_scalar}}$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `llama_like_config`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15-20 minutes on this exercise, including loading SmolLM2.
> ```

Implement `llama_like_config(hf_config)`, which takes a Hugging Face `LlamaConfig` (with fields `vocab_size`, `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `rms_norm_eps`, and `rope_parameters["rope_theta"]`) and returns the `GemmaConfig` that builds a Llama.
Then the cell below loads [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) (not gated, about 270 MB) into your model with `load_gemma3_weights(model, state_dict)` (the same loader: that's why it took `sandwich_norms` into account) and compares logits with Hugging Face's.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def llama_like_config(hf_config) -> GemmaConfig:
    """The GemmaConfig that makes our model a Llama with the shape and constants of `hf_config`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return GemmaConfig(
        vocab_size=hf_config.vocab_size,
        hidden_size=hf_config.hidden_size,
        intermediate_size=hf_config.intermediate_size,
        num_hidden_layers=hf_config.num_hidden_layers,
        num_attention_heads=hf_config.num_attention_heads,
        num_key_value_heads=hf_config.num_key_value_heads,
        head_dim=hf_config.head_dim,
        layer_types=[GLOBAL] * hf_config.num_hidden_layers,
        rope_theta=hf_config.rope_parameters["rope_theta"],
        query_pre_attn_scalar=hf_config.head_dim,
        rms_norm_eps=hf_config.rms_norm_eps,
        scale_embeddings=False,
        qk_norm=False,
        sandwich_norms=False,
        norm_offset=False,
        hidden_act="silu",
    )
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_llama_like_config(llama_like_config, GemmaConfig, GemmaForCausalLM, load_gemma3_weights)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SMOLLM2_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
smol_tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M", revision=SMOLLM2_REVISION)
hf_smol = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", revision=SMOLLM2_REVISION, dtype=t.float32).eval()
smol = GemmaForCausalLM(llama_like_config(hf_smol.config)).eval()
load_gemma3_weights(smol, hf_smol.state_dict())
smol_ids = smol_tokenizer("The capital of France is", return_tensors="pt").input_ids
with t.inference_mode():
    smol_logits, theirs_smol = smol(smol_ids)[0], hf_smol(smol_ids).logits
print(f"SmolLM2-135M as a Llama built from your code: largest logit difference {(smol_logits - theirs_smol).abs().max().item():.1e}")
print(f"next token: {smol_tokenizer.decode(smol_logits[0, -1].argmax())!r} (Hugging Face: {smol_tokenizer.decode(theirs_smol[0, -1].argmax())!r})")
print(f"Gemma 3's {sum(p.numel() for p in gemma.parameters()) / 1e6:.0f}M parameters, SmolLM2's {sum(p.numel() for p in smol.parameters()) / 1e6:.0f}M")
del hf_smol, smol

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">SmolLM2-135M as a Llama built from your code: largest logit difference 2.4e-05
next token: ' the' (Hugging Face: ' the')
Gemma 3's 268M parameters, SmolLM2's 135M</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Your code, with six switches flipped and a new RoPE base, is a Llama: it matches Hugging Face's SmolLM2-135M to **2.4e-5** in the logits and predicts the same next token (`' the'`).
Same loader, same layer, same attention: the Gemma 3 and the Llama families differ in the details of the block and the weights, not in the skeleton.
The embedding is also tied here, and the config's `head_dim` is the width divided by the number of heads (64), where Gemma 3 270M chooses its own (256). The parameter counts (268M for Gemma 3, 135M here) aren't like for like:
Gemma's vocabulary is 5 times bigger, and its embedding alone (262,144 by 640) is 168M of its 268M.
</details>

## Why does GPT-2 put so much attention on its first token?

In most language models, many attention heads put a large share of their attention on the **first token**, even when it carries no information (it's often just a beginning-of-text marker).
This is the **attention sink**: a place for a head to park attention when it has nothing useful to read. Ran-Milo et al.
(2026), [*A Mechanistic Account of Attention Sinks in GPT-2*](https://arxiv.org/abs/2604.14722), trace it in GPT-2 to three interacting components: a learned **query bias**, the **first-layer MLP's** transformation of the positional encoding, and structure in the **key** projection.
They report that each component is individually dispensable (a model without it still has sinks). Gemma 3 has no query bias, so this exercise runs on GPT-2 Small, as the paper does, and not on your Gemma.

First we need a measurement. For each layer and head, the **sink strength** is the average attention that positions 1, 2, ... pay to position 0, averaged over texts.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `sink_matrix`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `sink_matrix(model, token_lists, hooks=())`.
For each 1-D token tensor in `token_lists`, run the TransformerLens `model` with the forward hooks `hooks` (a list of `(hook_name, function)` pairs, applied with `with model.hooks(fwd_hooks=hooks):`), read each block's attention pattern, and average over query positions 1 onwards the attention that goes to key position 0.
Return a tensor of shape `(n_layers, n_heads)`, averaged over the texts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def sink_matrix(model, token_lists: list[Tensor], hooks: list = ()) -> Float[Tensor, "layer head"]:
    """Mean attention paid to position 0 by positions 1.., per (layer, head), averaged over texts."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    per_text = []
    for tokens in token_lists:
        with model.hooks(fwd_hooks=list(hooks)):
            _, cache = model.run_with_cache(tokens[None], names_filter=lambda name: name.endswith("hook_pattern"))
        per_text.append(t.stack([cache["pattern", layer][0, :, 1:, 0].mean(-1) for layer in range(model.cfg.n_layers)]))
    return t.stack(per_text).mean(0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_sink_matrix(sink_matrix)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`cache["pattern", layer]` has shape `(batch, head, query, key)`. Take `[0, :, 1:, 0]` (one text, all heads, queries from 1, key 0) and average over the query dimension.
</details>

We load GPT-2 Small *without* folding its layernorm into the following matrices, so that `b_Q` is the model's own query bias (folding would mix the layernorm's bias into it). Then we measure the sink, and remove things one at a time:

1. **MLP 0 at position 0:** zero the first MLP's output at position 0.
2. **Query bias:** set `b_Q` to zero in every layer.
3. **Layer-0 output at position 0:** replace the residual stream after block 0 at position 0 by the average over the other positions.
4. **Keys at position 0:** in layers 1 and up, replace the key at position 0 by the average of the other positions' keys.

**Make a prediction first:** which removal will hurt the sink most, and will any of them make it disappear?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from transformer_lens import TransformerBridge

GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
gpt2 = TransformerBridge.boot_transformers(
    "gpt2", revision=GPT2_REVISION, device="cpu"
)
gpt2.enable_compatibility_mode(fold_ln=False, center_writing_weights=False, center_unembed=False)
gpt2.eval().requires_grad_(False)
sink_texts = [
    "The history of the Roman Empire spans many centuries, and its influence on law, language and architecture is still visible today.",
    "In 1969 the first humans walked on the Moon, a feat that required thousands of engineers working for almost a decade.",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
    "Photosynthesis converts light energy into chemical energy, storing it in the bonds of sugar molecules inside the chloroplasts.",
    "The committee will meet on Thursday to discuss the budget, the new library and the future of the old railway station.",
    "A good bread needs flour, water, salt and patience, and the patience is the ingredient that most beginners leave out.",
]
sink_tokens = [gpt2.to_tokens(text)[0] for text in sink_texts]  # each starts with the beginning-of-text token


def zero_mlp0_at_first(mlp_out, hook):
    mlp_out = mlp_out.clone()
    mlp_out[:, 0] = 0.0
    return mlp_out


def mean_resid_at_first(resid, hook):
    resid = resid.clone()
    resid[:, 0] = resid[:, 1:].mean(dim=1)
    return resid


def mean_key_at_first(k, hook):
    k = k.clone()
    k[:, 0] = k[:, 1:].mean(dim=1)
    return k


original_b_q = [block.attn.b_Q.data.clone() for block in gpt2.blocks]
runs = {"nothing removed": sink_matrix(gpt2, sink_tokens)}
runs["MLP 0 output at position 0"] = sink_matrix(gpt2, sink_tokens, [("blocks.0.hook_mlp_out", zero_mlp0_at_first)])
for block in gpt2.blocks:
    block.attn.b_Q.data.zero_()
runs["query bias"] = sink_matrix(gpt2, sink_tokens)
for block, b_q in zip(gpt2.blocks, original_b_q):
    block.attn.b_Q.data.copy_(b_q)
runs["layer-0 output at position 0"] = sink_matrix(gpt2, sink_tokens, [("blocks.0.hook_resid_post", mean_resid_at_first)])
runs["keys at position 0"] = sink_matrix(gpt2, sink_tokens, [(f"blocks.{layer}.attn.hook_k", mean_key_at_first) for layer in range(1, 12)])
print(f"{'removed':<32}{'mean sink, layers 1-11':>24}{'heads above 0.5 (of 132)':>26}")
for name, matrix in runs.items():
    print(f"{name:<32}{matrix[1:].mean().item():>24.3f}{int((matrix[1:] > 0.5).sum()):>26d}")
utils.plot_sink_runs(runs)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attention_sinks.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">removed                           mean sink, layers 1-11  heads above 0.5 (of 132)
nothing removed                                    0.582                        88
MLP 0 output at position 0                         0.571                        86
query bias                                         0.301                        28
layer-0 output at position 0                       0.350                        39
keys at position 0                                 0.195                         2</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The baseline reproduces the sink. Averaged over layers 1 to 11, positions after the first pay **0.58** of their attention to position 0, and **88 of the 132 heads** put more than half of it there.

- **MLP 0 at position 0:** zeroing the first MLP's output at position 0 barely moves it: 0.571, 86 heads. This is the removal the plan for this lesson expected to hurt, and it doesn't. It fits the paper's statement that each component is dispensable on its own.
- **Query bias:** setting every `b_Q` to zero roughly halves the sink to 0.301, with 28 heads above 0.5. So the learned bias matters, but doesn't create the sink alone either.
- **Layer-0 output at position 0:** replacing the stream after block 0 at position 0 by the average of the other positions gives 0.350 and 39 heads above 0.5, but the figure shows that it doesn't simply weaken the sink.
  In layers 2 and 3 it *raises* it (to about 0.6 and 0.7), and later layers lose it.
- **Keys at position 0:** replacing position 0's key by the average of the others in layers 1 to 11 nearly erases the sink: 0.195, and only 2 heads above 0.5. The keys are what the scores are computed from, so this edits the sink at its source, in every layer at once.

**How to read it.** In this model no single intervention at layer 0 makes the sink disappear, and the keys are where it can be removed.
We changed one thing at a time, in different places and layers, so we can't say which of the paper's three components the key edit corresponds to, or whether the result depends on the 6 texts we used.
Try the combinations (query bias and keys, say), another text set, and the same on the second token's attention.
</details>

## How much memory does a KV cache need?

A KV cache stores two vectors (a key and a value) of size `num_key_value_heads * head_dim` per token per layer.
Sharing heads (GQA) shrinks it, and so does local attention, because a local layer never needs more than its window of past tokens (our implementation keeps them all, to stay simple, but a real server drops the rest).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `kv_cache_bytes`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `kv_cache_bytes(cfg, n_tokens, bytes_per_value=2)`, the bytes needed to cache `n_tokens` tokens, where a local layer keeps at most `cfg.sliding_window` of them and a global layer keeps all. (`bytes_per_value=2` is bfloat16.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def kv_cache_bytes(cfg: GemmaConfig, n_tokens: int, bytes_per_value: int = 2) -> int:
    """Bytes of KV cache for n_tokens, with local layers keeping only their window."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    per_token_per_layer = 2 * cfg.num_key_value_heads * cfg.head_dim * bytes_per_value
    kept = [min(n_tokens, cfg.sliding_window) if kind == LOCAL else n_tokens for kind in cfg.layer_types]
    return sum(kept) * per_token_per_layer
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_kv_cache_bytes(kv_cache_bytes, GemmaConfig)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

all_global = replace(gemma3_270m_config, layer_types=[GLOBAL] * 18)
for n in (1_000, 32_768):
    print(f"{n:>6} tokens: Gemma 3 270M {kv_cache_bytes(gemma3_270m_config, n) / 2**20:7.1f} MiB; with every layer global {kv_cache_bytes(all_global, n) / 2**20:7.1f} MiB; with 4 KV heads (no GQA) {kv_cache_bytes(
            replace(gemma3_270m_config, num_key_value_heads=4), n
        ) / 2**20:7.1f} MiB")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">  1000 tokens: Gemma 3 270M    10.4 MiB; with every layer global    17.6 MiB; with 4 KV heads (no GQA)    41.7 MiB
 32768 tokens: Gemma 3 270M   103.5 MiB; with every layer global   576.0 MiB; with 4 KV heads (no GQA)   414.0 MiB</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

At 1,000 tokens Gemma 3 270M's cache is 10.4 MiB, against 17.6 MiB if every layer were global.
At 32,768 tokens it is **103.5 MiB**, against **576.0 MiB** with global layers throughout: the 15 local layers hold 512 tokens each however long the text, so only the 3 global layers grow, and the cache is 5.6 times smaller.
With 4 KV heads instead of 1 it would be 414.0 MiB, 4 times larger. Both of Gemma's savings (a single KV head and local layers) are in these numbers; neither costs a line of code in the model, which is why they are everywhere.
</details>

## Reading: soft-capping in Gemma 2

Gemma 2 bounded two quantities with a smooth cap, $\text{cap}\cdot\tanh(x/\text{cap})$: the attention scores (cap 50) and the final logits (cap 30).
Gemma 3 dropped the attention cap in favour of the QK-norm you built, and its 270M config has both caps set to `null`. Questions to chase: what does the cap do to a score of 10, of 50, of 200? Is a capped model's attention still differentiable everywhere?
Why would a norm on queries and keys bound the scores more gently than a cap does? (Hint: what is the largest dot product of two vectors whose norms are fixed?)

## What this lesson doesn't show

- **Random weights for the controls.** The tiny model shows that each convention changes the numbers and where it first acts. It doesn't tell you what a convention is *for* in a trained model.
- **Parity on a few texts.** Matching Hugging Face on a 5-token prompt, a 20-token prompt and two 600-token passages is strong evidence, but isn't a proof for every length up to 32,768 tokens, every dtype or every batch size.
  The cache never drops old tokens in local layers, so our model can't show long-context behaviour that depends on that.
- **GQA order can't be tested on the real model.** Gemma 3 270M has a single key/value head, so tiling and repeating are identical there (Q4). The tiny model's two KV heads are what made the control visible.
- **One checkpoint per family.** The Llama bonus checks SmolLM2-135M only. Llama 3's RoPE rescaling for long contexts, bias terms and other variants aren't in `GemmaConfig`.
- **Attention sinks on GPT-2 only, with six texts.** The four interventions each remove one thing at one place, and their effect on the sink depends on the texts. Nothing here says how the sink forms in Gemma or what the model uses it for.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further reading

- Gemma Team (2025), [*Gemma 3 Technical Report*](https://arxiv.org/abs/2503.19786). The 5:1 local/global pattern, QK-norm and the sandwich of norms.
- Su et al. (2021), [*RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://arxiv.org/abs/2104.09864). The original RoPE, with neighbouring-pair layout.
- Ainslie et al. (2023), [*GQA: Training Generalized Multi-Query Transformer Models*](https://arxiv.org/abs/2305.13245).
- Gemma Team (2024), [*Gemma 2*](https://arxiv.org/abs/2408.00118). Soft-capping, and local/global layers in a 1:1 pattern.
- Allal et al. (2025), [*SmolLM2*](https://arxiv.org/abs/2502.02737). The Llama-style model of the Bonus.
- Xiao et al. (2023), [*Efficient Streaming Language Models with Attention Sinks*](https://arxiv.org/abs/2309.17453), and Ran-Milo et al. (2026), [*A Mechanistic Account of Attention Sinks in GPT-2*](https://arxiv.org/abs/2604.14722).
- Hugging Face's [`modeling_gemma3.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma3/modeling_gemma3.py), the reference your model was checked against.
'''
