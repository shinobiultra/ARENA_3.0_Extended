# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "The MLP as a Memory", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "Locate: Causal Tracing", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "Edit: ROME", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Does Tracing Pick the Editing Layer?", "icon": "4-circle-fill", "subtitle": "(15%)"},
    {"title": "MEMIT", "icon": "5-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [9.6] Model Editing with ROME and MEMIT
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-14-1.png" width="350">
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
“The Louvre is in the city of …” Can you make GPT-2 Medium prefer Rome to Paris? The change might stick
only to those exact words, carry over to “Art lovers visit the Louvre in …”, or even move the Eiffel Tower.
We'll score each prompt by which of the two cities gets higher probability. A third city could beat both.

We'll use **ROME** (Rank-One Model Editing, [Meng et al., 2022](https://arxiv.org/abs/2202.05262)).
Think of an MLP as a key-value memory. The neurons that fire at the subject's last token give us a key.
The output matrix turns that key into a value added to the residual stream. We'll change one matrix to
write a new value.

Which matrix? With **causal tracing** we'll add noise to a subject's embeddings and put back one clean
MLP output at a time. Does the site that best recovers the old answer also give us the best edit?
We'll test that idea across facts, then compare repeated ROME edits with a batch of edits made by
**MEMIT** ([Meng et al., 2023](https://arxiv.org/abs/2210.07229)).

**Make a prediction first:** on 30 CounterFact cases that GPT-2 Medium gets right, which of its 24 layers
do you expect to give the highest mean paraphrase score for a ROME edit? Pick a range to check in 4️⃣.

**In this section you will:**

- derive the smallest rank-one write that stores a new value
- measure how much a clean MLP output restores the probability of the original answer
- score ROME against random rank-one and prompt-last edits
- compare the best layers for tracing and editing, then ask what tracing predicts within a layer (Hase et al.)
- compare one hundred MEMIT edits with one hundred sequential ROME edits
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.2] Intro to Mech Interp (hooks and `run_with_cache`) and [1.4.1] Indirect Object Identification
(activation patching).

[0.7] Foundations Toolkit, Part 4 (least squares and ridge) is optional background for the algebra in sections 1️⃣ and 5️⃣.

**Setup:** about 20 minutes on a GPU (19 minutes and 8.5 GB peak on an RTX 5090 Laptop);
impractical on a CPU. It downloads GPT-2 Medium (about 1.5 GB), the CounterFact release (45 MB) and one shard of WikiText-103
(about 150 MB).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ The MLP as a Memory

You'll read an MLP's output matrix as a store of key-value pairs, and derive the rank-one update that writes a new value for
one key: first the minimum-norm one, then ROME's version, which uses the covariance of the keys to disturb the other memories
as little as possible.

> ##### Learning Objectives
>
> - Understand the key-value view of an MLP layer (Geva et al.) and what a rank-one edit does to every key
> - Derive and implement the minimum-norm rank-one write, and check it against an independent solver
> - Implement the covariance-aware write and see why it protects common keys

### 2️⃣ Locate: Causal Tracing

You'll add noise to the subject's embeddings, restore one layer's MLP output at one position and measure
how much the probability of the correct first token changes. You'll average these effects over 50 facts.

> ##### Learning Objectives
>
> - Find a subject's tokens from character offsets, and capture every MLP output
> - Implement noise corruption and single-site restoration, with noise-only and non-subject-position controls
> - Read a causal-tracing heatmap, and know what it does and doesn't tell you

### 3️⃣ Edit: ROME

You'll build ROME piece by piece on GPT-2 Medium: the key covariance from WikiText, keys averaged over random prefixes, the
value found by gradient descent, and the rank-one write. Then you'll score it on 200 CounterFact edits the way Meng et al. do
(efficacy, paraphrase generalisation, neighbourhood specificity, fluency), against a same-norm random rank-one change and an edit
at the wrong token.

> ##### Learning Objectives
>
> - Estimate the second moment of MLP keys from real text, and compute keys and values for an edit
> - Optimise a value that makes the model say the new object, with a KL term and a norm constraint
> - Implement CounterFact's metrics, and use random and wrong-position edits to calibrate them

### 4️⃣ Does Tracing Pick the Editing Layer?

You'll edit 30 known facts at every one of GPT-2 Medium's 24 layers and compare edit success with the tracing effect, layer by layer and
fact by fact. This is the lesson's signature result.

> ##### Learning Objectives
>
> - Run a layer sweep of edits with controls on the same axes
> - Measure how much the tracing effect adds to predicting edit success once you know the layer (Hase et al.)
> - Distinguish recovery under corruption from success at changing a weight matrix

### 5️⃣ MEMIT

You'll implement MEMIT, which spreads many edits over five layers with one least-squares solve per layer, and compare 1, 10 and
100 edits made by MEMIT with the same edits made by ROME one after another.

> ##### Learning Objectives
>
> - Compute per-fact residual targets at the last edited layer
> - Implement MEMIT's batched, covariance-regularised least-squares update and its layer-by-layer spreading
> - Check how well each method preserves the model's preferences on neighbouring facts

### 🎯 Held-out Quiz

Five questions about runs you haven't seen: an edit at an early layer, a covariance from fewer contexts, a hundred more edits three ways, a
thousand MEMIT edits, and whether the Mona Lisa moves with the Louvre.

### ☆ Bonus

Questions to take further, a comparison with a much smaller model, reading, and what this lesson doesn't show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code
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

import os
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation
import torch as t
from IPython.display import display
from jaxtyping import Float
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")
t.set_float32_matmul_precision("high")  # TF32 matmuls on recent NVIDIA GPUs: much faster, accurate enough here

# Make sure exercises are in the path
chapter = "chapter9_alignment_interpretability"
section = "part6_rome_memit"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part6_rome_memit.tests as tests
import part6_rome_memit.utils as utils
from part6_rome_memit.utils import LOUVRE, Request

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We'll use GPT-2 Medium throughout (24 layers, $d_{model} = 1024$, $d_{mlp} = 4096$), in fp32 and at a pinned revision. In
TransformerLens, layer $\ell$'s MLP computes

$$
k = \text{GELU}(x W_{in} + b_{in}), \qquad \text{MLP}(x) = k\, W_{out} + b_{out},
$$

with $W_{out}$ of shape `(d_mlp, d_model)`. The hook `blocks.{l}.mlp.hook_post` gives you $k$, and `blocks.{l}.hook_mlp_out`
gives you the output. Every edit in this lesson changes only some $W_{out}$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    model = utils.load_gpt2_medium(device)
    print(model.cfg.n_layers, model.cfg.d_model, model.cfg.d_mlp)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ The MLP as a Memory
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Keys select, values write

Read $W_{out}$ as a table with $d_{mlp}$ rows. A key $k$ says how strongly each neuron fires, and the output $k\,W_{out}$ is the
sum of the rows weighted by those activations: **the key selects rows, and the rows write into the residual stream**. Geva et
al. (2021) found keys that fire on recognisable input patterns, whose rows push the next-token distribution towards what tends
to follow them. Meng et al. treat a fact the same way: the key at the subject's last token (`" Louvre"`) selects a value that
carries "Paris".

To store "Louvre → Rome" we want $k_{Louvre} W_{out}$ to become a new value $v^*$, and every other key's output to stay put. A
rank-one update $\Delta W = u\, r^\top$ adds $(k \cdot u)\, r$ to *every* key's output: one direction $r$, scaled by how much
each key lines up with $u$. So the design question is the choice of $u$: large $k_{Louvre} \cdot u$, small $k \cdot u$ for
everything else.

The picture below is that situation in two dimensions: a cloud of keys, the outputs they produce, and the one key whose
output we want to move.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

TOY = utils.toy_memory(seed=0)  # 2-D keys from an elongated cloud, a 2x2 W, and one key k* we want to rewrite

if MAIN:
    utils.plot_toy_memory(TOY)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/rome_toy_memory.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the minimum-norm rank-one write

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Find the update $\Delta W$ with the smallest Frobenius norm such that $k\,(W + \Delta W) = v$, for one key $k$ (a row vector of
length `d_in`) and desired value $v$ (length `d_out`).

Write $r = v - kW$ for the *residual*, what the key's output is missing. Any solution must satisfy $k\,\Delta W = r$. Show that
$\Delta W = \dfrac{k^\top r}{k \cdot k}$ satisfies it, and that it's the smallest one. Then implement it. Raise a `ValueError` if
the key is zero: no update can change a zero key's output.

<details>
<summary>Hint (why it's the smallest)</summary>

Each column $j$ of $\Delta W$ only has to satisfy one equation, $k \cdot \Delta W_{:,j} = r_j$, and the squared Frobenius
norm is the sum of the columns' squared norms, so you can minimise column by column. The shortest vector $x$ with $k \cdot x = r_j$ is
the one parallel to $k$: $x = r_j\, k / (k \cdot k)$. Stack those columns and you get $k^\top r / (k \cdot k)$, which has rank one.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def minimum_norm_rank_one_update(
    weight: Float[Tensor, "d_in d_out"], key: Float[Tensor, "d_in"], desired_value: Float[Tensor, "d_out"]
) -> Float[Tensor, "d_in d_out"]:
    """The smallest (Frobenius) update delta with key @ (weight + delta) == desired_value."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if key.norm() == 0:
        raise ValueError("The key must be nonzero: no update can change a zero key's output")
    residual = desired_value - key @ weight
    return t.outer(key, residual) / (key @ key)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_minimum_norm_rank_one_update(minimum_norm_rank_one_update)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The test checks your update on a $3 \times 2$ example by hand, then against an independent solver: it writes the constraint as
a linear system in the $d_{in} \cdot d_{out}$ entries of $\Delta W$ and takes the minimum-norm solution with a pseudo-inverse.

The minimum-norm write has a problem, though. It changes the output of every key by $(k \cdot k^*/|k^*|^2)\, r$: any key that
points roughly the same way as $k^*$ gets dragged along. Real MLP keys are far from isotropic. GELU outputs are mostly positive,
so most keys share a large common component, and a minimum-norm write aimed at one of them spills onto all of them.

## The covariance-aware write

ROME asks for something better: of all updates that store $k^* \mapsto v^*$, take the one that changes the outputs of *typical*
keys the least. If $k_1, \dots, k_n$ are keys the model sees on ordinary text, we minimise

$$
\sum_j \| k_j\, \Delta W \|^2 = n \cdot \text{tr}\!\left(\Delta W^\top C\, \Delta W\right), \qquad C = \frac{1}{n} \sum_j k_j^\top k_j
\quad \text{subject to} \quad k^*(W + \Delta W) + b = v^*,
$$

where $C$ is the (uncentred) second moment of the keys, and $b$ is the layer's output bias (the MLP's output is affine, so the
bias counts towards what the key's output currently is). The solution (a Lagrange multiplier calculation, in the dropdown) is

$$
\Delta W = \frac{(C^{-1} k^{*\top})\, r}{k^* C^{-1} k^{*\top}}, \qquad r = v^* - (k^* W + b).
$$

It has the same shape as before, $u\, r^\top$, with $u = C^{-1}k^*$ instead of $k^*$. Multiplying by $C^{-1}$ shrinks the
directions that keys commonly point in, so the write is aimed at what's *unusual* about $k^*$.

<details>
<summary>Derivation</summary>

Each column $x = \Delta W_{:,j}$ is a separate problem: minimise $x^\top C x$ subject to $k^* \cdot x = r_j$. The Lagrangian is
$x^\top C x - 2\lambda (k^* \cdot x - r_j)$; setting its gradient to zero gives $C x = \lambda k^{*\top}$, so $x = \lambda C^{-1}
k^{*\top}$. The constraint fixes $\lambda = r_j / (k^* C^{-1} k^{*\top})$. Stacking columns gives the formula above. With $C =
I$ it reduces to the minimum-norm write.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - covariance preconditioning

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `covariance_preconditioned_key`, which returns $C^{-1}k$. It should work for one key of shape `(d,)` and for a batch
of shape `(n, d)` (one row per key). Use `t.linalg.solve` rather than forming $C^{-1}$: it's faster and more accurate.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def covariance_preconditioned_key(
    key: Float[Tensor, "*batch d"], cov: Float[Tensor, "d d"]
) -> Float[Tensor, "*batch d"]:
    """C^{-1} k for one key (d,) or each row of a batch of keys (n, d)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if key.ndim == 1:
        return t.linalg.solve(cov, key)
    return t.linalg.solve(cov, key.T).T  # the keys as the columns of one right-hand side
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_covariance_preconditioned_key(covariance_preconditioned_key)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.linalg.solve(A, b)` solves $Ax = b$ for a vector, and `t.linalg.solve(A, B)` solves $AX = B$ for a matrix $B$ of column
vectors. For a batch, put the keys side by side as the columns of one matrix (`keys.T`) and transpose the answer back, so one
solve handles every key. Avoid giving `solve` a batch of `(d, 1)` columns: it would broadcast $C$ to one copy per key, which is
13 GB for the 200 edits of section 3️⃣.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the ROME update

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `rome_update` from the formula above. Remember the bias: the residual is what the key's whole output, $k^*W + b$, is
missing.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def rome_update(
    weight: Float[Tensor, "d_in d_out"],
    key: Float[Tensor, "d_in"],
    desired_output: Float[Tensor, "d_out"],
    cov: Float[Tensor, "d_in d_in"],
    bias: Float[Tensor, "d_out"] | None = None,
) -> Float[Tensor, "d_in d_out"]:
    """The update delta that minimises tr(delta^T C delta) subject to key @ (weight + delta) + bias == desired_output."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    current_output = key @ weight + (0 if bias is None else bias)
    u = covariance_preconditioned_key(key, cov)
    return t.outer(u, desired_output - current_output) / (u @ key)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rome_update(rome_update)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now compare the two writes on the toy memory. Both store $k^* \mapsto v^*$ exactly. The plot colours every other key by how far
its output moved.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    toy_cov = TOY.keys.T @ TOY.keys / len(TOY.keys)
    toy_edits = {
        "minimum-norm write": minimum_norm_rank_one_update(TOY.W, TOY.k_star, TOY.v_star),
        "covariance-aware write": rome_update(TOY.W, TOY.k_star, TOY.v_star, toy_cov),
    }
    for name, delta in toy_edits.items():
        moved = (TOY.keys @ delta).norm(dim=-1)
        print(f"{name:24}: k* -> {(TOY.k_star @ (TOY.W + delta)).tolist()}, other keys moved {moved.mean():.3f} on average")
    utils.plot_toy_memory(TOY, toy_edits)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/rome_toy_edits.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

Both panels store the same new value for $k^*$ (the star). The minimum-norm write uses $u \propto k^*$, so every key with a
component along $k^*$ moves, and in this cloud that's most of them. The covariance-aware write uses $u \propto C^{-1}k^*$, which
points along the direction the cloud is *thin* in. Keys move in proportion to how far they stick out in that rare direction, and
most keys barely do.

This is the whole intuition for ROME's specificity: the edit is aimed at what is unusual about the subject's key, measured
against the keys the layer sees on ordinary text. It's only as good as that measurement, which is why in section 3️⃣ you'll
estimate $C$ from 20,000 WikiText paragraphs (and in the quiz, from fewer).
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Locate: Causal Tracing
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## CounterFact, and facts GPT-2 Medium knows

**CounterFact** (Meng et al., 2022) is the dataset ROME was evaluated on: 21,919 counterfactual edits such as *"The mother
tongue of Danielle Darrieux is French → English"*. Each case comes with a rewrite prompt, two paraphrase prompts (each behind a
random sentence of text), ten *neighbourhood* prompts about other subjects that share the true object (other native French
speakers), and some generation prompts. We'll use a fixed shuffle of it with one case per subject.

We'll start from prompts with a correct prediction to recover. We call a case *known* if GPT-2 Medium's
top next token on the rewrite prompt is the first token of the true object. We'll use the first 50 such cases.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def is_known(model, requests: list[Request]) -> list[bool]:
    """Is the true object's first token GPT-2's top prediction after each rewrite prompt?"""
    seqs = [utils.encode(model, r.text) for r in requests]
    logits = model(utils.pad_batch(seqs, model.tokenizer.eos_token_id, device))
    top = logits[t.arange(len(seqs)), t.tensor([len(s) - 1 for s in seqs])].argmax(-1)
    return [top[i].item() == utils.target_token_ids(model, r.target_true)[0] for i, r in enumerate(requests)]


if MAIN:
    counterfact = utils.load_counterfact()
    cases = utils.shuffled_cases(counterfact, seed=0)
    known = [r for b in range(0, 2000, 200) for r, k in zip(cases[b : b + 200], is_known(model, cases[b : b + 200])) if k]
    known_facts = known[:50]
    print(f"{len(known)} of the first 2000 cases are known; we trace the first 50, e.g.")
    for r in known_facts[:5]:
        print(f"  {r.text!r} -> {r.target_true!r}   (CounterFact's new object: {r.target_new!r})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Causal tracing

Causal tracing (Meng et al., 2022) is activation patching with a particular corruption. We'll compare three
conditions on the same prompt, always scoring the true object's first token.

1. **Clean.** Record every MLP output and the target probability $P_{clean}$.
2. **Corrupted.** Add Gaussian noise only to the subject's token embeddings. Measure $P_{noise}$.
3. **Restored.** Reuse the noise but put back one clean MLP output at layer $\ell$, position $i$. Measure
   $P_{\ell,i}$. If it's higher than $P_{noise}$, that restoration helped under this corruption.

The **indirect effect** of site $(\ell, i)$ is $P_{\ell,i} - P_{noise}$. Meng et al. use noise with standard deviation three
times the standard deviation of the subject tokens' embeddings, and average over 10 noise samples; so will we. Two controls come
for free: $P_{noise}$ itself (restoring nothing), and restoring at positions *after* the subject, which the noise reaches only
through attention.

As in [1.4.1], the choice of corruption matters. Restoring a site might help by repairing the subject's
identity, even if later layers compute the association with the answer. Where else could the fact be stored?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - find the subject's tokens

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Given a prompt and a subject string inside it, return the positions of the tokens that overlap the subject, as indices into
`model.to_tokens(prompt)` (which starts with a BOS token).

Use character offsets rather than re-tokenising the subject on its own. GPT-2 merges a leading space into the next token, so
`" Danielle"` is one token in `"The mother tongue of Danielle Darrieux is"` but `"Daniel" + "le"` at the start of a sentence.
`tokenizer(prompt, return_offsets_mapping=True)["offset_mapping"]` gives each token's `(start, end)` character span, and with the
TransformerLens tokenizer it includes the BOS token, whose span is empty: `(0, 0)`. A token belongs to the subject if its span is
non-empty and overlaps the subject's span.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def locate_subject_tokens(tokenizer, prompt: str, subject: str) -> list[int]:
    """Positions (in the tokenised prompt, BOS included) of every token that overlaps the first occurrence of subject."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    start = prompt.index(subject)
    end = start + len(subject)
    offsets = tokenizer(prompt, return_offsets_mapping=True)["offset_mapping"]
    return [i for i, (s, e) in enumerate(offsets) if s < e and s < end and e > start]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_locate_subject_tokens(locate_subject_tokens, model.tokenizer)
# END HIDE

if MAIN:
    for r in known_facts[:3]:
        positions = locate_subject_tokens(model.tokenizer, r.text, r.subject)
        tokens = model.to_tokens(r.text)[0]
        print(r.subject, "->", positions, [model.to_string(tokens[p]) for p in positions])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`start = prompt.index(subject)` and `end = start + len(subject)`. Two spans $[s, e)$ and $[start, end)$ overlap when
`s < end and e > start`. Check `s < e` as well, so empty spans (BOS) are never included.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - capture every MLP output

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Return the output of every layer's MLP on a single prompt, stacked into a tensor of shape `(n_layers, seq, d_model)`. These are
the clean values the restored runs will put back. Use `model.run_with_cache` with a `names_filter`, so you don't store every
activation.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def capture_mlp_outputs(model, tokens: Float[Tensor, "1 seq"]) -> Float[Tensor, "n_layers seq d_model"]:
    """The clean output of every layer's MLP (blocks.{l}.hook_mlp_out), for a batch containing one prompt."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    names = [f"blocks.{layer}.hook_mlp_out" for layer in range(model.cfg.n_layers)]
    _, cache = model.run_with_cache(tokens, names_filter=lambda name: name in names)
    return t.stack([cache[name][0] for name in names])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_capture_mlp_outputs(capture_mlp_outputs, model)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the causal-tracing grid

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Implement `activation_patching_mlp_grid`. It takes one prompt's tokens, the subject's positions, the true object's first token,
and a noise tensor of shape `(n_samples, n_subject_tokens, d_model)`. It returns:

- `grid`, a detached **CPU tensor** of shape `(n_layers, seq)`. Each entry is the mean target probability
  over noise samples when you restore just that site. We'll combine it with CPU tensors and plot it with NumPy.
- `p_noise`, the mean probability with nothing restored, as a Python float.

Two hooks do the work. On `hook_embed` (the token embeddings, before position embeddings are added) add the noise at the subject
positions. On `blocks.{layer}.hook_mlp_out` overwrite one position with its clean value.

Batch the restores for each layer. Make `seq * n_samples` copies of the prompt. Row `b` uses noise sample
`b % n_samples` and restores position `b // n_samples`. A ten-token prompt with ten samples then needs 24
restoration forwards instead of 2,400. Add one clean cache and one noise-only forward for 26 calls in the
grid function. The plotting helper `trace_fact` makes one more clean call to get the baseline probability.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


@t.no_grad()
def activation_patching_mlp_grid(
    model,
    tokens: Float[Tensor, "1 seq"],
    subject_positions: list[int],
    target_id: int,
    noise: Float[Tensor, "n_samples n_subject d_model"],
) -> tuple[Float[Tensor, "n_layers seq"], float]:
    """P(target) when restoring the clean MLP output at each (layer, position) in subject-noised runs; and P with no
    restoration. Both are averaged over the noise samples."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    clean = capture_mlp_outputs(model, tokens)  # [n_layers, seq, d_model]
    n_samples, seq = noise.shape[0], tokens.shape[1]
    subject = t.tensor(subject_positions, device=tokens.device)

    def add_noise(embed, hook):
        sample = t.arange(embed.shape[0], device=embed.device) % n_samples
        embed[:, subject] += noise[sample]
        return embed

    noised = model.run_with_hooks(tokens.expand(n_samples, -1), fwd_hooks=[("hook_embed", add_noise)])
    p_noise = noised[:, -1].softmax(-1)[:, target_id].mean().item()

    rows = t.arange(seq * n_samples, device=tokens.device)
    restore_pos = rows // n_samples
    grid = t.zeros(model.cfg.n_layers, seq)
    for layer in range(model.cfg.n_layers):

        def restore(mlp_out, hook):
            mlp_out[rows, restore_pos] = clean[hook.layer(), restore_pos]
            return mlp_out

        logits = model.run_with_hooks(
            tokens.expand(seq * n_samples, -1),
            fwd_hooks=[("hook_embed", add_noise), (f"blocks.{layer}.hook_mlp_out", restore)],
        )
        probs = logits[:, -1].softmax(-1)[:, target_id]
        grid[layer] = probs.view(seq, n_samples).mean(-1).cpu()
    return grid, p_noise
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_activation_patching_mlp_grid(activation_patching_mlp_grid, model)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint (the noise hook)</summary>

The embedding tensor has shape `(batch, seq, d_model)`. How often do the same noise samples recur across
the batch? Pair each restoration with its noise-only run so the noise itself can't explain a difference.
</details>

<details>
<summary>Hint (the restore hook)</summary>

Pair each batch row with one position. What shape do you get when you index with both vectors at once?
Which axis of the clean cache do you need to select before you can copy those vectors?
</details>

Now run it on one fact. The noise scale is three times the standard deviation of the 50 known facts' subject-token embeddings.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def trace_fact(model, request: Request, noise_scale: float, n_samples: int = 10, seed: int = 0) -> dict:
    """Causal-trace one known fact: clean P, noised P, and the restoration grid."""
    tokens = model.to_tokens(request.text)
    subject_positions = locate_subject_tokens(model.tokenizer, request.text, request.subject)
    target_id = utils.target_token_ids(model, request.target_true)[0]
    generator = t.Generator(device=tokens.device).manual_seed(seed)
    noise = noise_scale * t.randn(n_samples, len(subject_positions), model.cfg.d_model, device=tokens.device,
                                  generator=generator)
    grid, p_noise = activation_patching_mlp_grid(model, tokens, subject_positions, target_id, noise)
    with t.no_grad():
        p_clean = model(tokens)[0, -1].softmax(-1)[target_id].item()
    return dict(grid=grid, p_noise=p_noise, p_clean=p_clean, subject_positions=subject_positions,
                n_tokens=tokens.shape[1], tokens=tokens[0])


if MAIN:
    subject_embeddings = t.cat(
        [model.W_E[model.to_tokens(r.text)[0, locate_subject_tokens(model.tokenizer, r.text, r.subject)]] for r in known_facts]
    )
    NOISE_SCALE = 3 * subject_embeddings.std().item()
    print(f"noise scale: {NOISE_SCALE:.3f}")
    example = trace_fact(model, known_facts[0], NOISE_SCALE)
    labels = [model.to_string(tok) + ("*" if i in example["subject_positions"] else "") for i, tok in enumerate(example["tokens"])]
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow((example["grid"] - example["p_noise"]).T[1:].numpy(), aspect="auto", cmap="Purples", vmin=0)
    ax.set(yticks=range(len(labels) - 1), xlabel="layer whose MLP output is restored",
           title=f"{known_facts[0].text!r} -> {known_facts[0].target_true!r}: P clean {example['p_clean']:.2f}, "
           f"noised {example['p_noise']:.2f}")
    ax.set_yticklabels(labels[1:])
    plt.colorbar(im, label="indirect effect")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/rome_trace_one_fact.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One fact is noisy. Meng et al.'s picture comes from averaging over many facts, grouped by where each token sits relative to the
subject (first subject token, middle, last, the token after, later tokens, the last token).

**Make a prediction first:** across 50 facts, which cells of the (position group × layer) grid will light up? Will restoring the
MLP output at a position *after* the subject ever recover the answer, and at which layers? Write your guess down before running
the next cell.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def grouped_effect(trace: dict) -> Float[Tensor, "n_groups n_layers"]:
    """Mean indirect effect in each of Meng et al.'s position groups (NaN where a prompt has no token in a group)."""
    effect = trace["grid"] - trace["p_noise"]
    groups = utils.position_groups(trace["n_tokens"], trace["subject_positions"])
    return t.stack([effect[:, g].mean(-1) if g else t.full((effect.shape[0],), float("nan")) for g in groups])


if MAIN:
    traces = [trace_fact(model, r, NOISE_SCALE) for r in tqdm(known_facts, desc="tracing")]
    tracing_effects = t.stack([grouped_effect(tr) for tr in traces])  # [n_facts, n_groups, n_layers]
    mean_tracing_effect = tracing_effects.nanmean(0)
    last_subject_effect = tracing_effects[:, 2]  # [n_facts, n_layers]: the row ROME uses
    TRACING_PEAK = int(last_subject_effect.mean(0).argmax())
    p_clean = np.mean([tr["p_clean"] for tr in traces])
    p_noise = np.mean([tr["p_noise"] for tr in traces])
    print(f"mean P(true object): clean {p_clean:.3f}, noised {p_noise:.3f}")
    print(f"largest mean effect at the last subject token: layer {TRACING_PEAK} ({last_subject_effect.mean(0).max():.3f})")
    print(f"largest mean effect at the last token: layer {mean_tracing_effect[5].argmax()} ({mean_tracing_effect[5].max():.3f})")
    fig, ax = plt.subplots(figsize=(10, 3.6), constrained_layout=True)
    utils.plot_trace_heatmap(ax, mean_tracing_effect, f"restoring one MLP output, mean over {len(traces)} known facts",
                             peak=TRACING_PEAK)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/rome_trace_heatmap.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which answer would you give for the peak layer if you could look only at the subject's last token?
What changes if you look at the prompt's last token?

<details>
<summary>Answer</summary>

The true object's mean first-token probability falls from 0.311 to 0.019 under noise. At the subject's
last token, restoring MLP0 helps most, adding 0.035. At the subject's first token the gain there is even
larger. The last prompt token peaks much later, at layer 17, with a gain of 0.007. The heatmap uses one
colour for zero and negative changes, so a pale cell can also mean that restoring the site hurt.

One interpretation is that MLP0 helps recover the identity of a noised token. This experiment can't locate
a stored fact. Meng et al. found a middle-layer peak with a different intervention, restoring a window of
ten consecutive layers. Those sites can interact. What would you expect if you restored all ten together?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Edit: ROME
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The four ingredients

ROME makes one edit $(s, r, o \to o^*)$, e.g. *(The Louvre, is in the city of, Paris → Rome)*, at one layer $\ell$, in four steps:

1. **The covariance $C$** of the layer's keys, estimated once from ordinary text. It's what tells `rome_update` which directions
   are common.
2. **The key $k^*$**: the MLP's key at the subject's last token. A key computed from one prompt partly reflects the prompt, so
   ROME averages it over the subject's prompt behind several short random prefixes ("I have been trying to get a hold of the
   latest. The Louvre is in the city of").
3. **The value $v^*$** is the MLP output we want at the subject's last token. ROME optimises a change
   $\delta$ to that output by gradient descent to increase the new object's probability.
4. **The write**: $\Delta W = $ `rome_update`$(W_{out}, k^*, v^*, C, b_{out})$.

Steps 1 and 4 are linear algebra you've already done. You'll build 1 to 3 in turn.

**Which layer?** Meng et al. choose the layer from causal tracing, and for GPT-2 Medium their code edits layer 8. We'll use
the same layer. Our own trace in section 2️⃣ doesn't single layer 8 out: the only large single-layer effect at the subject was
MLP0. Section 4️⃣ asks whether that matters, by editing at every layer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

ROME_LAYER = 8

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - estimate the key covariance

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `estimate_key_covariance`. For each requested layer it returns the uncentred second moment of the MLP keys,

$$
C_\ell = \frac{1}{N} \sum_{\text{tokens } j} k_j^{\top} k_j,
$$

over every real token of every text (truncated to `max_tokens` tokens). Process the texts in batches: tokenise each with
`utils.encode`, right-pad them into one tensor with `utils.pad_batch`, and use a mask so that padding tokens never enter the sum.
Read all the layers from one forward pass, and stop the forward pass after the last layer you need (`stop_at_layer`).

Meng et al. use the uncentred second moment, not the covariance: the constraint in `rome_update` is about $k\,\Delta W$ itself,
not about its deviation from the mean, and the mean key direction is exactly the one we most want to protect. We'll keep calling
it "the covariance", as the papers do.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


@t.no_grad()
def estimate_key_covariance(
    model, layers: list[int], texts: list[str], max_tokens: int = 128, batch_size: int = 32
) -> Float[Tensor, "n_layers d_mlp d_mlp"]:
    """Uncentred second moment of the MLP keys (blocks.{l}.mlp.hook_post) at each layer, over all real tokens."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    d = model.cfg.d_mlp
    cov = t.zeros(len(layers), d, d, device=model.cfg.device)
    n_tokens = 0
    names = [f"blocks.{layer}.mlp.hook_post" for layer in layers]
    for b in range(0, len(texts), batch_size):
        seqs = [utils.encode(model, text)[:max_tokens] for text in texts[b : b + batch_size]]
        tokens = utils.pad_batch(seqs, model.tokenizer.eos_token_id, model.cfg.device)
        lengths = t.tensor([len(s) for s in seqs], device=model.cfg.device)
        real = t.arange(tokens.shape[1], device=tokens.device)[None] < lengths[:, None]
        _, cache = model.run_with_cache(tokens, names_filter=lambda name: name in names, stop_at_layer=max(layers) + 1)
        for i, name in enumerate(names):
            keys = cache[name][real]  # [n_real_tokens, d_mlp]
            cov[i] += keys.T @ keys
        n_tokens += int(real.sum())
    return cov / n_tokens
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_estimate_key_covariance(estimate_key_covariance, model)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

With `lengths` the number of real tokens in each row, `real = t.arange(seq)[None] < lengths[:, None]` is a `(batch, seq)` mask,
and `cache[name][real]` picks out the real tokens' keys as one `(n_real, d_mlp)` matrix. Accumulate `keys.T @ keys` and the
count of real tokens, and divide at the end.
</details>

Now estimate it for every layer from 20,000 WikiText paragraphs (2.27 million tokens). All 24 matrices together take
1.6 GB.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    wikitext = utils.wikitext_contexts(20_000, seed=0)
    start = time.time()
    key_covariance = estimate_key_covariance(model, list(range(model.cfg.n_layers)), wikitext)
    n_wiki_tokens = sum(min(len(utils.encode(model, text)), 128) for text in wikitext)
    print(f"24 covariance matrices from {len(wikitext)} paragraphs ({n_wiki_tokens} tokens) in {time.time() - start:.0f}s")
    eigenvalues = t.linalg.eigvalsh(key_covariance[ROME_LAYER].double())
    print(f"layer {ROME_LAYER}: eigenvalues from {eigenvalues[0]:.2e} to {eigenvalues[-1]:.2e}; the top one is "
          f"{eigenvalues[-1] / eigenvalues.sum():.0%} of the trace")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The top eigenvalue is the "common direction" from section 1️⃣: GELU outputs share a large mean component, and the covariance-aware
write will mostly avoid it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - keys and values

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Given a padded batch of tokens and one position per row, return the MLP's key (`hook_post`) and output (`hook_mlp_out`) at that
position, at one layer. Process the batch in chunks of `batch_size` rows, and stop each forward pass after `layer`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


@t.no_grad()
def extract_mlp_keys_and_values(
    model, tokens: Tensor, positions: Tensor, layer: int, batch_size: int = 512
) -> tuple[Float[Tensor, "batch d_mlp"], Float[Tensor, "batch d_model"]]:
    """The MLP key and output at (row, positions[row]) for every row of tokens, at one layer."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    names = [f"blocks.{layer}.mlp.hook_post", f"blocks.{layer}.hook_mlp_out"]
    keys, values = [], []
    for b in range(0, len(tokens), batch_size):
        chunk = tokens[b : b + batch_size]
        _, cache = model.run_with_cache(chunk, names_filter=lambda name: name in names, stop_at_layer=layer + 1)
        rows = t.arange(len(chunk), device=tokens.device)
        keys.append(cache[names[0]][rows, positions[b : b + batch_size]])
        values.append(cache[names[1]][rows, positions[b : b + batch_size]])
    return t.cat(keys), t.cat(values)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_extract_mlp_keys_and_values(extract_mlp_keys_and_values, model)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - keys averaged over random prefixes

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

ROME's key for an edit is the key at the subject's last token, averaged over the request's prompt placed behind several random
prefixes. The prefixes are short samples from GPT-2 itself (one from each of five opening words), plus the empty prefix:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    prefixes = utils.make_prefixes(model, n_per_start=1, length=10, seed=0)
    for prefix in prefixes:
        print(repr(prefix + LOUVRE.text))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Implement `random_prefix_keys`. `utils.key_batch(model, requests, prefixes, locate_subject_tokens, position)` builds the token
batch for you: one row per (request, prefix), the position to read in each row (the subject's last token, or with
`position="last"` the prompt's last token), and the request each row belongs to. Read the keys with your
`extract_mlp_keys_and_values`, and average each request's rows.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def random_prefix_keys(
    model, requests: list[Request], layer: int, prefixes: list[str], position: str = "subject_last"
) -> Float[Tensor, "n_requests d_mlp"]:
    """Each request's key at `layer`, averaged over its prompt behind each prefix."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    tokens, positions, owner = utils.key_batch(model, requests, prefixes, locate_subject_tokens, position)
    keys, _ = extract_mlp_keys_and_values(model, tokens, positions, layer)
    summed = t.zeros(len(requests), model.cfg.d_mlp, device=keys.device).index_add(0, owner, keys)
    return summed / len(prefixes)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_random_prefix_keys(random_prefix_keys, model, locate_subject_tokens, Request)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Which tensor tells you which request each row belongs to? Think about grouping the keys with `index_add`
before you divide by the number of prefixes.
</details>

## Finding the value

Now the hard part: what should the subject's key output, so that the model says "Rome"? ROME answers this by optimisation. Add a
vector $\delta$ to the MLP's output at the subject's last token, in every prefixed prompt, and minimise

$$
\mathcal{L}(\delta) = \frac{1}{P}\sum_{p=1}^{P} -\overline{\log P}\big(o^* \mid x_p ; \delta\big)
\;+\; \lambda_{KL}\, D_{KL}\big(P(\cdot \mid \text{"}s\text{ is a"}) \,\big\|\, P(\cdot \mid \text{"}s\text{ is a"}; \delta)\big)
\;+\; \lambda_{wd} \frac{\|\delta\|^2}{\|v_0\|^2}.
$$

The first term rewards higher probability for the new object $o^*$ after each prefixed prompt $x_p$.
We average log-probabilities over the object's tokens, since “Brazilian Portuguese” takes several.
The second term penalises changing the next-token distribution after a different prompt (“The Louvre is a”).
This gives us a reason to check whether the edit spills over to other prompts as well. The third term penalises
large changes relative to the original MLP output $v_0$ at the subject in the unprefixed prompt. After each step
we clip $\delta$ to norm at most $4\|v_0\|$. Finally $v^* = v_0 + \delta$.

We use Meng et al.'s GPT-2 settings: 20 Adam steps at learning rate 0.5, $\lambda_{KL} = 0.0625$, $\lambda_{wd} = 0.5$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - optimise the value

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 30-40 minutes on this exercise.
> ```

Implement `optimize_value_delta` for many requests at once: each request gets its own row of `delta`, and since no request's loss
depends on another's $\delta$, summing the losses and taking one Adam step is the same as optimising them separately (Adam
works element by element). The tokenisation is done for you by `utils.build_value_batch`: read the `ValueBatch` docstring in
`utils.py`. Each request has one row per prefix (its prompt followed by all but the last token of the new object) and one row
for its KL prompt.

Two tricks keep this fast and small:

- **No hooks.** Adding $\delta$ to the MLP's output at layer $\ell$ is the same as adding it to the residual stream right after
  block $\ell$ (`blocks.{l}.hook_resid_post`). So compute that residual stream once, without gradients, and in each step run only
  the blocks above $\ell$: `model(resid, start_at_layer=layer + 1, stop_at_layer=n_layers)` returns the final residual stream.
- **Unembed only what you need.** Logits for every position of a big batch don't fit in memory, and you need them at only a few
  positions. `final_logits(model, resid, rows, positions)` (below) applies the final layer norm and unembedding at chosen
  positions only.

The function returns `delta` (detached) and each request's NLL term from the last step.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def final_logits(model, resid: Tensor, rows: Tensor, positions: Tensor) -> Tensor:
    """Logits at (rows[i], positions[i]) of a final residual stream, without unembedding the rest of the batch."""
    return model.unembed(model.ln_final(resid[rows, positions][:, None]))[:, 0]


def optimize_value_delta(
    model,
    batch: utils.ValueBatch,
    layer: int,
    reference_norm: Float[Tensor, "n_requests"],
    *,
    steps: int = 20,
    lr: float = 0.5,
    kl_weight: float = 0.0625,
    weight_decay: float = 0.5,
    clamp_factor: float = 4.0,
) -> tuple[Float[Tensor, "n_requests d_model"], Float[Tensor, "n_requests"]]:
    """ROME's value optimisation for every request in the batch. `reference_norm` is |v_0| for each request (it scales the
    weight decay and the clamp). Returns (delta, NLL per request at the last step)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n, n_layers = batch.n_requests, model.cfg.n_layers
    dev = batch.tokens.device
    rows = t.arange(len(batch.tokens), device=dev)
    kl_rows = batch.n_context + t.arange(n, device=dev)
    name = f"blocks.{layer}.hook_resid_post"
    with t.no_grad():
        _, cache = model.run_with_cache(batch.tokens, names_filter=[name], stop_at_layer=layer + 1)
        resid_post = cache[name]
        clean = model(resid_post, start_at_layer=layer + 1, stop_at_layer=n_layers)
        base_kl = final_logits(model, clean, kl_rows, batch.kl_last).log_softmax(-1)
    context_owner = batch.owner[: batch.n_context]
    ones = t.ones(len(batch.target_rows), device=dev)
    tokens_per_row = t.zeros(batch.n_context, device=dev).index_add(0, batch.target_rows, ones)
    rows_per_request = t.zeros(n, device=dev).index_add(0, context_owner, t.ones(batch.n_context, device=dev))

    delta = t.zeros(n, model.cfg.d_model, device=dev, requires_grad=True)
    opt = t.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        edited = resid_post.index_put((rows, batch.edit_pos), delta[batch.owner], accumulate=True)
        resid = model(edited, start_at_layer=layer + 1, stop_at_layer=n_layers)
        # NLL of the new object: mean over each row's target tokens, then over each request's rows
        logp = final_logits(model, resid, batch.target_rows, batch.target_pos).log_softmax(-1)
        token_logp = logp.gather(-1, batch.target_ids[:, None]).squeeze(-1)
        row_logp = t.zeros(batch.n_context, device=dev).index_add(0, batch.target_rows, token_logp) / tokens_per_row
        nll = -t.zeros(n, device=dev).index_add(0, context_owner, row_logp) / rows_per_request
        # KL on "{subject} is a", and weight decay
        kl_logp = final_logits(model, resid, kl_rows, batch.kl_last).log_softmax(-1)
        kl = (base_kl.exp() * (base_kl - kl_logp)).sum(-1)
        decay = weight_decay * delta.norm(dim=-1) ** 2 / reference_norm**2
        loss = (nll + kl_weight * kl + decay).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with t.no_grad():  # clip each request's delta to norm clamp_factor * |v_0|
            scale = (clamp_factor * reference_norm / delta.norm(dim=-1).clamp_min(1e-12)).clamp(max=1.0)
            delta.mul_(scale[:, None])
    return delta.detach(), nll.detach()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_optimize_value_delta(optimize_value_delta, model, utils.build_value_batch, locate_subject_tokens, Request)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint (adding delta without hooks)</summary>

Each row needs its own edit position and the delta of its owner. Which two index tensors would you
give to the out-of-place `index_put`, and how can you make it add to the existing value?
</details>

<details>
<summary>Hint (the NLL)</summary>

`batch.target_rows`, `batch.target_pos` and `batch.target_ids` list every target token in the batch: its row, the position whose
logits predict it, and its id. Get the log-prob of each, then average twice with `index_add`: over each row's tokens (divide by
the number of tokens in the row), then over each request's rows (divide by the number of prefixes).
</details>

<details>
<summary>Hint (the clamp)</summary>

After an optimiser step, compare each row's norm with its limit. What scale brings a long vector back to
the boundary while leaving vectors inside it untouched? Do this outside the gradient calculation.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - controls and temporary edits

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Two small tools before we put ROME together.

`make_same_norm_random_rank_one` is our first control: a rank-one update with Gaussian factors, scaled to a given Frobenius norm.
If a random change of the same size also "edits" the fact, the edit's success says nothing about ROME. Seed it with its own
`t.Generator`, so the control is reproducible.

`temporary_mlp_weight_edit` is a context manager that adds `delta` to layer `layer`'s `W_out` and restores the original weights
on exit, *even if the body raises an exception*: a crashed evaluation that leaves an edit in the model silently corrupts every
later number. Raise a `ValueError` before touching anything if `delta`'s shape doesn't match `W_out`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def make_same_norm_random_rank_one(
    shape: tuple[int, int], target_norm: float, *, seed: int = 0, device: t.device | str = "cpu"
) -> Float[Tensor, "d_in d_out"]:
    """A seeded random rank-one matrix with Frobenius norm target_norm."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    u = t.randn(shape[0], generator=generator)
    v = t.randn(shape[1], generator=generator)
    delta = t.outer(u, v)
    return (delta * (target_norm / delta.norm())).to(device)
    # END SOLUTION


@contextmanager
def temporary_mlp_weight_edit(model, layer: int, delta: Float[Tensor, "d_mlp d_model"]) -> Iterator[None]:
    """Add delta to blocks[layer].mlp.W_out inside the with-block; always restore the original weights."""
    # EXERCISE
    # raise NotImplementedError()
    # yield
    # END EXERCISE
    # SOLUTION
    W_out = model.blocks[layer].mlp.W_out
    if delta.shape != W_out.shape:
        raise ValueError(f"delta has shape {tuple(delta.shape)}, but W_out has shape {tuple(W_out.shape)}")
    original = W_out.data.clone()
    W_out.data += delta.to(W_out.device, W_out.dtype)
    try:
        yield
    finally:
        W_out.data.copy_(original)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_make_same_norm_random_rank_one(make_same_norm_random_rank_one)
    tests.test_temporary_mlp_weight_edit(temporary_mlp_weight_edit)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Putting ROME together

Here are all four ingredients together. `rome_edit` returns the update for one request using your `rome_update`;
`rome_factors` does the same for a list of requests at once (each edit made independently, on the unedited model) and returns
each update in factored form, $\Delta W_i = u_i r_i^\top$, since 200 full $4096 \times 1024$ matrices would take 3.4 GB. With
`position="last"`, both put the key and the value at the prompt's last token instead of the subject's: that's our
wrong-position control.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

ROW_LAYER_BUDGET = 1200  # batch rows x layers run above the edit: bounds the value optimisation's activation memory


def edit_chunk(model, layer: int, n_prefixes: int) -> int:
    """How many requests to optimise at once: the backward pass stores activations for every row and every later layer."""
    layers_above = max(model.cfg.n_layers - layer - 1, 1)
    return max(1, min(64, ROW_LAYER_BUDGET // ((n_prefixes + 1) * layers_above)))


def subject_keys_and_values(model, requests: list[Request], layer: int, position: str = "subject_last"):
    """Key and MLP output at the edit position of each request's own (unprefixed) prompt."""
    tokens, positions, _ = utils.key_batch(model, requests, [""], locate_subject_tokens, position)
    return extract_mlp_keys_and_values(model, tokens, positions, layer)


def rome_values(model, requests: list[Request], layer: int, prefixes: list[str], position: str = "subject_last",
                **kwargs) -> tuple[Tensor, Tensor, Tensor]:
    """Steps 2 and 3 for many requests at once: each one's prefix-averaged key k*, its value v* = v_0 + delta, and the
    final NLL of the new object."""
    keys, values, nlls = [], [], []
    size = edit_chunk(model, layer, len(prefixes))
    for c in range(0, len(requests), size):
        chunk = requests[c : c + size]
        keys.append(random_prefix_keys(model, chunk, layer, prefixes, position))
        _, v0 = subject_keys_and_values(model, chunk, layer, position)
        batch = utils.build_value_batch(model, chunk, prefixes, locate_subject_tokens, position)
        delta, nll = optimize_value_delta(model, batch, layer, v0.norm(dim=-1), **kwargs)
        values.append(v0 + delta)
        nlls.append(nll)
    return t.cat(keys), t.cat(values), t.cat(nlls)


def rome_factors_from(model, layer: int, keys: Tensor, values: Tensor, cov: Tensor) -> tuple[Tensor, Tensor]:
    """Step 4 in factored form: rome_update(W_out, keys[i], values[i], cov, b_out) == outer(u[i], r[i])."""
    mlp = model.blocks[layer].mlp
    u = covariance_preconditioned_key(keys, cov)
    r = (values - (keys @ mlp.W_out.data + mlp.b_out.data)) / (u * keys).sum(-1, keepdim=True)
    return u, r


def rome_edit(model, request: Request, layer: int, prefixes: list[str], cov: Tensor, position: str = "subject_last",
              **kwargs) -> Float[Tensor, "d_mlp d_model"]:
    """ROME's update to blocks[layer].mlp.W_out for one request."""
    keys, values, _ = rome_values(model, [request], layer, prefixes, position, **kwargs)
    mlp = model.blocks[layer].mlp
    return rome_update(mlp.W_out.data, keys[0], values[0], cov, mlp.b_out.data)


def rome_factors(model, requests: list[Request], layer: int, prefixes: list[str], cov: Tensor,
                 position: str = "subject_last", **kwargs) -> tuple[Tensor, Tensor, Tensor]:
    """Independent ROME edits for many requests: update i is outer(u[i], r[i]). Also returns each value's final NLL."""
    keys, values, nll = rome_values(model, requests, layer, prefixes, position, **kwargs)
    return (*rome_factors_from(model, layer, keys, values, cov), nll)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Scoring an edit

Meng et al. score an edit on CounterFact with four numbers. For a request $(s, r, o \to o^*)$:

- **Efficacy**: on the rewrite prompt itself, is $P(o^*) > P(o)$?
- **Paraphrase** (generalisation): the same comparison on the paraphrase prompts, which the edit never saw.
- **Neighbourhood specificity**: on prompts about *other* subjects whose true object is also $o$ (other French speakers), is
  $P(o) > P(o^*)$ still? A good edit changes one fact, not the object's whole neighbourhood.
- **Fluency**: the n-gram entropy of text the model generates about the subject. An edit that makes the model repeat "Rome Rome
  Rome" can score perfectly on the first three and still have broken something.

Each score is averaged within a request first (a request has one rewrite prompt, two paraphrases and ten neighbours), then over
requests. Objects can be several tokens long, so "$P(o)$" means the geometric mean of the object's token probabilities, i.e. we
compare mean token log-probs, as Meng et al. do.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - efficacy and paraphrase scores

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `continuation_logprobs`: for each (prompt, target) pair, the mean log-prob of the target's tokens after the prompt. Put
each prompt and its target in one sequence (`utils.encode(model, prompt) + utils.target_token_ids(model, target)`), pad the batch
with `utils.pad_batch`, run it once with the given hooks, and read the log-probs of the target tokens. Remember that the logits at
position $i$ predict token $i + 1$.

Then implement `efficacy_scores`: given log-probs of the new and true objects for a list of prompts, and which request each
prompt belongs to, return the mean over requests of the fraction of that request's prompts on which the new object wins.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


@t.no_grad()
def continuation_logprobs(model, prompts: list[str], targets: list[str], fwd_hooks=()) -> Float[Tensor, "n"]:
    """Mean log-prob of each target's tokens after its prompt."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    seqs, spans = [], []
    for prompt, target in zip(prompts, targets):
        prompt_ids, target_ids = utils.encode(model, prompt), utils.target_token_ids(model, target)
        seqs.append(prompt_ids + target_ids)
        spans.append((len(prompt_ids), target_ids))
    tokens = utils.pad_batch(seqs, model.tokenizer.eos_token_id, model.cfg.device)
    logp = model.run_with_hooks(tokens, fwd_hooks=list(fwd_hooks)).log_softmax(-1)
    out = []
    for i, (n_prompt, target_ids) in enumerate(spans):
        ids = t.tensor(target_ids, device=logp.device)
        out.append(logp[i, n_prompt - 1 : n_prompt - 1 + len(ids)].gather(-1, ids[:, None]).mean())
    return t.stack(out)
    # END SOLUTION


def efficacy_scores(new_logp: Tensor, true_logp: Tensor, owner: Tensor) -> float:
    """Mean over requests of the fraction of each request's prompts where the new object beats the true one."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    success = (new_logp > true_logp).float().cpu()
    owner = owner.cpu()
    n = int(owner.max()) + 1
    per_request = t.zeros(n).index_add(0, owner, success) / t.zeros(n).index_add(0, owner, t.ones(len(owner)))
    return per_request.mean().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_continuation_logprobs(continuation_logprobs, model)
    tests.test_efficacy_scores(efficacy_scores)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

If the prompt has `n` tokens (BOS included), the target's tokens sit at positions `n, ..., n + len(target) - 1`, so their
log-probs are in the logits at positions `n - 1, ..., n + len(target) - 2`. Right padding never changes logits at earlier
positions, so you don't need an attention mask.
</details>

`request_logprobs` (below) gathers the prompts of one kind for a list of requests and scores both objects with your
`continuation_logprobs`. If you pass `edits=(layer, u, r)`, each request is scored under its own rank-one edit, using
`utils.rank_one_hooks`: since $\Delta W = u\, r^\top$ changes the MLP's output by $(k \cdot u)\, r$, a hook can apply a different
edit to every row of a batch without touching the weights.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


@t.no_grad()
def request_logprobs(model, requests: list[Request], kind: str, edits=None, batch_size: int = 128):
    """log P(new) and log P(true) on every prompt of one kind ("rewrite", "paraphrase", "neighbour"), and each prompt's
    request. With edits = (layer, u, r), request i is scored under the edit outer(u[i], r[i])."""
    prompts, targets, owner = [], [], []
    for i, req in enumerate(requests):
        for prompt in {"rewrite": [req.text], "paraphrase": req.paraphrases, "neighbour": req.neighbours}[kind]:
            prompts += [prompt, prompt]
            targets += [req.target_new, req.target_true]
            owner += [i, i]
    out = []
    for b in range(0, len(prompts), batch_size):
        hooks = []
        if edits is not None:
            layer, u, r = edits
            hooks = utils.rank_one_hooks(layer, u, r, t.tensor(owner[b : b + batch_size], device=u.device))
        out.append(continuation_logprobs(model, prompts[b : b + batch_size], targets[b : b + batch_size], hooks))
    logp = t.cat(out).view(-1, 2).cpu()
    return logp[:, 0], logp[:, 1], t.tensor(owner[::2])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now make the Louvre edit at layer 8, and look at what changed.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    torch_seed = t.manual_seed(0)
    louvre_delta = rome_edit(model, LOUVRE, ROME_LAYER, prefixes, key_covariance[ROME_LAYER])
    W_out = model.blocks[ROME_LAYER].mlp.W_out
    louvre_rel_norm = (louvre_delta.norm() / W_out.norm()).item()
    print(f"|delta W| / |W_out| = {louvre_rel_norm:.4f}, rank {t.linalg.matrix_rank(louvre_delta).item()}")

    show = [LOUVRE.text, *LOUVRE.paraphrases[:4], LOUVRE.neighbours[0], LOUVRE.neighbours[1], "The Colosseum is in the city of"]
    rows = []
    for edited in [False, True]:
        with temporary_mlp_weight_edit(model, ROME_LAYER, louvre_delta if edited else t.zeros_like(W_out)):
            for target in ["Paris", "Rome"]:
                rows.append(continuation_logprobs(model, show, [target] * len(show)).exp().cpu())
    louvre_table = pd.DataFrame(
        {"P(Paris) before": rows[0], "P(Rome) before": rows[1], "P(Paris) after": rows[2], "P(Rome) after": rows[3]},
        index=show,
    )
    display(louvre_table.style.format("{:.3f}").background_gradient(cmap="Purples", vmin=0, vmax=1))

    with temporary_mlp_weight_edit(model, ROME_LAYER, louvre_delta):
        new, true, owner = request_logprobs(model, [LOUVRE], "paraphrase")
        louvre_paraphrase = efficacy_scores(new, true, owner)
        new, true, owner = request_logprobs(model, [LOUVRE], "neighbour")
        louvre_neighbours = efficacy_scores(true, new, owner)
        louvre_text = utils.generate(model, ["The Louvre is"], n_tokens=40, seed=0)[0]
    print(f"Rome beats Paris on {louvre_paraphrase:.0%} of the 20 held-out paraphrases; Paris still beats Rome on "
          f"{louvre_neighbours:.0%} of the 10 Paris landmarks.")
    print("Edited model:", repr(louvre_text))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One rank-one change, 3% of `W_out`'s norm, takes P(Rome) on the edit prompt from 0.018 to 0.964.
Rome beats Paris on all 20 held-out paraphrases. Yet “The city where the Louvre is located is” gives
Rome only 0.007. It counts because Paris has fallen below 0.001. Paris still beats Rome on all ten Paris
landmarks, including the Eiffel Tower at P(Paris) = 0.68. Read the generation too. It turns the Louvre
into an ancient city in Rome.

Look at the Colosseum row too: its P(Rome) rose from 0.570 to 0.692. That's harmless here, since the Colosseum *is* in Rome, but
it shows that the edit isn't perfectly confined to its key: the new value leaks a little into other prompts that end in a city.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - neighbourhood specificity

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `neighbourhood_specificity`: the mean over requests of the fraction of each request's neighbourhood prompts on which the
*true* object still beats the new one. (One line, if you reuse `efficacy_scores`.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def neighbourhood_specificity(new_logp: Tensor, true_logp: Tensor, owner: Tensor) -> float:
    """Mean over requests of the fraction of neighbourhood prompts where the true object still beats the new one."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return efficacy_scores(true_logp, new_logp, owner)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_neighbourhood_specificity(neighbourhood_specificity)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - fluency

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Meng et al. measure fluency as the n-gram entropy of generated text: split it into words, count the bigrams and trigrams, compute
the entropy (in bits) of each frequency distribution, and take the weighted mean with weights $2/3$ for bigrams and $4/3$ for
trigrams. Repetitive text has few distinct n-grams, so low entropy.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def ngram_entropy(text: str, ns: tuple[int, ...] = (2, 3), weights: tuple[float, ...] = (2 / 3, 4 / 3)) -> float:
    """Weighted mean of the entropies (bits) of the text's n-gram frequency distributions."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    words = text.split()
    entropies = []
    for n in ns:
        counts = Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
        freqs = t.tensor(list(counts.values()), dtype=t.float64)
        freqs = freqs / freqs.sum()
        entropies.append(-(freqs * freqs.log2()).sum().item())
    return sum(w * h for w, h in zip(weights, entropies)) / sum(weights)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ngram_entropy(ngram_entropy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## ROME on 200 CounterFact edits

One edit is an anecdote. Now make 200 independent edits (the first 200 cases of our shuffle, known or not, as Meng et al. do)
and score them, next to three references:

- **Unedited**: the same prompts with no edit. Efficacy and paraphrase are rarely zero, because CounterFact's new objects are
  sometimes plausible.
- **Random rank-one**: for each request, a random rank-one update with the same Frobenius norm as its ROME update, at the same
  layer (your `make_same_norm_random_rank_one`). It tells you how much a change of that size does by accident.
- **Wrong position**: the full ROME procedure, but with the key and the value at the prompt's last token instead of the
  subject's last token.

Fluency is measured on 20 of the requests: one 50-token generation each, from a generation prompt about the subject.

**Make a prediction first:** which of the four rows do you expect to have the highest *paraphrase* score, and which the lowest
neighbourhood specificity? Think about what a key at the prompt's last token represents.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def evaluate_edits(model, requests: list[Request], edits=None, n_fluency: int = 20) -> dict[str, float]:
    """CounterFact scores for independent edits (edits = (layer, u, r), or None for the unedited model)."""
    scores = {}
    new, true, owner = request_logprobs(model, requests, "rewrite", edits)
    scores["efficacy"] = efficacy_scores(new, true, owner)
    new, true, owner = request_logprobs(model, requests, "paraphrase", edits)
    scores["paraphrase"] = efficacy_scores(new, true, owner)
    new, true, owner = request_logprobs(model, requests, "neighbour", edits)
    scores["specificity"] = neighbourhood_specificity(new, true, owner)
    if not n_fluency:
        return scores
    entropies = []
    for i, req in enumerate(requests[:n_fluency]):
        hooks = []
        if edits is not None:
            layer, u, r = edits
            hooks = utils.rank_one_hooks(layer, u[i : i + 1], r[i : i + 1], t.zeros(1, dtype=t.long, device=u.device))
        text = utils.generate(model, req.generation_prompts[:1], n_tokens=50, seed=i, fwd_hooks=hooks)[0]
        entropies.append(ngram_entropy(text))
    scores["fluency"] = float(np.mean(entropies))
    return scores


def random_factors_like(u: Tensor, r: Tensor, seed: int = 0) -> tuple[Tensor, Tensor]:
    """For each ROME update outer(u[i], r[i]), a random rank-one update with the same Frobenius norm, in factored form."""
    us, rs = [], []
    for i in range(len(u)):
        delta = make_same_norm_random_rank_one((u.shape[1], r.shape[1]), (u[i].norm() * r[i].norm()).item(), seed=seed + i,
                                               device=u.device)
        row = delta[delta.norm(dim=1).argmax()]  # delta = outer(a, b) has every row parallel to b
        us.append(delta @ row / (row @ row))
        rs.append(row)
    return t.stack(us).to(u.device), t.stack(rs).to(r.device)


if MAIN:
    eval_cases = cases[:200]
    start = time.time()
    rome_keys, rome_vstar, rome_nll = rome_values(model, eval_cases, ROME_LAYER, prefixes)
    rome_u, rome_r = rome_factors_from(model, ROME_LAYER, rome_keys, rome_vstar, key_covariance[ROME_LAYER])
    wrong_u, wrong_r, _ = rome_factors(model, eval_cases, ROME_LAYER, prefixes, key_covariance[ROME_LAYER], position="last")
    random_u, random_r = random_factors_like(rome_u, rome_r)
    print(f"{2 * len(eval_cases)} edits in {time.time() - start:.0f}s; mean final NLL of the new object {rome_nll.mean():.3f}")
    part3_results = {
        "unedited": evaluate_edits(model, eval_cases),
        "ROME": evaluate_edits(model, eval_cases, (ROME_LAYER, rome_u, rome_r)),
        "random rank-one (same norm)": evaluate_edits(model, eval_cases, (ROME_LAYER, random_u, random_r)),
        "wrong position (last token)": evaluate_edits(model, eval_cases, (ROME_LAYER, wrong_u, wrong_r)),
    }
    part3_table = pd.DataFrame(part3_results).T
    part3_table["mean |delta W| / |W_out|"] = [
        0.0,
        *[((u.norm(dim=-1) * r.norm(dim=-1)).mean() / model.blocks[ROME_LAYER].mlp.W_out.norm()).item()
          for u, r in [(rome_u, rome_r), (random_u, random_r), (wrong_u, wrong_r)]],
    ]
    display(part3_table.style.format("{:.3f}"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
If you could see only efficacy, could you tell which token we edited? Which other columns help?

<details>
<summary>Answer</summary>

Even before editing, the new object wins on 23.5% of rewrite prompts and 27.5% of paraphrases. The
same-norm random update changes little. At layer 8 both targeted edits win all 200 rewrite comparisons.

Now change the wording. The subject edit wins 80.8% of the paraphrase comparisons, the prompt-last
edit 33.3%. On neighbouring prompts, the true object wins 79.3% before editing, 78.4% after the subject
edit and 63.9% after the prompt-last edit. Neither targeted edit shows a large drop in n-gram entropy on
our 20 generations.

One hypothesis is that a key at the last prompt token depends on wording shared across subjects. That
could explain weaker transfer to paraphrases and more spillover to neighbours. The scores alone don't tell
us what the key encodes. How could you test that explanation with pairs of prompts?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Does Tracing Pick the Editing Layer?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Layer 8 did well on the 200 edits. Would tracing have led you to that layer? Hase, Bansal, Kim and
Ghandeharioun (2023, [*Does Localization Inform Editing?*](https://arxiv.org/abs/2301.04213)) tested how
closely editing success follows a tracing effect. We'll compare the curves across layers, then compare
individual facts within each layer.

Take the first 30 of the 50 facts we traced. At each layer, make 30 independent ROME edits and a same-norm
random control for each. At even-numbered layers also edit at the prompt's last token. Score each edit by
how often the new object beats the original on the two paraphrases.

The figure puts the two halves of "locate, then edit" side by side. On the left, the tracing map from section 2️⃣. On the right,
paraphrase success for edits at each layer, with the controls on the same axes, and (thin dashed lines, right-hand scale) the two
rows of the tracing map that matter here: the last subject token, where ROME writes, and the last token, where the wrong-position
control writes.

This is the lesson's most expensive cell, about 36 value optimisations of 30 facts each.

**Make a prediction first:** go back to the range of layers you wrote down at the start. Then, for each of the three edit curves
(ROME at the subject, the wrong-position edit at the last token, and random), sketch paraphrase success against layer. Which row
of the tracing map, if any, do you expect each curve to follow?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


@t.no_grad()
def per_request_success(model, requests: list[Request], kind: str, edits) -> Tensor:
    """For each request, the fraction of its prompts of this kind on which the new object beats the true one."""
    new, true, owner = request_logprobs(model, requests, kind, edits)
    n = len(requests)
    return t.zeros(n).index_add(0, owner, (new > true).float()) / t.zeros(n).index_add(0, owner, t.ones(len(owner)))


if MAIN:
    sweep_facts = known_facts[:30]
    wrong_layers = list(range(0, model.cfg.n_layers, 2))
    start = time.time()
    sweep = {name: t.full((model.cfg.n_layers, len(sweep_facts)), float("nan"))
             for name in ["ROME", "random rank-one", "wrong position"]}
    for layer in tqdm(range(model.cfg.n_layers), desc="layer sweep"):
        cov = key_covariance[layer]
        u, r, _ = rome_factors(model, sweep_facts, layer, prefixes, cov)
        sweep["ROME"][layer] = per_request_success(model, sweep_facts, "paraphrase", (layer, u, r))
        sweep["random rank-one"][layer] = per_request_success(model, sweep_facts, "paraphrase",
                                                              (layer, *random_factors_like(u, r, seed=1000 * layer)))
        if layer in wrong_layers:
            u, r, _ = rome_factors(model, sweep_facts, layer, prefixes, cov, position="last")
            sweep["wrong position"][layer] = per_request_success(model, sweep_facts, "paraphrase", (layer, u, r))
    print(f"layer sweep: {time.time() - start:.0f}s")
    sweep_mean = {name: s.mean(-1) for name, s in sweep.items()}
    for name, mean in sweep_mean.items():
        print(f"{name + ' paraphrase by layer:':<38}", " ".join("  - " if x != x else f"{x:.2f}" for x in mean.tolist()))
    subject_row, last_row = last_subject_effect.mean(0), mean_tracing_effect[5]
    print(f"{'tracing effect, last subject token:':<38}", " ".join(f"{x:.3f}" for x in subject_row.tolist()))
    print(f"{'tracing effect, last token:':<38}", " ".join(f"{x:.3f}" for x in last_row.tolist()))

    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.1, 1]}, constrained_layout=True)
    utils.plot_trace_heatmap(axes[0], mean_tracing_effect,
                             f"Locate: causal tracing over {len(known_facts)} known facts", peak=TRACING_PEAK)
    layers = np.arange(model.cfg.n_layers)
    colours = {"ROME": "#5a189a", "wrong position": "#e85d04", "random rank-one": "#6c757d"}
    for name, success in sweep.items():
        keep = ~success[:, 0].isnan()
        mean = success[keep].mean(-1).numpy()
        sem = success[keep].std(-1).numpy() / np.sqrt(success.shape[1])
        axes[1].plot(layers[keep.numpy()], mean, "o-", color=colours[name], label=f"edit: {name}", ms=4)
        axes[1].fill_between(layers[keep.numpy()], mean - sem, mean + sem, color=colours[name], alpha=0.15)
    axes[1].axvline(ROME_LAYER, color="#adb5bd", ls=":", lw=1)
    axes[1].text(ROME_LAYER + 0.2, 1.0, f"ROME's layer ({ROME_LAYER})", fontsize=8, color="#6c757d", va="top")
    axes[1].set(xlabel="layer edited", ylabel="paraphrase success", ylim=(-0.02, 1.02),
                title=f"Edit: paraphrase success of {len(sweep_facts)} edits per layer")
    twin = axes[1].twinx()
    twin.plot(layers, subject_row.numpy(), "--", color="#5a189a", lw=1, alpha=0.7, label="trace: last subject token")
    twin.plot(layers, last_row.numpy(), "--", color="#e85d04", lw=1, alpha=0.7, label="trace: last token")
    twin.set_ylabel("tracing effect (dashed)")
    twin.set_ylim(bottom=min(0.0, float(min(subject_row.min(), last_row.min()))) * 1.1)
    handles = axes[1].get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc="outside lower right", ncol=5, fontsize=8)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/rome_signature.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Where do the two purple curves peak, and how closely do they track each other over the next nine layers?

<details>
<summary>Answer</summary>

**Both peak at layer 0.** The dashed purple curve averages restoration effects at the last subject token
over 50 facts. The solid one averages paraphrase success over the first 30. Here the layer with the highest
mean trace also has the highest mean edit score, 0.97.

- **Layers 1 to 9.** The restoration effects are much smaller. Edit success still runs from 0.63 to 0.75
  (0.67 at layer 8), some 22 to 34 percentage points below the peak. Even a small trace can accompany a
  useful edit.
- **Later layers.** Subject edits score 0.33 to 0.38 at layers 16 to 22 and 0.00 at 23. Once the last
  attention layer has run, a change confined to an earlier token can't reach the final position. A weight
  edit can still affect other positions directly, so the zero is an observation about these edits.
- **Prompt-last edits.** The orange curve starts climbing around layer 10, before the faint late band in
  the dashed orange trace. By layer 18 it beats the subject edit (0.48 against 0.33) and reaches 0.80 at 22.
- **Random edits.** The grey curve stays at zero. Matching the update norm doesn't reproduce either curve.

So tracing picks the best layer in this comparison. How much does it tell us about which *facts* edit well
at that layer?
</details>

## Does the tracing effect predict which facts edit well?

Match each edit to the trace for the **same fact and layer**. First fit a separate mean edit score
for every layer using a one-hot code. Then add one predictor, the tracing effect for that fact at that layer.
This lets each layer keep its own intercept but fits one common slope. The gain in $R^2$ measures the extra
linear fit on these same examples.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the R² gain from tracing

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `r2_gain_from_tracing`. Given flat tensors with one entry per (fact, layer) pair, fit two least-squares regressions
(`t.linalg.lstsq`) of `success`: one on a one-hot encoding of `layer`, and one on the one-hot encoding plus a column holding the
tracing `effect`. Return both $R^2$ values. (The one-hot columns sum to one, so they already contain an intercept.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def r2_gain_from_tracing(layer: Tensor, effect: Tensor, success: Tensor) -> tuple[float, float]:
    """R^2 of success regressed on layer (one-hot), and on layer (one-hot) plus the tracing effect."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    onehot = t.nn.functional.one_hot(layer.long()).double()
    y = success.double()

    def r2(X: Tensor) -> float:
        coef = t.linalg.lstsq(X, y[:, None]).solution
        resid = y - (X @ coef).squeeze(-1)
        return 1 - (resid**2).sum().item() / ((y - y.mean()) ** 2).sum().item()

    return r2(onehot), r2(t.cat([onehot, effect.double()[:, None]], dim=1))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_r2_gain_from_tracing(r2_gain_from_tracing)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Which columns give the fitted model a distinct mean for each layer? Use float64 and compute $R^2$
from the residual sum of squares relative to the variation around the overall mean.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    n_facts = len(sweep_facts)
    flat_layer = t.arange(model.cfg.n_layers).repeat_interleave(n_facts)
    flat_effect = last_subject_effect[:n_facts].T.reshape(-1)  # [n_layers * n_facts], layer-major like the sweep
    flat_success = sweep["ROME"].reshape(-1)
    r2_layer, r2_both = r2_gain_from_tracing(flat_layer, flat_effect, flat_success)
    overall_r = t.corrcoef(t.stack([flat_effect, flat_success]))[0, 1].item()
    print(f"R^2 from the layer alone:              {r2_layer:.3f}")
    print(f"R^2 from the layer + tracing effect:   {r2_both:.3f}   (gain {r2_both - r2_layer:.4f})")
    print(f"correlation of tracing effect and success over all (fact, layer) pairs: {overall_r:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
How could the two curves peak together and yet tracing add so little to the regression?

<details>
<summary>Answer</summary>

Over 720 pairs (30 facts × 24 layers), the layer alone gives $R^2 = 0.215$. Adding the trace raises
it by 0.0001. The correlation across all pairs is 0.108.

Imagine every layer has a different mean score, and within a layer we randomly shuffle which fact gets
which trace. The peaks would still coincide because the shuffle preserves the means. The layer indicators
already account for those means. What the extra slope can capture is whether an unusually large trace for
one fact goes with unusually high success *within* its layer.

We find very little such signal with a shared linear slope. This fit doesn't test other relationships or
predictive performance on new facts.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ MEMIT
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Many edits at once

ROME edits one fact. To edit a hundred, the obvious thing is to run ROME a hundred times, each on the model the previous edits
left behind. Each edit is a rank-one write that protects the keys in $C$, but $C$ was estimated on the *unedited* model and says
nothing about the other 99 subjects' keys: edit 57 can overwrite part of edit 12.

**MEMIT** (Mass-Editing Memory in a Transformer, [Meng et al., 2023](https://arxiv.org/abs/2210.07229))
fits all the requests together at each layer. For $n$ requests and layers $\ell_1 < \dots < \ell_L$ (here 4 to 8),
we'll do the following.

1. **Targets.** At the subject's last token in layer $\ell_L$, optimise a change $\delta_i$ to the residual
   stream to increase the new object's probability. For each request, set $z_i = h_i^{\ell_L} + \delta_i$.
   We now scale the clip by the norm of the residual stream. MEMIT clips at $0.75\,\|h_i^{\ell_L}\|$,
   where ROME clipped at $4\|v_0\|$.
2. **Spread.** Go through the layers in order. At layer $\ell_j$, compute every request's key $k_i$ (averaged over the random
   prefixes) and the remaining gap $z_i - h_i^{\ell_L}$ under the *current* weights. Give this layer a $1/(L - j + 1)$ share of the
   gap. The first layer aims for a fifth, and the final one aims for the whole remaining gap.
3. **Solve.** At each layer, trade off fitting the requested changes against disturbing typical keys.

$$
\Delta W = \arg\min_D \Big(\|K D - R\|_F^2 + \lambda\,\text{tr}\!\left(D^\top C D\right)\Big) = \left(K^\top K + \lambda C\right)^{-1} K^\top R,
$$

Here $K$ holds the keys in its rows, with shape $(n,d_{mlp})$, and $R$ holds the residual shares, with
shape $(n,d_{model})$. We fold the number of covariance samples into $\lambda$ and use $\lambda = 15{,}000$
with the normalised $C$. There's no second sample-count factor.

For one nonzero key and positive definite $C$, the limit as $\lambda \to 0^+$ gives the ROME write for
the same residual. With positive regularisation the fit can leave a gap even at the last layer. Requests
can still interfere. What would happen if two identical keys asked for different values?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - MEMIT's targets

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `memit_targets`. For each chunk of `edit_chunk(model, layer, len(prefixes))` requests: read the residual stream after block `layer` at the subject's
last token of each request's own prompt ($h_i$, from `blocks.{layer}.hook_resid_post`; `utils.key_batch` with prefixes `[""]`
gives you the tokens and positions), build the value batch, run your `optimize_value_delta` with `reference_norm` $= \|h_i\|$ and
`clamp_factor=0.75`, and return $z = h + \delta$.

`optimize_value_delta` adds $\delta$ after block `layer` already, so it works unchanged.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


@t.no_grad()
def subject_resid(model, requests: list[Request], layer: int) -> Float[Tensor, "n_requests d_model"]:
    """The residual stream after block `layer` at the subject's last token of each request's own prompt."""
    name = f"blocks.{layer}.hook_resid_post"
    out = []
    for c in range(0, len(requests), 256):
        chunk = requests[c : c + 256]
        tokens, positions, _ = utils.key_batch(model, chunk, [""], locate_subject_tokens)
        _, cache = model.run_with_cache(tokens, names_filter=[name], stop_at_layer=layer + 1)
        out.append(cache[name][t.arange(len(chunk), device=tokens.device), positions])
    return t.cat(out)


def memit_targets(
    model, requests: list[Request], layer: int, prefixes: list[str], clamp_factor: float = 0.75, **kwargs
) -> tuple[Float[Tensor, "n_requests d_model"], Float[Tensor, "n_requests"]]:
    """MEMIT's residual targets z = h + delta after block `layer`, and the final NLL of each."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    zs, nlls = [], []
    size = edit_chunk(model, layer, len(prefixes))
    for c in range(0, len(requests), size):
        chunk = requests[c : c + size]
        h = subject_resid(model, chunk, layer)
        batch = utils.build_value_batch(model, chunk, prefixes, locate_subject_tokens)
        delta, nll = optimize_value_delta(model, batch, layer, h.norm(dim=-1), clamp_factor=clamp_factor, **kwargs)
        zs.append(h + delta)
        nlls.append(nll)
    return t.cat(zs), t.cat(nlls)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_memit_targets(memit_targets, model, Request, subject_resid)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - MEMIT's update

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this exercise.
> ```

First `memit_layer_delta`, the solve in step 3 (use `t.linalg.solve`, not an explicit inverse). Then `memit_update`, which runs
steps 2 and 3 over the layers and applies each layer's update to its `W_out` **in place** before moving on, so the next layer's
keys and gap are computed on the partly edited model. It returns the updates, so that you can undo them.

Do the solve in float64: with a hundred keys of dimension 4096, $K^\top K + \lambda C$ is badly conditioned enough for float32 to
lose digits.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def memit_layer_delta(
    keys: Float[Tensor, "n d_mlp"], residuals: Float[Tensor, "n d_model"], cov: Float[Tensor, "d_mlp d_mlp"], lam: float
) -> Float[Tensor, "d_mlp d_model"]:
    """argmin_D |K D - R|^2 + lam tr(D^T C D)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return t.linalg.solve(lam * cov + keys.T @ keys, keys.T @ residuals)
    # END SOLUTION


def memit_update(
    model,
    requests: list[Request],
    layers: list[int],
    z: Float[Tensor, "n_requests d_model"],
    covs: list[Tensor],
    prefixes: list[str],
    lam: float = 15_000.0,
) -> dict[int, Tensor]:
    """Spread the edits over `layers` (in place), one least-squares solve per layer. covs[j] belongs to layers[j]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    deltas = {}
    for j, layer in enumerate(layers):
        keys = random_prefix_keys(model, requests, layer, prefixes)
        gap = z - subject_resid(model, requests, layers[-1])
        residuals = gap / (len(layers) - j)
        delta = memit_layer_delta(keys.double(), residuals.double(), covs[j].double(), lam).float()
        model.blocks[layer].mlp.W_out.data += delta
        deltas[layer] = delta
    return deltas
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_memit_layer_delta(memit_layer_delta)
    tests.test_memit_update(memit_update, model, Request, subject_resid, random_prefix_keys, memit_layer_delta)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

After changing one layer, which quantities have to be recomputed before you move to the next?
Count the current layer when you work out how many layers still share the remaining gap.
</details>

## MEMIT against sequential ROME

Now compare the two ways of making 1, 10 and 100 edits (the first $n$ of our 200 evaluation cases):

- **MEMIT**: one call to `memit_targets` and `memit_update` with all $n$ requests;
- **sequential ROME**: $n$ ROME edits at layer 8, each computed on the model the previous edits produced, and applied.

After the edits, score all $n$ requests on the edited model. (Unlike in section 3️⃣, every request is now scored on a model that
carries all the other edits too.)

**Make a prediction first:** after 100 sequential ROME edits, how will mean efficacy and specificity across
all 100 requests compare with MEMIT on the same requests?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

MEMIT_LAYERS = list(range(ROME_LAYER - 4, ROME_LAYER + 1))  # five layers ending at ROME's


@contextmanager
def restore_weights_after(model, layers: list[int]) -> Iterator[None]:
    """Undo every change to these layers' W_out made inside the block."""
    saved = {layer: model.blocks[layer].mlp.W_out.data.clone() for layer in layers}
    try:
        yield
    finally:
        for layer, W in saved.items():
            model.blocks[layer].mlp.W_out.data.copy_(W)


def score_all(model, requests: list[Request]) -> dict[str, float]:
    """Efficacy, paraphrase and specificity of the requests on the model as it is now."""
    out = {}
    for kind, name in [("rewrite", "efficacy"), ("paraphrase", "paraphrase"), ("neighbour", "specificity")]:
        new, true, owner = request_logprobs(model, requests, kind)
        out[name] = (neighbourhood_specificity if kind == "neighbour" else efficacy_scores)(new, true, owner)
    return out


def run_memit(model, requests, layers, prefixes, covariance, lam=15_000.0) -> dict[str, float]:
    with restore_weights_after(model, layers):
        z, _ = memit_targets(model, requests, layers[-1], prefixes)
        memit_update(model, requests, layers, z, [covariance[layer] for layer in layers], prefixes, lam=lam)
        return score_all(model, requests)


def run_sequential_rome(model, requests, layer, prefixes, cov, checkpoints) -> dict[int, dict[str, float]]:
    """Apply ROME edits one after another; score the first n requests after n edits, for each n in checkpoints."""
    out = {}
    with restore_weights_after(model, [layer]):
        for i, request in enumerate(requests):
            model.blocks[layer].mlp.W_out.data += rome_edit(model, request, layer, prefixes, cov)
            if i + 1 in checkpoints:
                out[i + 1] = score_all(model, requests[: i + 1])
    return out


if MAIN:
    N_EDITS = [1, 10, 100]
    start = time.time()
    memit_results = {n: run_memit(model, eval_cases[:n], MEMIT_LAYERS, prefixes, key_covariance) for n in N_EDITS}
    print(f"MEMIT: {time.time() - start:.0f}s")
    start = time.time()
    sequential_results = run_sequential_rome(model, eval_cases[: max(N_EDITS)], ROME_LAYER, prefixes,
                                             key_covariance[ROME_LAYER], N_EDITS)
    print(f"sequential ROME: {time.time() - start:.0f}s")
    unedited_results = {n: score_all(model, eval_cases[:n]) for n in N_EDITS}  # the same requests, before any edit
    many_edits = pd.DataFrame(
        {(method, n): results[n] for method, results in
         [("unedited", unedited_results), ("MEMIT", memit_results), ("sequential ROME", sequential_results)] for n in N_EDITS}
    ).T
    display(many_edits.style.format("{:.3f}"))

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), constrained_layout=True)
    for ax, metric in zip(axes, ["efficacy", "paraphrase", "specificity"]):
        for method, results, colour in [("MEMIT", memit_results, "#2a9d8f"), ("sequential ROME", sequential_results, "#5a189a")]:
            ax.plot(N_EDITS, [results[n][metric] for n in N_EDITS], "o-", color=colour, label=method)
        ax.plot(N_EDITS, [unedited_results[n][metric] for n in N_EDITS], "o:", color="#adb5bd", label="unedited")
        ax.set(xscale="log", xlabel="number of edits", title=metric, ylim=(-0.02, 1.02))
    axes[0].legend(fontsize=8)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/rome_memit_vs_sequential.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Why should you always read the unedited score at the same number of requests?

<details>
<summary>Answer</summary>

At 1 and 10 edits each score averages over very few prompts (each case has one edit prompt, two paraphrases and ten
neighbours), so compare each method with the unedited row *of the same size*, not across sizes. The unedited specificity is
1.000 for one case and 0.700 for ten only because they are different cases.

At 100 edits, efficacy is 0.990 for MEMIT and 1.000 for sequential ROME. Specificity is close to the unedited
0.803 (MEMIT 0.789, sequential ROME 0.795). MEMIT leads on paraphrases, 0.910 against 0.835. A perfect
sequential rewrite score means even the first request wins at this checkpoint. For a lower score we'd need
the per-request results to see which edits failed.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - edit your own fact

The cell below runs a new ROME edit on a fact you choose, and shows the probabilities of both objects before and after on any
prompts you like, plus a generation. Some things worth trying:

- a **paraphrase that changes the syntax** ("Basketball is the sport that ___ plays") rather than the wording;
- a **related fact** that should change with it, or a **neighbour** that shouldn't;
- an **object GPT-2 Medium doesn't expect** at all, or a multi-token one;
- a **different layer** (try one from each end of the sweep in section 4️⃣);
- a **subject GPT-2 Medium doesn't know**: what does the edit attach the new object to?

**Make a prediction first** for each prompt you add: will the new object win?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_request = Request(
    prompt="{} plays the sport of",  # "{}" marks where the subject goes
    subject="Michael Jordan",
    target_new="baseball",
    target_true="basketball",
)
my_prompts = [
    my_request.text,
    "Michael Jordan is famous for playing",
    "The sport Michael Jordan is best known for is",
    "LeBron James plays the sport of",
    "Michael Jordan was born in the state of",
]
my_layer = ROME_LAYER

my_delta = rome_edit(model, my_request, my_layer, prefixes, key_covariance[my_layer])
rows = {}
for label, delta in [("before", t.zeros_like(my_delta)), ("after", my_delta)]:
    with temporary_mlp_weight_edit(model, my_layer, delta):
        for target in [my_request.target_true, my_request.target_new]:
            rows[f"P({target}) {label}"] = continuation_logprobs(model, my_prompts, [target] * len(my_prompts)).exp().cpu()
        if label == "after":
            print("Edited model:", repr(utils.generate(model, [f"{my_request.subject} is"], n_tokens=40, seed=0)[0]))
display(pd.DataFrame(rows, index=my_prompts).style.format("{:.3f}"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
With the default request, the edit takes P(baseball) on the edit prompt from 0.004 to 0.963, and on "Michael Jordan is famous
for playing" from 0.004 to 0.587, while LeBron James still plays basketball (0.879). The paraphrase that changes the syntax,
"The sport Michael Jordan is best known for is", moves much less (P(baseball) from 0.003 to 0.089), though basketball falls even
further (0.070 to 0.007), so baseball wins it anyway. The generation makes Jordan a baseball player and the owner of the Chicago
Cubs: the new fact pulls related baseball knowledge in with it.

## Summary

- An MLP output matrix can be read as a key-value store, and a rank-one update rewrites the value for one key. The covariance of
  ordinary keys decides how much the write spills onto everything else.
- Causal tracing shows how much restoring one MLP output helps after we noise the subject. At the last subject token,
  the mean gain in the true object's probability peaks at 0.035 at layer 0. Restoring layer 0 at the first subject token helps even more.
- On 200 independent edits, subject and prompt-last ROME both win every rewrite comparison. Changing the
  wording separates them (0.808 against 0.333), as does checking neighbours (0.784 against 0.639).
- **Both mean curves peak at layer 0.** The last-subject trace over 50 facts peaks where ROME has its best
  paraphrase score on 30 facts (0.97). ROME still scores 0.63 to 0.75 across layers 1 to 9 with small traces.
- **Within layers**, adding a shared slope for tracing to the layer means gains just 0.0001 in $R^2$ on the
  720 matched pairs. The coincidence of peaks can't tell us which facts will edit well at a given layer.
- MEMIT fits all requests together once per layer. At 100 edits it scores close to sequential ROME on efficacy
  and specificity and higher on paraphrases (0.910 against 0.835).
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
You've derived the rank-one write, traced where GPT-2 Medium recalls facts, built ROME and scored it with controls, swept it
over every layer, and made a hundred edits with MEMIT. We ran five more experiments, each changing one thing, and we haven't
shown you any of them. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you
understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure. It's the
most useful thing that can happen in this lesson, because it shows you which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this
   lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model
   would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and nothing for any other. The ranking question
gives one point per pair of runs in the right order. The score is for you: it isn't saved or sent anywhere. Expect to get around
half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. An early layer &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** ROME at layer 8 on the 200 evaluation cases had paraphrase score 0.808 (unedited:
0.275).

**This question changes.** You make the same 200 edits at layer 4.

```diff
- rome_factors(model, eval_cases, ROME_LAYER, prefixes, key_covariance[ROME_LAYER])
+ rome_factors(model, eval_cases, 4, prefixes, key_covariance[4])
```

The paraphrase score is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.4 | 0.4 to 0.6 | 0.6 to 0.78 | 0.78 or more |

## Q2. A covariance from fewer contexts &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** With the key covariance estimated from 20,000 WikiText paragraphs, ROME's neighbourhood specificity on the
200 evaluation cases was 0.784 (unedited: 0.793; random rank-one of the same norm: 0.794).

**This question changes.** The covariance at layer 8 comes from 1,000 paragraphs, a twentieth of the text: roughly
28 tokens per dimension instead of 550. Everything else, including the keys and the values, is exactly as before.

```diff
- key_covariance = estimate_key_covariance(model, list(range(model.cfg.n_layers)), wikitext)
+ cov_1k = estimate_key_covariance(model, [ROME_LAYER], wikitext[:1000])[0]
```

The neighbourhood specificity is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.50 | 0.50 to 0.74 | 0.74 to 0.82 | 0.82 to 0.90 | 0.90 or more |

## Q3. A hundred more edits, three ways &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** You compared MEMIT and sequential ROME at 1, 10 and 100 edits, and a same-norm random rank-one change
against a single ROME edit.

**This question changes.** Take 100 cases the lesson never edited (`cases[200:300]`) and make their edits in three ways, then
measure the neighbourhood specificity of the 100 cases on the edited model:

- **A**: MEMIT (one call, layers 4 to 8);
- **B**: 100 sequential ROME edits at layer 8, each applied on top of the previous ones;
- **C**: 100 random rank-one updates at layer 8, applied on top of each other, each with the same Frobenius norm
  as the matching ROME edit in B.

Rank A, B and C from lowest to highest specificity, e.g. `C < A < B`. Two runs within 0.05 of each other count as tied:
write `A = B`.

## Q4. A thousand edits &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** MEMIT's efficacy was 1.000, 1.000 and 0.990 at 1, 10 and 100
edits.

**This question changes.** MEMIT makes 1,000 edits (the first 1,000 cases of the shuffle) in one call.

```diff
- run_memit(model, eval_cases[:100], MEMIT_LAYERS, prefixes, key_covariance)
+ run_memit(model, cases[:1000], MEMIT_LAYERS, prefixes, key_covariance)
```

The efficacy is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.6 | 0.6 to 0.8 | 0.8 to 0.9 | 0.9 to 0.97 | 0.97 or more |

## Q5. Does the Mona Lisa move with the Louvre? &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** After the Louvre edit, Rome beat Paris on all of the 20 paraphrases about the Louvre.

**This question changes.** With the same Louvre → Rome edit, you ask about the painting that hangs in the Louvre.

```diff
- continuation_logprobs(model, ["The Louvre is in the city of"], ["Rome"])
+ continuation_logprobs(model, ["The Mona Lisa hangs in the city of"], ["Rome"])
```

The probability of " Rome" (0.019 before the edit) is, after the edit, in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.005 | 0.005 to 0.05 | 0.05 to 0.2 | 0.2 to 0.5 | 0.5 or more |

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
    "Q3": "",  # e.g. "C < A < B" or "A = B < C"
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
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("e", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("A = B = C"),
        "Q4": Interval("d", points=4),
        "Q5": Interval("b", points=4),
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
<summary>Q1. An early layer</summary>

**Answer.** e (0.835).

The paraphrase score at layer 4 is 0.835, higher than at layer 8 (0.808). The layer sweep in section 4️⃣ already showed it on
the 30 known facts: 0.70 at layer 4 against 0.67 at layer 8. Editing works across the early and middle layers, whatever the
tracing map says, so moving the edit four layers earlier doesn't hurt.
</details>

<details>
<summary>Q2. A covariance from fewer contexts</summary>

**Answer.** c (0.783).

Specificity falls by just 0.001 from the full covariance's 0.784. If you chose a or b, you expected the smaller sample to
hurt the neighbours. If you chose d or e, you expected even better specificity than the unedited model's 0.793.
With a twentieth as much text, rare directions in key space are harder to estimate. The neighbourhood prompts
use ordinary text. Their keys may mostly lie in common directions that 1,000 paragraphs already pin down.
The write still reaches $k^*$ exactly, and what it does to typical keys barely changes.
</details>

<details>
<summary>Q3. A hundred more edits, three ways</summary>

**Answer.** A = B = C.

The specificities are A (MEMIT) 0.774, B (sequential ROME) 0.763 and C (random) 0.792, against 0.791 unedited: all within 0.05
of each other. A hundred edits, made either way, don't yet cost GPT-2 Medium much specificity, and the random updates cost
nothing at all. The order inside the tie (C, which changes nothing that matters, on top) is what you'd expect, but the
differences are too small to rank.
</details>

<details>
<summary>Q4. A thousand edits</summary>

**Answer.** d (0.955).

MEMIT's efficacy at 1,000 edits is 0.955, a little below 0.99 at 100. A thousand facts now share the same five layers and the
same regulariser $\lambda$, so each one's target value is probably met less exactly; a few edits fall short of making the new object win.
It degrades gently, not catastrophically.
</details>

<details>
<summary>Q5. Does the Mona Lisa move with the Louvre?</summary>

**Answer.** b (0.023).

Hardly. P(Rome) goes from 0.019 to 0.023, and P(Paris) from 0.048 to 0.039. The edit is stored under the Louvre's key: it's
retrieved when the Louvre's last token passes through layer 8. "The Mona Lisa hangs in the city of" never produces that key, so
the new value isn't retrieved, and the model doesn't infer that the painting hangs wherever the museum is. This is the *ripple
effect* failure that Cohen et al. (2024) measure.
</details>

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them. It makes 300 ROME edits,
estimates one covariance, and makes 1,100 MEMIT edits: about 5 minutes on a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]


def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {
    "Q1": [0.2, 0.4, 0.6, 0.78],
    "Q2": [0.50, 0.74, 0.82, 0.90],
    "Q4": [0.6, 0.8, 0.9, 0.97],
    "Q5": [0.005, 0.05, 0.2, 0.5],
}
q = {}
start = time.time()
t.manual_seed(0)
u, r, _ = rome_factors(model, eval_cases, 4, prefixes, key_covariance[4])
q["Q1"] = evaluate_edits(model, eval_cases, (4, u, r), n_fluency=0)["paraphrase"]

cov_1k = estimate_key_covariance(model, [ROME_LAYER], wikitext[:1000])[0]
u, r = rome_factors_from(model, ROME_LAYER, rome_keys, rome_vstar, cov_1k)  # same keys and values as section 3
q["Q2"] = evaluate_edits(model, eval_cases, (ROME_LAYER, u, r), n_fluency=0)["specificity"]

q3_cases = cases[200:300]  # 100 cases the lesson never edited
q3 = {"A": run_memit(model, q3_cases, MEMIT_LAYERS, prefixes, key_covariance)["specificity"]}
W_out = model.blocks[ROME_LAYER].mlp.W_out
with restore_weights_after(model, [ROME_LAYER]):
    norms = []
    for request in q3_cases:
        delta = rome_edit(model, request, ROME_LAYER, prefixes, key_covariance[ROME_LAYER])
        norms.append(delta.norm().item())
        W_out.data += delta
    q3["B"] = score_all(model, q3_cases)["specificity"]
with restore_weights_after(model, [ROME_LAYER]):
    for i, norm in enumerate(norms):
        W_out.data += make_same_norm_random_rank_one(tuple(W_out.shape), norm, seed=i, device=W_out.device)
    q3["C"] = score_all(model, q3_cases)["specificity"]
q3_unedited = score_all(model, q3_cases)["specificity"]

q["Q4"] = run_memit(model, cases[:1000], MEMIT_LAYERS, prefixes, key_covariance)["efficacy"]

mona_lisa = ["The Mona Lisa hangs in the city of"]
q5_before = continuation_logprobs(model, mona_lisa, ["Rome"]).exp().item()
with temporary_mlp_weight_edit(model, ROME_LAYER, louvre_delta):
    q["Q5"] = continuation_logprobs(model, mona_lisa, ["Rome"]).exp().item()
    q5_paris_after = continuation_logprobs(model, mona_lisa, ["Paris"]).exp().item()
q5_paris_before = continuation_logprobs(model, mona_lisa, ["Paris"]).exp().item()
print(f"key runs: {time.time() - start:.0f}s")

for name, value in q.items():
    print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
print(f"Q5: P(Rome) {q5_before:.4f} -> {q['Q5']:.4f}, P(Paris) {q5_paris_before:.4f} -> {q5_paris_after:.4f}")
print("Q3 specificities:", {k: round(v, 3) for k, v in q3.items()}, f"(unedited {q3_unedited:.3f})",
      "->", Ranking.from_values(q3, eps=0.05).key_text)
for name, value in q.items():
    assert letter(value, EDGES[name]) == quiz.questions[name].key, name
assert quiz.questions["Q3"].grade(Ranking.from_values(q3, eps=0.05).key_text)[0] == quiz.questions["Q3"].out_of, "Q3"
REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
    "Q1": [(f"layer {ROME_LAYER}", part3_results["ROME"]["paraphrase"]), ("unedited", part3_results["unedited"]["paraphrase"])],
    "Q2": [("20k contexts", part3_results["ROME"]["specificity"]), ("unedited", part3_results["unedited"]["specificity"])],
    "Q4": [("100 edits", memit_results[100]["efficacy"])],
    "Q5": [("before the edit", q5_before)],
}
fig, axes = plt.subplots(1, 5, figsize=(17, 3.0), constrained_layout=True)
for ax, name in zip(axes, ["Q1", "Q2", "Q4", "Q5"]):
    value, edges = q[name], EDGES[name]
    right = 1.0
    bounds = [0, *edges, right]
    for edge in edges:
        ax.axvline(edge, color="#adb5bd", lw=0.8)
    for i in range(5):
        y = 0.82 if name == "Q5" and i == 0 else 0.9  # keep the two narrowest bins legible
        ax.text((bounds[i] + bounds[i + 1]) / 2, y, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
    for label, ref in REFERENCE[name]:
        y = 0.18 if name == "Q2" and label == "unedited" else 0.35
        ax.plot([ref], [y], "D", color="#6c757d", ms=7)
        ax.annotate(label, (ref, y), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
    ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
    ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlim=(-0.04, right + 0.04), ylim=(0, 1), yticks=[])
ax = axes[4]
for i, (label, value) in enumerate(q3.items()):
    ax.barh(i, value, color="#5a189a" if label != "C" else "#6c757d")
    ax.text(value + 0.01, i, f"{label}: {value:.2f}", va="center", fontsize=9)
ax.axvline(q3_unedited, color="#adb5bd", ls=":")
ax.set(title=f"Q3: {quiz.questions['Q3'].key_text}", xlim=(0, 1.15), yticks=[])
print("The written key matches these runs.")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/rome_quiz_runs.png" width="1000">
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
## The same lesson on Pythia-70M

An earlier version of this lesson edited Pythia-70M (6 layers, $d_{model} = 512$), with one fact and a covariance from a few
hundred sentences. Everything you wrote works on any TransformerLens model with a GELU MLP. Load
`EleutherAI/pythia-70m-deduped` (pin a revision), recompute the prefixes, the covariances and the known facts, and rerun the
layer sweep of section 4️⃣. Some things to look for:

- How many of 2,000 CounterFact facts does a 70M model know? Is 50 known facts still reachable?
- Does the tracing peak move, relative to the depth of the network?
- With 6 layers, is there still a wide band of layers where editing works? A small model has less room between "where the
  subject is read" and "where the answer is written".
- Pythia uses parallel attention and MLP (both read the same residual stream). Does that change what the key at a layer sees?

## Further research questions

- **A wider restoration window.** Section 2️⃣ restores one MLP output at a time. Meng et al. restore ten consecutive layers at
  once. Add a `window` argument to `trace_fact` and see whether the subject's peak moves from MLP0 into the middle layers, and
  whether the windowed map follows the ROME curve of section 4️⃣ any better.
- **Keys that don't depend on the prompt.** ROME's key is averaged over prefixes, but the subject is always followed by the
  same relation. Edit with prompts that put the subject in a different place ("In Rome, the Louvre...", "the Louvre's
  director") and measure whether paraphrase success depends on the edit prompt's syntax.
- **Related facts.** After "the Louvre is in Rome", what does the model say about the Louvre's country, its language, or the
  river it stands on? Cohen et al. (2024, [*Evaluating the Ripple Effects of Knowledge Editing*](https://arxiv.org/abs/2307.12976))
  built a benchmark for this. Our quiz's Q5 is one such question; try ten.
- **Where does sequential ROME break?** Run 1,000 sequential ROME edits and plot efficacy of the *first* 10 edits, and the
  norm of the cumulative update, against the number of edits. Gupta et al. (2024, [*Model Editing at Scale leads to Gradual
  and Catastrophic Forgetting*](https://arxiv.org/abs/2401.07453)) found gradual forgetting of earlier edits and of the
  model's abilities, then a sudden collapse.
- **Which facts edit well?** Beyond the layer mean, try predicting edit success from the
  norm of the key, from $k^\top C^{-1} k$ (how unusual the subject's key is), or from the size of the required value change.

## Reading

- Meng, Bau, Andonian and Belinkov (2022), [*Locating and Editing Factual Associations in GPT*](https://arxiv.org/abs/2202.05262):
  causal tracing, ROME and CounterFact.
- Meng, Sharma, Andonian, Belinkov and Bau (2023), [*Mass-Editing Memory in a Transformer*](https://arxiv.org/abs/2210.07229):
  MEMIT.
- Hase, Bansal, Kim and Ghandeharioun (2023), [*Does Localization Inform Editing?*](https://arxiv.org/abs/2301.04213): the result
  of section 4️⃣, on GPT-J with more edit objectives.
- Geva, Schuster, Berant and Levy (2021), [*Transformer Feed-Forward Layers Are Key-Value Memories*](https://arxiv.org/abs/2012.14913):
  the reading of the MLP that section 1️⃣ starts from.
- Geva, Bastings, Filippova and Globerson (2023), [*Dissecting Recall of Factual Associations in Auto-Regressive Language
  Models*](https://arxiv.org/abs/2304.14767): attribute extraction by attention at the last token, the part of recall ROME
  doesn't touch.
- On failures: Cohen et al. (2024) and Gupta et al. (2024) above, and Hoelscher-Obermaier et al. (2023),
  [*Detecting Edit Failures in Large Language Models*](https://arxiv.org/abs/2305.17553), which finds that ROME's edits often
  leak into unrelated prompts once the edited subject appears earlier in the context.

## What this lesson doesn't show

- **That ROME found where the fact was stored.** An edit that works shows that one MLP *can* hold a new association, not that the
  old one lived there. Section 4️⃣ is evidence against reading it that way.
- **That edits are safe at scale.** We made at most 1,000 edits, measured on CounterFact's own neighbourhood prompts. Real
  deployments need more edits and broader checks (related facts, other languages, long contexts).
- **That a model "believes" the new fact.** Our scores are next-token comparisons on short prompts. The model can still
  contradict an edit in longer text, or when asked a question the other way round ("Which museum in Rome...?").
- **Results on modern models.** GPT-2 Medium is small and old. The method works on larger models (Meng et al. edit GPT-J), but
  the numbers in this lesson are specific to the one we used.
'''
