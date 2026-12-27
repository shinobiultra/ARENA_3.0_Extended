# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {
        "title": "A planted pair",
        "icon": "1-circle-fill",
        "subtitle": ""
    },
    {
        "title": "A crosscoder and its decoder norms",
        "icon": "2-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Behaviour and intervention",
        "icon": "3-circle-fill",
        "subtitle": ""
    },
    {
        "title": "A real base and chat pair",
        "icon": "4-circle-fill",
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
# [6.5] Crosscoders and Model Diffing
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
Take one line of a chat, `<|im_start|>user ... <|im_end|>`, and feed it to Qwen2.5-0.5B and to Qwen2.5-0.5B-Instruct, the same network after
chat tuning. Halfway through, the two networks hold different residual streams for the same token. What did chat tuning put there?

- **New features:** directions the chat model writes and the base model doesn't have.
- **Nudges:** the same features in both models, a little louder or quieter in one of them.
- **You can't tell:** something was added, and your tool for finding it is blind to it.

A **crosscoder** is built to separate the first two. It is a sparse dictionary shared by two models: one set of latents reads
both models' activations and has one decoder for each. Compare the two decoder norms of a latent and you learn whether
that feature lives in one model or both. The third outcome is the one that's easy to forget. So you start on a toy pair where the answer is
planted, move to the two Qwen models, where nobody knows the answer in advance, and then plant an answer there too.

**In this section you will:**

- plant shared and model-specific features in two toy models, recover their owners with a crosscoder, and remove the
  model-B latent to see what happens to a frozen behaviour readout, against same-size random removals that you design;
- compare the crosscoder with two SVD baselines: a rank-4 dictionary of both models, and the top direction of the
  model difference;
- train L1 and BatchTopK crosscoders on the base and chat pair, and read each latent's **decoder-norm ratio** against a
  base-against-base control;
- **calibrate** the crosscoder: plant a feature of known strength in one model, between two identical models and between the two real
  ones, and measure at which strengths the crosscoder and a cheap rival, the top direction of the difference, find it;
- use **latent scaling** to measure how much of a chat-leaning latent's direction the base model has, and compare that
  with a crosscoder trained on two identical models.

The first three parts use a toy pair where we know the answer, so you can tell a crosscoder failure from a wrong
reading of its output. The fourth uses [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) and its chat-tuned
version [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), because "what did fine-tuning add?"
is the question model diffing exists to answer.

**Prerequisites:** [6.1] SAE Variants.

**Setup:** Part 4 and quiz questions 3 to 5 need a CUDA GPU with at least 16 GB (about 13 GB at the peak). The whole notebook takes
about 40 minutes on an RTX 5090 Laptop, 16 of them in one cell. Parts 1 to 3 and the quiz's toy questions run on a CPU in a few minutes. The two
Qwen models and the two datasets are public and need no token.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A planted pair

Two toy models whose activations we generate from known features: two that both models have, one only model A has, and
one only model B has. A frozen behaviour readout, the same for both models, turns their activations into a behaviour
difference. Because we planted everything, we can check every claim a crosscoder makes.

> ##### Learning Objectives
>
> - Build paired activations from a known shared-plus-specific dictionary
> - Understand why one shared latent can serve two models with two different decoder vectors

### 2️⃣ A crosscoder and its decoder norms

A crosscoder is an SAE with one set of latents and one decoder per model. You build it, its loss and the statistic that
makes it a diffing tool: the ratio of the two decoder norms.

> ##### Learning Objectives
>
> - Implement a crosscoder and the sparsity penalty weighted by decoder norms
> - Compute each latent's decoder-norm ratio and use it to say which model owns the latent
> - Match learned latents to planted features

### 3️⃣ Behaviour and intervention

Does the B-only latent predict the behaviour difference, and does removing it remove the difference as the same frozen
readout measures it? Two SVD baselines, one a dictionary and one a direction of the model difference, show what a
crosscoder adds and what it doesn't.

> ##### Learning Objectives
>
> - Remove one latent's contribution from a reconstruction, and compare it with removing a random direction of the same size
> - Compare a crosscoder with an SVD dictionary on reconstruction and ownership, and with an SVD difference direction on prediction
> - Choose latents and score orientations on training data, and evaluate them on held-out data

### 4️⃣ A real base and chat pair

Residual-stream activations from Qwen2.5-0.5B and its Instruct version on the same 305k tokens. You train L1 and BatchTopK
crosscoders, ask whether any latent belongs to one model alone, and check the answer against a base-against-base
control. Then you plant a model-B-only feature of known strength in the real activations to measure what the
crosscoder could have detected, and measure with latent scaling how much of the most chat-leaning latents the base model has.

> ##### Learning Objectives
>
> - Extract paired residual activations from two models on the same tokens
> - Train L1 and BatchTopK crosscoders and compare how far their decoder-norm ratios spread
> - Write a calibration experiment: plant a known feature in real activations, and score a crosscoder and a cheap baseline by the same rule
> - Decide whether a control could have come out any other way, for two choices of the decoders' starting weights
> - Implement latent scaling, separating a latent's own contribution from other latents' and from the error

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a run you made.

> ##### Learning Objectives
>
> - Predict how loudness, noise and a planted feature's strength and rarity change what a crosscoder and its cheap rival report

### ☆ Bonus

Look inside a chat-leaning latent, try an across-layer crosscoder and steer with a decoder direction. Then what this lesson
doesn't show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from __future__ import annotations

MAIN = __name__ == "__main__"

import gc
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

if MAIN:
    import matplotlib.pyplot as plt

if MAIN:
    import pandas as pd

import torch as t
import torch.nn as nn
import torch.nn.functional as F

if MAIN:
    from IPython.display import display

chapter = "chapter6_sparse_feature_methods"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
section_dir = root_dir / chapter / "exercises" / "part5_crosscoders"
for path in [root_dir, root_dir / chapter / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

import part5_crosscoders.tests as tests
import part5_crosscoders.utils as utils
from part1_sae_variants.solutions import batchtopk_encode

if MAIN:
    device = "cuda" if t.cuda.is_available() else "cpu"
    RUN_REAL = t.cuda.is_available()
    assets_dir = section_dir / "media"
    assets_dir.mkdir(exist_ok=True)
    t.set_float32_matmul_precision("high")
    print(f"torch={t.__version__} | device={device}")
    if not RUN_REAL:
        print("No CUDA GPU found: Parts 1 to 3 run on the CPU, and Part 4 and quiz questions 3 to 5 are skipped.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ A planted pair
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two models that share some features and not others

Suppose model A and model B are two versions of one network, say a base model and its chat-tuned version. Most of what
they represent is the same. A few things differ: a feature the base model has and the chat model lost, and a feature
the chat model gained. Model diffing asks which is which.

We'll generate that situation instead of finding it. There are four planted features, and each example switches each
one on or off:

| feature | model A decodes it | model B decodes it |
|---|---|---|
| 0, "shared topic" | along direction $u_0$ | along nearly the same direction |
| 1, "shared syntax" | along $u_1$ | along nearly the same direction |
| 2, "A only" | along $u_2$ | **not at all** |
| 3, "B only" | **not at all** | along $u_3$ |

Both models also feed the same frozen **behaviour head**: a fixed readout vector $w$ that turns an activation into a
score, the way an unembedding row turns a residual stream into one token's logit. The **behaviour difference** of an
example is model B's score minus model A's:

$$\Delta = w \cdot a^B - w \cdot a^A .$$

We fix $w = 1.6\, u_3 + 0.75\, u_2$, so $\Delta$ reads mostly model B's own feature, and a little of model A's with the
opposite sign. We call an example **high-difference** when its $\Delta$ is above the median $\Delta$ of the training
examples. This one readout is the behaviour for the rest of the toy: we predict it in Part 3, and then try to remove it.

The activations are

$$a^A = \sum_f z_f \, d^A_f + \epsilon^A, \qquad a^B = \sum_f z_f \, d^B_f + \epsilon^B,$$

with latent amplitudes $z_f \ge 0$, decoder directions $d^A_f$ and $d^B_f$ (zero where a model lacks the feature), and
a little independent noise $\epsilon$ for each model.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `planted_activations`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 8 minutes on this exercise.
> ```

Given the true latent amplitudes `true_latents` of shape `(n, n_features)` and the decoders of shape
`(2, n_features, d_model)` (index 0 is model A, index 1 is model B), return the activations of shape `(n, 2, d_model)`.
Decode first, then add noise: each model gets its own Gaussian noise with standard deviation `noise_std`, drawn from
`generator`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def planted_activations(
    true_latents: t.Tensor, decoders: t.Tensor, noise_std: float, generator: t.Generator
) -> t.Tensor:
    """Paired activations of shape (n, 2, d_model): each model's decoded features plus its own noise."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    clean = t.einsum("nf,mfd->nmd", true_latents, decoders)
    return clean + noise_std * t.randn(clean.shape, generator=generator)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_planted_activations(planted_activations)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

One einsum over examples, features, models and dimensions decodes both models at once. Draw the noise after decoding, with
the shape of the result, so the two models don't share it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The rest of the dataset is bookkeeping, so we provide it: random orthogonal directions, how often each feature fires,
the frozen behaviour head and a train and held-out split. Read it if you like; the lines that matter are where it calls
`planted_activations` and where `behaviour_difference` turns activations into $\Delta$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def behaviour_difference(x: t.Tensor, readout: t.Tensor) -> t.Tensor:
    """The behaviour difference w.a_B - w.a_A of activations x, shape (n, 2, d_model), under the frozen readout w."""
    return (x[:, 1] - x[:, 0]) @ readout


def make_planted_pair(
    *,
    n_examples: int = 1024,
    d_model: int = 12,
    seed: int = 6404,
    noise_std: float = 0.005,
    exclusive_alternate: bool = True,
    topic_gain_b: float = 1.0,
) -> utils.PlantedPair:
    """Four planted features (two shared, one A-only, one B-only) decoded into two models.

    exclusive_alternate: the A-only and B-only features take turns being strong; if False all four fire independently.
    topic_gain_b: how much louder model B writes the shared topic than model A does.
    """
    generator = t.Generator().manual_seed(seed)

    def orthonormal_rows(n_rows: int) -> t.Tensor:
        q, _ = t.linalg.qr(t.randn(d_model, n_rows, generator=generator))
        return q.T.contiguous()

    base, jitter = orthonormal_rows(4), 0.03 * orthonormal_rows(4)
    decoders = t.zeros(2, 4, d_model)
    decoders[0, :2] = base[:2]
    decoders[1, :2] = F.normalize(0.98 * base[:2] + jitter[:2], dim=-1)
    decoders[0, 2] = base[2]  # model A only
    decoders[1, 3] = base[3]  # model B only

    probability = t.tensor([0.45, 0.35, 0.12, 0.18])
    present = t.rand(n_examples, 4, generator=generator) < probability
    true_latents = present.float() * (0.5 + t.rand(n_examples, 4, generator=generator))
    if exclusive_alternate:  # half the examples get model B's feature strongly, the other half model A's
        b_heavy = t.rand(n_examples, generator=generator) < 0.5
        true_latents[b_heavy, 3] += 1.1 + 0.4 * t.rand(int(b_heavy.sum()), generator=generator)
        true_latents[~b_heavy, 2] += 0.8 + 0.3 * t.rand(int((~b_heavy).sum()), generator=generator)
    decoders[1, 0] *= topic_gain_b

    activations = planted_activations(true_latents, decoders, noise_std, generator)
    readout = 1.6 * base[3] + 0.75 * base[2]  # the frozen behaviour head w, the same for both models
    deltas = behaviour_difference(activations, readout)
    permutation = t.randperm(n_examples, generator=t.Generator().manual_seed(99))
    n_train = int(0.75 * n_examples)
    train_idx, heldout_idx = permutation[:n_train], permutation[n_train:]
    threshold = deltas[train_idx].median()  # fixed on the training examples only
    return utils.PlantedPair(
        activations=activations,
        true_latents=true_latents,
        decoders=decoders,
        owners=("shared", "shared", "model_a", "model_b"),
        readout=readout,
        deltas=deltas,
        threshold=threshold.item(),
        labels=deltas > threshold,
        train_idx=train_idx,
        heldout_idx=heldout_idx,
    )


if MAIN:
    pair = make_planted_pair()
    x_train, x_heldout = pair.activations[pair.train_idx], pair.activations[pair.heldout_idx]
    print(
        f"activations {tuple(pair.activations.shape)} = (examples, models, d_model); {len(pair.train_idx)} train, "
        f"{len(pair.heldout_idx)} held out"
    )
    print("example 0, amplitudes of topic, syntax, A only, B only:", [round(v, 2) for v in pair.true_latents[0].tolist()])
    print(f"example 0, behaviour difference: {pair.deltas[0]:.2f}")
    print(
        "share of examples with each planted feature on:",
        [round(v, 2) for v in (pair.true_latents > 0).float().mean(0).tolist()],
    )
    print(
        "cosine of each shared feature's decoder in A and in B:",
        [round(v, 4) for v in F.cosine_similarity(pair.decoders[0, :2], pair.decoders[1, :2], dim=-1).tolist()],
    )
    print(
        f"behaviour difference: median on training examples {pair.threshold:.2f}; "
        f"mean on high-difference examples {pair.deltas[pair.labels].mean():.2f}, on the rest {pair.deltas[~pair.labels].mean():.2f}"
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Summary.** We have two sets of activations, a ground truth about who has which feature, and one frozen behaviour
readout whose difference between the models is driven mostly by model B's own feature. A shared feature's two decoder directions are almost the same; a model-specific feature has a
direction in one model and nothing in the other. That asymmetry is what a crosscoder will have to find.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ A crosscoder and its decoder norms
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One set of latents, two decoders

An SAE reads one activation and rewrites it as a sparse sum of directions. To compare two models you could train one
SAE per model and then try to match their features by similarity. That is fragile: two SAEs on the same model already
disagree about which features exist.

A **crosscoder** trains one dictionary for both models at once. It reads the two models' activations together, writes a
single list of latent amplitudes $z$, and has *one decoder per model*:

$$z = \mathrm{ReLU}\!\left(W^A_{\mathrm{enc}}\, a^A + W^B_{\mathrm{enc}}\, a^B + b\right), \qquad
\hat a^A = \sum_i z_i\, d^A_i + b^A, \qquad \hat a^B = \sum_i z_i\, d^B_i + b^B.$$

Latent $i$ is "the same feature" in both models by construction, and its two decoder vectors $d^A_i$ and $d^B_i$ say
what it looks like in each. For a feature both models have, both vectors are large. For a feature only model B has,
the best crosscoder makes $d^A_i$ shrink to nothing, because a nonzero $d^A_i$ would add something to model A's
reconstruction that is not there.

> **A picture to hold on to.** Each latent is a pair of arrows, one in each model's activation space. Shared features
> have two arrows of similar length. Model-specific features have one long arrow and one tiny one.

The sparsity penalty has to know about both arrows. A latent that fires costs more if it writes loudly into either
model, so the penalty weights each amplitude by the *sum of its two decoder norms*:

$$\mathcal{L} = \underbrace{\lVert a^A - \hat a^A \rVert^2 + \lVert a^B - \hat a^B \rVert^2}_{\text{reconstruct both models}}
+ \lambda \sum_i z_i \left(\lVert d^A_i \rVert + \lVert d^B_i \rVert\right).$$

(Here $\lVert\cdot\rVert$ is the Euclidean norm. We average the loss over a batch of tokens.)
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `Crosscoder`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement the crosscoder's parameters and its three methods. Activations have shape `(batch, 2, d_model)`, where index 0
is model A and index 1 is model B. The parameters are:

- `encoder`, shape `(2, d_model, n_latents)`: one encoder matrix per model;
- `b_enc`, shape `(n_latents,)`;
- `decoder`, shape `(2, n_latents, d_model)`: one decoder per model;
- `b_dec`, shape `(2, d_model)`.

`encode` sums the two models' contributions before the ReLU, so every example gets one amplitude per latent, shared
between the models. `decode` returns shape `(batch, 2, d_model)`. `forward` returns both `z` and the reconstruction.

Start the decoder at `utils.initial_decoder(d_model, n_latents, seed, shared_init)`, the encoder at twice the decoder
transposed, and both biases at zero. The helper draws random directions of norm 0.5; we give it to you so that your numbers match the
ones on this page. By default each model gets its own random directions. Pass `shared_init` through: Part 4 asks what it changes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class Crosscoder(nn.Module):
    """A sparse dictionary with one set of latents and one decoder per model."""

    def __init__(self, d_model: int, n_latents: int, *, seed: int = 0, shared_init: bool = False):
        super().__init__()
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        decoder = utils.initial_decoder(d_model, n_latents, seed, shared_init)
        self.decoder = nn.Parameter(decoder)
        self.encoder = nn.Parameter(2 * decoder.transpose(1, 2).clone())
        self.b_enc = nn.Parameter(t.zeros(n_latents))
        self.b_dec = nn.Parameter(t.zeros(2, d_model))
        # END SOLUTION

    def encode(self, x: t.Tensor) -> t.Tensor:
        """Latent amplitudes z, shape (batch, n_latents), from activations x of shape (batch, 2, d_model)."""
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        return F.relu(t.einsum("bmd,mdl->bl", x, self.encoder) + self.b_enc)
        # END SOLUTION

    def decode(self, z: t.Tensor) -> t.Tensor:
        """Reconstruction of both models, shape (batch, 2, d_model)."""
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        return t.einsum("bl,mld->bmd", z, self.decoder) + self.b_dec
        # END SOLUTION

    def forward(self, x: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
        z = self.encode(x)
        return z, self.decode(z)


# HIDE
if MAIN:
    tests.test_crosscoder(Crosscoder)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Write down the index letters of each tensor first: `x` has batch, model and dimension, `encoder` has model, dimension and latent.
Which of them should be gone from $z$? Don't give each model its own `z`: a crosscoder's whole point is one set of latents.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `crosscoder_loss`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 12 minutes on this exercise.
> ```

Return `(total, mse, l1)`:

- `mse`: the squared reconstruction error summed over `d_model` and over the two models, then averaged over the batch;
- `l1`: $\sum_i z_i (\lVert d^A_i\rVert + \lVert d^B_i\rVert)$, averaged over the batch;
- `total = mse + l1_coef * l1`.

Here `x` is the activations, `z` the amplitudes and `reconstruction` the decoded activations.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def crosscoder_loss(
    model: Crosscoder, x: t.Tensor, z: t.Tensor, reconstruction: t.Tensor, l1_coef: float
) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """Reconstruction error plus decoder-norm-weighted L1: returns (total, mse, l1)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mse = (reconstruction - x).pow(2).sum(dim=-1).sum(dim=-1).mean()
    norm_sum = model.decoder.norm(dim=-1).sum(dim=0)
    l1 = (z * norm_sum).sum(dim=-1).mean()
    return mse + l1_coef * l1, mse, l1
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_crosscoder_loss(crosscoder_loss, Crosscoder)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The penalty needs one number per latent that depends on both decoder rows. A plain sum of amplitudes ignores the decoder
norms, so the crosscoder could keep a model's decoder huge for free. The norms have to stay in the graph, because shrinking a decoder is
one of the ways training lowers the loss.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Training the toy crosscoder

The training loop is standard (Adam, with the sparsity coefficient ramped up over the first 5% of steps so latents
don't all die at the start), so we give it to you. It works on both the toy and, in Part 4, the real activations.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_crosscoder(
    model: Crosscoder,
    x: t.Tensor,
    *,
    l1_coef: float,
    steps: int,
    lr: float,
    batch_size: int | None = None,
    lr_decay: float = 0.0,
    seed: int = 0,
    log_every: int = 0,
) -> list[dict[str, float]]:
    """Train `model` on activations x of shape (n, 2, d_model); returns a log of the loss every `log_every` steps.

    lr_decay: the share of steps, at the end, over which the learning rate falls linearly to zero.
    """
    optimizer = t.optim.Adam(model.parameters(), lr=lr, fused=x.is_cuda)
    generator = t.Generator().manual_seed(seed)
    n = x.shape[0]
    order, cursor = t.randperm(n, generator=generator), 0
    history = []
    model.train()
    for step in range(steps):
        if batch_size is None:
            batch = x
        else:
            if cursor + batch_size > n:
                order, cursor = t.randperm(n, generator=generator), 0
            batch = x[order[cursor : cursor + batch_size].to(x.device)]
            cursor += batch_size
        batch = batch.float()
        if lr_decay:
            optimizer.param_groups[0]["lr"] = lr * min(1.0, (steps - step) / (lr_decay * steps))
        ramp = min(1.0, step / max(1, int(0.05 * steps)))
        z, reconstruction = model(batch)
        total, mse, l1 = crosscoder_loss(model, batch, z, reconstruction, ramp * l1_coef)
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()
        if log_every and step % log_every == 0:
            history.append(
                {"step": step, "mse": mse.item(), "l1": l1.item(), "l0": (z > 0).float().sum(-1).mean().item()}
            )
    return history


@t.no_grad()
def crosscoder_report(model: Crosscoder, x: t.Tensor, batch_size: int = 8192) -> dict[str, object]:
    """Held-out fraction of variance unexplained, mean number of active latents (L0) and how often each latent fires."""
    model.eval()
    error = total = active = 0.0
    fires = t.zeros(model.decoder.shape[1], device=x.device)
    centre = x.float().mean(0)
    for start in range(0, x.shape[0], batch_size):
        batch = x[start : start + batch_size].float()
        z, reconstruction = model(batch)
        error += (reconstruction - batch).pow(2).sum().item()
        total += (batch - centre).pow(2).sum().item()
        active += (z > 0).float().sum().item()
        fires += (z > 0).float().sum(0)
    model.train()
    return {"fvu": error / total, "l0": active / x.shape[0], "fire_rate": fires / x.shape[0]}


if MAIN:
    toy_model = Crosscoder(d_model=12, n_latents=6, seed=0)
    toy_history = train_crosscoder(toy_model, x_train, l1_coef=0.05, steps=1500, lr=3e-3, log_every=50)
    toy_report = crosscoder_report(toy_model, x_heldout)
    zero_mse = x_heldout.pow(2).sum(-1).sum(-1).mean().item()
    print(
        f"held-out: variance unexplained {toy_report['fvu']:.5f}, "
        f"active latents per example {toy_report['l0']:.2f} of 6"
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The crosscoder reconstructs both models almost perfectly with about two latents on per example. Now the question that
matters: which model does each latent belong to?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The decoder-norm ratio

For latent $i$, compare how loudly it writes into model B with how loudly it writes into model A:

$$\rho_i = \frac{\lVert d^B_i \rVert}{\lVert d^A_i \rVert + \lVert d^B_i \rVert} \in [0, 1].$$

A latent that exists only in model A has $\rho \approx 0$. A feature both models share has $\rho \approx 0.5$. A latent
only model B has gets $\rho \approx 1$. The ratio needs no behaviour data and no second SAE, which is why it's the
first thing people compute on a crosscoder.

**Make a prediction first:** our toy has one A-only, one B-only and two shared features, and six latents to spend on
them. What will the six ratios look like: four values near 0, 0.5 and 1, plus two more? What do you expect the
crosscoder to do with the two latents it doesn't need?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `decoder_norm_ratio`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5 minutes on this exercise.
> ```

Return a tensor of shape `(n_latents,)` with $\rho_i$ as defined above. Don't let a latent with two all-zero decoder
rows produce `nan`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def decoder_norm_ratio(model: Crosscoder) -> t.Tensor:
    """For each latent, the model-B decoder norm as a share of both decoder norms, shape (n_latents,)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    norms = model.decoder.detach().norm(dim=-1)
    return norms[1] / norms.sum(dim=0).clamp_min(1e-12)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_decoder_norm_ratio(decoder_norm_ratio, Crosscoder)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Use plain Euclidean norms, not squared ones: squaring would push every ratio toward 0 or 1.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

OWNER_NAMES = {0: "model A", 1: "shared", 2: "model B"}


def ownership(ratio: t.Tensor, low: float = 0.25, high: float = 0.75) -> list[str]:
    """Call a latent model A's if its ratio is below `low`, model B's if above `high`, and shared otherwise."""
    return ["model_a" if r < low else "model_b" if r > high else "shared" for r in ratio.tolist()]


if MAIN:
    toy_ratio = decoder_norm_ratio(toy_model)
    print("ratio of each of the six latents:", [round(r, 2) for r in toy_ratio.tolist()])
    print("owner by ratio:                  ", ownership(toy_ratio))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** Four of the six ratios sit between 0.4 and 0.6, but you planted only two shared features. What does a ratio tell you about a latent, and what doesn't it?

<details>
<summary>Answer</summary>

The six ratios are 0.40, 0.00, 1.00, 0.43, 0.59 and 0.50. Latent 1 is the A-only feature (ratio 0.00) and latent 2 is
the B-only feature (ratio 1.00): each model-specific feature got a latent whose decoder is silent in the other model.
The four other latents all sit between 0.4 and 0.6, which reads as "shared". But there are only two shared features. The
ratio says how a latent divides its decoder norm between the models. It doesn't say what the latent stands for, or
whether it does anything at all. For that you have to look at when each latent fires, which is the next exercise.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `match_planted_features`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

In a real model we wouldn't know the planted features, but here we can ask which learned latent tracks each one. For
every planted feature (a column of `true_latents`), find the latent whose amplitude has the highest **absolute
Pearson correlation** with it, and return the latent indices and those correlations.

Use correlation, not a dot product: a latent with large amplitudes but a weaker relationship must not beat a latent
that tracks the feature at a smaller scale.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def match_planted_features(z: t.Tensor, true_latents: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """For each planted feature, the learned latent with the largest |Pearson correlation| and that correlation."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    z_centred = z - z.mean(dim=0)
    truth_centred = true_latents - true_latents.mean(dim=0)
    covariance = truth_centred.T @ z_centred / z.shape[0]
    correlation = covariance / (
        truth_centred.std(dim=0, unbiased=False)[:, None] * z_centred.std(dim=0, unbiased=False).clamp_min(1e-8)
    )
    best = correlation.abs().max(dim=1)
    return best.indices, best.values
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_match_planted_features(match_planted_features)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A correlation is a covariance divided by two standard deviations. You can get all pairs of features and latents from one matrix
product of centred columns. A latent that never fires has standard deviation 0: guard the division.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def paired_correlation(z: t.Tensor, true_latents: t.Tensor, latents: t.Tensor) -> t.Tensor:
    """|Pearson correlation| of each planted feature f with its already chosen latent latents[f]."""
    a = z[:, latents] - z[:, latents].mean(dim=0)
    b = true_latents - true_latents.mean(dim=0)
    return ((a * b).sum(dim=0) / (a.norm(dim=0) * b.norm(dim=0)).clamp_min(1e-8)).abs()


if MAIN:
    with t.no_grad():
        z_train, _ = toy_model(x_train)
        z_heldout, _ = toy_model(x_heldout)
    # choose each planted feature's latent on the training examples, then score that choice on held-out ones
    matched, train_correlation = match_planted_features(z_train, pair.true_latents[pair.train_idx])
    heldout_correlation = paired_correlation(z_heldout, pair.true_latents[pair.heldout_idx], matched)
    feature_names = ["shared topic", "shared syntax", "A only", "B only"]
    toy_table = pd.DataFrame(
        {
            "planted feature": feature_names,
            "true owner": pair.owners,
            "latent (chosen on train)": matched.tolist(),
            "|correlation| train": train_correlation.round(decimals=3).tolist(),
            "|correlation| held out": heldout_correlation.round(decimals=3).tolist(),
            "decoder-norm ratio": toy_ratio[matched].round(decimals=2).tolist(),
            "owner from ratio": [ownership(toy_ratio)[j] for j in matched.tolist()],
        }
    )
    display(toy_table)
    toy_ownership_accuracy = (toy_table["true owner"] == toy_table["owner from ratio"]).mean()
    print(f"ownership accuracy from decoder norms: {toy_ownership_accuracy:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We pick each planted feature's latent on the training examples and then check the pick on held-out ones, so the
correlation we report isn't flattered by the choice. The latent matched to each planted feature tracks it almost
perfectly, and its decoder-norm ratio names the right owner without ever seeing the planted labels.

That accounts for four of the six latents. What are the other two for? The cell below looks at each of them on held-out
examples: how often it fires, which planted feature it tracks best, and how much worse the reconstruction gets if you
take it out. **Guess first:** are they unused, noise, or something else?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    with t.no_grad():
        _, toy_reconstruction = toy_model(x_heldout)
    full_mse = (toy_reconstruction - x_heldout).pow(2).mean().item()
    truth_heldout = pair.true_latents[pair.heldout_idx]
    print(f"held-out MSE with all six latents: {full_mse:.5f}")
    for latent in sorted(set(range(6)) - set(matched.tolist())):
        fires = (z_heldout[:, latent] > 0).float().mean().item()
        if fires == 0:
            print(f"latent {latent}: never fires")
            continue
        tracked = paired_correlation(z_heldout, truth_heldout, t.full((4,), latent))
        best = int(tracked.argmax())
        twin = int(matched[best])
        cosine = F.cosine_similarity(toy_model.decoder[:, latent], toy_model.decoder[:, twin], dim=-1).min().item()
        without = toy_reconstruction - z_heldout[:, latent, None, None] * toy_model.decoder[:, latent].detach()
        print(
            f"latent {latent}: fires on {fires:.0%} of examples, |correlation| {tracked[best]:.4f} with '{feature_names[best]}', "
            f"decoder cosine {cosine:.3f} with latent {twin}; MSE without it {(without - x_heldout).pow(2).mean():.5f}"
        )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** Are both spare latents idle? If one isn't, what is it doing?

<details>
<summary>Answer</summary>

Latent 0 really is unused: it never fires, and its ratio of 0.40 describes nothing. Latent 4 is anything but spare. It
tracks the shared topic with a correlation of 0.9994, on the same examples and in the same direction as latent 3 (cosine
0.999), and without it the held-out MSE rises from 0.00017 to 0.010, about 60 times. The crosscoder has split one feature
over two latents, and each writes part of it.

This is **feature splitting** in its simplest form, a duplicate. The loss allows it: the penalty adds up amplitude times
decoder norm, so writing a direction with two latents that share the amplitude costs exactly as much as writing it with
one. Two consequences for reading a real crosscoder: the number of latents isn't the number of features, and removing
"the" latent for a feature may leave a copy behind.
</details>

The picture below shows all six latents at once: their ratios as bars, coloured by the planted feature each one was
matched to (grey if it wasn't the best match for any).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    colours = ["#9aa5b1"] * 6
    palette = ["#2a6f97", "#61a5c2", "#c1666b", "#e0a458"]
    for feature, latent in enumerate(matched.tolist()):
        colours[latent] = palette[feature]
    ax.bar(range(6), toy_ratio.numpy(), color=colours)
    for feature, latent in enumerate(matched.tolist()):
        ax.text(latent, toy_ratio[latent].item() + 0.03, feature_names[feature], ha="center", fontsize=8)
    ax.axhline(0.5, color="grey", ls=":")
    ax.set(
        xlabel="latent",
        ylabel="decoder-norm ratio (0 = model A only, 1 = model B only)",
        ylim=(0, 1.15),
        title="Toy crosscoder: each planted feature's latent sits where its owner says",
    )
    fig.savefig(assets_dir / "toy_decoder_norm_ratio.png", dpi=160, bbox_inches="tight")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_decoder_norm_ratio.png" width=700>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Summary.** One shared set of latents plus the norm-weighted L1 penalty turns "which model has this feature?" into a
number you read off the decoders. In the toy it separates A-only, shared and B-only latents cleanly. In a real pair
nothing is planted, so Part 4 will ask how much of such a reading to believe.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Behaviour and intervention
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From "owns the feature" to "causes the difference"

The crosscoder says latent $j$ belongs to model B. Two more claims are worth testing before you believe it matters:

1. **It predicts behaviour.** The behaviour difference $\Delta = w \cdot a^B - w \cdot a^A$ from Part 1 is large
   mostly when model B's own feature is on. If latent $j$ is that feature, its amplitude should separate the
   high-difference examples from the rest. We measure this with the **AUC**: the chance that a random high-difference
   example has a higher score than a random low one, where 0.5 is a coin flip and 1 is perfect.
2. **It is needed for the behaviour.** Delete the latent's contribution from the reconstruction, apply the *same*
   frozen readout $w$, and $\Delta$ should shrink. But "shrinks" is cheap: removing *any* direction of the same size
   changes things a bit. So we compare with removing a **random direction of the same norm**.

Both claims have a control that should fail: a label-shuffled AUC (the score can't predict randomly assigned labels)
and the random-direction removal.

Everything we decide (which latent, which way round a score points) we decide on the training examples, and we
measure on the held-out ones. An AUC below 0.5 means the score ranks the positives *low*; we're allowed to flip a
score's sign, but only once, on the training data. Flipping it after looking at the held-out labels would turn every
useless score into one above 0.5.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `remove_latent`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 8 minutes on this exercise.
> ```

Given the crosscoder's reconstruction of shape `(n, 2, d_model)`, one latent's amplitudes `z_latent` of shape `(n,)`, and
a `direction` of shape `(2, d_model)` (what that latent writes into each model), return the reconstruction with
`z_latent * direction` subtracted from both models.

Passing the latent's own decoder vectors is the ablation. Passing a different direction of the same norm is the
control: it removes the same amount of "stuff" from the wrong place.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def remove_latent(reconstruction: t.Tensor, z_latent: t.Tensor, direction: t.Tensor) -> t.Tensor:
    """Reconstruction (n, 2, d_model) with z_latent[n] * direction (2, d_model) subtracted."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return reconstruction - z_latent[:, None, None] * direction[None]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_remove_latent(remove_latent, Crosscoder)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Broadcast one amplitude per example over both models and all dimensions. Removing the latent's own decoder vectors
should give exactly what `decode` gives when you set that latent's amplitude to zero; the test checks that.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `svd_reconstruction_mse`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The honest baseline for "reconstruct two models' activations with a few directions" is not zero, it's a truncated SVD.
Concatenate the two models' activations into vectors of length $2 d_\text{model}$, centre them with the *training* mean,
keep the top `rank` right singular vectors of the training data, and return the mean squared reconstruction error on
`x_test` (averaged over all entries). Fit on `x_train` only.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def svd_reconstruction_mse(x_train: t.Tensor, x_test: t.Tensor, rank: int) -> float:
    """Held-out mean squared error of a rank-`rank` SVD fitted on x_train. Inputs have shape (n, 2, d_model)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    train = x_train.flatten(1).float()
    test = x_test.flatten(1).float()
    centre = train.mean(dim=0, keepdim=True)
    _, _, right = t.linalg.svd(train - centre, full_matrices=False)
    basis = right[:rank]
    reconstruction = (test - centre) @ basis.T @ basis + centre
    return (reconstruction - test).pow(2).mean().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_svd_reconstruction_mse(svd_reconstruction_mse)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Subtract the training mean from the test data before projecting on the basis, and add it back afterwards. If you fit
the SVD on the held-out data you'll get a lower error that means nothing: the test checks that you didn't.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A table of controls

For the B-only latent we found, we compare against two different SVD baselines, because they answer different
questions:

- **A rank-4 SVD of both models' activations side by side** (the vectors of length $2 d_\text{model}$ that
  `svd_reconstruction_mse` uses) competes with the crosscoder as a *dictionary*: its held-out reconstruction error, the
  decoder-norm-style ratio of each of its four components, and the AUC of whichever component predicts the training
  labels best. (The crosscoder has about two and a half active latents per example; four directions is generous to SVD.)
- **The top SVD direction of the model difference** $a^B - a^A$ is the cheapest way to find "where do the models
  differ". It isn't a reconstruction of anything, so it only gets an AUC.

Plus two controls: the crosscoder latent against shuffled labels, and reconstructing everything with zeros.

**Make a prediction first:** the two SVD baselines need no sparsity and no training loop. Will the top direction of
the model difference predict the behaviour label better than, worse than or as well as the crosscoder's B-only latent?
And will the rank-4 SVD reconstruct better or worse than the crosscoder?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def component_ratios(components: t.Tensor) -> list[float]:
    """The decoder-norm ratio of SVD components over both models side by side, each of shape (2 * d_model,)."""
    norm_a, norm_b = components.unflatten(1, (2, -1)).norm(dim=-1).unbind(1)
    return (norm_b / (norm_a + norm_b)).tolist()


if MAIN:
    labels_train, labels_heldout = pair.labels[pair.train_idx], pair.labels[pair.heldout_idx]
    target_latent = int(matched[3])  # the B-only feature's latent, chosen on the training examples
    shuffle = t.Generator().manual_seed(12)
    shuffled_train = labels_train[t.randperm(len(labels_train), generator=shuffle)]
    shuffled_heldout = labels_heldout[t.randperm(len(labels_heldout), generator=shuffle)]
    with t.no_grad():
        crosscoder_mse = (toy_model(x_heldout)[1] - x_heldout).pow(2).mean().item()

    # baseline 1: a rank-4 SVD dictionary of both models side by side
    svd_mse = svd_reconstruction_mse(x_train, x_heldout, rank=4)
    flat_train = x_train.flatten(1)
    flat_centre = flat_train.mean(0)
    _, _, svd_components = t.linalg.svd(flat_train - flat_centre, full_matrices=False)
    svd_components = svd_components[:4]  # (4, 2 * d_model)
    svd_ratios = component_ratios(svd_components)
    svd_train_scores = (flat_train - flat_centre) @ svd_components.T
    svd_heldout_scores = (x_heldout.flatten(1) - flat_centre) @ svd_components.T
    best_component = max(range(4), key=lambda c: abs(utils.roc_auc(svd_train_scores[:, c], labels_train) - 0.5))

    # baseline 2: the top SVD direction of the model difference a_B - a_A
    delta_train = x_train[:, 1] - x_train[:, 0]
    _, _, delta_directions = t.linalg.svd(delta_train - delta_train.mean(0), full_matrices=False)
    diff_train_scores = delta_train @ delta_directions[0]
    diff_heldout_scores = (x_heldout[:, 1] - x_heldout[:, 0]) @ delta_directions[0]

    baseline_table = pd.DataFrame(
        [
            {
                "method": "crosscoder: B-only latent",
                "held-out MSE": crosscoder_mse,
                "behaviour AUC": utils.oriented_auc(
                    z_train[:, target_latent], labels_train, z_heldout[:, target_latent], labels_heldout
                ),
                "reads off an owner": f"yes: ratio {toy_ratio[target_latent]:.2f}",
            },
            {
                "method": f"rank-4 SVD of both models (component {best_component})",
                "held-out MSE": svd_mse,
                "behaviour AUC": utils.oriented_auc(
                    svd_train_scores[:, best_component], labels_train, svd_heldout_scores[:, best_component], labels_heldout
                ),
                "reads off an owner": "no: its ratios are " + ", ".join(f"{r:.2f}" for r in svd_ratios),
            },
            {
                "method": "top SVD direction of a_B - a_A",
                "held-out MSE": float("nan"),
                "behaviour AUC": utils.oriented_auc(diff_train_scores, labels_train, diff_heldout_scores, labels_heldout),
                "reads off an owner": "no: a difference can't say which model has the feature",
            },
            {
                "method": "control: crosscoder latent, shuffled labels",
                "held-out MSE": float("nan"),
                "behaviour AUC": utils.oriented_auc(
                    z_train[:, target_latent], shuffled_train, z_heldout[:, target_latent], shuffled_heldout
                ),
                "reads off an owner": "-",
            },
            {
                "method": "control: reconstruct with zeros",
                "held-out MSE": x_heldout.pow(2).mean().item(),
                "behaviour AUC": float("nan"),
                "reads off an owner": "-",
            },
        ]
    )
    display(baseline_table.style.format({"held-out MSE": "{:.2e}", "behaviour AUC": "{:.3f}"}, na_rep="-"))
    print(baseline_table.to_string(float_format=lambda v: f"{v:.3g}"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** On which columns do the two SVDs beat the crosscoder, and which question can neither of them answer here?

<details>
<summary>Answer</summary>

Both SVD baselines win on their own numbers. The rank-4 SVD reconstructs held-out activations about eight times better
than the crosscoder (MSE 2.08e-05 against 1.69e-04): it has a free direction for every planted feature and no sparsity
penalty to pay. The top direction of the model difference predicts the high-difference label perfectly (AUC 1.000,
against 0.990 for the crosscoder's latent). That's no accident: the label is a linear readout of $a^B - a^A$, and the
difference has only two big directions, $u_3$ and $u_2$, which its SVD finds.

Can they say who owns what? The difference direction can't, by construction: "model B gained $u_3$" and "model A lost
$u_3$" give the same difference. The SVD dictionary's four components have ratios 0.60, 0.50, 0.50 and 0.40, where the crosscoder
gives 0.00 and 1.00 for the two exclusive features. Before you conclude that an SVD can't name owners, though, look at how
the next cell changes the data. The label-shuffled control sits at 0.457; its sign was fixed on shuffled training labels, so it
lands below 0.5 as easily as above.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In our toy the A-only and the B-only feature take turns: when one is strong the other is weak. Real model-specific
features needn't do that.

**Make a prediction:** if all four features fire independently of each other, do the SVD's ratios get closer to the true owners,
stay mixed, or get worse? And the crosscoder's?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    independent_pair = make_planted_pair(exclusive_alternate=False)
    independent_model = Crosscoder(d_model=12, n_latents=6, seed=0)
    for name, p, model in [("taking turns", pair, toy_model), ("independent", independent_pair, independent_model)]:
        train_data = p.activations[p.train_idx]
        if name == "independent":
            train_crosscoder(model, train_data, l1_coef=0.05, steps=1500, lr=3e-3)
        flat = train_data.flatten(1)
        components = t.linalg.svd(flat - flat.mean(0), full_matrices=False)[2][:4]
        with t.no_grad():
            found, _ = match_planted_features(model(train_data)[0], p.true_latents[p.train_idx])
        between = t.corrcoef(p.true_latents.T)[2, 3].item()
        print(f"{name}: correlation between the A-only and the B-only amplitude {between:.2f}")
        print("   rank-4 SVD ratios:              ", [round(r, 2) for r in component_ratios(components)])
        print("   crosscoder ratios (topic, syntax, A only, B only):", [round(r, 2) for r in decoder_norm_ratio(model)[found].tolist()])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** You ran the same SVD on both toys. What about the data decided whether it named the right owners?

<details>
<summary>Answer</summary>

With independent features the SVD's two exclusive components come out at 0.94 and 0.04, almost as clean as the crosscoder's 0.00
and 1.00. It had failed on the first toy because of the *data*: there the two exclusive amplitudes were correlated at -0.68, and an SVD's
components have to be uncorrelated, so it stored "A up, B down" as one component with weight in both models. The crosscoder names the
right owners either way, because it isn't forced to keep its latents uncorrelated.

So the fair claim is narrower than "an SVD can't name owners". It can when the features fire independently, and it can when one of them
varies much more than the other: a component follows whatever varies most. It mixes owners up when features of similar size fire together or take turns,
and nothing in its output tells you which case you're in.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Removing the latent

Now the intervention. Apply the same frozen behaviour head as before, $\Delta = w \cdot a^B - w \cdot a^A$, to the crosscoder's held-out
reconstruction, take the B-only latent's contribution out, and see how much of $\Delta$ is left. The number means nothing without
a comparison, because taking *anything* of that size out of a reconstruction changes it. You write the experiment and its
controls yourself.

**Make a prediction first:** $w$ also reads model A's feature (with weight $-0.75$). After you remove the B-only
latent, will the mean $\Delta$ on the high-difference examples be near zero, clearly negative, or still clearly
positive? And how far do you expect a random direction of the same size to move it?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `removal_effects`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Return a dict of mean behaviour differences, each averaged over the examples in `chosen`:

- `"reconstruction"`: nothing removed;
- `"remove the latent"`: the latent's own two decoder rows `own`, shape `(2, d_model)`, removed with its amplitudes;
- `"remove a random direction"`: the same amplitudes, but a random direction of the same norm as `own`, drawn afresh `n_draws`
  times. A tensor of shape `(n_draws,)`;
- `"remove an orthogonal direction"`: as above, with the component along `own` taken out of each random direction before it is
  given the norm of `own`. A tensor of shape `(n_draws,)`.

Treat `own` as one vector of length $2 d_\text{model}$ when you compute norms and projections. Why both controls? A random
direction overlaps a little with `own` by chance. The orthogonal one can't, so whatever it does has nothing to do with the
latent's direction. Use `remove_latent` and `behaviour_difference`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def removal_effects(
    reconstruction: t.Tensor,
    z_latent: t.Tensor,
    own: t.Tensor,
    readout: t.Tensor,
    chosen: t.Tensor,
    n_draws: int,
    generator: t.Generator,
) -> dict[str, float | t.Tensor]:
    """Mean behaviour difference over `chosen` examples after removing the latent, and after same-size controls."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def mean_difference(activations: t.Tensor) -> t.Tensor:
        return behaviour_difference(activations, readout)[chosen].mean()

    size = own.norm()
    along = own / size
    random_effects, orthogonal_effects = [], []
    for _ in range(n_draws):
        direction = t.randn(own.shape, generator=generator)
        orthogonal = direction - (direction * along).sum() * along
        direction = direction * size / direction.norm()
        orthogonal = orthogonal * size / orthogonal.norm()
        random_effects.append(mean_difference(remove_latent(reconstruction, z_latent, direction)))
        orthogonal_effects.append(mean_difference(remove_latent(reconstruction, z_latent, orthogonal)))
    return {
        "reconstruction": mean_difference(reconstruction).item(),
        "remove the latent": mean_difference(remove_latent(reconstruction, z_latent, own)).item(),
        "remove a random direction": t.stack(random_effects),
        "remove an orthogonal direction": t.stack(orthogonal_effects),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_removal_effects(removal_effects)
# END HIDE

if MAIN:
    with t.no_grad():
        _, reconstruction_heldout = toy_model(x_heldout)
    own = toy_model.decoder[:, target_latent].detach()  # (2, d_model)
    effects = removal_effects(
        reconstruction_heldout, z_heldout[:, target_latent], own, pair.readout, labels_heldout, 200, t.Generator().manual_seed(111)
    )
    print(f"true activations: {pair.deltas[pair.heldout_idx][labels_heldout].mean():.3f}")
    for name, value in effects.items():
        value = t.as_tensor(value)
        spread = f", middle 95% of draws {value.quantile(0.025):.3f} to {value.quantile(0.975):.3f}" if value.ndim else ""
        print(f"{name}: {value.mean():.3f}{spread}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Write a small helper that turns activations into the mean behaviour difference over `chosen`; you need it for every entry. For
the orthogonal control, subtract the projection first and rescale afterwards: the other way round leaves it too short.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    controls = {name: value for name, value in effects.items() if isinstance(value, t.Tensor)}
    for row, (name, value) in enumerate(controls.items()):
        ax.hist(value.numpy(), bins=30, alpha=0.6, label=name + " (200 draws)", color=["#9aa5b1", "#e0a458"][row])
    ax.axvline(effects["reconstruction"], color="black", ls=":", label="nothing removed")
    ax.axvline(effects["remove the latent"], color="#2a6f97", lw=3, label="remove the B-only latent")
    ax.set(
        xlabel="mean behaviour difference $\\Delta$ on held-out high-difference examples",
        ylabel="draws",
        title="One frozen readout, one latent, 200 same-size alternatives",
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.savefig(assets_dir / "toy_intervention.png", dpi=160, bbox_inches="tight")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_intervention.png" width=700>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** Suppose you had drawn one random direction instead of 200. What could you have reported?

<details>
<summary>Answer</summary>

On the true activations the held-out high-difference examples have a mean behaviour difference of 2.14, and the
crosscoder's reconstruction keeps 2.08 of it. Without the B-only latent it falls to -0.11: slightly negative, because what is left is
model A's own feature, which the readout counts with a negative sign.

The controls matter in two ways. On *average* a same-size random removal changes nothing (mean 2.07), and neither does an orthogonal
one (2.09). A *single* one can change a lot, though: the middle 95% of the random draws runs from 0.76 to 3.41, and of the orthogonal
draws from 1.16 to 3.22. In 24 dimensions a random direction overlaps the readout by chance. Had you drawn one random control you might have
reported almost any number in that range. With 200 draws, you can say that none of this comes near the latent's -0.11.
</details>

> **Common bug:** low reconstruction error and a large SVD direction don't establish a model-specific mechanism. The
> SVD above reconstructs better and predicts the label as well, yet it mixed up the owners here, where the features took turns. Ask for three
> things together: ownership recovered against a known answer, behaviour predicted on held-out examples, and an
> intervention that beats a same-size random direction.

## Try it yourself

Change one thing at a time and re-run the cell below: the sparsity penalty `try_l1`, the number of latents, the seed
and the noise. Which of the three results (the ratios, the AUC, the drop under removal) is the first to break?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    try_l1, try_latents, try_seed, try_noise = 0.05, 6, 0, 0.005  # change these

    try_pair = make_planted_pair(noise_std=try_noise)
    try_x = try_pair.activations
    try_model = Crosscoder(d_model=12, n_latents=try_latents, seed=try_seed)
    train_crosscoder(try_model, try_x[try_pair.train_idx], l1_coef=try_l1, steps=1500, lr=3e-3)
    with t.no_grad():
        try_z, try_rec = try_model(try_x[try_pair.heldout_idx])
        try_z_train, _ = try_model(try_x[try_pair.train_idx])
    try_matched, _ = match_planted_features(try_z_train, try_pair.true_latents[try_pair.train_idx])
    try_corr = paired_correlation(try_z, try_pair.true_latents[try_pair.heldout_idx], try_matched)
    try_ratio = decoder_norm_ratio(try_model)
    try_latent = int(try_matched[3])
    try_auc = utils.oriented_auc(
        try_z_train[:, try_latent], try_pair.labels[try_pair.train_idx], try_z[:, try_latent], try_pair.labels[try_pair.heldout_idx]
    )
    print("ratios of all latents:", [round(r, 2) for r in try_ratio.tolist()])
    print(
        "ratio of the latent matched to each planted feature:",
        [round(try_ratio[j].item(), 2) for j in try_matched.tolist()],
    )
    print(f"lowest held-out |correlation| of a matched latent {try_corr.min():.3f}, B-only latent held-out AUC {try_auc:.3f}")
    try_high = try_pair.labels[try_pair.heldout_idx]
    try_removed = remove_latent(try_rec, try_z[:, try_latent], try_model.decoder[:, try_latent].detach())
    before, after = (behaviour_difference(x, try_pair.readout)[try_high].mean().item() for x in (try_rec, try_removed))
    print(f"mean behaviour difference {before:.3f}, after removing the B-only latent {after:.3f} ({1 - after / before:.0%} removed)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Summary.** A crosscoder names an owner for each latent from its decoder norms; held-out prediction and a removal
test against random directions say whether the B-only latent matters for the behaviour. An SVD reconstructs the
activations better and finds the same behavioural axis, but whether it separates the owners depends on how the features co-vary. In a toy where
everything is planted that is a comfortable result. Part 4 removes the comfort.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ A real base and chat pair
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What did chat tuning add?

[Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) is a base language model.
[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) is the same network after supervised and
preference tuning to follow instructions. They have the same architecture and tokenizer, so we can run both on the same
tokens and compare their residual streams position by position. That is exactly the paired data a crosscoder wants: model
A is the base, model B is the chat model.

We take about 305k token positions from two sources: 1,200 chat-formatted conversations
([UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k), wrapped in Qwen's chat template) and 1,200
plain web documents ([the Pile, 10k sample](https://huggingface.co/datasets/NeelNanda/pile-10k)), each cut to 128
tokens. Chat features can only show up if the chat model sees something chat-shaped.

> **Why the middle layer?** Qwen2.5-0.5B has 24 blocks. Layer 12 is halfway: late enough to hold abstract features, early
> enough that the two models haven't drifted far apart. We stay at this one layer throughout.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(utils.CHAT_MODEL[0], revision=utils.CHAT_MODEL[1])
    token_rows, n_chat_rows = utils.load_token_rows(tokenizer, n_chat=1200, n_text=1200, seq_len=128)
    print(f"{tuple(token_rows.shape)} token rows: the first {n_chat_rows} are chat conversations")
    print(tokenizer.decode(token_rows[0, :48]).replace("\n", "\\n"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `paired_activations`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 12 minutes on this exercise.
> ```

Run both models on the same token ids and return the residual stream after block `layer` as one tensor of shape
`(n_tokens, 2, d_model)`, with the base model at index 0 and the chat model at index 1, in `bfloat16` to save memory.
Hugging Face returns `hidden_states[0]` for the embeddings and `hidden_states[k]` for the output of block `k`, so use
`hidden_states[layer]`.

Drop the first position of every sequence. The first token of a text is an attention sink with a huge activation norm,
and it would dominate the crosscoder's loss without telling us anything about chat tuning. Work in batches of
`batch_size` sequences and don't track gradients.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def paired_activations(
    base: nn.Module, chat: nn.Module, tokens: t.Tensor, layer: int, batch_size: int = 64
) -> t.Tensor:
    """Residual activations after block `layer` of both models on the same tokens: (n_tokens, 2, d_model), bfloat16."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    chunks = []
    for start in range(0, len(tokens), batch_size):
        ids = tokens[start : start + batch_size].to(base.device)
        pair = [model(ids, output_hidden_states=True).hidden_states[layer][:, 1:] for model in (base, chat)]
        chunks.append(t.stack(pair, dim=2).flatten(0, 1).to(t.bfloat16))
    return t.cat(chunks)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_paired_activations(paired_activations)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

One forward pass per model gives you `(batch, seq, d_model)`. Where does the model axis have to go so that merging batch and sequence into one
token axis keeps each token's two activations side by side? And when do you drop the first position: before or after that merge?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The two models' activations have different scales, and a loss summed over both models would quietly care more about the
bigger one. So we divide each model's activations by its mean norm (over the training tokens) times $1/\sqrt{d}$,
which makes the average squared entry about 1 in both. We hold out 10% of the *sequences* for evaluation. Chat and
plain-text sequences are shuffled together so the held-out set has both.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

SEQ_LEN, LAYER = 127, 12  # 128 tokens per row, minus the dropped first position


def prepare_pair(acts: t.Tensor, seed: int = 0) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """Shuffle sequences, hold out 10%, and rescale each model to mean norm sqrt(d). Returns (train, heldout, scale)."""
    n_sequences = acts.shape[0] // SEQ_LEN
    order = t.randperm(n_sequences, generator=t.Generator().manual_seed(seed)).to(acts.device)
    shuffled = acts.view(n_sequences, SEQ_LEN, 2, -1)[order].reshape(acts.shape)
    n_train = int(0.9 * n_sequences) * SEQ_LEN
    train, heldout = shuffled[:n_train], shuffled[n_train:]
    scale = train.float().norm(dim=-1).mean(dim=0) / train.shape[-1] ** 0.5  # (2,)
    return (train.float() / scale[:, None]).to(t.bfloat16), (heldout.float() / scale[:, None]).to(t.bfloat16), scale


if MAIN:
    if RUN_REAL:
        base_model = (
            AutoModelForCausalLM.from_pretrained(utils.BASE_MODEL[0], revision=utils.BASE_MODEL[1], dtype=t.bfloat16)
            .to(device)
            .eval()
        )
        chat_model = (
            AutoModelForCausalLM.from_pretrained(utils.CHAT_MODEL[0], revision=utils.CHAT_MODEL[1], dtype=t.bfloat16)
            .to(device)
            .eval()
        )
        raw = paired_activations(base_model, chat_model, token_rows, LAYER)
        diff_norm = sum((raw[i : i + 8192, 1].float() - raw[i : i + 8192, 0].float()).norm(dim=-1).sum() for i in range(0, len(raw), 8192))
        base_norm = sum(raw[i : i + 8192, 0].float().norm(dim=-1).sum() for i in range(0, len(raw), 8192))
        del base_model, chat_model
        gc.collect(), t.cuda.empty_cache()
        x_real_train, x_real_heldout, _ = prepare_pair(raw)
        del raw
        print(
            f"layer {LAYER}: {len(x_real_train):,} training and {len(x_real_heldout):,} held-out token positions, "
            f"d_model {x_real_train.shape[-1]}"
        )
        print(f"mean norm of (chat - base) as a share of the mean base norm: {(diff_norm / base_norm).item():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## An L1 crosscoder, and what it says about ownership

We train a crosscoder with 8,192 latents, which is about 9 times the 896 dimensions of the residual stream, on the layer-12
activations. We reuse `Crosscoder`, `crosscoder_loss` and `train_crosscoder` from Part 2 unchanged.

Each model's decoder starts from its own random directions, as in the toy and in Kissane et al.'s open replication of
crosscoders. So at step 0 a latent points one way in model A and an unrelated way in model B, with equal norms: every ratio starts at
0.5. To see how much of that start is left after training, we record each decoder row's **displacement**: how far it
moved from where it began, as a fraction of its starting norm.

We report the held-out **fraction of variance unexplained** (FVU: 0 is perfect, 1 is no better than predicting the mean) and the
average number of latents on per token (L0).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

WIDTH, STEPS, BATCH = 8192, 1500, 4096
L1_COEF = 1.5  # the L1 coefficient every L1 run below starts from


def train_real(
    kind: str,
    x_train: t.Tensor,
    x_heldout: t.Tensor,
    *,
    shared_init: bool = False,
    l1_coef: float = L1_COEF,
    k: int = 32,
    seed: int = 0,
):
    """Train a crosscoder of the given kind ("l1" or "batchtopk") and report its held-out quality."""
    t.manual_seed(seed)
    if kind == "l1":
        model = Crosscoder(x_train.shape[-1], WIDTH, seed=seed, shared_init=shared_init).to(x_train.device)
    else:
        model = BatchTopKCrosscoder(x_train.shape[-1], WIDTH, k=k, seed=seed, shared_init=shared_init).to(x_train.device)
        l1_coef = 0.0
    initial_decoder = model.decoder.detach().clone()
    began = time.time()
    train_crosscoder(model, x_train, l1_coef=l1_coef, steps=STEPS, lr=1e-3, batch_size=BATCH, lr_decay=0.2, seed=seed)
    report = crosscoder_report(model, x_heldout)
    report["seconds"] = time.time() - began
    # how far each decoder row moved, as a fraction of the norm it started with: shape (2, n_latents)
    report["displacement"] = (model.decoder.detach() - initial_decoder).norm(dim=-1) / initial_decoder.norm(dim=-1)
    return model, report


if MAIN:
    if RUN_REAL:
        l1_model, l1_report = train_real("l1", x_real_train, x_real_heldout)
        print(
            f"L1 crosscoder: FVU {l1_report['fvu']:.3f}, L0 {l1_report['l0']:.1f}, "
            f"{int((l1_report['fire_rate'] > 0).sum())} of {WIDTH} latents ever fire, "
            f"trained in {l1_report['seconds']:.0f} s"
        )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now read the owners off the decoders. The cell first shows one token: the five latents that write most into it, with their two decoder norms.
Then comes the decoder-norm ratio of every latent that fires on held-out tokens, summarised three ways: the middle 98% of the
ratios (the range from the 1st to the 99th percentile), the extremes, and how many latents sit outside 0.4 to 0.6. In the
toy, exclusive latents sat at 0 and 1.

**Make a prediction first:** if chat tuning added features the base model doesn't have, a crosscoder should give some latents
a ratio near 1. Over 8,192 live latents of a 0.5B model, how many do you expect with a ratio above 0.9: none, a few
dozen or hundreds? And what is the middle 98% of the ratios: from about 0.1 to 0.9, or something much narrower?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def alive_latents(report: dict[str, object], n_tokens: int, min_fires: int = 5) -> t.Tensor:
    """Latents that fired on at least `min_fires` held-out tokens: dead latents have meaningless decoder norms."""
    return (report["fire_rate"] * n_tokens >= min_fires).cpu()


def ratio_summary(ratio: t.Tensor, alive: t.Tensor) -> dict[str, float]:
    """The shape of a crosscoder's decoder-norm ratios over its live latents."""
    live = ratio[alive]
    low, high = live.quantile(t.tensor([0.01, 0.99])).tolist()
    return {
        "live latents": int(alive.sum()),
        "1st percentile": low,
        "99th percentile": high,
        "width of middle 98%": high - low,
        "min": live.min().item(),
        "max": live.max().item(),
        "outside 0.4 to 0.6": int(((live < 0.4) | (live > 0.6)).sum()),
        "above 0.9": int((live > 0.9).sum()),
    }


if MAIN:
    if RUN_REAL:
        n_heldout_tokens = len(x_real_heldout)
        # one token first: the five latents that write most, and how loudly each writes into the two models
        row_order = t.randperm(len(token_rows), generator=t.Generator().manual_seed(0))
        heldout_tokens = token_rows[row_order][int(0.9 * len(token_rows)) :, 1:].reshape(-1)
        position = 40
        with t.no_grad():
            z_one = l1_model.encode(x_real_heldout[position : position + 1].float())[0]
        base_norms, chat_norms = l1_model.decoder.detach().norm(dim=-1)
        print(f"one held-out token, the last of {tokenizer.decode(heldout_tokens[position - 8 : position + 1])!r}:")
        for latent in (z_one * (base_norms + chat_norms)).topk(5).indices.tolist():
            print(f"  latent {latent}: amplitude {z_one[latent]:.2f}, decoder norm {base_norms[latent]:.3f} in base, {chat_norms[latent]:.3f} in chat")
        l1_ratio = decoder_norm_ratio(l1_model).cpu()
        l1_alive = alive_latents(l1_report, n_heldout_tokens)
        print("L1 crosscoder, base vs chat:", {k: round(v, 3) for k, v in ratio_summary(l1_ratio, l1_alive).items()})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** Can you conclude that chat tuning added no feature at this layer?

<details>
<summary>Answer</summary>

The crosscoder leaves 0.268 of the held-out variance unexplained, with about 139 latents on per token. The middle 98% of its 8,172 live
latents have ratios between 0.486 and 0.513. The largest is 0.559 and the smallest 0.391, and not one is above 0.9. Next to the toy's zeros
and ones this is a spike at "shared".

Don't conclude yet that chat tuning added nothing. You've read one statistic from one crosscoder. You don't know how wide the
spike would be if the two models were the same, and you don't know whether a real chat-only feature would have stuck out of it. The next
sections measure both.
</details>

## BatchTopK instead of L1

The L1 penalty has a side effect that matters for diffing. It charges a latent for its decoder norms, so it can pay to
shrink a decoder on whichever model needs it less. A latent that is only a little more useful for the chat model can end
up with its base decoder shrunk, and then it *looks* more chat-specific than it is. It's the sparsity rule, not the models,
that made it so.

In [6.1] you built **BatchTopK**: instead of a penalty, keep the $k \times$ batch-size largest activations across the
whole batch and zero the rest. There's no L1 and no decoder-norm charge, so nothing rewards shrinking a decoder. We train
a BatchTopK crosscoder with $k$ set to the L1 crosscoder's L0 on training tokens, check on held-out tokens that the two are about equally
sparse, and compare their ratios.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class BatchTopKCrosscoder(Crosscoder):
    """A crosscoder whose latents are the k largest activations per token on average, as in 6.1 (no L1 needed).

    While training it keeps the k * batch largest of the batch's activations; it also tracks a running threshold so that
    at test time, tokens can be encoded one at a time.
    """

    def __init__(self, d_model: int, n_latents: int, *, k: int, seed: int = 0, shared_init: bool = False):
        super().__init__(d_model, n_latents, seed=seed, shared_init=shared_init)
        self.k = k
        self.register_buffer("threshold", t.zeros(()))

    def encode(self, x: t.Tensor) -> t.Tensor:
        pre_acts = t.einsum("bmd,mdl->bl", x, self.encoder) + self.b_enc
        if not self.training:
            return batchtopk_encode(pre_acts, self.k, threshold=self.threshold)
        z = batchtopk_encode(pre_acts, self.k)
        if (z > 0).any():
            self.threshold.mul_(0.99).add_(0.01 * z[z > 0].min().detach())
        return z


if MAIN:
    if RUN_REAL:
        # choose k on training tokens, so the held-out tokens stay out of every choice
        k_match = round(crosscoder_report(l1_model, x_real_train[:32768])["l0"])
        btk_model, btk_report = train_real("batchtopk", x_real_train, x_real_heldout, k=k_match)
        btk_ratio = decoder_norm_ratio(btk_model).cpu()
        btk_alive = alive_latents(btk_report, n_heldout_tokens)
        print(
            f"BatchTopK crosscoder (k={k_match}): FVU {btk_report['fvu']:.3f}, "
            f"held-out L0 {btk_report['l0']:.1f} (L1 crosscoder: {l1_report['l0']:.1f}), trained in {btk_report['seconds']:.0f} s"
        )
        print("BatchTopK, base vs chat:", {k: round(v, 3) for k, v in ratio_summary(btk_ratio, btk_alive).items()})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A control that should find nothing

Now the control that tells you how far the ratios spread when there's nothing to find. Train the same L1 crosscoder on the
base model against itself: both "models" are the base model's layer-12 activations on the same tokens.

**Make a prediction first:** both decoders now see identical data, but they start in unrelated directions. After 1,500 steps, will
a typical latent's two decoders point the same way? How far will a typical decoder row have moved from where it
started: a tenth of its norm, half, or more than its whole norm?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_REAL:
        x_same_train, x_same_heldout = (x[:, :1].expand(-1, 2, -1).contiguous() for x in (x_real_train, x_real_heldout))
        runs = {"base vs chat": (l1_model, l1_report), "base vs base": train_real("l1", x_same_train, x_same_heldout)}
        control_table = {}
        for name, (model, report) in runs.items():
            alive = alive_latents(report, n_heldout_tokens)
            summary = ratio_summary(decoder_norm_ratio(model).cpu(), alive)
            cosine = F.cosine_similarity(model.decoder[0], model.decoder[1], dim=-1).detach().cpu()[alive]
            moved = report["displacement"].cpu()[:, alive]
            control_table[name] = {
                "FVU": report["fvu"],
                "L0": report["l0"],
                "middle 98% width": summary["width of middle 98%"],
                "largest ratio": summary["max"],
                "median cosine of A and B decoders": cosine.median().item(),
                "median displacement": moved.median().item(),
                "share moved less than half their norm": (moved < 0.5).float().mean().item(),
            }
        control_table = pd.DataFrame(control_table)
        print(control_table.to_string(float_format=lambda v: f"{v:.3f}"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** Which rows tell the two columns apart, and which don't? What does that say about reading a ratio near 0.5?

<details>
<summary>Answer</summary>

By their ratios, two identical models look much like base against chat. Their middle 98% has a width of 0.022 against 0.026, and their largest
ratio is 0.521 against 0.559. So nearly all of the spread you saw for the real pair is what training produces when there's nothing to find.

The other rows are the surprise. Both decoders were trained on *identical* data, yet a typical latent's two decoder rows are almost
orthogonal (median cosine 0.04), and a typical row moved by only 0.39 of its starting norm. About two thirds of the rows
moved by less than half. For most latents, then, a ratio near 0.5 is largely the ratio they *started* with. It isn't evidence that training
found the feature in both models and gave it equal weight. The BatchTopK crosscoder can't settle it either: it has no penalty on decoder
norms, its largest ratio is 0.530, and its FVU of 0.484 is worse than the L1 crosscoder's 0.268. We matched only the sparsity and tuned nothing else.

So "the ratios are all near 0.5" has two readings: nothing differs, or this crosscoder wouldn't have shown it. The control can't
tell them apart, because it only says what "nothing" looks like.
</details>

## How big a difference could this crosscoder see?

The control tells you how wide the ratios get when the two models are identical. It can't tell you the other half: if
chat tuning *had* added a feature, would this crosscoder, with this width, this penalty and this many tokens, have given
it a latent near 1? In the toy it did, but the toy had 12 dimensions and nothing else going on. Here the crosscoder
also has to reconstruct 896 dimensions of real, busy activations, and a model-specific feature has to compete with all
of that for latents.

So we do what Part 1 did and plant the answer, this time in real activations: one fixed random direction, added to model B
only, at 10% of token positions, with an amplitude between 0.5 and 1.5 times a chosen **strength** times the typical norm of
an activation. We do it in two settings:

- **two identical models**: base against base, where the planted feature is the only difference there is;
- **two different models**: the real pair, with the feature planted on the chat side, on top of everything chat tuning changed.

And we need a rival. A crosscoder takes a training loop and 29 million parameters. The cheap way to find "where do two models
differ" is the one from Part 3: take the difference $a^B - a^A$ and compute its top principal direction, in under a second. If that finds the
planted feature just as well, nobody needs a crosscoder.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `inject_b_only_feature`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Given activations `x` of shape `(n, 2, d_model)`, return a copy with a planted feature added to model B (index 1) only,
and the planted amplitude of every token, shape `(n,)`:

1. get the amplitude of every token from `utils.on_off_amplitude(n, rate, generator)`: 0 where the feature is off, uniform on
   [0.5, 1.5] where it is on;
2. add `amplitude * size * unit_direction` to model B, where `unit_direction` is `direction` scaled to norm 1, so that
   `size` alone sets the planted norm;
3. leave model A and the input untouched, and return activations of the same dtype as `x`.

Return the unit-free `amplitude`, not `amplitude * size`: at size 0 it is still the on/off pattern, which the control
needs as its target.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def inject_b_only_feature(
    x: t.Tensor, direction: t.Tensor, size: float, rate: float, generator: t.Generator
) -> tuple[t.Tensor, t.Tensor]:
    """Add amplitude * size * unit(direction) to model B at a fraction `rate` of tokens. Returns (x_new, amplitude)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = x.shape[0]
    amplitude = utils.on_off_amplitude(n, rate, generator)
    unit = F.normalize(direction.float(), dim=0).to(x.device)
    injected = x.clone()
    injected[:, 1] = (x[:, 1].float() + amplitude.to(x.device)[:, None] * size * unit).to(x.dtype)
    return injected, amplitude
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_inject_b_only_feature(inject_b_only_feature)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Change a copy, and only the model-B half of it. Do the addition in float and cast back at the end, because the real activations are
stored in bfloat16.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Look at a few tokens before you train anything on them. The cell plants the feature at strength 0.1 on the chat side of the real pair and prints, for ten
neighbouring held-out tokens, the planted amplitude and the size of $a^B - a^A$ before and after.

**Guess first:** could you pick out the planted tokens from the last column alone?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

SEEDS = (0, 1, 2)

if MAIN:
    if RUN_REAL:
        typical_norm = x_real_train[:, 0].float().norm(dim=-1).mean().item()
        planted_directions = [t.randn(x_real_train.shape[-1], generator=t.Generator().manual_seed(65 + seed)) for seed in SEEDS]
        few = x_real_heldout[:SEQ_LEN]
        few_planted, few_amplitude = inject_b_only_feature(few, planted_directions[0], 0.1 * typical_norm, 0.1, t.Generator().manual_seed(2))
        before, after = ((x[:, 1].float() - x[:, 0].float()).norm(dim=-1) / typical_norm for x in (few, few_planted))
        first = int((few_amplitude > 0).nonzero()[0])
        print("token          amplitude   |a_B - a_A| before   after   (in units of a typical activation's norm)")
        for i in range(max(0, first - 4), max(0, first - 4) + 10):
            print(f"{tokenizer.decode(heldout_tokens[i : i + 1])!r:14} {few_amplitude[i]:9.2f} {before[i]:20.3f} {after[i]:7.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** how much does a plant of this strength stand out on a single token?

<details>
<summary>Answer</summary>

Hardly. The two planted tokens (" am" and "ior", amplitude 1.19) end up at 0.165 and 0.206. But "el" has 0.169 and "PAR" 0.156 with nothing planted, because
the two models differ that much on ordinary tokens. Whatever finds the feature has to use its *direction*, and the fact that the same direction comes back on many tokens.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `choose_and_score`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 8 minutes on this exercise.
> ```

A method offers many candidate scores per token: a crosscoder has 8,192 latents, a set of directions has one projection each.
Pick the candidate that tracks the planted amplitude best on the **training** tokens (largest absolute correlation), and
return its column index and its absolute correlation with the amplitude on the **held-out** tokens.

Both methods go through this one function, so neither gets an easier rule. You have already written most of it in Part 2.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def choose_and_score(
    scores_train: t.Tensor, amp_train: t.Tensor, scores_heldout: t.Tensor, amp_heldout: t.Tensor
) -> tuple[int, float]:
    """Choose a column of scores, shape (n_tokens, n_candidates), on training tokens; return it and its held-out |correlation|."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    chosen, _ = match_planted_features(scores_train, amp_train[:, None].to(scores_train.device))
    index = int(chosen[0])
    truth = amp_heldout[:, None].to(scores_heldout.device)
    return index, paired_correlation(scores_heldout[:, [index]], truth, t.tensor([0])).item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_choose_and_score(choose_and_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `difference_directions`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The cheap rival. Given activations `x` of shape `(n, 2, d_model)`, return the principal directions of the difference $a^B - a^A$ as the
rows of a `(d_model, d_model)` tensor, largest variance first. Centre the difference, and compute in float32.

With 274,000 tokens an SVD of the whole matrix wastes memory. The eigenvectors of the `(d_model, d_model)` covariance matrix are the
same directions; `t.linalg.eigh` returns them as *columns*, with eigenvalues in *ascending* order.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def difference_directions(x: t.Tensor) -> t.Tensor:
    """Principal directions of a_B - a_A as rows, largest variance first: shape (d_model, d_model), float32."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    difference = x[:, 1].float() - x[:, 0].float()
    difference = difference - difference.mean(dim=0)
    _, eigenvectors = t.linalg.eigh(difference.T @ difference / len(difference))
    return eigenvectors.flip(1).T
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_difference_directions(difference_directions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `calibration_point`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Now put one whole experiment together: plant, train, choose, score, and the rival on the same planted data. `train` is a function that takes
planted training and held-out activations and returns `(model, report)`; you don't need the report.

1. Plant the feature in the training activations with a generator seeded with `2 * seed + 1`, and in the held-out activations with one
   seeded with `2 * seed + 2`. The two on/off patterns are then unrelated, and every `seed` gets its own pair.
2. Train on the planted training activations.
3. Score two latents on held-out tokens. The *best latent* is the one that tracks the planted amplitude best, chosen by `choose_and_score`.
   The *highest-ratio latent* is the one with the highest decoder-norm ratio among latents that fire on at least `MIN_FIRES` of the
   tokens you use for choosing. Use `encode_tokens`, and only the first `N_MATCH` training tokens for choosing, or the
   amplitudes won't fit in memory. If *no* latent fires that often, there is nothing to choose from: return index -1 and `math.nan`
   for both latents' scores and for `"ratio"`. (`argmax` over nothing but masked entries would hand you latent 0.)
4. Fit the difference directions on the planted training activations, project $a^B - a^A$ on them, and score the *top direction*
   and the *best direction* of all `d_model`.

Why two of each? In a real comparison nobody tells you what to look for. The highest-ratio latent and the top direction are what
each method would hand you **blind** (our word). The best latent and the best direction are chosen by someone who **knows the answer**, and say
whether the feature is in there at all. Comparing a blind score of one method with an informed score of the other would be unfair.

Return a dict with the four held-out correlations, `"highest-ratio latent"`, `"best latent"`, `"top direction"` and `"best direction"`;
which candidates won, as `"blind index"` (the highest-ratio latent), `"latent"` (the best latent) and `"direction index"` (the best
direction); the best latent's decoder-norm ratio as `"ratio"`; and the `"model"`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

N_MATCH = 32768  # training tokens used to pick a latent or a direction
MIN_FIRES = 50  # a latent that fires on fewer tokens than this isn't scored


@t.no_grad()
def encode_tokens(model: Crosscoder, x: t.Tensor, batch_size: int = 8192) -> t.Tensor:
    """Latent amplitudes of every token in x, shape (n, n_latents), in eval mode."""
    model.eval()
    z = t.cat([model.encode(x[i : i + batch_size].float()) for i in range(0, len(x), batch_size)])
    model.train()
    return z


def calibration_point(
    x_train: t.Tensor, x_heldout: t.Tensor, direction: t.Tensor, size: float, rate: float, train: Callable, seed: int = 0
) -> dict:
    """Plant a B-only feature, train a crosscoder on it, and score the crosscoder and the difference directions."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    planted_train, amp_train = inject_b_only_feature(x_train, direction, size, rate, t.Generator().manual_seed(2 * seed + 1))
    planted_heldout, amp_heldout = inject_b_only_feature(x_heldout, direction, size, rate, t.Generator().manual_seed(2 * seed + 2))
    amp_train = amp_train[:N_MATCH]
    model, _ = train(planted_train, planted_heldout)
    z_train, z_heldout = encode_tokens(model, planted_train[:N_MATCH]), encode_tokens(model, planted_heldout)
    ratio = decoder_norm_ratio(model)
    live = (z_train > 0).sum(dim=0) >= MIN_FIRES
    latent = highest = -1
    best_latent = highest_ratio = math.nan
    if live.any():
        latent, best_latent = choose_and_score(z_train, amp_train, z_heldout, amp_heldout)
        highest = int(ratio.masked_fill(~live, -1.0).argmax())
        _, highest_ratio = choose_and_score(z_train[:, [highest]], amp_train, z_heldout[:, [highest]], amp_heldout)

    directions = difference_directions(planted_train)
    scores_train, scores_heldout = (
        (x[:, 1].float() - x[:, 0].float()) @ directions.T for x in (planted_train[:N_MATCH], planted_heldout)
    )
    _, top_direction = choose_and_score(scores_train[:, :1], amp_train, scores_heldout[:, :1], amp_heldout)
    direction_index, best_direction = choose_and_score(scores_train, amp_train, scores_heldout, amp_heldout)
    return {
        "highest-ratio latent": highest_ratio,
        "best latent": best_latent,
        "top direction": top_direction,
        "best direction": best_direction,
        "blind index": highest,
        "latent": latent,
        "direction index": direction_index,
        "ratio": ratio[latent].item() if latent >= 0 else math.nan,
        "model": model,
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_calibration_point(calibration_point)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Every score goes through `choose_and_score`; for a choice you've already made, hand it matrices with a single column. If the test says a
choice was made on the wrong tokens, check which activations each score matrix came from.
</details>

Now run it at several strengths, in both settings, with three seeds each. A seed
changes the crosscoder's start, the planted direction and which tokens carry it. That is 18 crosscoders and takes about 15 minutes, so commit
to an answer while it runs.

**Make a prediction first.** Sketch held-out correlation against strength for the two blind scores, one curve for the crosscoder and one for the
difference, first for the two identical models and then for the real pair:

- At which strength does each method hand you the planted feature: gradually, or all at once?
- Which method wins on the identical models? Does the same one win on the real pair?
- Strength 0.1 adds a tenth of a typical activation's norm, and the two real models already differ by about twice that. Which method
  suffers more from it?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

STRENGTHS = {"two identical models": (0.1, 0.125, 0.2), "base vs chat": (0.1, 0.125, 0.2)}
INJECT_RATE = 0.1

if MAIN:
    if RUN_REAL:
        settings = {"two identical models": (x_same_train, x_same_heldout), "base vs chat": (x_real_train, x_real_heldout)}
        points = []
        began = time.time()
        for setting, (setting_train, setting_heldout) in settings.items():
            for strength in STRENGTHS[setting]:
                for seed in SEEDS:
                    train = lambda a, b, seed=seed: train_real("l1", a, b, seed=seed)  # noqa: E731
                    point = calibration_point(
                        setting_train, setting_heldout, planted_directions[seed], strength * typical_norm, INJECT_RATE, train, seed
                    )
                    points.append({"setting": setting, "strength": strength, "seed": seed} | point)
                    if strength not in (0.1, 0.2) or seed != 0:
                        points[-1]["model"] = None  # keep two trained models per setting for later
        points = pd.DataFrame(points)
        METHODS = ["highest-ratio latent", "best latent", "top direction", "best direction"]
        summary = points.groupby(["setting", "strength"])[["ratio"] + METHODS]
        print(f"{len(points)} crosscoders in {(time.time() - began) / 60:.1f} min. Held-out |correlation|, mean over seeds:")
        table = summary.mean()
        table["highest-ratio min"], table["highest-ratio max"] = (f()["highest-ratio latent"] for f in (summary.min, summary.max))
        print(table.to_string(float_format=lambda v: f"{v:.3f}"))
        print("\nwho won in each run:")
        winners = points[["setting", "strength", "seed", "blind index", "latent", "direction index", "ratio"]]
        print(winners.assign(same=points["blind index"] == points["latent"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One control is still missing. What does a method score that knows *nothing*? Project the difference on a random direction, which has never seen the data, and
score it by the same rule. **Guess first:** what will it get between two identical models, and what on the real pair?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def top_direction_run(
    x_train: t.Tensor, x_heldout: t.Tensor, strength: float, rate: float, seed: int = 0, random_probe: bool = False
) -> float:
    """Held-out correlation of the top difference direction with a planted feature. No crosscoder is trained.

    random_probe: project the difference on a random direction instead, as a control.
    """
    plant = lambda x, mask_seed: inject_b_only_feature(  # noqa: E731
        x, planted_directions[seed], strength * typical_norm, rate, t.Generator().manual_seed(mask_seed)
    )
    (planted_train, amp_train), (planted_heldout, amp_heldout) = plant(x_train, 2 * seed + 1), plant(x_heldout, 2 * seed + 2)
    if random_probe:
        top = F.normalize(t.randn(x_train.shape[-1], generator=t.Generator().manual_seed(500 + seed)), dim=0).to(x_train.device)
    else:
        top = difference_directions(planted_train)[0]
    project = lambda x: ((x[:, 1].float() - x[:, 0].float()) @ top)[:, None]  # noqa: E731
    return choose_and_score(project(planted_train), amp_train, project(planted_heldout), amp_heldout)[1]


if MAIN:
    if RUN_REAL:
        random_scores = {}
        for setting, (setting_train, setting_heldout) in settings.items():
            for strength in STRENGTHS[setting]:
                scores = [top_direction_run(setting_train, setting_heldout, strength, INJECT_RATE, seed, random_probe=True) for seed in SEEDS]
                random_scores[setting, strength] = sum(scores) / len(scores)
                print(f"{setting}, strength {strength}: random direction", [round(score, 3) for score in scores])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** what does that say about the difference directions' scores on the two identical models?

<details>
<summary>Answer</summary>

They can't fail. Subtract two identical activations and only the plant is left, so *every* direction reads the planted amplitude, up to rounding:
even the random one scores 0.998 or more there. The left panel below therefore tests only the crosscoder. On the real pair a random direction gets 0.24 at
most, so there a high score has to be earned.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Draw it: one panel per setting, held-out correlation against strength, solid lines for the two blind scores (with a dot per seed for the
crosscoder) dotted ones for the two informed scores, and the random direction in grey. The third panel shows what the blind choice looks at: the ratios of all live
latents in the real pair with nothing planted, with a plant of strength 0.1 and with one of 0.2.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def live_ratios(row: pd.Series) -> t.Tensor:
    """Ratios of the latents of one planted run that fire on enough held-out tokens, by the rule used for the unplanted crosscoder."""
    heldout, _ = planted_heldout_tokens(row)
    fires = (encode_tokens(row["model"], heldout) > 0).sum(dim=0)
    return decoder_norm_ratio(row["model"])[fires >= 5].cpu()


def planted_heldout_tokens(row: pd.Series) -> tuple[t.Tensor, t.Tensor]:
    """The planted held-out activations and amplitudes that one run was scored on."""
    seed = int(row["seed"])
    generator = t.Generator().manual_seed(2 * seed + 2)
    size = row["strength"] * typical_norm
    return inject_b_only_feature(settings[row["setting"]][1], planted_directions[seed], size, INJECT_RATE, generator)


if MAIN:
    if RUN_REAL:
        STYLE = {
            "highest-ratio latent": ("#2a6f97", "-", 2.5, "crosscoder, blind: highest-ratio latent"),
            "best latent": ("#2a6f97", ":", 1.5, "crosscoder, informed: best latent"),
            "top direction": ("#c1666b", "-", 2.5, "difference, blind: top direction"),
            "best direction": ("#c1666b", ":", 1.5, "difference, informed: best direction"),
        }
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
        for ax, setting in zip(axes, settings):
            rows = points[points["setting"] == setting]
            for method, (colour, line, width, label) in STYLE.items():
                mean = rows.groupby("strength")[method].mean()
                ax.plot(mean.index, mean.values, line, color=colour, lw=width, label=label)
            ax.plot(STRENGTHS[setting], [random_scores[setting, v] for v in STRENGTHS[setting]], "--", color="#9aa5b1", lw=2, label="control: random direction")
            ax.plot(rows["strength"], rows["highest-ratio latent"], "o", color="#2a6f97", alpha=0.5, ms=6)
            ax.set(
                xlabel="planted strength (fraction of a typical activation's norm)",
                ylabel="held-out |correlation| with the plant",
                ylim=(-0.03, 1.05),
                title={"two identical models": "Two identical models", "base vs chat": "Base vs chat, planted on the chat side"}[setting],
            )
        fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, ncols=5, loc="outside lower center")
        bins = [i / 50 for i in range(51)]
        axes[2].hist(l1_ratio[l1_alive].numpy(), bins=bins, color="#9aa5b1", label="nothing planted")
        for strength, colour in [(0.1, "#e0a458"), (0.2, "#2a6f97")]:
            planted_row = points[(points["setting"] == "base vs chat") & (points["strength"] == strength) & (points["seed"] == 0)].iloc[0]
            axes[2].hist(live_ratios(planted_row).numpy(), bins=bins, histtype="step", lw=2, color=colour, label=f"planted at strength {strength}")
        axes[2].annotate(
            "the latent that\ntracks the plant", (planted_row["ratio"], 1.1), (0.7, 30), fontsize=9, arrowprops={"arrowstyle": "->"}
        )
        axes[2].set(yscale="log", xlabel="decoder-norm ratio", ylabel="latents (log scale)", title="What you would see in practice")
        axes[2].legend(frameon=False, fontsize=8, loc="upper right")
        fig.savefig(assets_dir / "crosscoder_injection_calibration.png", dpi=160, bbox_inches="tight")
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/crosscoder_injection_calibration.png" width=1000>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** what does each method need in order to find the feature, and what does a miss look like?

<details>
<summary>Answer</summary>

**Two identical models.** The difference wins (correlation 1.000 at every strength), but as you just saw it couldn't lose. The crosscoder's blind choice misses the
feature at strength 0.1 (0.010 on average), finds it on all three seeds at 0.125 (0.760 to 0.985) and tracks it closely at 0.2 (0.990). If your two models differ in one thing,
don't train a crosscoder.

**Base against chat.** The order flips. At strength 0.2 the crosscoder's highest-ratio latent is the plant on every seed (0.979 to 0.995), while the top
direction of the difference scores 0.066 at most. It answers "along which direction do the models differ *most*?", and the planted feature
isn't that direction. It even does worse than a random direction, because the direction in which the models differ most is also the one with the most *other* variation to drown the plant.

**The step isn't a fixed line.** At strength 0.1 no seed finds the feature in either setting. At 0.125 on the real pair two seeds do, and the third misses it completely
(0.002). So close to the threshold, luck decides: the start, the direction and the tokens that carry it. The mean of 0.604 describes none of the three runs, which is why the dots are in the figure.

**What the dotted lines add.** The feature isn't missing from the difference. Someone who knows the answer finds a direction that tracks it, even at
strength 0.1 (0.783), where no latent does (0.081). But nothing marks that direction among the other 895. For the crosscoder, compare the
columns `blind index` and `latent` in the second table: from strength 0.125 on, the blind and the informed choice are the same latent in 11 of 12 runs. Its ratio sticks out,
which is the lone bar near 1 in the third panel. So the ratio's advantage here is that it *points at* the feature. It isn't more sensitive.

**A miss looks like nothing.** At strength 0.1 the feature is there, and nothing in the orange histogram of ratios gives it away: it is about as narrow as the grey one with nothing planted.

**How far this carries.** We planted three random directions, each on random tokens at one rate. A random direction in 896 dimensions is almost orthogonal
to everything the base model writes. A feature that chat tuning really adds may lie close to existing ones, and may fire in particular contexts, so it could need a very different
strength. The step tells you what this crosscoder does with *planted* features. It isn't a detection limit for natural ones.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The top direction needs no training, so you can follow it to larger strengths in a few seconds. **Guess first:** on the real pair, does its score climb
smoothly with the strength?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_REAL:
        for strength in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5):
            scores = [top_direction_run(x_real_train, x_real_heldout, strength, INJECT_RATE, seed) for seed in SEEDS]
            print(f"base vs chat, strength {strength}: top direction", [round(score, 3) for score in scores])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** why does the score switch instead of climbing?

<details>
<summary>Answer</summary>

A principal direction is decided by a contest in variance. Up to strength 0.25 something that chat tuning changed varies more than the planted feature,
and since the top direction is that something, it carries little trace of the plant (0.167 at most). From strength 0.3 the plant varies most, and the
top direction is the plant (0.915 or more on every seed).

The switch is this sharp because a random direction is almost orthogonal to whatever else differs. A feature that shares part of its direction with the leading
difference would come in gradually. Where the switch sits depends on how much *else* differs between the two models. Between two identical models nothing else does, which is why the threshold vanished there.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - explain a narrow histogram (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Go back to the real pair with nothing planted: no latent had a ratio above 0.56. Three people explain it.

- **Ana:** chat tuning added no feature at layer 12. It only nudged features the base model already had.
- **Ben:** it added some, but they are too weak or too rare for this crosscoder.
- **Chloe:** 1,500 steps from random decoders is too little training for a ratio to move far from 0.5.

For each person, write down what they predict for a run you've already made. Which of the three does the calibration rule out? For the ones still
standing, name one new run whose result would separate them, and say which result would favour whom.

<details>
<summary>Answer</summary>

- **Ana** predicts what you saw, a histogram as narrow as two identical models give. But so does Ben, so the histogram can't favour either.
- **Ben** predicts that a planted feature is missed when it's weak and found when it's strong. The calibration shows just that for
  planted features. In both settings no seed finds one of strength 0.1, and every seed finds one of 0.2. In between, at 0.125, two of three seeds find it in the real pair.
- **Chloe** predicts that *no* latent gets a ratio far from 0.5, however strong the feature. The calibration rules this out: with the same
  1,500 steps and the same starting decoders, a planted feature of strength 0.2 got a latent with a ratio between 0.896 and 0.997. A weaker form of her
  claim survives, that more training would move the threshold.

What's left is Ana against Ben, and no ratio from this crosscoder can decide it. One run that would: train on many more tokens, or with a wider
dictionary, and *repeat the calibration* to confirm that the threshold really dropped. If ratios near 1 then appear on the unplanted pair, that favours
Ben. If the threshold drops and the histogram stays as narrow, Ben has to retreat to weaker features, or to ones that are harder to find than random directions.
He can always do that. The honest conclusion is therefore not "chat tuning added nothing", and not a bound on what it added either. It is: "this crosscoder shows no
chat-only latent, and it would have shown a *random* direction of about this strength at this rate".
</details>

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the starting point matter?

We started the two decoders in unrelated directions. Minder et al. (2025) do the opposite for model diffing: they give both models **the
same initial weights**, so that every latent begins as a perfectly shared feature. Your `shared_init` flag does that. It
sounds like the better idea, since most features *are* shared.

**Question without code:** suppose you train with `shared_init=True` on two *identical* models. What will every latent's ratio and decoder
cosine be after training, and what does that do to the base-against-base control?

<details>
<summary>Answer</summary>

Exactly 0.5 and exactly 1, for every latent, however long you train. Swap the names of the two models: the data is the same, the loss
is symmetric, and the starting weights are the same, so the two decoders get identical gradients at every step and never separate. The control
then can't come out any other way. It would tell you nothing about how much spread training causes by itself. With
independent starts the control can fail, which is what makes it worth running.
</details>

**Make a prediction first:** now plant the feature at strength 0.125 in model B of the identical pair and train from a shared start. Will the
feature be found as often as from independent starts? When a latent does track it, will its ratio be as high?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_REAL:
        INIT_STRENGTHS = (0.125,)
        shared_points = []
        for strength in INIT_STRENGTHS:
            for seed in SEEDS:
                train = lambda a, b, seed=seed: train_real("l1", a, b, seed=seed, shared_init=True)  # noqa: E731
                point = calibration_point(
                    x_same_train, x_same_heldout, planted_directions[seed], strength * typical_norm, INJECT_RATE, train, seed
                )
                shared_points.append({"start": "shared", "strength": strength, "seed": seed} | point)
        independent = points[(points["setting"] == "two identical models") & points["strength"].isin(INIT_STRENGTHS)]
        starts = pd.concat([independent.assign(start="independent"), pd.DataFrame(shared_points)])
        print(
            starts.pivot(index=["strength", "seed"], columns="start", values=["best latent", "ratio"])
            .to_string(float_format=lambda v: f"{v:.3f}")
        )
        del shared_points

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** What does the choice of start change, and what does it leave alone?

<details>
<summary>Answer</summary>

The start matters here. From independent starts all three seeds find the feature (correlations 0.760, 0.985 and 0.906, ratios 0.78 to 1.00). From a shared start none
does: the best latent's correlation is 0.274 at most, and its ratio stays between 0.52 and 0.59. The data, the planted tokens and the number of steps are the same. A likely
reason is that a shared start gives every latent two *identical* decoder rows, so one that is to become model B's own has to unlearn the whole of its model-A row first, while independent starts happen to
offer some latents that already lean the right way. We didn't test that explanation.

Don't read this as "a shared start can't find exclusive features". You tested one strength, and it sits right at the step, where small changes decide. Change `INIT_STRENGTHS` to
`(0.2,)` to see whether the gap survives away from it. (`starts` compares with the runs you already have, so use a strength from the sweep.)

The start also decides what your *control* can tell you. From a shared start, two identical models give a perfect spike at 0.5 by construction, and any spread in the
real pair then looks like a discovery. Both are reasons why the lesson starts its decoders independently.
</details>

## Latent scaling

A ratio near 1 is what a crosscoder shows for a feature one model lacks, but a ratio can also be pushed up by the way the
crosscoder was trained. **Latent scaling** (Minder et al., 2025) checks a chat-leaning latent against the base model's
own activations: if this latent's chat direction were allowed to appear in the base model as loudly as it likes, how
much of it would we find there, and where would it come from?

Take latent $i$ with its chat decoder direction $d_i = d^{\text{chat}}_i$ and amplitudes $z_{n,i}$ over tokens $n$. For a
target vector $y_n$ (something about the base model at token $n$), fit the single scale $\beta$ that best matches
$\beta\, z_{n,i}\, d_i$ to $y_n$, by least squares:

$$\beta_i(y) = \frac{\sum_n z_{n,i}\, \langle y_n, d_i \rangle}{\sum_n z_{n,i}^2\, \lVert d_i \rVert^2}.$$

The base activation splits into three parts: what latent $i$ itself writes into the base model, what all the *other*
latents write, and what the crosscoder misses:

$$a^{\text{base}}_n = \underbrace{z_{n,i}\, d^{\text{base}}_i}_{\text{own}}
+ \underbrace{\big(\hat a^{\text{base}}_n - z_{n,i}\, d^{\text{base}}_i\big)}_{\text{others}}
+ \underbrace{\big(a^{\text{base}}_n - \hat a^{\text{base}}_n\big)}_{\text{error}}.$$

Least squares is linear in $y$, so $\beta(\text{activation}) = \beta(\text{own}) + \beta(\text{others}) + \beta(\text{error})$.
We report each as a fraction of the chat model's own $\beta(\text{activation})$, which is about 1 for a latent the chat
model uses fully. Then:

- **Total** ($\beta$ of the activation) says how much of the direction the base model has at all, on the tokens where this
  latent fires. Near 0 is what a chat-only feature looks like, near 1 a direction both models use alike.
- **Own**, **others** and **error** say where the crosscoder put the base model's share: in this latent's base decoder, in
  other latents, or nowhere.

It's tempting to go further and turn the parts into diagnoses. Minder et al. do, with two measurements of their own: the ratio of
the base model's $\beta$ to the chat model's, once for the crosscoder's reconstruction and once for its error. They call a latent
chat-specific only if the first is below 0.5 and the second below 0.2. For the error they leave the latent itself out of the reconstruction, so
that whatever it contributes lands in the error (their Appendix E.2); our *error* keeps the latent in. They use the failures to flag two ways L1 training can make a shared
feature look chat-only: "latent decoupling" (other latents write it in the base model) and "complete shrinkage" (it is left in the error).
Our split is a different one, and we don't apply their labels to it. A large *others* share, in particular, doesn't show
decoupling. Dictionary directions overlap, so other latents that fire on the same tokens write along $d_i$ in any crosscoder,
including one trained on two identical models. You need to know what the shares look like where there's nothing to diagnose, and the
base-against-base crosscoder tells you.

Leaving out the latent's own contribution matters too. A latent that both models share, reconstructing both perfectly by
itself, has $\beta(\text{reconstruction}) = 1$ in the base model; a test that looked only at the whole reconstruction would credit
"other latents" although no other latent exists.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `latent_scaling`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Given activations `x` of shape `(n, 2, d_model)`, the crosscoder's `reconstruction` of the same shape, the latents'
amplitudes `z` of shape `(n, k)` and their decoders `decoders` of shape `(2, k, d_model)` (index 0 base, index 1 chat),
return a dict with four tensors of shape `(2, k)`, each the least-squares $\beta$ for both models:

- `"beta_act"`: target the activation `x`;
- `"beta_own"`: target the latent's own contribution $z_{n,i}\, d^m_i$;
- `"beta_others"`: target the reconstruction *minus* the latent's own contribution;
- `"beta_err"`: target the error `x - reconstruction`.

Fit every model against the **chat** direction `decoders[1]`. Both `x` and `reconstruction` already have the decoder
bias subtracted. Guard against a latent that never fires (a zero denominator).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def latent_scaling(x: t.Tensor, reconstruction: t.Tensor, z: t.Tensor, decoders: t.Tensor) -> dict[str, t.Tensor]:
    """Least-squares scales of z_i * d_chat_i against the activation, own part, other latents and error of each model."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    direction = decoders[1]  # (k, d_model): every model is fitted against the chat direction
    denominator = (z.pow(2).sum(dim=0) * direction.pow(2).sum(dim=-1)).clamp_min(1e-12)

    def scale(projection: t.Tensor) -> t.Tensor:  # projection[n, m, i] = <y_n for model m, d_i>
        return t.einsum("nmk,nk->mk", projection, z) / denominator

    project = lambda y: t.einsum("nmd,kd->nmk", y, direction)  # noqa: E731
    own = z[:, None, :] * t.einsum("mkd,kd->mk", decoders, direction)[None]  # <z_i d^m_i, d_i>
    return {
        "beta_act": scale(project(x)),
        "beta_own": scale(own),
        "beta_others": scale(project(reconstruction) - own),
        "beta_err": scale(project(x - reconstruction)),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_latent_scaling(latent_scaling)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

All four targets need the same two steps: project the target on each latent's chat direction, then combine the projections over tokens. Write
that as one helper and call it four times. The latent's own contribution is the only target that differs per latent; what is its projection on
$d_i$, written with a dot product of two decoder rows? If the test complains about amplitudes other than 1, look at what the formula divides by.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

N_LEANING = 40  # how many of the most chat-leaning latents we examine


@t.no_grad()
def direction_shares(
    model: Crosscoder, x: t.Tensor, latents: t.Tensor, min_fires: int = MIN_FIRES
) -> dict[str, t.Tensor]:
    """What the base model has along each latent's chat direction, as shares of what the chat model has there.

    total = own + others + error. A latent that fires fewer than `min_fires` times in x gets nan: there is too little to fit.
    """
    x = x.float()
    z, reconstruction = model(x)
    latents = latents.to(x.device)
    scaling = latent_scaling(x - model.b_dec, reconstruction - model.b_dec, z[:, latents], model.decoder[:, latents])
    fires = (z[:, latents] > 0).sum(dim=0)
    chat_total = scaling["beta_act"][1]
    supported = (fires >= min_fires) & (chat_total > 1e-3)
    names = {"total": "beta_act", "own": "beta_own", "others": "beta_others", "error": "beta_err"}
    shares = {name: t.where(supported, scaling[key][0] / chat_total, t.nan).cpu() for name, key in names.items()}
    return {"fires": fires.cpu()} | shares


def most_chat_leaning(ratio: t.Tensor, alive: t.Tensor, n: int = N_LEANING) -> t.Tensor:
    """The `n` live latents with the highest decoder-norm ratio."""
    return t.where(alive, ratio, t.full_like(ratio, -1.0)).topk(n).indices


if MAIN:
    if RUN_REAL:
        share_table, chat_shares = {}, None
        for name, (model, report) in runs.items():
            leaning = most_chat_leaning(decoder_norm_ratio(model).cpu(), alive_latents(report, n_heldout_tokens))
            shares = direction_shares(model, x_real_heldout if name == "base vs chat" else x_same_heldout, leaning)
            scored = ~shares["total"].isnan()
            share_table[name] = {f"median {part}": shares[part][scored].median().item() for part in ("total", "own", "others", "error")}
            share_table[name] |= {
                "scored latents": int(scored.sum()),
                "others larger than own": int((shares["others"] > shares["own"])[scored].sum()),
                "total below 0.5": int((shares["total"] < 0.5)[scored].sum()),
            }
            if name == "base vs chat":
                chat_shares, chat_leaning = shares, leaning
        print(f"the {N_LEANING} most chat-leaning latents of each crosscoder:")
        print(pd.DataFrame(share_table).to_string(float_format=lambda v: f"{v:.2f}"))
        # the planted feature at strength 0.2, seed 0: a known chat-only answer in each setting
        for _, row in points[points["model"].notna() & (points["strength"] == 0.2)].iterrows():
            heldout, _ = planted_heldout_tokens(row)
            planted = direction_shares(row["model"], heldout, t.tensor([row["latent"]]))
            print(
                f"planted at {row['strength']}, {row['setting']} (ratio {row['ratio']:.3f}):",
                {name: round(value.item(), 2) for name, value in planted.items()},
            )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** Do the real pair's most chat-leaning latents look like the planted, chat-only one?

<details>
<summary>Answer</summary>

Mostly not. For the 40 most chat-leaning latents of the real pair the median *total* is 0.87: on the tokens where they fire, the base model has most of
their direction too. The planted feature's total is 0.21 between identical models and 0.20 in the real pair. It isn't 0, because other things the base model writes on those tokens
overlap a little with any direction. A latent that leans to the chat side by a few hundredths in its ratio isn't a chat-only feature.

**The base-against-base column is the control**, and it is needed twice. First, three of the real pair's 40 latents have a total below 0.5. That sounds like three candidates, until you
see that two of the control's 38 do as well, where nothing can be chat-only. (With identical activations you might expect every total to be 1. The two models' decoder
biases are learned separately, though, and we subtract them, so the median is 1.04 and single latents stray further.) Second, look at how the total splits. *Others* is larger than
*own* in 32 of 40 latents of the real pair, and in 31 of 38 of the control. A large *others* share turns up where nothing differs, so in the real pair it can't be read
as a sign that training moved a feature into other latents.
</details>

## Try it yourself

Pick one of the most chat-leaning latents and look at what it fires on: the text around its strongest held-out activations.
Change `which` to move down the list. Is it a chat-formatting token, a refusal phrase, a topic? Does what you see fit how
much of its direction the base model has?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_REAL:
        which = 0  # change this: 0 is the most chat-leaning latent
        latent = int(chat_leaning[which])
        z_latent = encode_tokens(l1_model, x_real_heldout)[:, latent].cpu()
        top = z_latent.topk(8)
        print(
            f"latent {latent}: decoder-norm ratio {l1_ratio[latent]:.3f}, base model has {chat_shares['total'][which]:.2f} of its "
            f"direction, fires on {100 * (z_latent > 0).float().mean():.2f}% of held-out tokens"
        )
        for value, position in zip(top.values.tolist(), top.indices.tolist()):
            print(f"  {value:6.2f}  ...{tokenizer.decode(heldout_tokens[max(0, position - 8) : position + 1])!r}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>What we saw for <code>which = 0</code></summary>

The most chat-leaning latent (ratio 0.559) fires hardest on one fixed spot: the token that closes Qwen's default system prompt, "You are Qwen, created by Alibaba Cloud. You are a helpful
assistant." The base model still has 0.59 of its direction. All eight examples are the same text, so this shows where the latent fires hardest. It doesn't show what else it fires on.
</details>

**Summary.** On this pair, at layer 12, the decoder-norm ratios of the base-against-chat crosscoder are almost as narrow as those of two identical models, and no latent
sits near 1. The calibration says what that is worth. A random direction planted on 10% of the chat model's tokens is found on every seed at a strength of 0.2 of a typical
activation's norm, on two of three seeds at 0.125, and at 0.1 it leaves no trace in the ratios. A natural feature may be easier or harder to find than a random direction, so this isn't a bound on what chat
tuning added. It does show that "no ratio near 1" can happen with a model-specific feature present.

The calibration also says when the crosscoder earns its cost. Between two identical models any direction of the difference shows the planted feature,
but only because nothing else is left after subtracting. Between two models that already differ, that direction points elsewhere, while the
crosscoder's highest-ratio latent still *is* the planted feature once that is strong enough.

**What supports what.** Each claim of this lesson, with the experiment behind it:

| claim | experiment |
|---|---|
| A decoder-norm ratio near 0 or 1 marks a feature that only one model has | the toy, where the owners are planted (Part 2) |
| The B-only latent carries the behaviour difference | removing it, against 200 random and 200 orthogonal directions of the same size (Part 3) |
| Ratios this narrow are what training gives when nothing differs | the base-against-base crosscoder (Part 4) |
| A ratio near 1 *would* have appeared for a strong enough random direction | the planted feature at rising strengths, three seeds (Part 4) |
| On a real pair, the most different direction needn't be the planted one | the top difference direction and the random direction (Part 4) |
| The base model shares the chat-leaning latents' directions | latent scaling, next to the same measurement on the planted feature (Part 4) |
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
You've planted features in a toy pair, built a crosscoder and read its decoder norms, and tested the claim "these latents
exist only in the chat model" against a control, a planted feature and latent scaling on Qwen2.5-0.5B. We ran five more experiments, each changing one thing, and we
haven't shown you any of them. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding:
if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a
failure. It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is
off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result
   from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental
   model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw.

**Scoring.** A question gives full points for the right interval and nothing for any other. The score is for you: it isn't saved or sent anywhere. Expect
to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

Questions 3 to 5 use the Qwen2.5-0.5B activations, so their reveals need the GPU run; on a CPU, answer them anyway and
skip those reveals.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A louder copy &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In the toy, both models write the shared topic feature equally loudly, and the latent matched to it had a
decoder-norm ratio of 0.43.

**This question changes.** Model B still has every feature it had before, but writes the shared topic three times as loudly as model A.

```diff
- pair = make_planted_pair()
+ pair = make_planted_pair(topic_gain_b=3.0)
```

The **decoder-norm ratio** of the latent matched to the shared topic is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.3 | 0.3 to 0.45 | 0.45 to 0.6 | 0.6 or more |

## Q2. Much more noise &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At `noise_std=0.005`, the B-only latent separated the high-difference examples from the rest with a
held-out AUC of 0.990.

**This question changes.** You make the activations two hundred times noisier.

```diff
- pair = make_planted_pair(noise_std=0.005)
+ pair = make_planted_pair(noise_std=1.0)
```

The B-only latent's held-out AUC (six latents, `l1_coef=0.05`, latent chosen and sign fixed on the training examples)
is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.55 | 0.55 to 0.62 | 0.62 to 0.92 | 0.92 to 0.97 | 0.97 or more |

## Q3. Stronger and much rarer &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** On the two identical models you planted a model-B-only feature. At strength 0.2 on 10% of tokens, the latent that tracked it
best had, on average over three seeds, a held-out correlation of 0.990 and a decoder-norm ratio of 0.951.

**This question changes.** You plant it twice as strongly, on 1% of tokens.

```diff
- calibration_point(x_same_train, x_same_heldout, planted_directions[seed], 0.2 * typical_norm, rate=0.1, train=train, seed=seed)
+ calibration_point(x_same_train, x_same_heldout, planted_directions[seed], 0.4 * typical_norm, rate=0.01, train=train, seed=seed)
```

The **decoder-norm ratio** of the latent that tracks the planted feature (chosen on training tokens) is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.55 | 0.55 to 0.65 | 0.65 to 0.75 | 0.75 to 0.97 | 0.97 or more |

## Q4. The cheap rival gets more tokens &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** On the real pair, with the feature planted on the chat side at strength 0.2 on 10% of tokens, the blind choice of
the cheap method, the *top* difference direction, had a held-out correlation of 0.037 on average with the planted amplitude.

**This question changes.** You plant the feature on 40% of the tokens, at the same strength. No crosscoder is involved.

```diff
- top_direction_run(x_real_train, x_real_heldout, strength=0.2, rate=0.1)
+ top_direction_run(x_real_train, x_real_heldout, strength=0.2, rate=0.4)
```

The **held-out correlation** of the top difference direction with the planted amplitude is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.3 | 0.3 to 0.6 | 0.6 to 0.9 | 0.9 or more |

## Q5. Rarer, but no stronger &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** On the two identical models, at strength 0.2 on 10% of tokens, the latent that tracked the planted feature
had, on average over three seeds, a held-out correlation of 0.990 and a decoder-norm ratio of 0.951.

**This question changes.** You plant it at strength 0.2 on 1% of tokens.

```diff
- calibration_point(x_same_train, x_same_heldout, planted_directions[seed], 0.2 * typical_norm, rate=0.1, train=train, seed=seed)
+ calibration_point(x_same_train, x_same_heldout, planted_directions[seed], 0.2 * typical_norm, rate=0.01, train=train, seed=seed)
```

The **decoder-norm ratio** of the latent that tracks the planted feature (chosen on training tokens) is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.55 | 0.55 to 0.65 | 0.65 to 0.75 | 0.75 to 0.97 | 0.97 or more |

## Your answers

Questions 3 to 5 ask about the mean over three seeds. In our runs all three seeds land in the same interval.

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and
the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "a" to "e"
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
from quiz import Interval, Quiz

quiz = Quiz(
    {
        "Q1": Interval("e", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Interval("d", points=3),
        "Q4": Interval("e", points=3),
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
<summary>Reveal - Q1: a louder copy</summary>

**Key: e (ratio 0.746).** Both models have the topic feature, and the latent for it is shared in every sense that matters. But the
ratio compares how *loudly* the two decoders write, and model B's copy is three times as loud: $3 / (1 + 3) = 0.75$. The cut-offs in
`ownership` call anything above 0.75 model B's own.

*Mental model:* a ratio away from 0.5 says "louder in one model", which includes "absent from the other" as the extreme case. In a real
pair, chat tuning can turn a feature up without adding one. That is why the ratio needs a second measurement, such as latent scaling, and
why Part 4 rescales both models' activations before it trains.

*If you chose d:* you read "both models have it" as "ratio 0.5".
</details>

<details>
<summary>Reveal - Q2: much more noise</summary>

**Key: c (AUC 0.830).** The noise now has 200 times the standard deviation, about as large in each of the 12 dimensions as
a planted feature's amplitude. The held-out AUC falls from 0.990 to 0.830.

An AUC of 0.830 sounds as if the crosscoder still found model B's feature. It didn't. The A-only and the B-only feature
are both matched to the *same* latent, whose correlation with B's amplitude is only 0.54 and whose ratio of 0.72 reads as "shared".
Even the true planted amplitude of B's feature, known exactly, would only score 0.727. So where does 0.830 come from?

From the noise. The label is computed from the noisy activations, so at this noise level most of the behaviour difference *is* noise along
the readout: that noise alone predicts the label with an AUC of 0.901. The latent reads the same noisy activations, so it
picks some of that up and beats the true feature at predicting the label.

*Mental model:* predicting a behaviour and recovering a feature are two different results. A latent can do the first by
reading whatever the label was computed from, noise included. To claim the second you need the correlation with the
feature, or an intervention.

*If you chose a or b:* you may have expected the prediction to fail along with the recovery.
</details>

<details>
<summary>Reveal - Q3: stronger and much rarer</summary>

**Key: d (ratio 0.833, 0.924 and 0.821).** A latent does track the feature, almost perfectly (held-out correlation 0.983 or more). Twice the strength makes up for a tenth of the
tokens here. As a rough guide, count the energy the plant adds, which goes as rate times squared strength: 0.0016, as much as strength 0.125 on 10%, which the
lesson's crosscoders found on this pair.

Yet the ratio isn't 1, although the base model has *nothing* of this feature. The latent started with decoders of equal norm in both models, and training
had to shrink the base one. In the lesson, too, two of the three ratios at strength 0.2 stayed near 0.93. The likely reason is that a row only gets a push from
reconstruction when its latent fires, and here it rarely does.

*Mental model:* an exclusive feature gets a ratio *well above the crowd*, not a ratio of 1. A strict cut-off such as 0.97 would have thrown this one away.

*If you chose e:* you carried the toy's 0 and 1 over to a short training run on real activations. *If you chose a:* you expected 1% of tokens to be too few at any
strength.
</details>

<details>
<summary>Reveal - Q4: the cheap rival gets more tokens</summary>

**Key: e (held-out correlation 0.998, 0.995 and 0.985).** The top principal direction is the direction in which the difference $a^B - a^A$ varies most. A feature
that is on for a share $p$ of the tokens adds a variance that grows with $p$ (roughly as $p(1 - p)$, times its squared size), so going from 10% to 40%
of tokens multiplies it by almost 3. In the lesson you saw the score jump from almost nothing to almost perfect between strengths
0.25 and 0.3 on 10% of tokens. This run carries more variance than the first strength past that jump, so it lands on the far side of it.

*Mental model:* the top principal direction goes to whatever varies most. For a planted direction that is nearly orthogonal to everything else that differs,
as a random one is here, this is close to winner takes all: almost absent before the switch, almost all there after it. If the feature overlapped with the
leading difference, the score would climb smoothly instead.

*If you chose a:* you took the lesson's miss as a property of the method on this pair. *If you chose b, c or d:* you expected the
score to grow smoothly with the feature.
</details>

<details>
<summary>Reveal - Q5: rarer, but no stronger</summary>

**Key: a (ratio 0.497, 0.509 and 0.500).** On 10% of tokens a latent tracked this feature at 0.990, with a ratio of 0.951. On 1% of tokens no
latent does: the best one has a held-out correlation of 0.085 at most and a ratio near 0.5. Rate times squared strength is 0.0004, below the 0.001 of
strength 0.1 on 10%, which the lesson's crosscoders missed.

**Where the simple rule breaks.** You might now want to sum it all up as "rate times squared strength decides". We thought so too, and tried one more run: strength 0.1 on
40% of tokens. The product is 0.004, exactly that of strength 0.2 on 10%, which every seed found. The three seeds gave correlations of 0.205, 0.875 and 0.288.
One seed found it and two mostly didn't, so we couldn't make a fair question of it. Firing four times as often doesn't make up for being half as strong.
We didn't test why. One candidate: the sparsity penalty is charged every time a latent fires and grows in proportion to its amplitude, while the error it
saves grows with the square. A small feature is then barely worth writing at any single token, however many tokens carry it.

*Mental model:* a rare chat feature has to be stronger before a crosscoder of this size gives it a latent, and when it doesn't get one, its ratios look exactly like a
shared feature's. Energy is a guide for rare features. Strength on the single token counts for more than that guide says.

*If you chose d:* you carried over "strength 0.2 is found" without asking how often it fires.
</details>

## What this quiz tested

- **Q1** checks what a decoder-norm ratio measures: how loudly each model writes, not whether it has the feature.
- **Q2** separates predicting a behaviour from recovering the feature behind it.
- **Q3** asks whether strength can make up for rarity, and what ratio a truly exclusive feature gets.
- **Q4** asks when the cheap rival works on two models that already differ.
- **Q5** takes a strength the lesson found easily, on ten times fewer tokens.

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


def toy_run(noise_std: float = 0.005, topic_gain_b: float = 1.0, seed: int = 0) -> dict[str, float]:
    """One toy run: the topic latent's ratio, and what the B-only latent predicts and tracks."""
    quiz_pair = make_planted_pair(noise_std=noise_std, topic_gain_b=topic_gain_b)
    train_idx, heldout_idx, labels = quiz_pair.train_idx, quiz_pair.heldout_idx, quiz_pair.labels
    quiz_model = Crosscoder(d_model=12, n_latents=6, seed=seed)
    train_crosscoder(quiz_model, quiz_pair.activations[train_idx], l1_coef=0.05, steps=1500, lr=3e-3)
    with t.no_grad():
        z, _ = quiz_model(quiz_pair.activations)
    quiz_matched, _ = match_planted_features(z[train_idx], quiz_pair.true_latents[train_idx])
    quiz_ratio = decoder_norm_ratio(quiz_model)
    b_latent, b_amplitude = int(quiz_matched[3]), quiz_pair.true_latents[:, 3]
    # what the readout sees of the noise alone: the behaviour difference minus the one the planted features cause
    clean = t.einsum("nf,mfd->nmd", quiz_pair.true_latents, quiz_pair.decoders)
    noise = quiz_pair.deltas - behaviour_difference(clean, quiz_pair.readout)
    auc = lambda score: utils.oriented_auc(score[train_idx], labels[train_idx], score[heldout_idx], labels[heldout_idx])  # noqa: E731
    return {
        "ratio of the topic latent": quiz_ratio[quiz_matched[0]].item(),
        "auc": auc(z[:, b_latent]),
        "latents of A-only and B-only": quiz_matched[2:].tolist(),
        "ratio of the B-only latent": quiz_ratio[b_latent].item(),
        "correlation with B amplitude": t.corrcoef(t.stack([z[heldout_idx, b_latent], b_amplitude[heldout_idx]]))[0, 1].item(),
        "auc of B amplitude": auc(b_amplitude),
        "auc of noise": auc(noise),
    }


def planted_run(strength: float, rate: float, seed: int = 0) -> dict[str, float]:
    """One calibration point on the two identical models, without the trained model."""
    train = lambda a, b: train_real("l1", a, b, seed=seed)  # noqa: E731
    point = calibration_point(x_same_train, x_same_heldout, planted_directions[seed], strength * typical_norm, rate, train, seed)
    gc.collect(), t.cuda.empty_cache()
    return {name: value for name, value in point.items() if name != "model"}


EDGES_Q1 = [0.1, 0.3, 0.45, 0.6]  # decoder-norm ratio of the topic latent
EDGES_Q2 = [0.55, 0.62, 0.92, 0.97]  # held-out AUC
EDGES_Q3 = [0.55, 0.65, 0.75, 0.97]  # decoder-norm ratio
EDGES_Q5 = [0.55, 0.65, 0.75, 0.97]  # decoder-norm ratio
EDGES_Q4 = [0.05, 0.3, 0.6, 0.9]  # held-out correlation

if MAIN:
    q1_run = toy_run(topic_gain_b=3.0)
    q1_seeds = [toy_run(topic_gain_b=3.0, seed=s)["ratio of the topic latent"] for s in range(4)]
    q2_run = toy_run(noise_std=1.0)
    q2_seeds = [toy_run(noise_std=1.0, seed=s)["auc"] for s in range(4)]
    print(f"Q1: ratio of the topic latent {q1_run['ratio of the topic latent']:.3f}; seeds 0 to 3: {[round(v, 3) for v in q1_seeds]}")
    print(f"Q2: B-only latent held-out AUC {q2_run['auc']:.3f}; seeds 0 to 3: {[round(v, 3) for v in q2_seeds]}")
    print("   ", {k: round(v, 3) if isinstance(v, float) else v for k, v in q2_run.items() if k not in ("auc", "ratio of the topic latent")})
    assert letter(q1_run["ratio of the topic latent"], EDGES_Q1) == quiz.questions["Q1"].key, "Q1 key has drifted"
    assert letter(q2_run["auc"], EDGES_Q2) == quiz.questions["Q2"].key, "Q2 key has drifted"
    if RUN_REAL:
        q3_runs = [planted_run(0.4, 0.01, seed) for seed in SEEDS]
        q4_runs = [top_direction_run(x_real_train, x_real_heldout, 0.2, 0.4, seed) for seed in SEEDS]
        q5_runs = [planted_run(0.2, 0.01, seed) for seed in SEEDS]
        frequent_runs = [planted_run(0.1, 0.4, seed) for seed in SEEDS]  # not a question: its three seeds disagree
        for name, runs_ in [
            ("Q3: strength 0.4 on 1% of tokens", q3_runs),
            ("Q5: strength 0.2 on 1% of tokens", q5_runs),
            ("not asked: strength 0.1 on 40% of tokens", frequent_runs),
        ]:
            for seed, run in enumerate(runs_):
                print(f"{name}, seed {seed}: correlation {run['best latent']:.3f}, ratio {run['ratio']:.3f}")
        print("Q4: held-out correlation of the top difference direction, seeds 0 to 2:", [round(v, 3) for v in q4_runs])
        # every seed has to agree with the key, not only the first
        assert {letter(run["ratio"], EDGES_Q3) for run in q3_runs} == {quiz.questions["Q3"].key}, "Q3 key has drifted"
        assert {letter(v, EDGES_Q4) for v in q4_runs} == {quiz.questions["Q4"].key}, "Q4 key has drifted"
        assert {letter(run["ratio"], EDGES_Q5) for run in q5_runs} == {quiz.questions["Q5"].key}, "Q5 key has drifted"
        print("The written key matches these runs.")

        fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
        axes[0, 0].bar([f"seed {s}" for s in range(4)], q1_seeds, color="#2a6f97")
        axes[0, 0].axhline(0.5, color="black", ls=":", lw=1)
        axes[0, 0].set(ylabel="decoder-norm ratio of the topic latent", ylim=(0, 1), title="Q1: model B writes the topic 3x louder")
        aucs = {"B-only latent": q2_run["auc"], "true B amplitude": q2_run["auc of B amplitude"], "noise alone": q2_run["auc of noise"]}
        axes[0, 1].bar(list(aucs), list(aucs.values()), color=["#2a6f97", "#9aa5b1", "#c1666b"])
        axes[0, 1].axhline(0.5, color="black", ls=":", lw=1)
        axes[0, 1].set(ylabel="held-out AUC for the behaviour label", ylim=(0.4, 1), title="Q2: what predicts the label at noise 1.0")
        lesson_top = points[(points["setting"] == "base vs chat") & (points["strength"] == 0.2)]["top direction"]
        axes[0, 2].plot(["10% (lesson)"] * 3, lesson_top, "o", color="#9aa5b1", ms=9, alpha=0.7)
        axes[0, 2].plot(["40% (Q4)"] * 3, q4_runs, "o", color="#c1666b", ms=9, alpha=0.7)
        axes[0, 2].set(xlabel="tokens that carry the feature", ylabel="held-out correlation of the top direction", ylim=(-0.03, 1.05), xlim=(-0.5, 1.5), title="Q4: the cheap rival on the real pair")
        lesson = points[points["setting"] == "two identical models"]
        for ax, column, label in [(axes[1, 0], "best latent", "held-out correlation of the best latent"), (axes[1, 1], "ratio", "decoder-norm ratio of the best latent")]:
            ax.plot(INJECT_RATE * lesson["strength"] ** 2, lesson[column], "o", color="#2a6f97", alpha=0.6, label="lesson, 10% of tokens")
            ax.plot([0.01 * 0.4**2 * 1.12] * 3, [run[column] for run in q3_runs], "s", color="#e0a458", ms=8, alpha=0.7, label="Q3: strength 0.4 on 1%")
            ax.plot([0.01 * 0.2**2] * 3, [run[column] for run in q5_runs], "D", color="#c1666b", ms=8, alpha=0.7, label="Q5: strength 0.2 on 1%")
            ax.plot([0.4 * 0.1**2 * 1.12] * 3, [run[column] for run in frequent_runs], "^", color="black", ms=8, alpha=0.6, label="not asked: strength 0.1 on 40%")
            ax.set(xscale="log", xlabel="rate x strength$^2$", ylabel=label)
            ax.set_xticks([4e-4, 1e-3, 1.6e-3, 4e-3], ["0.0004", "0.001", "0.0016", "0.004"])
            ax.minorticks_off()
        axes[1, 0].set(ylim=(-0.03, 1.05), title="Is the feature tracked at all?")
        axes[1, 0].legend(frameon=False, fontsize=8, loc="center left")
        axes[1, 1].set(ylim=(0.45, 1.03), title="Q3 and Q5 ask for the ratio")
        axes[1, 2].axis("off")
        fig.savefig(assets_dir / "crosscoder_quiz_runs.png", dpi=160, bbox_inches="tight")
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/crosscoder_quiz_runs.png" width=1000>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

Top row. **Q1:** the topic latent's ratio sits near 0.75 for all four seeds, although both models have the topic. **Q2:** at noise 1.0 the B-only latent predicts
the label better than model B's true amplitude does, and the noise on its own does better still. **Q4:** the same rival, the same strength, on 10% and on 40% of the tokens, one dot
per planted direction.

Bottom row. Correlation (left) and ratio (right) of the best latent against rate times squared strength, on a log axis. The lesson's runs on two identical models are the
blue dots; the squares and triangles are moved a little to the right so that they don't cover them. Up to a product of 0.001 nothing is tracked, and around 0.0016 every run is, whether the feature is weak and common or strong and rare. If the product decided, everything
at 0.004 would be tracked as well. The blue dots there (strength 0.2 on 10%) are. The black triangles (strength 0.1 on 40%) scatter, one high and two low.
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
## An across-layer crosscoder

Everything so far compared *two models* at one layer. The same machinery compares *two layers of one model*: feed the
crosscoder layer $\ell$'s activations as "model A" and layer $\ell + k$'s as "model B". A latent with ratio near 0.5
is a feature that persists through those layers; a latent near 0 or 1 appears or disappears.

Try it with the `paired_activations`-style loop, but pass the same model twice and two different layer indices. Before you do,
predict: at which layers would you expect the most latents with ratio near 1? What would an L1 artefact look like here,
and would latent scaling and a self-against-self control still detect it?

## Steering with a chat-leaning latent

If a chat-leaning latent that the base model hardly has really is something chat tuning added, adding its chat decoder direction to the *base*
model's layer-12 residual stream, scaled to the typical norm of the difference between the models, should make the base
model's next-token predictions more chat-like. What would count as "more chat-like"? A random direction of the same norm
is the control you'd need, and the number of tokens affected is the effect size. Try it with a forward hook, and report
what happens, including if nothing does.

## What this lesson doesn't show

- **One small pair.** Qwen2.5-0.5B and its Instruct version differ little at layer 12 (the mean norm of the difference is
  about a fifth of the activations' norm), the crosscoders have 8,192 latents and see 275k distinct tokens, and the unplanted results come from one
  training seed. The widths of the ratio ranges will move with the seed, the width and the data; the *comparison*
  between base-versus-chat, BatchTopK and the control is the point, not any one number.
- **Decoder norms read an owner, not a cause.** A latent whose direction the base model hardly has is a better
  candidate for "chat tuning added this", but nothing here shows the chat model *uses* it. The toy's ablation test has
  no counterpart in Part 4.
- **The start is one choice among several.** We compared two starting points on one pair, at one width, one penalty and one number of
  steps. The strength we used sits right at the threshold, so the gap may close at larger ones. Longer training, fewer latents or a different starting norm may change which
  features are found and what ratio they get.
- **Latent scaling measures overlap, not mechanism.** It says how much of a direction the base model has on the tokens
  where a latent fires, and which part of the crosscoder writes it. It doesn't say why.
- **The planted feature is an easy kind of difference.** It is one random direction, nearly orthogonal to everything the
  base model writes, switched on at a fixed rate. A feature chat tuning adds may lie along directions the base model
  already uses, or fire on tokens that are rare in this data, and the calibration says nothing about those. Three random directions are
  three samples of that easy kind, so take the step as "about here for this pair and such features", not as a constant.
- **The cheap rival is the simplest one.** We tried principal directions of the difference. An SAE trained on the difference, or a linear probe
  that tells the two models apart, are stronger rivals that we didn't run.
- **Same tokens, no generation.** We compare the models on text we fed them, not on text they write, and chat tuning may
  mostly show up in what a model writes.
- **Not the papers' model.** The papers study Gemma 2 2B base and chat with much larger crosscoders and billions of tokens.

## Further reading

- [Sparse Crosscoders for Cross-Layer Features and Model Diffing](https://transformer-circuits.pub/2024/crosscoders/index.html)
  (Lindsey et al., Anthropic, 2024), which introduced crosscoders and the decoder-norm ratio.
- [Robustly identifying concepts introduced during chat fine-tuning using crosscoders](https://arxiv.org/abs/2504.02922)
  (Minder et al., 2025), which introduces latent scaling and the BatchTopK crosscoder used here.
- [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093) (Gao et al., 2024) and
  [BatchTopK sparse autoencoders](https://arxiv.org/abs/2412.06410) (Bussmann et al., 2024).
- [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) and
  [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), the models studied here.
'''
