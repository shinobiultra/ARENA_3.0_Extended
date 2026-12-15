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
A **crosscoder** is a sparse dictionary shared by two models: one set of latents reads both models' activations and
has one decoder for each. Compare the two decoder norms of a latent and you learn whether that feature lives in one
model or both. This is the tool behind "what did chat tuning add?". You build it on a toy pair where the answer is
planted, then try it on Qwen2.5-0.5B and its Instruct version, where nobody knows the answer in advance.

**In this section you will:**

- plant shared and model-specific features in two toy models, and recover their owners with a crosscoder;
- see a top SVD direction beat the crosscoder at reconstruction, and lose at telling you who owns what;
- train L1 and BatchTopK crosscoders on a real base and chat pair, and read each latent's **decoder-norm ratio**;
- check what those ratios mean with a base-against-base control and with **latent scaling**, which asks whether a
  latent that leans toward the chat model is a feature the base model lacks or one it shares.

The first three parts use a toy pair where we know the answer, so you can tell a crosscoder failure from a wrong
reading of its output. The fourth uses [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) and its chat-tuned
version [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), because "what did fine-tuning add?"
is the question model diffing exists to answer.

**Prerequisites:** [6.1] SAE Variants.

**Setup:** Part 4 needs a CUDA GPU with at least 16 GB for about 7 minutes (414 s for the whole notebook on an RTX 5090 Laptop, 9.1 GB peak). Parts 1 to 3 and the quiz's toy questions run on a CPU in a few minutes. The two Qwen models and the two datasets are public and need no token.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A planted pair

Two toy models whose activations we generate from known features: two that both models have, one only model A has, and
one only model B has. The B-only feature drives a behaviour difference. Because we planted everything, we can check
every claim a crosscoder makes.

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

Does the B-only latent predict the behaviour difference, and does removing it remove the difference? A top SVD direction
is the baseline that should make you suspicious of reconstruction scores.

> ##### Learning Objectives
>
> - Remove one latent's contribution from a reconstruction, and compare it with removing a random direction of the same size
> - Compare a crosscoder with an SVD baseline on reconstruction and on ownership

### 4️⃣ A real base and chat pair

Residual-stream activations from Qwen2.5-0.5B and its Instruct version on the same 305k tokens. You train L1 and BatchTopK
crosscoders, ask whether any latent belongs to one model alone, and check the answer against a control and latent scaling.

> ##### Learning Objectives
>
> - Extract paired residual activations from two models on the same tokens
> - Train L1 and BatchTopK crosscoders and compare their decoder-norm histograms
> - Implement latent scaling, and use it with a base-against-base control to judge whether a chat-leaning latent is real

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a run you made.

> ##### Learning Objectives
>
> - Predict how the number of latents, noise, sparsity strength and depth change what a crosscoder reports about ownership and fit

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
import sys
import time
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

Model B's own feature (3) also changes a behaviour score: examples where it is on get a large positive behaviour
difference. That is the thing we'll later try to predict and then remove.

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

`t.einsum("nf,mfd->nmd", true_latents, decoders)` decodes both models at once. Draw the noise with one call of
`t.randn(clean.shape, generator=generator)`, so the two models' noise isn't the same.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The rest of the dataset is bookkeeping, so we provide it: random orthogonal directions, how often each feature fires,
the behaviour labels and a train and held-out split. Read it if you like; the one line that matters is where it calls
`planted_activations`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_planted_pair(
    *, n_examples: int = 1024, d_model: int = 12, seed: int = 6404, noise_std: float = 0.005
) -> utils.PlantedPair:
    """Four planted features (two shared, one A-only, one B-only) decoded into two models."""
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
    labels = t.rand(n_examples, generator=generator) < 0.5
    true_latents[labels, 3] += 1.1 + 0.4 * t.rand(int(labels.sum()), generator=generator)
    true_latents[~labels, 2] += 0.8 + 0.3 * t.rand(int((~labels).sum()), generator=generator)

    activations = planted_activations(true_latents, decoders, noise_std, generator)
    deltas = (
        1.6 * true_latents[:, 3]
        - 0.75 * true_latents[:, 2]
        + 0.12 * true_latents[:, 1]
        + 0.02 * t.randn(n_examples, generator=generator)
    )
    technical = ("debugger", "compiler", "tensor", "kernel", "API", "cache")
    everyday = ("garden", "recipe", "train", "letter", "market", "piano")
    prompts = tuple(
        f"The {(technical if flag else everyday)[i % 6]} example number {i:04d}"
        for i, flag in enumerate(labels.tolist())
    )
    permutation = t.randperm(n_examples, generator=t.Generator().manual_seed(99))
    n_train = int(0.75 * n_examples)
    return utils.PlantedPair(
        activations=activations,
        true_latents=true_latents,
        decoders=decoders,
        owners=("shared", "shared", "model_a", "model_b"),
        labels=labels,
        deltas=deltas,
        prompts=prompts,
        train_idx=permutation[:n_train],
        heldout_idx=permutation[n_train:],
    )


if MAIN:
    pair = make_planted_pair()
    x_train, x_heldout = pair.activations[pair.train_idx], pair.activations[pair.heldout_idx]
    print(
        f"activations {tuple(pair.activations.shape)} = (examples, models, d_model); {len(pair.train_idx)} train, "
        f"{len(pair.heldout_idx)} held out"
    )
    print(
        "share of examples with each planted feature on:",
        (pair.true_latents > 0).float().mean(0).round(decimals=2).tolist(),
    )
    print(
        "cosine of each shared feature's decoder in A and in B:",
        F.cosine_similarity(pair.decoders[0, :2], pair.decoders[1, :2], dim=-1).round(decimals=3).tolist(),
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Summary.** We have two sets of activations, a ground truth about who has which feature, and a behaviour difference
tied to one feature. A shared feature's two decoder directions are almost the same; a model-specific feature has a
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

Initialise each decoder row to a random vector of norm 0.5, and the encoder to twice the decoder transposed. We
generate the random numbers from a `t.Generator` seeded with `seed`, so results are repeatable.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class Crosscoder(nn.Module):
    """A sparse dictionary with one set of latents and one decoder per model."""

    def __init__(self, d_model: int, n_latents: int, *, seed: int = 0):
        super().__init__()
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        generator = t.Generator().manual_seed(seed)
        decoder = t.randn(2, n_latents, d_model, generator=generator)
        decoder = 0.5 * decoder / decoder.norm(dim=-1, keepdim=True)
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

`t.einsum("bmd,mdl->bl", x, self.encoder)` multiplies each model's activation by that model's encoder and adds the two
results, which is the shared pre-activation. `t.einsum("bl,mld->bmd", z, self.decoder)` writes the same $z$ through two
decoders. Don't give each model its own `z`: a crosscoder's whole point is one set of latents.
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

`model.decoder.norm(dim=-1)` has shape `(2, n_latents)`; summing over the first dimension gives each latent's
$\lVert d^A_i\rVert + \lVert d^B_i\rVert$. Multiply by `z`, sum over latents and average over the batch. A plain
`z.sum(-1).mean()` ignores the decoder norms, so the crosscoder could keep a model's decoder huge for free.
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
    seed: int = 0,
    log_every: int = 0,
) -> list[dict[str, float]]:
    """Train `model` on activations x of shape (n, 2, d_model); returns a log of the loss every `log_every` steps."""
    optimizer = t.optim.Adam(model.parameters(), lr=lr)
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
them. What will the six ratios look like: four values near 0, 0.5 and 1, plus two more? What do you expect the two
spare latents to do?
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

`model.decoder.norm(dim=-1)` is the `(2, n_latents)` matrix of decoder norms. Model B's row divided by the column sum
is $\rho$. Use plain norms, not squared norms: squaring would push every ratio toward 0 or 1.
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
<details>
<summary>Help - how should I interpret this?</summary>

The six ratios are 0.40, 0.00, 1.00, 0.43, 0.59 and 0.50. Latent 1 is the A-only feature (ratio 0.00) and latent 2 is
the B-only feature (ratio 1.00): each model-specific feature got a latent whose decoder is silent in the other model.
The four other latents all sit between 0.4 and 0.6. Two of them (3 and 5) track the two shared features; the two spare
ones (0 and 4) come out as shared too, so spare capacity didn't invent any model-specific latents. The shared latents
aren't exactly 0.5 because model B's copy of each shared direction is slightly jittered, so its decoder norm differs a
little from model A's.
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

Centre both `z` and `true_latents` over examples, form the `(n_features, n_latents)` covariance matrix, and divide by
the outer product of the standard deviations. The row-wise `max` of the absolute value gives the best latent and its
correlation.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    with t.no_grad():
        z_heldout, _ = toy_model(x_heldout)
    matched, correlation = match_planted_features(z_heldout, pair.true_latents[pair.heldout_idx])
    feature_names = ["shared topic", "shared syntax", "A only", "B only"]
    toy_table = pd.DataFrame(
        {
            "planted feature": feature_names,
            "true owner": pair.owners,
            "matched latent": matched.tolist(),
            "|correlation|": correlation.round(decimals=3).tolist(),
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
Each planted feature has one latent that tracks it, and the decoder-norm ratio of that latent names the right owner
without ever seeing the planted labels.

The picture below shows all six latents at once: their ratios as bars, coloured by which planted feature they track
(grey if none).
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

1. **It predicts behaviour.** The planted behaviour difference is large exactly when model B's own feature is on. If
   latent $j$ is that feature, its amplitude should separate the high-difference examples from the rest. We measure
   this with the **AUC**: the chance that a random high-difference example has a higher score than a random low one,
   where 0.5 is a coin flip and 1 is perfect.
2. **It is needed for the behaviour.** Delete the latent's contribution from the reconstruction and the behaviour
   difference should shrink. But "shrinks" is cheap: removing *any* direction of the same size shrinks things a bit. So
   we compare with removing a **random direction of the same norm**.

Both claims have a control that should fail: a label-shuffled AUC (the score can't predict randomly assigned labels)
and the random-direction removal.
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

`z_latent[:, None, None] * direction[None]` has shape `(n, 2, d_model)`. Removing the latent's own decoder vectors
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

For the B-only latent we find, we compute three things next to the baselines:

- its held-out **AUC** for the behaviour label, with a label-shuffled control;
- the AUC of the **top SVD direction of the model difference** $a^B - a^A$, the cheapest way to find "where do the
  models differ";
- the held-out **reconstruction error** of the crosscoder and of a rank-4 SVD (the crosscoder has about two active
  latents per example; four directions is generous to SVD).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    labels_heldout = pair.labels[pair.heldout_idx]
    target_latent = int(matched[3])
    target_scores = z_heldout[:, target_latent]
    shuffled = labels_heldout[t.randperm(len(labels_heldout), generator=t.Generator().manual_seed(12))]
    delta_train = x_train[:, 1] - x_train[:, 0]
    _, _, delta_directions = t.linalg.svd(delta_train - delta_train.mean(0), full_matrices=False)
    svd_scores = (x_heldout[:, 1] - x_heldout[:, 0]) @ delta_directions[0]
    with t.no_grad():
        crosscoder_mse = (toy_model(x_heldout)[1] - x_heldout).pow(2).mean().item()
    svd_mse = svd_reconstruction_mse(x_train, x_heldout, rank=4)
    flat_train = x_train.flatten(1)
    _, _, svd_components = t.linalg.svd(flat_train - flat_train.mean(0), full_matrices=False)
    svd_ratios = [(v[12:].norm() / (v[:12].norm() + v[12:].norm())).item() for v in svd_components[:4]]
    baseline_table = pd.DataFrame(
        [
            {
                "method": "crosscoder: B-only latent",
                "held-out MSE": crosscoder_mse,
                "behaviour AUC": utils.signed_auc(target_scores, labels_heldout),
                "reads off an owner": f"yes: ratio {toy_ratio[target_latent]:.2f}",
            },
            {
                "method": "SVD: top direction of the model difference",
                "held-out MSE": svd_mse,
                "behaviour AUC": utils.signed_auc(svd_scores, labels_heldout),
                "reads off an owner": "no: its ratios are " + ", ".join(f"{r:.2f}" for r in svd_ratios),
            },
            {
                "method": "control: crosscoder latent, shuffled labels",
                "held-out MSE": crosscoder_mse,
                "behaviour AUC": utils.signed_auc(target_scores, shuffled),
                "reads off an owner": "-",
            },
            {
                "method": "control: reconstruct with zeros",
                "held-out MSE": x_heldout.pow(2).mean().item(),
                "behaviour AUC": 0.5,
                "reads off an owner": "-",
            },
        ]
    )
    display(baseline_table.style.format({"held-out MSE": "{:.2e}", "behaviour AUC": "{:.3f}"}))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the SVD direction of the model difference needs no sparsity and no training loop. Will it
predict the behaviour label better than, worse than or as well as the crosscoder's B-only latent? And whose
reconstruction will be better?

<details>
<summary>Help - how should I interpret this?</summary>

The SVD direction reconstructs better and predicts the label *better* (AUC 0.988 against 0.968): the crosscoder
doesn't win on either number. A rank-4 SVD has a free direction for every planted feature and no sparsity penalty to
pay. What it can't do is say who owns what. Its four components have decoder-norm-style ratios 0.60, 0.50, 0.50 and
0.40: each mixes both models, because the A-only and B-only features are anti-correlated here (one is on when the
other is off) and SVD rotates them together. The crosscoder gives 0.00 and 1.00 for those two. The label-shuffled
control sits at 0.538, near the coin flip: the latent's AUC of 0.968 is not luck. Zero reconstruction (0.160) is the
floor both beat by three to four orders of magnitude.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Removing the latent

Now the intervention. The behaviour difference is read out from the reconstruction along model B's own feature
direction. We remove, one at a time, the B-only latent's contribution, then a random direction of the same norm, then a
random direction made orthogonal to the latent's own. We report the mean absolute behaviour difference on the
high-difference examples, and the drop from the baseline.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def behaviour_readout(reconstruction: t.Tensor) -> t.Tensor:
    """The planted behaviour difference of a reconstruction: model B along its feature minus model A along its own."""
    return reconstruction[:, 1] @ pair.decoders[1, 3] - reconstruction[:, 0] @ pair.decoders[0, 3]


if MAIN:
    with t.no_grad():
        z_all, reconstruction_all = toy_model(x_heldout)
    own = toy_model.decoder[:, target_latent].detach()  # (2, d_model)
    generator = t.Generator().manual_seed(111)
    random_dir = t.randn(own.shape, generator=generator)
    random_dir = random_dir * own.norm() / random_dir.norm()
    orthogonal = random_dir - (random_dir.flatten() @ own.flatten()) / own.pow(2).sum() * own
    orthogonal = orthogonal * own.norm() / orthogonal.norm()
    positives = labels_heldout
    effects = {"nothing removed": reconstruction_all}
    for name, direction in [
        ("B-only latent", own),
        ("random direction, same norm", random_dir),
        ("orthogonal direction, same norm", orthogonal),
    ]:
        effects[name] = remove_latent(reconstruction_all, z_all[:, target_latent], direction)
    mean_delta = {name: behaviour_readout(rec)[positives].abs().mean().item() for name, rec in effects.items()}
    drop = {name: mean_delta["nothing removed"] - value for name, value in mean_delta.items()}
    display(pd.DataFrame({"mean |behaviour difference|": mean_delta, "drop": drop}).style.format("{:.3f}"))

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    names = list(mean_delta)
    ax.bar(names, [mean_delta[n] for n in names], color=["#9aa5b1", "#2a6f97", "#c1666b", "#c1666b"])
    ax.set(
        ylabel="mean |behaviour difference|, high-difference examples",
        title="Removing the B-only latent removes the difference; controls don't",
    )
    ax.tick_params(axis="x", rotation=15)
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
<details>
<summary>Help - how should I interpret this?</summary>

Removing the B-only latent takes the mean absolute behaviour difference on the high-difference examples from 1.398 to
0.034, a drop of 1.364. Removing a random direction of the same norm *raises* it to 1.506 (a drop of -0.108), and
removing a random direction orthogonal to the latent's own changes it by 0.001. So the effect is specific to this
latent's decoder, not to subtracting something of that size. The random direction's negative drop is a reminder that
"the difference changed" is not the same as "the difference shrank": the control has to be measured, not assumed to be
zero.
</details>

> **Common bug:** low reconstruction error and a large SVD direction don't establish a model-specific mechanism. The
> SVD above reconstructs better and predicts the label as well, yet its components carry no owner. Ask for three
> things together: ownership recovered against a known answer, behaviour predicted on held-out examples, and an
> intervention that beats a same-size random direction.

## Try it yourself

Change one thing at a time and re-run the cell below: the sparsity penalty `l1_coef`, the number of latents, the seed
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
    try_matched, try_corr = match_planted_features(try_z, try_pair.true_latents[try_pair.heldout_idx])
    try_ratio = decoder_norm_ratio(try_model)
    try_auc = utils.signed_auc(try_z[:, int(try_matched[3])], try_pair.labels[try_pair.heldout_idx])
    print("ratios of all latents:", [round(r, 2) for r in try_ratio.tolist()])
    print(
        "ratio of the latent matched to each planted feature:",
        [round(try_ratio[j].item(), 2) for j in try_matched.tolist()],
    )
    print(f"lowest matched |correlation| {try_corr.min():.3f}, B-only latent AUC {try_auc:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Summary.** A crosscoder names an owner for each latent from its decoder norms; held-out prediction and a removal
test against random directions say whether the B-only latent matters for the behaviour. An SVD reconstructs the
activations better and finds the same behavioural axis, but its components don't name an owner. In a toy where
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
> enough that the two models haven't drifted far apart. At the end of Part 4 and in the quiz we'll look at layers 6 and 18 too.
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

`model(ids, output_hidden_states=True).hidden_states[layer]` has shape `(batch, seq, d_model)`. Slice `[:, 1:]`, stack
the two models on a new axis between sequence and `d_model`, then flatten the batch and sequence axes so the order of
tokens is the same for both models.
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
        layer_acts = {layer: paired_activations(base_model, chat_model, token_rows, layer) for layer in (6, 12, 18)}
        prepared = {layer: prepare_pair(acts) for layer, acts in layer_acts.items()}
        del base_model, chat_model, layer_acts
        gc.collect(), t.cuda.empty_cache()
        x_real_train, x_real_heldout, _ = prepared[LAYER]
        print(
            f"layer {LAYER}: {len(x_real_train):,} training and {len(x_real_heldout):,} held-out token positions, "
            f"d_model {x_real_train.shape[-1]}"
        )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## An L1 crosscoder, and what it says about ownership

We train a crosscoder with 8,192 latents, which is about 9 times the 896 dimensions of the residual stream, on the layer-12
activations. We reuse `Crosscoder`, `crosscoder_loss` and `train_crosscoder` from Part 2 unchanged. We report the
held-out **fraction of variance unexplained** (FVU: 0 is perfect, 1 is no better than predicting the mean) and the
average number of latents on per token (L0).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

WIDTH, STEPS, BATCH = 8192, 2000, 4096
L1_COEF = 1.5  # the L1 coefficient every L1 run below starts from


def train_real(
    kind: str, x_train: t.Tensor, x_heldout: t.Tensor, *, l1_coef: float = L1_COEF, k: int = 32, seed: int = 0
):
    """Train a crosscoder of the given kind ("l1" or "batchtopk") and report its held-out quality."""
    t.manual_seed(seed)
    if kind == "l1":
        model = Crosscoder(x_train.shape[-1], WIDTH, seed=seed).to(x_train.device)
    else:
        model = BatchTopKCrosscoder(x_train.shape[-1], WIDTH, k=k, seed=seed).to(x_train.device)
        l1_coef = 0.0
    start = time.time()
    train_crosscoder(model, x_train, l1_coef=l1_coef, steps=STEPS, lr=1e-3, batch_size=BATCH, seed=seed)
    report = crosscoder_report(model, x_heldout)
    report["seconds"] = time.time() - start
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
Now the decoder-norm ratio of every latent that fires on held-out tokens, summarised three ways: the middle 98% of the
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
        l1_ratio = decoder_norm_ratio(l1_model).cpu()
        l1_alive = alive_latents(l1_report, n_heldout_tokens)
        print("L1 crosscoder, base vs chat:", {k: round(v, 3) for k, v in ratio_summary(l1_ratio, l1_alive).items()})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The L1 crosscoder reconstructs held-out activations with a fraction of variance unexplained of 0.268 at an L0 of
120.5, and 8,165 of its 8,192 latents are live. The ratios are nowhere near the toy's 0 and 1: the middle 98% runs
from 0.486 to 0.512, a width of 0.027. Only one live latent lies outside 0.4 to 0.6 and none is above 0.9. So this
crosscoder gives no latent to one model alone. The activations of the two models are close (the difference between
them is about a fifth of an activation's norm), and a shared latent can carry the small difference in its two decoders
instead.
</details>

## BatchTopK instead of L1

The L1 penalty has a side effect that matters for diffing. It charges a latent for its decoder norms, so it can pay to
shrink a decoder on whichever model needs it less. A latent that is only a little more useful for the chat model can end
up with its base decoder shrunk, and then it *looks* more chat-specific than it is. It's the sparsity rule, not the models,
that made it so.

In [6.1] you built **BatchTopK**: instead of a penalty, keep the $k \times$ batch-size largest activations across the
whole batch and zero the rest. There's no L1 and no decoder-norm charge, so nothing rewards shrinking a decoder. We train
a BatchTopK crosscoder with $k$ set to the L1 crosscoder's measured L0, so the two reconstruct comparably, and compare
their ratios.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class BatchTopKCrosscoder(Crosscoder):
    """A crosscoder whose latents are the k largest activations per token on average, as in 6.1 (no L1 needed).

    While training it keeps the k * batch largest of the batch's activations; it also tracks a running threshold so that
    at test time, tokens can be encoded one at a time.
    """

    def __init__(self, d_model: int, n_latents: int, *, k: int, seed: int = 0):
        super().__init__(d_model, n_latents, seed=seed)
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
        k_match = round(l1_report["l0"])
        btk_model, btk_report = train_real("batchtopk", x_real_train, x_real_heldout, k=k_match)
        btk_ratio = decoder_norm_ratio(btk_model).cpu()
        btk_alive = alive_latents(btk_report, n_heldout_tokens)
        print(
            f"BatchTopK crosscoder (k={k_match}): FVU {btk_report['fvu']:.3f}, "
            f"L0 {btk_report['l0']:.1f}, trained in {btk_report['seconds']:.0f} s"
        )
        print("BatchTopK, base vs chat:", {k: round(v, 3) for k, v in ratio_summary(btk_ratio, btk_alive).items()})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A control that should find nothing

Now the control that tells you how wide a ratio histogram gets *by chance*. Train the same L1 crosscoder on the base model
against itself: both "models" are the base model's layer-12 activations on the same tokens. There is no chat tuning to find,
so every bit of spread in the ratios is made by training, not by the models. If the base-versus-chat histogram isn't wider
than this one, you have no evidence of a difference at this level.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_REAL:
        x_same_train, x_same_heldout = (x[:, :1].expand(-1, 2, -1).contiguous() for x in (x_real_train, x_real_heldout))
        control_model, control_report = train_real("l1", x_same_train, x_same_heldout)
        control_ratio = decoder_norm_ratio(control_model).cpu()
        control_alive = alive_latents(control_report, n_heldout_tokens)
        print(f"base against base, L1 crosscoder: FVU {control_report['fvu']:.3f}, L0 {control_report['l0']:.1f}")
        print(
            "L1 control, base vs base:",
            {k: round(v, 3) for k, v in ratio_summary(control_ratio, control_alive).items()},
        )
        del x_same_train, x_same_heldout

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

BatchTopK with k = 121 gives a middle 98% of 0.486 to 0.516, a width of 0.030, and nothing above 0.9, but it
reconstructs worse (FVU 0.534 against 0.268). The control is the important one. The base model against itself gives a
middle 98% of 0.489 to 0.512, a width of 0.023, with no latent outside 0.4 to 0.6. The base-versus-chat histogram is
only a little wider than the histogram of a pair with no difference at all. So at this model size and training budget,
the ratios barely tell the two models apart, and you should not read ownership off them.
</details>

## Latent scaling

The base-versus-chat ratios are wider than the control's, so *something* leans toward the chat model. Is it a feature the
base model lacks, or a shared feature that chat tuning pushed a bit? **Latent scaling** (Minder et al., 2025) asks directly:
if this latent were allowed to write into the base model as loudly as it likes, how much of the base model's activation
would it explain?

Take a chat-leaning latent $i$ with its chat decoder direction $d_i$ and amplitudes $z_{n,i}$ over tokens $n$. For each
model $m$, fit the single scale $\beta$ that best matches $\beta\, z_{n,i}\, d_i$ to something about model $m$'s
activation $a^m_n$, by least squares:

$$\beta^m_i = \frac{\sum_n z_{n,i}\, \langle a^m_n, d_i \rangle}{\sum_n z_{n,i}^2\, \lVert d_i \rVert^2}.$$

We do it twice: once with $a^m_n$ the **activation** itself ($\beta^{\text{rec}}$), and once with $a^m_n$ the
**error** the crosscoder left, $a^m_n - \hat a^m_n$ ($\beta^{\text{err}}$). Then three things can be true of a latent that
looks chat-specific:

- **It's real.** The base model's activations show no sign of the direction: $\beta^{\text{rec}}_{\text{base}} \approx 0$.
- **Complete shrinkage.** The base activations do contain the direction, but the crosscoder shrank the base decoder
  so the direction sits in the base *error*: $\beta^{\text{err}}_{\text{base}}$ is large.
- **Latent decoupling.** The base activations contain the direction, but another latent already covers it, so the base
  error is small while $\beta^{\text{rec}}_{\text{base}}$ is large.

We express both base scales as a fraction of the chat model's own $\beta^{\text{rec}}$, which is about 1 for a latent
the chat model uses fully.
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
amplitudes `z` of shape `(n, k)` and the chat decoder directions `direction` of shape `(k, d_model)`, return a dict
with `"beta_rec"` and `"beta_err"`, each of shape `(2, k)`, with index 0 the base model and index 1 the chat model.
Both `x` and `reconstruction` already have the decoder bias subtracted. Use the chat direction for both models, and
guard against a latent that never fires (a zero denominator).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def latent_scaling(x: t.Tensor, reconstruction: t.Tensor, z: t.Tensor, direction: t.Tensor) -> dict[str, t.Tensor]:
    """Least-squares scale of z_i * direction_i against each model's activation (beta_rec) and error (beta_err)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    denominator = (z.pow(2).sum(dim=0) * direction.pow(2).sum(dim=-1)).clamp_min(1e-12)

    def scale(target: t.Tensor) -> t.Tensor:
        projection = t.einsum("nmd,kd->nmk", target, direction)  # <a_m, d_i> for every token, model and latent
        return t.einsum("nmk,nk->mk", projection, z) / denominator

    return {"beta_rec": scale(x), "beta_err": scale(x - reconstruction)}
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

For each model and latent the numerator is $\sum_n z_{n,i} \langle a_n, d_i\rangle$ and the denominator is
$\sum_n z_{n,i}^2 \lVert d_i \rVert^2$. `t.einsum("nmd,kd->nmk", target, direction)` gives all the inner products at
once. `beta_err` is the same function applied to `x - reconstruction`. A common slip is to divide by
$\sum_n z_{n,i}$, which is only right when every amplitude equals 1.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

N_LEANING = 40  # how many of the most chat-leaning latents we examine


@t.no_grad()
def scale_latents(
    model: Crosscoder, x: t.Tensor, latents: t.Tensor, n_tokens: int = 16384, tau: float = 0.5
) -> dict[str, t.Tensor]:
    """Latent scaling for `latents` on held-out tokens, as ratios to the chat scale, plus an artefact flag."""
    batch = x[:n_tokens].float()
    z, reconstruction = model(batch)
    latents = latents.to(batch.device)
    scaling = latent_scaling(
        batch - model.b_dec, reconstruction - model.b_dec, z[:, latents], model.decoder[1, latents]
    )
    chat_scale = scaling["beta_rec"][1].clamp_min(1e-3)
    rec_ratio = (scaling["beta_rec"][0] / chat_scale).cpu()
    err_ratio = (scaling["beta_err"][0] / chat_scale).cpu()
    return {"rec_ratio": rec_ratio, "err_ratio": err_ratio, "artefact": (rec_ratio > tau) | (err_ratio > tau)}


def most_chat_leaning(ratio: t.Tensor, alive: t.Tensor, n: int = N_LEANING) -> t.Tensor:
    """The `n` live latents with the highest decoder-norm ratio."""
    return t.where(alive, ratio, t.full_like(ratio, -1.0)).topk(n).indices


if MAIN:
    if RUN_REAL:
        leaning = most_chat_leaning(l1_ratio, l1_alive)
        l1_scaling = scale_latents(l1_model, x_real_heldout, leaning)
        n_flagged = int(l1_scaling["artefact"].sum())
        n_shrink = int((l1_scaling["err_ratio"] > 0.5).sum())
        n_decouple = int(((l1_scaling["rec_ratio"] > 0.5) & (l1_scaling["err_ratio"] <= 0.5)).sum())
        print(
            f"the {N_LEANING} most chat-leaning L1 latents (ratios {l1_ratio[leaning].min():.3f} to "
            f"{l1_ratio[leaning].max():.3f}): "
            f"{n_flagged} flagged by latent scaling ({n_shrink} complete shrinkage, {n_decouple} latent decoupling), "
            f"{N_LEANING - n_flagged} survive"
        )
        print(
            f"median base scale as a fraction of the chat scale: activation {l1_scaling['rec_ratio'].median():.2f}, "
            f"error {l1_scaling['err_ratio'].median():.2f}"
        )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Of the 40 most chat-leaning latents, whose ratios run only from 0.516 to 0.549, latent scaling flags 39: 7 by complete
shrinkage and 32 by latent decoupling, and 1 survives. The median base scale is 0.84 of the chat scale for the
activation and 0.07 for the error. So the base model's activations contain these directions about as strongly as the
chat model's, and other latents already cover them. That is what decoupling looks like. The latents that look most
chat-leaning are not chat-specific.
</details>

## The signature figure

All three crosscoders on the same axes, zoomed to the ratios that occur: how many live latents have each decoder-norm
ratio. In the base-versus-chat L1 panel we colour the 40 most chat-leaning latents by whether latent scaling flags them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_REAL:
        bins = t.linspace(0.0, 1.0, 201).numpy()
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True, sharex=True)
        panels = [
            ("L1 crosscoder, base vs chat", l1_ratio, l1_alive),
            ("BatchTopK crosscoder, base vs chat", btk_ratio, btk_alive),
            ("L1 crosscoder, base vs base (control)", control_ratio, control_alive),
        ]
        for ax, (title, ratio, alive) in zip(axes, panels):
            ax.axvspan(0.0, 0.1, color="#f2e6c9", lw=0)
            ax.axvspan(0.9, 1.0, color="#f2e6c9", lw=0)
            ax.hist(ratio[alive].numpy(), bins=bins, color="#9aa5b1")
            ax.set(title=title, xlabel="decoder-norm ratio (0 = base only, 1 = chat only)", yscale="log", xlim=(0, 1))
            ax.axvline(0.5, color="black", ls=":")
        flagged = l1_ratio[leaning][l1_scaling["artefact"]]
        kept = l1_ratio[leaning][~l1_scaling["artefact"]]
        axes[0].hist(flagged.numpy(), bins=bins, color="#c1666b", label="most chat-leaning 40: flagged by latent scaling")
        axes[0].hist(kept.numpy(), bins=bins, color="#2a6f97", label="most chat-leaning 40: survive")
        axes[0].text(0.05, 0.5, "model-specific\nlatents would\nsit here", transform=axes[0].get_xaxis_transform(), ha="center",
                     fontsize=8, color="#8a6d1e")
        axes[0].legend(frameon=False, loc="upper left")
        axes[0].set_ylabel("number of live latents (log scale)")
        fig.suptitle(f"Layer {LAYER} of Qwen2.5-0.5B: no crosscoder gives any latent to one model alone", y=1.02)
        fig.savefig(assets_dir / "crosscoder_decoder_norm_ratios.png", dpi=160, bbox_inches="tight")
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/crosscoder_decoder_norm_ratios.png" width=1000>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

All three histograms are narrow spikes at 0.5, from 0.486 to 0.516 for the middle 98%. The base-versus-chat L1
crosscoder (left) is only slightly wider than the control (right), and BatchTopK (middle) is as wide as the L1 one.
The 40 coloured latents sit in the right tail of the left panel, and all but one are flagged. Nothing is at 0 or 1.
</details>

## Try it yourself

Pick one of the most chat-leaning latents and look at what it fires on: the text around its strongest held-out activations.
Change `which` to move down the list. Is it a chat-formatting token, a refusal phrase, a topic? Does what you see fit its
latent-scaling verdict?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_REAL:
        which = 0  # change this: 0 is the most chat-leaning latent
        latent = int(leaning[which])
        order = t.randperm(len(token_rows), generator=t.Generator().manual_seed(0))
        heldout_rows = token_rows[order][int(0.9 * len(token_rows)) :]
        with t.no_grad():
            z_latent = t.cat(
                [
                    l1_model.encode(x_real_heldout[i : i + 8192].float())[:, latent]
                    for i in range(0, len(x_real_heldout), 8192)
                ]
            ).cpu()
        top = z_latent.topk(8)
        print(
            f"latent {latent}: decoder-norm ratio {l1_ratio[latent]:.3f}, "
            f"flagged by latent scaling: {bool(l1_scaling['artefact'][which])}, "
            f"fires on {100 * (z_latent > 0).float().mean():.2f}% of held-out tokens"
        )
        flat_tokens = heldout_rows[:, 1:].reshape(-1)
        for value, position in zip(top.values.tolist(), top.indices.tolist()):
            print(f"  {value:6.2f}  ...{tokenizer.decode(flat_tokens[max(0, position - 8) : position + 1])!r}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Summary.** On Qwen2.5-0.5B and its Instruct version at layer 12, neither an L1 nor a BatchTopK crosscoder gives any latent to one
model alone: the ratios stay within 0.37 to 0.55, only a little wider than the base-against-base control, and latent
scaling flags 39 of the 40 most chat-leaning latents. The tools work on the toy, where a planted feature is read off
at ratio 1. On a real pair with a small difference, the same tools tell you to be careful, and the control tells you
why.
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
exist only in the chat model" three ways on Qwen2.5-0.5B. We ran five more experiments, each changing one thing, and we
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
- **Hard** means a regime you never saw, or a number or a ranking rather than a direction.

**Scoring.** An interval question gives full points for the right interval and half for a neighbouring one. A ranking
gives a point for each pair of runs you order correctly. The score is for you: it isn't saved or sent anywhere. Expect
to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

Questions 3 to 5 train crosscoders on Qwen2.5-0.5B, so their reveals need the GPU run; on a CPU, answer them anyway and
skip those reveals.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Four latents for four features &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** Your toy crosscoder had six latents for four planted features, and the decoder-norm ratio named
the right owner for each planted feature's latent.

**This question changes.** You give it exactly four latents.

```diff
- toy_model = Crosscoder(d_model=12, n_latents=6, seed=0)
+ toy_model = Crosscoder(d_model=12, n_latents=4, seed=0)
```

The fraction of the four planted features whose matched latent gets the right owner from `ownership(ratio)` is in:

| a | b | c | d | e |
|---|---|---|---|---|
| 0 | 0.25 | 0.5 | 0.75 | 1 |

## Q2. Much more noise &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At `noise_std=0.005`, the B-only latent separated the high-difference examples from the rest with a
held-out AUC of 0.968. A top SVD direction of the model difference did about as well.

**This question changes.** You make the activations two hundred times noisier than you ran.

```diff
- pair = make_planted_pair(noise_std=0.005)
+ pair = make_planted_pair(noise_std=1.0)
```

The B-only latent's held-out AUC (with six latents, `l1_coef=0.05`) is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.6 | 0.6 to 0.7 | 0.7 to 0.85 | 0.85 to 0.95 | 0.95 or more |

## Q3. Twice the sparsity penalty &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Your layer-12 L1 crosscoder's ratios had a middle 98% of width 0.027.

**This question changes.** You double the L1 coefficient.

```diff
- l1_model, l1_report = train_real("l1", x_real_train, x_real_heldout, l1_coef=L1_COEF)
+ l1_model, l1_report = train_real("l1", x_real_train, x_real_heldout, l1_coef=2 * L1_COEF)
```

The width of the middle 98% of the decoder-norm ratios (`"width of middle 98%"` in `ratio_summary`) is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.01 | 0.01 to 0.03 | 0.03 to 0.05 | 0.05 to 0.08 | 0.08 or more |

## Q4. The same measurement at three depths &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** At layer 12 your L1 crosscoder had a held-out FVU of 0.268.

**This question changes.** You repeat the whole pipeline (activations, L1 crosscoder, ratios) at layers 6 and 18.

```diff
- LAYER = 12
+ for LAYER in (6, 12, 18):
```

Rank the three layers by the held-out FVU of their crosscoders, from lowest to highest, with `=` between two layers whose
FVU differs by less than 0.02, for example `"layer 18 < layer 6 = layer 12"`.

## Q5. The control, but harder &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** Your base-against-base control, with an L1 crosscoder, had ratios with a middle 98% of width 0.023.

**This question changes.** You quadruple the L1 coefficient and train the same control.

```diff
- control_model, control_report = train_real("l1", x_same_train, x_same_heldout)
+ control_model, control_report = train_real("l1", x_same_train, x_same_heldout, l1_coef=4 * L1_COEF)
```

The width of the middle 98% of its ratios is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.005 | 0.005 to 0.01 | 0.01 to 0.03 | 0.03 to 0.05 | 0.05 or more |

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
    "Q2": "",  # "a" to "e"
    "Q3": "",  # "a" to "e"
    "Q4": "",  # for example "layer 18 < layer 6 = layer 12"
    "Q5": "",  # "a" to "e"
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

Q4_RUNS = {
    "layer 6": 0.2192,
    "layer 12": 0.2684,
    "layer 18": 0.2602,
}  # held-out FVU at each layer; the key runs check these

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

quiz = Quiz(
    {
        "Q1": Interval("e", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Interval("b", points=3),
        "Q4": Ranking.from_values(Q4_RUNS, eps=0.02),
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
<summary>Reveal - Q1: four latents for four features</summary>

**Key: e (1.00).** With four latents for four features, every planted feature gets its own latent, and the ratios read
off the right owner for all four, so all four are right. The six-latent toy already had spare latents it didn't need.
Fewer latents didn't hurt here because the features are few and clean.
</details>

<details>
<summary>Reveal - Q2: much more noise</summary>

**Key: c (AUC 0.78).** The B-only latent still carries signal at noise 1.0, but a lot is lost: the AUC drops from 0.97
to 0.78. At this noise level the ownership accuracy from the ratios also falls, because the feature directions are
partly hidden in the noise. Reading the ratio is the fragile part, not the idea.
</details>

<details>
<summary>Reveal - Q3: twice the sparsity penalty</summary>

**Key: b (width 0.024).** Doubling the penalty narrows the ratios from a width of 0.027 to 0.024 and the
reconstruction gets worse (FVU 0.379, L0 37.0). A stronger penalty makes the crosscoder sparser and gives each latent
less room to carry a small difference between the two decoders, so the ratios crowd at 0.5 even more. The width stays
far from 0.1 or more because nothing in the data pushes latents to one side.
</details>

<details>
<summary>Reveal - Q4: the same test at three depths</summary>

**Key: layer 6 < layer 18 = layer 12.** The held-out FVU is 0.219 at layer 6, 0.268 at layer 12 and 0.260 at layer 18. Layers 12 and 18 are within the 0.02 tolerance, and layer 6 is clearly easier to reconstruct. The same 8,192 latents and the same penalty fit the earlier layer better.
</details>

<details>
<summary>Reveal - Q5: the control, but harder</summary>

**Key: c (width 0.019).** With four times the penalty, the base-against-base control has a middle 98% only 0.019 wide,
narrower than at the lesson's penalty (0.023), and its reconstruction is much worse (FVU 0.632). So the penalty alone
does not widen the ratios. The spread you see in the base-versus-chat run is mostly training noise plus a small real
difference, and no penalty strength makes exclusive latents out of nothing.
</details>

## What this quiz tested

- **Q1** checks that you can read an owner off a decoder-norm ratio when there's no spare latent.
- **Q2** asks which of the toy's three results survives noise, and which is limited by something else.
- **Q3** asks how the sparsity penalty changes how far the ratios spread.
- **Q4** asks how hard the residual stream is to reconstruct at different depths.
- **Q5** asks how much of the spread in the ratios is made by the penalty alone, with no chat tuning to find.

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


def toy_run(n_latents: int = 6, noise_std: float = 0.005) -> dict[str, float]:
    """One toy run: ownership accuracy from the decoder norms and the B-only latent's held-out AUC."""
    quiz_pair = make_planted_pair(noise_std=noise_std)
    quiz_x = quiz_pair.activations
    quiz_model = Crosscoder(d_model=12, n_latents=n_latents, seed=0)
    train_crosscoder(quiz_model, quiz_x[quiz_pair.train_idx], l1_coef=0.05, steps=1500, lr=3e-3)
    with t.no_grad():
        quiz_z, _ = quiz_model(quiz_x[quiz_pair.heldout_idx])
    quiz_matched, _ = match_planted_features(quiz_z, quiz_pair.true_latents[quiz_pair.heldout_idx])
    quiz_owners = ownership(decoder_norm_ratio(quiz_model))
    accuracy = sum(quiz_owners[j] == o for j, o in zip(quiz_matched.tolist(), quiz_pair.owners)) / 4
    auc = utils.signed_auc(quiz_z[:, int(quiz_matched[3])], quiz_pair.labels[quiz_pair.heldout_idx])
    return {"ownership accuracy": accuracy, "auc": auc}


EDGES_Q1 = [0.125, 0.375, 0.625, 0.875]
EDGES_Q2 = [0.6, 0.7, 0.85, 0.95]
EDGES_Q3 = [0.01, 0.03, 0.05, 0.08]
EDGES_Q5 = [0.005, 0.01, 0.03, 0.05]

if MAIN:
    q1_run = toy_run(n_latents=4)
    q2_run = toy_run(noise_std=1.0)
    print(f"Q1: four latents: ownership accuracy {q1_run['ownership accuracy']:.2f}")
    print(f"Q2: noise 1.0: B-only latent AUC {q2_run['auc']:.3f}")
    assert letter(q1_run["ownership accuracy"], EDGES_Q1) == quiz.questions["Q1"].key, "Q1 key has drifted"
    assert letter(q2_run["auc"], EDGES_Q2) == quiz.questions["Q2"].key, "Q2 key has drifted"
    if RUN_REAL:
        double_model, double_report = train_real("l1", x_real_train, x_real_heldout, l1_coef=2 * L1_COEF)
        q3_summary = ratio_summary(
            decoder_norm_ratio(double_model).cpu(), alive_latents(double_report, n_heldout_tokens)
        )
        q3_width = q3_summary["width of middle 98%"]
        print(
            f"Q3: twice the penalty: FVU {double_report['fvu']:.3f}, L0 {double_report['l0']:.1f}, "
            f"width of middle 98% {q3_width:.4f}"
        )
        assert letter(q3_width, EDGES_Q3) == quiz.questions["Q3"].key, "Q3 key has drifted"
        q4_fvu = {"layer 12": l1_report["fvu"]}
        for layer in (6, 18):
            layer_model, layer_report = train_real("l1", prepared[layer][0], prepared[layer][1])
            q4_fvu[f"layer {layer}"] = layer_report["fvu"]
            del layer_model
        gc.collect(), t.cuda.empty_cache()
        for name, fvu in q4_fvu.items():
            print(f"Q4: {name}: held-out FVU {fvu:.4f}")
        assert Ranking.from_values(q4_fvu, eps=0.02).key_text == quiz.questions["Q4"].key_text, "Q4 key has drifted"
        x_same_train, x_same_heldout = (x[:, :1].expand(-1, 2, -1).contiguous() for x in (x_real_train, x_real_heldout))
        strong_model, strong_report = train_real("l1", x_same_train, x_same_heldout, l1_coef=4 * L1_COEF)
        strong_summary = ratio_summary(
            decoder_norm_ratio(strong_model).cpu(), alive_latents(strong_report, n_heldout_tokens)
        )
        q5_width = strong_summary["width of middle 98%"]
        print(
            f"Q5: base against base at 4x the penalty: FVU {strong_report['fvu']:.3f}, "
            f"width of middle 98% {q5_width:.4f}"
        )
        assert letter(q5_width, EDGES_Q5) == quiz.questions["Q5"].key, "Q5 key has drifted"
        del x_same_train, x_same_heldout
        print("The written key matches these runs.")

        fig, (ax_q3, ax_q4) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        widths_q35 = {
            "layer 12, L1\n(lesson)": ratio_summary(l1_ratio, l1_alive)["width of middle 98%"],
            "Q3: 2x penalty": q3_width,
            "control\n(lesson)": ratio_summary(control_ratio, control_alive)["width of middle 98%"],
            "Q5: control,\n4x penalty": q5_width,
        }
        ax_q3.bar(list(widths_q35), list(widths_q35.values()), color=["#2a6f97", "#2a6f97", "#9aa5b1", "#9aa5b1"])
        ax_q3.set(ylabel="width of the middle 98% of decoder-norm ratios", title="Q3 and Q5: spread of the ratios")
        ax_q4.bar(list(q4_fvu), list(q4_fvu.values()), color="#2a6f97")
        ax_q4.set(ylabel="held-out FVU", title="Q4: reconstruction quality at three depths")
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

Left: the width of the middle 98% of the ratios, for the lesson's L1 crosscoder and the same with twice the penalty,
and for the control and the same with four times the penalty. The widths are all between 0.019 and 0.027, so no run
gives anything near the toy's spread. Right: the held-out FVU at layers 6, 12 and 18, which is what the Q4 ranking
asked about.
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

If a latent that survives latent scaling really is something chat tuning added, adding its chat decoder direction to the *base*
model's layer-12 residual stream, scaled to the typical norm of the difference between the models, should make the base
model's next-token predictions more chat-like. What would count as "more chat-like"? A random direction of the same norm
is the control you'd need, and the number of tokens affected is the effect size. Try it with a forward hook, and report
what happens, including if nothing does.

## What this lesson doesn't show

- **One small pair.** Qwen2.5-0.5B and its Instruct version differ little at layer 12 (the mean norm of the difference is
  about a fifth of the activations' norm), the crosscoders are 8,192 latents trained on 275k tokens, and each result is one
  training seed. The widths of the ratio histograms will move with the seed, the width and the data; the *comparison*
  between base-versus-chat, BatchTopK and the control is the point, not any one number.
- **Decoder norms read an owner, not a cause.** A latent that survives latent scaling is a better
  candidate for "chat tuning added this", but nothing here shows the chat model *uses* it. The toy's ablation test has
  no counterpart in Part 4.
- **Latent scaling's cut-off is a choice.** We flag a latent when the base model's scale is at least half the chat
  model's. Move that number and the flagged fraction moves.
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
