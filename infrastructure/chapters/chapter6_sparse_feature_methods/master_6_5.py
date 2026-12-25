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
Qwen2.5-0.5B-Instruct is Qwen2.5-0.5B after chat tuning. Feed both the same 305k tokens, and at the middle layer their
residual streams differ by about 21% of an activation's norm. What did chat tuning put there: new features the
base model doesn't have, or small nudges to features both models share?

A **crosscoder** is built for that question. It is a sparse dictionary shared by two models: one set of latents reads
both models' activations and has one decoder for each. Compare the two decoder norms of a latent and you learn whether
that feature lives in one model or both. You build it on a toy pair where the answer is planted, then train it on the
two Qwen models, where nobody knows the answer in advance. Then you ask the question every null result needs: if there
*had* been a chat-only feature, would this crosscoder have seen it?

**In this section you will:**

- plant shared and model-specific features in two toy models, recover their owners with a crosscoder, and remove the
  model-B latent to see what happens to a frozen behaviour readout, against same-size random removals;
- compare the crosscoder with two SVD baselines: a rank-4 dictionary of both models, and the top direction of the
  model difference;
- train L1 and BatchTopK crosscoders on the base and chat pair, and read each latent's **decoder-norm ratio** against a
  base-against-base control;
- **calibrate** the crosscoder: plant a model-B-only feature of known strength in the real activations, and plot how
  much ownership and held-out correlation it recovers at each strength, with strength 0 as the control;
- check the most chat-leaning latents, and the planted one, with **latent scaling**, which asks whether a latent that
  leans toward the chat model is a feature the base model lacks or one it shares.

The first three parts use a toy pair where we know the answer, so you can tell a crosscoder failure from a wrong
reading of its output. The fourth uses [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) and its chat-tuned
version [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), because "what did fine-tuning add?"
is the question model diffing exists to answer.

**Prerequisites:** [6.1] SAE Variants.

**Setup:** Part 4 and quiz questions 3 to 5 need a CUDA GPU with at least 16 GB (12.0 GB peak). The whole notebook takes
about 10 minutes on an RTX 5090 Laptop. Parts 1 to 3 and the quiz's toy questions run on a CPU in a few minutes. The two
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
crosscoder could have detected, and test the most chat-leaning latents with latent scaling.

> ##### Learning Objectives
>
> - Extract paired residual activations from two models on the same tokens
> - Train L1 and BatchTopK crosscoders and compare their decoder-norm histograms
> - Plant a known feature in real activations and measure the ownership and held-out correlation a crosscoder recovers at each strength
> - Implement latent scaling, separating a latent's own contribution from other latents' and from the error

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a run you made.

> ##### Learning Objectives
>
> - Predict how the number of latents, noise, depth and the planted feature's strength and rarity change what a crosscoder reports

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

`t.einsum("nf,mfd->nmd", true_latents, decoders)` decodes both models at once. Draw the noise with one call of
`t.randn(clean.shape, generator=generator)`, so the two models' noise isn't the same.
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
    # half the examples get model B's feature strongly, the other half model A's
    b_heavy = t.rand(n_examples, generator=generator) < 0.5
    true_latents[b_heavy, 3] += 1.1 + 0.4 * t.rand(int(b_heavy.sum()), generator=generator)
    true_latents[~b_heavy, 2] += 0.8 + 0.3 * t.rand(int((~b_heavy).sum()), generator=generator)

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

Centre both `z` and `true_latents` over examples, form the `(n_features, n_latents)` covariance matrix, and divide by
the outer product of the standard deviations. The row-wise `max` of the absolute value gives the best latent and its
correlation.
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
<details>
<summary>Help - how should I interpret this?</summary>

Latent 0 really is unused: it never fires, and its ratio of 0.40 describes nothing. Latent 4 is anything but spare. It
tracks the shared topic with a correlation of 0.9994, on the same examples and in the same direction as latent 3 (cosine
0.999), and without it the reconstruction error rises from 0.00017 to 0.0101, about 60 times. The crosscoder has split one feature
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
    svd_ratios = [(v[12:].norm() / (v[:12].norm() + v[12:].norm())).item() for v in svd_components]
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
<details>
<summary>Help - how should I interpret this?</summary>

Both SVD baselines win on their own numbers. The rank-4 SVD reconstructs held-out activations about eight times better
than the crosscoder (MSE 2.08e-05 against 1.69e-04): it has a free direction for every planted feature and no sparsity
penalty to pay. The top direction of the model difference predicts the high-difference label perfectly (AUC 1.000,
against 0.990 for the crosscoder's latent). That's no accident: the label is a linear readout of $a^B - a^A$, and the
difference has only two big directions, $u_3$ and $u_2$, which its SVD finds.

What neither can do is say who owns what. The SVD dictionary's four components have ratios 0.60, 0.50, 0.50 and 0.40:
each mixes both models, because the A-only and B-only features are anti-correlated here (when one is strong the other is
weak) and SVD rotates them together. The difference direction has no owner by construction: "model B gained $u_3$" and
"model A lost $u_3$" give the same difference. The crosscoder gives 0.00 and 1.00 for those two features. The
label-shuffled control sits at 0.457; its sign was fixed on shuffled training labels, so it lands below 0.5 as easily as
above.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Removing the latent

Now the intervention. We apply the same frozen behaviour head as before, $\Delta = w \cdot a^B - w \cdot a^A$, to the
crosscoder's held-out reconstruction, and then to the reconstruction with one thing removed: the B-only latent's
contribution, a random direction of the same norm, and a random direction of the same norm made orthogonal to the
latent's own. For reference we also apply it to the true activations. We report the mean $\Delta$ on the held-out
high-difference examples, and how much of the reconstruction's $\Delta$ each removal takes away.

**Make a prediction first:** $w$ also reads model A's feature (with weight $-0.75$). After you remove the B-only
latent, will the mean $\Delta$ on the high-difference examples be near zero, clearly negative, or still clearly
positive?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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
    effects = {"true activations": x_heldout, "reconstruction": reconstruction_all}
    for name, direction in [
        ("remove B-only latent", own),
        ("remove random direction", random_dir),
        ("remove orthogonal direction", orthogonal),
    ]:
        effects[name] = remove_latent(reconstruction_all, z_all[:, target_latent], direction)
    mean_delta = {name: behaviour_difference(x, pair.readout)[positives].mean().item() for name, x in effects.items()}
    share_removed = {
        name: 1 - mean_delta[name] / mean_delta["reconstruction"] if name.startswith("remove") else float("nan")
        for name in mean_delta
    }
    intervention_table = pd.DataFrame({"mean behaviour difference": mean_delta, "share removed": share_removed})
    print(intervention_table.to_string(float_format=lambda v: f"{v:.3f}", na_rep="-"))

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    names = list(mean_delta)
    ax.bar(names, [mean_delta[n] for n in names], color=["#cfd6dd", "#9aa5b1", "#2a6f97", "#c1666b", "#c1666b"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set(
        ylabel="mean behaviour difference $\\Delta$\non held-out high-difference examples",
        title="One frozen readout: the behaviour difference after each removal",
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

On the true activations the held-out high-difference examples have a mean $\Delta$ of 2.137, and the crosscoder's
reconstruction keeps almost all of it (2.081). Removing the B-only latent takes the reconstruction's $\Delta$ to
-0.108: 105% of it is gone. The extra 5% is model A's feature. The readout $w$ reads it with weight -0.75, and about a
fifth of these examples have it on, so once model B's feature is removed what's left is slightly negative.

Removing a random direction of the same norm *raises* $\Delta$ to 2.273 (-9% removed), and removing a same-norm
direction orthogonal to the latent's own changes it by under 1%. So the effect belongs to this latent's decoder, not to
subtracting something of that size. And because the readout is the one that defined the labels, the removal takes away
the behaviour difference we defined, not a stand-in for it. The random direction's negative share is a reminder that a
control has to be measured, not assumed to be zero.
</details>

> **Common bug:** low reconstruction error and a large SVD direction don't establish a model-specific mechanism. The
> SVD above reconstructs better and predicts the label as well, yet its components carry no owner. Ask for three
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
        raw = layer_acts[LAYER]
        diff_norm = sum((raw[i : i + 8192, 1].float() - raw[i : i + 8192, 0].float()).norm(dim=-1).sum() for i in range(0, len(raw), 8192))
        base_norm = sum(raw[i : i + 8192, 0].float().norm(dim=-1).sum() for i in range(0, len(raw), 8192))
        del base_model, chat_model, layer_acts, raw
        gc.collect(), t.cuda.empty_cache()
        x_real_train, x_real_heldout, _ = prepared[LAYER]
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

One choice the toy let us ignore is where the two decoders *start*. Your `Crosscoder` draws model A's and model B's weights
independently, so at step 0 a latent points one way in A and an unrelated way in B. With 8,192 latents and 2,000 steps
that may still show at the end. The usual choice in model diffing (Minder et al., 2025, Appendix K) is a **paired start**: copy model A's
initial encoder and decoder to model B, so every latent begins as a perfectly shared feature. We use the paired start for the
base and chat pair and keep the **independent start** as a comparison. To see how much either still matters after training, we record
each decoder row's **displacement**: how far it moved from its own start, as a fraction of its starting norm.

We report the held-out **fraction of variance unexplained** (FVU: 0 is perfect, 1 is no better than predicting the mean) and the
average number of latents on per token (L0).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

WIDTH, STEPS, BATCH = 8192, 2000, 4096
L1_COEF = 1.5  # the L1 coefficient every L1 run below starts from


@t.no_grad()
def pair_the_start(model: Crosscoder) -> None:
    """Give model B the same initial encoder and decoder as model A."""
    model.encoder[1] = model.encoder[0]
    model.decoder[1] = model.decoder[0]


def train_real(
    kind: str,
    x_train: t.Tensor,
    x_heldout: t.Tensor,
    *,
    start: str = "paired",
    l1_coef: float = L1_COEF,
    k: int = 32,
    seed: int = 0,
):
    """Train a crosscoder of the given kind ("l1" or "batchtopk") from a "paired" or "independent" start, and report on it."""
    t.manual_seed(seed)
    if kind == "l1":
        model = Crosscoder(x_train.shape[-1], WIDTH, seed=seed).to(x_train.device)
    else:
        model = BatchTopKCrosscoder(x_train.shape[-1], WIDTH, k=k, seed=seed).to(x_train.device)
        l1_coef = 0.0
    if start == "paired":
        pair_the_start(model)
    initial_decoder = model.decoder.detach().clone()
    began = time.time()
    train_crosscoder(model, x_train, l1_coef=l1_coef, steps=STEPS, lr=1e-3, batch_size=BATCH, seed=seed)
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
crosscoder gives no latent to one model alone. Be careful with the reverse: every decoder row started at norm 0.5, so
every ratio started at exactly 0.5. A latent that training hardly moved still sits there, and its ratio says nothing
about whether the two models share a feature. The activations of the two models are close (the difference between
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
a BatchTopK crosscoder with $k$ set to the L1 crosscoder's measured L0, so the two are equally sparse, and compare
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
        runs = {("base vs chat", "paired"): (l1_model, l1_report)}
        runs["base vs base", "paired"] = train_real("l1", x_same_train, x_same_heldout)
        runs["base vs chat", "independent"] = train_real("l1", x_real_train, x_real_heldout, start="independent")
        runs["base vs base", "independent"] = train_real("l1", x_same_train, x_same_heldout, start="independent")
        start_table = {}
        for name, (model, report) in runs.items():
            alive = alive_latents(report, n_heldout_tokens)
            summary = ratio_summary(decoder_norm_ratio(model).cpu(), alive)
            cosine = F.cosine_similarity(model.decoder[0], model.decoder[1], dim=-1).detach().cpu()[alive]
            moved = report["displacement"].cpu()[:, alive]
            start_table[name] = {
                "FVU": report["fvu"],
                "L0": report["l0"],
                "middle 98% width": summary["width of middle 98%"],
                "largest ratio": summary["max"],
                "median cosine of A and B decoders": cosine.median().item(),
                "median displacement": moved.median().item(),
                "share moved less than half their norm": (moved < 0.5).float().mean().item(),
            }
        start_table = pd.DataFrame(start_table)
        print(start_table.to_string(float_format=lambda v: f"{v:.3f}"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

BatchTopK with k = 121 gives a middle 98% of 0.486 to 0.516, a width of 0.030, and nothing above 0.9, but it
reconstructs worse (FVU 0.534 against 0.268). The base model against itself gives a middle 98% of 0.489 to 0.512, a
width of 0.023, and its largest ratio is 0.523, against 0.549 for base versus chat. So the base-versus-chat spread is
only a little wider than that of a pair with no difference at all.

That leaves two readings open. Either chat tuning added no feature a crosscoder could give its own latent, or it added
some that this crosscoder, at this size and on this much data, couldn't see. The control can't tell them apart: it only
says what "nothing" looks like.
</details>

## How big a difference could this crosscoder see?

The control tells you how wide the ratios get when the two models are identical. It can't tell you the other half: if
chat tuning *had* added a feature, would this crosscoder, with this width, this penalty and this many tokens, have given
it a latent near 1? In the toy it did, but the toy had 12 dimensions and nothing else going on. Here the crosscoder
also has to reconstruct 896 dimensions of real, busy activations, and a model-specific feature has to compete with all
of that for latents.

So we do what Part 1 did and plant the answer, this time in real activations. Take the base-against-base pair, where
nothing differs, and add a known feature to the "model B" copy only: one fixed random direction, switched on at 10%
of token positions, with an amplitude between 0.5 and 1.5 times a chosen **strength** times the typical norm of an
activation. Then train the same L1 crosscoder, pick the latent that best tracks the planted amplitude **on training
tokens**, and measure two things for it: its decoder-norm ratio, and its correlation with the planted amplitude **on
held-out tokens**. At strength 0 nothing is added: the latent "found" is whichever happens to correlate best with a
random on/off pattern, which is the control.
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

1. draw `on = t.rand(n, generator=generator) < rate`, then `amplitude = on * (0.5 + t.rand(n, generator=generator))`
   (in that order, so the same seed gives the same pattern);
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
    on = t.rand(n, generator=generator) < rate
    amplitude = on.float() * (0.5 + t.rand(n, generator=generator))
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

`F.normalize(direction.float(), dim=0)` gives the unit direction. Clone `x`, then overwrite only `injected[:, 1]`;
do the addition in float and cast back with `.to(x.dtype)`, because the real activations are stored in bfloat16.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The sweep below plants the feature at strengths 0, 0.05, 0.1, 0.15, 0.2 and 0.5, trains one crosscoder for each (strength 0
reuses the control you just trained, since nothing is added), and reads off the latent that tracks it. The training tokens get
one on/off pattern and the held-out tokens another, so the held-out correlation is a fair test of the choice. It takes
about 4 minutes.

**Make a prediction first:** sketch the decoder-norm ratio of the chosen latent against the strength, from 0 to 0.5.
Does it climb steadily from 0.5 toward 1 as the planted feature gets bigger, or does it do something else? At strength
0.2 the feature has a fifth of a typical activation's norm and is on at one token in ten: will it get a latent with a
ratio above 0.9? And what will the held-out correlation be at strength 0, where nothing was planted?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

STRENGTHS, INJECT_RATE = (0.0, 0.1, 0.15, 0.2, 0.5), 0.1
N_MATCH = 32768  # training tokens used to pick the latent


@t.no_grad()
def encode_tokens(model: Crosscoder, x: t.Tensor, batch_size: int = 8192) -> t.Tensor:
    """Latent amplitudes of every token in x, shape (n, n_latents), in eval mode."""
    model.eval()
    z = t.cat([model.encode(x[i : i + batch_size].float()) for i in range(0, len(x), batch_size)])
    model.train()
    return z


def calibrate(model: Crosscoder, x_train: t.Tensor, amp_train: t.Tensor, x_heldout: t.Tensor, amp_heldout: t.Tensor):
    """Pick the latent that tracks the planted amplitude on training tokens; score it on held-out tokens."""
    latent, train_corr = match_planted_features(encode_tokens(model, x_train[:N_MATCH]), amp_train[:N_MATCH, None])
    latent = latent[:1]
    z_heldout = encode_tokens(model, x_heldout)[:, latent]
    return {
        "latent": int(latent),
        "ratio": decoder_norm_ratio(model)[latent].item(),
        "train correlation": train_corr.item(),
        "held-out correlation": paired_correlation(z_heldout, amp_heldout[:, None].to(z_heldout.device), t.tensor([0])).item(),
    }


def injection_sweep(start: str) -> tuple["pd.DataFrame", dict]:
    """Plant the feature at every strength, train one L1 crosscoder each from `start`, and calibrate it."""
    rows, kept = [], {}
    for strength in STRENGTHS:
        size = strength * typical_norm
        inj_train, amp_train = inject_b_only_feature(
            x_same_train, planted_direction, size, INJECT_RATE, t.Generator().manual_seed(1)
        )
        inj_heldout, amp_heldout = inject_b_only_feature(
            x_same_heldout, planted_direction, size, INJECT_RATE, t.Generator().manual_seed(2)
        )
        if strength == 0:
            model, report = runs["base vs base", start]  # nothing is planted: the control crosscoder
        else:
            model, report = train_real("l1", inj_train, inj_heldout, start=start)
        row = {"strength": strength, "FVU": report["fvu"]}
        row |= calibrate(model, inj_train, amp_train.to(device), inj_heldout, amp_heldout.to(device))
        live = alive_latents(report, n_heldout_tokens)
        row["largest live ratio"] = decoder_norm_ratio(model).cpu()[live].max().item()  # needs no planted answer
        rows.append(row)
        kept[strength] = (model, inj_heldout)
        del inj_train
    return pd.DataFrame(rows).set_index("strength"), kept


if MAIN:
    if RUN_REAL:
        typical_norm = x_real_train[:, 0].float().norm(dim=-1).mean().item()
        planted_direction = t.randn(x_real_train.shape[-1], generator=t.Generator().manual_seed(65))
        sweeps, injected = {}, {}
        sweeps["independent"], injected["independent"] = injection_sweep("independent")
        print(f"typical activation norm {typical_norm:.1f}; feature on at {INJECT_RATE:.0%} of tokens; independent start")
        print(sweeps["independent"].to_string(float_format=lambda v: f"{v:.3f}"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature figure

Now put the calibration next to the real question. The left panel shows the decoder-norm ratio of the latent that tracks
the planted feature at each strength. The hollow squares are the largest ratio of *any* live latent in the same
crosscoder: you can read that number off without knowing what was planted, so it's the one to compare with the dashed
line, the largest ratio of any live latent in the base-versus-chat crosscoder. The right panel shows how well the
tracking latent follows the planted amplitude on held-out tokens, with the training correlation it was chosen by as
hollow markers.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_REAL:
        chat_max = l1_ratio[l1_alive].max().item()
        colours = {"independent": "#9aa5b1", "paired": "#2a6f97"}
        fig, (ax_corr, ax_ratio) = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
        for start, sweep in sweeps.items():
            style = {"color": colours[start], "lw": 2, "label": f"{start} start"}
            ax_corr.plot(sweep.index, sweep["held-out correlation"], "o-", **style)
            ax_ratio.plot(sweep.index, sweep["ratio"], "o-", **style)
        ax_ratio.axhline(chat_max, color="#c1666b", ls="--", label=f"largest ratio, base vs chat ({chat_max:.2f})")
        ax_ratio.axhline(0.5, color="black", ls=":", lw=1, label="equal norms in both models")
        ax_corr.set(ylabel="held-out |correlation| with the planted amplitude", ylim=(-0.03, 1.05), title="Is the feature found?")
        ax_ratio.set(ylabel="decoder-norm ratio of the same latent", ylim=(0.4, 1.02), title="Does it look like model B's alone?")
        for ax in (ax_corr, ax_ratio):
            ax.set_xlabel("planted strength (fraction of a typical activation's norm)")
            ax.legend(frameon=False, loc="lower right" if ax is ax_corr else "center right", fontsize=9)
        fig.suptitle(f"A B-only feature planted at {INJECT_RATE:.0%} of tokens in Qwen2.5-0.5B layer {LAYER}")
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
<details>
<summary>Help - how should I read this figure?</summary>

The ratio doesn't climb, it jumps. At strengths 0, 0.05 and 0.1 the latent that best tracks the planted amplitude has a
ratio of 0.50 to 0.51, inside the control's range, and a held-out correlation of 0.00, 0.01 and 0.09: the crosscoder
gave the planted feature no latent of its own. At 0.15 one latent takes it, with a ratio of 0.99 and a held-out
correlation of 0.99, and it stays that way up to 0.5. Between 0.1 and 0.15 the crosscoder goes from blind to nearly
perfect. The correlation is the direct evidence that the feature was found. The ratio near 1 says who owns it, and it depends more on
how the crosscoder was set up: try starting both decoders from the same direction and see which of the two panels changes.

A miss gives you no warning. At strength 0.1 the largest ratio of any live latent is 0.519, no higher than the 0.523 you
get with nothing planted. Without the planted answer in hand you'd call the two models identical.

At strength 0 the training correlation (0.02) is above the held-out one (0.00). That is what choosing the best of 8,192
latents on the same tokens does, and why the choice is scored on other tokens.

Now read the base-versus-chat result against this. Its largest ratio is 0.549: a little above the misses, and nowhere
near the 0.98 or more that a found feature gets. So the ratios show no sign of a chat-only feature like the planted one (a
single direction, on at one token in ten) at 0.15 of an activation's norm or stronger. They can't rule out one at 0.1
or weaker, because this crosscoder misses those. "Chat tuning added no features" is more than this experiment can say;
"we see none, and here is what this crosscoder can see" is what it supports.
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

It's tempting to go further and turn the three parts into diagnoses. Minder et al. use a related pair of measurements to
flag two ways L1 training can make a shared feature look chat-only: other latents write it in the base model ("latent
decoupling"), or the base decoder was shrunk and the feature is left in the error ("complete shrinkage"). But a large
*others* share doesn't prove decoupling. Dictionary directions overlap, so other latents that fire on the same tokens
write along $d_i$ in any crosscoder, including one trained on two identical models. Before you read the shares as a
mechanism you need to know what they look like where there's nothing to diagnose. The base-against-base crosscoder tells you.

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

Project every target on the chat directions at once: `t.einsum("nmd,kd->nmk", y, decoders[1])`. The own contribution's
projection is $z_{n,i} \langle d^m_i, d_i \rangle$, which you get from `t.einsum("mkd,kd->mk", decoders, decoders[1])`.
Subtract it from the reconstruction's projection for `beta_others`. The numerator is $\sum_n z_{n,i}$ times the
projection and the denominator $\sum_n z_{n,i}^2 \lVert d_i \rVert^2$; dividing by $\sum_n z_{n,i}$ instead is only right
when every amplitude equals 1.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

N_LEANING = 40  # how many of the most chat-leaning latents we examine
MIN_FIRES = 50  # below this many firings on the tokens being scored, a latent gets no numbers at all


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
            shares = direction_shares(model, x_real_heldout if name[0] == "base vs chat" else x_same_heldout, leaning)
            scored = ~shares["total"].isnan()
            share_table[name] = {f"median {part}": shares[part][scored].median().item() for part in ("total", "own", "others", "error")}
            share_table[name] |= {
                "scored latents": int(scored.sum()),
                "others larger than own": int((shares["others"] > shares["own"])[scored].sum()),
                "total below 0.5": int((shares["total"] < 0.5)[scored].sum()),
            }
            if name == ("base vs chat", "paired"):
                chat_shares, chat_leaning = shares, leaning
        print(f"the {N_LEANING} most chat-leaning latents of each crosscoder:")
        print(pd.DataFrame(share_table).to_string(float_format=lambda v: f"{v:.2f}"))
        CHECK_STRENGTH = 0.2  # a planted feature both starts found: a known chat-only answer
        for start in ("paired", "independent"):
            model, heldout = injected[start][CHECK_STRENGTH]
            row = sweeps[start].loc[CHECK_STRENGTH]
            planted = direction_shares(model, heldout, t.tensor([int(row["latent"])]))
            print(
                f"planted feature at strength {CHECK_STRENGTH}, {start} start (ratio {row['ratio']:.3f}):",
                {name: round(value.item(), 2) for name, value in planted.items()},
            )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Start with the planted latent, where you know the answer. The base model shows 0.18 of its direction, under the 0.5
cut-off, so the verdict is chat-specific, which is right.

The 40 most chat-leaning latents of the real pair have ratios of only 0.516 to 0.549, and most of them are not chat-only:
in the median latent the base model shows 0.84 of the chat model's scale along the direction. But little of that comes
from the latent's own base decoder (0.16). Other latents write most of it (0.53), so 27 of the 40 come out as
decoupling, 4 as shared and 3 as shrinkage.

The own part is small because it is measured against everything the chat model has along that direction, and in the chat
model other latents write there too. These 40 latents do have related decoders: the median cosine between base and chat is
0.69. Over all live latents it is only 0.06, close to the 0 of two independent random vectors, which is how the
decoders started. Most latents are used so little that training never aligned their two decoders. Their ratios near
0.5 come from the initialisation, not from a feature the two models share. A norm ratio compares lengths, so it can't tell you this;
the cosine can.

Six latents come out as chat-specific: the base model shows less than half of their direction. They are candidates to look at, not
features proven to be new. Their ratios are near 0.5, so the base model has a decoder of similar size for the same latent,
and the 0.5 cut-off is our choice.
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
        order = t.randperm(len(token_rows), generator=t.Generator().manual_seed(0))
        heldout_rows = token_rows[order][int(0.9 * len(token_rows)) :]
        z_latent = encode_tokens(l1_model, x_real_heldout)[:, latent].cpu()
        top = z_latent.topk(8)
        print(
            f"latent {latent}: decoder-norm ratio {l1_ratio[latent]:.3f}, base model has {chat_shares['total'][which]:.2f} of its "
            f"direction, fires on {100 * (z_latent > 0).float().mean():.2f}% of held-out tokens"
        )
        flat_tokens = heldout_rows[:, 1:].reshape(-1)
        for value, position in zip(top.values.tolist(), top.indices.tolist()):
            print(f"  {value:6.2f}  ...{tokenizer.decode(flat_tokens[max(0, position - 8) : position + 1])!r}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Summary.** The base-versus-chat ratios stay between 0.37 and 0.55, and no latent belongs to one model. Most of
those ratios sit at 0.5 because they started there, so on their own they are weak evidence that the models share features. The planted feature tells you how much that is worth: on at 10% of tokens,
it is missed at 0.1 of an activation's norm and found, with a ratio of 0.99, at 0.15. So the crosscoder shows no sign of
a chat-only feature it could have seen, and is silent about weaker ones. Latent scaling says most of the chat-leaning
latents point along directions the base model also has, mostly written there by other latents.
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
- **Hard** means a regime you never saw, or a number or a ranking rather than a direction.

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A ranking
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

The fraction of the four planted features whose latent (chosen on the training examples) gets the right owner from
`ownership(ratio)` is in:

| a | b | c | d | e |
|---|---|---|---|---|
| 0 | 0.25 | 0.5 | 0.75 | 1 |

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
| below 0.6 | 0.6 to 0.75 | 0.75 to 0.9 | 0.9 to 0.97 | 0.97 or more |

## Q3. A weak feature that fires often &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** You planted a model-B-only feature in the base-against-base activations at strengths 0, 0.05, 0.1,
0.15, 0.2 and 0.5, always on 10% of tokens. At strength 0.1 the latent that tracked it best had a decoder-norm ratio of
0.51 and a held-out correlation of 0.09.

**This question changes.** You plant it at strength 0.1 on 40% of tokens instead of 10%.

```diff
- STRENGTHS, INJECT_RATE = (0.0, 0.1, 0.15, 0.2, 0.5), 0.1
+ STRENGTHS, INJECT_RATE = (0.1,), 0.4
```

The **held-out correlation** of the latent that tracks the planted feature (chosen on training tokens) is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.2 | 0.2 to 0.6 | 0.6 to 0.97 | 0.97 or more |

## Q4. The same crosscoder at three depths &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** At layer 12 your base-versus-chat L1 crosscoder had a held-out FVU of 0.268.

**This question changes.** You repeat the whole pipeline (activations, L1 crosscoder, held-out FVU) at layers 6 and 18.

```diff
- LAYER = 12
+ for LAYER in (6, 12, 18):
```

Rank the three layers, written `L6`, `L12` and `L18`, by the held-out FVU of their crosscoders, from lowest to highest,
with `=` between two layers whose FVU differs by 0.02 or less, for example `"L18 < L6 = L12"`.

## Q5. Rarer and weaker &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** At strength 0.2 on 10% of tokens, the planted feature got a latent with a decoder-norm ratio of
0.985 and a held-out correlation of 0.995.

**This question changes.** You plant it at strength 0.2 on 1% of tokens.

```diff
- STRENGTHS, INJECT_RATE = (0.0, 0.1, 0.15, 0.2, 0.5), 0.1
+ STRENGTHS, INJECT_RATE = (0.2,), 0.01
```

The decoder-norm ratio of the latent that tracks the planted feature (chosen on training tokens) is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.55 | 0.55 to 0.7 | 0.7 to 0.85 | 0.85 to 0.98 | 0.98 or more |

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
    "Q4": "",  # for example "L18 < L6 = L12"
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
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("e", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Interval("d", points=3),
        "Q4": Ranking("L6 < L18 = L12"),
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
<summary>Reveal - Q1: four latents for four features</summary>

**Key: e (1.00).** With four latents for four features, every planted feature gets its own latent, and the ratios read
off the right owner for all four. The features are few, clean and nearly orthogonal.

That isn't a guarantee. The key runs repeat this with ten initialisation seeds: nine reach 1.00 and seed 3 stops at
0.50. In that run two of the four latents never fire, and one latent serves both exclusive features: it tracks model B's
feature with a correlation of 0.97, yet its ratio is 0.62, "shared". Six latents gave the crosscoder room to waste one on nothing and another on a duplicate, as you saw in Part 2.

*If you chose c or d:* you expected a model-specific feature to be merged into a shared latent when latents are scarce.
That does happen, for some seeds here and with fewer latents than features (try `n_latents=3`).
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
<summary>Reveal - Q3: a weak feature that fires often</summary>

**Key: d (held-out correlation 0.914).** At strength 0.1 on 10% of tokens the crosscoder gave the planted
feature no latent, and the best correlation was 0.09. On 40% of tokens, at the same strength, one latent takes
it, with a ratio of 0.959. The feature's size didn't change. What changed is how much of the activations' energy
it carries, which goes as the rate times the squared strength: 0.004 here, the same as strength 0.2 on 10% of tokens,
which the sweep found.

But this is a worse detector than the sweep's, which reached 0.99. On any single token a feature a tenth of the
activation's size is still hard to tell from everything else, however often it fires.

This run sits close to the step, so another planted direction or training seed moves both numbers. The interval is wide for
that reason.

*Mental model:* how often a feature fires and how big it is together decide whether it earns a latent. A small feature's
latent stays noisier than a big one's.

*If you chose b:* you read the sweep as a threshold on strength alone. *If you chose e:* you had the trade-off right and
assumed that found means found cleanly.
</details>

<details>
<summary>Reveal - Q4: the same crosscoder at three depths</summary>

**Key: L6 < L18 = L12.** The held-out FVU is 0.219 at layer 6, 0.268 at layer 12 and 0.260 at layer 18.
Layers 12 and 18 are within the 0.02 tolerance, and layer 6 is clearly easier to reconstruct. The same 8,192 latents and
the same penalty fit the earlier layer better.

*If you ranked L18 highest:* "deeper is always harder" gets two of the three pairs; the last layers are not harder to
reconstruct than the middle here.
</details>

<details>
<summary>Reveal - Q5: rarer and weaker</summary>

**Key: a (ratio 0.508).** Strength 0.2 on 10% of tokens got a latent with a ratio of 0.985. On 1% of
tokens the same feature gets none: the best-tracking latent has a ratio of 0.508, inside the control's range,
and a held-out correlation of 0.08. Rate times squared strength is 0.0004, below the 0.001 of strength 0.1 on
10%, which the sweep missed. The figure below puts every planted run on that one axis.

*Mental model:* the same as Q3, run the other way. A rare chat feature has to be correspondingly stronger before a
crosscoder of this size will give it a latent, and when it doesn't, its decoder-norm ratios look exactly like a shared
feature's.

*If you chose e:* you carried over "strength 0.2 is found" without asking how often it fires.
</details>

## What this quiz tested

- **Q1** checks that you can read an owner off a decoder-norm ratio when there's no spare latent.
- **Q2** separates predicting a behaviour from recovering the feature behind it.
- **Q3** asks whether a feature too weak to be found can be found when it fires four times as often.
- **Q4** asks how hard the residual stream is to reconstruct at different depths.
- **Q5** asks the same in reverse: a strength the lesson found easily, on ten times fewer tokens.

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


def toy_run(n_latents: int = 6, noise_std: float = 0.005, seed: int = 0) -> dict[str, float]:
    """One toy run: ownership accuracy from the decoder norms, and what the B-only latent predicts and tracks."""
    quiz_pair = make_planted_pair(noise_std=noise_std)
    train_idx, heldout_idx, labels = quiz_pair.train_idx, quiz_pair.heldout_idx, quiz_pair.labels
    quiz_model = Crosscoder(d_model=12, n_latents=n_latents, seed=seed)
    train_crosscoder(quiz_model, quiz_pair.activations[train_idx], l1_coef=0.05, steps=1500, lr=3e-3)
    with t.no_grad():
        z, _ = quiz_model(quiz_pair.activations)
    quiz_matched, _ = match_planted_features(z[train_idx], quiz_pair.true_latents[train_idx])
    quiz_owners = ownership(decoder_norm_ratio(quiz_model))
    b_latent, b_amplitude = int(quiz_matched[3]), quiz_pair.true_latents[:, 3]
    # what the readout sees of the noise alone: the behaviour difference minus the one the planted features cause
    clean = t.einsum("nf,mfd->nmd", quiz_pair.true_latents, quiz_pair.decoders)
    noise = quiz_pair.deltas - behaviour_difference(clean, quiz_pair.readout)
    auc = lambda score: utils.oriented_auc(score[train_idx], labels[train_idx], score[heldout_idx], labels[heldout_idx])  # noqa: E731
    return {
        "latents that never fire": int((z == 0).all(0).sum()),
        "ownership accuracy": sum(quiz_owners[j] == o for j, o in zip(quiz_matched.tolist(), quiz_pair.owners)) / 4,
        "auc": auc(z[:, b_latent]),
        "latents of A-only and B-only": quiz_matched[2:].tolist(),
        "ratio of the B-only latent": decoder_norm_ratio(quiz_model)[b_latent].item(),
        "correlation with B amplitude": t.corrcoef(t.stack([z[heldout_idx, b_latent], b_amplitude[heldout_idx]]))[0, 1].item(),
        "auc of B amplitude": auc(b_amplitude),
        "auc of noise": auc(noise),
    }


def planted_run(strength: float, rate: float) -> dict[str, float]:
    """Plant the B-only feature in the base-against-base pair, train an L1 crosscoder, and calibrate it."""
    size = strength * typical_norm
    inj_train, amp_train = inject_b_only_feature(x_same_train, planted_direction, size, rate, t.Generator().manual_seed(1))
    inj_heldout, amp_heldout = inject_b_only_feature(x_same_heldout, planted_direction, size, rate, t.Generator().manual_seed(2))
    model, report = train_real("l1", inj_train, inj_heldout)
    row = calibrate(model, inj_train, amp_train.to(device), inj_heldout, amp_heldout.to(device))
    del model, inj_train, inj_heldout
    gc.collect(), t.cuda.empty_cache()
    return row | {"FVU": report["fvu"]}


EDGES_Q1 = [0.125, 0.375, 0.625, 0.875]
EDGES_Q2 = [0.6, 0.75, 0.9, 0.97]
EDGES_Q3 = [0.05, 0.2, 0.6, 0.97]  # held-out correlation
EDGES_Q5 = [0.55, 0.7, 0.85, 0.98]  # decoder-norm ratio
Q4_EPS = 0.02

if MAIN:
    q1_run = toy_run(n_latents=4)
    q2_run = toy_run(noise_std=1.0)
    print(f"Q1: four latents: ownership accuracy {q1_run['ownership accuracy']:.2f}")
    print("    the same for seeds 0 to 9:", [toy_run(n_latents=4, seed=s)["ownership accuracy"] for s in range(10)])
    seed_3 = toy_run(n_latents=4, seed=3)
    print("    seed 3:", {k: round(v, 3) if isinstance(v, float) else v for k, v in seed_3.items()})
    print(f"Q2: noise 1.0: B-only latent held-out AUC {q2_run['auc']:.3f}, ownership accuracy {q2_run['ownership accuracy']:.2f}")
    print("   ", {k: round(v, 3) if isinstance(v, float) else v for k, v in q2_run.items() if k not in ("auc", "ownership accuracy")})
    assert letter(q1_run["ownership accuracy"], EDGES_Q1) == quiz.questions["Q1"].key, "Q1 key has drifted"
    assert letter(q2_run["auc"], EDGES_Q2) == quiz.questions["Q2"].key, "Q2 key has drifted"
    if RUN_REAL:
        q3_run = planted_run(0.1, 0.4)
        print("Q3: strength 0.1 on 40% of tokens: " + ", ".join(f"{k} {v:.3f}" for k, v in q3_run.items() if k != "latent"))
        assert letter(q3_run["held-out correlation"], EDGES_Q3) == quiz.questions["Q3"].key, "Q3 key has drifted"
        q4_fvu = {"L12": l1_report["fvu"]}
        for layer in (6, 18):
            layer_model, layer_report = train_real("l1", prepared[layer][0], prepared[layer][1])
            q4_fvu[f"L{layer}"] = layer_report["fvu"]
            del layer_model
        gc.collect(), t.cuda.empty_cache()
        for name, fvu in q4_fvu.items():
            print(f"Q4: {name}: held-out FVU {fvu:.4f}")
        q4_measured = Ranking.from_values(q4_fvu, eps=Q4_EPS)  # graded, not compared as text: "A = B" and "B = A" are the same
        assert q4_measured.grade(quiz.questions["Q4"].key_text)[0] == q4_measured.out_of, "Q4 key has drifted"
        q5_run = planted_run(0.2, 0.01)
        print("Q5: strength 0.2 on 1% of tokens: " + ", ".join(f"{k} {v:.3f}" for k, v in q5_run.items() if k != "latent"))
        assert letter(q5_run["ratio"], EDGES_Q5) == quiz.questions["Q5"].key, "Q5 key has drifted"
        print("The written key matches these runs.")

        fig, (ax_planted, ax_q4) = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
        sweep = sweeps["paired"][sweeps["paired"].index > 0]
        ax_planted.plot(INJECT_RATE * sweep.index**2, sweep["ratio"], "o-", color="#2a6f97", label="lesson sweep, 10% of tokens")
        ax_planted.plot([0.4 * 0.1**2], [q3_run["ratio"]], "s", color="#e0a458", ms=9, label="Q3: strength 0.1 on 40%")
        ax_planted.plot([0.01 * 0.2**2], [q5_run["ratio"]], "D", color="#c1666b", ms=9, label="Q5: strength 0.2 on 1%")
        ax_planted.axhline(chat_max, color="#c1666b", ls="--", lw=1, label=f"largest ratio, base vs chat ({chat_max:.2f})")
        ax_planted.set(xscale="log", xlabel="rate x strength$^2$ (how much of the activations' energy the feature carries)",
                       ylabel="decoder-norm ratio of the tracking latent", ylim=(0.4, 1.02),
                       title="Q3 and Q5: what decides whether a planted feature is found")
        ax_planted.legend(frameon=False, fontsize=8, loc="center right")
        ax_q4.bar(["L6", "L12", "L18"], [q4_fvu[name] for name in ("L6", "L12", "L18")], color="#2a6f97")
        ax_q4.set(ylabel="held-out FVU", title="Q4: base-vs-chat crosscoder at three depths")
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

Left: the decoder-norm ratio of the latent that tracks each planted feature, against rate times squared strength on a
log axis. The lesson's sweep (blue, strength 0 left out) and the two quiz runs fall on one step: below about 0.001 the
feature gets no latent and the ratio sits near 0.5, from about 0.002 up it gets one near 1. The dashed line is the largest
ratio any base-versus-chat latent reaches. The product is a rough guide rather than a law: try a strong, rare feature
such as strength 0.3 on 1% of tokens and see where it lands. Right: the held-out FVU of the base-versus-chat crosscoder at layers 6, 12
and 18, which is what the Q4 ranking asked about.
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
  training seed. The widths of the ratio ranges will move with the seed, the width and the data; the *comparison*
  between base-versus-chat, BatchTopK and the control is the point, not any one number.
- **Decoder norms read an owner, not a cause.** A latent that survives latent scaling is a better
  candidate for "chat tuning added this", but nothing here shows the chat model *uses* it. The toy's ablation test has
  no counterpart in Part 4.
- **A ratio near 0.5 is also the starting point.** Both decoders start at norm 0.5 in independent random directions, and
  most of the 8,192 latents stay close to that. Longer training, fewer latents or a shared starting direction would
  change the ratios, and possibly the ratio a found feature gets.
- **Latent scaling's cut-off is a choice.** We call a latent chat-specific when the base model shows less than half of
  the chat model's scale. Move that number and the verdicts move.
- **The planted feature is an easy kind of difference.** It is one random direction, nearly orthogonal to everything the
  base model writes, switched on at a fixed rate. A feature chat tuning adds may lie along directions the base model
  already uses, or fire on tokens that are rare in this data, and the calibration says nothing about those. It also
  uses one direction and one seed per strength, so take the step as "between 0.1 and 0.15 here", not as a constant.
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
