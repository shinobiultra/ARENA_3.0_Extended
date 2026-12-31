# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Plant Exact Causes", "icon": "1-circle-fill", "subtitle": "(10%)"},
    {"title": "Sparsity Rules", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Recover and Predict", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "Intervene", "icon": "4-circle-fill", "subtitle": "(10%)"},
    {"title": "The Real Frontier", "icon": "5-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(5%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [6.1] SAE Variants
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
Hide eight features in a six-dimensional vector. Now give the same data to five sparse autoencoders (SAEs) and ask them to reconstruct it. Will the SAE with the lowest error also find the most features, or could another one get closer to the directions you planted?

We'll start with a toy where you know every feature's direction and when it was active. Then we'll move to the residual stream entering layer 6 of GPT-2 Small. There we can replace the activations with each SAE's reconstruction and ask how much that costs the model on its next-token predictions.

In this section you will:

- plant a dictionary of features and measure how well an SAE recovers it
- implement ReLU-L1, TopK and BatchTopK and plug in the Gated and JumpReLU rules from [1.5.4]
- plot reconstruction error against feature recovery, using the training mean and a random decoder as baselines
- test a feature on held-out labels and shuffled labels, then compare the dictionaries learned across seeds
- steer and ablate with a learned feature and an equal-strength orthogonal control
- train all five variants on GPT-2 Small and plot $L_0$ against loss recovered alongside a released SAE
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.3.3] Interpretability with SAEs and [1.5.4] Superposition & SAEs.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Plant Exact Causes

You'll generate activations from a dictionary you chose, so that every later measurement has a ground truth to be held against: the true features and the direction each one writes into the activations.

> ##### Learning Objectives
>
> - Build a unit-norm dictionary of more features than dimensions, and sample sparse codes from it
> - Understand why held-out data must reuse the same dictionary and resample only the codes

### 2️⃣ Sparsity Rules

You'll implement the three simplest ways to make an SAE's code sparse (ReLU with an L1 penalty, TopK, and BatchTopK), look at Gated and JumpReLU, which you may already have built in 1.5.4, and train all five on the planted data.

> ##### Learning Objectives
>
> - Implement the ReLU-L1, TopK and BatchTopK encoders, and the loss that goes with them
> - Understand what each rule does to the same row of pre-activations, and why BatchTopK needs a threshold at inference time
> - Train five SAE variants on one dataset

### 3️⃣ Recover and Predict

You'll measure what the SAEs found against what we planted, with a baseline and a control for every number: how many true features were recovered, whether a feature chosen on train data predicts a label on held-out data, and whether the SAE finds the same dictionary on every seed.
The figure of error against recovery is the lesson's signature result.

> ##### Learning Objectives
>
> - Measure dictionary recovery without letting duplicates hide a missing feature
> - Choose a feature on train data and evaluate it on held-out data, with a shuffled-label control
> - Compare variants by how consistently they find the same dictionary across seeds
> - Compare the ranking by reconstruction error with the ranking by feature recovery

### 4️⃣ Intervene

You'll steer and ablate with a learned feature and compare the effect on the planted feature it should correspond to with an equal-strength control direction.

> ##### Learning Objectives
>
> - Steer and ablate along a learned decoder row, and measure the effect on the true feature
> - Build an equal-strength orthogonal control, and say what the control rules out

### 5️⃣ The Real Frontier

You'll train all five variants on GPT-2 Small's layer-6 residual stream. If we replace that stream with the SAE's reconstruction, how much of the loss increase from zeroing it can we avoid? You'll compare that fraction and the average number of active features with a released SAE.

> ##### Learning Objectives
>
> - Collect residual-stream activations from a real model, and train SAEs on them
> - Implement "loss recovered" by splicing an SAE into the forward pass, against a zero-ablation baseline
> - Draw the frontier of sparsity against loss recovered, and read it with a control

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened and what a good mental model would have said.

> ##### Learning Objectives
>
> - Predict what happens to an SAE comparison when you change the data, the width or the layer
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Look for a direction the SAEs agree on without training (kurtosis, FastICA), hunt for a place where a tempting metric gives the wrong answer, and read about what this lesson doesn't show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The planted toy runs on a CPU. Training the five small SAEs across ten seeds for the main figure takes about 20 seconds.
Part 5 and the quiz train SAEs on GPT-2 Small's activations and need a GPU: the whole lesson, quiz included, took 280 seconds (under 5 minutes) on an NVIDIA RTX 5090 laptop GPU, with a peak of 9.6 GB of GPU memory, so a GPU with 12 GB is enough.
Downloads are GPT-2 Small (about 0.5 GB), a slice of the pile-10k dataset and the released SAE for layer 6 (about 0.1 GB). The saved outputs and figures below come from that run.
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

import math
import sys
import time
from collections import namedtuple
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython.display import display
from jaxtyping import Float
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter6_sparse_feature_methods"
section = "part1_sae_variants"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part1_sae_variants.tests as tests
import part1_sae_variants.utils as utils

MAIN = __name__ == "__main__"
if MAIN:
    t.set_num_threads(1)  # the toy SAEs are tiny: one thread is fastest, and keeps the runs reproducible
    t.set_float32_matmul_precision("high")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Plant Exact Causes
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What a sparse autoencoder is looking for

A model's activation $x$ is a vector (768 numbers in GPT-2 Small's residual stream, 6 in the toy). The SAE's bet is that $x$ is a *sparse sum of features*: a few of many possible directions are "on" for any one input, each contributing in proportion to how strongly it is on,

$$
x \approx \sum_i z_i \, d_i, \qquad z_i \ge 0 \text{ and mostly } 0,
$$

where $d_i$ is the unit-length direction of feature $i$ (a row of the **dictionary** $D$), and $z$ is the **code**.
If there are more features than dimensions, the directions can't all be perpendicular, and the model has to store them in *superposition*, as in [1.5.4]. An SAE has to undo this: from $x$ alone, find the $d_i$.

On a real model we never get to check the answer. So we begin where we can.
We'll build the activations ourselves from a dictionary we choose, with **8 features in 6 dimensions**, each on with probability 0.15 and with a strength between 0.5 and 1.5 when on, plus a little noise.
Then "did the SAE find feature 3?" has a definite answer: is there a learned direction pointing the same way as $d_3$?

> **A picture with numbers.** The expected number of active features is $8 \times 0.15 = 1.2$. About a third of examples have two or more. Subtract the probabilities of zero and one from 1 to get $1-0.85^8-8(0.15)(0.85)^7 \approx 0.343$.
> If feature 0 points along $d_0 = (0.6, 0.8, 0, 0, 0, 0)$ and is on with strength 1.2, the example is $x = (0.72, 0.96, 0, 0, 0, 0)$ plus noise: the SAE must see that this is "feature 0, at 1.2", and not an arbitrary point in the plane.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - plant a dictionary and sample from it

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `make_planted_dictionary`, which returns `n_features` random unit-norm directions in `d_model` dimensions (use a local `t.Generator` seeded with `seed`, so the same seed gives the same dictionary), and `sample_planted_batch`, which makes `n_examples` examples:

- each feature is on independently with probability `feature_probability`;
- an active feature has a strength drawn uniformly from $[0.5, 1.5)$, an inactive one has strength 0, and together these are `feature_acts`;
- `activations = feature_acts @ dictionary`, plus Gaussian noise of standard deviation `noise_std`;
- `labels` says whether feature `target_feature` is on in each example (we'll use feature 0 as a known cause to predict).

Return a `PlantedBatch(feature_acts, activations, labels, dictionary)`. The batch must carry the *same* dictionary that was passed in: held-out data resamples the codes and the noise, and never the dictionary.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from part1_sae_variants.utils import PlantedBatch


def make_planted_dictionary(*, n_features: int, d_model: int, seed: int = 0) -> Float[Tensor, "n_features d_model"]:
    """A random dictionary with unit-norm rows."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    return F.normalize(t.randn(n_features, d_model, generator=generator), dim=-1)
    # END SOLUTION


def sample_planted_batch(
    dictionary: Float[Tensor, "n_features d_model"],
    *,
    n_examples: int,
    feature_probability: float = 0.15,
    noise_std: float = 0.01,
    target_feature: int = 0,
    seed: int = 1,
) -> PlantedBatch:
    """Sparse non-negative codes, mixed through `dictionary`, with noise. Resamples codes and noise, never the dictionary."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    n_features = dictionary.shape[0]
    is_on = t.rand(n_examples, n_features, generator=generator) < feature_probability
    strengths = 0.5 + t.rand(n_examples, n_features, generator=generator)
    feature_acts = is_on.float() * strengths
    activations = feature_acts @ dictionary
    if noise_std:
        activations = activations + noise_std * t.randn(activations.shape, generator=generator)
    return PlantedBatch(feature_acts, activations, is_on[:, target_feature], dictionary)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_planted_batch(make_planted_dictionary, sample_planted_batch)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Draw the on/off pattern with `t.rand(n_examples, n_features, generator=generator) < feature_probability`, and the strengths with a second `t.rand` call on the same generator. Normalise the dictionary with `F.normalize(..., dim=-1)`.
</details>

<details>
<summary>Help - common bug: a fresh dictionary for the held-out data</summary>

If `sample_planted_batch` drew its own dictionary, train and held-out data would come from different ground truths, and "recovered" would mean nothing. The dictionary is made once, outside, and passed in.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we make the lesson's dataset: 8 features in 6 dimensions, 4,096 training examples and 2,048 held-out ones. We look at one example so that the code and the activations it makes are in front of you.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_FEATURES, D_MODEL = 8, 6
dictionary = make_planted_dictionary(n_features=N_FEATURES, d_model=D_MODEL, seed=1)
train = sample_planted_batch(dictionary, n_examples=4096, seed=2)
heldout = sample_planted_batch(dictionary, n_examples=2048, seed=3)

print(f"mean number of features on per example (the true L0): {(train.feature_acts > 0).float().sum(-1).mean():.2f}")
example = int((train.feature_acts > 0).sum(-1).argmax())
print(f"example {example}: features on = {(train.feature_acts[example] > 0).nonzero().flatten().tolist()}, strengths = {train.feature_acts[example][train.feature_acts[example] > 0].round(decimals=2).tolist()}")
print("activations =", train.activations[example].round(decimals=2).tolist())
print(f"largest cosine between two planted directions: {(dictionary @ dictionary.T - 2 * t.eye(N_FEATURES)).max():.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

We drew the example with the most features on (five), which is unusual: the true $L_0$, the average number on, is 1.20. Its six activations are the sum of five directions plus noise, and nothing in the six numbers says "five features".
That is what an SAE has to undo. The largest cosine between two planted directions is 0.79, so some pairs of features are close: a learned direction can sit between two of them, which will matter for the recovery threshold of 0.8 in Part 3.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

We built a dataset whose causes we know: a dictionary of 8 directions in 6 dimensions, sparse non-negative codes, and a label for one feature. Held-out data resamples the codes and keeps the dictionary. Everything the rest of the lesson reports about "finding features" is measured against it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Sparsity Rules
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One row of pre-activations, five rules

An SAE encoder first computes **pre-activations**, one number per feature, $\text{pre} = (x - b_\text{dec}) W_\text{enc} + b_\text{enc}$.
A *sparsity rule* then decides which of them become the code $z$ (the decoder maps $z$ back, $\hat{x} = z W_\text{dec} + b_\text{dec}$). The rules differ in how they decide.
Take one row of five pre-activations, $[2.0, -1.0, 0.5, 1.5, 0.2]$, and see what each rule does with it:

- **ReLU** keeps every positive entry: $[2.0, 0, 0.5, 1.5, 0.2]$. Nothing limits how many, so sparsity has to come from a penalty on the *sum* of the code (an L1 penalty) in the loss.
- **TopK** selects the $k$ largest entries after ReLU. Here $k = 2$ gives $[2.0, 0, 0, 1.5, 0]$. If fewer than $k$ entries are positive, the rest of the selected entries are zero.
- **BatchTopK** pools the budget across examples during training. It keeps at most $k \times \text{batch size}$ positive entries. With $k=2$ one example can use three features while another uses one. At inference it uses a threshold.
- **Gated** has two branches: one decides *whether* a feature is on (a gate), the other says *how much*.
- **JumpReLU** keeps a pre-activation as it is if it clears a learned threshold, and zeroes it otherwise: with a threshold of 1.0 here, $[2.0, 0, 0, 1.5, 0]$.

You'll implement the first three. Gated and JumpReLU are also built in [1.5.4] §5, so we give you ours (`utils.gated_encode`, `utils.jumprelu_encode`, with their losses) to plug in: use yours if you have it. What matters here is to compare all five.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement the ReLU and TopK encoders

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `relu_l1_encode(pre_acts)`, which is a ReLU (the "L1" belongs to the loss, not to the encoder), and `topk_encode(pre_acts, k)`, which keeps the `k` largest entries of each row *after* the ReLU and sets the rest to zero. Both take a tensor of shape `(batch, n_features)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def relu_l1_encode(pre_acts: Float[Tensor, "batch n_features"]) -> Float[Tensor, "batch n_features"]:
    """ReLU. Sparsity comes from the L1 penalty in the loss."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return F.relu(pre_acts)
    # END SOLUTION


def topk_encode(pre_acts: Float[Tensor, "batch n_features"], k: int) -> Float[Tensor, "batch n_features"]:
    """Keep the k largest (non-negative) activations of each row."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    positive = F.relu(pre_acts)
    values, indices = positive.topk(k, dim=-1)
    return t.zeros_like(positive).scatter(-1, indices, values)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_relu_and_topk_encoders(relu_l1_encode, topk_encode)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`positive.topk(k, dim=-1)` returns the values and indices of the `k` largest entries per row. `t.zeros_like(positive).scatter(-1, indices, values)` writes them back into a zero tensor.
</details>

<details>
<summary>Help - common bug: selecting before the ReLU</summary>

If you pick the top `k` *before* clamping at zero, a row with fewer than `k` positive entries lets negative numbers use up the budget. Clamp first, then select. The test's row `[-5, -4, 0.5, -1]` catches this.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `batchtopk_encode`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

TopK gives every example the same budget, which is wasteful: an easy example may need 1 feature and a hard one 5. **BatchTopK** (Bussmann et al.
2024) pools the budget over the batch: during training, keep the `k * batch_size` largest entries of the (ReLU'd) pre-activations across the whole `(batch, n_features)` tensor.
A batch of two with `k=2` can therefore have three positive entries in one row and one in the other, or fewer than four positives overall.

We want an example's code at inference to be independent of its batch-mates. During training `utils.SAE` tracks an exponential moving average of the smallest positive activation kept in each batch with any positives.
At inference, pass that value as `threshold` to `batchtopk_encode`. Keep every activation strictly above it and ignore `k`.

Implement `batchtopk_encode(pre_acts, k, threshold=None)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def batchtopk_encode(
    pre_acts: Float[Tensor, "batch n_features"], k: int, threshold: float | Tensor | None = None
) -> Float[Tensor, "batch n_features"]:
    """BatchTopK: the k * batch largest activations over the whole batch, or, with a threshold, everything above it."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    positive = F.relu(pre_acts)
    if threshold is not None:
        return positive * (positive > threshold)
    flat = positive.flatten()
    values, indices = flat.topk(k * pre_acts.shape[0])
    return t.zeros_like(flat).scatter(0, indices, values).view_as(positive)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_batchtopk_encode(batchtopk_encode)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Flatten the ReLU'd tensor, take `topk(k * batch_size)` of the flat tensor, scatter back, and reshape with `.view_as`. With a threshold, no top-k is needed: it's `positive * (positive > threshold)`.
</details>

<details>
<summary>Help - why does BatchTopK need a threshold at inference?</summary>

With one example at a time, "the `k` times batch size largest" is just TopK, and the whole point of pooling the budget is gone. Worse, an example's code would depend on whichever other examples happen to share its batch.
Using one threshold for every example removes that dependence. The number of active features can now vary even across batches of the same size.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Gated and JumpReLU

These two, from DeepMind, are the other ways to get a sparse code, and you may have built them in [1.5.4] §5. We use ours here (`utils.gated_encode` and `utils.jumprelu_encode`):

- **Gated:** two sets of encoder weights. One branch's pre-activation decides whether the feature is on (it fires if the gate is positive), the other gives its magnitude.
  The sparsity penalty sits on the gate, and an auxiliary loss makes the gate branch alone reconstruct too, so that the gate learns something.
- **JumpReLU:** a ReLU with a learned threshold per feature: it keeps a pre-activation if it clears the threshold, and zeroes it otherwise. The penalty is on the number of features on ($L_0$ itself), which has no gradient, so training uses a pseudo-gradient for the threshold.

Their losses are written for you in `utils.sae_loss`. What we're about to find out is how they compare with the three you wrote.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - decode and write the loss

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `decode_features(acts, W_dec, b_dec)`, the decoder $\hat{x} = z W_\text{dec} + b_\text{dec}$, and `sparse_autoencoder_loss(x, x_hat, acts, l1_coefficient)`, the loss for ReLU-L1, TopK and BatchTopK:

$$
\mathcal{L} = \text{MSE}(x, \hat{x}) + \lambda \cdot \text{mean over examples of } \sum_i |z_i|
$$

where MSE is the mean over *all* entries. For TopK and BatchTopK we pass $\lambda = 0$: their code is already sparse, so there is nothing to penalise.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def decode_features(
    acts: Float[Tensor, "batch n_features"], W_dec: Float[Tensor, "n_features d_in"], b_dec: Float[Tensor, " d_in"]
) -> Float[Tensor, "batch d_in"]:
    """Map a code back to activation space."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return acts @ W_dec + b_dec
    # END SOLUTION


def sparse_autoencoder_loss(
    x: Float[Tensor, "batch d_in"], x_hat: Float[Tensor, "batch d_in"], acts: Float[Tensor, "batch n_features"], l1_coefficient: float
) -> Float[Tensor, ""]:
    """MSE plus l1_coefficient times the L1 norm of the code (summed over features, averaged over examples)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return F.mse_loss(x_hat, x) + l1_coefficient * acts.abs().sum(-1).mean()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_decode_and_loss(decode_features, sparse_autoencoder_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`F.mse_loss(x_hat, x)` already averages over all entries. For the penalty, `acts.abs().sum(-1)` is each example's L1 norm and `.mean()` averages over the batch.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Train all five

`utils.SAE` is one SAE class for all five variants: you pass it your encoders, and it holds the weights, the Gated and JumpReLU branches, and BatchTopK's threshold.
`utils.train_sae` is a plain Adam loop on random minibatches that renormalises the decoder rows after every step.
We train each variant for 900 steps, with width 8 (one latent per planted feature, the fairest case), $k = 2$ (the true average is about 1.2 features on per example, so 2 is generous) and a sparsity coefficient of 0.02 for the three that have one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

ENCODERS = {"relu_l1": relu_l1_encode, "topk": topk_encode, "batchtopk": batchtopk_encode}


def train_toy_sae(variant: str, data: PlantedBatch, *, k: int = 2, coefficient: float = 0.02, steps: int = 900, seed: int = 3, d_sae: int = 8) -> utils.SAE:
    """Train one variant on the planted data, with your encoders and loss plugged into the SAE."""
    sae = utils.SAE(variant, data.activations, d_sae, ENCODERS, k=k, seed=seed)
    utils.train_sae(sae, data.activations, simple_loss=sparse_autoencoder_loss, coefficient=coefficient, steps=steps, seed=seed + 100)
    return sae


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

start = time.time()
toy_saes = {variant: train_toy_sae(variant, train) for variant in utils.VARIANTS}
print(f"trained {len(toy_saes)} SAEs in {time.time() - start:.1f} s")
with t.no_grad():
    rows = []
    for variant, sae in toy_saes.items():
        out = sae(heldout.activations)
        rows.append({"variant": utils.LABELS[variant], "held-out MSE": F.mse_loss(out.reconstruction, heldout.activations).item(), "L0": (out.acts > 0).float().sum(-1).mean().item()})
display(pd.DataFrame(rows).round(5))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

All five SAEs reconstruct the held-out data, with $L_0$ between 1.5 and 2.3 (the true $L_0$ is about 1.2), but their errors span two orders of magnitude: from 0.00023 for BatchTopK and 0.00040 for Gated to 0.022 for TopK.
We haven't yet said what a good error is (Part 3 gives a baseline), and nothing here says which learned directions are the planted ones.
Notice the order of the errors, BatchTopK, Gated, ReLU-L1, JumpReLU and TopK, because Part 3 asks whether it is the order of quality.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

You wrote three of the five sparsity rules (ReLU-L1, TopK and BatchTopK), the decoder and the loss, and trained all five variants on the planted data.
Each reconstructs the held-out data far better than a constant would, with a code that has about as many features on as the data does. What none of this says yet is whether the learned directions are the planted ones.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Recover and Predict
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two questions about an SAE

*How well does it reconstruct?* That's the MSE you just printed, and it's the number a training run optimises. *Did it find the right features?* That's a different question, and it's one only the planted dictionary can answer here. We'll measure both, and a baseline for each.

**Reconstruction needs a baseline.** An MSE of 0.004 means nothing until you know what a trivial predictor gets. The trivial predictor for activations is a constant: the mean of the **train** data. Its error on held-out data is the bar every SAE must clear.
(The mean of the *held-out* data would be cheating: it's computed from the thing you're predicting.)

**Recovery.** Each planted direction $d_i$ is *recovered* if some learned decoder row points almost the same way: cosine at least 0.8. We count over the *true* directions, not the learned ones.
If we counted learned rows that match some true direction, two rows copying $d_0$ and none for $d_5$ would look like a success; counting true directions that have a match, $d_5$ is correctly missing.
For the **duplicate fraction**, assign each learned row to its closest true direction by cosine. Count the extra assignments beyond the first for each direction and divide the total by the number of learned rows.

> **A picture with numbers.** Planted directions $e_0, e_1, e_2$ (the axes), and a decoder with rows $e_0, e_0, e_1$. True directions with a match: $e_0$ and $e_1$, so 2 of 3 recovered.
> $e_2$ has none, and the decoder's first two rows duplicate each other: duplicate fraction $1/3$. The mean best cosine over the true directions is $(1 + 1 + 0)/3 = 2/3$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the baseline and dictionary recovery

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement:

- `train_mean_mse(train_x, heldout_x)`: the mean squared error (over all entries) of predicting every held-out row with the mean of the *train* activations.
- `dictionary_recovery(decoder, dictionary, threshold=0.8)`: normalise both sets of rows, form the matrix of cosines, and return `(recovered, mean_best_cosine, duplicate_fraction)`: the number of
  *true* directions whose best cosine over learned rows is at least `threshold`, the mean over true directions of that best cosine, and one minus the number of distinct best-matching true directions
  divided by the number of learned rows.

Use the signed cosine: the planted codes are non-negative, so a row pointing the opposite way is not the feature.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_mean_mse(train_x: Float[Tensor, "n d_model"], heldout_x: Float[Tensor, "m d_model"]) -> float:
    """MSE of predicting every held-out row with the train mean."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return float(F.mse_loss(train_x.mean(0).expand_as(heldout_x), heldout_x))
    # END SOLUTION


def dictionary_recovery(
    decoder: Float[Tensor, "n_learned d_model"], dictionary: Float[Tensor, "n_true d_model"], threshold: float = 0.8
) -> tuple[float, float, float]:
    """(true directions recovered, mean best cosine over true directions, fraction of learned rows that duplicate another)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    cosine = F.normalize(decoder, dim=-1) @ F.normalize(dictionary, dim=-1).T  # (learned, true)
    best_for_true = cosine.max(dim=0).values
    best_true_for_learned = cosine.argmax(dim=1)
    duplicates = 1 - best_true_for_learned.unique().numel() / decoder.shape[0]
    return float((best_for_true >= threshold).sum()), float(best_for_true.mean()), duplicates
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_train_mean_mse(train_mean_mse)
    tests.test_dictionary_recovery(dictionary_recovery)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`F.normalize(decoder, dim=-1) @ F.normalize(dictionary, dim=-1).T` is the matrix of cosines, with one row per learned direction and one column per true one. `.max(dim=0)` gives, for each *true* direction, its best learned match.
`.argmax(dim=1)` gives, for each *learned* row, the true direction it is closest to.
</details>

<details>
<summary>Help - common bug: counting the wrong way round</summary>

`cosine.max(dim=1)` (best true match of each learned row) would count a duplicated row twice and hide the true direction that nobody found. The test's decoder `[e0, e0, e1]` against `[e0, e1, e2]` has to give 2, not 3.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does a feature predict something, on data it hasn't seen?

Recovery uses the planted dictionary, which a real model doesn't have. The usual check on a real model is whether *one SAE feature* predicts something we can label. Here we have the label: whether planted feature 0 is on.
To test an SAE, **choose the feature that best predicts the label on the train data, and score that feature on held-out data.** The choice is made on train data alone, with the label's *polarity* too (a feature can predict "off" as well as "on"): if you looked at the held-out labels when picking, you'd be selecting the best of eight features for those labels, and the number would be inflated.

The AUC (area under the ROC curve) gives one point when a randomly chosen positive example scores above a randomly chosen negative, half a point for a tie and zero otherwise. Average over pairs. A constant score gives 0.5 and perfect ordering gives 1.

> **A control that should fail.** Shuffle the labels (separately on train and held-out) and repeat everything: choose the best feature for the shuffled train labels, then score it on shuffled held-out labels.
> The labels no longer say anything, so the AUC must be about 0.5. If your pipeline gave 0.7 here, it would be finding patterns in noise. Go deeper:
> [0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds the permutation null this control is a case of.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - choose on train, score on held-out

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `select_feature_on_train(acts, labels)`, which returns `(feature, polarity)`: the feature whose AUC for `labels` is furthest from chance, and `+1` if its raw AUC is at least 0.5 and `-1` otherwise (a feature that is *low* when the label is on is just as informative).
`utils.roc_auc(scores, labels)` computes the AUC of one column.

Then implement `heldout_auc(acts, labels, feature, polarity)`, which scores the chosen feature on new data *without choosing again*: the AUC if `polarity` is `+1`, and one minus it if `-1`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def select_feature_on_train(acts: Float[Tensor, "n n_features"], labels: Tensor) -> tuple[int, int]:
    """The feature (and its polarity, +1 or -1) whose AUC for the labels is furthest from 0.5. Look at train data only."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    best_feature, best_polarity, best_auc = 0, 1, -1.0
    for feature in range(acts.shape[1]):
        auc = utils.roc_auc(acts[:, feature], labels)
        polarity = 1 if auc >= 0.5 else -1
        oriented = auc if polarity == 1 else 1 - auc
        if oriented > best_auc:
            best_feature, best_polarity, best_auc = feature, polarity, oriented
    return best_feature, best_polarity
    # END SOLUTION


def heldout_auc(acts: Float[Tensor, "n n_features"], labels: Tensor, feature: int, polarity: int) -> float:
    """The AUC of a feature chosen earlier, with its polarity. No choosing here."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    auc = utils.roc_auc(acts[:, feature], labels)
    return auc if polarity == 1 else 1 - auc
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_feature_selection(select_feature_on_train, heldout_auc)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Loop over the columns. For each, compute the raw AUC, decide the polarity (`+1` if it is at least 0.5), and compare the *oriented* AUC, `auc` or `1 - auc`, with the best so far.
</details>

<details>
<summary>Help - common bug: choosing again on held-out data</summary>

If `heldout_auc` searched over features, held-out labels would pick the answer and the number would be inflated. The test gives a held-out set where a *different* feature is better, and checks that you still score the one you were handed.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which SAE finds the most planted features?

Now we compare the five variants on everything we've built. One training run is a single draw of the optimiser's luck, so we train each variant from **ten different seeds** on the same data, and report all ten.
For each run we measure the held-out error, the number of true features recovered, and (for the seed-3 run we trained above) the held-out AUC of a train-chosen feature, with the shuffled-label control. The figure has three panels:

1. **Held-out error against features recovered**, one small point per run and a large one for the run we've been looking at, with the train-mean baseline (a vertical line) and the same measurement for a decoder of random directions.
2. **AUC of the feature chosen on train**, against the same with shuffled labels.
3. **$L_0$**, against the true $L_0$ of the planted codes.

The train-mean baseline and the random decoder are the controls that tell you what "good" means on the first panel.

**Make a prediction first:** will the variant with the lowest median held-out error also recover the most features on average over ten seeds?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

SEEDS = list(range(3, 13))


def evaluate_toy(sae: utils.SAE, train: PlantedBatch, heldout: PlantedBatch) -> dict:
    """Everything we report about one trained SAE on the planted data."""
    with t.no_grad():
        out_train, out_heldout = sae(train.activations), sae(heldout.activations)
    recovered, mean_cosine, duplicates = dictionary_recovery(sae.W_dec.detach(), train.dictionary)
    feature, polarity = select_feature_on_train(out_train.acts, train.labels)
    generator = t.Generator().manual_seed(1000)  # shuffled labels: the control
    shuffled_train = train.labels[t.randperm(len(train.labels), generator=generator)]
    shuffled_heldout = heldout.labels[t.randperm(len(heldout.labels), generator=generator)]
    shuffled_feature, shuffled_polarity = select_feature_on_train(out_train.acts, shuffled_train)
    return {
        "mse": F.mse_loss(out_heldout.reconstruction, heldout.activations).item(),
        "l0": (out_heldout.acts > 0).float().sum(-1).mean().item(),
        "recovered": recovered,
        "mean_cosine": mean_cosine,
        "duplicates": duplicates,
        "auc": heldout_auc(out_heldout.acts, heldout.labels, feature, polarity),
        "shuffled_auc": heldout_auc(out_heldout.acts, shuffled_heldout, shuffled_feature, shuffled_polarity),
    }


def random_decoder_control(train: PlantedBatch, heldout: PlantedBatch, seeds: list[int]) -> dict:
    """An SAE whose decoder is random directions (and whose encoder is their transpose, with TopK 2), averaged over seeds."""
    center = train.activations.mean(0)
    points = []
    for seed in seeds:
        rows = make_planted_dictionary(n_features=train.dictionary.shape[0], d_model=train.dictionary.shape[1], seed=100 + seed)
        acts = topk_encode((heldout.activations - center) @ rows.T, 2)
        points.append((F.mse_loss(decode_features(acts, rows, center), heldout.activations).item(), dictionary_recovery(rows, train.dictionary)[0]))
    return {"mse": float(np.mean([p[0] for p in points])), "recovered": float(np.mean([p[1] for p in points]))}


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

start = time.time()
toy_decoders: dict[str, list[Tensor]] = {variant: [] for variant in utils.VARIANTS}
toy_runs: dict[str, list[dict]] = {variant: [] for variant in utils.VARIANTS}
for variant in tqdm(utils.VARIANTS):
    for seed in SEEDS:
        sae = toy_saes[variant] if seed == 3 else train_toy_sae(variant, train, seed=seed)
        toy_decoders[variant].append(sae.W_dec.detach().clone())
        toy_runs[variant].append(evaluate_toy(sae, train, heldout))
print(f"{len(utils.VARIANTS) * len(SEEDS)} SAEs trained and evaluated in {time.time() - start:.0f} s")

baseline = train_mean_mse(train.activations, heldout.activations)
random_control = random_decoder_control(train, heldout, SEEDS)
true_l0 = (heldout.feature_acts > 0).float().sum(-1).mean().item()
utils.plot_toy_signature(toy_runs, baseline, random_control, true_l0, N_FEATURES)

summary = pd.DataFrame(
    {
        utils.LABELS[v]: {
            "median held-out MSE": np.median([r["mse"] for r in runs]),
            "mean recovered (of 8)": np.mean([r["recovered"] for r in runs]),
            "min..max recovered": f"{min(r['recovered'] for r in runs):.0f}..{max(r['recovered'] for r in runs):.0f}",
            "seed 3: AUC / shuffled": f"{runs[0]['auc']:.3f} / {runs[0]['shuffled_auc']:.3f}",
        }
        for v, runs in toy_runs.items()
    }
).T
display(summary)
print(f"train-mean baseline MSE: {baseline:.4f}; random decoder: MSE {random_control['mse']:.4f}, recovers {random_control['recovered']:.1f} of 8 on average")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_signature.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
If you picked a variant using reconstruction error alone, how many planted features would you recover on average? Compare the two ends of the first panel.

<details>
<summary>Answer</summary>

**Panel 1.** Every run sits far to the left of the train-mean baseline (0.193), so each SAE reconstructs, and the random decoder (MSE 0.12, 1.0 of 8 features recovered on average) shows what directions that point nowhere in particular achieve: close to the baseline and about one feature, by chance.
Among the SAEs, the ranking by error is almost the reverse of the ranking by recovery.
Over ten seeds the median error rises from Gated (0.0005) through BatchTopK (0.0023), ReLU-L1 (0.0042) and JumpReLU (0.0082) to TopK (0.019), while the mean number of features recovered falls the other way:
TopK 7.5 of 8, ReLU-L1 7.4, JumpReLU 6.1, BatchTopK 5.4, Gated 4.6. Gated reconstructs best and finds the fewest (3 to 6 of 8 over the seeds). TopK has an error 36 times higher and finds 6 to 8. Single runs are noisy, as the cloud of small points shows:
BatchTopK ranges from 4 to 7 features recovered, and in the seed-3 run (the large markers) it has the lowest error of all (0.00023) with 7 recovered, so a single seed would have told a different story.

We have not isolated *why* low error and poor recovery go together. A plausible reading, which we haven't tested, is that the variants with the most freedom to reconstruct can do it with directions that mix several planted features, and nothing in the loss penalises that.

**Panel 2.** A feature chosen on the train labels predicts the label on held-out data for every variant (AUC 0.89 to 0.97), and with shuffled labels the same pipeline gives 0.50 to 0.51: the control fails, as it should.
AUC is a weaker discriminator between variants than recovery is. **Panel 3.** All five have an $L_0$ (1.5 to 2.3) close to the true 1.24, so $L_0$ does not tell them apart either.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Do the variants find the same dictionary on every seed?

The ten seeds above give a hint: the number recovered varies from seed to seed. A dictionary you can't reproduce is hard to trust, so we need a number for it: **cross-seed consistency**.
Take the decoders from several seeds, and for every pair of dictionaries match each row of one to its best cosine in the other, in both directions, and average.
If every seed finds the same directions the score is 1; if each finds its own, it falls towards what random directions would score by chance.
(This is the control idea from *Beyond SAEs*, which finds that sparse dictionaries are less stable across seeds than one might hope.)

**Make a prediction first:** the five variants, trained from five different seeds on the same data. Which will find the same dictionary on every seed? Will any of them be close to what random dictionaries would score by chance?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - cross-seed consistency

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `cross_seed_consistency(dictionaries)`, which takes a list of decoder matrices (one per seed) and returns the mean, over all *pairs* of dictionaries and over both directions of matching, of the best cosine of each row. Rows may have any norm, and their order is meaningless.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def cross_seed_consistency(dictionaries: list[Float[Tensor, "n_features d_model"]]) -> float:
    """Mean best-match cosine between dictionaries trained from different seeds (all pairs, both directions)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scores = []
    for i in range(len(dictionaries)):
        for j in range(i + 1, len(dictionaries)):
            cosine = F.normalize(dictionaries[i], dim=-1) @ F.normalize(dictionaries[j], dim=-1).T
            scores += [cosine.max(dim=1).values.mean(), cosine.max(dim=0).values.mean()]
    return float(t.stack(scores).mean())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_cross_seed_consistency(cross_seed_consistency)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For a pair, `cosine = F.normalize(A, dim=-1) @ F.normalize(B, dim=-1).T` has one row per row of `A`. `cosine.max(dim=1)` is each row of `A`'s best match in `B`, and `cosine.max(dim=0)` is each row of `B`'s best match in `A`.
</details>

<details>
<summary>Help - common bug: matching in one direction only</summary>

If `A` has a duplicate row and `B` doesn't, every row of `A` can find a match in `B` while a row of `B` finds none in `A`. Matching one way would score 1. The test's `[e0, e0]` against `[e0, e1]` must give 0.75.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

consistency = {variant: cross_seed_consistency(toy_decoders[variant][:5]) for variant in utils.VARIANTS}
random_dictionaries = [make_planted_dictionary(n_features=N_FEATURES, d_model=D_MODEL, seed=200 + s) for s in range(5)]
consistency_control = cross_seed_consistency(random_dictionaries)
utils.plot_consistency(consistency, consistency_control)
print({utils.LABELS[v]: round(c, 3) for v, c in consistency.items()}, "random dictionaries:", round(consistency_control, 3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/consistency.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Every variant is far above what random dictionaries score (0.58) and none is close to 1: TopK (0.91) and ReLU-L1 (0.89) are the most consistent, JumpReLU (0.85) in the middle, and Gated (0.83) and BatchTopK (0.82) the least.
The two variants with the lowest median error are the two least consistent here. The gaps between neighbours are small, about 0.01 to 0.04 using the rounded scores. How stable would that order be with noisier data?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - sparsity pressure

Change one thing and see what the signature result does.
The cell below retrains all five variants on the same data with a different TopK budget `k` and a different sparsity coefficient (for ReLU-L1, Gated and JumpReLU), and prints the same measurements as the table above for seed 3.
Try `k = 1`, `k = 4`, a coefficient of `0.005` or `0.1`. Which variants are sensitive to which knob, and does the ranking by error still run against the ranking by recovery?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

K, COEFFICIENT = 1, 0.1  # change me
play = {variant: evaluate_toy(train_toy_sae(variant, train, k=K, coefficient=COEFFICIENT), train, heldout) for variant in utils.VARIANTS}
display(pd.DataFrame({utils.LABELS[v]: {"held-out MSE": r["mse"], "L0": r["l0"], "recovered (of 8)": r["recovered"], "AUC": r["auc"]} for v, r in play.items()}).T.round(4))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

With one feature allowed per example (`k = 1`) and a coefficient of 0.1, the errors are 0.015 to 0.055, 60 to 240 times the signature run's best. The ranking by error still runs against recovery:
Gated has the lowest error (0.015) and recovers 6 of 8, while ReLU-L1, with an error of 0.054, recovers all 8.
Look at the TopK row. About a third of examples have at least two active planted features. With `k = 1`, how could an SAE represent two of them together? Remember that this table shows a single training seed.
The question is whether error and recovery still disagree.
</details>

## Summary of 3️⃣

We measured the SAEs against the truth we planted. Every one clears the train-mean baseline on error by a wide margin and has a train-chosen feature that predicts the label while shuffled labels give chance.
But error and recovery come apart: the ranking by reconstruction error is nearly the reverse of the ranking by recovery, and from one seed to the next the variants differ in how reproducible their dictionaries are.
This is the lesson's signature result, and the reason to check recovery, and not only error, whenever there is anything to check it against.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Intervene
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the learned feature do what its planted twin does?

Recovery says a learned direction *points* where a planted one does. An intervention asks whether *using* it has the right effect. Take the learned decoder row that best matches planted feature 0, and:

- **Steer:** add the row, with strength 0.75, to examples where feature 0 is off. The projection of those examples onto the true feature-0 direction should rise by about $0.75 \times \cos$, where $\cos$ is how well the row matches.
- **Ablate** on examples where feature 0 is on. Subtract its learned coefficient times the unit decoder row from the reconstruction. The drop in the mean projection equals the mean coefficient on these examples times the same cosine.

An effect is only evidence if something else would have *not* produced it. The **control** is a random direction orthogonal to the true feature-0 direction, scaled to the same strength (for steering) or applied with the same coefficients (for ablation).
Same size of intervention, wrong direction: its effect on the true feature should be zero.

> **Not shown here.** This is a causal effect on a planted *projection*, in a toy where "feature 0" is a known vector. It says nothing about whether steering a feature in a language model produces behaviour you can name. The Bonus returns to that.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - steer and ablate, with an equal-strength control

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `causal_intervention(x, acts, W_dec, b_dec, target_direction, labels, strength, seed)`:

1. Find the learned row that best matches `target_direction` (the largest cosine), and call it `direction` (a unit vector).
2. Make the control: a random vector (from a generator seeded with `seed`), with its component along `target_direction` removed, normalised to unit length.
3. **Steer:** on the rows of `x` where `labels` is `False`, add `strength * direction`, and measure the mean change in projection onto the target direction. Do the same with the control.
4. **Ablate:** on the rows where `labels` is `True`, take the reconstruction `acts @ W_dec + b_dec`, subtract `acts[:, j] * direction` (with `j` the matching feature), and measure the mean drop in projection onto the target direction.
   Do the same with the control direction, using the same coefficients.

Return a dictionary with keys `"steer"`, `"steer_control"`, `"ablate"`, `"ablate_control"`, `"cosine"` (between the learned row and the target) and `"control_norm"` (the control's norm, which must be 1).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def causal_intervention(
    x: Float[Tensor, "n d_model"],
    acts: Float[Tensor, "n n_features"],
    W_dec: Float[Tensor, "n_features d_model"],
    b_dec: Float[Tensor, " d_model"],
    target_direction: Float[Tensor, " d_model"],
    labels: Tensor,
    strength: float = 0.75,
    seed: int = 0,
) -> dict[str, float]:
    """Steer and ablate along the learned row that matches the target, against an equal-strength orthogonal control."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    target = F.normalize(target_direction, dim=0)
    rows = F.normalize(W_dec, dim=-1)
    feature = int((rows @ target).argmax())
    direction = rows[feature]

    generator = t.Generator().manual_seed(seed)
    control = t.randn(target.shape, generator=generator)
    control = F.normalize(control - (control @ target) * target, dim=0)

    off = x[~labels]
    steer = ((off + strength * direction) @ target - off @ target).mean()
    steer_control = ((off + strength * control) @ target - off @ target).mean()

    on_acts = acts[labels]
    reconstruction = on_acts @ W_dec + b_dec
    coefficients = on_acts[:, feature]
    baseline = reconstruction @ target
    ablate = (baseline - (reconstruction - coefficients[:, None] * direction) @ target).mean()
    ablate_control = (baseline - (reconstruction - coefficients[:, None] * control) @ target).mean()
    return {
        "steer": float(steer),
        "steer_control": float(steer_control),
        "ablate": float(ablate),
        "ablate_control": float(ablate_control),
        "cosine": float(direction @ target),
        "control_norm": float(control.norm()),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_causal_intervention(causal_intervention)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

To remove the component of a vector `r` along a unit vector `u`: `r - (r @ u) * u`. Then normalise. The steering and ablation effects are differences of projections, `(a - b) @ target`, averaged over the rows.
</details>

<details>
<summary>Help - common bug: a control with a different strength</summary>

If the control isn't unit length (like the decoder row), then a bigger effect for the learned row could be about size, not direction. Normalise it. The test checks `control_norm` for exactly this.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

intervention = {}
for variant, sae in toy_saes.items():
    with t.no_grad():
        acts = sae(heldout.activations).acts
    intervention[variant] = causal_intervention(heldout.activations, acts, sae.W_dec.detach(), sae.b_dec.detach(), dictionary[0], heldout.labels)
display(pd.DataFrame(intervention).T.rename(index=utils.LABELS).round(3))
utils.plot_intervention(intervention)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/intervention.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**Steering** moves the planted projection by about $0.75 \times \cos$: 0.74 for ReLU-L1 (cosine 0.98), 0.70 for TopK (0.93), 0.75 for BatchTopK (1.00), and only 0.46 and 0.51 for Gated and JumpReLU, whose rows match feature 0 at cosines of 0.62 and 0.68.
For Gated you could have predicted the shift from the cosine alone. Multiply 0.75 by 0.617 and you get 0.463. The control's cosine is zero by construction, so its shift also has to be zero up to rounding.
**Ablation** shows the drop in projection, measured as the projection before the edit minus the projection after it. All five drops lie between about 0.9 and 1.2, including Gated's, despite its cosine of only 0.62.
A learned feature with a coefficient larger than the planted strength can remove a lot of the projection while pointing partly elsewhere.
BatchTopK's cosine rounds to 1.00, but its coefficient averages about 1.2, more than the planted mean strength of 1.0. We haven't checked whether it absorbs contributions from other features. The control's ablation effect is 0.00 throughout.
</details>

## Summary of 4️⃣

Steering checks the geometry of the write. Its effect on the planted projection equals strength times cosine. Ablation also depends on the learned coefficients, so a row can point partly elsewhere and still remove a lot.
Does a downstream computation *use* the feature? To test that, predict a change in an output you didn't use to choose the row, then compare the edit with a control of the same size.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ The Real Frontier
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What papers measure on a real model

On a real model there is no planted dictionary, and the number that stands in for "did the SAE keep what matters" is **how much of the model's own loss it keeps**.
The idea: run GPT-2 on text, and at one layer replace the residual stream by the SAE's reconstruction. If the reconstruction kept what the next layers needed, the model predicts about as well as before. If not, it predicts worse.

> **First, what cross-entropy is.** The model gives each possible next token a probability. The **cross-entropy** is the average of $-\ln p$ of the token that actually came next: low when the model is rarely surprised.
> GPT-2 Small gets about 3.5 on our text, so the geometric mean of the probabilities it gives the true tokens is about $e^{-3.5} \approx 3\%$. A model with no idea would assign $1/50{,}257$ to everything, and get $\ln 50257 \approx 10.8$. Go deeper:
> [0.7 Foundations Toolkit, Part 1](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds cross-entropy from scratch.

Three runs of the model make a scale. The **clean** run has the model's own loss, $\text{CE}_\text{clean}$. The **zero-ablation** run replaces the layer's residual stream with zeros: a deliberately useless SAE, $\text{CE}_\text{zero}$.
The **spliced** run uses the SAE's reconstruction, $\text{CE}_\text{SAE}$. Then

$$
\text{loss recovered} = \frac{\text{CE}_\text{zero} - \text{CE}_\text{SAE}}{\text{CE}_\text{zero} - \text{CE}_\text{clean}},
$$

which is 1 for an SAE that costs nothing and 0 for one that is as bad as erasing the stream.
We use the residual stream *entering* layer 6, `blocks.6.hook_resid_pre`, the layer the released SAE was trained on, at positions 1 onwards: the first position holds the beginning-of-text token, whose residual stream is an outlier that SAEs are not trained on, so we leave it alone.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from huggingface_hub import hf_hub_download  # noqa: F401  (the released SAE is downloaded with this)
from transformer_lens import TransformerBridge
from transformers import AutoTokenizer

# The window builder inserts BOS itself. Use a tokenizer that does not insert a second one.
hf_tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=utils.GPT2_REVISION)
gpt2 = TransformerBridge.boot_transformers(
    "gpt2", revision=utils.GPT2_REVISION, tokenizer=hf_tokenizer, device=device
)
gpt2.enable_compatibility_mode()
gpt2.eval().requires_grad_(False)
HOOK = "blocks.6.hook_resid_pre"

# Text: windows of 128 tokens (the first is the beginning-of-text token) from a pinned slice of pile-10k.
train_tokens = utils.load_pile_tokens(hf_tokenizer, 3200)
eval_tokens = utils.load_pile_tokens(hf_tokenizer, 400, skip=3200)  # different documents
print(f"{train_tokens.shape[0]} training windows, {eval_tokens.shape[0]} held-out windows of {train_tokens.shape[1]} tokens")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - collect activations

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `collect_activations(model, tokens, hook_name, batch_size)`, which runs `model` over `tokens` (shape `(n_sequences, context)`) in batches and returns the activations at `hook_name` as a single tensor of shape `(n_sequences * (context - 1), d_model)`, **dropping position 0 of every sequence**.
Use `model.run_with_cache(batch, names_filter=hook_name, stop_at_layer=...)` and no gradients; stopping at the layer after the hook saves the rest of the forward pass.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def collect_activations(model, tokens: Tensor, hook_name: str, batch_size: int = 64) -> Float[Tensor, "n d_model"]:
    """The residual stream at `hook_name` for every position except the first, one row per token."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    layer = int(hook_name.split(".")[1])
    chunks = []
    for start in range(0, tokens.shape[0], batch_size):
        _, cache = model.run_with_cache(tokens[start : start + batch_size], names_filter=hook_name, stop_at_layer=layer + 1)
        acts = cache[hook_name][:, 1:]
        chunks.append(acts.reshape(-1, acts.shape[-1]))
    return t.cat(chunks)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_collect_activations(collect_activations)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`hook_name` looks like `"blocks.6.hook_resid_pre"`; the layer is `int(hook_name.split(".")[1])`. `stop_at_layer=layer + 1` runs the model up to and including that layer's input. `cache[hook_name]` has shape `(batch, context, d_model)`: slice `[:, 1:]`, then reshape to rows.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

acts_train = collect_activations(gpt2, train_tokens, HOOK)
acts_eval = collect_activations(gpt2, eval_tokens, HOOK)
with t.no_grad():
    _, cache = gpt2.run_with_cache(train_tokens[:32], names_filter=HOOK, stop_at_layer=7)
norms = cache[HOOK].norm(dim=-1)
print(f"{acts_train.shape[0]:,} training tokens and {acts_eval.shape[0]:,} held-out tokens, width {acts_train.shape[1]}")
print(f"mean norm of the residual stream: {norms[:, 1:].mean():.0f} at positions 1 onwards, {norms[:, 0].mean():.0f} at position 0")
# SAEs train best on activations of a fixed typical size: scale so that the mean norm is sqrt(d_model).
SCALE = acts_train.shape[1] ** 0.5 / acts_train.norm(dim=-1).mean().item()
x_train, x_eval = acts_train * SCALE, acts_eval * SCALE
print(f"scale factor: {SCALE:.4f} (mean norm after scaling: {x_train.norm(dim=-1).mean():.1f} = sqrt({acts_train.shape[1]}))")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - loss recovered

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Implement `ce_loss_recovered(model, sae, tokens, hook_name, scale, batch_size)`. It runs the model over `tokens` three times and returns a `Spliced(recovered, clean, zero, spliced)` of the loss recovered and the three mean cross-entropies:

- **clean:** the model as it is.
- **zero:** a forward hook at `hook_name` that sets the activations at positions 1 onwards to zero (position 0 stays as it is).
- **spliced:** a forward hook that replaces positions 1 onwards by `sae(act * scale).reconstruction / scale`. (The SAE was trained on activations multiplied by `scale`, so it sees those, and its output is scaled back before it goes into the model.)

Use `model.run_with_hooks(batch, return_type="loss", fwd_hooks=[(hook_name, hook_fn)])` to get each batch's mean cross-entropy. Return `recovered = (zero - spliced) / (zero - clean)` after averaging the losses for each condition.

Watch the last batch. We have 400 equal-length windows, six batches of 64 and one of 16. The displayed run gives each batch equal weight, so the last 16 windows contribute 1/7 of each loss. For a mean over windows, weight each batch by its size. That gives the final batch a weight of 16/400 and can change the numbers below.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

Spliced = namedtuple("Spliced", ["recovered", "clean", "zero", "spliced"])


@t.no_grad()
def ce_loss_recovered(model, sae, tokens: Tensor, hook_name: str, scale: float = 1.0, batch_size: int = 64) -> Spliced:
    """Fraction of the model's cross-entropy loss kept when `sae` replaces the residual stream at `hook_name`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION

    def zero_hook(act, hook):
        act = act.clone()
        act[:, 1:] = 0.0
        return act

    def splice_hook(act, hook):
        act = act.clone()
        act[:, 1:] = sae(act[:, 1:] * scale).reconstruction / scale
        return act

    def mean_loss(hooks):
        losses = [model.run_with_hooks(tokens[i : i + batch_size], return_type="loss", fwd_hooks=hooks) for i in range(0, tokens.shape[0], batch_size)]
        return float(t.stack(losses).mean())

    clean, zero, spliced = mean_loss([]), mean_loss([(hook_name, zero_hook)]), mean_loss([(hook_name, splice_hook)])
    return Spliced((zero - spliced) / (zero - clean), clean, zero, spliced)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ce_loss_recovered(ce_loss_recovered)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A forward hook is a function `hook_fn(act, hook)` that returns the replacement activations. Clone `act` before assigning into it: `act = act.clone(); act[:, 1:] = ...`. The zero-ablation run needs no SAE at all, and a hook that returns `act` unchanged is the clean run.
</details>

<details>
<summary>Help - common bug: forgetting the scale, or position 0</summary>

If the hook gives the SAE the raw activations, it sees inputs of the wrong size. If it forgets to divide the output by `scale`, the model gets inputs of the wrong size. If it replaces position 0 too, the model loses its beginning-of-text token and every number is off. The test catches all three.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Five SAEs on GPT-2

Now we train all five variants on the 406,400 training tokens: width 6,144 (eight times the model's width), 3,000 steps of Adam on batches of 2,048 tokens, with the same `utils.SAE` and `utils.train_sae` as before, on the GPU.
We set $k = 32$ for both TopK and BatchTopK. One limits the number of features per token and the other pools the budget during training.
The other three have a coefficient that controls $L_0$ only indirectly, so we picked each (0.0045 for ReLU-L1, 0.005 for Gated, and 0.001 for JumpReLU) by a few trial runs, aiming at $L_0 = 32$ too.
The trials didn't get all of them there (the results show where each landed). Matching the sparsity is what makes the comparison about *what each rule does with a budget*, and not about how many features it let through.

**Make a prediction first:** which SAE will recover the most loss, and by how many percentage points will it beat the lowest-scoring variant?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

SETTINGS = {
    "relu_l1": dict(coefficient=0.0045),
    "topk": dict(k=32),
    "batchtopk": dict(k=32),
    "gated": dict(coefficient=0.005),
    "jumprelu": dict(coefficient=0.001, threshold_init=1.0, bandwidth=0.5),
}


def train_real_sae(variant: str, data: Tensor, *, d_sae: int = 6144, steps: int = 3000, seed: int = 0, **settings) -> utils.SAE:
    """Train one variant on GPT-2 activations (already scaled to a mean norm of sqrt(d_model))."""
    options = {name: settings[name] for name in ("k", "bandwidth", "threshold_init") if name in settings}
    sae = utils.SAE(variant, data, d_sae, ENCODERS, seed=seed, **options).to(device)
    utils.train_sae(sae, data, simple_loss=sparse_autoencoder_loss, coefficient=settings.get("coefficient", 0.0), steps=steps, batch_size=2048, lr=5e-4, seed=seed, progress=True)
    return sae


def evaluate_real_sae(sae, tokens: Tensor, data: Tensor, hook_name: str, scale: float) -> dict:
    """L0, error, dead features and loss recovered of an SAE on held-out text."""
    stats = utils.sae_statistics(sae, data)
    spliced = ce_loss_recovered(gpt2, sae, tokens, hook_name, scale)
    return {**stats, "recovered": spliced.recovered, "ce": spliced.spliced}


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

real_saes, real_results = {}, {}
for variant in utils.VARIANTS:
    start = time.time()
    real_saes[variant] = train_real_sae(variant, x_train, **SETTINGS[variant])
    real_results[variant] = evaluate_real_sae(real_saes[variant], eval_tokens, x_eval, HOOK, SCALE)
    print(f"{utils.LABELS[variant]:<10} {time.time() - start:4.0f} s  L0 {real_results[variant]['l0']:5.1f}  loss recovered {real_results[variant]['recovered']:.3f}")

# Reference points: the released SAE (width 24,576, trained by its authors on other text), and an untrained one as a control.
released = utils.ReleasedSAE(HOOK, device=device)
released_result = evaluate_real_sae(released, eval_tokens, acts_eval, HOOK, 1.0)
untrained = utils.SAE("topk", x_train, 6144, ENCODERS, k=32, seed=0).to(device).eval()
untrained_result = evaluate_real_sae(untrained, eval_tokens, x_eval, HOOK, SCALE)
reference = ce_loss_recovered(gpt2, untrained, eval_tokens, HOOK, SCALE)
print(f"clean loss {reference.clean:.3f}, zero-ablation loss {reference.zero:.3f}")

table = pd.DataFrame({**{utils.LABELS[v]: r for v, r in real_results.items()}, "released (width 24,576)": released_result, "untrained TopK (control)": untrained_result}).T
display(table.rename(columns={"l0": "L0", "mse": "held-out MSE", "dead": "dead features", "recovered": "loss recovered", "ce": "spliced loss"}).round(4))
utils.plot_frontier({**real_results, "released SAE (width 24,576)": released_result, "untrained TopK (control)": untrained_result})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/frontier.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The scale runs from the clean loss, 3.513, to 13.317 with the stream zeroed. **All five SAEs recover between 0.92 and 0.98 of the loss**: ReLU-L1 0.921 (at $L_0$ 24.5), Gated 0.967 ($L_0$ 25.3), TopK 0.976 (32.0), JumpReLU 0.976 (30.4), BatchTopK 0.982 (33.2).
TopK used its full budget of 32. BatchTopK's inference threshold let through 33.2 features per token on average. ReLU-L1 and Gated used about 25 each.
BatchTopK leads TopK by 0.006 here. With one seed each and different numbers of features active, we can't isolate the effect of the sparsity rule.
The released SAE, four times as wide, recovers 0.9765 at $L_0 = 57$. That's close to TopK's score, though the released SAE uses almost twice as many features per token.
(Its held-out MSE is in the raw activations' units, 0.75, and isn't comparable with the others', which are for scaled activations.)

**The control matters.** The untrained TopK SAE already recovers 0.65 of the loss. It selects up to 32 directions **for each token** from a dictionary of 6,144 centred, normalised training activations. What do you think would happen if we picked 32 directions once and kept them fixed across tokens?
So the whole frontier lives in the top third of the scale, and 0.92 against 0.98 is a difference between points near the ceiling.

On this model, unlike the toy, the ranking by held-out MSE (BatchTopK 0.103, TopK 0.112, JumpReLU 0.116, Gated 0.124, ReLU-L1 0.186) is almost the order of loss recovered. On GPT-2 there is no planted truth to say whether the same ranking would hold for recovery of the model's features.
</details>

## Summary of 5️⃣

Replacing GPT-2's residual stream with these five reconstructions avoids 92% to 98% of the loss increase from zeroing it, with about 25 to 33 active features per token. The untrained control avoids 65%.
On the toy, Gated reconstructed best by median error while TopK recovered the most planted features on average. We have no equivalent feature check for GPT-2 here.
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
You've planted features and measured how well five SAEs recover them, and you've trained the same five on GPT-2. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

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

**Scoring.** The right interval earns full points and any other interval earns nothing; a ranking earns one point for each pair of runs you order correctly. There are 26 points in total. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson.
In your runs: on the planted data (8 features in 6 dimensions, noise 0.01) the five variants recover between 4.6 and 7.5 of the 8 features on average over ten seeds; at noise 0.01 their cross-seed consistency is between 0.82 and 0.91, against 0.58 for random dictionaries; on GPT-2 layer 6, at $L_0$ about 32, they recover between 0.92 and 0.98 of the loss.
Counts and fractions from the toy are medians over five seeds (3 to 7): a single seed varies a lot, as the signature figure showed.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. TopK with k = 1 &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 you trained a TopK SAE with `k=2` on the planted data (the true code has about 1.2 features on per example).

**This question changes.** The budget: one feature per example, and nothing else.

```diff
- sae = train_toy_sae("topk", train, k=2)
+ sae = train_toy_sae("topk", train, k=1)
```

**How many of the 8 planted features does it recover** (cosine at least 0.8 with some learned row)? Predict the median count across seeds 3 to 7.

| a | b | c | d | e |
|---|---|---|---|---|
| 0 or 1 | 2 or 3 | 4 or 5 | 6 | 7 or 8 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Noisier activations &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 10 points

**From the lesson.** In Part 3 you measured how consistently each variant finds the same dictionary across five seeds, at noise 0.01.

**This question changes.** The noise: ten times larger. Everything else, including the five seeds and the width, stays.

```diff
- train = sample_planted_batch(dictionary, n_examples=4096, seed=2)
+ train = sample_planted_batch(dictionary, n_examples=4096, noise_std=0.1, seed=2)
```

**Rank the five variants by cross-seed consistency, lowest to highest**, writing runs as e.g. `D < C < A = B`, with `=` for two within 0.03 of each other. The runs are **A** ReLU-L1, **B** TopK, **C** BatchTopK, **D** Gated and **E** JumpReLU.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. More features than the SAE has latents &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 3 you counted the planted features that ReLU-L1 recovers when it has one latent per feature (8 in 8).

**This question changes.** There are now 12 planted features in the same 6 dimensions, and the SAE is still width 8.

```diff
- dictionary = make_planted_dictionary(n_features=8, d_model=6, seed=1)
+ dictionary = make_planted_dictionary(n_features=12, d_model=6, seed=1)   # the SAE keeps d_sae=8
```

**What fraction of the 12 planted features does ReLU-L1 recover?** Use the median count across seeds 3 to 7, divided by 12.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.50 | 0.50 to 0.70 | 0.70 to 0.875 | 0.875 to 0.96 | 0.96 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A stronger L1 penalty on GPT-2 &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** In Part 5 you trained a ReLU-L1 SAE on GPT-2's layer-6 residual stream with a coefficient of 0.0045, and measured its loss recovered at the $L_0$ it reached.

**This question changes.** The coefficient: doubled.

```diff
- "relu_l1": dict(coefficient=0.0045),
+ "relu_l1": dict(coefficient=0.009),
```

**What fraction of GPT-2's loss does the new SAE recover?** Predict the mean over seeds 0 and 1.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.60 | 0.60 to 0.70 | 0.70 to 0.80 | 0.80 to 0.90 | 0.90 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A different layer &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 5, at layer 6 and $L_0$ about 32, you compared TopK and BatchTopK (both with $k = 32$) on loss recovered.

**This question changes.** The layer: the residual stream entering layer 2, much earlier in the model. Both SAEs are trained again on it, with the same settings.

```diff
- HOOK = "blocks.6.hook_resid_pre"
+ HOOK = "blocks.2.hook_resid_pre"
```

**At layer 2, what is the gap in loss recovered, in percentage points?**
For each of seeds 0 and 1, subtract TopK's fraction from BatchTopK's and multiply by 100. Predict the mean of the two gaps.
For scale, the layer-6 results give about $100(0.982 - 0.976) = 0.6$ percentage points.

| a | b | c | d | e |
|---|---|---|---|---|
| below -0.5 | -0.5 to -0.1 | -0.1 to 0.1 | 0.1 to 0.5 | 0.5 or more |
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
from quiz import Interval, Quiz, Ranking

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # e.g. "D < C < A = B", from lowest to highest
    "Q3": "",
    "Q4": "",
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
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

quiz = Quiz({
    "Q1": Interval("b", points=3),
    "Q2": Ranking("D < E = C < B < A"),
    "Q3": Interval("c", points=4),
    "Q4": Interval("d", points=5),
    "Q5": Interval("e", points=4),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: TopK with k = 1</summary>

TopK with `k=1` recovers **2, 1, 2, 4 and 6** of the 8 planted features over seeds 3 to 7 (median 2); with `k=2` and seed 3 it recovered 6.

**Answer: b.**

**The mental model.** The true code has 1.2 features on per example, but about a third of examples ($1 - 0.85^8 - 8 \times 0.15 \times 0.85^7$) have two or more.
With one latent per example, those examples can only be reconstructed by a decoder row that points at the *sum* of two features, so rows are pulled towards pairs instead of single features.
Part 2's `k=2` is just enough for most examples, and `k=1` isn't, which is what the Try it table in Part 3 also showed (TopK, `k = 1`: 2 recovered).

If you chose d, you may have carried over the 6 features recovered at the larger budget. One seed did recover 6, but three of the five seeds recovered at most 2. If you chose a, only one seed fell that low.
</details>

<details>
<summary>Reveal - Q2: noisier activations</summary>

At noise 0.1, the cross-seed consistency is **ReLU-L1 0.964, TopK 0.909, BatchTopK 0.861, JumpReLU 0.856 and Gated 0.766** (at noise 0.01 in Part 3: 0.893, 0.906, 0.823, 0.848 and 0.826).

**Answer: D < E = C < B < A** (Gated lowest; JumpReLU and BatchTopK tied, 0.005 apart; then TopK, then ReLU-L1).

**The mental model.** Part 3 told you that Gated and BatchTopK, the variants with the lowest error, were the least reproducible, and that ReLU-L1 and TopK were the most. That ordering survives ten times more noise: Gated is still last.
ReLU-L1 gets *more* consistent with noise (0.89 to 0.96), and Gated less (0.83 to 0.77). We haven't isolated why. A plausible reading is that the L1 penalty, which shrinks small coefficients, is the variant least tempted to spend a latent on fitting noise.
Ten pairs make up the 10 points: you earn one for every pair you ordered right.

If you ranked by the toy's error ordering, you got the ranking close to reversed. If you expected noise to make every variant equally inconsistent, the gap between the highest and lowest grew from 0.08 to 0.20.
</details>

<details>
<summary>Reveal - Q3: more features than latents</summary>

ReLU-L1 recovers **10, 8, 10, 11 and 9** of the 12 planted features over seeds 3 to 7 (median 10, a fraction of 0.833).

**Answer: c.**

**The mental model.** A width-8 SAE has only 8 decoder rows, so you might expect at most 8 of 12 (0.67).
But recovery counts *true* directions with a learned row within a cosine of 0.8, and in 6 dimensions 12 directions crowd each other (in the 8-feature dictionary the largest cosine between two directions is already 0.79).
One learned row can be within 0.8 of two planted directions at once. This is the counting rule of Part 3 at work: it doesn't penalise one row covering two features on the true side, and the duplicate fraction would show the other side.

If you chose b, you applied the cap of 8 rows without noticing that a row can serve two features. If you chose d or e, you expected the overlap to be larger still: the runs recovered 8 to 11 of the 12, and none recovered every feature.
</details>

<details>
<summary>Reveal - Q4: a stronger L1 penalty on GPT-2</summary>

With the coefficient doubled to 0.009, ReLU-L1's $L_0$ falls from 24.5 to **11.2 and 11.1** (two seeds) and its loss recovered from 0.921 to **0.844 and 0.844**.

**Answer: d.**

**The mental model.** Part 5's frontier says that fewer features on means less loss recovered, and the untrained control (0.65 at $L_0$ = 32) tells you the scale you are falling down: from the top third, towards 0.65 and below.
Halving $L_0$ costs about 0.08 of the loss here. The penalty is not a free lunch, but at this size it isn't a collapse either.

If you chose e, you expected the doubled penalty to cost at most about two percentage points of loss recovered. If you chose b, you put the trained SAE near the untrained control at 0.65.
</details>

<details>
<summary>Reveal - Q5: a different layer</summary>

At layer 2, TopK recovers **0.9832 and 0.9841** of the loss (two seeds, $L_0$ 32.0) and BatchTopK **0.9902 and 0.9910** ($L_0$ 32.8 and 32.9).

**Answer: e.** Using the displayed fractions, seed 0 gives $100(0.9902 - 0.9832) = 0.70$ percentage points and seed 1 gives $100(0.9910 - 0.9841) = 0.69$. The mean is about 0.7 percentage points.

**The mental model.** BatchTopK can give more features to hard tokens and fewer to easy ones. The advantage at layer 2 is close to the 0.6 percentage points you saw at layer 6.
The two methods target the same budget, but BatchTopK uses about 2.5% more features at inference here. That extra capacity could explain some of the gap.

If you chose c, you expected nearly a tie. If you chose d, you expected a smaller gain than at layer 6. Both layer-2 runs still clear half a percentage point.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q1 is the cheapest: it takes a second per seed.

```python
for seed in range(3, 8):
    sae = train_toy_sae("topk", train, k=1, seed=seed)
    print(seed, dictionary_recovery(sae.W_dec.detach(), dictionary)[0])
```

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reruns all the key runs and draws the figure below. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right

QUIZ_SEEDS = [3, 4, 5, 6, 7]


def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


# Q1: TopK with k = 1
q1_counts = [dictionary_recovery(train_toy_sae("topk", train, k=1, seed=s).W_dec.detach(), dictionary)[0] for s in QUIZ_SEEDS]
q1_value = float(np.median(q1_counts))
print(f"Q1: TopK k=1 recovers {q1_counts} of 8 features over seeds {QUIZ_SEEDS}; median {q1_value:.0f} (k=2, seed 3: {toy_runs['topk'][0]['recovered']:.0f})")

# Q2: noise 0.1, cross-seed consistency of the five variants
noisy_train = sample_planted_batch(dictionary, n_examples=4096, noise_std=0.1, seed=2)
q2_values = {}
for variant, letter in zip(utils.VARIANTS, "ABCDE"):
    q2_values[letter] = cross_seed_consistency([train_toy_sae(variant, noisy_train, seed=s).W_dec.detach() for s in QUIZ_SEEDS])
print("Q2: cross-seed consistency at noise 0.1:", {f"{letter} {utils.LABELS[v]}": round(q2_values[letter], 3) for v, letter in zip(utils.VARIANTS, "ABCDE")})
print("    at noise 0.01 (Part 3):", {utils.LABELS[v]: round(c, 3) for v, c in consistency.items()})

# Q3: 12 planted features, width 8
dictionary12 = make_planted_dictionary(n_features=12, d_model=D_MODEL, seed=1)
train12 = sample_planted_batch(dictionary12, n_examples=4096, seed=2)
q3_counts = [dictionary_recovery(train_toy_sae("relu_l1", train12, seed=s).W_dec.detach(), dictionary12)[0] for s in QUIZ_SEEDS]
q3_value = float(np.median(q3_counts)) / 12
print(f"Q3: ReLU-L1 recovers {q3_counts} of 12 over seeds {QUIZ_SEEDS}; median fraction {q3_value:.3f} (a width-8 SAE has only 8 rows)")

# Q4: doubled L1 coefficient on GPT-2, two seeds
q4_results = [evaluate_real_sae(train_real_sae("relu_l1", x_train, coefficient=0.009, seed=s), eval_tokens, x_eval, HOOK, SCALE) for s in (0, 1)]
q4_value = float(np.mean([r["recovered"] for r in q4_results]))
print(f"Q4: coefficient 0.009: L0 {[round(r['l0'], 1) for r in q4_results]}, loss recovered {[
        round(r['recovered'], 3) for r in q4_results
    ]} (coefficient 0.0045: {real_results['relu_l1']['recovered']:.3f} at L0 {real_results['relu_l1']['l0']:.1f})")

# Q5: layer 2, TopK against BatchTopK, two seeds
HOOK2 = "blocks.2.hook_resid_pre"
acts2_train, acts2_eval = collect_activations(gpt2, train_tokens, HOOK2), collect_activations(gpt2, eval_tokens, HOOK2)
SCALE2 = acts2_train.shape[1] ** 0.5 / acts2_train.norm(dim=-1).mean().item()
x2_train, x2_eval = acts2_train * SCALE2, acts2_eval * SCALE2
q5 = {variant: [evaluate_real_sae(train_real_sae(variant, x2_train, k=32, seed=s), eval_tokens, x2_eval, HOOK2, SCALE2) for s in (0, 1)] for variant in ("topk", "batchtopk")}
for variant, results in q5.items():
    print(f"Q5: layer 2, {utils.LABELS[variant]} (k=32): L0 {[round(r['l0'], 1) for r in results]}, loss recovered {[round(r['recovered'], 4) for r in results]}")
q5_gaps = [100 * (b["recovered"] - a["recovered"]) for a, b in zip(q5["topk"], q5["batchtopk"], strict=True)]
q5_value = sum(q5_gaps) / len(q5_gaps)

utils.plot_quiz_runs(
    q1={"k = 2": toy_runs["topk"][0]["recovered"], "k = 1 (median)": q1_value},
    q2={v: q2_values[letter] for v, letter in zip(utils.VARIANTS, "ABCDE")},
    q3={"8 features": float(np.median([r["recovered"] for r in toy_runs["relu_l1"][:5]])) / 8, "12 features": q3_value},
    q4={"coefficient 0.0045": real_results["relu_l1"]["recovered"], "coefficient 0.009": q4_value},
    q5={"TopK": float(np.mean([r["recovered"] for r in q5["topk"]])), "BatchTopK": float(np.mean([r["recovered"] for r in q5["batchtopk"]]))},
)

# The written key must match what these runs produced.
EDGES = {"Q1": [1.5, 3.5, 5.5, 6.5], "Q3": [0.50, 0.70, 0.875, 0.96], "Q4": [0.60, 0.70, 0.80, 0.90], "Q5": [-0.5, -0.1, 0.1, 0.5]}
measured = {"Q1": q1_value, "Q3": q3_value, "Q4": q4_value, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert Ranking.from_values(q2_values, eps=0.03).key_text == quiz.questions["Q2"].key_text, f"Q2: the key says {quiz.questions['Q2'].key_text}, the runs say {Ranking.from_values(q2_values, eps=0.03).key_text}"
assert all(interval_of(gap, EDGES["Q5"]) == quiz.questions["Q5"].key for gap in q5_gaps), "Q5: check the gap for each seed"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
if device.type == "cuda":
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GB")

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

One panel per question. **Q1:** features recovered (of 8) by TopK with `k = 2` in the seed-3 run of Part 3 (6) and the median over five seeds with `k = 1` (2). **Q2:** cross-seed consistency of each variant at noise 0.1: from 0.77 (Gated) to 0.96 (ReLU-L1).
**Q3:** the fraction of planted features ReLU-L1 recovers, with 8 features (0.88) and with 12 (0.83): more features than latents costs little by this count. **Q4:** loss recovered on GPT-2, 0.921 at coefficient 0.0045 and 0.844 at 0.009.
**Q5:** at layer 2, the mean loss recovered by TopK (0.984) and BatchTopK (0.991). Subtract the heights and multiply by 100 to read the gap in percentage points.
</details>

## What this quiz tested

- **The budget of a TopK SAE must match the data** (Q1). When more than one feature is on, `k = 1` can't recover single features.
- **The reconstruction-recovery gap is not a fluke of low noise** (Q2). The variants that reconstruct best are the least reproducible at either noise level.
- **Recovery counts true directions, so it can exceed the number of latents** (Q3).
- **Frontiers fall as $L_0$ falls** (Q4), and the untrained control tells you how far there is to fall.
- **An edge for BatchTopK is not specific to one layer** (Q5), though the extra budget it takes may be part of it.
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
## Directions without training: kurtosis and FastICA

An SAE trains for hours to find directions along which the activations are *sparse*: usually near zero, sometimes large. Is there a cheaper way to spot such a direction? Project the activations onto it and look at the shape of the distribution.
A feature that's rarely on gives a distribution with a spike at zero and a long tail. **Excess kurtosis** is the fourth central moment divided by the squared variance, minus 3. A Gaussian scores 0, a uniform distribution $-1.2$ and a Laplace distribution 3.
For a feature that's on at a fixed positive strength with probability $p$ and zero otherwise, excess kurtosis is $1/(p(1-p))-6$. That's about 95.01 at $p=0.01$.
FastICA, a classical method, looks for directions that maximise exactly this kind of non-Gaussianity, with no training loop.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `excess_kurtosis`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `excess_kurtosis(x)`, which takes a tensor of shape `(n, d)` and returns the excess kurtosis of each of the `d` columns: $\mathbb{E}[(x - \mu)^4] / \sigma^4 - 3$, with $\sigma^2$ the (biased) variance.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def excess_kurtosis(x: Float[Tensor, "n d"]) -> Float[Tensor, " d"]:
    """Fisher (excess) kurtosis of each column."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    centered = x - x.mean(0)
    return centered.pow(4).mean(0) / centered.pow(2).mean(0).pow(2) - 3
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_excess_kurtosis(excess_kurtosis)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Centre each column first. The fourth moment is `centered.pow(4).mean(0)` and the variance is `centered.pow(2).mean(0)`.
</details>

Now two measurements. **First**, on GPT-2: project the held-out layer-6 activations (centred) onto each of the 6,144 decoder directions of the TopK SAE from Part 5, and onto 6,144 random unit directions, and compare the kurtosis of the two sets.
**Second**, on the planted toy: run FastICA on the training activations and count how many planted directions its components recover. The toy has 8 sources in 6 dimensions, and ICA can find at most as many components as there are dimensions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

import warnings

from sklearn.decomposition import FastICA

with t.no_grad():
    centered = x_eval - x_eval.mean(0)
    sae_directions = real_saes["topk"].W_dec.detach()
    random_directions = F.normalize(t.randn(sae_directions.shape, generator=t.Generator().manual_seed(0)).to(device), dim=-1)
    kurtosis_sae = excess_kurtosis(centered @ sae_directions.T).cpu()
    kurtosis_random = excess_kurtosis(centered @ random_directions.T).cpu()
print(f"GPT-2 layer 6: median excess kurtosis of the projections: TopK SAE directions {kurtosis_sae.median():.1f}, random directions {kurtosis_random.median():.1f}")
print(f"  SAE directions with kurtosis above the largest random one ({kurtosis_random.max():.1f}): {(kurtosis_sae > kurtosis_random.max()).float().mean():.0%}")

fig, ax = plt.subplots(figsize=(8, 4))
bins = np.linspace(-2, float(kurtosis_sae.quantile(0.99)), 70)
ax.hist(kurtosis_random.numpy(), bins=bins, alpha=0.6, color="grey", label="random directions")
ax.hist(kurtosis_sae.clamp(max=float(bins[-1])).numpy(), bins=bins, alpha=0.6, color=utils.COLORS["topk"], label="TopK decoder directions")
ax.set_xlabel("excess kurtosis of the projected activations (clipped at the 99th percentile of the SAE's)")
ax.set_ylabel("number of directions")
ax.set_title("Sparse directions have heavy tails")
ax.legend()
plt.tight_layout()
plt.show()

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ica = FastICA(n_components=D_MODEL, whiten="unit-variance", random_state=0, max_iter=2000).fit(train.activations.numpy())
ica_directions = t.tensor(ica.mixing_.T, dtype=t.float32)  # one row per component (the sign of an ICA component is arbitrary)
ica_recovered = dictionary_recovery(t.cat([ica_directions, -ica_directions]), dictionary)[0]
print(f"planted toy: FastICA ({D_MODEL} components) recovers {ica_recovered:.0f} of 8 planted directions; ReLU-L1 SAE (seed 3) recovers {toy_runs['relu_l1'][0]['recovered']:.0f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/kurtosis.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Projected onto the TopK SAE's decoder directions, the layer-6 activations have a median excess kurtosis of 3.2; onto random directions, 0.3.
80% of the SAE's directions have a kurtosis above the largest random one (1.4): a trained dictionary finds directions with heavier tails than chance does, which is what "sparse" looks like from outside.
It is only a hint, and not the whole story: one in five of the SAE's directions don't clear the random maximum. FastICA, with no training loop, recovers 5 of the 8 planted directions on the toy, against 7 for the ReLU-L1 SAE of the same run.
It can't recover more than 6, because it finds at most as many components as there are dimensions, and the toy has 8 features in 6 dimensions: the situation where an SAE has an advantage.
</details>

## Anomaly hunting

Find one run where a tempting single metric gives the wrong conclusion. Good targets, all of them a change to a call you've already made:

- Increase `noise_std` in `sample_planted_batch` until held-out AUC drops before reconstruction does.
- Increase the sparsity coefficient until recovery improves and then collapses into dead features.
- Plant 12 features in 6 dimensions with an SAE of width 12, and look for duplicated rows (`dictionary_recovery` reports them).
- Correlate two planted supports (make feature 1 appear only when feature 0 does) and test whether one learned feature absorbs both.
- Train the same variant on GPT-2 with a different seed and see whether its loss recovered moves by more than the gaps in the frontier.

Record the seed and everything you changed. A negative result is a result when it tells you which claim failed.

## What this lesson doesn't show

- **The budgets differ.** TopK caps the number of active features per example. BatchTopK pools the training budget and uses a threshold at inference. The other objectives use different penalties.
  Our target of 32 active features on GPT-2 yielded averages from 24.5 to 33.2. To compare variants at matched sparsity, try several settings per variant and compare their curves where they overlap.
- **One layer of one model, one seed on GPT-2.** The quiz looks at a second layer, and at a second seed. Neither makes a ranking of variants general.
- **A toy with independent, linear features.** Real features are correlated, hierarchical and not equally common, and we have only the planted case to check recovery against. How the variants compare on real features is not something this lesson measures.
- **Loss recovered is not interpretability.** An SAE can keep nearly all of GPT-2's loss with features nobody can name. Checking what the features mean is the work of the next lessons.
- **Recovery's threshold.** "Cosine at least 0.8" is a transparent choice, not a universal one. With 12 directions in 6 dimensions, a single learned row can be that close to two planted ones at once.
- **Causal effect on a planted projection** is not steering a language model.

## Reading

- [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html): the toy this lesson's planted data comes from.
- [Improving Dictionary Learning with Gated Sparse Autoencoders](https://arxiv.org/abs/2404.16014) and [Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders](https://arxiv.org/abs/2407.14435): the two variants we gave you.
- [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093): TopK SAEs, and loss recovered as a measure.
- [BatchTopK Sparse Autoencoders](https://arxiv.org/abs/2412.06410): the variant you implemented.
- [Beyond SAEs](https://arxiv.org/abs/2610.23801v1): the cross-seed consistency check we used, with a comparison against per-sample coding.
- [Non-Gaussianity Reveals Interpretable Directions in ...](https://arxiv.org/abs/2606.11722): the kurtosis and FastICA idea of the exercise above.
- [Neural Networks Are Already Clean](https://already-clean.goodfire.com/): the counter-claim, that neurons are mostly clean already. Nothing in this lesson tests it; read it before you decide an SAE was needed.
'''
