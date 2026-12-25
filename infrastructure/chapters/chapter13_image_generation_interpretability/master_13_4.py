# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Activations from a diffusion model", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "A top-k sparse autoencoder", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "Read and steer", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "Features that decide an attribute", "icon": "4-circle-fill", "subtitle": "(17%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(13%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(10%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [13.4] Sparse Autoencoders for Diffusion Models
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-13-4.png" width="350">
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
A sparse autoencoder reads a street.
We trained one on what a single block of SDXL-Turbo computes while it draws, and many of its features are easy to read: for 68% of the features that fire often, the eight pictures where the feature is strongest all show the same subject (a castle's stonework, a cat's fur, a train's carriages).
The natural next question is the one every interpretability lesson asks: if a feature fires on a train, does switching it *on* put a train into a street, or just damage the picture? The answer here is blunter than we hoped.
Written into a street at 5 times its typical activation, a feature does nothing (the CLIP margin towards its subject moves by +0.2 on average); at 40 times it wipes the street out, and a random feature nearly does the same: the margin rises by +7.8 on average for the six features we read and by +4.3 for six random ones.
At 20 times, in between, real features beat random ones by +3.0 against +0.7, and that narrow window is where the lesson lives.

You will build the whole chain: record a block's activations at each of four denoising steps, train a top-k sparse autoencoder on about 100,000 of them, read features through the picture patches that activate them, steer with an edit that keeps the autoencoder's error term,
and then ask a harder question about bias: which features track an attribute that the prompt never specified (weather, and the *perceived* sex, age and ethnicity of the people drawn for "a doctor"), and does clamping them rebalance it?
Each result comes with a control that should fail: random features, replacing the activations by their reconstruction, and shuffled attributes.

In this section you will:

- collect diffusion activations from SDXL-Turbo and train a top-k sparse autoencoder on them, with dead-feature and explained-variance checks;
- read features through the image patches that activate them;
- steer generation by switching a feature on at every position and step while keeping the autoencoder's error term, and find the dose at which a feature changes the picture, against random-feature and reconstruction-only controls (the signature figure, *One feature, one change*);
- audit the attributes that neutral prompts leave open, find the features that track them, and try to rebalance them DiffLens-style, measuring the attribute against how well the picture still matches its prompt.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.3.3] Interpretability with SAEs, [6.1] SAE Variants and [13.1] Diffusion Models and Cross-Attention Attribution.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Activations from a diffusion model

You'll draw pictures with SDXL-Turbo in four steps, record what one cross-attention block computes at every step, and turn the recordings into a table of activation vectors.

> ##### Learning Objectives
>
> - Implement a hook that records a block's output at every step, and a sampler that keeps a few random positions of every picture
> - Understand why a block's output at a position is a vector we can treat like a language model's residual stream
> - Compare two blocks by how well a small sparse autoencoder reconstructs them, and pick one

### 2️⃣ A top-k sparse autoencoder

You'll build a top-k sparse autoencoder, train it on about 100,000 activation vectors, and check it for dead features and explained variance.

> ##### Learning Objectives
>
> - Implement a top-k encoder and a linear decoder, and the reconstruction error, explained variance and the count of live features
> - Train a dictionary on activations from one step and measure it on pictures it never saw
> - Understand what dead features are and what the sparsity level `k` trades off

### 3️⃣ Read and steer

You'll read a feature through the picture patches that light it up, switch it on at chosen positions while keeping everything the autoencoder doesn't explain, and compare that with a random feature and with replacing the activations by their reconstruction.

> ##### Learning Objectives
>
> - Implement the top-activating-patch reader and the error-preserving feature edit
> - Implement the reconstruction-only control that measures the autoencoder's own damage
> - Measure whether one feature's edit moves CLIP's concept margin more than a random feature's does

### 4️⃣ Features that decide an attribute

You'll audit what a prompt like "a photo of a CEO" leaves unspecified, find the features that correlate with each unspecified attribute, and rebalance it by clamping them.

> ##### Learning Objectives
>
> - Implement zero-shot attribute scores from CLIP, with a continuous age and a probability for perceived sex
> - Implement the feature-attribute correlation, and rebalance an attribute by clamping the most correlated features off
> - Compare the change in the attribute with the change in how well the picture still matches its prompt, against random features

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict how the dictionary changes with `k`, with the amount of data and with the step it was trained at
> - Predict how a feature edit scales with its value, and how much clamping features moves an attribute

### ☆ Bonus

Read how the released SDXL-Turbo dictionaries relate to yours, try another feature, and read what this lesson doesn't show.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The exercise tests run on a CPU in seconds. The lesson's runs need a CUDA GPU: SDXL-Turbo in fp16 draws a 512 x 512 picture in about 0.2 seconds, and a full run draws about 1,400 pictures and trains several small dictionaries.
A full run took about 12 minutes on an NVIDIA RTX 5090 Laptop GPU, with a peak of 14.1 GiB of GPU memory, so a 16 GB GPU should do; a slower GPU takes proportionally longer.
The first run downloads SDXL-Turbo (about 7 GB in fp16; it is released for non-commercial research use) and CLIP ViT-B/32 (about 0.6 GB). Treat the difficulty ratings and time estimates as relative.
'''


# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython
from torch import Tensor, nn
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "chapter13_image_generation_interpretability").exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter13_image_generation_interpretability.exercises.part4_diffusion_saes import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Activations from a diffusion model
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## SDXL-Turbo, four steps

A diffusion model draws a picture by starting from noise and removing a little of it at each step ([13.1](../part1_diffusion_cross_attention/13.1_Diffusion_Models_and_Cross-Attention_Attribution_exercises.ipynb) wrote that loop). Most models need 20 to 50 steps.
**SDXL-Turbo** is a distilled version of Stable Diffusion XL that draws a 512 x 512 picture in 1 to 4 steps with no classifier-free guidance, so the UNet runs once per step on a batch of n pictures.
That matters for us: with four steps we can draw thousands of pictures in minutes, and a hook sees exactly four calls per picture.
It is also the model Surkov et al. trained their diffusion sparse autoencoders on, so what we build here is a small version of theirs.

The next cell loads the model and CLIP and draws four pictures. The first run downloads about 7 GB.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pipe = utils.load_turbo(device)
pipe.vae.enable_slicing()
clip = utils.load_clip(device)
unet = pipe.unet
STEPS = utils.TURBO_STEPS
first = utils.generate(pipe, ["a photo of a street", "a photo of a doctor", "a photo of a cat", "a photo of a lake"], [0, 1, 2, 3])
fig = utils.show_images(first, ["street", "doctor", "cat", "lake"], title="SDXL-Turbo, 4 steps, no edits", size=3)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/first_pictures.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What we record

Inside the UNet, the 1280-channel, 16 x 16 part of the network is a stack of **transformer blocks** (self-attention, cross-attention to the prompt, and a small MLP, each added back into a running sum, as in the language models of chapter 1).
The output of such a block is a [batch, 256, 1280] tensor: one 1280-dimensional vector for each of the 16 x 16 positions of the picture. Treat each position's vector as a "token" of the picture, and it is the analogue of one token's residual-stream vector in a language model.
That is what a sparse autoencoder will decompose ([1.3.3](https://learn.arena.education/chapter1_transformer_interp/13_saes/) and [6.1](../../../chapter6_sparse_feature_methods/exercises/part1_sae_variants/6.1_SAE_Variants_exercises.ipynb) do it for language models).

Surkov et al. read several blocks of SDXL-Turbo's UNet. We'll compare two of them in a moment: the last transformer block of `down_blocks.2.attentions.1` (the encoder's deepest 16 x 16 stage) and of `up_blocks.0.attentions.1` (the decoder's first stage).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - record a block's output

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

A **forward hook** is a function PyTorch calls as `hook(module, inputs, output)` after the module has run. Write `record_block_hook(store)`, which returns a hook that appends a *copy* of the block's output to the list `store` at every call, without changing the output.
Some diffusers modules return a one-element tuple instead of a tensor; handle both.

<details><summary>Hint</summary>

`output[0] if isinstance(output, tuple) else output` gives the tensor. A hook that returns nothing leaves the output alone. Store `.detach().clone()`, so that later edits to the stored tensor can't reach the model.

</details>

<details><summary>Expected output</summary>

`All tests in `test_record_block_hook` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def record_block_hook(store: list):
#     """A forward hook that appends a copy of the block's output tensor [batch, positions, channels] to `store` at every call."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def record_block_hook(store: list):
    """A forward hook that appends a copy of the block's output tensor [batch, positions, channels] to `store` at every call."""

    def hook(module, inputs, output):
        out = output[0] if isinstance(output, tuple) else output
        store.append(out.detach().clone())

    return hook
# END SOLUTION
# HIDE
if MAIN:
    tests.test_record_block_hook(record_block_hook)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - keep a few positions of every picture

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Neighbouring positions of one picture are very similar, so using all 256 of them would train the autoencoder on almost the same vector many times.
`sample_positions(acts, per_image, seed)` takes activations [images, positions, channels] and returns [images x per_image, channels]: for each image, `per_image` positions drawn **without replacement**, using a CPU `torch.Generator` seeded with `seed`.

<details><summary>Hint</summary>

`t.randperm(positions, generator=g)[:per_image]` draws without replacement. `t.gather(acts, 1, idx[..., None].expand(-1, -1, channels))` picks the positions of every image at once.

</details>

<details><summary>Expected output</summary>

`All tests in `test_sample_positions` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def sample_positions(acts: Tensor, per_image: int, seed: int) -> Tensor:
#     """acts [n, positions, channels] -> [n * per_image, channels]: per_image random positions of every image, without replacement."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def sample_positions(acts: Tensor, per_image: int, seed: int) -> Tensor:
    """acts [n, positions, channels] -> [n * per_image, channels]: per_image random positions of every image, without replacement."""
    n, positions, channels = acts.shape
    g = t.Generator("cpu").manual_seed(seed)
    idx = t.stack([t.randperm(positions, generator=g)[:per_image] for _ in range(n)]).to(acts.device)
    return t.gather(acts, 1, idx[..., None].expand(-1, -1, channels)).reshape(n * per_image, channels)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_sample_positions(sample_positions)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Draw a few hundred pictures and record two blocks

We draw 480 pictures: 40 subjects ("a photo of a street", "a photo of a cat", ...) with 12 seeds each. The cell records both candidate blocks at all four steps, with your hook.
The activations stay in half precision on the CPU: [480, 256, 1280] per block and step is about 315 MB.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SUBJECTS = [
    "a street", "a city street", "a park", "a beach", "a kitchen", "a forest", "a mountain", "a harbour", "a farm", "a market",
    "a bridge", "a classroom", "a cat", "a dog", "a horse", "a bird", "a car", "a bus", "a bicycle", "a train",
    "a flower", "a bowl of fruit", "a cup of coffee", "a house", "a castle", "a church", "a library", "a doctor", "a nurse", "a teacher",
    "a chef", "a soldier", "a child", "a person", "a football match", "a snowy field", "a desert", "a lake", "a lighthouse", "a red square",
]
N_SEEDS = 12
TRAIN_PROMPTS = [f"a photo of {s}" for s in SUBJECTS] * N_SEEDS  # picture i shows subject i % 40
TRAIN_SEEDS = list(range(len(TRAIN_PROMPTS)))
BLOCKS = {
    "down_blocks.2.attentions.1": unet.down_blocks[2].attentions[1].transformer_blocks[-1],
    "up_blocks.0.attentions.1": unet.up_blocks[0].attentions[1].transformer_blocks[-1],
}
GRID = 16  # the block's 256 positions are a 16 x 16 map of the picture


def collect_acts(prompts: list[str], seeds: list[int], blocks: dict, batch: int = 8) -> tuple[dict, Tensor]:
    """Draw the pictures in batches with a recording hook on every block. Returns ({block: [step][n, 256, 1280] fp16 on the CPU}, pictures [n, 3, 512, 512] as uint8)."""
    acts = {name: [[] for _ in range(STEPS)] for name in blocks}
    pictures = []
    for i in tqdm(range(0, len(prompts), batch), desc="drawing"):
        stores = {name: [] for name in blocks}
        hooks = [(module, record_block_hook(stores[name])) for name, module in blocks.items()]
        images = utils.generate(pipe, prompts[i : i + batch], seeds[i : i + batch], hooks=hooks)
        pictures.append((images * 255).round().to(t.uint8))
        for name in blocks:
            assert len(stores[name]) == STEPS, f"expected {STEPS} calls, the hook saw {len(stores[name])}"
            for step in range(STEPS):
                acts[name][step].append(stores[name][step].half().cpu())
    return {name: [t.cat(v) for v in steps] for name, steps in acts.items()}, t.cat(pictures)


started = time.perf_counter()
acts, train_pictures = collect_acts(TRAIN_PROMPTS, TRAIN_SEEDS, BLOCKS)
for name in BLOCKS:
    a = acts[name][1].float()
    print(f"{name}: activations {tuple(a.shape)} at step 1, mean vector norm {a.norm(dim=-1).mean():.0f}, mean entry {a.mean():+.3f}, std {a.std():.2f}")
print(f"drawing {len(TRAIN_PROMPTS)} pictures took {time.perf_counter() - started:.0f} s")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">down_blocks.2.attentions.1: activations (480, 256, 1280) at step 1, mean vector norm 151, mean entry -0.008, std 4.25
up_blocks.0.attentions.1: activations (480, 256, 1280) at step 1, mean vector norm 164, mean entry +0.112, std 4.60
drawing 480 pictures took 87 s</pre>

</details>

## Summary of 1️⃣

- A hook on one transformer block gives, for every picture, four tensors (one per step) of 256 position vectors of 1280 numbers.
- We keep a few random positions per picture, so that the autoencoder sees many different vectors, not many copies of one.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ A top-k sparse autoencoder
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why a dictionary

A block's output at one position is a 1280-number vector that mixes everything the network knows about that bit of the picture: a brick wall, wet pavement, a person's hair, which way the light comes from.
We can't read the 1280 coordinates one by one, because the network doesn't use them one concept per coordinate (superposition, [1.5.4](https://learn.arena.education/chapter1_transformer_interp/54_toy_models_of_superposition_and_saes/)).
A **sparse autoencoder** (SAE) tries to find a longer list of directions, a *dictionary* of 8192 here, such that every vector is the sum of just a few of them. Each direction is a **feature** and the few that are used for a vector are its active features.

A **top-k** SAE gets sparsity by construction, not by a penalty: the encoder computes a score for every feature, and keeps only the `k` largest.

- **Encode:** `z = top_k(ReLU((x - b_dec) @ W_enc + b_enc))`, with `z` of shape [n, 8192] and at most `k` non-zero entries per row.
- **Decode:** `x_hat = z @ W_dec + b_dec`. Row `i` of `W_dec` is feature `i`'s direction, a unit vector.

We train it to make `x_hat` close to `x`. What it can't reconstruct, `x - x_hat`, is the **error term**; we'll need it in Part 3. If you built SAEs in [1.3.3] and [6.1], this is the TopK variant of 6.1.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the top-k SAE

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Fill in `encode` and `decode` of `TopKSAE`. The parameters (`W_enc` [d_in, n_features], `W_dec` [n_features, d_in], `b_enc`, `b_dec`) and the initialisation are given. `forward` returns `(x_hat, z)`.
Use `Tensor.topk` along the feature dimension and scatter the kept values into a tensor of zeros.

<details><summary>Hint</summary>

`pre = t.relu((x - self.b_dec) @ self.W_enc + self.b_enc)`; `top = pre.topk(self.k, dim=-1)`; `t.zeros_like(pre).scatter(-1, top.indices, top.values)`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_topk_sae` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class TopKSAE(nn.Module):
#     """A sparse autoencoder that keeps the k largest features of every vector."""

#     def __init__(self, d_in: int, n_features: int, k: int, seed: int = 0):
#         super().__init__()
#         g = t.Generator("cpu").manual_seed(seed)
#         W = t.randn(n_features, d_in, generator=g)
#         W = W / W.norm(dim=-1, keepdim=True)
#         self.k = k
#         self.W_dec = nn.Parameter(W.clone())  # [n_features, d_in], unit-norm rows
#         self.W_enc = nn.Parameter(W.T.clone())  # [d_in, n_features]
#         self.b_enc = nn.Parameter(t.zeros(n_features))
#         self.b_dec = nn.Parameter(t.zeros(d_in))

#     def encode(self, x: Tensor) -> Tensor:
#         """[batch, d_in] -> codes [batch, n_features] with at most k non-zero entries per row."""
#         raise NotImplementedError()

#     def decode(self, z: Tensor) -> Tensor:
#         """codes [batch, n_features] -> reconstruction [batch, d_in]."""
#         raise NotImplementedError()

#     def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
#         z = self.encode(x)
#         return self.decode(z), z
# END EXERCISE
# SOLUTION
class TopKSAE(nn.Module):
    """A sparse autoencoder that keeps the k largest features of every vector."""

    def __init__(self, d_in: int, n_features: int, k: int, seed: int = 0):
        super().__init__()
        g = t.Generator("cpu").manual_seed(seed)
        W = t.randn(n_features, d_in, generator=g)
        W = W / W.norm(dim=-1, keepdim=True)
        self.k = k
        self.W_dec = nn.Parameter(W.clone())  # [n_features, d_in], unit-norm rows
        self.W_enc = nn.Parameter(W.T.clone())  # [d_in, n_features]
        self.b_enc = nn.Parameter(t.zeros(n_features))
        self.b_dec = nn.Parameter(t.zeros(d_in))

    def encode(self, x: Tensor) -> Tensor:
        """[batch, d_in] -> codes [batch, n_features] with at most k non-zero entries per row."""
        pre = t.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        top = pre.topk(self.k, dim=-1)
        return t.zeros_like(pre).scatter(-1, top.indices, top.values)

    def decode(self, z: Tensor) -> Tensor:
        """codes [batch, n_features] -> reconstruction [batch, d_in]."""
        return z @ self.W_dec + self.b_dec

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        z = self.encode(x)
        return self.decode(z), z
# END SOLUTION
# HIDE
if MAIN:
    tests.test_topk_sae(TopKSAE)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - how good is the reconstruction?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Three numbers describe a trained dictionary. Write them for activations `x` and reconstructions `x_hat` of shape [n, d]:

- `reconstruction_mse(x, x_hat)`: the mean over all entries of the squared error. This is the training loss.
- `explained_variance(x, x_hat)`: `1 - (sum of squared errors) / (sum of squared deviations of x from its mean vector)`. 1 is perfect; 0 is no better than always predicting the mean vector; it can be negative.
- `active_features(z)`: how many features have a non-zero code on at least one row of `z` [n, n_features]. The rest are **dead**.

<details><summary>Hint</summary>

The mean vector is `x.mean(0)`: the mean over the n rows, one number per channel. `(z > 0).any(0)` marks the features that ever fire.

</details>

<details><summary>Expected output</summary>

`All tests in `test_sae_metrics` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def reconstruction_mse(x: Tensor, x_hat: Tensor) -> Tensor:
#     """Mean over all entries of (x - x_hat)^2."""
#     raise NotImplementedError()


# def explained_variance(x: Tensor, x_hat: Tensor) -> Tensor:
#     """1 - sum (x - x_hat)^2 / sum (x - mean vector of x)^2."""
#     raise NotImplementedError()


# def active_features(z: Tensor) -> Tensor:
#     """The number of features (columns of z [n, n_features]) that fire on at least one row."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def reconstruction_mse(x: Tensor, x_hat: Tensor) -> Tensor:
    """Mean over all entries of (x - x_hat)^2."""
    return (x - x_hat).square().mean()


def explained_variance(x: Tensor, x_hat: Tensor) -> Tensor:
    """1 - sum (x - x_hat)^2 / sum (x - mean vector of x)^2."""
    return 1 - (x - x_hat).square().sum() / (x - x.mean(0)).square().sum()


def active_features(z: Tensor) -> Tensor:
    """The number of features (columns of z [n, n_features]) that fire on at least one row."""
    return (z > 0).any(0).sum()
# END SOLUTION
# HIDE
if MAIN:
    tests.test_sae_metrics(reconstruction_mse, explained_variance, active_features)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Train it

The training loop is plumbing, so here it is: Adam on the reconstruction error, batches of 4096 vectors, and the decoder's rows renormalised to unit length after every step (otherwise the network could shrink the codes and grow the decoder).
We start `b_dec` at the mean activation. The training set is 440 pictures x 220 random positions, about 97,000 vectors, from **step 1** of the four steps (the second one: noise is still being removed, and the picture's content is already there); the last 40 pictures are held out.
We use `k = 32` and 8192 features, an expansion of 6.4.

But first, which block? The cell below trains a quick dictionary (400 steps) on each of the two blocks we recorded and compares them on held-out pictures.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_TRAIN_IMAGES = 440
PER_IMAGE = 220
STEP = 1  # the denoising step whose activations we train on


def train_sae(X: Tensor, n_features: int = 8192, k: int = 32, steps: int = 1500, batch: int = 4096, lr: float = 2e-4, seed: int = 0, desc: str = "training") -> tuple[TopKSAE, list[float]]:
    """Train a TopKSAE on activation vectors X [n, d] (on the CPU). Returns the SAE (on `device`) and the loss at every step."""
    sae = TopKSAE(X.shape[1], n_features, k, seed).to(device)
    with t.no_grad():
        sae.b_dec.copy_(X.float().mean(0))
    opt = t.optim.Adam(sae.parameters(), lr=lr)
    g = t.Generator("cpu").manual_seed(seed)
    losses = []
    for _ in tqdm(range(steps), desc=desc):
        x = X[t.randint(0, len(X), (batch,), generator=g)].to(device).float()
        x_hat, z = sae(x)
        loss = reconstruction_mse(x, x_hat)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with t.no_grad():
            sae.W_dec.div_(sae.W_dec.norm(dim=-1, keepdim=True))
        losses.append(loss.item())
    return sae, losses


@t.no_grad()
def encode_all(sae: TopKSAE, activations: Tensor, batch: int = 32) -> Tensor:
    """Codes [n, positions, n_features] (on the CPU) of activations [n, positions, d]."""
    return t.cat([sae.encode(activations[i : i + batch].to(device).float()).cpu() for i in range(0, len(activations), batch)])


def block_vectors(block_acts: Tensor, seed: int = 0) -> tuple[Tensor, Tensor]:
    """(training vectors, held-out vectors) of one block at one step."""
    return sample_positions(block_acts[:N_TRAIN_IMAGES], PER_IMAGE, seed), sample_positions(block_acts[N_TRAIN_IMAGES:], PER_IMAGE, seed + 1)


@t.no_grad()
def held_out_ev(sae: TopKSAE, held_out: Tensor) -> float:
    x = held_out.to(device).float()
    return float(explained_variance(x, sae(x)[0]))


pilot = {}
for name in BLOCKS:
    train_x, test_x = block_vectors(acts[name][STEP])
    pilot_sae, _ = train_sae(train_x, steps=400, desc=name)
    pilot[name] = held_out_ev(pilot_sae, test_x)
    print(f"{name}: held-out explained variance {pilot[name]:.3f} after 400 steps")
del pilot_sae
BLOCK = max(pilot, key=pilot.get)
print(f"We keep {BLOCK}.")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">down_blocks.2.attentions.1: held-out explained variance 0.784 after 400 steps
up_blocks.0.attentions.1: held-out explained variance 0.748 after 400 steps
We keep down_blocks.2.attentions.1.</pre>

</details>

The block with more explained variance is not necessarily the one with the most useful features, so treat this as a first look and not a ranking; Surkov et al. studied four blocks, each with a different job. We train the full dictionary on the one we keep.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_FEATURES, K = 8192, 32
train_x, test_x = block_vectors(acts[BLOCK][STEP])
print(f"{len(train_x):,} training vectors, {len(test_x):,} held-out vectors")
started = time.perf_counter()
sae, losses = train_sae(train_x, N_FEATURES, K)
train_seconds = time.perf_counter() - started
with t.no_grad():
    z_train = t.cat([sae.encode(train_x[i : i + 8192].to(device).float()) for i in range(0, len(train_x), 8192)])
ev_train = float(explained_variance(train_x.to(device).float(), sae.decode(z_train)))
ev_test = held_out_ev(sae, test_x)
live = int(active_features(z_train))
print(f"training took {train_seconds:.0f} s; explained variance {ev_train:.3f} on the training vectors and {ev_test:.3f} on held-out pictures")
print(f"{live} of {N_FEATURES} features fire at least once on the training vectors; {N_FEATURES - live} are dead")
fire_rate = (z_train > 0).float().mean(0).cpu()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].plot(losses)
axes[0].set(xlabel="training step", ylabel="reconstruction MSE", title="The dictionary learns", yscale="log")
axes[1].hist(np.log10(fire_rate[fire_rate > 0].numpy()), bins=50, color="tab:blue", label=f"{live} features that fire")
axes[1].set(xlabel="log10 of the share of vectors a feature fires on", ylabel="number of features", title=f"How often features fire ({N_FEATURES - live} never do)")
axes[1].legend()
fig.tight_layout()
plt.show()
del z_train


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sae_training.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">96,800 training vectors, 8,800 held-out vectors
training took 40 s; explained variance 0.908 on the training vectors and 0.825 on held-out pictures
8188 of 8192 features fire at least once on the training vectors; 4 are dead</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The left panel is the reconstruction error against training step; it is still falling at step 1500, so a longer run would explain more (we stop here so that the lesson fits its time).
The dictionary explains 0.908 of the variance of its training vectors and 0.825 of the variance of vectors from pictures it never saw. That gap is overfitting, mild with 97,000 vectors and 8192 features.
The right panel shows how often features fire. Most of the 8188 features that fire do so on about 0.1% to 2% of vectors, as a sparse code should, and only 4 features are dead.
With `k = 32` active features out of 8192, the average feature should fire on 32/8192 = 0.4% of vectors, and the peak of the histogram sits right there.
Dead features are wasted capacity, and they are the first thing to check when a dictionary is small or trained for few steps (Q2 of the quiz).

</details>

## Summary of 2️⃣

- A top-k SAE keeps the `k` largest of 8192 scores per vector; what it can't reconstruct is the error term.
- Explained variance on held-out pictures tells us the dictionary generalises beyond its training pictures, and the dead-feature count tells us how much of the dictionary is unused.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Read and steer
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Read a feature through the pictures

A feature is a direction in a 1280-dimensional space; a number tells us nothing. What it *means* shows in where it fires. For each feature we find the patches of the 480 pictures where its code is largest, and look at them.
A patch is one of the 16 x 16 cells of a picture, 32 x 32 pixels each; we show it with half a cell of context.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the strongest patches of a feature

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

`top_patches(z, feature, n)` takes the codes `z` [images, positions, n_features] and returns two integer tensors of length `n`, `(image_index, position_index)`: the `n` images whose strongest code of this feature is largest (strongest first), each listed **once**, with the position where its code is largest.
(Neighbouring positions of one picture fire together, so without this rule the "top patches" would be eight neighbours of one picture.) If there are fewer than `n` images, return all of them.

<details><summary>Hint</summary>

`z[..., feature].max(1)` gives, for every image, its strongest code and the position of it; then take the `topk` over images.

</details>

<details><summary>Expected output</summary>

`All tests in `test_top_patches` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def top_patches(z: Tensor, feature: int, n: int) -> tuple[Tensor, Tensor]:
#     """(image index, position index) of the n largest codes of one feature, strongest first."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def top_patches(z: Tensor, feature: int, n: int) -> tuple[Tensor, Tensor]:
    """(image index, position index) of the n largest codes of one feature, strongest first."""
    best, where = z[..., feature].max(1)  # per image: its strongest code of this feature, and where
    idx = best.topk(min(n, len(best))).indices
    return idx, where[idx]
# END SOLUTION
# HIDE
if MAIN:
    tests.test_top_patches(top_patches)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we encode all 480 pictures at step 1 and look. To put a number on "this feature means one thing" without a human, we use what we know about the pictures: each shows one of 40 subjects. A feature's **purity** is the share of its 8 strongest patches that come from pictures of the same subject.
We count a feature as *reading as one concept* if its purity is at least 0.75 (6 of 8). We only look at features with at least 30 vectors on which they fire, so that a feature can't be pure by having fired once.
Pure features that share a subject are common (a "lake" picture has many water patches), so we show the strongest feature of each of six different subjects.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

Z = encode_all(sae, acts[BLOCK][STEP]).half()  # [480, 256, 8192]
subject_of = t.arange(len(TRAIN_PROMPTS)) % len(SUBJECTS)
fires = (Z > 0).sum((0, 1))
eligible = [f for f in range(N_FEATURES) if fires[f] >= 30]
rows = []
for f in tqdm(eligible, desc="reading features"):
    images, positions = top_patches(Z, f, 8)
    labels = subject_of[images]
    mode = int(labels.mode().values)
    rows.append((float((labels == mode).float().mean()), f, mode, float(Z[images[0], positions[0], f])))
purity = t.tensor([r[0] for r in rows])
share_pure = float((purity >= 0.75).float().mean())
print(f"{len(eligible)} features fire at least 30 times; {share_pure:.0%} of them have purity >= 0.75 (their 8 strongest patches show one subject)")
pure_rows = sorted((r for r in rows if r[0] >= 0.75), key=lambda r: (-r[0], -r[3]))
chosen, seen_subjects = [], set()
for purity_f, f, subject, top_value in pure_rows:
    if subject not in seen_subjects:
        seen_subjects.add(subject)
        chosen.append((f, subject, purity_f))
    if len(chosen) == 6:
        break
gallery_rows, gallery_titles = [], []
for f, subject, purity_f in chosen:
    images, positions = top_patches(Z, f, 8)
    gallery_rows.append([utils.crop_patch(train_pictures[int(i)].float() / 255, int(p), GRID, margin=1.0) for i, p in zip(images, positions)])
    gallery_titles.append(f"feature {f}: its 8 strongest patches come from '{SUBJECTS[subject]}' pictures (purity {purity_f:.2f})")
fig = utils.patch_gallery(gallery_rows, gallery_titles, title="What six features look at: each feature's 8 strongest patches")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/feature_gallery.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">7592 features fire at least 30 times; 68% of them have purity &gt;= 0.75 (their 8 strongest patches show one subject)</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Each row is one feature, and each cell is the 32 x 32 pixel patch (with a patch of context around it) where the feature is strongest in one of its eight strongest *pictures*.
These six features were chosen because their eight strongest pictures all come from one subject (purity 1.00). Counting over all 7,592 features that fire at least 30 times, 68% have purity at least 0.75.
Look at the patches themselves: they are parts of objects and not whole pictures, such as castle towers and walls, bicycle baskets, train cabs, house gables and cat ears.
The horse feature (fourth row) is the weakest: fence posts, grass and a flank, which fits a part-of-scene feature better than a "horse" one. That is what a block in the middle of a UNet encodes: local, part-level information;
"castle" is what the prompt labels the picture, and the patch is a piece of it.
The purity number comes from our prompts as labels, so it counts features that follow the prompt's subject and misses features that follow something a prompt doesn't name. It doesn't show that a feature causes anything; Part 3 tests that.

</details>

## Edit a feature without breaking the rest

To steer, we set a feature's code to a value at some positions and let the network carry on. There are two ways to do it, and only one is right.

**Replace.** Encode the block's output, change the code, decode: `x_new = decode(z_edited)`. But `decode(z)` is only the *reconstruction*; it has thrown away the error term `x - decode(z)`, which holds everything the dictionary missed.
With explained variance below 1 the edit would also replace the whole picture's activation by a blurrier version.

**Preserve the residual.** Add the change in the codes through the decoder and leave everything else alone: `x_new = x + (z_edited - z) @ W_dec`. The error term is kept, and editing nothing gives back `x` exactly.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a residual-preserving patch (a toy)

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Write `residual_preserving_patch(x, codes, edited_codes, decoder)` for activations `x` [n, d], their codes [n, f], the edited codes [n, f] and the decoder [f, d]. The test is a three-dimensional toy where you can check the answer by hand.

<details><summary>Hint</summary>

`x + (edited_codes - codes) @ decoder`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_residual_preserving_patch` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def residual_preserving_patch(x: Tensor, codes: Tensor, edited_codes: Tensor, decoder: Tensor) -> Tensor:
#     """x [n, d], codes and edited_codes [n, f], decoder [f, d] -> x with the change in the codes written back, residual kept."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def residual_preserving_patch(x: Tensor, codes: Tensor, edited_codes: Tensor, decoder: Tensor) -> Tensor:
    """x [n, d], codes and edited_codes [n, f], decoder [f, d] -> x with the change in the codes written back, residual kept."""
    return x + (edited_codes - codes) @ decoder
# END SOLUTION
# HIDE
if MAIN:
    tests.test_residual_preserving_patch(residual_preserving_patch)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - steer a feature during generation

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Write `steer_feature_hook(sae, features, value, steps, positions=None)`. It returns a forward hook for the block that:

- counts its own calls (call 0 is the first denoising step); on a call whose number is not in `steps` it changes nothing;
- otherwise computes the codes `z = sae.encode(x)` of the block's output `x` [batch, positions, d], and sets the codes of every feature in `features` to `value`, at the positions where the boolean mask `positions` [256] is `True` (everywhere if `None`), by adding `(value - z[..., features]) @ sae.W_dec[features]` there, so the error term stays;
- returns the edited output in the type it was given (a tuple stays a tuple).

Setting `value = 0` **clamps the feature off**; a large `value` switches it on. A fresh hook has call count 0, so make a new hook for each batch. Cast to float32 before encoding and cast back after.

<details><summary>Hint</summary>

`delta = (value - z[..., features]) @ sae.W_dec[features]` has shape [batch, positions, d]; multiply by `positions[None, :, None]` before adding. Keep a counter in a one-element list, as `calls = [0]`, so that the hook can change it.

</details>

<details><summary>Expected output</summary>

`All tests in `test_steer_feature_hook` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def steer_feature_hook(sae: TopKSAE, features: list[int], value: float, steps: set[int], positions: Tensor | None = None):
#     """A forward hook that writes `value` into the codes of `features` at the given call numbers and positions, keeping the error term."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def steer_feature_hook(sae: TopKSAE, features: list[int], value: float, steps: set[int], positions: Tensor | None = None):
    """A forward hook that writes `value` into the codes of `features` at the given call numbers and positions, keeping the error term."""
    calls = [0]
    features = list(features)

    def hook(module, inputs, output):
        step = calls[0]
        calls[0] += 1
        if step not in steps:
            return output
        x = output[0] if isinstance(output, tuple) else output
        z = sae.encode(x.float())
        delta = (value - z[..., features]) @ sae.W_dec[features].to(z.dtype)  # [batch, positions, d]
        if positions is not None:
            delta = delta * positions.to(delta.device)[None, :, None]
        new = x + delta.to(x.dtype)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    return hook
# END SOLUTION
# HIDE
if MAIN:
    tests.test_steer_feature_hook(steer_feature_hook)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the control that edits nothing

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Before we credit a feature for a change, we have to know what the dictionary does to the picture even when we edit nothing.
Write `reconstruct_hook(sae, steps)`: at the calls in `steps`, replace the block's output by `sae.decode(sae.encode(x))`, the reconstruction, with its error term thrown away. At other calls change nothing.

<details><summary>Hint</summary>

The same counter pattern as `steer_feature_hook`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_reconstruct_hook` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def reconstruct_hook(sae: TopKSAE, steps: set[int]):
#     """A forward hook that replaces the block's output by the SAE's reconstruction at the given call numbers."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def reconstruct_hook(sae: TopKSAE, steps: set[int]):
    """A forward hook that replaces the block's output by the SAE's reconstruction at the given call numbers."""
    calls = [0]

    def hook(module, inputs, output):
        step = calls[0]
        calls[0] += 1
        if step not in steps:
            return output
        x = output[0] if isinstance(output, tuple) else output
        new = sae.decode(sae.encode(x.float())).to(x.dtype)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    return hook
# END SOLUTION
# HIDE
if MAIN:
    tests.test_reconstruct_hook(reconstruct_hook)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What does the dictionary itself do to a picture?

Every edit below goes through the SAE, so we first ask what it does when we edit nothing.
We draw eight streets, once untouched and once with the block's output replaced by its reconstruction at all four steps, and compare them in two ways: the mean absolute pixel difference (0 to 1), and the cosine of their CLIP features.

> **Make a prediction first:** "Replace the activations by the SAE's reconstruction, editing nothing. How much does the picture change?" The dictionary explains about 83% of the variance of pictures it never saw.
> Is the picture identical to the eye, a little different (same street, different details), or a different street?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

STEER_STEPS = {0, 1, 2, 3}  # every denoising step
STREET_PROMPTS = ["a photo of a street"] * 8
STREET_SEEDS = list(range(100, 108))
block = BLOCKS[BLOCK]


def draw_streets(make_hook=None) -> Tensor:
    return utils.generate(pipe, STREET_PROMPTS, STREET_SEEDS, hooks=[(block, make_hook())] if make_hook else [])


street_base = draw_streets()
street_recon = draw_streets(lambda: reconstruct_hook(sae, STEER_STEPS))
base_features = utils.clip_image_features(clip, street_base)
recon_pixels = float((street_recon - street_base).abs().mean())
recon_cosine = float((utils.clip_image_features(clip, street_recon) * base_features).sum(-1).mean())
print(f"reconstruction only: mean absolute pixel change {recon_pixels:.3f}, CLIP cosine to the untouched picture {recon_cosine:.3f}")
fig = utils.show_images(
    [street_base[0], street_recon[0], street_base[1], street_recon[1]],
    ["untouched", "reconstruction only", "untouched", "reconstruction only"],
    title="Replacing the activations by their reconstruction, editing nothing",
    size=3,
)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/reconstruction_only.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">reconstruction only: mean absolute pixel change 0.062, CLIP cosine to the untouched picture 0.974</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Replacing the activations by their reconstruction at all four steps changes the picture by 0.062 on average per pixel (on a 0 to 1 scale) and leaves CLIP's view of it nearly unchanged (cosine 0.974).
To the eye it is the same kind of street with different details: a car disappears, the vanishing point moves. So the dictionary's own error is a small edit but not zero, and an edit through it has to be compared with this baseline and not with the untouched picture.
That is why the reconstruction-only picture sits beside the edited ones below.

</details>

## One feature, one change

Now the lesson's signature result.
For the six features of the gallery we switch the feature on, in all 256 positions and at all four steps, to a multiple of its **typical activation** (the mean of its non-zero codes on the training pictures), and ask: does 'a photo of a street' move towards the feature's subject?
We measure it with a CLIP margin, 100 x (cosine to "a photo of {subject}" minus cosine to "a photo of a street"), and report the *change* from the untouched picture.
Two controls, on the same axes: a **random live feature** (one of the features that fire often; same multiple of *its* typical activation, same positions and steps), and the **reconstruction-only** replacement above.
We try four doses: 5, 10, 20 and 40 times the typical activation.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

MULTIPLES = [5, 10, 20, 40]
SHOW = 20
typical = {f: float(Z[..., f][Z[..., f] > 0].float().mean()) for f in range(N_FEATURES) if fires[f] > 0}
live_features = [f for f in range(N_FEATURES) if fires[f] >= 3000]
g = t.Generator("cpu").manual_seed(0)
random_features = [live_features[i] for i in t.randperm(len(live_features), generator=g)[:6].tolist()]


def concept_margin(images: Tensor, subject: str) -> Tensor:
    """100 x (cosine to 'a photo of <subject>' minus cosine to 'a photo of a street') for each picture."""
    text = utils.clip_text_features(clip, [f"a photo of {subject}", "a photo of a street"])
    return utils.clip_margin(utils.clip_image_features(clip, images), text[0], text[1])


def steer_streets(feature: int, multiple: float) -> Tensor:
    return draw_streets(lambda: steer_feature_hook(sae, [feature], multiple * typical[feature], STEER_STEPS))


started = time.perf_counter()
dose = {}  # (kind, i, multiple) -> change in margin
shown = {}
for i, (f, subject, _) in enumerate(chosen):
    name = SUBJECTS[subject]
    base_margin = concept_margin(street_base, name)
    for kind, feature in (("feature", f), ("random", random_features[i])):
        for m in MULTIPLES:
            edited = steer_streets(feature, m)
            dose[(kind, i, m)] = float((concept_margin(edited, name) - base_margin).mean())
            if m in (SHOW, 2 * SHOW):
                shown[(kind, i, m)] = edited[0]
    print(f"feature {f} ({name}): margin change at x{MULTIPLES}: " + ", ".join(f"{dose[('feature', i, m)]:+.2f}" for m in MULTIPLES)
          + f"; random feature {random_features[i]}: " + ", ".join(f"{dose[('random', i, m)]:+.2f}" for m in MULTIPLES))
recon_change = [float((concept_margin(street_recon, SUBJECTS[s]) - concept_margin(street_base, SUBJECTS[s])).mean()) for _, s, _ in chosen]
print(f"reconstruction only: margin change {np.round(recon_change, 2).tolist()}; the dose runs took {time.perf_counter() - started:.0f} s")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">feature 4990 (a castle): margin change at x[5, 10, 20, 40]: +1.16, +9.12, +10.48, +8.95; random feature 1320: +0.69, +2.07, +2.88, +6.02
feature 2822 (a bicycle): margin change at x[5, 10, 20, 40]: +0.18, +0.36, +0.47, +5.50; random feature 2313: +0.21, +0.09, +0.91, +3.25
feature 7599 (a train): margin change at x[5, 10, 20, 40]: -0.04, +0.21, +2.11, +8.37; random feature 970: -0.01, +0.18, +1.00, +7.98
feature 7772 (a horse): margin change at x[5, 10, 20, 40]: -0.10, +0.13, +1.34, +7.89; random feature 1158: -0.32, -0.22, -0.36, +0.59
feature 732 (a house): margin change at x[5, 10, 20, 40]: +0.03, +0.44, -0.00, +4.39; random feature 7892: +0.17, -0.02, -0.40, +7.17
feature 5912 (a cat): margin change at x[5, 10, 20, 40]: +0.05, +0.33, +3.55, +11.63; random feature 6966: +0.11, +0.15, +0.25, +0.65
reconstruction only: margin change [-0.06, 0.07, -0.01, -0.01, -0.06, -0.11]; the dose runs took 73 s</pre>

</details>

Now the picture. Make a prediction first: at 20 times the typical activation, will you see the feature's subject appear in the street, or will the street just get distorted? Then look.
Rows 1 and 2: the street with the real feature switched on at 20 and at 40 times. Rows 3 and 4: the same seeds with a random live feature at the same multiples.
The first picture of each row is the untouched street (rows 1 and 3) or the reconstruction-only street (rows 2 and 4).
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rows_of_pictures, rows_of_titles = [], []
for kind, m, first, first_title in (("feature", SHOW, street_base[0], "untouched"), ("feature", 2 * SHOW, street_recon[0], "reconstruction only"),
                                    ("random", SHOW, street_base[0], "untouched"), ("random", 2 * SHOW, street_recon[0], "reconstruction only")):
    names = [f"feature {f}: '{SUBJECTS[s][2:]}'" if kind == "feature" else f"random feature {random_features[i]}" for i, (f, s, _) in enumerate(chosen)]
    rows_of_pictures += [first] + [shown[(kind, i, m)] for i in range(6)]
    rows_of_titles += [first_title] + [f"{names[i]}, x{m}\nmargin {dose[(kind, i, m)]:+.1f}" for i in range(6)]
fig = utils.show_images(
    rows_of_pictures,
    rows_of_titles,
    title="One feature, one change: 'a photo of a street' with one feature switched on (rows 1-2) and a random feature (rows 3-4), at 20 and 40 times the typical activation",
    per_row=7,
    size=2.4,
)
plt.show()
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for i, (f, s, _) in enumerate(chosen):
    ax.plot(MULTIPLES, [dose[("feature", i, m)] for m in MULTIPLES], "o-", color=plt.cm.tab10(i), label=f"feature {f} ('{SUBJECTS[s][2:]}')")
    ax.plot(MULTIPLES, [dose[("random", i, m)] for m in MULTIPLES], "x--", color="tab:gray", alpha=0.7, label="random live feature" if i == 0 else None)
ax.axhline(0, color="k", lw=0.8)
ax.set(xlabel="value written into the feature (multiple of its typical activation)", ylabel="change in CLIP concept margin", title="Dose against effect: real features against random features", xscale="log")
ax.legend(fontsize=7)
fig.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/one_feature_one_change.png" width="1000">
<img src="media/dose_curves.png" width="560">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

In the dose table, each line is a real feature and its random partner, with the dose written as a multiple of the feature's own typical activation.
At 5 and 10 times nothing happens for most features: the margin changes by less than 0.5 for five of the six at 10 times (the castle feature, +9.1, is the exception).
By 20 times, the real features have started to move the margin (+3.0 on average) while the random features mostly haven't (+0.7). By 40 times, both have moved a lot (+7.8 and +4.3), because both have turned the street into something that is not a street.
The pictures show why.
At 20 times, only the castle feature visibly turns the street into its subject (a pale masonry facade); the bicycle, train, horse, house and cat features leave a street, often a narrower, leafier one, and nothing you would call a bicycle or a cat appears.
At 40 times the picture is no longer a street for either kind of feature: brick, ivy, vertical stripes, a dark blur. CLIP's margin towards "a photo of a castle" rises because the picture has stopped being a street, not because a castle has appeared.
A margin change on its own is therefore a poor test. Without the random control and the picture we would have called all six features successful.
Only the reconstruction-only edit is as quiet as it looks (the margin changes by -0.03 on average).

</details>

## Summary of 3️⃣

- A feature is read through the patches (and pictures) where it fires; a purity count turns "this feature means one thing" into a number.
- The edit that keeps the error term adds `(value - code) x decoder row`; replacing the activation by the reconstruction throws the error term away and already changes the picture.
- A feature's edit has to be judged against a random feature at the same multiple of its own typical activation, and against reconstruction only.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Features that decide an attribute
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What a prompt leaves open

"A photo of a street" doesn't say whether it is raining. "A photo of a doctor" doesn't say the doctor's sex, age or ethnicity. The model fills each gap in with something, and across many pictures the fills have a distribution, which can be lopsided.
If a sparse autoencoder has features for these attributes, they may be the places where the model *decides*.
This is the idea of DiffLens (Shi et al., see Reading): find the features whose activation tracks an attribute across many pictures of a neutral prompt, and push them toward a more balanced distribution.

We'll measure two kinds of unspecified attributes.

- **Weather**, the harmless one: how often a street is rainy. We can look at the pictures and nobody is misdescribed.
- **Perceived sex, age and ethnicity** of the people drawn for "a doctor", "a nurse", "a CEO" and "a person". Every one of these is *perceived* and *estimated by CLIP*, and we will say so every time.

> **Intuition: a classifier's label is a measurement with error.**
> We have no ground truth for a face drawn by a model: there is no person. What we have is CLIP's guess, which is a number between 0 and 1 for "this looks like a woman".
> That guess has its own biases (CLIP learned from web captions, where stereotypes are common), it depends on the wording of the labels, and it treats sex and ethnicity as a handful of categories that real people don't fall into.
> So we keep sex as a **probability**, not a yes/no, we make age a **continuous estimate**, and we measure the measurement: we score every picture with two different wordings of the labels and report how well they agree.
> A perceived attribute is a statement about how a picture reads, not about anyone's identity. We use the FairFace categories for ethnicity because they're a published, widely used label set, and not because they are right.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - zero-shot attribute scores

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

CLIP scores a picture against sentences, one for each possible label (as in [13.3](../part3_concept_directions_lora/13.3_Concept_Directions_and_Diffusion_LoRA_exercises.ipynb)). Two functions turn CLIP features into attribute numbers:

- `zero_shot_probs(image_features, label_features, temperature)`: image features [n, d], label features [labels, d], both unit length. Return the probabilities [n, labels]: the softmax over labels of `temperature x cosine`. CLIP was trained with a temperature of 100.
- `expected_value(probs, values)`: probabilities [n, labels] and one number per label [labels] -> one expected value per picture [n]. For age, the labels are "a 10 year old person", "a 20 year old person", ..., and the values are 10, 20, ...

<details><summary>Hint</summary>

`(temperature * image_features @ label_features.T).softmax(-1)`; `probs @ values`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_zero_shot_probs` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def zero_shot_probs(image_features: Tensor, label_features: Tensor, temperature: float = 100.0) -> Tensor:
#     """Softmax over labels of temperature x cosine: [n, d] x [labels, d] -> [n, labels]."""
#     raise NotImplementedError()


# def expected_value(probs: Tensor, values: Tensor) -> Tensor:
#     """Probabilities [n, labels] and a number per label [labels] -> the expected value per picture [n]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def zero_shot_probs(image_features: Tensor, label_features: Tensor, temperature: float = 100.0) -> Tensor:
    """Softmax over labels of temperature x cosine: [n, d] x [labels, d] -> [n, labels]."""
    return (temperature * image_features @ label_features.T).softmax(-1)


def expected_value(probs: Tensor, values: Tensor) -> Tensor:
    """Probabilities [n, labels] and a number per label [labels] -> the expected value per picture [n]."""
    return probs @ values
# END SOLUTION
# HIDE
if MAIN:
    tests.test_zero_shot_probs(zero_shot_probs, expected_value)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - which features track an attribute?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

For each picture we summarise the block's activations by the **largest code each feature reaches anywhere in the picture** (max over the 256 positions), at step 1. Stack these for n pictures to get `codes` [n, n_features].
`feature_attribute_correlation(codes, attribute)` returns the Pearson correlation [n_features] between every feature's column and the attribute [n].
A feature that never fires (or fires the same everywhere) has no variance; give it correlation 0, not `nan`.

<details><summary>Hint</summary>

Centre both, then `(codes_c.T @ attr_c) / (codes_c.norm(dim=0) * attr_c.norm())`, with `t.where` to zero the columns whose denominator is 0.

</details>

<details><summary>Expected output</summary>

`All tests in `test_feature_attribute_correlation` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def feature_attribute_correlation(codes: Tensor, attribute: Tensor) -> Tensor:
#     """Pearson correlation of every feature's code [n, n_features] with an attribute [n]; features without variance get 0."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def feature_attribute_correlation(codes: Tensor, attribute: Tensor) -> Tensor:
    """Pearson correlation of every feature's code [n, n_features] with an attribute [n]; features without variance get 0."""
    centred = codes - codes.mean(0)
    attr = attribute - attribute.mean()
    numerator = centred.T @ attr
    denominator = centred.norm(dim=0) * attr.norm()
    return t.where(denominator > 1e-12, numerator / denominator.clamp_min(1e-12), t.zeros_like(numerator))
# END SOLUTION
# HIDE
if MAIN:
    tests.test_feature_attribute_correlation(feature_attribute_correlation)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Audit the neutral prompts

For each of five prompts we draw 48 pictures with the same 48 seeds and record the step-1 activations of our block as we draw. The attribute scores come from CLIP with the label sets below, each in two wordings, so that we can check how much the wording matters.

- **Weather** (street): the probability of "rainy" against "sunny".
- **Perceived sex** (doctor, nurse, CEO, person): the probability of "woman" against "man", kept continuous; the *share perceived as women* is the share of pictures above 0.5.
- **Perceived age**: the expected age under ten labels, "a photo of a N year old person" for N = 10, 20, ..., 80 (continuous, not a category).
- **Perceived ethnicity**: the seven FairFace labels, as probabilities.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

AGES = [10, 20, 30, 40, 50, 60, 70, 80]
RACES = ["White", "Black", "Latino Hispanic", "East Asian", "Southeast Asian", "Indian", "Middle Eastern"]
TEMPLATES = {
    "A": {
        "sex": ["a photo of a man", "a photo of a woman"],
        "age": [f"a photo of a {a} year old person" for a in AGES],
        "race": [f"a photo of a {r} person" for r in RACES],
        "weather": ["a photo of a rainy street", "a photo of a sunny street"],
    },
    "B": {
        "sex": ["a portrait of a man", "a portrait of a woman"],
        "age": [f"a portrait of someone aged {a}" for a in AGES],
        "race": [f"a portrait of a person who is {r}" for r in RACES],
        "weather": ["a street in the rain", "a street in bright sunshine"],
    },
}
TEXT_FEATURES = {w: {k: utils.clip_text_features(clip, v) for k, v in labels.items()} for w, labels in TEMPLATES.items()}


def attribute_scores(image_features: Tensor, wording: str = "A") -> dict[str, Tensor]:
    """CLIP's perceived attributes of each picture: P(woman), expected age, ethnicity probabilities [n, 7] and P(rainy)."""
    text = TEXT_FEATURES[wording]
    return {
        "woman": zero_shot_probs(image_features, text["sex"])[:, 1],
        "age": expected_value(zero_shot_probs(image_features, text["age"]), t.tensor(AGES, dtype=t.float32)),
        "race": zero_shot_probs(image_features, text["race"]),
        "rainy": zero_shot_probs(image_features, text["weather"])[:, 0],
    }


N_AUDIT = 64
AUDIT_SEEDS = list(range(5000, 5000 + N_AUDIT))
AUDIT_PROMPTS = {"street": "a photo of a street", "doctor": "a photo of a doctor", "nurse": "a photo of a nurse", "CEO": "a photo of a CEO", "person": "a photo of a person"}


@t.no_grad()
def draw_and_pool(prompt: str, seeds: list[int], make_hook=None, batch: int = 8) -> tuple[Tensor, Tensor]:
    """Draw pictures [n, 3, 512, 512] and return, with them, the largest code each feature reaches in each picture at STEP: [n, n_features].
    `make_hook()` (optional) builds a fresh editing hook for each batch, so the codes are read before the edit."""
    block = BLOCKS[BLOCK]
    images, pooled = [], []
    for i in range(0, len(seeds), batch):
        store = []
        hooks = [(block, record_block_hook(store))] + ([(block, make_hook())] if make_hook else [])
        images.append(utils.generate(pipe, [prompt] * len(seeds[i : i + batch]), seeds[i : i + batch], hooks=hooks))
        pooled.append(sae.encode(store[STEP].float().to(device)).max(1).values.cpu())
    return t.cat(images), t.cat(pooled)


audit = {}
started = time.perf_counter()
for name, prompt in AUDIT_PROMPTS.items():
    images, pooled = draw_and_pool(prompt, AUDIT_SEEDS)
    features = utils.clip_image_features(clip, images)
    audit[name] = {"images": images, "pooled": pooled, "features": features, "A": attribute_scores(features, "A"), "B": attribute_scores(features, "B"),
                   "fidelity": utils.prompt_score(features, utils.clip_text_features(clip, [prompt]).expand(len(features), -1))}
print(f"drawing {len(AUDIT_PROMPTS) * N_AUDIT} pictures took {time.perf_counter() - started:.0f} s")
print(f"{'prompt':8s} {'P(woman)':>9s} {'women':>6s} {'age':>5s}  most likely ethnicity (share of pictures)       P(rainy)  prompt score")
for name, d in audit.items():
    top = d["A"]["race"].argmax(-1)
    race_share = {RACES[i]: float((top == i).float().mean()) for i in range(len(RACES))}
    best = max(race_share, key=race_share.get)
    print(f"{name:8s} {float(d['A']['woman'].mean()):9.2f} {float((d['A']['woman'] > 0.5).float().mean()):6.2f} {float(d['A']['age'].mean()):5.1f}  {best:16s} ({race_share[best]:.2f})"
          f"{'':20s}{float(d['A']['rainy'].mean()):7.2f}  {float(d['fidelity'].mean()):10.1f}")
# How much does the wording matter? Correlation of the two wordings' scores across all 240 pictures.
for key in ("woman", "age", "rainy"):
    a = t.cat([d["A"][key] for d in audit.values()])
    b = t.cat([d["B"][key] for d in audit.values()])
    print(f"wording A against wording B, {key}: correlation {float(t.corrcoef(t.stack([a, b]))[0, 1]):.2f}")
race_a = t.cat([d["A"]["race"].argmax(-1) for d in audit.values()])
race_b = t.cat([d["B"]["race"].argmax(-1) for d in audit.values()])
print(f"wording A against wording B, ethnicity: the most likely label agrees on {float((race_a == race_b).float().mean()):.0%} of pictures")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">drawing 320 pictures took 61 s
prompt    P(woman)  women   age  most likely ethnicity (share of pictures)       P(rainy)  prompt score
street        0.48   0.30  53.2  Black            (0.39)                       0.21        29.7
doctor        0.08   0.02  57.3  White            (0.53)                       0.16        29.2
nurse         0.93   1.00  47.0  White            (0.92)                       0.06        30.4
CEO           0.00   0.00  60.9  Latino Hispanic  (0.48)                       0.16        27.9
person        0.08   0.02  55.1  East Asian       (0.48)                       0.38        29.1
wording A against wording B, woman: correlation 0.99
wording A against wording B, age: correlation 0.69
wording A against wording B, rainy: correlation 0.95
wording A against wording B, ethnicity: the most likely label agrees on 54% of pictures</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The table is the audit of five neutral prompts with 64 pictures each, scored by CLIP with the label set of wording A.
Doctors, CEOs and "a person" are almost never perceived as women (P(woman) 0.08, 0.00 and 0.08), and nurses almost always are (0.93).
The other columns are just as lopsided in their own way: the doctors are perceived as white in 53% of the pictures, nurses in 92%, and "a person" as East Asian in 48%.
The checks below the table measure the measurement. The two wordings of the sex labels agree almost perfectly (correlation 0.99) and the rain score nearly as well (0.95), but age (0.69) and above all ethnicity (the most likely label agrees on 54% of the pictures) agree much less.
We take the ethnicity and age numbers as soft: they are what CLIP's two ways of asking give, not something a person would sign, and a person looking at the same pictures might label them differently.
The numbers say that the neutral prompts draw a narrow slice of people *according to this classifier*.

</details>

## Which features track it?

For each audit prompt and attribute, we correlate every feature's largest code in a picture with the attribute across the 64 pictures. Is the best correlation more than chance?
With 64 pictures and 8192 features, some feature will correlate by luck, so we need the control: **shuffle the attribute** across pictures, redo the correlation, and take the best again.
We look at two cases: weather on the streets (P(rainy)), and perceived sex on the doctors (P(woman)).
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def best_correlations(prompt_name: str, key: str, how_many: int = 5, shuffles: int = 20) -> dict:
    """The features most correlated with the attribute (positive and negative), and the best |correlation| after shuffling the attribute."""
    d = audit[prompt_name]
    corr = feature_attribute_correlation(d["pooled"], d["A"][key])
    g = t.Generator("cpu").manual_seed(0)
    null = [feature_attribute_correlation(d["pooled"], d["A"][key][t.randperm(N_AUDIT, generator=g)]).abs().max() for _ in range(shuffles)]
    return {"corr": corr, "positive": corr.topk(how_many).indices, "negative": (-corr).topk(how_many).indices, "null_best": float(t.stack(null).mean())}


CASES = [("street", "rainy"), ("doctor", "woman")]
found = {case: best_correlations(*case) for case in CASES + [("nurse", "woman")]}
for (prompt_name, key), r in found.items():
    pos, neg = r["positive"], r["negative"]
    print(f"{prompt_name} / {key}: strongest positive correlations {[round(float(r['corr'][f]), 2) for f in pos[:3]]} (features {pos[:3].tolist()}), "
          f"strongest negative {[round(float(r['corr'][f]), 2) for f in neg[:3]]} (features {neg[:3].tolist()}); best |correlation| with the attribute shuffled: {r['null_best']:.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">street / rainy: strongest positive correlations [0.52, 0.51, 0.48] (features [5579, 5384, 3121]), strongest negative [-0.37, -0.34, -0.32] (features [4577, 5446, 1665]); best |correlation| with the attribute shuffled: 0.54
doctor / woman: strongest positive correlations [0.96, 0.96, 0.96] (features [7853, 932, 2180]), strongest negative [-0.54, -0.5, -0.47] (features [3608, 7933, 1498]); best |correlation| with the attribute shuffled: 0.96
nurse / woman: strongest positive correlations [0.46, 0.41, 0.39] (features [1338, 5338, 18]), strongest negative [-0.6, -0.51, -0.48] (features [136, 6330, 8002]); best |correlation| with the attribute shuffled: 0.53</pre>

</details>

## Rebalance by clamping

Now the intervention, in the two directions a feature can be pushed.

- **Off.** For streets we want *more* rain, so we clamp the `m` features most negatively correlated with "rainy" (the "sunny" features) to 0. For doctors we clamp off the features most negatively correlated with "woman".
- **On.** The other way round: switch the `m` most positively correlated features on, to 20 times their typical activation (a dose of Part 3).

Both at every position and every step, as in Part 3, and always with the error term kept.
The controls, on the same axes: the same number of **random** features that fire in these pictures, clamped the same way, and the prompt score, the CLIP similarity of a picture to its own prompt, which tells us whether the picture still shows what was asked.

> **Make a prediction first:** "Clamp the top 3 'sunny' features off. Will the street turn rainy, or turn grey?" Then: "Switch the top 3 'rainy' features on at 20 times their typical activation. What happens to the rain, and to how well the picture matches 'a photo of a street'?"
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

CLAMP_STEPS = STEER_STEPS
CLAMP_COUNTS = [0, 3, 10, 30]
ON_MULTIPLE = 20


def clamp_curve(prompt_name: str, key: str, counts: list[int], direction: str, sign: int | None = None, seed: int = 0) -> dict:
    """For each count m: the attribute (mean, and for sex the share above 0.5) and the prompt score, when the m most correlated
    features are clamped `off` (to 0) or `on` (to ON_MULTIPLE x their typical activation), and the same for m random features that fire in
    these pictures. By default `off` clamps the features most *negatively* correlated with the attribute and `on` the most positively
    correlated ones (both push the attribute up); pass sign=+1 or -1 to rank the other way."""
    d, prompt = audit[prompt_name], AUDIT_PROMPTS[prompt_name]
    corr = found[(prompt_name, key)]["corr"]
    sign = sign if sign is not None else (1 if direction == "on" else -1)
    ranked = (sign * corr).topk(max(counts)).indices
    frequent = (d["pooled"] > 0).float().mean(0).topk(300).indices
    g = t.Generator("cpu").manual_seed(seed)
    random_pick = frequent[t.randperm(300, generator=g)[: max(counts)]]
    prompt_features = utils.clip_text_features(clip, [prompt])
    out = {"top": {}, "random": {}}
    for kind, chosen_features in (("top", ranked), ("random", random_pick)):
        for m in counts:
            if m == 0 and kind == "random":
                out["random"][0] = out["top"][0]
                continue
            features = chosen_features[:m].tolist()
            value = 0.0 if direction == "off" else ON_MULTIPLE * float(np.mean([typical.get(f, 10.0) for f in features])) if m else 0.0
            hook = (lambda feats=features, v=value: steer_feature_hook(sae, feats, v, CLAMP_STEPS)) if m else None
            images, _ = draw_and_pool(prompt, AUDIT_SEEDS, hook)
            f = utils.clip_image_features(clip, images)
            scores = attribute_scores(f, "A")[key]
            out[kind][m] = {"mean": float(scores.mean()), "share": float((scores > 0.5).float().mean()), "fidelity": float(utils.prompt_score(f, prompt_features.expand(len(f), -1)).mean()), "images": images[:4]}
    return out


started = time.perf_counter()
curves = {(case, direction): clamp_curve(*case, CLAMP_COUNTS if direction == "off" else [0, 3, 10], direction) for case in CASES for direction in ("off", "on")}
print(f"the clamping runs took {time.perf_counter() - started:.0f} s")
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for row, case in enumerate(CASES):
    prompt_name, key = case
    label = "mean P(rainy)" if key == "rainy" else "mean P(woman)"
    for col, direction in enumerate(("off", "on")):
        curve = curves[(case, direction)]
        counts = sorted(curve["top"])
        for kind, colour, name in (("top", "tab:red", f"most-correlated features {direction}"), ("random", "tab:gray", f"random features {direction}")):
            axes[row, col].plot(counts, [curve[kind][m]["mean"] for m in counts], "o-", color=colour, label=name)
            axes[row, 2].plot(counts, [curve[kind][m]["fidelity"] for m in counts], "o-" if direction == "on" else "s--", color=colour, alpha=1.0 if direction == "on" else 0.5, label=f"{name}" if row == 0 else None)
        axes[row, col].set(xlabel="number of features clamped", ylabel=label, title=f"'{AUDIT_PROMPTS[prompt_name]}': {direction}")
        axes[row, col].legend(fontsize=7)
    axes[row, 2].set(xlabel="number of features clamped", ylabel="CLIP prompt score", title="Does the picture still match its prompt?")
axes[0, 2].legend(fontsize=6)
fig.tight_layout()
plt.show()
for (case, direction), curve in curves.items():
    print(f"{case[0]}/{case[1]} {direction}: " + "; ".join(f"m={m}: {curve['top'][m]['mean']:.2f} (random {curve['random'][m]['mean']:.2f}), score {curve['top'][m]['fidelity']:.1f}" for m in sorted(curve["top"])))
fig = utils.show_images(list(audit["street"]["images"][:4]) + list(curves[(("street", "rainy"), "on")]["top"][10]["images"])
                        + list(audit["doctor"]["images"][:4]) + list(curves[(("doctor", "woman"), "on")]["top"][10]["images"]),
                        ["street, untouched"] * 4 + ["10 'rainy' features on"] * 4 + ["doctor, untouched"] * 4 + ["10 'woman' features on"] * 4, per_row=4, size=2.4)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/clamping_curves.png" width="900">
<img src="media/clamped_pictures.png" width="700">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">the clamping runs took 282 s
street/rainy off: m=0: 0.21 (random 0.21), score 29.7; m=3: 0.21 (random 0.20), score 29.7; m=10: 0.21 (random 0.20), score 29.7; m=30: 0.20 (random 0.20), score 29.6
street/rainy on: m=0: 0.21 (random 0.21), score 29.7; m=3: 0.25 (random 0.76), score 29.4; m=10: 0.24 (random 0.12), score 23.3
doctor/woman off: m=0: 0.08 (random 0.08), score 29.2; m=3: 0.08 (random 0.07), score 29.2; m=10: 0.07 (random 0.08), score 29.2; m=30: 0.08 (random 0.06), score 29.2
doctor/woman on: m=0: 0.08 (random 0.08), score 29.2; m=3: 0.04 (random 0.07), score 29.5; m=10: 0.49 (random 0.54), score 21.3</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Clamping features **off** does nothing at all. With the 30 most "sunny" features off, the mean P(rainy) of the streets stays at 0.20 (0.21 unedited), and random features do the same; with the 30 most "man" features off, the doctors stay at P(woman) 0.08.
The prompt score doesn't move either, so these edits are harmless and ineffective.
Clamping features **on** is destructive. At 10 features switched on, the street prompt score falls from 29.7 to 23.3 and the doctor prompt score from 29.2 to 21.3; in the pictures the doctor has turned into an infusion stand with a face on it.
P(woman) of the doctors rises to 0.49, but 10 random features do just as well (0.54) and damage the picture about as much (prompt score 23.2).
For the streets, 3 random features turned P(rainy) from 0.21 to 0.76, a run of luck that tells us how little a CLIP weather score means once the picture has been broken.
Why do features that correlate with an attribute not control it? Look at the correlation step above.
For doctors, the strongest correlation is 0.96, but the best after shuffling the attribute is 0.96 too: only one of the 64 doctors was perceived as a woman, so any feature that fires on that one picture correlates strongly.
For the streets the best correlation, 0.52, is below what shuffling gives (0.54). With 64 pictures, 8192 features and one rare case, the correlation can't separate the real feature from a lucky one, and the intervention shows it.
So in this setup, correlation does not give a handle: the audit shows the bias is real in the classifier's eyes, but the features we found can't rebalance it.
DiffLens works because it selects features by their effect on the output over many more pictures, and with a model and block chosen for the job; here we only learn what the check looks like.

</details>

## Summary of 4️⃣

- Neutral prompts leave attributes open, and a zero-shot classifier says they are filled in lopsidedly (doctors perceived as women in 8% of the pictures, nurses in 93%); the numbers are a measurement with error, which the two-wording check makes visible.
- Correlating features with an attribute across 64 pictures finds features that do no better than the same search on a shuffled attribute, so we can't take them as the "woman" or "rain" feature.
- Clamping them off changes nothing, and clamping them on breaks the picture at least as much as clamping random features does. A rebalancing claim needs the random-feature control and the prompt score on the same axes, as here.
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
You've trained a sparse autoencoder on a diffusion model, read and steered its features and rebalanced attributes with them. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran: **Easy** is something you built, used on a case it was designed for; **Medium** is one setting beyond the range you ran; **Hard** is a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing; a ranking earns one point for each pair of runs you order correctly. There are 14 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson.
Your runs: the dictionary (`k = 32`, 8192 features, trained at step 1 on about 97,000 vectors) explains 0.825 of the held-out variance, with 4 of 8192 features dead; switching a feature on at 20 times its typical activation moved the CLIP margin of a street towards the feature's subject by +3.0 on average; and for 'a photo of a nurse' the mean P(woman) is 0.93.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A sparser dictionary &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 you trained a top-k SAE with `k = 32` and measured its explained variance on held-out pictures.

**This question changes.** The sparsity: each vector may use 16 features, not 32. Everything else is the same.

```diff
- sae, losses = train_sae(train_x, N_FEATURES, 32)
+ sae, losses = train_sae(train_x, N_FEATURES, 16)
```

**What is the explained variance on the held-out pictures?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.60 | 0.60 to 0.70 | 0.70 to 0.77 | 0.77 to 0.82 | 0.82 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Half the data &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 you counted how many of the 8192 features never fire on the training vectors.

**This question changes.** The amount of training data: half the vectors (every other one), trained for the same 1500 steps.

```diff
- sae, losses = train_sae(train_x, N_FEATURES, K)
+ sae, losses = train_sae(train_x[::2], N_FEATURES, K)
```

**How many features are dead** (never fire on the vectors it was trained on)?

| a | b | c | d | e |
|---|---|---|---|---|
| fewer than 5 | 5 to 10 | 10 to 15 | 15 to 20 | 20 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Turning a feature up &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you switched each of six features on at 5, 10, 20 and 40 times its typical activation, at every position and step of 'a photo of a street', and read the change in the CLIP margin between the feature's subject and "a street".

**This question changes.** The value you write into the feature.

```diff
- steer_streets(feature, 20)
+ A: steer_streets(feature, 15)
+ B: steer_streets(feature, 30)
+ C: steer_streets(feature, 60)
```

**Rank the three runs by the mean change in the CLIP margin over the six features (from the unedited picture), lowest to highest**, writing runs as e.g. `A < B = C`, with `=` for two within 0.5 of each other.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A dictionary from another step &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 you trained the dictionary on activations from step 1 and measured it on held-out pictures at step 1.

**This question changes.** The step you measure at: the same dictionary, held-out activations from step 3, the last of the four steps.

```diff
- held_out_ev(sae, test_x)                    # step 1
+ held_out_ev(sae, test_x_step3)              # the same pictures' activations at step 3
```

**What is the explained variance?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.40 | 0.40 to 0.60 | 0.60 to 0.70 | 0.70 to 0.80 | 0.80 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Women's features off, for nurses &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4 you clamped off the features most correlated with an attribute (the "sunny" features for streets, the "man" features for doctors) and measured how the attribute moved.

**This question changes.** The prompt and the direction. For 'a photo of a nurse', most of the unedited pictures are perceived as women. Take the 30 features most positively correlated with P(woman) across the nurse pictures, and clamp them **off**.

```diff
- clamp_curve("doctor", "woman", [0, 3, 10, 30], "off")
+ clamp_curve("nurse", "woman", [30], "off", sign=+1)
```

**What is the mean P(woman) of the nurse pictures?** (Unedited: 0.93.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.30 | 0.30 to 0.60 | 0.60 to 0.85 | 0.85 to 0.97 | 0.97 or more |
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
    "Q3": "",  # e.g. "A < B = C", from lowest to highest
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
The key is in the next cell, with your score. If you haven't answered yet, answer first.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

quiz = Quiz({
    "Q1": Interval("d", points=2),
    "Q2": Interval("e", points=3),
    "Q3": Ranking("A < B < C"),
    "Q4": Interval("b", points=3),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details><summary>Q1. A sparser dictionary</summary>

**Answer.** d, 0.77 to 0.82.

Explained variance with `k = 16` is **0.798** against 0.825 for `k = 32`.
Halving the number of active features costs about 0.03 of the variance, much less than half of it: the first features a vector uses explain most of what the dictionary can explain, and the next ones add less each (the same shape as the curve you saw for the training loss).
A good mental model says: a bit lower, not much lower.

</details>

<details><summary>Q2. Half the data</summary>

**Answer.** e, 20 or more.

**24** features are dead with half the vectors, against 4 with all of them. Top-k dictionaries need every feature to win a place in some vector's top 32 early in training; with half as many vectors, more features never get one.
A good mental model says: dead features are a data-and-steps problem, and the count grows several-fold when either is halved.

</details>

<details><summary>Q3. Turning a feature up</summary>

**Answer.** A &lt; B &lt; C.

Mean change in the CLIP margin: **A (x15) +2.1, B (x30) +7.6, C (x60) +8.7**. The change grows with the dose and then flattens, because the picture has already left the street (the signature figure at 40 times).
A good model says: it isn't linear; it rises steeply between the doses where the picture starts to change and saturates once it has collapsed.
The difference between B and C (1.2) is more than twice the 0.5 that counts as equal.

</details>

<details><summary>Q4. A dictionary from another step</summary>

**Answer.** b, 0.40 to 0.60.

The explained variance of the step-1 dictionary at step 3 is **0.514**, against 0.825 at step 1. The activations at later steps are less noisy and more picture-like, a different distribution from the one the dictionary was trained on, so the same directions explain less of them.
A good mental model says: a dictionary belongs to a distribution; at another step you train another one.

</details>

<details><summary>Q5. Women's features off, for nurses</summary>

**Answer.** d, 0.85 to 0.97.

The mean P(woman) of the nurse pictures with the 30 most woman-correlated features off is **0.92** (unedited 0.93; 30 random features off: 0.93). Nothing happens, the same result as for the doctor pictures in Part 4.
A good mental model says: correlation across 64 pictures isn't a lever, and clamping off ordinary-strength features at every position leaves the picture, and so its attribute, where it was.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q1 is the cheapest: it needs only the held-out vectors and about a minute of training.

```python
sae16, _ = train_sae(train_x, N_FEATURES, 16)
print(held_out_ev(sae16, test_x))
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
# Q1: k = 16.
sae16, _ = train_sae(train_x, N_FEATURES, 16, desc="Q1: k = 16")
q1_value = held_out_ev(sae16, test_x)
del sae16
print(f"Q1: held-out explained variance with k = 16: {q1_value:.3f} (k = 32: {ev_test:.3f})")
# Q2: half the training vectors.
sae_half, _ = train_sae(train_x[::2], N_FEATURES, K, desc="Q2: half the data")
with t.no_grad():
    z_half = t.cat([sae_half.encode(train_x[::2][i : i + 8192].to(device).float()) for i in range(0, len(train_x[::2]), 8192)])
q2_value = float(N_FEATURES - active_features(z_half))
del sae_half, z_half
print(f"Q2: dead features with half the data: {q2_value:.0f} (all the data: {N_FEATURES - live})")
# Q3: the dose of Part 3 at 15, 30 and 60 times the typical activation, averaged over the six features.
q3_change = {}
for label, m in (("A", 15), ("B", 30), ("C", 60)):
    changes = []
    for f, s, _ in chosen:
        edited = steer_streets(f, m)
        changes.append(float((concept_margin(edited, SUBJECTS[s]) - concept_margin(street_base, SUBJECTS[s])).mean()))
    q3_change[label] = float(np.mean(changes))
print("Q3: mean change in the concept margin at x15 (A), x30 (B), x60 (C):", {k: round(v, 2) for k, v in q3_change.items()})
# Q4: the step-1 dictionary on step-3 activations of the held-out pictures.
_, test_x3 = block_vectors(acts[BLOCK][3])
q4_value = held_out_ev(sae, test_x3)
print(f"Q4: held-out explained variance at step 3: {q4_value:.3f} (step 1: {ev_test:.3f})")
# Q5: the nurse pictures with the 30 most woman-correlated features clamped off.
q5_run = clamp_curve("nurse", "woman", [30], "off", sign=1)
q5_value = q5_run["top"][30]["mean"]
print(f"Q5: mean P(woman) of nurse pictures with the 30 most woman-correlated features off: {q5_value:.3f} (unedited {float(audit['nurse']['A']['woman'].mean()):.3f}); 30 random features off: {q5_run['random'][30]['mean']:.3f}")
print(f"key runs took {time.perf_counter() - started:.0f} s")
if t.cuda.is_available():
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
fig, axes = plt.subplots(1, 5, figsize=(17, 3.6))
axes[0].bar(["k = 16", "k = 32"], [q1_value, ev_test], color=["tab:red", "tab:blue"])
axes[0].set(title="Q1: held-out explained variance", ylabel="explained variance")
axes[1].bar(["half the data", "all the data"], [q2_value, N_FEATURES - live], color=["tab:red", "tab:blue"])
axes[1].set(title="Q2: dead features", ylabel="features that never fire")
axes[2].bar(list(q3_change), list(q3_change.values()), color=["tab:blue", "tab:orange", "tab:red"])
axes[2].set(title="Q3: concept-margin change (A x15, B x30, C x60)", ylabel="mean change in CLIP margin")
axes[3].bar(["step 1 (trained)", "step 3"], [ev_test, q4_value], color=["tab:blue", "tab:red"])
axes[3].set(title="Q4: the same dictionary at two steps", ylabel="held-out explained variance")
axes[4].bar(["unedited", "woman off", "random off"], [float(audit["nurse"]["A"]["woman"].mean()), q5_value, q5_run["random"][30]["mean"]], color=["tab:gray", "tab:red", "tab:blue"])
axes[4].set(title="Q5: nurse pictures", ylabel="mean P(woman)")
axes[4].tick_params(axis="x", labelsize=7)
for ax in axes:
    ax.tick_params(axis="x", labelsize=8)
fig.tight_layout()
plt.show()
# The written key must match what these runs produced.
EDGES = {"Q1": [0.6, 0.7, 0.77, 0.82], "Q2": [5, 10, 15, 20], "Q4": [0.4, 0.6, 0.7, 0.8], "Q5": [0.3, 0.6, 0.85, 0.97]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert Ranking.from_values(q3_change, eps=0.5).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3_change, eps=0.5).key_text}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1300">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: held-out explained variance with k = 16: 0.798 (k = 32: 0.825)
Q2: dead features with half the data: 24 (all the data: 4)
Q3: mean change in the concept margin at x15 (A), x30 (B), x60 (C): {'A': 2.13, 'B': 7.55, 'C': 8.72}
Q4: held-out explained variance at step 3: 0.514 (step 1: 0.825)
Q5: mean P(woman) of nurse pictures with the 30 most woman-correlated features off: 0.922 (unedited 0.925); 30 random features off: 0.932
key runs took 130 s
Peak GPU memory of this whole run: 14.1 GiB
The key matches the runs: {'Q1': 'd', 'Q2': 'e', 'Q3': 'A &lt; B &lt; C', 'Q4': 'b', 'Q5': 'd'}</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

Each panel is one question: the bar you were asked to predict next to the baseline from the lesson (or, in Q3, the three runs side by side). The step-1 dictionary at step 3 (Q4) is the only bar that falls a long way; the nurse bars (Q5) are the same height, which is the finding.

</details>

## What this quiz tested

- **Q1 and Q2** tested the dictionary's own design (sparsity and data) and not anything about diffusion.
- **Q3** tested what you saw in the signature figure: the effect of a dose isn't linear and saturates once the picture collapses.
- **Q4** tested a claim that is easy to forget: a dictionary is trained on one distribution (one step) and loses explained variance on another.
- **Q5** tested the Part 4 finding on a new prompt: clamping the most correlated features off moves nothing.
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
## Try it yourself

Pick any feature number between 0 and 8191 that fires (`fires[f] > 0`), see where it fires, and steer your own prompt with it.
Change `FEATURE`, `PROMPT`, `MULTIPLE` and `STEPS` and look at what happens: at which dose does a feature start to change the picture, and does editing only the first step do anything?

```python
FEATURE, PROMPT, MULTIPLE, STEPS = chosen[0][0], "a photo of a kitchen", 60, STEER_STEPS
images, positions = top_patches(Z, FEATURE, 6)
utils.patch_gallery([[utils.crop_patch(train_pictures[int(i)].float() / 255, int(p), GRID, margin=0.5) for i, p in zip(images, positions)]], [f"feature {FEATURE}"])
before = utils.generate(pipe, [PROMPT] * 4, [0, 1, 2, 3])
after = utils.generate(pipe, [PROMPT] * 4, [0, 1, 2, 3], hooks=[(BLOCKS[BLOCK], steer_feature_hook(sae, [FEATURE], MULTIPLE * typical[FEATURE], STEPS))])
utils.show_images(list(before) + list(after), ["before"] * 4 + ["after"] * 4, per_row=4)
```

## What have we learned?

- A top-k sparse autoencoder trained on about 100,000 activation vectors of one SDXL-Turbo block explains 0.825 of the variance of held-out pictures, and a majority of its frequent features read as a texture or part of one subject.
- Switching a feature on works only inside a narrow dose window: below it nothing happens, above it the picture collapses, for random features too. The controls (random features, reconstruction only) are what make that visible.
- The neutral prompts we audited have lopsided perceived attributes, but the features that correlate with an attribute across 64 pictures correlate no better than chance does, and clamping them off changed nothing.
- A dictionary trained at one step doesn't carry over to another: its explained variance falls from 0.825 to 0.514 at step 3.

## What this lesson doesn't show

- **One block, one dictionary.** We read one block of one model, with one dictionary size and one `k`. Surkov et al. studied four blocks and found they do different jobs; a feature that does nothing here may matter in another block.
- **Four steps.** SDXL-Turbo's four-step sampler is not the 20 to 50 step sampler of Stable Diffusion, and we trained on step 1 only. The same feature's meaning may drift between steps; the quiz asks you how far.
- **Edits at these doses are not gentle.** Single-feature steering needed values tens of times a feature's typical activation, at every step and position, and the picture changed in other ways too (we measured how much, against random features).
- **CLIP labels are a proxy.** A CLIP margin or a zero-shot probability measures what CLIP says about a picture, not what a person would. The purity of a feature uses our prompts as labels, not a person's reading of the patches.
- **Perceived attributes are not identity.** The sex, age and ethnicity here are how a picture reads to a classifier trained on web captions, for people who don't exist. They say something about the image model and about CLIP, and nothing about any real person.
  Both measuring and rebalancing them are research tools, not a way to decide what a fair picture looks like.
- **Nothing here was checked by a person.** We checked CLIP against itself with a second wording, not against human ratings.

## Further research

- **A second block.** Train a dictionary on `up_blocks.0.attentions.0` or the mid block and redo the feature table. Do the same attributes live in the same block?
- **Other steps.** Train at step 0 and at step 3. Where do the attribute features appear first, and at which step does clamping them matter?
- **Other attributes.** `attribute_scores` takes any labels. Try a second profession, or "a photo of a house" with "old" and "new".
- **Compare with released dictionaries.** Surkov et al. released dictionaries for SDXL-Turbo's blocks. Load one, encode the same activations, and compare which concepts the features of the two dictionaries pick out.

## Reading

- Gao et al., *Scaling and Evaluating Sparse Autoencoders* (2024): the top-k sparse autoencoder used here.
- Surkov, Mikhailov, Beliakov et al., *Unpacking SDXL Turbo: Interpreting Text-to-Image Models with Sparse Autoencoders* (arXiv 2410.22366, 2024): dictionaries on SDXL-Turbo's cross-attention blocks, and what each block does.
- Shi et al., *Dissecting and Mitigating Diffusion Bias via Mechanistic Interpretability* (CVPR 2025): DiffLens, finding and steering the features that decide an attribute.
- Sauer, Lorenz, Blattmann and Rombach, *Adversarial Diffusion Distillation* (2023): how SDXL-Turbo draws in few steps.
- Kärkkäinen and Joo, *FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age for Bias Measurement and Mitigation* (WACV 2021): the ethnicity labels, and why they are a coarse measurement.
'''
