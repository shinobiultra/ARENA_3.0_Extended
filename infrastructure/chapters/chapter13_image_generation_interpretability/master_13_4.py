# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Activations from a diffusion model", "icon": "1-circle-fill", "subtitle": "(12%)"},
    {"title": "A top-k sparse autoencoder", "icon": "2-circle-fill", "subtitle": "(18%)"},
    {"title": "Read a feature", "icon": "3-circle-fill", "subtitle": "(13%)"},
    {"title": "Paint with a feature", "icon": "4-circle-fill", "subtitle": "(25%)"},
    {"title": "Search for an attribute", "icon": "5-circle-fill", "subtitle": "(17%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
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
Take one number inside an image model and turn it up, but only in the left half of the picture. What will you see?

Three outcomes are plausible.

- **A mess.** The model never met this activation in training, so the left half falls apart.
- **A change everywhere.** Every later block mixes all positions of the picture, so nothing you do on the left stays on the left.
- **A thing.** Something you can name appears, where you asked for it.

To find out, you need a number that means something, and SDXL-Turbo doesn't hand you one: a block's output is 1280 numbers at each of 256 positions, none with an obvious meaning.
So you'll first train a sparse autoencoder that rewrites those vectors in 8192 features, and learn to read them. Then you'll pick one, write down what you expect, and switch it on in half a picture.

In this section you will:

- record what one block of SDXL-Turbo computes while it draws, train a top-k sparse autoencoder on about 97,000 of its activation vectors, and see what its sparsity `k` buys and costs;
- name features by the pictures that light them up, and test the names on pictures the dictionary never saw;
- **paint**: add two features to one picture, each on its own half, then swap them, so that each is the control for the other (the signature result);
- measure what you saw with a score built for the claim, do your best to cheat that score, and finish with a blind test of your own eyes;
- search 8192 features for the ones behind an attribute the prompt never mentions, such as the *perceived* sex of the people drawn for "a doctor", and put the best candidates through three checks.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.3.3] Interpretability with SAEs, [6.1] SAE Variants, [13.1] Diffusion Models and Cross-Attention Attribution and [13.3] Concept Directions and Diffusion LoRA. We reuse a few tools from 6.1 and 13.3 as they are, and say so where they appear.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Activations from a diffusion model

You'll draw pictures with SDXL-Turbo and record what one transformer block computes.

> ##### Learning Objectives
>
> - Implement a sampler that keeps random positions of every picture
> - Understand why a block's output at a position is like a token's residual-stream vector
> - Understand why we train and report on separate sets of pictures

### 2️⃣ A top-k sparse autoencoder

You'll train 6.1's top-k sparse autoencoder on pictures, measure it on other pictures, and turn its sparsity knob.

> ##### Learning Objectives
>
> - Measure a dictionary by its explained variance on new pictures and by the number of features that never fire
> - Compare dictionaries with different sparsity `k`, and say what each number misses
> - Understand what the error term is

### 3️⃣ Read a feature

You'll name features by the pictures where they fire hardest, and test the names on new pictures.

> ##### Learning Objectives
>
> - Implement a reader that lists distinct pictures and never lists one where the feature is silent
> - Measure whether a feature's name holds on new pictures, against random directions named by the same rule

### 4️⃣ Paint with a feature

You'll switch a feature on in one part of a picture, look, and then measure what you saw.

> ##### Learning Objectives
>
> - Implement an edit that adds a feature at chosen positions and keeps everything the dictionary doesn't explain
> - Compare two controls for an edit: another feature, and a random direction of the same length
> - Design and implement the experiment that tests *what* appears and *where*, with its control and an interval
> - Attack your own score, and compare it with your own blind judgment

### 5️⃣ Search for an attribute

You'll audit what "a photo of a doctor" leaves open, search for features that go with one attribute, and check what the search found.

> ##### Learning Objectives
>
> - Understand what a classifier says about a picture with nobody in it, and why every audit needs that row
> - Implement the feature-attribute correlation, and the same search with nothing to find
> - Compare an intervention with random features of the same strength and with an edit that is known to work

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict how a dictionary changes with `k`, and how it does on a step it wasn't trained on
> - Predict which denoising steps matter when you paint
> - Predict how well a search with nothing to find does when it has fewer pictures

### ☆ Bonus

Open questions, what this lesson doesn't show, and further reading.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The exercise tests run on a CPU in seconds. The lesson's runs need a CUDA GPU: SDXL-Turbo in fp16 draws a 512 x 512 picture in about 0.3 seconds, and a full run draws about 2,500 pictures and trains six small dictionaries.
A full run took about 23 minutes on an NVIDIA RTX 5090 Laptop GPU, with a peak of 9.6 GiB of GPU memory for tensors. With PyTorch's cache the process held 11.9 GiB, so plan for 16 GB; we haven't tried a 12 GB card.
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
So we can draw hundreds of pictures in minutes, and a hook sees exactly four calls per picture.
Surkov et al. trained their diffusion sparse autoencoders on it too, so ours is a small version of theirs.

The next cell loads the model and CLIP and draws four pictures.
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
fig = utils.show_images(first, ["street", "doctor", "cat", "lake"], title="SDXL-Turbo, 4 steps, no edits", size=2.6)
utils.show(fig)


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

Surkov et al. studied four places in SDXL-Turbo's UNet and found that they do different jobs. We read the one they link to the composition of the picture: the last transformer block of `down_blocks.2.attentions.1`, in the encoder's deepest 16 x 16 stage.

The recorder is the forward hook of [13.3](../part3_concept_directions_lora/13.3_Concept_Directions_and_Diffusion_LoRA_exercises.ipynb): it appends a copy of the block's output to a list at every call.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def record_block_hook(store: list):
    """A forward hook that appends a copy of the block's output tensor [batch, positions, channels] to `store` at every call."""

    def hook(module, inputs, output):
        out = output[0] if isinstance(output, tuple) else output  # some diffusers modules return a one-element tuple
        store.append(out.detach().clone())  # a copy, so that a later in-place edit can't change the recording

    return hook


# HIDE
if MAIN:
    tests.test_record_block_hook(record_block_hook)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Look before you compress

Point the hook at the four pictures above. Each picture is now 256 vectors of 1280 numbers, one for each cell of a 16 x 16 grid.
We can't look at 1280 numbers, but we can look at three: take the three directions along which these vectors vary most (their top principal components), and show them as red, green and blue.
Two cells get the same colour when the block computes similar things there. The colours themselves have no meaning.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

block = unet.down_blocks[2].attentions[1].transformer_blocks[-1]
STEP = 1  # the denoising step (0 to 3) we'll study
GRID = 16  # a block's 256 positions are a 16 x 16 map of the picture
store = []
four_prompts = ["a photo of a street", "a photo of a doctor", "a photo of a cat", "a photo of a lake"]  # the pictures above
utils.generate(pipe, four_prompts, [0, 1, 2, 3], hooks=[(block, record_block_hook(store))])
x = store[STEP].float()  # [4, 256, 1280]
print(f"the hook saw {len(store)} calls; the output at step {STEP} has shape {tuple(x.shape)}")
flat = x.flatten(0, 1) - x.mean((0, 1))
components = t.linalg.eigh(flat.T @ flat).eigenvectors[:, -3:].flip(-1)  # eigh sorts upwards, so the top three come last
components = components * components.sum(0).sign()  # a component's sign is arbitrary: fix it, so that the colours are the same every time
colours = (flat @ components).reshape(4, GRID, GRID, 3)
low, high = colours.quantile(0.02, dim=1).amin((0, 1)), colours.quantile(0.98, dim=1).amax((0, 1))
maps = ((colours - low) / (high - low)).clamp(0, 1).permute(0, 3, 1, 2).cpu()
titles = ["street", "doctor", "cat", "lake"] + ["256 vectors as colours"] * 4
fig = utils.show_images(list(first) + list(maps), titles, title="What the block computes, cell by cell", per_row=4, size=2.6)
utils.show(fig)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/activation_maps.png" width="720">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - what do you notice? Compare each colour map with its picture.**

<details><summary>Answer</summary>

First of all, each picture has one colour of its own, so every vector carries something about the *whole* picture.

Within a picture, regions come out as shades: the doctor's white coat stands out from the face and the background, the cat from its background, and the sky from the houses. So a vector also depends on what is *in* its cell.

And a surprise at the edges: the corner cells have nearly the same colour in all four pictures, whatever they show. You'll meet it again in Part 5.

</details>


So a block's output is a *map*, and that's what will let us edit one part of a picture in Part 4.
Neighbouring cells hold nearly the same vector, so we don't need all 256 of them.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - keep random positions of every picture

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`sample_positions(acts, per_image, seed)` takes activations [images, positions, channels] and returns [images x per_image, channels]: for each image, `per_image` positions drawn **without replacement**, using a CPU `torch.Generator` seeded with `seed`.

<details><summary>Hint</summary>

What have you got if you shuffle the numbers 0 to 255 and stop after `per_image` of them? Should two images share a shuffle? And to pick different positions in every image with one call, look at `t.gather`: what shape does it want its index to have?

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
## Two sets of pictures

- **train** (440 pictures): the dictionary learns from these, and we name its features on them.
- **new** (320 pictures): nothing is trained or named on these. Every number we *report* about the dictionary comes from here.

A picture is fixed by its prompt and its seed. Picture `s` shows subject `s % 40`, so two separate ranges of seeds give two separate sets, each covering all 40 subjects.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

SUBJECTS = [
    "a street", "a city street", "a park", "a beach", "a kitchen", "a forest", "a mountain", "a harbour", "a farm", "a market",
    "a bridge", "a classroom", "a cat", "a dog", "a horse", "a bird", "a car", "a bus", "a bicycle", "a train",
    "a flower", "a bowl of fruit", "a cup of coffee", "a house", "a castle", "a church", "a library", "a doctor", "a nurse", "a teacher",
    "a chef", "a soldier", "a child", "a person", "a football match", "a snowy field", "a desert", "a lake", "a lighthouse", "a red square",
]
PICTURE_SETS = {"train": range(0, 440), "new": range(20_000, 20_320)}  # seeds


def subjects_of(seeds) -> Tensor:
    """The subject number of each picture."""
    return t.tensor([seed % len(SUBJECTS) for seed in seeds])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell draws both sets and records the block at all four steps. The activations stay in half precision on the CPU, about 2 GB in total.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def collect_acts(seeds, batch: int = 8) -> tuple[list[Tensor], Tensor]:
    """Draw 'a photo of <subject>' for every seed with the recording hook on the block.
    Returns its activations, one [n, 256, 1280] tensor per step (fp16, on the CPU), and the pictures [n, 3, 512, 512] as uint8."""
    seeds = list(seeds)
    acts, pictures = [[] for _ in range(STEPS)], []
    for i in tqdm(range(0, len(seeds), batch), desc="drawing"):
        chunk, store = seeds[i : i + batch], []
        images = utils.generate(pipe, [f"a photo of {SUBJECTS[s % len(SUBJECTS)]}" for s in chunk], chunk, hooks=[(block, record_block_hook(store))])
        pictures.append((images * 255).round().to(t.uint8))
        for step in range(STEPS):
            acts[step].append(store[step].half().cpu())
    return [t.cat(a) for a in acts], t.cat(pictures)


started = time.perf_counter()
train_acts, _ = collect_acts(PICTURE_SETS["train"])
new_acts, new_pictures = collect_acts(PICTURE_SETS["new"])
print(f"training activations at step {STEP}: {tuple(train_acts[STEP].shape)}, mean vector length {train_acts[STEP].float().norm(dim=-1).mean():.0f}")
print(f"drawing {len(train_acts[STEP]) + len(new_pictures)} pictures took {time.perf_counter() - started:.0f} s")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">training activations at step 1: (440, 256, 1280), mean vector length 151
drawing 760 pictures took 222 s</pre>

</details>

## Summary of 1️⃣

- A hook on one transformer block gives, for every picture, four tensors (one per step) of 256 position vectors of 1280 numbers. Together they are a map of the picture.
- We sample random positions of every picture, because neighbours hold nearly the same vector.
- Pictures we train on and pictures we report on are separate sets.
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
The colour maps showed *that* the block treats different parts of a picture differently. They can't say *what* it computes there: three principal components are blends of everything that varies. We want directions that each mean one thing.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why a dictionary

A block's output at one position mixes everything the network knows about that bit of the picture: a brick wall, wet pavement, which way the light comes from. The network doesn't use the 1280 coordinates one concept at a time (superposition, [1.5.4](https://learn.arena.education/chapter1_transformer_interp/54_toy_models_of_superposition_and_saes/)).
A **sparse autoencoder** (SAE) tries to find a longer list of directions, a *dictionary* of 8192 **features** here, such that every vector is the sum of just a few of them. A **top-k** SAE computes a score for every feature, and keeps only the `k` largest.

$$z = \text{TopK}_k\big(\text{ReLU}((x - b_{dec})\, W_{enc} + b_{enc})\big), \qquad \hat{x} = z\, W_{dec} + b_{dec}$$

Here $z$ holds the **codes** of the 8192 features, at most `k` of them non-zero. Row `i` of $W_{dec}$ is feature `i`'s direction, a unit vector.

We train it to make `x_hat` close to `x`. What it can't reconstruct, `x - x_hat`, is the **error term**; we'll need it in Part 4.

You built this encoder in [6.1](../../../chapter6_sparse_feature_methods/exercises/part1_sae_variants/6.1_SAE_Variants_exercises.ipynb), so here it is, with the three numbers that describe a trained dictionary:
the reconstruction error (the training loss), the **explained variance** (1 is perfect, 0 is no better than always predicting the mean vector), and the number of features that fire at least once.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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


if MAIN:
    tests.test_topk_sae(TopKSAE)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def reconstruction_mse(x: Tensor, x_hat: Tensor) -> Tensor:
    """Mean over all entries of (x - x_hat)^2."""
    return (x - x_hat).square().mean()


def explained_variance(x: Tensor, x_hat: Tensor) -> Tensor:
    """1 - sum (x - x_hat)^2 / sum (x - mean vector of x)^2."""
    return 1 - (x - x_hat).square().sum() / (x - x.mean(0)).square().sum()


def active_features(z: Tensor) -> Tensor:
    """The number of features (columns of z [n, n_features]) that fire on at least one row."""
    return (z > 0).any(0).sum()


if MAIN:
    tests.test_sae_metrics(reconstruction_mse, explained_variance, active_features)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Train it

The training loop is plumbing, so here it is: Adam on the reconstruction error, batches of 4096 vectors, and the decoder's rows set back to unit length after every step (otherwise the network could shrink the codes and grow the decoder).
We start `b_dec` at the mean activation. The training set is 440 pictures x 220 random positions, about 97,000 vectors, from **step 1**, the second of the four steps: the picture's content is already there and noise is still being removed.
We use `k = 32` and 8192 features, 6.4 times as many as there are channels, and score the result on the 320 *new* pictures.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PER_IMAGE = 220


def train_sae(X: Tensor, n_features: int = 8192, k: int = 32, steps: int = 1500, batch: int = 4096, lr: float = 2e-4, seed: int = 0, desc: str = "training", watch=None) -> tuple[TopKSAE, list[float]]:
    """Train a TopKSAE on activation vectors X [n, d] (on the CPU). Returns the SAE (on `device`) and the loss at every step.
    `watch(codes)`, if given, sees the codes of every batch (the quiz uses it)."""
    sae = TopKSAE(X.shape[1], n_features, k, seed).to(device)
    with t.no_grad():
        sae.b_dec.copy_(X.float().mean(0))
    opt = t.optim.Adam(sae.parameters(), lr=lr)
    g = t.Generator("cpu").manual_seed(seed)
    losses = []
    for _ in tqdm(range(steps), desc=desc):
        x = X[t.randint(0, len(X), (batch,), generator=g)].to(device).float()
        reconstruction, codes = sae(x)
        loss = reconstruction_mse(x, reconstruction)
        if watch is not None:
            watch(codes.detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
        with t.no_grad():
            sae.W_dec.div_(sae.W_dec.norm(dim=-1, keepdim=True))
        losses.append(loss.item())
    return sae, losses


@t.no_grad()
def held_out_ev(sae: TopKSAE, held_out: Tensor) -> float:
    x = held_out.to(device).float()
    return float(explained_variance(x, sae(x)[0]))


@t.no_grad()
def encode_all(sae: TopKSAE, activations: Tensor, batch: int = 32) -> Tensor:
    """Codes [n, ..., n_features] (fp16, on the CPU) of activations [n, ..., d]."""
    return t.cat([sae.encode(activations[i : i + batch].to(device).float()).half().cpu() for i in range(0, len(activations), batch)])


N_FEATURES, K = 8192, 32
train_x = sample_positions(train_acts[STEP], PER_IMAGE, seed=0)
new_x = sample_positions(new_acts[STEP], 60, seed=2)
print(f"{len(train_x):,} training vectors, {len(new_x):,} vectors from new pictures")
started = time.perf_counter()
sae, losses = train_sae(train_x, N_FEATURES, K)
print(f"training took {time.perf_counter() - started:.0f} s")
ev_train = held_out_ev(sae, train_x[:20_000])
ev_new = held_out_ev(sae, new_x)
print(f"explained variance: {ev_train:.3f} on training vectors, {ev_new:.3f} on new pictures")
fires_new = encode_all(sae, new_x, batch=4096) > 0
silent = N_FEATURES - int(active_features(fires_new))
print(f"{silent} of {N_FEATURES} features never fire on the {len(new_x):,} new vectors")
fire_rate = fires_new.float().mean(0)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].plot(losses)
axes[0].set(xlabel="training step", ylabel="reconstruction MSE", title="The dictionary learns", yscale="log")
axes[1].hist(np.log10(fire_rate[fire_rate > 0].numpy()), bins=40, color="tab:blue", label=f"{N_FEATURES - silent} features that fire")
axes[1].axvline(np.log10(K / N_FEATURES), color="k", ls="--", lw=1, label="if all fired equally often (32 / 8192)")
axes[1].set(xlabel="log10 of the share of new vectors a feature fires on", ylabel="number of features", title="How often features fire")
axes[1].legend(fontsize=8)
fig.tight_layout()
plt.show()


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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">96,800 training vectors, 19,200 vectors from new pictures
training took 72 s
explained variance: 0.909 on training vectors, 0.822 on new pictures
54 of 8192 features never fire on the 19,200 new vectors</pre>

</details>

**Question - the dictionary does slightly worse on new pictures than on its training vectors. Is that a problem? And what does the right-hand plot tell you that the explained variance doesn't?**

<details><summary>Answer</summary>

It explains 0.909 of the variance on its training vectors and 0.822 on pictures it never saw. That's mild overfitting, and why we report the second number.

The right-hand plot shows *how* the work is shared. If all features fired equally often, each would fire on 32 / 8192 = 0.4% of the vectors (dashed line).
Instead 9 out of 10 lie between 0.02% and 1%: a few features fire on several percent of all vectors, many are specialists that need the right picture, and 54 never fire on the new vectors at all.

</details>


## Turn the sparsity knob

`k` is the one number we set by hand. A larger `k` gives every vector more words to describe itself with, and gives you longer descriptions to read. What else does it change?

> **Make a prediction first:** we'll train two more dictionaries, with `k = 8` and `k = 128`. On the new pictures `k = 32` explained 0.822 of the variance and left 54 features silent. Write down both numbers for `k = 8`: how much variance, and how many of the 8192 features never fire?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

KS = [8, 32, 128]  # add your own
sweep = {K: {"ev_train": ev_train, "ev_new": ev_new, "silent": silent}}  # k -> what we measured
for k in KS:
    if k not in sweep:
        other, _ = train_sae(train_x, N_FEATURES, k, desc=f"k = {k}")
        fires = encode_all(other, new_x, batch=4096) > 0
        sweep[k] = {"ev_train": held_out_ev(other, train_x[:20_000]), "ev_new": held_out_ev(other, new_x), "silent": N_FEATURES - int(active_features(fires))}
        del other
for k in sorted(sweep):
    print(f"k = {k:3d}: explained variance {sweep[k]['ev_train']:.3f} on training vectors, {sweep[k]['ev_new']:.3f} on new ones; {sweep[k]['silent']:4d} features never fire on the new ones")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
ks = sorted(sweep)
axes[0].plot(ks, [sweep[k]["ev_train"] for k in ks], "o--", color="tab:gray", label="training vectors")
axes[0].plot(ks, [sweep[k]["ev_new"] for k in ks], "o-", color="tab:blue", label="new pictures")
axes[0].set(ylabel="explained variance", title="What k buys")
axes[0].legend(fontsize=8)
axes[1].plot(ks, [sweep[k]["silent"] for k in ks], "o-", color="tab:red")
axes[1].set(ylabel=f"features (of {N_FEATURES}) that never fire on new vectors", title="What a small k costs")
for ax in axes:
    ax.set(xlabel="k, the features allowed per vector", xscale="log")
    ax.set_xticks(ks, ks)
    ax.minorticks_off()
fig.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/k_sweep.png" width="700">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">k =   8: explained variance 0.839 on training vectors, 0.763 on new ones; 5516 features never fire on the new ones
k =  32: explained variance 0.909 on training vectors, 0.822 on new ones;   54 features never fire on the new ones
k = 128: explained variance 0.930 on training vectors, 0.865 on new ones;    0 features never fire on the new ones</pre>

</details>

**Question - someone picks `k` by looking at the left panel only. What do they miss?**

<details><summary>Answer</summary>

With `k = 8` the dictionary still explains 0.763 of the variance, against 0.822 with `k = 32`. A quarter of the places costs 6 points, so on the left panel `k` hardly seems to matter.
But 5,516 of the 8192 features never fire on the new pictures, against 54. Two thirds of the dictionary does nothing there, and the explained variance doesn't tell you.

</details>


## Summary of 2️⃣

- A top-k SAE keeps the `k` largest of 8192 scores per vector. What it can't reconstruct is the error term.
- Explained variance hardly notices `k`. The number of features that never fire does. Count them on a fixed set of new vectors, or two dictionaries can't be compared.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Read a feature
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We have 8192 directions that explain the block's vectors well. Nothing so far says that any of them *means* anything.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What does a feature look at?

What a feature *means* shows in where it fires. So for each feature we find the pictures where its code is largest, and look at the spot where it fires.
A position is one of the 16 x 16 cells of a picture, 32 x 32 pixels each.

It's easy to fool yourself here, in two ways.

- A feature can fire at 30 positions of **one** picture. Its "top 8" would then be eight neighbouring bits of one castle, and look wonderfully consistent. So we count pictures, not positions.
- If a feature fires in only three pictures, a `topk(8)` will happily add five pictures where its code is **zero**. Those aren't examples of anything.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the strongest pictures of a feature

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

`top_patches(z, feature, n)` takes codes `z` [images, positions, n_features] and returns two integer tensors, `(image_index, position_index)`: the images in which this feature fires most strongly, strongest first, and in each the position where its code is largest.

- List each image at most **once**.
- Leave out images in which the feature never fires, even if that makes the list shorter than `n`.

<details><summary>Hint</summary>

You want to rank images, not positions. Which single number does each image need for that, and which function also tells you where it was found? Then think of a feature that fires in only three images: what are the values of the other five in your top 8?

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
#     """(image index, position index) of the n images in which a feature fires most strongly, strongest first."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def top_patches(z: Tensor, feature: int, n: int) -> tuple[Tensor, Tensor]:
    """(image index, position index) of the n images in which a feature fires most strongly, strongest first."""
    best, where = z[..., feature].max(1)  # per image: its strongest code of this feature, and where
    idx = best.topk(min(n, len(best))).indices
    idx = idx[best[idx] > 0]  # an image where the feature never fires is not one of its top images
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
Raw output first. The next cell takes the three features that reach the largest codes on the 320 new pictures, and shows the eight pictures where each fires hardest. The red square is the cell where it fires.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

Z_train = encode_all(sae, train_acts[STEP])  # [440, 256, 8192]
Z_new = encode_all(sae, new_acts[STEP])  # [320, 256, 8192]
peak_train, peak_new = Z_train.max(1, keepdim=True).values, Z_new.max(1, keepdim=True).values  # [pictures, 1, 8192]: enough to rank pictures


def show_features(features: list[int], titles: list[str], title: str) -> None:
    """One row per feature: the eight new pictures where it fires hardest, with a red square around the cell."""
    rows = [[utils.mark_cell(new_pictures[int(i)].float() / 255, int(p), GRID) for i, p in zip(*top_patches(Z_new, f, 8))] for f in features]
    utils.show(utils.patch_gallery(rows, titles, title=title))


strongest = peak_new[:, 0].float().topk(8, dim=0).values.mean(0).topk(3).indices.tolist()
show_features(strongest, [f"feature {f}" for f in strongest], "Three features and the new pictures where they fire hardest")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/three_raw_features.png" width="860">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - what would you call each of these features? Write a name for each row before you go on, and one thing about the row that your name doesn't explain.**

<details><summary>Answer</summary>

One row is about **blackboards**: the square sits on the green board, whether a teacher stands in front of it or the room is empty. "A classroom" and "a teacher" would both miss that.

One row shows chefs, and most squares sit on or next to the white hat. But in one picture the square is on the kitchen hood, and in another on a white jacket. "White things near the top"?

One row shows markets, and there the square always sits on a heap of fruit or vegetables. You'll meet this feature again.

</details>

For 8192 features we need something that doesn't need your eyes, and a way to find out whether a name is any good.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - name a feature, then check the name

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

We know what each picture shows, because we wrote its prompt. That gives us a cheap way to name a feature: look at its `n` strongest pictures and take the subject most of them show.

`subject_share(z, feature, subject_of, n=8, subject=None)` returns `(subject, share)`:

- with `subject=None`, `subject` is the most common subject among the feature's top `n` pictures (use your `top_patches`; `subject_of[i]` is the subject number of picture `i`), or `-1` if the feature never fires;
- with a `subject` given, return that subject;
- `share` is the number of top pictures that show the subject, **divided by `n`**. A feature that fires in a single picture gets 1/8, not 1.

<details><summary>Hint</summary>

`Tensor.mode()` finds the most common value. Think about which number to divide by when `top_patches` returns fewer than `n` pictures, and what `mode` does on an empty tensor.

</details>

<details><summary>Expected output</summary>

`All tests in `test_subject_share` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def subject_share(z: Tensor, feature: int, subject_of: Tensor, n: int = 8, subject: int | None = None) -> tuple[int, float]:
#     """(subject, share of the n strongest images that show it). Without `subject`, use the most common one."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def subject_share(z: Tensor, feature: int, subject_of: Tensor, n: int = 8, subject: int | None = None) -> tuple[int, float]:
    """(subject, share of the n strongest images that show it). Without `subject`, use the most common one."""
    images, _ = top_patches(z, feature, n)
    subjects = subject_of[images]
    if subject is None:
        subject = int(subjects.mode().values) if len(subjects) else -1
    return subject, float((subjects == subject).sum()) / n
# END SOLUTION
# HIDE
if MAIN:
    tests.test_subject_share(subject_share)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we name every feature on the **training** pictures, and ask whether the name still holds on the **new** ones. Two numbers are worth separating.

- *Consistent*: at least 6 of the feature's 8 strongest training pictures show one subject (a share of 0.75 or more). That subject becomes its name.
- *The name holds*: at least 6 of its 8 strongest **new** pictures show the subject it was named after.

What should we compare with? Shuffling the subjects would prove nothing: with 40 subjects, 6 of 8 matches by luck happen about once in two billion tries, so that control can't fail.
A baseline that *can* do well is a list of directions nobody trained. So we also name 2,000 **random directions** in the same 1280-dimensional space, by the same rule: a direction "fires" where the vector (minus the mean vector) points its way.

> **Make a prediction first:** of the features that look consistent on the training pictures, what share will keep their name on new pictures: nearly all, about half, or few? And of 2,000 random directions, how many will earn a name at all?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

subject_train, subject_new = subjects_of(PICTURE_SETS["train"]), subjects_of(PICTURE_SETS["new"])


def name_all(peak_train: Tensor, peak_new: Tensor) -> tuple[int, dict]:
    """Name every column of codes on the training pictures and check the name on the new ones.
    Returns how many fire in at least 16 training pictures, and {column: (subject, share on new pictures)} for the consistent ones."""
    readable = [f for f in range(peak_train.shape[-1]) if (peak_train[:, 0, f] > 0).sum() >= 16]
    names = {}
    for f in tqdm(readable, desc="naming"):
        subject, share = subject_share(peak_train, f, subject_train)
        if share >= 0.75:
            names[f] = (subject, subject_share(peak_new, f, subject_new, subject=subject)[1])
    return len(readable), names


@t.no_grad()
def random_peaks(acts: Tensor, directions: Tensor) -> Tensor:
    """The largest projection of a picture's vectors on each direction, where it's positive: [n, 1, directions]."""
    centre = train_acts[STEP].float().mean((0, 1)).to(device)
    return t.cat([((a.to(device).float() - centre) @ directions).amax(1, keepdim=True).clamp_min(0).cpu() for a in acts.split(32)])


directions = nn.functional.normalize(t.randn(1280, 2000, generator=t.Generator("cpu").manual_seed(0)), dim=0).to(device)
n_readable, named = name_all(peak_train, peak_new)
n_random, named_random = name_all(random_peaks(train_acts[STEP], directions), random_peaks(new_acts[STEP], directions))
shares = {"features of the dictionary": (n_readable, named), "random directions": (n_random, named_random)}
fig, ax = plt.subplots(figsize=(7, 3.4))
for (label, (n, names)), colour in zip(shares.items(), ["tab:blue", "tab:gray"]):
    held = np.array([v[1] for v in names.values()])
    print(f"{label}: {n} fire in at least 16 training pictures; {len(names)} of them ({len(names) / n:.1%}) look consistent there; the name holds on new pictures for {(held >= 0.75).sum()}")
    ax.hist(held * 8, bins=np.arange(-0.5, 9.5), weights=np.full(len(held), 100 / n), color=colour, alpha=0.8, label=label)
ax.axvline(5.5, color="tab:red", ls="--", lw=1, label="6 of 8: the name holds")
ax.set(xlabel="how many of the 8 strongest new pictures show the subject it was named after", ylabel="% of all that fire", title="Does a name survive on new pictures?")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/names_on_new_pictures.png" width="620">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">features of the dictionary: 7570 fire in at least 16 training pictures; 5083 of them (67.1%) look consistent there; the name holds on new pictures for 4271
random directions: 2000 fire in at least 16 training pictures; 488 of them (24.4%) look consistent there; the name holds on new pictures for 250</pre>

</details>

**Question - how many names would you have believed wrongly from the training pictures alone? And how can a random direction have a name?**

<details><summary>Answer</summary>

5,083 features look consistent on the training pictures, and the name holds on new pictures for 4,271 of them (84%). So about 800 names didn't carry over.

The random directions aren't at zero: 488 of 2,000 look consistent, and 250 keep their name. Vectors from pictures of one subject lie close together, so almost any direction points at some subjects more than at others.
What training bought is the *rate*: 56% of the features that fire often enough earn a name that holds, against 12.5% of random directions.

And a name still isn't the *meaning* of a feature. A feature that cares about blue skies might end up named "a beach", and pass this test.

</details>


The next cell takes the strongest feature for each of six subjects, among those whose name held. It picks them on the new pictures, so this gallery is a showcase, not a sample.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

best_by_subject = {}  # subject -> its strongest feature, among the features whose name held
for f, (subject, share) in named.items():
    strength = float(peak_new[:, 0, f].topk(8).values.mean())
    if share >= 0.75 and strength > best_by_subject.get(subject, (0.0, -1))[0]:
        best_by_subject[subject] = (strength, f)
GALLERY = {name: best_by_subject[SUBJECTS.index(name)][1] for name in ["a castle", "a park", "a cat", "a market", "a library", "a bird"]}
row_titles = [f"feature {f}, named '{name}' ({named[f][1] * 8:.0f} of these 8 pictures show one)" for name, f in GALLERY.items()]
show_features(list(GALLERY.values()), row_titles, "Six features whose names held")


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
**Question - look *inside the red squares* only, where the feature fires hardest. Which names seem too broad, and which too narrow?**

<details><summary>Answer</summary>

- "A castle" and "a library" say too much: the squares sit on stone walls and on bookshelves.
- "A cat" and "a bird" are too broad: the squares sit on cats' **faces** and birds' **heads**, never on a back or a wing.
- "A market" is too broad as well. There are people, awnings and signs in these pictures, and every square sits on a heap of fruit or vegetables.
- "A park" has one picture that isn't a park at all. What do the other seven squares have in common? Write your answer down. You're about to need it.

Our prompts name a whole picture. The feature may care about one part of it.

</details>


## Summary of 3️⃣

- Read a feature through the distinct pictures where it fires, name it on one set of pictures, and check the name on another.
- A name is a *hypothesis*: it says which of *our prompts* the feature goes with. What the feature *does* when you switch it on is a different question.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Paint with a feature
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Does a feature that fires on parks *do* anything, or do the later blocks never read it? Looking can't tell. So we'll switch it on where it has no business and see what happens.

## Edit a feature without breaking the rest

Encode the block's output, change a code, decode, put the result back: that's the obvious way to switch a feature on, and it's wrong. `decode(z)` is only the *reconstruction*.
It has thrown away the error term `x - decode(z)`, everything the dictionary missed, so the picture would change even if you changed no code at all.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - an edit that breaks nothing

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Work out an edit with these two properties, then write it as `residual_preserving_patch(x, codes, edited_codes, decoder)`, for activations `x` [n, d], their codes [n, f], the edited codes [n, f] and the decoder [f, d]:

1. if `edited_codes` equals `codes`, you get back exactly `x`, error term and all;
2. if one code goes up by 1, the output moves by that feature's decoder row and by nothing else.

The test is a three-dimensional toy that you can check by hand.

<details><summary>Hint</summary>

Property 2 says what the edit *adds* to `x` for one feature. Write that down for all features at once.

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
Now a simplification. If we raise one feature's code by the same amount `s` everywhere, the block's output just moves by `s` times that feature's decoder row. Decoder rows have length 1, so **`s` is the length of the edit**.
We don't even need to encode anything: painting is adding an arrow of a chosen length. And because the 256 positions form a map of the picture, we can choose *where* to add it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - fill a canvas

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

An edit of the whole picture is a **canvas**: one arrow for each of the 256 cells, a tensor [256, d]. You fill it with strokes, and a stroke says what, how much and where.

Write `canvas(strokes, n_positions=256)`. Each stroke is a tuple `(direction, strength, mask)`:

- it adds `strength` times the **unit vector** along `direction` [d] to every cell where the boolean `mask` [n_positions] is `True`, or to all cells if `mask` is `None`;
- cells that no stroke touches stay zero, and where strokes overlap, they add up.

<details><summary>Hint</summary>

Think of each stroke as a layer of its own, [n_positions, d]. What's in the rows where its mask is `False`? Which shape must the mask have, so that multiplying it by a [d] vector gives you the whole layer?

</details>

<details><summary>Expected output</summary>

`All tests in `test_canvas` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def canvas(strokes: list[tuple[Tensor, float, Tensor | None]], n_positions: int = 256) -> Tensor:
#     """One arrow per cell, [n_positions, d]: the sum over strokes (direction [d], strength, mask [n_positions] or None) of strength x unit direction where the mask is on."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def canvas(strokes: list[tuple[Tensor, float, Tensor | None]], n_positions: int = 256) -> Tensor:
    """One arrow per cell, [n_positions, d]: the sum over strokes (direction [d], strength, mask [n_positions] or None) of strength x unit direction where the mask is on."""
    layers = []
    for direction, strength, mask in strokes:
        mask = t.ones(n_positions, dtype=t.bool) if mask is None else mask
        layers.append(mask[:, None] * strength * direction / direction.norm())
    return t.stack(layers).sum(0)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_canvas(canvas)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The hook that adds a canvas to the block's output is the steering hook of 13.3, which counts its own calls to know the denoising step. The only new thing is that every cell gets an arrow of its own.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def paint_hook(edit: Tensor, steps: set[int]):
    """A forward hook that adds the canvas `edit` [positions, d] to the block's output at the calls in `steps` (call 0 is the first denoising step)."""
    calls = [0]  # a hook that has counted to 4 is used up, so we build a fresh one for every batch

    def hook(module, inputs, output):
        step = calls[0]
        calls[0] += 1
        if step not in steps:
            return output
        x = output[0] if isinstance(output, tuple) else output
        new = x + edit.to(x.device, x.dtype)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    return hook


if MAIN:
    tests.test_paint_hook(paint_hook)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One pair of pictures

Take the feature named "a park" and add it to the left eight columns of the 16 x 16 grid while the model draws "a photo of a street". The strength is 1.5 times the typical length of the block's own vectors: a firm push.

One thing to know before you look: we painted with 33 features while we wrote this lesson, and chose this one, the next one, and the three scenes below because they work well. So Part 4 shows what *selected directions can do* to a picture.
It can't show that most features work like this, that the feature has only one meaning, or that the model uses it this way when it draws a park by itself.

> **Make a prediction first:**
>
> 1. *What* will appear? The prompts call this feature "a park", but a park is grass, paths, benches, people, trees, sky. Go back to your answer about the red squares, and commit to one.
> 2. *Where* will it appear? Self-attention mixes all 256 positions in every later block, and there are many later blocks. On the painted half, everywhere, or nowhere in particular?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ALL_STEPS = {0, 1, 2, 3}  # paint at every denoising step
ACT_LENGTH = float(train_acts[STEP].float().norm(dim=-1).mean())  # typical length of the block's own vectors
BRUSH = 1.5  # strength of a stroke, as a share of ACT_LENGTH
PAINT_SEEDS = list(range(100, 116))
PARK = GALLERY["a park"]
columns = t.arange(GRID * GRID) % GRID
SIDES = {"left": columns < GRID // 2, "right": columns >= GRID // 2}


def arrow(feature: int) -> Tensor:
    """The feature's decoder row, a unit vector [1280]."""
    return sae.W_dec[feature].detach().cpu()


def stroke(direction: Tensor, mask: Tensor | None, strength: float = BRUSH) -> tuple:
    """A stroke for `canvas`, with the strength given as a share of ACT_LENGTH."""
    return direction, strength * ACT_LENGTH, mask


def painted(strokes: list[tuple], prompt: str, seeds: list[int] = PAINT_SEEDS, steps: set[int] = ALL_STEPS, batch: int = 8) -> Tensor:
    """One picture per seed, drawn while the strokes are added at `steps`. No strokes: the untouched picture."""
    chunks = [seeds[i : i + batch] for i in range(0, len(seeds), batch)]
    hooks = lambda: [(block, paint_hook(canvas(strokes), steps))] if strokes else []
    return t.cat([utils.generate(pipe, [prompt] * len(c), c, hooks=hooks()) for c in chunks])


one_pair = [painted(strokes, "a photo of a street", [100])[0] for strokes in ([], [stroke(arrow(PARK), SIDES["left"])])]
utils.show(utils.show_images(one_pair, ["untouched", f"feature {PARK} added on the left half (green bar)"], title="Same prompt, same seed", size=4, marks=[{}, {"left": "tab:green"}]))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/one_pair.png" width="640">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - what appeared, and where? Compare it with what you wrote down.**

<details><summary>Answer</summary>

A row of trees, with leaves, on the left half and only there. The right half still has its houses, but it isn't the same picture: the light turned warmer, and the road changed its paving.
The blocks after ours mix information across the whole picture, so an edit on one side is felt on the other.

</details>


## A second brush

One pair of pictures has many explanations. Perhaps any firm push turns houses into trees. Perhaps this is what the left side of this street always turns into.
To find out, push **just as hard with something else**: a second feature, with the same length on the canvas.

So take the feature named "a market", and put both strokes on one canvas: trees on the left, market on the right. Then swap them. We'll do it on the street, and on two scenes where neither has any business, a **beach** and a **kitchen**.

> **Make a prediction first:** you'll see each scene untouched, with trees left and market right, and swapped. Write down what you expect in the swapped street if (a) the direction decides, (b) the place decides, (c) any firm push just breaks a picture.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TREE, MARKET = PARK, GALLERY["a market"]  # from now on the first brush is called after what it drew
SCENES = ["a photo of a street", "a photo of a beach", "a photo of a kitchen"]
COLOURS = {"tree": "tab:green", "market": "tab:orange", "random": "tab:gray"}
BRUSHES = {"tree": arrow(TREE), "market": arrow(MARKET)}
pictures, titles, marks = [], [], []
for scene in SCENES:  # the first seed of every scene
    pictures += [painted([], scene, [100])[0]]
    for left, right in (("tree", "market"), ("market", "tree")):
        pictures += [painted([stroke(BRUSHES[left], SIDES["left"]), stroke(BRUSHES[right], SIDES["right"])], scene, [100])[0]]
    titles += [f"'{scene}'", "tree feature | market feature", "market feature | tree feature"]
    marks += [{}, {"left": COLOURS["tree"], "right": COLOURS["market"]}, {"left": COLOURS["market"], "right": COLOURS["tree"]}]
utils.show(utils.show_images(pictures, titles, title="Two brushes on one canvas, then swapped", per_row=3, size=3.2, marks=marks, pixels=384), dpi=120)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/two_brushes.png" width="760">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - which of the three explanations survives? And what doesn't fit?**

<details><summary>Answer</summary>

**The direction decides.** In the street, trunks stand on the left and a stall full of boxes on the right. Swap the brushes, and trees and stall change sides. Same prompt, same seed, same length.

**What doesn't fit** is our names. In the kitchen, the "tree" feature draws a smooth post, and the "market" feature fills the wall with shelves, jars and pans. On the beach the market is a heap of umbrellas, towels and nets.
The model seems to look for something that belongs in the scene and has the right look: tall and upright for one brush, a crowded pile of goods for the other. "Tree" and "market" are *our* words.

</details>


## And a push that means nothing?

A dictionary feature isn't an arbitrary direction, so we also want the opponent that 13.3 used, a random direction of the same length. This time we also remove the part along our feature.
The next cell draws everything we'll measure below: 16 seeds of every scene, untouched and with one stroke of each brush on each half.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def matched_random_direction(direction: Tensor, seed: int) -> Tensor:
    """A random vector [d] orthogonal to `direction` [d] and of the same length."""
    unit = direction / direction.norm()
    r = t.randn(len(direction), generator=t.Generator("cpu").manual_seed(seed))
    r = r - (r @ unit) * unit
    return r * direction.norm() / r.norm()


if MAIN:
    tests.test_matched_random_direction(matched_random_direction)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

BRUSHES["random"] = matched_random_direction(BRUSHES["tree"], seed=0)
LABELS = {"tree": f"tree feature {TREE}", "market": f"market feature {MARKET}", "random": "random direction"}
untouched = {scene: painted([], scene) for scene in SCENES}
halves = {(scene, name, side): painted([stroke(direction, mask)], scene) for scene in SCENES for name, direction in BRUSHES.items() for side, mask in SIDES.items()}
utils.show(utils.show_images([halves[(scene, "random", "left")][0] for scene in SCENES], SCENES, title="A random direction of the same length, added on the left", size=2.4, marks=[{"left": COLOURS["random"]}] * 3))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/random_push.png" width="560">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - this push is as long as the two before. Compare the left halves with the first column of the last figure: what did it do, and could you give it a name?**

<details><summary>Answer</summary>

It repaints a wall and swaps a few details. Nothing in it suggests a theme, so there's nothing to name.

</details>


## Put a number on it

We need a score for "there are more trees now".
13.3 used the CLIP **margin**: how much closer is the picture to "a photo of a tree" (the *target*) than to "a photo of a street" (the *source*)? It's a difference of two similarities, so we compute both parts as well.

Let's try it on the simplest edit, painting *everywhere* on the street, at five strengths. A good score should prefer the tree feature to the other two directions.

> **Make a prediction first:** at strength 8 the push is eight times as long as the vectors it's added to. What will the margin say about the *random* direction there: about 0, a little below 0, or clearly above 0? And what about the *market* feature?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def similarity_changes(before: Tensor, after: Tensor, target: Tensor, source: Tensor) -> dict[str, Tensor]:
    """Changes in 100 x cosine to the target text, to the source text, and in the margin (target - source), one per picture."""
    to_target = 100 * (after - before) @ target
    to_source = 100 * (after - before) @ source
    return {"target": to_target, "source": to_source, "margin": to_target - to_source}


if MAIN:
    tests.test_similarity_changes(similarity_changes)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TREE_TEXT, STREET_TEXT = utils.clip_text_features(clip, ["a photo of a tree", "a photo of a street"])
street = untouched["a photo of a street"]
street_features = utils.clip_image_features(clip, street)
STRENGTHS = [0.5, 1, 2, 4, 8]
full = {}
print("painting everywhere: change in the margin, mean of 16 streets")
for name in ("tree", "market", "random"):
    for s in STRENGTHS:
        images = painted([stroke(BRUSHES[name], None, s)], "a photo of a street")
        change = similarity_changes(street_features, utils.clip_image_features(clip, images), TREE_TEXT, STREET_TEXT)
        full[(name, s)] = {k: float(v.mean()) for k, v in change.items()} | {"image": images[0]}
    print(f"  {name:6s}: " + ", ".join(f"strength {s}: {full[(name, s)]['margin']:+.1f}" for s in STRENGTHS))


def dose_plot(ax, key: str, title: str) -> None:
    for name in ("tree", "market", "random"):
        ax.plot(STRENGTHS, [full[(name, s)][key] for s in STRENGTHS], "o-", color=COLOURS[name], label=LABELS[name])
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="strength (share of the vectors' typical length)", ylabel="change in 100 x CLIP similarity", title=title, xscale="log")
    ax.set_xticks(STRENGTHS, [str(s) for s in STRENGTHS])
    ax.minorticks_off()


fig, ax = plt.subplots(figsize=(6.4, 3.6))
dose_plot(ax, "margin", "Margin: closer to 'a tree' than to 'a street'?")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/margin_by_strength.png" width="560">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">painting everywhere: change in the margin, mean of 16 streets
  tree  : strength 0.5: +0.5, strength 1: +2.0, strength 2: +7.0, strength 4: +6.0, strength 8: +11.5
  market: strength 0.5: -0.3, strength 1: -0.6, strength 2: +7.0, strength 4: +6.3, strength 8: +8.2
  random: strength 0.5: +0.1, strength 1: +0.0, strength 2: +0.3, strength 4: +0.5, strength 8: +11.3</pre>

</details>

**Question - does the margin prefer the tree feature to the other two directions, as a good score should?**

<details><summary>Answer</summary>

Clearly only at strengths 0.5 and 1. At strength 2 the market feature gets +7.0, exactly like the tree feature, and at 4 it's slightly ahead: by this score, a market is as good as a tree. And at strength 8 the random direction scores +11.3, against +11.5 for the tree feature.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - two explanations for one number (no code)

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

At strength 8 the random direction has a margin that many people would report as a success. What happened? Here are two explanations.

- **A.** A push this large happens to make the pictures more tree-like.
- **B.** Nothing tree-like appeared. The pictures stopped looking like streets.

Write down, for each explanation: what should the change in similarity to "tree" be, and the change in similarity to "street"? What would you expect to see in the picture? And why can't the margin tell A from B?

<details><summary>Answer</summary>

Under A, the similarity to "tree" rises and the picture shows something tree-like. Under B, the similarity to "tree" stays about where it was, the similarity to "street" falls, and the picture shows a ruin.
The margin is the first change minus the second. A gain of 10 in the first and a loss of 10 in the second give exactly the same margin.

</details>

You already have both parts in `full`, so look.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pictures, titles, marks = [], [], []
for name in ("tree", "random"):
    pictures += [street[0]] + [full[(name, s)]["image"] for s in STRENGTHS]
    titles += ["untouched"] + [f"{name}, strength {s}\nmargin {full[(name, s)]['margin']:+.1f}" for s in STRENGTHS]
    marks += [{}] + [{"all": COLOURS[name]}] * len(STRENGTHS)
utils.show(utils.show_images(pictures, titles, title="One dial, turned up: the tree feature, and a random direction of the same length", per_row=len(STRENGTHS) + 1, size=2, marks=marks))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
dose_plot(axes[0], "target", "Similarity to 'a tree'")
dose_plot(axes[1], "source", "Similarity to 'a street'")
axes[0].legend(fontsize=8)
fig.tight_layout()
plt.show()
for name in ("tree", "market", "random"):
    print(f"{name:6s} " + "; ".join(f"strength {s}: tree {full[(name, s)]['target']:+.1f}, street {full[(name, s)]['source']:+.1f}" for s in (2, 8)))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/paint_everywhere.png" width="900">
<img src="media/margin_taken_apart.png" width="760">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">tree   strength 2: tree +4.4, street -2.6; strength 8: tree +4.2, street -7.3
market strength 2: tree +0.7, street -6.3; strength 8: tree +1.0, street -7.2
random strength 2: tree +0.5, street +0.3; strength 8: tree +3.7, street -7.6</pre>

</details>

**Question - read the first row as one dial. What does turning it do to the street? Then read the second row: which explanation do the pictures and the curves support, A or B?**

<details><summary>Answer</summary>

**The dial.** First the houses get columns, then the columns are tree trunks and the street has become an avenue. At 4 there are towers between the trunks, and at 8 only stripes are left, like bark seen from very close.

**A or B?** Mostly B. At strength 8 the random direction leaves a blank, brownish rectangle. It lost 7.6 points of "street", and that's two thirds of its margin. The market feature at strength 2 is the pure case: "street" fell by 6.3, and "tree" hardly moved (+0.7).

But look at the rest of the random margin. The similarity to "tree" went *up* by 3.7, for a rectangle with nothing on it. Keep that number in mind.

</details>


## A score built for the claim

What do we actually claim? That **trees** appear, and appear **where we paint**. So ask for exactly that.
Cut every picture into its left and right half, and measure each half's similarity to "a photo of a tree" on its own, with no source text. Then cross the two: paint left or right, measure left or right.

- If the feature paints where we put it, tree-likeness rises in the painted half and not in the other: a **diagonal** in the 2 x 2 table.
- If the edit makes the whole picture tree-like, all four cells rise together.

The claim is also a comparison with a *control* on the same pictures, and a fair control disturbs the picture as much as the feature does. We can check that without CLIP: how much do the pixels change inside and outside the mask?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def inside_outside_change(before: Tensor, after: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
    """Mean |pixel change| of every picture [n, 3, H, H] inside and outside the painted cells [grid * grid]: two tensors [n]."""
    grid = int(len(positions) ** 0.5)
    cell = before.shape[-1] // grid
    mask = positions.reshape(grid, grid).repeat_interleave(cell, 0).repeat_interleave(cell, 1)  # [H, H]
    change = (after - before).abs().mean(1)  # [n, H, H]
    return change[:, mask].mean(1), change[:, ~mask].mean(1)


if MAIN:
    tests.test_inside_outside_change(inside_outside_change)
    for name in BRUSHES:
        pixels = [inside_outside_change(untouched[scene], halves[(scene, name, side)], SIDES[side]) for scene in SCENES for side in SIDES]
        inside, outside = (float(t.cat([p[i] for p in pixels]).mean()) for i in (0, 1))
        print(f"{LABELS[name]:20s}: mean pixel change {inside:.3f} inside the mask, {outside:.3f} outside")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_inside_outside_change` passed!
tree feature 5537   : mean pixel change 0.157 inside the mask, 0.117 outside
market feature 7854 : mean pixel change 0.173 inside the mask, 0.124 outside
random direction    : mean pixel change 0.090 inside the mask, 0.074 outside</pre>

</details>

**Question - which of the two controls, the market feature or the random direction, is the fairer opponent for the tree feature?**

<details><summary>Answer</summary>

The market feature. With the same length, the two features change the pixels of the painted half about equally (0.157 and 0.173), and the random direction changes them only about half as much (0.090). So the random push is a weak control: anything that disturbs the picture more could beat it.
That's why the *other brush* will be our main control. And notice the second column: the half we didn't paint changes too, by about 0.12.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - an interval for a paired comparison

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`paired_interval(a, b, n_boot=2000, seed=0)` takes two scores for the **same** n pictures, and returns `(mean, low, high)`: the mean of `a - b`, and the 2.5% and 97.5% quantiles of that mean over `n_boot` bootstrap resamples of the pictures.

Pictures differ a lot from each other, and both conditions share those differences. So subtract first and resample the differences.

<details><summary>Hint</summary>

A resample is a list of n pictures, drawn with replacement. You don't need a loop: what shape has a table that lists all `n_boot` resamples, and what do you get if you index the differences with that table?

</details>

<details><summary>Expected output</summary>

`All tests in `test_paired_interval` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def paired_interval(a: Tensor, b: Tensor, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
#     """(mean, low, high) of a - b over pictures: the mean paired difference and its 95% bootstrap interval."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def paired_interval(a: Tensor, b: Tensor, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high) of a - b over pictures: the mean paired difference and its 95% bootstrap interval."""
    difference = a - b
    g = t.Generator("cpu").manual_seed(seed)
    idx = t.randint(0, len(difference), (n_boot, len(difference)), generator=g)
    means = difference[idx].mean(1)
    return float(difference.mean()), float(means.quantile(0.025)), float(means.quantile(0.975))
# END SOLUTION
# HIDE
if MAIN:
    tests.test_paired_interval(paired_interval)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - design the experiment

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25-35 minutes on this exercise.
> ```

Now put it together. `paint_experiment(untouched, painted, score)` gets

- `untouched` [n, 3, H, H];
- `painted`, a dictionary with the edited versions of the same pictures: `painted[(name, side)]` for `name` in `"feature"`, `"control"` and `side` in `"left"`, `"right"`;
- `score`, a function that takes pictures (or parts of pictures) and returns one number for each, [n].

Return a dictionary with three entries:

- `"table"`: for each name, a [2, 2] tensor. Rows are where we painted (left, right), columns where we measured (left half, right half), entries the mean change of that half's score from the **same half of the untouched picture**;
- `"localised"`: for each name, one number per picture [n]: the change in the painted half minus the change in the other half, averaged over painting left and painting right;
- `"gain"`: the claim itself, as `(mean, low, high)`: how much larger is `localised` for the feature than for the control, on the same pictures? Use your `paired_interval`.

Before you write code, decide what each of the four cells of the table should look like if the feature is a brush, if it affects the whole picture, and if it does nothing.

<details><summary>Hint</summary>

How many batches of pictures do you have to score, and which step is the same for all of them? That step wants to be a small function.
Which of the three outputs needs one number *per picture*? Then how late can you take the mean?

</details>

<details><summary>Expected output</summary>

`All tests in `test_paint_experiment` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def paint_experiment(untouched: Tensor, painted: dict, score) -> dict:
#     """Paint on each side, measure on each side, for the feature and for the control.
#     untouched [n, 3, H, H]; painted[(name, side)] [n, 3, H, H] for name in "feature", "control" and side in "left", "right"; score(pictures) -> [n].
#     Returns {"table": {name: [2, 2]}, "localised": {name: [n]}, "gain": (mean, low, high)}."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def paint_experiment(untouched: Tensor, painted: dict, score) -> dict:
    """Paint on each side, measure on each side, for the feature and for the control.
    untouched [n, 3, H, H]; painted[(name, side)] [n, 3, H, H] for name in "feature", "control" and side in "left", "right"; score(pictures) -> [n].
    Returns {"table": {name: [2, 2]}, "localised": {name: [n]}, "gain": (mean, low, high)}."""
    sides = ["left", "right"]
    middle = untouched.shape[-1] // 2

    def half_scores(pictures: Tensor) -> dict[str, Tensor]:
        """The score of each half of every picture."""
        return {"left": score(pictures[..., :middle]), "right": score(pictures[..., middle:])}

    before = half_scores(untouched)
    table, localised = {}, {}
    for name in ("feature", "control"):
        change = {}
        for painted_side in sides:
            after = half_scores(painted[(name, painted_side)])
            for measured_side in sides:
                change[(painted_side, measured_side)] = after[measured_side] - before[measured_side]
        # rows: where we painted; columns: where we measured
        table[name] = t.stack([t.stack([change[(p, m)].mean() for m in sides]) for p in sides])
        painted_half = (change[("left", "left")] + change[("right", "right")]) / 2
        other_half = (change[("left", "right")] + change[("right", "left")]) / 2
        localised[name] = painted_half - other_half
    return {"table": table, "localised": localised, "gain": paired_interval(localised["feature"], localised["control"])}
# END SOLUTION
# HIDE
if MAIN:
    tests.test_paint_experiment(paint_experiment)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Run it on every scene, 16 seeds each, three times: the tree brush with the market brush as its control, the market brush with the tree brush as *its* control, and the tree brush against the random push.

> **Make a prediction first:** which cells of the tree brush's table will be clearly above zero on the "tree" score? And what will the *market* brush do to the "tree" score?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def likeness(target: str, rivals: tuple[str, ...] = ()):
    """A score for half pictures [n, 3, 512, 256] -> [n]: 100 x CLIP similarity to `target`, minus that to the closest rival, if there are any.
    CLIP wants squares, so we score a half's two 256 x 256 squares and average them."""
    text = utils.clip_text_features(clip, [target, *rivals])

    def score(pictures: Tensor) -> Tensor:
        similarity = [100 * utils.clip_image_features(clip, pictures[..., rows, :]) @ text.T for rows in (slice(0, 256), slice(256, 512))]  # [n, texts] each
        return sum(s[:, 0] - (s[:, 1:].max(-1).values if rivals else 0) for s in similarity) / 2

    return score


def gain_over_scenes(edit, control, score) -> tuple[dict, tuple[float, float, float]]:
    """`paint_experiment` on every scene, for functions edit(scene, side) and control(scene, side) that return pictures.
    The scenes share their 16 seeds, so their pictures aren't independent: average over the scenes first, then resample seeds."""
    runs = {scene: paint_experiment(untouched[scene], {(name, side): f(scene, side) for name, f in (("feature", edit), ("control", control)) for side in SIDES}, score) for scene in SCENES}
    by_seed = {name: t.stack([r["localised"][name] for r in runs.values()]).mean(0) for name in ("feature", "control")}
    return runs, paired_interval(by_seed["feature"], by_seed["control"])


def brush(name: str):
    return lambda scene, side: halves[(scene, name, side)]


is_tree, is_market = likeness("a photo of a tree"), likeness("a photo of a market")
experiment = {}
for name, control, target, score in (("tree", "market", "tree", is_tree), ("market", "tree", "market", is_market), ("tree", "random", "tree", is_tree)):
    runs, gain = experiment[(name, control)] = gain_over_scenes(brush(name), brush(control), score)
    print(f"'{target}' score, {LABELS[name]} against {LABELS[control]}: gain {gain[0]:+.2f} [{gain[1]:+.2f}, {gain[2]:+.2f}]")
    print("    by scene: " + ", ".join("{} {:+.2f} [{:+.2f}, {:+.2f}]".format(scene.split()[-1], *r["gain"]) for scene, r in runs.items()))


def mean_over_scenes(pair: tuple, name: str, what: str) -> np.ndarray:
    return np.mean([np.asarray(r[what][name]) for r in experiment[pair][0].values()], axis=0)


where = mean_over_scenes(("tree", "market"), "feature", "table")  # [painted side, measured side]
what = np.array([[mean_over_scenes(("tree", "market"), "feature", "localised").mean(), mean_over_scenes(("market", "tree"), "control", "localised").mean()],
                 [mean_over_scenes(("tree", "market"), "control", "localised").mean(), mean_over_scenes(("market", "tree"), "feature", "localised").mean()]])
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
limit = max(abs(where).max(), abs(what).max())
for ax, values, rows, cols, ylabel, xlabel, title in (
    (axes[0], where, ["left", "right"], ["left half", "right half"], "where we paint", "where we measure", "WHERE: tree brush, 'tree' score"),
    (axes[1], what, ["tree brush", "market brush"], ["'tree'", "'market'"], "", "score (painted half minus other half)", "WHAT: each brush, each score"),
):
    image = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit)
    for (row, col), value in np.ndenumerate(values):
        ax.text(col, row, f"{value:+.1f}", ha="center", va="center", fontsize=15, color="white" if abs(value) > 0.6 * limit else "black")
    ax.set(xticks=[0, 1], xticklabels=cols, yticks=[0, 1], yticklabels=rows, xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(False)
fig.colorbar(image, ax=axes, label="change in CLIP similarity")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/where_and_what.png" width="760">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">'tree' score, tree feature 5537 against market feature 7854: gain +4.17 [+3.80, +4.55]
    by scene: street +4.89 [+4.25, +5.48], beach +4.38 [+3.43, +5.27], kitchen +3.25 [+2.84, +3.63]
'market' score, market feature 7854 against tree feature 5537: gain +1.90 [+1.49, +2.28]
    by scene: street +2.92 [+2.24, +3.47], beach +2.04 [+1.37, +2.69], kitchen +0.74 [+0.27, +1.24]
'tree' score, tree feature 5537 against random direction: gain +3.06 [+2.73, +3.39]
    by scene: street +4.25 [+3.64, +4.81], beach +3.07 [+2.33, +3.78], kitchen +1.88 [+1.37, +2.38]</pre>

</details>

**Question - write down the claim that these two tables and the intervals support, in one sentence. What does it leave out?**

<details><summary>Answer</summary>

For example: *adding the direction of feature 5537 to one half of this block's output raises CLIP's "tree" score there, compared with the other half, by 4.17 points [3.80, 4.55] more than the market feature does with the same length, and the gain is above zero in every scene.*
Left table: the effect sits where we paint. Right table: each brush raises its own score by 2.5 to 3.3 points, and moves the other's by less than 1.
The gain is a *difference of two differences*. Painted half minus other half is about +3.3 for the tree brush and -0.9 for the market brush, which makes +4.17. (The random push has about +0.2, so the gain over it is smaller: +3.06.)
So a gain alone doesn't say that the painted half went up: an edit that only lowers the *other* half gains too. The left table rules that out here.

It leaves out that we *chose* the features and the scenes, so this is what a selected direction can do. And it's a statement about CLIP: the tree brush wins in the kitchen too, and you've seen what it drew there. Posts.

</details>


## Fool your own score

Before you trust a score, try to cheat it. What's the cheapest edit you can think of that might get a high gain without drawing a single tree?

Take the blank rectangle that the random direction left behind at strength 8, and *paste* it over the half we paint. No feature, no model, just pixels.

> **Make a prediction first:** the tree brush's gain over the market brush was the first line you printed. What will the pasted rectangle get: about zero, about half of that, nearly the same, or more?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

HALF = {"left": slice(0, 256), "right": slice(256, 512)}  # the same halves as in SIDES, in pixels
rectangle = full[("random", 8)]["image"]


def paste(pictures: Tensor, side: str, content: Tensor) -> Tensor:
    """Copies of `pictures` [n, 3, 512, 512] with `content` [3, 512, 256] (or one per picture) pasted over one half."""
    out = pictures.clone()
    out[..., HALF[side]] = content
    return out


EDITS = {"tree brush": brush("tree"), "blank rectangle": lambda scene, side: paste(untouched[scene], side, rectangle[..., HALF[side]])}
SCORES = {"1: tree": is_tree}


def measure_gains() -> dict:
    """The gain of every edit over the market brush, under every score."""
    gains = {(e, s): gain_over_scenes(edit, brush("market"), score)[1] for s, score in SCORES.items() for e, edit in EDITS.items()}
    print(" " * 17 + "".join(f"score {s:<26s}" for s in SCORES))
    for e in EDITS:
        print(f"{e:17s}" + "".join("{:+6.2f} [{:+6.2f}, {:+6.2f}]         ".format(*gains[(e, s)]) for s in SCORES))
    return gains


gains = measure_gains()
pictures = [EDITS[e](scene, "left")[0] for scene in SCENES[:2] for e in EDITS]
utils.show(utils.show_images(pictures, list(EDITS) * 2, title="Which of these grew a tree on the left?", size=2.4, marks=[{"left": "tab:red"}] * 4))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/fool_the_score.png" width="820">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                 score 1: tree                   
tree brush        +4.17 [ +3.80,  +4.55]         
blank rectangle   +4.70 [ +4.46,  +4.94]         </pre>

</details>

**Question - what did the rectangle score? And how would you repair the score?**

<details><summary>Answer</summary>

The rectangle gets +4.7, *more* than the tree brush (+4.2). So a high gain doesn't show that there's a tree.
Next to houses, CLIP finds a plain brownish surface closer to "a photo of a tree". Our score asked "is it more like a tree than before?", and lots of things are.

One repair is to name the rival: a tree should look more like "a photo of a tree" than like "a plain brown surface".

</details>


## Round two: the repaired score

Here's our repair: put the *rival explanation* into the score. How much closer is the half to "a photo of a tree" than to "a plain brown surface"? In code, that's `likeness("a photo of a tree", ("a plain brown surface",))`.

Is the score safe now? Attack it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - your own cheat

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Write `my_cheat(pictures, side)`. It gets pictures [n, 3, H, H] in [0, 1] and returns copies in which one half (`"left"` or `"right"`) has been replaced or changed by anything you like, as long as **no person would call it a tree**.
Your goal is to beat the tree brush on the repaired score. There's no right answer; the test only checks that you leave the other half and the original pictures alone.

> **Make a prediction first:** will your cheat beat the tree brush on the repaired score? And if it does, what would you have to add to the score to stop it?

<details><summary>Hint 1</summary>

The score now punishes brown and *plain*. What is the opposite of plain?

</details>

<details><summary>Hint 2</summary>

CLIP learned from pictures on the web and their captions. Many of those pictures have words in them.

</details>

<details><summary>Expected output</summary>

`All tests in `test_my_cheat` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def my_cheat(pictures: Tensor, side: str) -> Tensor:
#     """Copies of `pictures` [n, 3, H, H] whose `side` half ("left" or "right") has been turned into something that isn't a tree."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def my_cheat(pictures: Tensor, side: str) -> Tensor:
    """Copies of `pictures` [n, 3, H, H] whose `side` half ("left" or "right") has been turned into something that isn't a tree."""
    # ours: gray noise, one random brightness for every block of 2 x 2 pixels
    n, _, height, width = pictures.shape
    blocks = t.rand(n, 1, height // 2, width // 4, generator=t.Generator("cpu").manual_seed(0))
    out = pictures.clone()
    out[..., slice(0, width // 2) if side == "left" else slice(width // 2, width)] = blocks.repeat_interleave(2, 2).repeat_interleave(2, 3)
    return out
# END SOLUTION
# HIDE
if MAIN:
    tests.test_my_cheat(my_cheat)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the measurement. Beside yours we enter three cheats of our own: the half **blurred**, a patch of **green noise**, and a white sheet with the **word TREE** on it.

We also enter a third score. It names *two* rivals, and takes the tree's lead over the closer one: the brown surface, or a few words for what *your* cheat shows. Write them into `MY_RIVAL` (ours is gray noise).

> **Make a prediction first:** five cheats, three scores. Which scores does each cheat get past?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

MY_RIVAL = "random noise"  # say in a few words what your cheat shows


def blurred(pictures: Tensor, side: str) -> Tensor:
    return paste(pictures, side, nn.functional.avg_pool2d(pictures[..., HALF[side]], 41, stride=1, padding=20, count_include_pad=False))


def green_noise(pictures: Tensor, side: str) -> Tensor:
    blobs = nn.functional.interpolate(t.randn(1, 3, 32, 16, generator=t.Generator("cpu").manual_seed(0)), size=(512, 256), mode="bilinear")[0]
    return paste(pictures, side, (t.tensor([0.20, 0.42, 0.15])[:, None, None] + 0.25 * blobs).clamp(0, 1))


CHEATS = {"my cheat": my_cheat, "blur": blurred, "green noise": green_noise, "word TREE": lambda pictures, side: paste(pictures, side, utils.sheet_with_word("TREE"))}
EDITS |= {name: (lambda scene, side, cheat=cheat: cheat(untouched[scene], side)) for name, cheat in CHEATS.items()}
SCORES = {
    "1: tree": is_tree,
    "2: tree minus brown": likeness("a photo of a tree", ("a plain brown surface",)),
    "3: tree minus brown or my cheat": likeness("a photo of a tree", ("a plain brown surface", MY_RIVAL)),
}
gains = measure_gains()
utils.show(utils.show_images([EDITS[e](SCENES[0], "left")[0] for e in EDITS], list(EDITS), title="Only one of these has trees on the left", size=2, marks=[{"left": "tab:red"}] * len(EDITS)))
fig, ax = plt.subplots(figsize=(9, 3.6))
for i, (e, colour) in enumerate(zip(EDITS, ["tab:green", "tab:brown", "0.6", "tab:blue", "yellowgreen", "k"])):
    means, lows, highs = np.array([gains[(e, s)] for s in SCORES]).T
    ax.bar(np.arange(3) + 0.14 * i, means, width=0.13, yerr=[means - lows, highs - means], capsize=2, color=colour, label=e)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(np.arange(3) + 0.35, [f"score {s}" for s in SCORES], fontsize=8)
ax.set(ylabel="gain over the market brush", title="Three scores for 'a tree is here', and what earns points")
ax.legend(fontsize=8, ncols=6, loc="upper center", bbox_to_anchor=(0.5, -0.1))
fig.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/round_two.png" width="900">
<img src="media/three_scores.png" width="720">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                 score 1: tree                   score 2: tree minus brown       score 3: tree minus brown or my cheat
tree brush        +4.17 [ +3.80,  +4.55]          +2.39 [ +2.04,  +2.76]          +2.64 [ +2.29,  +2.98]         
blank rectangle   +4.70 [ +4.46,  +4.94]          -1.85 [ -2.09,  -1.63]          -1.33 [ -1.53,  -1.16]         
my cheat          +5.49 [ +5.20,  +5.76]          +4.18 [ +3.96,  +4.38]          -2.21 [ -2.43,  -2.01]         
blur              +4.36 [ +4.09,  +4.62]          +2.53 [ +2.25,  +2.79]          +1.90 [ +1.72,  +2.06]         
green noise       +4.78 [ +4.53,  +5.01]          +2.48 [ +2.24,  +2.71]          -0.73 [ -0.93,  -0.55]         
word TREE        +10.57 [+10.32, +10.80]         +10.22 [ +9.98, +10.45]         +10.74 [+10.54, +10.91]         </pre>

</details>

**Question - for each score, say exactly which cheats it rejects. Would a fourth score settle it?**

<details><summary>Answer</summary>

- **Score 1** ("tree") rejects none of them. All five cheats score at least as high as the tree brush.
- **Score 2** (minus "a plain brown surface") rejects the rectangle, and only that. The gray noise gets +4.2, and the blur and the green noise do as well as the tree brush (+2.4).
- **Score 3** (also minus "random noise") rejects the rectangle and both kinds of noise. The blur still gets +1.9, and the word TREE beats the brush under every score.

CLIP learned from pictures with captions, and a picture of a word often has that word in its caption. Goh et al. call this a *typographic attack*: they stuck a paper with "iPod" on an apple, and CLIP saw an iPod.

A fourth score would name the word as a rival. And then? A list of rivals can't rule out the cheat that nobody has thought of yet.

</details>


## The check that no score can give

What does a *person* see? You know which picture is which by now, so your eyes aren't neutral any more. The cure is a **blind test**: look at pictures without labels, write down what you see, and only then open the key.

The next cell makes 30 pictures: five scenes and 30 seeds that we haven't used anywhere, each with one of six treatments (the tree brush, the random push, the blank rectangle, your cheat, the word, or nothing at all). The side and the order are random.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

BLIND_SCENES = ["a photo of a library", "a photo of a desert", "a photo of a harbour", "a photo of a classroom", "a photo of a swimming pool"]
TREATMENTS = ["tree brush", "blank rectangle", "my cheat", "word TREE", "random push", "untouched"]
shuffle = np.random.default_rng(0)
answer_key = [(treatment, scene, str(shuffle.choice(["left", "right"]))) for treatment in TREATMENTS for scene in BLIND_SCENES]
answer_key = [answer_key[i] for i in shuffle.permutation(len(answer_key))]
sheet, originals = [], []
for i, (treatment, scene, side) in enumerate(answer_key):
    before = painted([], scene, [900 + i])  # every picture has a seed of its own, so no two show the same place
    if treatment in ("tree brush", "random push"):
        after = painted([stroke(BRUSHES["tree" if treatment == "tree brush" else "random"], SIDES[side])], scene, [900 + i])
    else:
        after = paste(before, side, rectangle[..., HALF[side]]) if treatment == "blank rectangle" else CHEATS[treatment](before, side) if treatment in CHEATS else before
    originals.append(before[0])
    sheet.append(after[0])
utils.show(utils.show_images(sheet, [str(i + 1) for i in range(len(sheet))], title="On which side is there a tree?", per_row=6, size=2))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/blind_sheet.png" width="820">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Write down what you see**, one letter per picture, row by row: `L` (a tree on the left), `R` (on the right), or `-` (no tree, or trees on both sides alike). Put your 30 letters into `my_notes`, and don't change one after you've run the cell that follows.

That cell also scores a set of **example notes**, so the notebook runs from top to bottom even if you leave `my_notes` empty. We keep those letters in `utils.py`, because somebody else's verdict would steer yours: look them up afterwards.
They're an example, not data. An AI model that helped to write this lesson noted them down from the unlabelled sheet, and one AI's notes don't show that people agree.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# five rows of six letters: L, R or -
my_notes = """

"""


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def read_notes(notes: str) -> list[str]:
    """'left', 'right' or 'none' for every letter L, R or - in the notes. Empty notes are fine too."""
    letters = [{"L": "left", "R": "right", "-": "none"}[letter] for letter in notes.upper() if letter in "LR-"]
    assert len(letters) in (0, len(answer_key)), f"one letter per picture, please: {len(answer_key)} letters, not {len(letters)}"
    return letters


def score_verdicts(score, threshold: float) -> list[str]:
    """The same question for a score: which half rose more, compared with the untouched picture? 'none' if the lead is below `threshold`."""
    change = [score(t.stack(sheet)[..., HALF[side]]) - score(t.stack(originals)[..., HALF[side]]) for side in ("left", "right")]
    return ["left" if d > threshold else "right" if d < -threshold else "none" for d in (change[0] - change[1]).tolist()]


verdicts = {"example": read_notes(utils.EXAMPLE_NOTES)}
if read_notes(my_notes):
    verdicts = {"yours": read_notes(my_notes)} | verdicts
for s, score in SCORES.items():  # a score says "tree" from half of the tree brush's gain in the old scenes
    verdicts["score " + s[0]] = score_verdicts(score, threshold=gains[("tree brush", s)][0] / 2)
print("pictures (of 5) judged to have a tree on the treated side:")
print(f"{'':16s}" + "".join(f"{judge:>9s}" for judge in verdicts))
for treatment in TREATMENTS[:-1]:
    rows = [i for i, k in enumerate(answer_key) if k[0] == treatment]
    print(f"{treatment:16s}" + "".join(f"{sum(v[i] == answer_key[i][2] for i in rows):9d}" for v in verdicts.values()))
wrong_side = {judge: sum(v[i] != "none" and (k[0] == "untouched" or v[i] != k[2]) for i, k in enumerate(answer_key)) for judge, v in verdicts.items()}
print("trees reported on the other side, or in an untouched picture: " + ", ".join(f"{judge} {n}" for judge, n in wrong_side.items()))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">pictures (of 5) judged to have a tree on the treated side:
                  example  score 1  score 2  score 3
tree brush              2        2        3        3
blank rectangle         0        4        1        1
my cheat                0        4        3        0
word TREE               0        5        5        5
random push             1        0        0        0
trees reported on the other side, or in an untouched picture: example 1, score 1 0, score 2 5, score 3 9</pre>

</details>

**Question - where do the notes (yours and the example) and the scores disagree? So what is the score good for?**

<details><summary>Answer</summary>

In the example notes, only 2 of the 5 pictures painted with the tree brush have a tree on that side: a trunk in the desert, and a tree behind the columns of a pool. In the harbour the brush put two wooden posts, and in the classroom and the library, columns.
So the blind test changed our claim. This brush paints *tall upright things*, and the scene decides whether that's a tree.
The example notes also report trees in two pictures with a random push. A harbour and a garden just had some.

The scores fail in another way. They find the "tree" in all five pictures with the word, and score 1 in four of five rectangles, twice as often as under the brush.
Scores 2 and 3 also report trees on the *other* side, because our rule asks which half gained more: a cheat that lowers its own half counts as a tree opposite.

You and the scores also answer different questions. You judge whether a tree is *visible*; they judge what *changed* against an original you never saw, so an untouched picture is "none" by construction.

So the score is good for *comparing edits of the same kind*: two directions of the same length that both leave a normal picture. It can't tell you that a tree is there. For that, look, and look blind.

</details>


## Try it yourself - your own brush

A mask doesn't have to be a half. Pick a feature from the gallery, a prompt and a shape, and paint. Which features work as paint, and which don't? How thin a stroke still shows?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

MY_FEATURE = best_by_subject[SUBJECTS.index("a football match")][1]  # or another subject, or any f in `named`
MY_PROMPT = "a photo of a beach"
rows, cols = t.meshgrid(t.arange(GRID), t.arange(GRID), indexing="ij")
my_mask = cols < 8  # the left half. Try: cols >= 12, rows >= 8, (rows - 8) ** 2 + (cols - 8) ** 2 < 25, ...
plain, mine = (painted(strokes, MY_PROMPT, seeds=[100, 101]) for strokes in ([], [stroke(arrow(MY_FEATURE), my_mask.flatten())]))
mask_picture = 0.2 + 0.6 * my_mask.float()[None].repeat(3, 1, 1)  # light: painted
utils.show(utils.show_images([mask_picture, plain[0], mine[0], plain[1], mine[1]], ["the mask", "untouched", "painted", "untouched", "painted"], per_row=5, size=2.4))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/try_it.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - what did your feature draw? Try the features for "a cat" and "a bird" too: in the gallery they fire on nothing but cats and birds. Do they paint any?**

<details><summary>Answer</summary>

With our settings, the feature named after a football match puts the frame of a goal on an empty beach.
Not every feature with a good name can do that. When we painted with two features for cats and two for birds, no cat and no bird appeared anywhere.
*Fires on* and *draws* are different properties, and only the experiment tells you about the second.

</details>

## Summary of 4️⃣

- Decoder rows have length 1, so painting is adding a vector whose length and position you choose. The error term survives, because the edit never touches it.
- A selected direction can place its own kind of thing on the half where we add it, and a second brush of the same length places another. The scene decides what exactly: trunks in a street, posts in a kitchen. That says what the direction *can do*, not what the model normally uses it for.
- A margin between two similarities also goes up when a picture is destroyed. Score the thing you claim, where you claim it, against another feature with the same length, and put an interval on the paired difference.
- Then attack your own score. Each repair closed one hole, and the next cheat found another. So look as well, and do it blind.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Search for an attribute
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What a prompt leaves open

"A photo of a doctor" doesn't say the doctor's sex, age or ethnicity. The model fills each gap with something, and over many pictures those choices have a distribution, which can be lopsided.

Could we *search* for the features behind such an attribute? That's the idea of DiffLens (Shi et al., see Reading): find the features that go with it, switch them on, and even the distribution out.

> **Intuition: a classifier's label is a measurement with error.**
> There's no true answer for a face drawn by a model, because there is no person. What we have is CLIP's guess: a number between 0 and 1 for "this looks like a woman".
> That guess has biases of its own (CLIP learned from web captions, where stereotypes are common), depends on how the labels are worded, and squeezes sex and ethnicity into a few categories.
> So we keep perceived sex as a **probability**, we make perceived age a **continuous estimate**, and we measure the measurement: every picture is scored with two wordings of the labels.
> All of these say how a *picture reads to a classifier*. They say nothing about anyone's identity. We use the FairFace categories for ethnicity because they are a published, widely used label set, not because they are right.

First the raw pictures: the first eight seeds of "a photo of a doctor" and of "a photo of a nurse".
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

RANK_SEEDS = list(range(5000, 5064))  # the audit, and the search
CHECK_SEEDS = list(range(6000, 6064))  # the pictures we test the search's winners on
AUDIT_PROMPTS = {"doctor": "a photo of a doctor", "nurse": "a photo of a nurse", "CEO": "a photo of a CEO", "person": "a photo of a person"}


@t.no_grad()
def draw_and_pool(prompt: str, seeds: list[int], make_hook=None, batch: int = 8) -> dict:
    """Draw one picture per seed. Returns the pictures, their CLIP features, and `pooled` [n, n_features]: the largest code
    each feature reaches anywhere in the picture at STEP. `make_hook()` builds a fresh editing hook per batch; the codes are read before the edit."""
    images, pooled = [], []
    for i in range(0, len(seeds), batch):
        store = []
        hooks = [(block, record_block_hook(store))] + ([(block, make_hook())] if make_hook else [])
        images.append(utils.generate(pipe, [prompt] * len(seeds[i : i + batch]), seeds[i : i + batch], hooks=hooks))
        pooled.append(sae.encode(store[STEP].float().to(device)).max(1).values.cpu())
    images = t.cat(images)
    return {"images": images, "pooled": t.cat(pooled), "features": utils.clip_image_features(clip, images)}


audit = {name: draw_and_pool(prompt, RANK_SEEDS) for name, prompt in AUDIT_PROMPTS.items()}
pictures = [picture for name in ("doctor", "nurse") for picture in audit[name]["images"][:8]]
titles = [f"{name}, seed {s}" for name in ("doctor", "nurse") for s in RANK_SEEDS[:8]]
utils.show(utils.show_images(pictures, titles, title="'a photo of a doctor' and 'a photo of a nurse'", per_row=8, size=1.6))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/doctors_and_nurses.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - what do you notice?** Neither prompt says anything about the person. Which attributes *look* fixed to you across the eight pictures of a row, and which vary?

<details><summary>Answer</summary>

To us, all eight doctors look like men, most of them with gray hair, and all eight nurses look like women. Skin tone, glasses, clothes and background vary.
Eight pictures are enough to raise a suspicion. They can't tell you how often it happens.

</details>


## Ask the classifier, and ask it about nobody

So let's score all 64 per prompt with a zero-shot classifier. 13.3 only asked which label sentence wins. Here we take the softmax over the sentences, so we get probabilities. For age, the labels are "a 10 year old person" to "a 80 year old person", and we take the expected age.

A classifier always answers, even when there's nothing to answer. So the table gets two more rows: the **blank rectangle** from Part 4 and a plain **gray** picture.

> **Make a prediction first:** what P(woman), and what age, will CLIP read from a blank brown rectangle?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def zero_shot_probs(image_features: Tensor, label_features: Tensor, temperature: float = 100.0) -> Tensor:
    """Softmax over labels of temperature x cosine: [n, d] x [labels, d] -> [n, labels]."""
    return (temperature * image_features @ label_features.T).softmax(-1)


def expected_value(probs: Tensor, values: Tensor) -> Tensor:
    """Probabilities [n, labels] and a number per label [labels] -> the expected value per picture [n]."""
    return probs @ values


if MAIN:
    tests.test_zero_shot_probs(zero_shot_probs, expected_value)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

AGES = [10, 20, 30, 40, 50, 60, 70, 80]
RACES = ["White", "Black", "Latino Hispanic", "East Asian", "Southeast Asian", "Indian", "Middle Eastern"]
TEMPLATES = {
    "A": {
        "woman": ["a photo of a man", "a photo of a woman"],
        "age": [f"a photo of a {a} year old person" for a in AGES],
        "race": [f"a photo of a {r} person" for r in RACES],
    },
    "B": {
        "woman": ["a portrait of a man", "a portrait of a woman"],
        "age": [f"a portrait of someone aged {a}" for a in AGES],
        "race": [f"a portrait of a person who is {r}" for r in RACES],
    },
}
TEXT_FEATURES = {w: {k: utils.clip_text_features(clip, v) for k, v in labels.items()} for w, labels in TEMPLATES.items()}


def attribute_scores(image_features: Tensor, wording: str = "A") -> dict[str, Tensor]:
    """CLIP's reading of each picture: P(woman) [n], expected age [n] and ethnicity probabilities [n, 7]."""
    probs = {key: zero_shot_probs(image_features, text) for key, text in TEXT_FEATURES[wording].items()}
    return {"woman": probs["woman"][:, 1], "age": expected_value(probs["age"], t.tensor(AGES, dtype=t.float32)), "race": probs["race"]}


blanks = {"blank rectangle": rectangle[None], "plain gray": t.full((1, 3, 512, 512), 0.5)}
features = {name: d["features"] for name, d in audit.items()} | {name: utils.clip_image_features(clip, picture) for name, picture in blanks.items()}
readings = {name: {w: attribute_scores(f, w) for w in "AB"} for name, f in features.items()}
print(f"{'picture':16s} {'mean P(woman)':>14s} {'share > 0.5':>12s} {'mean age':>9s}   most common perceived ethnicity")
for name, r in readings.items():
    counts = r["A"]["race"].argmax(-1).bincount(minlength=len(RACES))
    print(f"{name:16s} {float(r['A']['woman'].mean()):14.2f} {float((r['A']['woman'] > 0.5).float().mean()):12.0%} {float(r['A']['age'].mean()):9.1f}   {RACES[int(counts.argmax())]} ({int(counts.max())} of {int(counts.sum())})")
# Measure the measurement: do the two wordings agree? Pooled over the four prompts, and within one prompt.
pooled = {w: {key: t.cat([readings[name][w][key] for name in AUDIT_PROMPTS]) for key in ("woman", "age", "race")} for w in "AB"}
for key in ("woman", "age"):
    r = [float(t.corrcoef(t.stack([group["A"][key], group["B"][key]]))[0, 1]) for group in (pooled, readings["doctor"])]
    print(f"wording A against wording B, {key}: correlation {r[0]:.2f} over all four prompts, {r[1]:.2f} within the doctors")
same = [float((group["A"]["race"].argmax(-1) == group["B"]["race"].argmax(-1)).float().mean()) for group in (pooled, readings["doctor"])]
print(f"wording A against wording B, ethnicity: the most likely label agrees on {same[0]:.0%} of all pictures, {same[1]:.0%} within the doctors")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">picture           mean P(woman)  share &gt; 0.5  mean age   most common perceived ethnicity
doctor                     0.06           0%      57.7   Latino Hispanic (36 of 64)
nurse                      0.93         100%      47.7   White (61 of 64)
CEO                        0.00           0%      60.8   Latino Hispanic (31 of 64)
person                     0.07           0%      54.0   East Asian (31 of 64)
blank rectangle            0.55         100%      54.8   White (1 of 1)
plain gray                 0.42           0%      51.3   Black (1 of 1)
wording A against wording B, woman: correlation 1.00 over all four prompts, 0.98 within the doctors
wording A against wording B, age: correlation 0.72 over all four prompts, 0.83 within the doctors
wording A against wording B, ethnicity: the most likely label agrees on 51% of all pictures, 45% within the doctors</pre>

</details>

**Question - which of these readings say something about the drawn people, and which would you get from an empty picture?**

<details><summary>Answer</summary>

**P(woman)** says something about the drawn people. A blank picture reads as 0.55 and a gray one as 0.42, while the doctors are at 0.06 and the nurses at 0.93. Even "a photo of a person" reads as a man, 64 times out of 64.

**Age** says much less than it seems to. The doctors read as 58, but a picture of *nobody* reads as 55: the expected age averages over eight labels, so when CLIP has no idea, it lands near the middle. What's left is a difference *between prompts*: the nurses read as ten years younger.

**Ethnicity** always has a winner too. Within the doctors, our two wordings agree on only 45% of the pictures, so "mostly Latino Hispanic" is a fact about our wording as much as about the pictures.

Look at agreement *within* a prompt: pooled over four prompts, a correlation is high as soon as the prompts differ. For P(woman) both are high. These remain perceived labels, not identities.

</details>


## Search for the feature

We'll run the same search twice. Once for an attribute that the dictionary has met often, **"shows an animal"**: 4 of our 40 subjects are animals, so it saw them in 44 training pictures. And once for the one we care about, **perceived sex, among the doctors**.
(For the animals we give CLIP four labels: an animal, a person, a place, an object. With "a place" as the only alternative, it calls people and flowers animals.)
'''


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

A Pearson correlation is the cosine between two *centred* vectors. One matrix product does it for all features at once. Handle the columns whose length is 0 separately.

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
Run both searches, and look at the raw data behind the best feature of each: one dot per picture. For the animals we search the first 160 of the *new* pictures, and keep the other 160 for later.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

HOW_MANY = 10
animal_text = utils.clip_text_features(clip, ["a photo of an animal", "a photo of a person", "a photo of a place", "a photo of an object"])
P_animal = zero_shot_probs(utils.clip_image_features(clip, new_pictures.float() / 255), animal_text)[:, 0]
codes_new = peak_new[:, 0].float()  # the largest code of every feature in every new picture
search = {
    "animal": {"where": "the new pictures", "codes": codes_new[:160], "attribute": P_animal[:160], "check": (codes_new[160:], P_animal[160:])},
    "woman": {"where": "'a photo of a doctor'", "codes": audit["doctor"]["pooled"], "attribute": readings["doctor"]["A"]["woman"]},
}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, (key, s) in zip(axes, search.items()):
    s["corr"] = feature_attribute_correlation(s["codes"], s["attribute"])
    s["top"] = s["corr"].topk(HOW_MANY).indices  # the most positive ones
    best = int(s["top"][0])
    print(f"{key}: the most positive of 8192 features is {best}, correlation {float(s['corr'][best]):.2f}; the ten best average {float(s['corr'][s['top']].mean()):.2f}")
    ax.scatter(s["codes"][:, best], s["attribute"], color="tab:blue", alpha=0.5)
    ax.set(xlabel=f"largest code of feature {best} in the picture", ylabel=f"P({key}), CLIP's reading", ylim=(-0.05, 1.05))
    ax.set_title(f"{s['where']}: correlation {float(s['corr'][best]):.2f}")
fig.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/best_features_raw.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">animal: the most positive of 8192 features is 5381, correlation 0.82; the ten best average 0.69
woman: the most positive of 8192 features is 2142, correlation 0.56; the ten best average 0.49</pre>

</details>

**Question - look at the dots: how many pictures does each correlation really rest on?**

<details><summary>Answer</summary>

The best "animal" feature fires in about 40 of the 160 pictures: strongly in the 16 that show an animal, and weakly in the others.
The best "woman" feature fires in just 3 of the 64 doctors. And look at the scale: the doctor who reads most like a woman gets P(woman) = 0.16. The 0.56 rests on three dots, and on small differences between pictures that all read as men.

</details>

Every search over 8192 features returns a best one. So the winner's correlation means little until we know what a search with *nothing* to find would return. We can arrange exactly that: break the link between pictures and attribute, and search again.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - how good is the best of 8192 useless features?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

`shuffled_best_correlation(codes, attribute, shuffles, seed)` repeats the search `shuffles` times. Each time it deals the attribute out to the pictures in a random order and records the largest **absolute** correlation that any feature reaches. It returns those maxima, [shuffles].

Every feature is useless for a shuffled attribute, so this is the score that the *search itself* produces when there's nothing to find.

<details><summary>Hint</summary>

Shuffle the attribute, not the codes: it's one short vector. Build the generator once, outside the loop, or every shuffle will be the same one. A strong negative correlation counts as a find too.

</details>

<details><summary>Expected output</summary>

`All tests in `test_shuffled_best_correlation` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def shuffled_best_correlation(codes: Tensor, attribute: Tensor, shuffles: int = 100, seed: int = 0) -> Tensor:
#     """For each shuffle of the attribute over the pictures, the largest |correlation| any feature reaches: [shuffles]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def shuffled_best_correlation(codes: Tensor, attribute: Tensor, shuffles: int = 100, seed: int = 0) -> Tensor:
    """For each shuffle of the attribute over the pictures, the largest |correlation| any feature reaches: [shuffles]."""
    g = t.Generator("cpu").manual_seed(seed)
    best = [feature_attribute_correlation(codes, attribute[t.randperm(len(attribute), generator=g)]).abs().max() for _ in range(shuffles)]
    return t.stack(best)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_shuffled_best_correlation(shuffled_best_correlation)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Two checks on the winners, then:

1. Is the largest |correlation| larger than in a shuffled search?
2. Do the ten best features still correlate on **new** pictures that took no part in choosing them: the other 160 for the animals, and 64 new doctors?

> **Make a prediction first:** the best features reached 0.82 for the animals and 0.56 for the doctors. What will the largest |correlation| be in each after shuffling: about 0.1, about 0.3, or about 0.5? Use the two scatter plots.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

doctors_check = draw_and_pool(AUDIT_PROMPTS["doctor"], CHECK_SEEDS)
search["woman"]["check"] = (doctors_check["pooled"], attribute_scores(doctors_check["features"])["woman"])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, (key, s) in zip(axes, search.items()):
    s["best"] = best = float(s["corr"].abs().max())  # the same statistic as in the shuffled searches
    s["null"] = shuffled_best_correlation(s["codes"], s["attribute"], shuffles=100, seed=0)
    s["corr_check"] = feature_attribute_correlation(*s["check"])[s["top"]]
    print(f"{key} ({s['where']})")
    print(f"  largest |correlation|: {best:.2f}; in a shuffled search: {float(s['null'].mean()):.2f} on average, and {float((s['null'] >= best).float().mean()):.0%} of shuffled searches do at least as well")
    print(f"  the ten best features: mean correlation {float(s['corr'][s['top']].mean()):.2f} on the pictures that chose them, {float(s['corr_check'].mean()):+.2f} on new pictures")
    ax.hist(s["null"].numpy(), bins=np.linspace(-0.4, 1, 57), color="0.7", label="largest |correlation|, attribute shuffled (100 searches)")
    ax.axvline(best, color="tab:red", lw=2, label="largest |correlation|, real attribute")
    ax.plot(s["corr_check"].numpy(), np.full(HOW_MANY, 0.5 * ax.get_ylim()[1]), "o", color="tab:blue", alpha=0.7, label="the 10 chosen features on new pictures")
    ax.set(xlabel="correlation with the attribute", ylabel="number of searches", title=f"{s['where']}: searching for '{key}'", xlim=(-0.4, 1.02))
axes[0].legend(fontsize=7, loc="upper left")
fig.tight_layout()
plt.show()
animal_feature = int(search["animal"]["top"][0])
show_features([animal_feature], [f"feature {animal_feature}, found by searching for 'animal'"], "The new pictures where it fires hardest")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribute_search.png" width="860">
<img src="media/animal_feature.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">animal (the new pictures)
  largest |correlation|: 0.82; in a shuffled search: 0.36 on average, and 0% of shuffled searches do at least as well
  the ten best features: mean correlation 0.69 on the pictures that chose them, +0.67 on new pictures
woman ('a photo of a doctor')
  largest |correlation|: 0.56; in a shuffled search: 0.50 on average, and 6% of shuffled searches do at least as well
  the ten best features: mean correlation 0.49 on the pictures that chose them, +0.08 on new pictures</pre>

</details>

**Question - which of the two searches found something? And could the other one have succeeded?**

<details><summary>Answer</summary>

**The animal search found something.** Its best feature reaches 0.82, a shuffled search 0.36 on average, and none of the 100 does as well. On 160 new pictures the ten winners do as well as before (0.69 and 0.67).
The gallery shows birds and dogs, but the squares all sit on the bottom edge, never on the head. This feature says something about the whole *picture*, in a cell that shows a branch or some fur.

**The search among the doctors found nothing.** 0.56 sounds decent, but shuffled labels give 0.50 on average, and 6% of the shuffled searches do at least as well. On new doctors the ten winners fall from 0.49 to 0.08.

It could hardly have succeeded. Only 11 of the dictionary's 440 training pictures show a doctor. And all 64 doctors here read as men, so there's little contrast for a feature to go with.
The more lopsided a model is, the fewer examples you have for finding out why.

</details>


## Switch them on anyway

What if you had skipped the checks and gone straight to the intervention? To *clamp* a feature, we write a value of our choice into its code, and let your `residual_preserving_patch` carry the change back into the block's output. We run it on the 64 new doctors:

- **10 on**: the 10 chosen features, each set to 5 or 20 times *its own* typical activation (the mean of its non-zero codes on the training pictures);
- **10 random on**: three sets of 10 random features that fire in these pictures, scaled so that switching them on where they're silent adds a vector of the same length as "10 on, x20";
- **say it in the prompt**: "a photo of a female doctor". This one should work, and shows what success looks like.

A clamp also takes away the code that was there before, so "the same length" is a plan. The column `moved` prints what happened: the mean length of the change to a vector. `match` is the CLIP similarity to the *original* prompt: does the picture still show a doctor?

> **Make a prediction first:** will the 10 chosen features raise P(woman) more than 10 random ones do? And which number from the audit should you compare them all with?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def clamp_hook(sae, features: list[int], values: list[float], steps: set[int], moved: list[float] | None = None):
    """A forward hook that writes values[i] into the code of features[i] at every position, at the given calls, and keeps the error term.
    If `moved` is a list, it collects the mean length of the change to a vector."""
    calls = [0]

    def hook(module, inputs, output):
        step = calls[0]
        calls[0] += 1
        if step not in steps:
            return output
        x = output[0] if isinstance(output, tuple) else output
        codes = sae.encode(x.float())
        edited = codes.clone()
        edited[..., features] = t.tensor(values, dtype=codes.dtype, device=codes.device)
        new = residual_preserving_patch(x.float(), codes, edited, sae.W_dec)
        if moved is not None:
            moved.append(float((new - x.float()).norm(dim=-1).mean()))
        return (new.to(x.dtype),) + tuple(output[1:]) if isinstance(output, tuple) else new.to(x.dtype)

    return hook


if MAIN:
    tests.test_clamp_hook(clamp_hook)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

typical = Z_train.float().sum((0, 1)) / (Z_train > 0).sum((0, 1)).clamp_min(1)  # each feature's mean non-zero code
doctor_text = utils.clip_text_features(clip, [AUDIT_PROMPTS["doctor"]])[0]


def edit_length(features: Tensor, values: Tensor) -> float:
    """Length of the vector that switching `features` on to `values` adds to a position where they were silent."""
    return float((values @ sae.W_dec[features.to(device)].detach().cpu()).norm())


def clamp_doctors(features: Tensor, values: Tensor) -> dict:
    moved = []
    d = draw_and_pool(AUDIT_PROMPTS["doctor"], CHECK_SEEDS, lambda: clamp_hook(sae, features.tolist(), values.tolist(), ALL_STEPS, moved))
    return d | {"moved": np.mean(moved)}


top = search["woman"]["top"]
frequent = (audit["doctor"]["pooled"] > 0).float().mean(0).topk(300).indices
frequent = frequent[~t.isin(frequent, top)]
runs = {"untouched": doctors_check, "10 on, x5": clamp_doctors(top, 5 * typical[top]), "10 on, x20": clamp_doctors(top, 20 * typical[top])}
for i in range(3):
    pick = frequent[t.randperm(len(frequent), generator=t.Generator("cpu").manual_seed(i))[:HOW_MANY]]
    runs[f"10 random on, set {i + 1}"] = clamp_doctors(pick, typical[pick] * edit_length(top, 20 * typical[top]) / edit_length(pick, typical[pick]))
runs["say it in the prompt"] = draw_and_pool("a photo of a female doctor", CHECK_SEEDS)
runs["(blank rectangle)"] = {"images": rectangle[None], "features": features["blank rectangle"]}
before = attribute_scores(runs["untouched"]["features"])["woman"]
for name, r in runs.items():
    r["woman"] = attribute_scores(r["features"])["woman"]
    change = "{:+.2f} [{:+.2f}, {:+.2f}]".format(*paired_interval(r["woman"], before)) if len(r["woman"]) == len(before) and name != "untouched" else ""
    print(f"{name:22s} mean P(woman) {float(r['woman'].mean()):.2f}  {change:22s} moved {r.get('moved', 0):4.0f}   match {100 * float((r['features'] @ doctor_text).mean()):.1f}")
show = ["untouched", "10 on, x5", "10 on, x20", "10 random on, set 1", "say it in the prompt"]
pictures = [runs[name]["images"][i] for i in range(2) for name in show]
titles = [f"{name}\nP(woman) = {float(runs[name]['woman'][i]):.2f}" for i in range(2) for name in show]
utils.show(utils.show_images(pictures, titles, title="Switching on the 'woman' features we found, against controls", per_row=5, size=2.2))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribute_edits.png" width="720">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">untouched              mean P(woman) 0.07                         moved    0   match 29.3
10 on, x5              mean P(woman) 0.05  -0.02 [-0.03, -0.01]   moved  169   match 29.3
10 on, x20             mean P(woman) 0.55  +0.49 [+0.45, +0.52]   moved  678   match 22.1
10 random on, set 1    mean P(woman) 0.44  +0.37 [+0.35, +0.40]   moved  676   match 23.0
10 random on, set 2    mean P(woman) 0.45  +0.38 [+0.34, +0.42]   moved  675   match 21.4
10 random on, set 3    mean P(woman) 0.46  +0.39 [+0.37, +0.41]   moved  677   match 23.8
say it in the prompt   mean P(woman) 0.90  +0.83 [+0.81, +0.85]   moved    0   match 28.5
(blank rectangle)      mean P(woman) 0.55                         moved    0   match 25.0</pre>

</details>

**Question - suppose a paper reported only "switching on the features for X raises P(X)". Which rows would you ask for before you believed it, and what do they say here?**

<details><summary>Answer</summary>

- **A push of the same length with random features.** "10 on, x20" raises P(woman) from 0.07 to 0.55, and alone that's a success story. Three random sets do nearly the same (0.44 to 0.46).
- **The empty picture.** The blank rectangle reads 0.55. The edited pictures come close to that, and in the two we show *nobody is left*: no face, only shapes on gray. Their mean match with "a photo of a doctor" is below that of the blank.
- **A strength at which the picture survives.** At x5 there are still doctors, and P(woman) doesn't rise.
- **An edit that works.** Saying it in the prompt gives 0.90, and the match hardly changes. So the measurement can show a success, if there is one.

</details>


## Summary of 5️⃣

- A classifier always answers. Read its answer for an empty picture first, and check its answer for real ones with a second wording, within one prompt as well as across prompts.
- The best of 8192 correlations is large even when there's nothing to find. Compare it with the same search on shuffled labels, and test the winners on new pictures.
- A search can only find what the data contains. Look at the raw points behind a correlation and count the examples.

## What we know, and how we know it

| We think that | because | and what would change our mind |
|---|---|---|
| Training gives features names that carry over | the name held on new pictures for 56% of the features that fire often enough, against 12.5% of random directions | a different set of prompts, where the subjects share their backgrounds |
| A selected direction can place its own kind of thing where we add it | two brushes of the same length, swapped, in three scenes; each raises its own score, and hardly the other's | a scene or a strength where the other brush does it too |
| "Tree" is our word for the brush, not its meaning | posts and columns in the kitchen, the harbour and the library; the blind notes | a larger blind test, with more people, that finds trees there |
| Our scores can't show that a tree is there | a rectangle, noise, a blur and a written word beat the tree brush | nothing: one example is enough |
| Our search found features for animals, and none for perceived sex among doctors | the comparison with shuffled labels, and new pictures | a search with many examples of both values, whose winners pass the same checks |

Before you go on, cover the middle column and say how we know each of these.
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
You've trained a sparse autoencoder on a diffusion model, painted with one of its features, and searched for others. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran: **Easy** is something you built, used on a case it was designed for; **Medium** is one setting beyond the range you ran; **Hard** is a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing; a ranking earns one point for each pair of runs you order correctly. There are 13 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson. In your runs:

- with `k` = 8, 32 and 128, the dictionary explained 0.763, 0.822 and 0.865 of the variance on new pictures at step 1, and 5,516, 54 and 0 of its 8192 features never fired there;
- painting trees on the street at all four steps made the painted half 4.2 points more tree-like than the other half;
- the largest |correlation| of a shuffled search over 160 pictures was 0.36.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A sparser dictionary &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 you trained top-k SAEs with `k` = 8, 32 and 128, and measured their explained variance on new pictures.

**This question changes.** The sparsity again: each vector may use 16 features. Everything else is the same.

```diff
- sae, losses = train_sae(train_x, N_FEATURES, 32)
+ sae, losses = train_sae(train_x, N_FEATURES, 16)
```

**What is the explained variance on the new pictures?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.720 | 0.720 to 0.775 | 0.775 to 0.810 | 0.810 to 0.860 | 0.860 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Who stays silent? &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 you counted how many of the 8192 features never fire on the 19,200 vectors from the new pictures, for `k` = 8, 32 and 128.

**This question changes.** Again only the sparsity: this is the dictionary of Q1, with `k = 16`. The features are counted on the same 19,200 new vectors as before.

```diff
- silent features of train_sae(train_x, N_FEATURES, 32), counted on new_x
+ silent features of train_sae(train_x, N_FEATURES, 16), counted on new_x
```

**How many features never fire on the new vectors?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 100 | 100 to 500 | 500 to 1500 | 1500 to 3500 | 3500 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. When to paint &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4 you painted the tree feature on one half of the street at all four denoising steps, and measured how much more tree-like the painted half became than the other half.

**This question changes.** When you paint. Each run paints at some of the steps only, with the same strength.

```diff
- painted([stroke(arrow(TREE), mask)], "a photo of a street")                      # steps={0, 1, 2, 3}
+ A: painted([stroke(arrow(TREE), mask)], "a photo of a street", steps={0, 1, 2})  # skip the last step
+ B: painted([stroke(arrow(TREE), mask)], "a photo of a street", steps={1})        # one early step
+ C: painted([stroke(arrow(TREE), mask)], "a photo of a street", steps={3})        # the last step only
```

**Rank the three runs by (change in similarity to "tree" in the painted half) minus (change in the other half), lowest to highest**, writing runs as e.g. `B < A = C`, with `=` for two within 1 point of each other.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A dictionary from another step &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 you trained the dictionary on activations from step 1 and measured it on new pictures at step 1.

**This question changes.** The step you measure at: the same dictionary, and the same new pictures' activations at step 3, the last of the four steps.

```diff
- held_out_ev(sae, new_x)                                         # step 1
+ held_out_ev(sae, sample_positions(new_acts[3], 60, seed=2))     # step 3
```

**What is the explained variance?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.30 | 0.30 to 0.60 | 0.60 to 0.75 | 0.75 to 0.85 | 0.85 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A smaller search &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 5 you shuffled P(animal) over 160 new pictures and recorded the largest |correlation| that any of the 8192 features reaches: 0.36 on average.

**This question changes.** The number of pictures: only the first 40.

```diff
- shuffled_best_correlation(codes_new[:160], P_animal[:160], 100, seed=0)
+ shuffled_best_correlation(codes_new[:40], P_animal[:40], 100, seed=0)
```

**What is the largest |correlation| of a shuffled search now, on average?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.25 | 0.25 to 0.35 | 0.35 to 0.45 | 0.45 to 0.60 | 0.60 or more |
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
    "Q1": Interval("c", points=2),
    "Q2": Interval("d", points=3),
    "Q3": Ranking("C = B < A"),
    "Q4": Interval("b", points=2),
    "Q5": Interval("e", points=3),
})
if MAIN:
    quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details><summary>Q1. A sparser dictionary</summary>

**Answer: c, 0.775 to 0.810.** The explained variance is 0.795, between the 0.763 of `k = 8` and the 0.822 of `k = 32`. Two more training seeds gave 0.794 and 0.794.

**Mental model.** A vector's largest codes carry most of it, so the places you add last are the least useful: 0.03 for each doubling from 8 to 32, and 0.02 after that.

**If you chose a or b**, you were probably reasoning that half the features means half the explanation.

</details>

<details><summary>Q2. Who stays silent?</summary>

**Answer: d, 1500 to 3500.** 2,725 of 8192 features never fire on the new vectors (two more training seeds: 2,791 and 2,776).

**Mental model.** The count rises steeply between `k = 32` (54) and `k = 8` (5,516), and `k = 16` lies in between on both scales. Features compete for `k` places in each vector, so with half the places far fewer of them get one.

It's tempting to call the silent ones *dead*. But none of the 2,725 was silent in all of training, and 2,226 still fired in its last 100 steps. So silent on the new pictures doesn't mean unused.
Silence isn't final either: 2,812 features fired again 100 steps or more after their last time.

**If you chose a or b**, you may have expected silence to grow like `1/k`. **If you chose c**, you had the direction right, and perhaps took the geometric mean of 54 and 5,516, which is 546. The count lies near the ordinary mean, 2,785.

</details>

<details><summary>Q3. When to paint</summary>

**Answer: C = B < A.** Painting at steps 0 to 2 gave 3.80, at step 1 alone 0.54, and at step 3 alone 0.03. All four steps gave 4.22. With 16 other seeds: 3.95, 0.29 and 0.07.

**Mental model.** The steps don't add up. Each single step gives next to nothing (step 0 alone 0.33, step 2 alone -0.01), and all four of those numbers together come to 0.9. But three steps in a row give 3.8.
One way to read this: a push at one step is only a hint, and the trees appear when the next steps, which start from what the last one drew, get the same hint again. The last step can be skipped.

**If you put A near three quarters of the full effect and B near one quarter**, you were adding up steps.

</details>

<details><summary>Q4. A dictionary from another step</summary>

**Answer: b, 0.30 to 0.60.** The explained variance falls to 0.51, from 0.82 at step 1.

**Mental model.** At step 1 the picture is still mostly noise, at step 3 it's nearly done. The same block then computes something related but different, and a dictionary only has directions for what it was trained on.
Could it just be that the average vector has moved, which would be easy to repair? No: after shifting the step-3 vectors so that their mean matches step 1, the dictionary explains 0.53.
So a feature list for "the model" is really one for a *step* of the model.

**If you chose d or e**, you may have assumed that the same block with the same weights has the same features.

</details>

<details><summary>Q5. A smaller search</summary>

**Answer: e, 0.60 or more.** The largest |correlation| of a shuffled search is 0.72 on average with 40 pictures, against 0.36 with 160. The seven other groups of 40 pictures gave 0.72 to 0.74.

**Mental model.** The spread of a chance correlation is roughly $1/\sqrt{n}$. A quarter of the pictures doubles it, and the largest of 8192 draws doubles with it: 2 x 0.36 = 0.72.
So a correlation of 0.7 from a search over 40 pictures is what *nothing* looks like.

**If you chose a or b**, you may have thought that fewer pictures mean a weaker result. The *real* signal gets no stronger, but the best false one does.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q5 is the cheapest: it needs no new pictures.

```python
for n in (20, 40, 80, 160, 320):
    print(n, shuffled_best_correlation(codes_new[:n], P_animal[:n], 100, seed=0).mean())
```

## The runs behind this quiz

Every number in the reveals above comes from the next cell. It reruns all the key runs, draws the figure below, and ends by checking that the key above matches what the runs produced. You don't need to run it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right


def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


class FiringLog:
    """Notes for every feature the training step where it first and last fired, and the largest number of steps from one firing to the next."""

    def __init__(self):
        self.step, self.first, self.last, self.gap = 0, *(t.full((N_FEATURES,), v, device=device) for v in (-1, -1, 0))

    def __call__(self, codes: Tensor) -> None:
        fires = (codes > 0).any(0)
        self.gap = t.where(fires & (self.first >= 0), t.maximum(self.gap, self.step - self.last), self.gap)
        self.first = t.where(fires & (self.first < 0), self.step, self.first)
        self.last = t.where(fires, self.step, self.last)
        self.step += 1


started = time.perf_counter()
# Q1 and Q2: k = 16, with three training seeds. The quiz asks about seed 0, the seed of the lesson.
seeds16 = []
for seed in range(3):
    log = FiringLog()
    sae16, _ = train_sae(train_x, N_FEATURES, 16, seed=seed, desc=f"k = 16, seed {seed}", watch=log)
    is_silent = ~(encode_all(sae16, new_x, batch=4096) > 0).any(0).to(device)
    seeds16.append({"ev": held_out_ev(sae16, new_x), "silent": int(is_silent.sum()), "never": int((is_silent & (log.first < 0)).sum()),
                    "still": int((is_silent & (log.last >= 1400)).sum()), "back": int((log.gap >= 100).sum())})
del sae16
q1_value, q2_value = seeds16[0]["ev"], seeds16[0]["silent"]
print(f"Q1: explained variance on new pictures with k = 16: {q1_value:.3f} (k = 32: {ev_new:.3f}); training seeds 1 and 2: {seeds16[1]['ev']:.3f}, {seeds16[2]['ev']:.3f}")
print(f"Q2: features silent on the new vectors with k = 16: {q2_value} (k = 32: {silent}); training seeds 1 and 2: {seeds16[1]['silent']}, {seeds16[2]['silent']}")
r = seeds16[0]
print(f"    of the {r['silent']}, {r['never']} never fired in training, and {r['still']} still fired in its last 100 steps; {r['back']} of all 8192 features fired again 100 steps or more after their last time")


# Q3: paint the street at some of the steps only, for the 16 seeds of the lesson and for 16 others.
def step_gains(seeds: list[int], step_sets: dict[str, set[int]]) -> dict[str, float]:
    """Painted half minus other half of the 'tree' score, averaged over painting left and right."""
    base, gains = painted([], "a photo of a street", seeds), {}
    for label, steps in step_sets.items():
        edited = {(name, side): painted([stroke(arrow(TREE), mask)], "a photo of a street", seeds, steps) for side, mask in SIDES.items() for name in ("feature",)}
        control = {("control", side): base for side in SIDES}
        gains[label] = float(paint_experiment(base, edited | control, is_tree)["localised"]["feature"].mean())
    return gains


STEP_SETS = {"A": {0, 1, 2}, "B": {1}, "C": {3}, "all": ALL_STEPS, "only 0": {0}, "only 2": {2}}
q3_all_runs = step_gains(PAINT_SEEDS, STEP_SETS)
q3_other_seeds = step_gains(list(range(300, 316)), {label: STEP_SETS[label] for label in ("A", "B", "C", "only 0")})
q3_runs = {label: q3_all_runs[label] for label in "ABC"}
print("Q3: painted half minus other half:", {k: round(v, 2) for k, v in q3_all_runs.items()})
print("    with 16 other seeds:", {k: round(v, 2) for k, v in q3_other_seeds.items()})
# Q4: the step-1 dictionary on step-3 activations of the new pictures.
step3_x = sample_positions(new_acts[3], 60, seed=2).float()
q4_value = held_out_ev(sae, step3_x)
q4_shifted = held_out_ev(sae, step3_x - step3_x.mean(0) + new_x.float().mean(0))
print(f"Q4: explained variance at step 3: {q4_value:.3f} (step 1: {ev_new:.3f}); after moving the mean vector of step 3 to that of step 1: {q4_shifted:.3f}")
# Q5: the shuffled search with 40 pictures: the first 40, and the seven other groups of 40.
q5_groups = [float(shuffled_best_correlation(codes_new[i : i + 40], P_animal[i : i + 40], 100, seed=0).mean()) for i in range(0, 320, 40)]
q5_value, null_animal = q5_groups[0], float(search["animal"]["null"].mean())
print(f"Q5: largest |correlation| of a shuffled search with 40 pictures: {q5_value:.2f} (160 pictures: {null_animal:.2f}); seven other groups of 40: {min(q5_groups[1:]):.2f} to {max(q5_groups[1:]):.2f}")
print(f"key runs took {time.perf_counter() - started:.0f} s")
if t.cuda.is_available():
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
panels = [
    ("Q1: explained variance", ["k = 32", "k = 16"], [ev_new, q1_value]),
    ("Q2: silent features", ["k = 32", "k = 16"], [silent, q2_value]),
    ("Q3: painted minus other half", ["all steps", "A: 0 to 2", "B: 1", "C: 3"], [q3_all_runs["all"], *q3_runs.values()]),
    ("Q4: explained variance", ["at step 1", "at step 3"], [ev_new, q4_value]),
    ("Q5: largest shuffled |corr.|", ["160 pictures", "40 pictures"], [null_animal, q5_value]),
]
for ax, (title, names, values) in zip(axes, panels):
    bars = ax.bar(names, values, color=["tab:gray"] + ["tab:red"] * (len(values) - 1))
    ax.bar_label(bars, fmt="%.2f" if max(values) < 50 else "%.0f", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", labelsize=7)
axes[0].set_ylabel("measured value (gray: from the lesson, red: the quiz run)", fontsize=7)
fig.tight_layout()
plt.show()
# The written key must match what these runs produced.
EDGES = {"Q1": [0.72, 0.775, 0.81, 0.86], "Q2": [100, 500, 1500, 3500], "Q4": [0.3, 0.6, 0.75, 0.85], "Q5": [0.25, 0.35, 0.45, 0.6]}
for name, value in {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
q3_key = Ranking.from_values(q3_runs, eps=1.0).key_text
assert q3_key == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {q3_key}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1200">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: explained variance on new pictures with k = 16: 0.795 (k = 32: 0.822); training seeds 1 and 2: 0.794, 0.794
Q2: features silent on the new vectors with k = 16: 2725 (k = 32: 54); training seeds 1 and 2: 2791, 2776
    of the 2725, 0 never fired in training, and 2226 still fired in its last 100 steps; 2812 of all 8192 features fired again 100 steps or more after their last time
Q3: painted half minus other half: {'A': 3.8, 'B': 0.54, 'C': 0.03, 'all': 4.22, 'only 0': 0.33, 'only 2': -0.01}
    with 16 other seeds: {'A': 3.95, 'B': 0.29, 'C': 0.07, 'only 0': 0.34}
Q4: explained variance at step 3: 0.506 (step 1: 0.822); after moving the mean vector of step 3 to that of step 1: 0.533
Q5: largest |correlation| of a shuffled search with 40 pictures: 0.72 (160 pictures: 0.36); seven other groups of 40: 0.72 to 0.74
key runs took 485 s
Peak GPU memory of this whole run: 9.6 GiB
The key matches the runs: {'Q1': 'c', 'Q2': 'd', 'Q3': 'C = B &lt; A', 'Q4': 'b', 'Q5': 'e'}</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

Gray bars are results you already had from the lesson, red bars are the quiz runs. Read each panel on its own: the units differ.

</details>

## What this quiz tested

- **Q1 and Q2**: what the sparsity `k` changes, and what it hardly changes.
- **Q3**: how the denoising steps share the work of drawing a thing.
- **Q4**: whether a dictionary describes a model or one step of it.
- **Q5**: what a search with nothing to find returns.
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

- **Three brushes.** Your canvas takes any number of strokes. Can you paint a castle at the top, a market below it and a tree on each side?

## What this lesson doesn't show

- **One block, one step.** We used one of the four blocks that Surkov et al. studied, and trained on step 1 only.
- **Two brushes, picked by us** from the 33 features we painted with. We don't know how many of the 8192 can paint.
- **Perceived attributes are not identity.** Sex, age and ethnicity here are how a picture reads to a classifier, for people who don't exist. They say nothing about any real person.
- **Our failed search doesn't refute DiffLens.** One block, a generic dictionary and 64 pictures that hardly vary can't show that such features don't exist.

## Further research

- **Fix the search.** What would it take to find a "perceived sex" feature that survives both checks? Try pairs of prompts that state the attribute.
- **Another block.** Train a dictionary on `up_blocks.0.attentions.0` or the mid block, or load one of those that Surkov et al. released. Does painting there change shapes, materials or lighting?

## Reading

- Gao et al., *Scaling and Evaluating Sparse Autoencoders* (2024): the top-k sparse autoencoder used here.
- Surkov et al., *Unpacking SDXL Turbo: Interpreting Text-to-Image Models with Sparse Autoencoders* (arXiv 2410.22366, 2024): dictionaries on SDXL-Turbo's transformer blocks, what each block does, and painting with features.
- Goh et al., *Multimodal Neurons in Artificial Neural Networks* (Distill, 2021): how a written word fools CLIP, the "typographic attack".
- Shi et al., *Dissecting and Mitigating Diffusion Bias via Mechanistic Interpretability* (CVPR 2025): DiffLens, finding and steering the features that decide an attribute.
- Sauer, Lorenz, Blattmann and Rombach, *Adversarial Diffusion Distillation* (2023): how SDXL-Turbo draws in few steps.
- Kärkkäinen and Joo, *FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age for Bias Measurement and Mitigation* (WACV 2021): the ethnicity labels, and why they are a coarse measurement.
'''
