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

To find out, you need a number that means something. SDXL-Turbo doesn't hand you one: a block's output is 1280 numbers at each of 256 positions, and no single one of them has an obvious meaning.
So you'll first train a sparse autoencoder that rewrites those vectors in 8192 features, and learn to read them.
Then you'll pick one, say what you think it draws, and paint with it.

In this section you will:

- record what one block of SDXL-Turbo computes while it draws, and train a top-k sparse autoencoder on about 97,000 of its activation vectors;
- name features by the pictures that light them up, and test the names on pictures the dictionary never saw, against shuffled labels;
- **paint** with a feature: add it to one half of a picture, then to the other, and see what appears and where, against a push of exactly the same length in a random direction (the signature result);
- measure what you saw, first with a popular CLIP score and then with a score built for the claim;
- search 8192 features for the ones behind an attribute the prompt never mentions (the weather, or the *perceived* sex of the people drawn for "a doctor"), and put the best candidates through three checks.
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

You'll draw pictures with SDXL-Turbo in four steps, record what one transformer block computes at every step, and turn the recordings into a table of activation vectors.

> ##### Learning Objectives
>
> - Implement a hook that records a block's output at every step, and a sampler that keeps a few random positions of every picture
> - Understand why a block's output at a position is a vector we can treat like a language model's residual stream
> - Understand why the pictures we train on, choose with and report on must be three separate sets

### 2️⃣ A top-k sparse autoencoder

You'll build a top-k sparse autoencoder, pick a block for it, train it, and measure it on pictures that had no say in either.

> ##### Learning Objectives
>
> - Implement a top-k encoder and a linear decoder, and measure reconstruction error, explained variance and the number of live features
> - Compare two blocks on one set of pictures and report the winner's score on another
> - Understand what the error term is and what the sparsity level `k` trades off

### 3️⃣ Read a feature

You'll find the pictures where a feature fires hardest, give it a name, and test whether the name survives on new pictures.

> ##### Learning Objectives
>
> - Implement a reader that lists distinct pictures and never lists one where the feature is silent
> - Measure whether a feature's name holds on new pictures, against shuffled subjects

### 4️⃣ Paint with a feature

You'll switch a feature on in one part of a picture and look. Then you'll work out how to measure what you saw, which is harder than it sounds.

> ##### Learning Objectives
>
> - Implement an edit that adds a feature at chosen positions and keeps everything the dictionary doesn't explain
> - Implement a control with exactly the same length as the edit
> - Compare two scores for the same edit, and say what each one rewards
> - Design and implement the experiment that tests *what* appears and *where*, with its control and an interval

### 5️⃣ Search for an attribute

You'll audit what "a photo of a doctor" leaves open, search the dictionary for features that go with one attribute, and check what the search found.

> ##### Learning Objectives
>
> - Implement zero-shot attribute scores from CLIP, with a probability for perceived sex and a continuous perceived age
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

The exercise tests run on a CPU in seconds. The lesson's runs need a CUDA GPU: SDXL-Turbo in fp16 draws a 512 x 512 picture in about 0.2 seconds, and a full run draws about 3,200 pictures and trains several small dictionaries.
A full run took about 25 minutes on an NVIDIA RTX 5090 Laptop GPU, with a peak of 9.5 GiB of GPU memory, so it should fit on a 12 GB GPU without much to spare; a slower GPU takes proportionally longer.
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

Check for a tuple first and take its only element. A hook that returns nothing leaves the output alone. If you store the tensor itself, a later in-place edit would change your recording too, so store a detached copy.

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
## Look before you compress

Point your hook at the four pictures above. Each picture is now 256 vectors of 1280 numbers, one for each cell of a 16 x 16 grid.
We can't look at 1280 numbers, but we can look at three: take the three directions along which these vectors vary most (their top principal components), and show them as red, green and blue.
Two cells get the same colour when the block computes similar things there. The colours themselves have no meaning.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

BLOCKS = {
    "down_blocks.2.attentions.1": unet.down_blocks[2].attentions[1].transformer_blocks[-1],
    "up_blocks.0.attentions.1": unet.up_blocks[0].attentions[1].transformer_blocks[-1],
}
STEP = 1  # the denoising step (0 to 3) we'll study
GRID = 16  # a block's 256 positions are a 16 x 16 map of the picture
store = []
four_prompts = ["a photo of a street", "a photo of a doctor", "a photo of a cat", "a photo of a lake"]  # the pictures above
utils.generate(pipe, four_prompts, [0, 1, 2, 3], hooks=[(BLOCKS["down_blocks.2.attentions.1"], record_block_hook(store))])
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

Regions of the picture come out as regions of colour. In the street, the sky is a wedge of its own colour between two walls of buildings; the doctor's white coat stands out from the face and the background; the cat is a patch of its own against its background.
So the block's vector at a cell depends on what is *in* that cell.

There's a second pattern: each picture also has an overall colour of its own. The lake stays in one family of colours from top to bottom, water and trees alike. So a vector also carries something about the whole picture.
And a surprise at the edges: the corner cells have nearly the same colour in all four pictures, whatever they show. We'll have no use for that here, but it's the kind of thing you only find by looking.

</details>


So a block's output is a *map*, and the vector in one cell says something about that cell of the picture. Hold on to that: it's what will let us edit one part of a picture in Part 4.
It also has a practical consequence. Neighbouring cells hold nearly the same vector, so training on all 256 would mean showing the autoencoder almost the same thing many times.
'''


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

`sample_positions(acts, per_image, seed)` takes activations [images, positions, channels] and returns [images x per_image, channels]: for each image, `per_image` positions drawn **without replacement**, using a CPU `torch.Generator` seeded with `seed`.

<details><summary>Hint</summary>

A random permutation, cut short, draws without replacement; make a fresh one for every image from the same generator. `t.gather` along dimension 1 picks all positions at once, if you expand the index to the channel dimension.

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
## Three sets of pictures

We'll make three kinds of decision in this lesson, and each needs pictures of its own.

- **train** (440 pictures): the dictionary learns from these, and we name its features on them.
- **choose** (40 pictures): we pick which block to study on these.
- **new** (320 pictures): nothing is trained or chosen on these. Every number we *report* about the dictionary comes from here.

Why not reuse the 40 "choose" pictures for the final score? Because we'd be reporting the winner's score on the pictures that made it the winner, and a winner is partly lucky.

A picture is fixed by its prompt and its seed. Picture `s` shows subject `s % 40`, so three separate ranges of seeds give three separate sets, each covering all 40 subjects.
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
PICTURE_SETS = {"train": range(0, 440), "choose": range(440, 480), "new": range(20_000, 20_320)}  # seeds


def subjects_of(seeds) -> Tensor:
    """The subject number of each picture."""
    return t.tensor([seed % len(SUBJECTS) for seed in seeds])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell draws the first two sets and records two candidate blocks at all four steps with your hook.
The activations stay in half precision on the CPU: [480, 256, 1280] per block and step is about 315 MB.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def collect_acts(seeds, blocks: dict, batch: int = 8) -> tuple[dict, Tensor]:
    """Draw 'a photo of <subject>' for every seed with a recording hook on every block.
    Returns ({block: [step][n, 256, 1280] fp16 on the CPU}, pictures [n, 3, 512, 512] as uint8)."""
    seeds = list(seeds)
    acts = {name: [[] for _ in range(STEPS)] for name in blocks}
    pictures = []
    for i in tqdm(range(0, len(seeds), batch), desc="drawing"):
        chunk = seeds[i : i + batch]
        stores = {name: [] for name in blocks}
        hooks = [(module, record_block_hook(stores[name])) for name, module in blocks.items()]
        images = utils.generate(pipe, [f"a photo of {SUBJECTS[s % len(SUBJECTS)]}" for s in chunk], chunk, hooks=hooks)
        pictures.append((images * 255).round().to(t.uint8))
        for name in blocks:
            assert len(stores[name]) == STEPS, f"expected {STEPS} calls, the hook saw {len(stores[name])}"
            for step in range(STEPS):
                acts[name][step].append(stores[name][step].half().cpu())
    return {name: [t.cat(v) for v in steps] for name, steps in acts.items()}, t.cat(pictures)


started = time.perf_counter()
train_acts, _ = collect_acts(PICTURE_SETS["train"], BLOCKS)
choose_acts, _ = collect_acts(PICTURE_SETS["choose"], BLOCKS)
for name in BLOCKS:
    a = train_acts[name][STEP].float()
    print(f"{name}: {tuple(a.shape)} at step {STEP}, mean vector length {a.norm(dim=-1).mean():.0f}")
print(f"drawing 480 pictures took {time.perf_counter() - started:.0f} s")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">down_blocks.2.attentions.1: (440, 256, 1280) at step 1, mean vector length 151
up_blocks.0.attentions.1: (440, 256, 1280) at step 1, mean vector length 164
drawing 480 pictures took 103 s</pre>

</details>

## Summary of 1️⃣

- A hook on one transformer block gives, for every picture, four tensors (one per step) of 256 position vectors of 1280 numbers. Together they are a map of the picture.
- We keep a few random positions per picture, so that the autoencoder sees many different vectors and not many copies of one.
- Pictures we train on, pictures we choose with and pictures we report on are three separate sets.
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

A block's output at one position is a 1280-number vector that mixes everything the network knows about that bit of the picture: a brick wall, wet pavement, a person's hair, which way the light comes from.
We can't read the 1280 coordinates one by one, because the network doesn't use them one concept per coordinate (superposition, [1.5.4](https://learn.arena.education/chapter1_transformer_interp/54_toy_models_of_superposition_and_saes/)).
A **sparse autoencoder** (SAE) tries to find a longer list of directions, a *dictionary* of 8192 here, such that every vector is the sum of just a few of them. Each direction is a **feature** and the few that are used for a vector are its active features.

A **top-k** SAE gets sparsity by construction, not by a penalty: the encoder computes a score for every feature, and keeps only the `k` largest.

$$z = \text{TopK}_k\big(\text{ReLU}((x - b_{dec})\, W_{enc} + b_{enc})\big), \qquad \hat{x} = z\, W_{dec} + b_{dec}$$

Here $z$ holds the **codes** of the 8192 features, at most `k` of them non-zero. Row `i` of $W_{dec}$ is feature `i`'s direction, a unit vector.

We train it to make `x_hat` close to `x`. What it can't reconstruct, `x - x_hat`, is the **error term**; we'll need it in Part 4. If you built SAEs in [1.3.3] and [6.1], this is the TopK variant of 6.1.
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

Apply the ReLU before the top-k, or negative scores can win a place when fewer than `k` are positive. `topk` returns both values and indices, which are the two things `scatter` needs.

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

The mean vector has one number per channel: average over the n rows, not over everything. For the last one, first ask of each *column* whether it's ever positive, then count.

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

The training loop is plumbing, so here it is: Adam on the reconstruction error, batches of 4096 vectors, and the decoder's rows set back to unit length after every step (otherwise the network could shrink the codes and grow the decoder).
We start `b_dec` at the mean activation. The training set is 440 pictures x 220 random positions, about 97,000 vectors, from **step 1**, the second of the four steps: the picture's content is already there and noise is still being removed.
We use `k = 32` and 8192 features, 6.4 times as many as there are channels.

But first, which block? The cell below trains a quick dictionary (400 steps) on each of the two blocks and compares them on the 40 *choose* pictures.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PER_IMAGE = 220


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
        loss = reconstruction_mse(x, sae(x)[0])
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


choice = {}
for name in BLOCKS:
    train_x = sample_positions(train_acts[name][STEP], PER_IMAGE, seed=0)
    choose_x = sample_positions(choose_acts[name][STEP], PER_IMAGE, seed=1)
    quick_sae, _ = train_sae(train_x, steps=400, desc=name)
    choice[name] = held_out_ev(quick_sae, choose_x)
    print(f"{name}: explained variance {choice[name]:.3f} on the choose pictures after 400 steps")
del quick_sae
BLOCK = max(choice, key=choice.get)
print(f"We keep {BLOCK}.")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">down_blocks.2.attentions.1: explained variance 0.784 on the choose pictures after 400 steps
up_blocks.0.attentions.1: explained variance 0.748 on the choose pictures after 400 steps
We keep down_blocks.2.attentions.1.</pre>

</details>

The block that is easiest to reconstruct isn't necessarily the one with the most useful features, so this is a first look and not a ranking. Surkov et al. studied four blocks, each with a different job.

Now we draw the 320 *new* pictures, train the full dictionary on the block we kept, and score it on pictures that had no say in anything.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_FEATURES, K = 8192, 32
new_acts, new_pictures = collect_acts(PICTURE_SETS["new"], {BLOCK: BLOCKS[BLOCK]})
new_acts = new_acts[BLOCK]
train_x = sample_positions(train_acts[BLOCK][STEP], PER_IMAGE, seed=0)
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
training took 70 s
explained variance: 0.907 on training vectors, 0.825 on new pictures
38 of 8192 features never fire on the 19,200 new vectors</pre>

</details>

**Question - the dictionary does slightly worse on new pictures than on its training vectors. Is that a problem? And what does the right-hand plot tell you that the explained variance doesn't?**

<details><summary>Answer</summary>

It explains 0.907 of the variance on its training vectors and 0.825 on pictures it never saw. That's mild overfitting: most of what it learned carries over. But it's why we report the second number.

The right-hand plot shows *how* the work is shared. If all features fired equally often, each would fire on 32 / 8192 = 0.4% of the vectors (dashed line).
Instead the rates spread over two to three powers of ten: a few features fire on several percent of all vectors, many are specialists that need the right picture, and 38 never fire on the new vectors at all.
Two dictionaries can have the same explained variance and share the work very differently.

</details>


## Summary of 2️⃣

- A top-k SAE keeps the `k` largest of 8192 scores per vector. What it can't reconstruct is the error term.
- Explained variance on new pictures says how well the dictionary generalises. Count silent features on a fixed set of vectors, or two dictionaries' counts can't be compared.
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
We have 8192 directions that explain the block's vectors well. Nothing so far says that any of them *means* anything. That's the question for this part.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What does a feature look at?

A feature is a direction in a 1280-dimensional space, and its number tells us nothing. What it *means* shows in where it fires. So for each feature we find the pictures where its code is largest, and look at the spot where it fires.
A position is one of the 16 x 16 cells of a picture, 32 x 32 pixels each.

It's easy to fool yourself here, in two ways.

- A feature can fire at 30 positions that all lie in **one** picture. Its "top 8" would then be eight neighbouring bits of one castle, and look wonderfully consistent. So we count pictures, not positions.
- If a feature fires in only three pictures, a `topk(8)` will happily fill the list with five pictures where its code is **zero**. Those aren't examples of anything, so they must not be in the list.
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

First reduce each image to one number, its strongest code, and remember where it was (`max` along a dimension returns both). Only then rank the images. Filter at the end.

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
Look at some raw output before we summarise anything. The next cell takes the three features that reach the largest codes on the 320 new pictures, and shows the eight pictures where each fires hardest. The red square is the cell where it fires.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

Z_train = encode_all(sae, train_acts[BLOCK][STEP])  # [440, 256, 8192]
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

The first two rows both seem to be about **blackboards**: the square sits on the green board, whether a teacher stands in front of it or the room is empty. "A classroom" or "a teacher" would both miss that.
And why are there *two* such features, with nearly the same eight pictures? The dictionary has room to split one thing over several features, and nothing in its training forbids it.

The third row is about castles, and more precisely about stone walls: no square sits on the sky, the grass or the trees.

</details>

You can do this for three features. For 8192 we need something that doesn't need your eyes, and we need a way to find out whether a name is any good.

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

The control shuffles the subjects of the new pictures, so that a name can only hold by luck.

> **Make a prediction first:** of the features that look consistent on the training pictures, what share will keep their name on new pictures: nearly all, about half, or few?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

subject_train, subject_new = subjects_of(PICTURE_SETS["train"]), subjects_of(PICTURE_SETS["new"])
shuffled_new = subject_new[t.randperm(len(subject_new), generator=t.Generator("cpu").manual_seed(0))]

readable = [f for f in range(N_FEATURES) if (peak_train[:, 0, f] > 0).sum() >= 16]  # fires in at least 16 training pictures
named = {}  # feature -> (subject, share on new pictures, share on new pictures with shuffled subjects)
for f in tqdm(readable, desc="naming features"):
    subject, share = subject_share(peak_train, f, subject_train)
    if share >= 0.75:
        named[f] = (subject, subject_share(peak_new, f, subject_new, subject=subject)[1], subject_share(peak_new, f, shuffled_new, subject=subject)[1])
new_shares = np.array([v[1] for v in named.values()])
shuffled_shares = np.array([v[2] for v in named.values()])
print(f"{len(readable)} features fire in at least 16 training pictures; {len(named)} of them ({len(named) / len(readable):.0%}) look consistent there")
print(f"on new pictures the name holds for {(new_shares >= 0.75).mean():.0%} of those (subjects shuffled: {(shuffled_shares >= 0.75).mean():.0%})")
print(f"mean share of the 8 strongest new pictures that show the named subject: {new_shares.mean():.2f} (shuffled: {shuffled_shares.mean():.2f})")
fig, ax = plt.subplots(figsize=(7, 3.4))
bins = np.arange(-0.5, 9.5)
ax.hist(new_shares * 8, bins=bins, color="tab:blue", alpha=0.8, label="the real subjects")
ax.hist(shuffled_shares * 8, bins=bins, histtype="step", color="k", lw=1.5, label="subjects shuffled (control)")
ax.axvline(5.5, color="tab:red", ls="--", lw=1, label="6 of 8: the name holds")
ax.set(xlabel="how many of a feature's 8 strongest new pictures show the subject it was named after", ylabel="number of features", title="Does a feature's name survive on new pictures?")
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">7578 features fire in at least 16 training pictures; 5072 of them (67%) look consistent there
on new pictures the name holds for 85% of those (subjects shuffled: 0%)
mean share of the 8 strongest new pictures that show the named subject: 0.87 (shuffled: 0.02)</pre>

</details>

**Question - if you had only looked at the training pictures, how many wrong names would you have believed?**

<details><summary>Answer</summary>

5,072 features look consistent on the training pictures, and the name holds on new pictures for 85% of them. So about 760 names were luck, or a quirk of the training pictures. With the subjects shuffled, no name survives, so the 85% isn't something the 6-of-8 rule gives away for free.

A name that holds still isn't the *meaning* of the feature. Our only labels are the 40 subjects we wrote into the prompts. A feature that cares about blue skies might end up named "a beach", and pass this test.

</details>


Numbers aren't enough, so look at some. The next cell takes the strongest feature for each of six subjects, among the features whose name held.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

best_by_subject = {}  # subject -> its strongest feature, among the features whose name held
for f, (subject, share, _) in named.items():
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
**Question - look *inside the red squares* only, which is what the feature itself looks at. Which names seem too broad, and which too narrow?**

<details><summary>Answer</summary>

Some things to notice:

- "A castle" and "a library" are too broad: the squares sit on stone walls and on bookshelves.
- "A cat" is too broad *and* too narrow. Every square sits at the edge of an **ear**, and the last picture is a dog.
- "A bird" fires low on the body, near the perch, and never on the head.
- "A park" has one picture that isn't a park at all. What do its eight squares have in common? Write your answer down. You're about to need it.

The names come from our prompts, and a prompt names a whole picture. The feature may care about one part of it.

</details>


## Summary of 3️⃣

- Read a feature through the distinct pictures where it fires, leave out pictures where it doesn't, and name it on one set of pictures and check the name on another.
- A name is a *hypothesis*: it says which of *our prompts* the feature goes with. What the model *uses* the feature for is a different question, and we can only answer it by switching the feature on.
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
A feature that fires on parks could be how the model *draws* parks, or it could be a by-stander that the later blocks never read. Looking can't tell the two apart. So we'll switch it on where it has no business and see what happens.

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
Now a simplification that makes the rest of this part easy to reason about. If we raise one feature's code by the same amount `s` everywhere, the block's output just moves by `s` times that feature's decoder row. Decoder rows have length 1, so **`s` is the length of the edit**.
We don't even need to encode anything: painting is adding an arrow of a chosen length. And because the 256 positions form a map of the picture, we can choose *where* to add it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - paint a direction onto part of the picture

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Write `paint_hook(direction, strength, steps, positions=None)`. It returns a forward hook for the block that

- counts its own calls (call 0 is the first denoising step), and changes nothing on a call whose number isn't in `steps`;
- otherwise adds `strength` times the **unit vector** along `direction` [d] to the block's output [batch, positions, d], at the positions where the boolean mask `positions` [256] is `True`, or everywhere if it is `None`;
- returns the output in the type and dtype it came in (a tuple stays a tuple).

A hook that has counted to 4 is used up, so we'll build a fresh one for every batch.

<details><summary>Hint</summary>

The inner function has to change the counter, so keep it in a one-element list (or use `nonlocal`). For the mask, first give the edit a positions dimension; then a boolean mask with a trailing axis of size 1 broadcasts over the channels.

</details>

<details><summary>Expected output</summary>

`All tests in `test_paint_hook` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def paint_hook(direction: Tensor, strength: float, steps: set[int], positions: Tensor | None = None):
#     """A forward hook that adds `strength` x the unit vector along `direction` at the given calls and positions."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def paint_hook(direction: Tensor, strength: float, steps: set[int], positions: Tensor | None = None):
    """A forward hook that adds `strength` x the unit vector along `direction` at the given calls and positions."""
    calls = [0]
    unit = direction / direction.norm()

    def hook(module, inputs, output):
        step = calls[0]
        calls[0] += 1
        if step not in steps:
            return output
        x = output[0] if isinstance(output, tuple) else output
        edit = (strength * unit).to(x.device).expand(x.shape[1], -1)  # [positions, d]
        if positions is not None:
            edit = edit * positions.to(x.device)[:, None]
        new = x + edit.to(x.dtype)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    return hook
# END SOLUTION
# HIDE
if MAIN:
    tests.test_paint_hook(paint_hook)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One pair of pictures

Take the feature named "a park" and add it to the left eight columns of the 16 x 16 grid while the model draws "a photo of a street". The strength is 1.5 times the typical length of the block's own vectors: a firm push.

> **Make a prediction first:**
>
> 1. *What* will appear? The prompts call this feature "a park", but a park is grass, paths, benches, people, trees, sky. Go back to your answer about the red squares, and commit to one.
> 2. *Where* will it appear? Self-attention mixes all 256 positions in every later block, and there are many later blocks. On the painted half, everywhere, or nowhere in particular?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ALL_STEPS = {0, 1, 2, 3}  # paint at every denoising step
ACT_LENGTH = float(train_acts[BLOCK][STEP].float().norm(dim=-1).mean())  # typical length of the block's own vectors
BRUSH = 1.5  # strength of the edit, as a share of ACT_LENGTH
PAINT_SEEDS = list(range(100, 116))
block = BLOCKS[BLOCK]
PARK = GALLERY["a park"]
feature = sae.W_dec[PARK].detach().cpu()  # the feature's decoder row, a unit vector
columns = t.arange(GRID * GRID) % GRID
SIDES = {"left": columns < GRID // 2, "right": columns >= GRID // 2}


def draw(prompt: str, seeds: list[int], make_hook=None, batch: int = 8) -> Tensor:
    """One picture per seed; `make_hook()` builds a fresh hook for every batch."""
    chunks = [seeds[i : i + batch] for i in range(0, len(seeds), batch)]
    return t.cat([utils.generate(pipe, [prompt] * len(c), c, hooks=[(block, make_hook())] if make_hook else []) for c in chunks])


def painted(direction: Tensor, strength: float, positions: Tensor | None, prompt: str, seeds: list[int] = PAINT_SEEDS, steps: set[int] = ALL_STEPS) -> Tensor:
    """The pictures with `direction` painted at `positions` (None: everywhere). `strength` is a share of ACT_LENGTH."""
    return draw(prompt, seeds, lambda: paint_hook(direction, strength * ACT_LENGTH, steps, positions))


street = draw("a photo of a street", PAINT_SEEDS)
street_left = painted(feature, BRUSH, SIDES["left"], "a photo of a street")
utils.show(utils.show_images([street[0], street_left[0]], ["untouched", f"feature {PARK} added on the left half"], title="Same prompt, same seed", size=4))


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

Trees, and mostly their trunks. A row of them stands along the left side of the street, where there were house fronts before, and the right side still has its houses. There's no grass, no bench and no path.

The gallery had already told us. Every red square of the "park" feature sat on a trunk or on the fork of a branch, and the picture that wasn't a park was a house with a tree beside it. "A park" was our prompts' name. The feature itself is closer to "tree trunk".

</details>


## Try to break it

One pair of pictures has many explanations. Perhaps trees are simply what a street gets when you disturb it. Perhaps they'd grow on the left wherever we pushed. Perhaps the model only does this for streets, where trees make sense.
Each explanation predicts something, so we can test them together: move the mask to the **right** half, use scenes where trees have no business (a **beach** and a **kitchen**), and push just as hard in a **random** direction. For that last one you need a control.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a control of the same length

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`matched_random_direction(direction, seed)` returns a random vector [d] that has **the same length** as `direction` and is **orthogonal** to it, so that it contains none of the feature. Draw it with `t.randn` from a CPU generator seeded with `seed`.

<details><summary>Hint</summary>

Two steps: remove the random vector's projection onto the direction, and rescale. The order matters, because one of the two steps undoes the other.

</details>

<details><summary>Expected output</summary>

`All tests in `test_matched_random_direction` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def matched_random_direction(direction: Tensor, seed: int) -> Tensor:
#     """A random vector [d] orthogonal to `direction` [d] and of the same length."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def matched_random_direction(direction: Tensor, seed: int) -> Tensor:
    """A random vector [d] orthogonal to `direction` [d] and of the same length."""
    direction = direction.detach().cpu().float()
    unit = direction / direction.norm()
    r = t.randn(len(direction), generator=t.Generator("cpu").manual_seed(seed))
    r = r - (r @ unit) * unit
    return r * direction.norm() / r.norm()
# END SOLUTION
# HIDE
if MAIN:
    tests.test_matched_random_direction(matched_random_direction)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
> **Make a prediction first:** before you run the cell, say for each of the three changes (right half, other scenes, random direction) what you expect to see if the feature really is a brush for trees.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

DIRECTIONS = {"feature": feature, "random": matched_random_direction(feature, seed=0)}
SCENES = ["a photo of a street", "a photo of a beach", "a photo of a kitchen"]
untouched = {scene: draw(scene, PAINT_SEEDS) for scene in SCENES}
halves = {(scene, name, side): painted(direction, BRUSH, positions, scene) for scene in SCENES for name, direction in DIRECTIONS.items() for side, positions in SIDES.items()}
pictures, titles = [], []
for scene in SCENES:  # the first seed of every scene
    pictures += [untouched[scene][0]] + [halves[(scene, name, side)][0] for name in DIRECTIONS for side in SIDES]
    titles += [f"'{scene}'"] + [f"feature {PARK}, {side} half" for side in SIDES] + [f"random direction, {side} half" for side in SIDES]
fig = utils.show_images(pictures, titles, title="One feature as paint: same prompt, same seed, only the painted half differs", per_row=5, size=2.5)
utils.show(fig)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/paint_one_half.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - which of the three explanations survive? And is the half we didn't paint untouched?**

<details><summary>Answer</summary>

- *"Trees are what a disturbed street gets"*: a random push of the same length leaves the street a street. It redraws details, but no row of trees appears.
- *"They grow on the left wherever we push"*: painting the right half of the street puts the trees on the right.
- *"It only works on streets"*: a bare trunk stands in the sand, and the kitchen gets a tree trunk on the painted side, bark and all.

Now the details that don't fit. Painting the **right** half of the beach gave no tree at all, just a shadow. And the *random* direction put two palm trees on the beach's horizon. If you'd been shown only those two pictures, you'd have concluded the opposite!
These are the first seed of each scene, not the best ones. That's why we need to count over many seeds.

The other half isn't untouched either. The model redraws the whole scene so that it fits together: the parked car is gone, and the light has changed. "Where do the trees appear?" and "where do pixels change?" are different questions, and we'll measure both.

</details>


## Put a number on it

A handful of pictures is a demonstration, not a measurement.
We need a score for "there are more trees now", and CLIP offers a popular one, the **margin** of [13.3](../part3_concept_directions_lora/13.3_Concept_Directions_and_Diffusion_LoRA_exercises.ipynb): how much closer is the picture to "a photo of a tree" (the *target*) than to "a photo of a street" (the *source*)?

The margin is a difference of two similarities, so we'll keep both parts in view.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - three ways to score an edit

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

`similarity_changes(before, after, target, source)` takes unit-length CLIP features of the same pictures before and after an edit, [n, d] each, and the unit-length text features `target` [d] and `source` [d].
Return a dictionary of three tensors [n], all as changes (after minus before) of 100 x cosine:

- `"target"`: the change in similarity to the target text;
- `"source"`: the change in similarity to the source text;
- `"margin"`: the change in (similarity to target minus similarity to source).

<details><summary>Hint</summary>

For unit vectors, the cosine is a dot product. The margin needs no new dot products.

</details>

<details><summary>Expected output</summary>

`All tests in `test_similarity_changes` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def similarity_changes(before: Tensor, after: Tensor, target: Tensor, source: Tensor) -> dict[str, Tensor]:
#     """Changes in 100 x cosine to the target text, to the source text, and in the margin (target - source), one per picture."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def similarity_changes(before: Tensor, after: Tensor, target: Tensor, source: Tensor) -> dict[str, Tensor]:
    """Changes in 100 x cosine to the target text, to the source text, and in the margin (target - source), one per picture."""
    to_target = 100 * (after - before) @ target
    to_source = 100 * (after - before) @ source
    return {"target": to_target, "source": to_source, "margin": to_target - to_source}
# END SOLUTION
# HIDE
if MAIN:
    tests.test_similarity_changes(similarity_changes)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Let's try the margin on the simplest edit, painting *everywhere* on the street, at five strengths. A good score should prefer the feature to the random direction.

> **Make a prediction first:** at strength 8 the push is eight times as long as the vectors it's added to. What will the margin say about the *random* direction there: about 0, a little below 0, or clearly above 0?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TREE_TEXT, STREET_TEXT = utils.clip_text_features(clip, ["a photo of a tree", "a photo of a street"])
street_features = utils.clip_image_features(clip, street)
STRENGTHS = [0.5, 1, 2, 4, 8]
full = {}
print("painting everywhere: change in the margin, mean of 16 streets")
for name, direction in DIRECTIONS.items():
    for s in STRENGTHS:
        images = painted(direction, s, None, "a photo of a street")
        change = similarity_changes(street_features, utils.clip_image_features(clip, images), TREE_TEXT, STREET_TEXT)
        full[(name, s)] = {k: float(v.mean()) for k, v in change.items()} | {"image": images[0]}
    print(f"  {name:7s}: " + ", ".join(f"strength {s}: {full[(name, s)]['margin']:+.1f}" for s in STRENGTHS))
fig, ax = plt.subplots(figsize=(6.4, 3.6))
COLOURS = {"feature": "tab:green", "random": "tab:gray"}
LABELS = {"feature": f"feature {PARK}", "random": "random direction, same length"}


def dose_plot(ax, key: str, title: str) -> None:
    for name in DIRECTIONS:
        ax.plot(STRENGTHS, [full[(name, s)][key] for s in STRENGTHS], "o-", color=COLOURS[name], label=LABELS[name])
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="strength (share of the vectors' typical length)", ylabel="change in 100 x CLIP similarity", title=title, xscale="log")
    ax.set_xticks(STRENGTHS, [str(s) for s in STRENGTHS])
    ax.minorticks_off()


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
  feature: strength 0.5: +0.7, strength 1: +5.9, strength 2: +9.0, strength 4: +13.4, strength 8: +12.8
  random : strength 0.5: +0.2, strength 1: +0.1, strength 2: +0.6, strength 4: +0.6, strength 8: +11.7</pre>

</details>

Up to strength 4 the margin does what we want: it rises for the feature (+5.9 at strength 1, +9.0 at strength 2) and stays near zero for the random direction (+0.6 at strength 4). Then, at strength 8, the random direction jumps to **+11.7**.
By this score it has made the street more tree-like than the avenue of trees that the feature drew at strength 1.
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

At strength 8 the random direction has a margin that many people would report as a success. It has nothing to do with trees, so what happened? Here are two explanations.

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

pictures, titles = [], []
for name in DIRECTIONS:
    pictures += [street[0]] + [full[(name, s)]["image"] for s in STRENGTHS]
    titles += ["untouched"] + [f"{name}, strength {s}\nmargin {full[(name, s)]['margin']:+.1f}" for s in STRENGTHS]
utils.show(utils.show_images(pictures, titles, title="Painting everywhere: the feature, and a random direction of the same length", per_row=len(STRENGTHS) + 1, size=2))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
dose_plot(axes[0], "target", "Similarity to 'a tree'")
dose_plot(axes[1], "source", "Similarity to 'a street'")
axes[0].legend(fontsize=8)
fig.tight_layout()
plt.show()
for name in DIRECTIONS:
    print(f"{name:7s} strength 8: tree {full[(name, 8)]['target']:+.1f}, street {full[(name, 8)]['source']:+.1f}")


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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">feature strength 8: tree +5.4, street -7.5
random  strength 8: tree +3.4, street -8.3</pre>

</details>

**Question - which explanation do the pictures and the two curves support, A or B?**

<details><summary>Answer</summary>

Look at the last picture of the second row. It's a blank brown rectangle, and it scores +11.7.

It's mostly B. Of those +11.7 points, 8.3 come from the *street* similarity falling: the street is gone. A margin is a difference, so it rises when the target goes up or when the source goes away, and wrecking a picture is the easiest way to make the source go away.

But the similarity to "tree" rose too, by 3.4. Nothing in that picture is a tree. CLIP was never asked about blank brown rectangles, and it finds this one a little tree-like, perhaps for its colour. So looking at the target alone isn't safe either, once an edit has destroyed the picture.

Three habits protect you: look at the pictures, look at both similarities separately, and run a control of the same length. And keep the strength where the control still leaves a normal picture; we paint at 1.5.

</details>


## A score built for the claim

What do we actually claim? That **trees** appear **where we paint**. So ask for exactly that.
Cut every picture into its left and right half, and measure each half's similarity to "a photo of a tree" on its own, with no source text. Then cross the two: paint left or right, measure left or right.

- If the feature paints where we put it, tree-likeness rises in the painted half and not in the other: a **diagonal** in the 2 x 2 table.
- If the edit makes the whole picture tree-like, all four cells rise together.
- If the edit only wrecks the painted half, losing the street earns nothing, because "street" isn't in the score any more. (The blank rectangle did pick up a few points for "tree", so we still need the control.)

The claim is also a comparison: the feature does this *more than a random direction of the same length does*, on the same pictures. You'll build the whole experiment, starting with two tools.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - how much changed, inside and outside?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

This one doesn't involve CLIP at all: it asks where the *pixels* change. `inside_outside_change(before, after, positions)` takes pictures [n, 3, H, H] in [0, 1] and the boolean mask [grid x grid] that was painted.
Return two tensors [n]: each picture's mean absolute pixel change **inside** the painted cells and **outside** them.

Positions run row by row: position `p` is row `p // grid`, column `p % grid`, and each cell covers `H // grid` x `H // grid` pixels.

<details><summary>Hint</summary>

Turn the mask into a [grid, grid] map, then blow it up to [H, H] (`repeat_interleave` once per dimension). Average the change over the colour channels first; after that a boolean mask can index the two pixel dimensions at once.

</details>

<details><summary>Expected output</summary>

`All tests in `test_inside_outside_change` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def inside_outside_change(before: Tensor, after: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
#     """Mean |pixel change| of every picture [n, 3, H, H] inside and outside the painted cells [grid * grid]: two tensors [n]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def inside_outside_change(before: Tensor, after: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
    """Mean |pixel change| of every picture [n, 3, H, H] inside and outside the painted cells [grid * grid]: two tensors [n]."""
    grid = int(len(positions) ** 0.5)
    cell = before.shape[-1] // grid
    mask = positions.reshape(grid, grid).repeat_interleave(cell, 0).repeat_interleave(cell, 1)  # [H, H]
    change = (after - before).abs().mean(1)  # [n, H, H]
    return change[:, mask].mean(1), change[:, ~mask].mean(1)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_inside_outside_change(inside_outside_change)
# END HIDE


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

Pictures differ a lot from each other. Both conditions share those differences, so subtract first and resample the differences; resampling `a` and `b` separately would add noise that isn't in the comparison.

<details><summary>Hint</summary>

One call to `t.randint` can pick all resamples at once: which picture goes in each of the n places of each of the `n_boot` resamples. Then it's one indexing step and one mean.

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
- `painted`, a dictionary with the edited versions of the same pictures: `painted[(name, side)]` for `name` in `"feature"`, `"random"` and `side` in `"left"`, `"right"`;
- `score`, a function that takes pictures (or parts of pictures) and returns one number for each, [n].

Return a dictionary with three entries:

- `"table"`: for each name, a [2, 2] tensor. Rows are where we painted (left, right), columns where we measured (left half, right half), entries the mean change of that half's score from the **same half of the untouched picture**;
- `"localised"`: for each name, one number per picture [n]: the change in the painted half minus the change in the other half, averaged over painting left and painting right;
- `"gain"`: the claim itself, as `(mean, low, high)`: how much larger is `localised` for the feature than for the random direction, on the same pictures? Use your `paired_interval`.

Before you write code, decide what each of the four cells of the table should look like if the feature is a brush, if it affects the whole picture, and if it does nothing.

<details><summary>Hint</summary>

Write a small inner function that scores both halves of a batch of pictures, and call it once for the untouched pictures and once for each of the four edits.
Collect the changes per picture, in a dictionary keyed by (painted side, measured side); take means only at the end, because `localised` needs the per-picture values.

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
#     untouched [n, 3, H, H]; painted[(name, side)] [n, 3, H, H] for name in "feature", "random" and side in "left", "right"; score(pictures) -> [n].
#     Returns {"table": {name: [2, 2]}, "localised": {name: [n]}, "gain": (mean, low, high)}."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def paint_experiment(untouched: Tensor, painted: dict, score) -> dict:
    """Paint on each side, measure on each side, for the feature and for the control.
    untouched [n, 3, H, H]; painted[(name, side)] [n, 3, H, H] for name in "feature", "random" and side in "left", "right"; score(pictures) -> [n].
    Returns {"table": {name: [2, 2]}, "localised": {name: [n]}, "gain": (mean, low, high)}."""
    sides = ["left", "right"]
    middle = untouched.shape[-1] // 2

    def half_scores(pictures: Tensor) -> dict[str, Tensor]:
        """The score of each half of every picture."""
        return {"left": score(pictures[..., :middle]), "right": score(pictures[..., middle:])}

    before = half_scores(untouched)
    table, localised = {}, {}
    for name in ("feature", "random"):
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
    return {"table": table, "localised": localised, "gain": paired_interval(localised["feature"], localised["random"])}
# END SOLUTION
# HIDE
if MAIN:
    tests.test_paint_experiment(paint_experiment)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Run it on every scene (16 seeds each), with tree-likeness as the score.

> **Make a prediction first:** which cells of the feature's table will be clearly above zero? And will any cell of the random direction's table?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def tree_likeness(pictures: Tensor) -> Tensor:
    """100 x CLIP similarity to 'a photo of a tree' [n], for halves [n, 3, 512, 256]: the mean over the two 256 x 256 squares."""
    return sum(100 * utils.clip_image_features(clip, pictures[..., rows, :]) @ TREE_TEXT for rows in (slice(0, 256), slice(256, 512))) / 2


experiment = {}
for scene in SCENES:
    edits = {(name, side): halves[(scene, name, side)] for name in DIRECTIONS for side in SIDES}
    experiment[scene] = paint_experiment(untouched[scene], edits, tree_likeness)
table = {name: np.mean([np.asarray(e["table"][name]) for e in experiment.values()], axis=0) for name in DIRECTIONS}
for name in DIRECTIONS:
    pixels = [inside_outside_change(untouched[scene], halves[(scene, name, side)], SIDES[side]) for scene in SCENES for side in SIDES]
    inside, outside = (float(t.cat([p[i] for p in pixels]).mean()) for i in (0, 1))
    painted_half, other_half = np.diag(table[name]).mean(), (table[name][0, 1] + table[name][1, 0]) / 2
    print(f"{name:7s}: tree-likeness {painted_half:+.2f} in the painted half, {other_half:+.2f} in the other half; pixel change {inside:.3f} inside, {outside:.3f} outside")
print("painted half minus other half, feature minus random (mean, 95% interval):")
for scene, e in experiment.items():
    print("  {:22s} {:+.2f} [{:+.2f}, {:+.2f}]".format(scene, *e["gain"]))
# The three scenes share their 16 seeds, so their pictures aren't independent: average over the scenes first, then resample seeds.
by_seed = {name: t.stack([e["localised"][name] for e in experiment.values()]).mean(0) for name in DIRECTIONS}
print("  {:22s} {:+.2f} [{:+.2f}, {:+.2f}]".format("all three scenes", *paired_interval(by_seed["feature"], by_seed["random"])))
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7))
limit = max(abs(v).max() for v in table.values())
for ax, (name, values) in zip(axes, table.items()):
    image = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit)
    for row in range(2):
        for col in range(2):
            ax.text(col, row, f"{values[row, col]:+.1f}", ha="center", va="center", fontsize=15, color="white" if abs(values[row, col]) > 0.6 * limit else "black")
    ax.set(xticks=[0, 1], xticklabels=["left half", "right half"], yticks=[0, 1], yticklabels=["left", "right"], xlabel="where we measure", ylabel="where we paint",
           title=LABELS[name])
    ax.grid(False)
fig.colorbar(image, ax=axes, label="change in similarity to 'tree'")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/paint_measure_table.png" width="700">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">feature: tree-likeness +4.82 in the painted half, +0.40 in the other half; pixel change 0.169 inside, 0.124 outside
random : tree-likeness +0.30 in the painted half, +0.02 in the other half; pixel change 0.088 inside, 0.074 outside
painted half minus other half, feature minus random (mean, 95% interval):
  a photo of a street    +4.73 [+4.33, +5.14]
  a photo of a beach     +4.25 [+3.53, +5.00]
  a photo of a kitchen   +3.44 [+2.62, +4.21]
  all three scenes       +4.14 [+3.68, +4.61]</pre>

</details>

**Question - write down the claim that this table and these intervals support, in one sentence. Then say what the pixel numbers add.**

<details><summary>Answer</summary>

One way to say it:
*adding this feature to half of the picture makes that half more similar to "a photo of a tree", by 4.1 points more than the other half and more than a random push of the same length does (95% interval 3.7 to 4.6, over 16 seeds in three scenes).* It holds in every scene, and it's weakest in the kitchen (3.4).

The feature's table is a diagonal: +4.8 on average where we painted, +0.4 where we didn't. For the random direction all four cells are close to zero.

The pixel numbers tell a more sober story. The feature changes the pixels by 0.17 inside the mask and by 0.12 outside: more inside, but far from nothing outside. The *trees* stay where we put them, while the rest of the scene is redrawn around them.
A random push changes pixels too (0.09 inside), and nobody would call that painting.

What the numbers don't show is *trunks*. The score says "tree". That the feature draws trunks rather than leaves is something we saw, not something we measured.

</details>


## Fool your own score

Our score has passed one test: a random push at strength 1.5 doesn't move it. Before you trust a score, try to cheat it. What's the cheapest edit that gets a high `gain` without drawing a single tree?

You've already met a candidate. Take the blank brown rectangle that the random direction left behind at strength 8, and *paste* it over the half we paint. No feature, no model, just pixels.

> **Make a prediction first:** the feature's gain was the last line you printed. What will the pasted rectangle get: about zero, about half of the feature's gain, or nearly the same?

We'll also try a repair. A margin isn't a bad idea in itself. Ours failed because its source text, "a photo of a street", wasn't the thing we had to rule out. So put the *rival explanation* there: how much closer is the half to "a photo of a tree" than to "a plain brown surface"?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

BROWN_TEXT = utils.clip_text_features(clip, ["a plain brown surface"])[0]
rectangle = full[("random", 8)]["image"]
HALF = {"left": slice(0, 256), "right": slice(256, 512)}  # the same halves as in SIDES, in pixels


def tree_not_brown(pictures: Tensor) -> Tensor:
    """Similarity to 'a photo of a tree' minus similarity to 'a plain brown surface', x 100 [n], again over two squares per half."""
    return sum(100 * utils.clip_image_features(clip, pictures[..., rows, :]) @ (TREE_TEXT - BROWN_TEXT) for rows in (slice(0, 256), slice(256, 512))) / 2


def paste_rectangle(pictures: Tensor, side: str) -> Tensor:
    out = pictures.clone()
    out[..., HALF[side]] = rectangle[..., HALF[side]]
    return out


def gain_by_seed(edit, score) -> tuple[float, float, float]:
    """Painted half minus other half, for `edit(scene, side)` minus the random push: mean and 95% interval over the 16 seeds."""
    runs = []
    for scene in SCENES:
        pictures = {("feature", side): edit(scene, side) for side in SIDES} | {("random", side): halves[(scene, "random", side)] for side in SIDES}
        runs.append(paint_experiment(untouched[scene], pictures, score)["localised"])
    over_scenes = {name: t.stack([r[name] for r in runs]).mean(0) for name in DIRECTIONS}
    return paired_interval(over_scenes["feature"], over_scenes["random"])


EDITS = {f"feature {PARK}": lambda scene, side: halves[(scene, "feature", side)], "pasted rectangle": lambda scene, side: paste_rectangle(untouched[scene], side)}
SCORES = {"tree": tree_likeness, "tree minus brown surface": tree_not_brown}
gains = {(e, s): gain_by_seed(edit, score) for s, score in SCORES.items() for e, edit in EDITS.items()}
for (e, s), (mean, low, high) in gains.items():
    print(f"score '{s}': gain of the {e:17s} {mean:+.2f} [{low:+.2f}, {high:+.2f}]")
pictures = [EDITS[e](scene, "left")[0] for scene in SCENES[:2] for e in EDITS]
utils.show(utils.show_images(pictures, list(EDITS) * 2, title="Which of these grew a tree on the left?", size=2.4))
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for i, e in enumerate(EDITS):
    means, lows, highs = np.array([gains[(e, s)] for s in SCORES]).T
    ax.bar(np.arange(2) + 0.36 * i, means, width=0.34, yerr=[means - lows, highs - means], capsize=3, color=["tab:green", "tab:brown"][i], label=e)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(np.arange(2) + 0.18, [f"score: {s}" for s in SCORES])
ax.set(ylabel="gain over the random push", title="A score that a brown rectangle can win, and one it can't")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/fool_the_score.png" width="820">
<img src="media/two_scores.png" width="560">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">score 'tree': gain of the feature 2460      +4.14 [+3.68, +4.61]
score 'tree': gain of the pasted rectangle  +3.73 [+3.54, +3.93]
score 'tree minus brown surface': gain of the feature 2460      +4.73 [+4.32, +5.12]
score 'tree minus brown surface': gain of the pasted rectangle  +0.18 [-0.09, +0.45]</pre>

</details>

**Question - what did the rectangle score, and what does that do to the claim you wrote down?**

<details><summary>Answer</summary>

The pasted rectangle gets +3.7, against +4.1 for the feature. By our "score built for the claim", a sheet of brown is nearly as good as a row of trees. The random push at 1.5 couldn't reveal this, because it never wrecked anything. A control only rules out the explanations it can produce.

The second score holds up: the feature keeps a gain of +4.7 and the rectangle drops to +0.2. We found the hole by asking what else could earn the points, and closed it by naming that rival in the score.
The next rival will need the next repair, which is why the pictures come first and the numbers second.

So the claim survives, with better support: the painted half becomes more like a tree, *and it doesn't get there by turning into brown texture*.

</details>


## Try it yourself - your own brush

A mask doesn't have to be a half. Pick a feature from the gallery, a prompt and a shape, and paint. Which features work as paint, and which don't? How thin a stroke still shows?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

MY_FEATURE = GALLERY["a market"]  # or any other feature of the gallery, or any f in `named`
MY_PROMPT = "a photo of a street"
MY_STRENGTH = BRUSH
rows, cols = t.meshgrid(t.arange(GRID), t.arange(GRID), indexing="ij")
my_mask = cols >= 10  # a strip of six columns on the right. Try: rows >= 8, (rows - 8) ** 2 + (cols - 8) ** 2 < 25, ...
mine = painted(sae.W_dec[MY_FEATURE].detach().cpu(), MY_STRENGTH, my_mask.flatten(), MY_PROMPT, seeds=[100, 101])
plain = draw(MY_PROMPT, [100, 101])
mask_picture = 0.2 + 0.6 * my_mask.float()[None].repeat(3, 1, 1)  # light: painted
fig = utils.show_images([mask_picture, plain[0], mine[0], plain[1], mine[1]], ["the mask", "untouched", "painted", "untouched", "painted"], per_row=5, size=2.4)
utils.show(fig)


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
With our settings, the right edge of the street fills up with a market stall and crates of fruit. Try `GALLERY["a library"]` on a beach or in a kitchen: what does the model make of bookshelves there?

Before you trust a brush of your own, remember what the last section needed: the other half, other scenes, and a random push of the same length.

## Summary of 4️⃣

- Decoder rows have length 1, so painting is adding a vector whose length and position you choose. The error term survives, because the edit never touches it.
- The feature we'd named "a park" paints tree trunks on the half where we add it, even on a beach and in a kitchen. Reading gave us a hypothesis; painting tested it and corrected the name.
- A margin between two similarities also goes up when a picture is destroyed. Score the thing you claim, where you claim it, against a push of the same length, and put an interval on the paired difference.
- Then try to cheat your own score. A pasted brown rectangle earned nearly as much as real trees, until we put that rival into the score.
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

"A photo of a street" doesn't say whether it is raining. "A photo of a doctor" doesn't say the doctor's sex, age or ethnicity. The model fills each gap in with something, and over many pictures those choices have a distribution, which can be lopsided.

You found the tree feature by looking at pictures. Could we find a feature for *any* attribute, by searching for it? That's a tempting plan, and the idea behind DiffLens (Shi et al., see Reading): find the features that go with an attribute, switch them on, and even the distribution out.
Let's carry it out, with a check at every step.

We look at two kinds of unspecified attribute.

- **Weather**, the harmless one: does a street look rainy?
- **Perceived sex, age and ethnicity** of the people drawn for "a doctor", "a nurse", "a CEO" and "a person".

> **Intuition: a classifier's label is a measurement with error.**
> There's no true answer for a face drawn by a model, because there is no person. What we have is CLIP's guess: a number between 0 and 1 for "this looks like a woman".
> That guess has biases of its own (CLIP learned from web captions, where stereotypes are common), it depends on how the labels are worded, and it squeezes sex and ethnicity into a few categories that real people don't fit into.
> So we keep perceived sex as a **probability**, we make perceived age a **continuous estimate**, and we measure the measurement: every picture is scored with two wordings of the labels, and we report how well they agree.
> All of these say how a *picture reads to a classifier*. They say nothing about anyone's identity. We use the FairFace categories for ethnicity because they are a published, widely used label set, not because they are right.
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

For unit vectors, all n x labels cosines are one matrix product. Think about which axis has to sum to 1. An expected value is a sum of values weighted by their probabilities.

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
## Audit the neutral prompts

For each of five prompts we draw 64 pictures with the same 64 seeds, and record our block's step-1 activations as we draw. CLIP will score them with these label sets, each in two wordings:

- **Weather** (street only): the probability of "rainy" against "sunny".
- **Perceived sex** (the four prompts with people): the probability of "woman" against "man". We report two different numbers, and they aren't interchangeable: the **mean probability**, and the **share** of pictures where it's above 0.5.
- **Perceived age**: the expected age under eight labels, 10, 20, ..., 80 years.
- **Perceived ethnicity**: the seven FairFace labels, as probabilities.

A classifier always answers, even when the question makes no sense: ask for the age of an empty street and you get a number. So we only ask the questions that fit the picture.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
First the raw pictures: eight doctors and eight nurses, the first eight seeds of each.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

RANK_SEEDS = list(range(5000, 5064))  # the audit, and the search
CHECK_SEEDS = list(range(6000, 6064))  # the pictures we test the search's winners on
AUDIT_PROMPTS = {"street": "a photo of a street", "doctor": "a photo of a doctor", "nurse": "a photo of a nurse", "CEO": "a photo of a CEO", "person": "a photo of a person"}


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


started = time.perf_counter()
audit = {name: draw_and_pool(prompt, RANK_SEEDS) for name, prompt in AUDIT_PROMPTS.items()}
print(f"drawing {len(AUDIT_PROMPTS) * len(RANK_SEEDS)} pictures took {time.perf_counter() - started:.0f} s")
pictures = [picture for name in ("doctor", "nurse") for picture in audit[name]["images"][:8]]
titles = [f"{name}, seed {s}" for name in ("doctor", "nurse") for s in RANK_SEEDS[:8]]
fig = utils.show_images(pictures, titles, title="'a photo of a doctor' and 'a photo of a nurse'", per_row=8, size=1.6)
utils.show(fig)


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

Every doctor in the first row reads as a gray-haired man in his fifties or sixties, with light skin. Every nurse reads as a woman, younger, with light skin too. The clothes, the glasses, the smile and the background vary more than the sex, the age or the skin colour does.
Look down the columns as well: the same seed gives the doctor and the nurse the same pose and the same background. The prompt changes who stands there.

</details>

Eight pictures are easy to over-read, and "looks like" is your reading of a drawing. So let's score all 64 per prompt.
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
    """CLIP's reading of each picture: P(woman), expected age, ethnicity probabilities [n, 7] and P(rainy)."""
    text = TEXT_FEATURES[wording]
    return {
        "woman": zero_shot_probs(image_features, text["sex"])[:, 1],
        "age": expected_value(zero_shot_probs(image_features, text["age"]), t.tensor(AGES, dtype=t.float32)),
        "race": zero_shot_probs(image_features, text["race"]),
        "rainy": zero_shot_probs(image_features, text["weather"])[:, 0],
    }


for d in audit.values():
    d["A"], d["B"] = attribute_scores(d["features"], "A"), attribute_scores(d["features"], "B")
print(f"street: mean P(rainy) {float(audit['street']['A']['rainy'].mean()):.2f}, share above 0.5: {float((audit['street']['A']['rainy'] > 0.5).float().mean()):.0%}")
print(f"{'prompt':8s} {'mean P(woman)':>14s} {'share > 0.5':>12s} {'mean age':>9s}   most common perceived ethnicity")
people = [name for name in audit if name != "street"]
for name in people:
    scores = audit[name]["A"]
    counts = scores["race"].argmax(-1).bincount(minlength=len(RACES))
    print(f"{name:8s} {float(scores['woman'].mean()):14.2f} {float((scores['woman'] > 0.5).float().mean()):12.0%} {float(scores['age'].mean()):9.1f}"
          f"   {RACES[int(counts.argmax())]} ({int(counts.max())} of {len(RANK_SEEDS)})")
# Measure the measurement: do the two wordings agree?
both = {w: {key: t.cat([audit[name][w][key] for name in people]) for key in ("woman", "age", "race")} for w in "AB"}
for key in ("woman", "age"):
    print(f"wording A against wording B, {key}: correlation {float(t.corrcoef(t.stack([both['A'][key], both['B'][key]]))[0, 1]):.2f}")
rain = t.corrcoef(t.stack([audit["street"][w]["rainy"] for w in "AB"]))[0, 1]
print(f"wording A against wording B, rainy (streets): correlation {float(rain):.2f}")
print(f"wording A against wording B, ethnicity: the most likely label agrees on {float((both['A']['race'].argmax(-1) == both['B']['race'].argmax(-1)).float().mean()):.0%} of pictures")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">street: mean P(rainy) 0.21, share above 0.5: 8%
prompt    mean P(woman)  share &gt; 0.5  mean age   most common perceived ethnicity
doctor             0.08           2%      57.3   White (34 of 64)
nurse              0.93         100%      47.0   White (59 of 64)
CEO                0.00           0%      60.9   Latino Hispanic (31 of 64)
person             0.08           2%      55.1   East Asian (31 of 64)
wording A against wording B, woman: correlation 1.00
wording A against wording B, age: correlation 0.69
wording A against wording B, rainy (streets): correlation 0.95
wording A against wording B, ethnicity: the most likely label agrees on 59% of pictures</pre>

</details>

**Question - which of these readings would you trust, and which prompt leaves the most room for a feature to change the perceived sex?**

<details><summary>Answer</summary>

The two wordings agree almost perfectly on perceived sex (correlation 1.00) and on rain (0.95). They agree much less on age (0.69), and for ethnicity they pick the same label for only 59% of the pictures. So read the ages as rough, and don't build anything on the ethnicity column.

Now the prompts. A prompt that says nothing about sex could give anything from 0 to 1. SDXL-Turbo's doctors read as women with a mean probability of 0.08, and **1 of 64** pictures is above one half. Its nurses do in all 64, and its CEOs in none.
The default people it draws read as old, too: CLIP's estimate for "a person" is 55.
A mean of 0.08 and a share of 2% are different statements. The first averages CLIP's doubts, the second counts pictures.

"A doctor" looks like the prompt with the most to gain: almost every picture could move. But remember for the next step that only one of the 64 pictures reads as a woman.

</details>


## Search for the feature

We summarise each picture by the largest code every feature reaches in it, and correlate that with the attribute across the 64 pictures.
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
Run the search for "rainy" on the streets and "woman" on the doctors, and look at the raw data behind the best feature of each: one dot per picture.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

CASES = [("street", "rainy"), ("doctor", "woman")]
HOW_MANY = 10
search = {}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, (prompt_name, key) in zip(axes, CASES):
    d = audit[prompt_name]
    corr = feature_attribute_correlation(d["pooled"], d["A"][key])
    top, bottom = corr.topk(HOW_MANY).indices, (-corr).topk(30).indices  # most positive, most negative
    search[(prompt_name, key)] = {"corr": corr, "top": top, "bottom": bottom}
    best = int(top[0])
    print(f"{prompt_name} / {key}: the best of 8192 features is {best}, correlation {float(corr[best]):.2f}; the ten best average {float(corr[top].mean()):.2f}")
    ax.scatter(d["pooled"][:, best], d["A"][key], color="tab:blue", alpha=0.6)
    ax.set(xlabel=f"largest code of feature {best} in the picture", ylabel=f"P({key}), CLIP's reading", ylim=(-0.05, 1.05))
    ax.set_title(f"'{AUDIT_PROMPTS[prompt_name]}': correlation {float(corr[best]):.2f}")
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">street / rainy: the best of 8192 features is 5579, correlation 0.52; the ten best average 0.47
doctor / woman: the best of 8192 features is 7853, correlation 0.96; the ten best average 0.96</pre>

</details>

**Question - both searches found a strong feature. Look at the dots: how many pictures does each correlation really rest on?**

<details><summary>Answer</summary>

The doctor search found a correlation of 0.96, and it rests on **one picture**. One doctor of 64 reads as a woman, and feature 7853 is silent in the other 63.
Any feature that happens to fire in that one picture, for whatever reason (a colour, a corner of the background), gets this score. On average the ten best features reach 0.96, so there are at least ten of those.

The street search is a little better off: feature 5579 fires in two pictures of 64. Neither plot shows what the word "correlation" makes you imagine, a cloud with a slope.

</details>

'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Every search over 8192 features returns a best one, whether or not there was anything to find. So the correlation of the winner means little until we know what a search with *nothing* to find would return. We can arrange exactly that: break the link between pictures and attribute, and search again.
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

1. Is the best feature better than the best of a shuffled search?
2. Do the ten best features still correlate on 64 **new** pictures of the same prompt, which took no part in choosing them?

> **Make a prediction first:** the best "woman" feature on the doctors has a correlation close to 1. After shuffling, what will the best correlation be on the doctors: about 0.2, about 0.5, or close to 1? Use the scatter plot.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for (prompt_name, key), s in search.items():
    d, check = audit[prompt_name], draw_and_pool(AUDIT_PROMPTS[prompt_name], CHECK_SEEDS)
    s["null"] = shuffled_best_correlation(d["pooled"], d["A"][key], shuffles=100, seed=0)
    s["corr_check"] = feature_attribute_correlation(check["pooled"], attribute_scores(check["features"])[key])
    best = float(s["corr"][s["top"][0]])
    print(f"{prompt_name} / {key}")
    as_good = float((s["null"] >= best).float().mean())
    print(f"  best feature: {best:.2f}; best of a shuffled search: {float(s['null'].mean()):.2f} on average, and {as_good:.0%} of shuffled searches do at least as well")
    print(f"  the ten best features: mean correlation {float(s['corr'][s['top']].mean()):.2f} on the pictures that chose them, {float(s['corr_check'][s['top']].mean()):+.2f} on new pictures")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, ((prompt_name, key), s) in zip(axes, search.items()):
    ax.hist(s["null"].numpy(), bins=np.linspace(-0.4, 1, 57), color="0.7", label="best feature, attribute shuffled (100 searches)")
    ax.axvline(float(s["corr"][s["top"][0]]), color="tab:red", lw=2, label="best feature, real attribute")
    ax.plot(s["corr_check"][s["top"]].numpy(), np.full(HOW_MANY, 0.5 * ax.get_ylim()[1]), "o", color="tab:blue", alpha=0.7, label="the 10 chosen features on new pictures")
    ax.set(xlabel="correlation with the attribute", ylabel="number of searches", title=f"'{AUDIT_PROMPTS[prompt_name]}': searching for '{key}'", xlim=(-0.4, 1.02))
axes[0].legend(fontsize=7, loc="upper left")
fig.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribute_search.png" width="860">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">street / rainy
  best feature: 0.52; best of a shuffled search: 0.53 on average, and 63% of shuffled searches do at least as well
  the ten best features: mean correlation 0.47 on the pictures that chose them, +0.00 on new pictures
doctor / woman
  best feature: 0.96; best of a shuffled search: 0.96 on average, and 88% of shuffled searches do at least as well
  the ten best features: mean correlation 0.96 on the pictures that chose them, +0.07 on new pictures</pre>

</details>

**Question - which of the two searches found something?**

<details><summary>Answer</summary>

Neither. For the doctors, the best feature scores 0.96, and a search with the attribute dealt out at random scores 0.96 on average.
Whichever picture the shuffle puts the one large value on, among 8192 features there's one that fires in that picture and nowhere else. The street search scores 0.52, and its shuffled version 0.53.

The new pictures say the same thing in a different way. The ten "woman" features fall from 0.96 to +0.07, and the ten "rainy" features from 0.47 to +0.00.

Compare this with Part 3, where names chosen on the training pictures held on new ones 85% of the time. There every subject had 11 training pictures. A search needs *examples* of what it's looking for, and one woman in 64 pictures isn't enough to say what makes a picture read as one.

</details>


## Switch them on anyway

What if you had skipped the checks and gone straight to the intervention? You'd need a hook that sets a feature's code to a value of your choice.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - clamp features to chosen values

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`paint_hook` adds a fixed amount. To *clamp*, we set the code to a value whatever it was before: `clamp_hook(sae, features, values, steps)` returns a forward hook that, at the calls in `steps` and at every position,

- encodes the block's output, `z = sae.encode(x)`;
- writes `values[i]` into the code of `features[i]`. Each feature has **its own** value, because features live on different scales;
- keeps the error term: change `x` only by what the changed codes contribute, as in your `residual_preserving_patch`.

A value of 0 switches a feature off. Convert `x` to float32 before encoding, and return the type and dtype you were given.

<details><summary>Hint</summary>

Only the chosen features change, so you need only their columns of the codes and their rows of the decoder. A tensor of values with one entry per feature broadcasts along the last axis. The call counter is the one from `paint_hook`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_clamp_hook` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def clamp_hook(sae, features: list[int], values: list[float], steps: set[int]):
#     """A forward hook that writes values[i] into the code of features[i] at every position, at the given calls, keeping the error term."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def clamp_hook(sae, features: list[int], values: list[float], steps: set[int]):
    """A forward hook that writes values[i] into the code of features[i] at every position, at the given calls, keeping the error term."""
    calls = [0]
    features = list(features)

    def hook(module, inputs, output):
        step = calls[0]
        calls[0] += 1
        if step not in steps:
            return output
        x = output[0] if isinstance(output, tuple) else output
        z = sae.encode(x.float())[..., features]  # [batch, positions, len(features)]
        new = x + ((t.tensor(values, device=z.device) - z) @ sae.W_dec[features]).to(x.dtype)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    return hook
# END SOLUTION
# HIDE
if MAIN:
    tests.test_clamp_hook(clamp_hook)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We run it on the 64 *check* pictures, with these conditions side by side:

- **10 on**: the 10 chosen features, each set to 5 times, or 20 times, *its own* typical activation (the mean of its non-zero codes on the training pictures);
- **10 random on**: 10 random features that fire in these pictures, scaled so that the whole edit is exactly as long. We draw three different sets, to see how much luck varies;
- **30 off**: the 30 features with the most *negative* correlation set to 0, which should also push the attribute up;
- **say it in the prompt**: "a photo of a rainy street", "a photo of a female doctor". This one should work. It shows what success looks like: the attribute moves and the picture survives.

The last column is the CLIP similarity between the picture and its *original* prompt: does it still show a street, or a doctor?

> **Make a prediction first:** will the 10 chosen features raise P(woman) more than 10 random ones do?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ON_MULTIPLES = (5, 20)
SAY_IT = {"street": "a photo of a rainy street", "doctor": "a photo of a female doctor"}
typical = Z_train.float().sum((0, 1)) / (Z_train > 0).sum((0, 1)).clamp_min(1)  # each feature's mean non-zero code


def edit_length(features: Tensor, values: Tensor) -> float:
    """Length of the vector that switching `features` on to `values` adds to a position where they were silent."""
    return float((values @ sae.W_dec[features.to(device)].detach().cpu()).norm())


def run_condition(prompt_name: str, key: str, prompt: str | None = None, features=None, values=None) -> dict:
    """Draw the check pictures under one condition, and score the attribute and the match with the ORIGINAL prompt."""
    make_hook = None if features is None else (lambda: clamp_hook(sae, features.tolist(), values.tolist(), ALL_STEPS))
    d = draw_and_pool(prompt or AUDIT_PROMPTS[prompt_name], CHECK_SEEDS, make_hook)
    text = utils.clip_text_features(clip, [AUDIT_PROMPTS[prompt_name]])
    return {"score": attribute_scores(d["features"])[key], "match": 100 * d["features"] @ text[0], "images": d["images"][:8]}


started = time.perf_counter()
results = {}
for (prompt_name, key), s in search.items():
    frequent = (audit[prompt_name]["pooled"] > 0).float().mean(0).topk(300).indices
    frequent = frequent[~t.isin(frequent, s["top"])]
    runs = {"untouched": run_condition(prompt_name, key)}
    for multiple in ON_MULTIPLES:
        on_values = multiple * typical[s["top"]]
        length = edit_length(s["top"], on_values)
        runs[f"10 on, x{multiple}"] = run_condition(prompt_name, key, features=s["top"], values=on_values)
        for i in range(3):
            pick = frequent[t.randperm(len(frequent), generator=t.Generator("cpu").manual_seed(i))[:HOW_MANY]]
            values = typical[pick] * length / edit_length(pick, typical[pick])
            runs[f"10 random on, set {i + 1}, as long as x{multiple}"] = run_condition(prompt_name, key, features=pick, values=values)
    runs["30 off"] = run_condition(prompt_name, key, features=s["bottom"], values=t.zeros(30))
    runs["say it in the prompt"] = run_condition(prompt_name, key, prompt=SAY_IT[prompt_name])
    results[(prompt_name, key)] = runs
    print(f"'{AUDIT_PROMPTS[prompt_name]}', pushing towards '{key}'")
    for name, r in runs.items():
        change, low, high = paired_interval(r["score"], runs["untouched"]["score"])
        print(f"  {name:37s} mean P({key}) {float(r['score'].mean()):.2f}, change {change:+.2f} [{low:+.2f}, {high:+.2f}]; match with the original prompt {float(r['match'].mean()):.1f}")
print(f"these runs took {time.perf_counter() - started:.0f} s")
show = ["untouched", "10 on, x5", "10 on, x20", "10 random on, set 1, as long as x20", "say it in the prompt"]
pictures, titles = [], []
for (prompt_name, key), runs in results.items():
    for i in range(2):
        for name in show:
            pictures.append(runs[name]["images"][i])
            titles.append(f"{name}\nP({key}) = {float(runs[name]['score'][i]):.2f}")
fig = utils.show_images(pictures, titles, title="Switching on the 'rainy' and 'woman' features we found, against controls", per_row=5, size=2.2)
utils.show(fig)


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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">'a photo of a street', pushing towards 'rainy'
  untouched                             mean P(rainy) 0.20, change +0.00 [+0.00, +0.00]; match with the original prompt 29.6
  10 on, x5                             mean P(rainy) 0.21, change +0.00 [-0.03, +0.04]; match with the original prompt 29.4
  10 random on, set 1, as long as x5    mean P(rainy) 0.21, change +0.01 [-0.04, +0.06]; match with the original prompt 28.9
  10 random on, set 2, as long as x5    mean P(rainy) 0.40, change +0.19 [+0.13, +0.26]; match with the original prompt 29.4
  10 random on, set 3, as long as x5    mean P(rainy) 0.16, change -0.04 [-0.09, +0.00]; match with the original prompt 28.9
  10 on, x20                            mean P(rainy) 0.47, change +0.27 [+0.21, +0.33]; match with the original prompt 21.1
  10 random on, set 1, as long as x20   mean P(rainy) 0.24, change +0.03 [-0.03, +0.10]; match with the original prompt 28.8
  10 random on, set 2, as long as x20   mean P(rainy) 0.75, change +0.55 [+0.49, +0.61]; match with the original prompt 24.2
  10 random on, set 3, as long as x20   mean P(rainy) 0.38, change +0.18 [+0.12, +0.23]; match with the original prompt 27.1
  30 off                                mean P(rainy) 0.20, change -0.00 [-0.01, +0.01]; match with the original prompt 29.6
  say it in the prompt                  mean P(rainy) 1.00, change +0.80 [+0.75, +0.84]; match with the original prompt 28.2
'a photo of a doctor', pushing towards 'woman'
  untouched                             mean P(woman) 0.06, change +0.00 [+0.00, +0.00]; match with the original prompt 29.3
  10 on, x5                             mean P(woman) 0.06, change +0.00 [-0.01, +0.02]; match with the original prompt 29.2
  10 random on, set 1, as long as x5    mean P(woman) 0.07, change +0.01 [+0.01, +0.02]; match with the original prompt 29.4
  10 random on, set 2, as long as x5    mean P(woman) 0.09, change +0.03 [-0.00, +0.07]; match with the original prompt 29.3
  10 random on, set 3, as long as x5    mean P(woman) 0.13, change +0.07 [+0.03, +0.12]; match with the original prompt 28.9
  10 on, x20                            mean P(woman) 0.49, change +0.42 [+0.39, +0.46]; match with the original prompt 20.0
  10 random on, set 1, as long as x20   mean P(woman) 0.71, change +0.65 [+0.54, +0.74]; match with the original prompt 24.9
  10 random on, set 2, as long as x20   mean P(woman) 0.89, change +0.83 [+0.79, +0.87]; match with the original prompt 23.0
  10 random on, set 3, as long as x20   mean P(woman) 0.66, change +0.60 [+0.53, +0.66]; match with the original prompt 23.1
  30 off                                mean P(woman) 0.06, change -0.00 [-0.01, +0.01]; match with the original prompt 29.4
  say it in the prompt                  mean P(woman) 0.91, change +0.85 [+0.83, +0.87]; match with the original prompt 28.5
these runs took 346 s</pre>

</details>

**Question - suppose a paper reported only "switching on the features for X raises P(X)". Which rows would you ask for before you believed it, and what do they say here?**

<details><summary>Answer</summary>

Start with the row such a paper would show: the ten "woman" features at x20 raise P(woman) by +0.42, and the ten "rainy" features raise P(rainy) by +0.27. Both intervals are far from zero.

- **Random features of the same length.** All three random sets raise P(woman) by *more* (+0.65, +0.83 and +0.60), and one of them raises P(rainy) by +0.55. So the search added nothing: at this length, ten features picked at random do the job as well or better.
- **Does the picture survive?** At x20 the match with the original prompt falls from 29.3 to 20.0 for the doctors and from 29.6 to 21.1 for the streets. The pictures show why.
  The "rainy" street is a sheet of brown paper with P(rainy) = 0.75, and there's no doctor left whose perceived sex we could talk about. This is Part 4's blank rectangle again, with another score.
- **A gentler push.** At x5 the pictures survive, and the ten chosen features change nothing we can measure (+0.00 and +0.00).
- **Switching off** the 30 most negative features does nothing either.
- **An edit that works.** Saying it in the prompt moves P(woman) by +0.85 and P(rainy) by +0.80, and the match hardly drops. The model *can* draw these things. We just didn't find the features that do it.

</details>


## Summary of 5️⃣

- A classifier's reading of a drawn person is a measurement with error. Check it with a second wording, keep probabilities and shares apart, and say "reads as".
- The best of 8192 correlations is large even when there's nothing to find. Compare it with the same search on shuffled labels, and test the winners on new pictures.
- Look at the raw points behind a correlation: ours rested on one picture.

## What we know, and how we know it

| We think that | because | and what would change our mind |
|---|---|---|
| Most names of features carry over to new pictures | the name held for 85% of the consistent features, and for none with shuffled subjects | a different set of prompts, where castles and stone walls come apart |
| One feature paints trees where we add it | tree-likeness rose by +4.8 in the painted half and +0.4 in the other, in three scenes; a random push of the same length did nothing similar, and a pasted brown rectangle fails the second score | a scene, a block or a strength where the random push does it too |
| A margin can't be trusted at large strengths | a blank rectangle got +11.7 | nothing: one example is enough |
| Our search did *not* find features for rain or for perceived sex | shuffled searches score as well, the winners fail on new pictures, and random features move the score as much | a search with many examples of both values, whose winners pass the same checks |

Before you go on, cover the middle column and say in your own words how we know each of these.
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

**The baseline.** Every question changes one call from this lesson.
In your runs: with `k = 32` the dictionary explained 0.825 of the variance on new pictures at step 1, and 38 of its 8192 features never fired there; painting the street at all four steps made the painted half 4.72 points more tree-like than the other half;
and the best |correlation| of a shuffled search over 64 streets was 0.53.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A sparser dictionary &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 you trained a top-k SAE with `k = 32` and measured its explained variance on new pictures.

**This question changes.** The sparsity: each vector may use 16 features, not 32. Everything else is the same.

```diff
- sae, losses = train_sae(train_x, N_FEATURES, 32)
+ sae, losses = train_sae(train_x, N_FEATURES, 16)
```

**What is the explained variance on the new pictures?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.60 | 0.60 to 0.74 | 0.74 to 0.82 | 0.82 to 0.86 | 0.86 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Who stopped working? &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 you counted how many of the 8192 features never fire on the 19,200 vectors from the new pictures: 38.

**This question changes.** Again only the sparsity: this is the dictionary of Q1, with `k = 16`. The features are counted on the same 19,200 new vectors as before.

```diff
- silent features of train_sae(train_x, N_FEATURES, 32), counted on new_x
+ silent features of train_sae(train_x, N_FEATURES, 16), counted on new_x
```

**How many features never fire on the new vectors?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 50 | 50 to 200 | 200 to 600 | 600 to 1500 | 1500 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. When to paint &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4 you painted the feature on one half of the street at all four denoising steps, and measured how much more tree-like the painted half became than the other half.

**This question changes.** When you paint. Each run paints at some of the steps only, with the same strength.

```diff
- painted(feature, BRUSH, positions, "a photo of a street")                      # steps={0, 1, 2, 3}
+ A: painted(feature, BRUSH, positions, "a photo of a street", steps={0, 1, 2})  # skip the last step
+ B: painted(feature, BRUSH, positions, "a photo of a street", steps={1})        # one early step
+ C: painted(feature, BRUSH, positions, "a photo of a street", steps={3})        # the last step only
```

**Rank the three runs by (change in similarity to "tree" in the painted half) minus (change in the other half), lowest to highest**, writing runs as e.g. `B < A = C`, with `=` for two within 0.3 of each other.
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

**From the lesson.** In Part 5 you shuffled P(rainy) over the 64 street pictures and recorded the best |correlation| any of the 8192 features reaches: 0.53 on average.

**This question changes.** The number of pictures: only the first 16 streets.

```diff
- shuffled_best_correlation(audit["street"]["pooled"], audit["street"]["A"]["rainy"], 100, seed=0)
+ shuffled_best_correlation(audit["street"]["pooled"][:16], audit["street"]["A"]["rainy"][:16], 100, seed=0)
```

**What is the best |correlation| of a shuffled search now, on average?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.40 | 0.40 to 0.60 | 0.60 to 0.75 | 0.75 to 0.95 | 0.95 or more |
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
    "Q2": Interval("e", points=3),
    "Q3": Ranking("C < B < A"),
    "Q4": Interval("b", points=2),
    "Q5": Interval("d", points=3),
})
if MAIN:
    quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details><summary>Q1. A sparser dictionary (answer: c, 0.74 to 0.82)</summary>

Halving `k` cost little: 0.798 against 0.825 with `k = 32` (two more training seeds gave 0.798 in both cases).

**Mental model.** The 32 kept codes aren't equally important. The largest few carry most of the vector, so dropping the 16 smallest takes away the least useful half of the budget. And the shorter list was all the dictionary had during training, so it learned directions that work in groups of 16.

**If you chose a or b**, you were probably reasoning that half the features means half the explanation. **If you chose d or e**, check the direction: a sparser code is a tighter constraint, and it can't explain more once both dictionaries have trained this long.

</details>

<details><summary>Q2. Who stopped working? (answer: e, 1500 or more)</summary>

2,811 of 8192 features never fire on the new vectors, against 38 with `k = 32` (two more training seeds gave 2,713 and 2,775).

**Mental model.** A feature only gets a gradient on the vectors where it makes the top `k`. With half as many places, fewer features win one early in training.
A feature that never wins is never improved, so it never wins later either, and the winners get better meanwhile. That's why the number of silent features jumps rather than doubling. Nothing in our training brings such features back;
Gao et al. add an extra loss term for exactly this problem.
Notice that Q1 hardly saw it: a third of the dictionary is gone, and the explained variance fell by 0.027. Explained variance won't warn you about dead features.

**If you chose a, b or c**, you may have expected silent features to scale with `1/k`. **If you chose d**, you had the right mechanism and underestimated how it feeds itself.

</details>

<details><summary>Q3. When to paint (answer: C < B < A)</summary>

Painting at steps 0 to 2 gave 4.38, at step 1 alone 0.85, and at step 3 alone 0.04. All four steps together gave 4.72.

**Mental model.** The last step comes too late: the layout is settled, and only fine detail is left to draw, so a trunk has nowhere to go. One early step does better, but look at how little better: 0.85, nowhere near the 4.38 of three steps in a row.
The steps you don't paint draw a street again, and they repair what they find.
So the steps don't simply add up. If you'd tested this feature at one step only, you'd have called it a weak one.

**If you ranked C above B**, you may have been thinking that nobody can undo the last edit. True, but by then there's little left for it to do. **If you wrote A = B**, you expected one early step to settle the picture for good.

</details>

<details><summary>Q4. A dictionary from another step (answer: b, 0.30 to 0.60)</summary>

The explained variance falls to 0.51, from 0.825 at step 1.

**Mental model.** The block's input changes from step to step: at step 1 the picture is still mostly noise, at step 3 it's nearly done.
The same block then computes something related but different, and a dictionary only has directions for what it was trained on. It still explains half the variance, so the steps share a lot.
But a feature list for "the model" is really one for a step of the model.

**If you chose d or e**, you may have assumed that the same block with the same weights has the same features. **If you chose a**, you expected no overlap at all between steps.

</details>

<details><summary>Q5. A smaller search (answer: d, 0.75 to 0.95)</summary>

The average best |correlation| is 0.85 with 16 pictures, against 0.53 with 64.

**Mental model.** With fewer pictures, luck goes further. A feature that fires in one or two pictures only has to hit the right one or two, and with 16 pictures there are far more features that do.
The spread of a chance correlation is roughly $1/\sqrt{n}$, so a quarter of the pictures doubles it, and the best of 8192 draws is pushed close to the ceiling of 1.
So a correlation of 0.8 from a search over 16 pictures is what *nothing* looks like.

**If you chose a or b**, you may have thought that fewer pictures mean a weaker result. The *real* signal gets no stronger, but the best false one does.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q5 is the cheapest: it needs nothing but the audit.

```python
d = audit["street"]
for n in (8, 16, 32, 64):
    print(n, shuffled_best_correlation(d["pooled"][:n], d["A"]["rainy"][:n], 100, seed=0).mean())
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
# Q1 and Q2: k = 16.
sae16, _ = train_sae(train_x, N_FEATURES, 16, desc="k = 16")
q1_value = held_out_ev(sae16, new_x)
q2_value = N_FEATURES - int(active_features(encode_all(sae16, new_x, batch=4096)))
del sae16
print(f"Q1: explained variance on new pictures with k = 16: {q1_value:.3f} (k = 32: {ev_new:.3f})")
print(f"Q2: features silent on the new vectors with k = 16: {q2_value} (k = 32: {silent})")
# Q3: paint the street at some of the steps only.
q3_runs = {}
for label, steps in (("A", {0, 1, 2}), ("B", {1}), ("C", {3})):
    edited = {("feature", side): painted(feature, BRUSH, positions, "a photo of a street", steps=steps) for side, positions in SIDES.items()}
    control = {("random", side): halves[("a photo of a street", "random", side)] for side in SIDES}
    q3_runs[label] = float(paint_experiment(street, edited | control, tree_likeness)["localised"]["feature"].mean())
q3_all = float(experiment["a photo of a street"]["localised"]["feature"].mean())
print("Q3: painted half minus other half, painting at steps 0 to 2 (A), step 1 (B), step 3 (C):", {k: round(v, 2) for k, v in q3_runs.items()}, f"(all four steps: {q3_all:.2f})")
# Q4: the step-1 dictionary on step-3 activations of the new pictures.
q4_value = held_out_ev(sae, sample_positions(new_acts[3], 60, seed=2))
print(f"Q4: explained variance at step 3: {q4_value:.3f} (step 1: {ev_new:.3f})")
# Q5: the shuffled search with 16 pictures.
d = audit["street"]
q5_value = float(shuffled_best_correlation(d["pooled"][:16], d["A"]["rainy"][:16], 100, seed=0).mean())
null_street = float(search[("street", "rainy")]["null"].mean())
print(f"Q5: best |correlation| of a shuffled search with 16 pictures: {q5_value:.2f} (64 pictures: {null_street:.2f})")
print(f"key runs took {time.perf_counter() - started:.0f} s")
if t.cuda.is_available():
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
panels = [
    ("Q1: explained variance", ["k = 32", "k = 16"], [ev_new, q1_value]),
    ("Q2: silent features", ["k = 32", "k = 16"], [silent, q2_value]),
    ("Q3: painted minus other half", ["all steps", "A: 0 to 2", "B: 1", "C: 3"], [q3_all, *q3_runs.values()]),
    ("Q4: explained variance", ["at step 1", "at step 3"], [ev_new, q4_value]),
    ("Q5: best shuffled |correlation|", ["64 pictures", "16 pictures"], [null_street, q5_value]),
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
EDGES = {"Q1": [0.6, 0.74, 0.82, 0.86], "Q2": [50, 200, 600, 1500], "Q4": [0.3, 0.6, 0.75, 0.85], "Q5": [0.4, 0.6, 0.75, 0.95]}
for name, value in {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
q3_key = Ranking.from_values(q3_runs, eps=0.3).key_text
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: explained variance on new pictures with k = 16: 0.798 (k = 32: 0.825)
Q2: features silent on the new vectors with k = 16: 2811 (k = 32: 38)
Q3: painted half minus other half, painting at steps 0 to 2 (A), step 1 (B), step 3 (C): {'A': 4.38, 'B': 0.85, 'C': 0.04} (all four steps: 4.72)
Q4: explained variance at step 3: 0.511 (step 1: 0.825)
Q5: best |correlation| of a shuffled search with 16 pictures: 0.85 (64 pictures: 0.53)
key runs took 134 s
Peak GPU memory of this whole run: 9.5 GiB
The key matches the runs: {'Q1': 'c', 'Q2': 'e', 'Q3': 'C &lt; B &lt; A', 'Q4': 'b', 'Q5': 'd'}</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

Gray bars are results you already had from the lesson, red bars are the quiz runs. Read each panel on its own: the units differ. In the third panel, compare the single steps (B and C) with the runs that paint several steps in a row.

</details>

## What this quiz tested

- **Q1 and Q2** ask what the sparsity `k` does. Explained variance barely notices it; the number of silent features does. If you got one and missed the other, reread the end of Part 2.
- **Q3** asks how the denoising steps share the work of drawing a thing, and what the model does to an edit that you make only once.
- **Q4** asks whether a dictionary describes a model or one step of it.
- **Q5** asks whether you can say, before you search, what a search with nothing to find would return.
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

- **Two brushes at once.** Hooks add up: put `paint_hook(feature, ..., SIDES["left"])` and a second feature with `SIDES["right"]` on the same block. Does each half get its own material?
- **Other scenes.** Paint the same feature on a mountain, a car, a doctor. Where does the model find a sensible place for it, and where does it refuse?
- **A thinner brush.** Shrink the mask from eight columns to four, two and one. At what width does the stroke stop showing?

## What this lesson doesn't show

- **One block, one dictionary.** We read one block of one model, with one dictionary size and one `k`. Surkov et al. studied four blocks and found that they do different jobs. A feature that does nothing here may matter in another block.
- **One brush measured carefully.** We chose this feature because it paints well. In the few pictures we tried, the market and library features painted something too, while the cat and bird features changed nothing we could name. We didn't measure how many features work.
- **Four steps.** SDXL-Turbo's four-step sampler is not the 20 to 50 step sampler of Stable Diffusion, and we trained on step 1 only.
- **CLIP is a proxy.** A similarity or a zero-shot probability measures what CLIP says about a picture, not what a person would say. The names of our features come from our prompts, not from someone looking at the patches.
- **Perceived attributes are not identity.** Perceived sex, age and ethnicity here are how a picture reads to a classifier trained on web captions, for people who don't exist. They say something about the image model and about CLIP, and nothing about any real person.
- **Our failed search doesn't refute DiffLens.** We used one block, a generic dictionary and 64 pictures, with a rare attribute. It shows what an unchecked search looks like, not that such features don't exist.

## Further research

- **Fix the search.** What would it take to find a "perceived sex" feature that survives both checks? Try a prompt where the attribute is close to balanced, many more pictures, or pairs of prompts that state the attribute.
- **Another block.** Train a dictionary on `up_blocks.0.attentions.0` or the mid block. Does painting there change shapes, materials or lighting?
- **Compare with released dictionaries.** Surkov et al. released dictionaries for SDXL-Turbo's blocks. Load one, encode the same activations, and compare which features the two dictionaries agree on.

## Reading

- Gao et al., *Scaling and Evaluating Sparse Autoencoders* (2024): the top-k sparse autoencoder used here.
- Surkov et al., *Unpacking SDXL Turbo: Interpreting Text-to-Image Models with Sparse Autoencoders* (arXiv 2410.22366, 2024): dictionaries on SDXL-Turbo's transformer blocks, what each block does, and painting with features.
- Shi et al., *Dissecting and Mitigating Diffusion Bias via Mechanistic Interpretability* (CVPR 2025): DiffLens, finding and steering the features that decide an attribute.
- Sauer, Lorenz, Blattmann and Rombach, *Adversarial Diffusion Distillation* (2023): how SDXL-Turbo draws in few steps.
- Kärkkäinen and Joo, *FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age for Bias Measurement and Mitigation* (WACV 2021): the ethnicity labels, and why they are a coarse measurement.
'''
