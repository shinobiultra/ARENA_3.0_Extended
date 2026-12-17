# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Images as tokens", "icon": "1-circle-fill", "subtitle": "(30%)"},
    {"title": "Read-only concepts", "icon": "2-circle-fill", "subtitle": "(28%)"},
    {"title": "A pretrained MM-DiT", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(12%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [13.5] Diffusion Transformers and ConceptAttention
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-13-2.png" width="350">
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
Suppose an attention map is uniform, even though the attention **outputs** distinguish the square from the background. Is the map uninformative, or did we inspect the wrong representation?
That is the question ConceptAttention asks of a diffusion transformer: instead of reading the attention weights that connect the prompt to the picture, it adds extra "concept" words that only *read* the picture, and compares what the image tokens and the concept tokens carry after attention.

On 40 pictures that Stable Diffusion 3.5 drew of a single object on a plain white background, the output-space concept map for the object's name overlaps the object, found by subtracting the background, with a mean intersection over union of **0.49**.
The ordinary attention map from the prompt's own word, on the same 40 pictures, scores **0.44**.

We study two models. The first is a **tiny diffusion transformer you train yourself** on the coloured shapes of [13.1], small enough to train in about three minutes. Because we draw the scenes, every mask is exact.
The second is **Stable Diffusion 3.5 Medium** (`stabilityai/stable-diffusion-3.5-medium`), a pretrained MM-DiT, where we have no true masks and use background subtraction instead. The tiny model lets us debug the method; it doesn't tell us what the pretrained one does, and the two can disagree.

In this section you will:

- patchify images, write adaLN-Zero conditioning and a joint-attention DiT block, and train a tiny DiT;
- add read-only concept tokens and build ConceptAttention maps in attention-output space;
- compare them with ordinary attention maps against true masks on your own model;
- run the same method on a pretrained MM-DiT and score it on generated single-object images, with swapped-concept and random-concept controls.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.1] Transformers from Scratch and [13.1] Diffusion Models and Cross-Attention Attribution.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
If you haven't met CLIP's text encoder, [12.1] CLIP and SigLIP from Scratch explains the word embeddings that Stable Diffusion 3.5 reads.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Images as tokens

You'll cut a picture into patch tokens, write the adaLN-Zero conditioning and joint image-and-text attention of an MM-DiT block, and train a tiny diffusion transformer on the coloured-shape world.

> ##### Learning Objectives
>
> - Implement patchify and unpatchify and check them against a library oracle
> - Implement adaptive layer norm and a joint-attention block, and see why adaLN-Zero starts as the identity
> - Train a flow-matching diffusion transformer and sample shapes from it

### 2️⃣ Read-only concepts

You'll add concept tokens that read the image without being read by it, build output-space maps from the attention outputs, and compare them with key-space maps and the prompt's own attention on your model, against exact masks.

> ##### Learning Objectives
>
> - Implement a read-only concept stream and verify that adding concepts cannot change the image
> - Implement output-space and key-space concept maps and average them over layers
> - Score maps with intersection over union and compare them with swapped-concept and random-concept controls

### 3️⃣ A pretrained MM-DiT

You'll hook the joint-attention layers of Stable Diffusion 3.5 Medium without editing the library, generate 40 single-object pictures, and score ConceptAttention against the prompt's cross-attention on masks made by background subtraction.

> ##### Learning Objectives
>
> - Implement a hook on a pretrained model's attention processors that reads concept maps and leaves its output unchanged
> - Measure a pretrained model's segmentation with judge-free masks and controls
> - Compare layers and denoising steps, and see where the tiny model and the pretrained one disagree

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened.

> ##### Learning Objectives
>
> - Predict how ConceptAttention's overlap changes with the layers you read, the number of objects and the number of sampling steps
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Name your own concepts, read what we learned and what this lesson doesn't show, and pick a further investigation.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The tests for every exercise run on a CPU in seconds. Training the tiny transformer in Part 1 needs a CUDA GPU (about three minutes there), and so does Stable Diffusion 3.5 Medium in half precision in Part 3 and the quiz.
A full run took about 8 minutes on an NVIDIA RTX 5090 Laptop GPU, with a peak of 8.1 GiB of GPU memory (Stable Diffusion 3.5 in half precision accounts for most of it), so a GPU with 10 GB is enough. The pretrained model is gated:
accept the Stability Community Licence on its Hugging Face page and log in (`hf auth login`) before the first run, which downloads about 5 GB.
Treat the difficulty ratings and time estimates as relative: try each exercise yourself, use the help when stuck, and read the solution when you would learn more by moving on.
'''

# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

# FILTERS: ~python
root_dir = next(
    p
    for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "chapter13_image_generation_interpretability").exists()
)
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter13_image_generation_interpretability.exercises.part5_dit_concept_attention import (
    tests,
    utils,
)

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Images as tokens
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From pixels to tokens

A transformer reads a sequence, and a picture isn't one. A diffusion transformer (DiT) cuts the picture into square **patches** and treats each patch as a token: a $32\times32$ image with $2\times2$ patches becomes $16\times16=256$ tokens, each a vector of $3\cdot2\cdot2=12$ numbers.
We lay the patches out row by row, so token $i$ sits at row $i\,//\,16$ and column $i\,\%\,16$ of a $16\times16$ grid. That grid is where every map in this lesson will live, and why getting the order right matters.
Inside each patch we put the channels first, then the patch's rows, then its columns, which is what `F.unfold` does and what you'll test against.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `patchify`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Turn a batch of images `[batch, channels, height, width]` into row-major patch tokens `[batch, tokens, channels * p * p]`. Raise a `ValueError` if the image doesn't divide into patches.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def patchify(images: t.Tensor, patch_size: int) -> t.Tensor:
    """[batch, channels, height, width] -> [batch, (height / p) * (width / p), channels * p * p], patches in row-major order."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    b, c, h, w = images.shape
    if h % patch_size or w % patch_size:
        raise ValueError("image dimensions must divide into patches")
    x = images.reshape(b, c, h // patch_size, patch_size, w // patch_size, patch_size)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(b, (h // patch_size) * (w // patch_size), c * patch_size * patch_size)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_patchify(patchify)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Split each spatial axis into (number of patches, patch size) with `reshape`, then bring the two patch-grid axes to the front and the channel and in-patch axes behind them with `permute`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `unpatchify`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Invert `patchify` exactly, given the image's height, width and the patch size.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def unpatchify(tokens: t.Tensor, height: int, width: int, patch_size: int) -> t.Tensor:
    """[batch, tokens, channels * p * p] -> [batch, channels, height, width]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    b, n, d = tokens.shape
    c = d // (patch_size**2)
    x = tokens.reshape(b, height // patch_size, width // patch_size, c, patch_size, patch_size)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(b, c, height, width)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_unpatchify(unpatchify, patchify)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Undo the same permutation: it is its own inverse once you name the axes.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here are the scenes we'll use, the same world as [13.1]: a colour-and-shape object the prompt names, and a grey distractor on the other side that it doesn't. `make_scenes` returns exact masks for both, and a patch is "on" the object when more than half of its four pixels are.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

generator = t.Generator().manual_seed(0)
scenes, scene_masks, scene_colour, scene_shape = utils.make_scenes(8, generator)
named_patches = F.avg_pool2d(scene_masks[:, 0].float()[:, None], 2)[:, 0] > 0.5  # [8, 16, 16]: the exact mask on the patch grid
print("tokens:", tuple(patchify(scenes, utils.PATCH).shape), "(8 scenes, 256 patches, 12 numbers each)")
titles = [f"{utils.COLOUR_NAMES[c]} {utils.SHAPE_NAMES[s]}" for c, s in zip(scene_colour.tolist(), scene_shape.tolist())]
fig = utils.show_images(scenes, titles, columns=8, title="Scenes: the named object plus a grey distractor")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/scenes.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Conditioning: adaptive layer norm

A DiT has to know the noise level (the time) it is working at, so every block rescales and shifts its normalised tokens by amounts computed from a conditioning vector. This is **adaptive layer norm**: normalise each token over its features, then
$$\text{adaLN}(x; \text{shift}, \text{scale}) = \text{LayerNorm}(x)\,(1+\text{scale}) + \text{shift},$$
with `shift` and `scale` of shape `[batch, dim]`, one pair per image, shared by all its tokens. The $1+$ means that a block whose scale is zero still passes a normalised token through, and the trap is writing `scale` without it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `adaptive_layer_norm`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Layer-normalise `x` `[batch, tokens, dim]` over its last axis (no learned affine part), then multiply by `1 + scale` and add `shift`, each `[batch, dim]` broadcast over the tokens.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def adaptive_layer_norm(x: t.Tensor, shift: t.Tensor, scale: t.Tensor) -> t.Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return F.layer_norm(x, (x.shape[-1],)) * (1 + scale[:, None]) + shift[:, None]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_adaptive_layer_norm(adaptive_layer_norm)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`F.layer_norm(x, (dim,))` normalises without a learned affine part. `shift[:, None]` has shape `[batch, 1, dim]`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Joint attention

In an MM-DiT (the kind in Stable Diffusion 3), the image tokens and the text tokens are two **streams** with their own weights (their own adaLN, q/k/v projections, output projections and MLPs) that meet in one attention:
queries, keys and values of both streams are concatenated along the token axis, every token attends to every token, and the result is split back.
So the image can read the words and the words can read the image. Our tiny model has 256 image tokens and **two** text tokens, a colour word and a shape word.

First the attention itself. For queries, keys and values of shape `[batch, heads, tokens, head_dim]`, it is $\text{softmax}(QK^\top/\sqrt{d})\,V$; we also want the attention probabilities, because later we'll read them.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `scaled_attention`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Return both the attention output and the attention probabilities `[batch, heads, queries, keys]`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def scaled_attention(q: t.Tensor, k: t.Tensor, v: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    probs = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).softmax(-1)
    return probs @ v, probs
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_scaled_attention(scaled_attention)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The scores are `q @ k.transpose(-1, -2)`; divide them by the square root of the head dimension before the softmax over the key axis.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the block's attention half.
The parameters live in a `JointBlock` (see `utils.py`): its `attn_modulation(stream, cond)` gives the `(shift, scale, gate)` of a stream's attention, `qkv(stream, x)` projects a stream's tokens to heads, and `project(stream, out)` merges the heads and applies the stream's output projection.
The block is **adaLN-Zero**: the conditioning vector also produces a `gate`, initialised to zero, that multiplies the attention's output before it is added back to the residual stream.
At initialisation every gate is zero, so the whole block is the identity, and training opens the gates as they become useful.
That is a better starting point than a random block, and the first test will check it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `dit_attention_block`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Write the attention half of an MM-DiT block for the image tokens `img` `[batch, n, dim]` and the text tokens `txt` `[batch, m, dim]`, given the conditioning vector `cond` `[batch, dim]` and a `JointBlock`.
For each stream: modulate with `adaptive_layer_norm`, project to q, k, v. Concatenate the streams, attend once (`scaled_attention`), split the result back, and add each stream's `gate * project(...)` to its own tokens. Return `(img, txt, probs)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def dit_attention_block(img: t.Tensor, txt: t.Tensor, cond: t.Tensor, block: utils.JointBlock):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    qs, ks, vs, gates = [], [], [], {}
    for stream, x in (("img", img), ("txt", txt)):
        shift, scale, gates[stream] = block.attn_modulation(stream, cond)
        q, k, v = block.qkv(stream, adaptive_layer_norm(x, shift, scale))
        qs.append(q)
        ks.append(k)
        vs.append(v)
    out, probs = scaled_attention(t.cat(qs, 2), t.cat(ks, 2), t.cat(vs, 2))  # one attention over image and text tokens together
    n = img.shape[1]
    img = img + gates["img"][:, None] * block.project("img", out[:, :, :n])
    txt = txt + gates["txt"][:, None] * block.project("txt", out[:, :, n:])
    return img, txt, probs
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_dit_attention_block(dit_attention_block)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Concatenate along the token axis (dimension 2 of `[batch, heads, tokens, head_dim]`), and split the output at `img.shape[1]`. Each stream is added to *its own* tokens, scaled by *its own* gate.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Training a diffusion transformer

[13.1] trained a UNet to predict the noise. Modern DiTs, Stable Diffusion 3 among them, use **flow matching** (rectified flow): draw a clean image $x_0$, noise $\epsilon$ and a time $\tau\in[0,1]$, put the noisy image on the straight line between them,
$x_\tau=(1-\tau)x_0+\tau\epsilon$, and train the network to predict the line's direction, the **velocity** $\epsilon-x_0$. Time 0 is the clean picture and time 1 is pure noise; sampling runs the line backwards from noise with small Euler steps.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `flow_matching_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Given clean images `x0`, noise `noise` (both `[batch, 3, 32, 32]`), times `times` `[batch]` and the prompt ids, build the noisy image at each time and return the mean squared error between the model's output and the velocity `noise - x0`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def flow_matching_loss(model, x0: t.Tensor, colour: t.Tensor, shape: t.Tensor, times: t.Tensor, noise: t.Tensor) -> t.Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    w = times.view(-1, 1, 1, 1)
    x_t = (1 - w) * x0 + w * noise
    return F.mse_loss(model(x_t, times, colour, shape), noise - x0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_flow_matching_loss(flow_matching_loss)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`times` has one number per image; reshape it to `[batch, 1, 1, 1]` before mixing. The model is called as `model(x_t, times, colour, shape)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `train_tiny_dit`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Train `model` on freshly drawn scenes.
Each step: draw a batch with `utils.make_scenes`, replace the colour and shape ids by the "no word" ids with probability 0.1 (so the model also learns to draw without a prompt, as in [13.1]), draw times uniformly and noise, take a step of `flow_matching_loss`.
Return the loss at every step.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_tiny_dit(model, steps: int, batch_size: int = 128, lr: float = 1e-3, seed: int = 0, progress: bool = False) -> list[float]:
    device = next(model.parameters()).device
    generator = t.Generator(device=device).manual_seed(seed)
    optimiser = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    warmup = min(200, max(1, steps // 10))
    losses = []
    for step in tqdm(range(steps), disable=not progress):
        for group in optimiser.param_groups:  # warm up, then cosine decay
            group["lr"] = lr * min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * step / steps))
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        x0, _, colour, shape = utils.make_scenes(batch_size, generator, device)
        drop = t.rand(batch_size, device=device, generator=generator) < 0.1
        colour = t.where(drop, utils.NULL_COLOUR, colour)
        shape = t.where(drop, utils.NULL_SHAPE, shape)
        times = t.rand(batch_size, device=device, generator=generator)
        noise = t.randn(x0.shape, device=device, generator=generator)
        with t.autocast(device.type, dtype=t.bfloat16, enabled=device.type == "cuda"):
            loss = flow_matching_loss(model, x0, colour, shape, times, noise)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
        # END SOLUTION
    return losses


# HIDE
if MAIN:
    tests.test_train_tiny_dit(train_tiny_dit, flow_matching_loss, dit_attention_block, patchify, unpatchify)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.where(drop, utils.NULL_COLOUR, colour)` swaps the ids wherever `drop` is true; use the same `drop` for the shapes. Call `optimiser.zero_grad()` before `loss.backward()`. The `autocast` line is optional speed on a GPU.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now train it. The model is a 3.7 million parameter MM-DiT with six blocks; 4,000 steps of batch 128 take about 160 seconds. The loss starts around 1.6, where a model that predicts zero velocity would be, and falls to 0.065.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TRAIN_STEPS = 4000

t.manual_seed(0)
dit = utils.TinyMMDiT(dit_attention_block, patchify, unpatchify).to(device)
started = time.perf_counter()
losses = train_tiny_dit(dit, steps=TRAIN_STEPS, progress=True)
dit.eval()
print(f"{sum(p.numel() for p in dit.parameters()) / 1e6:.2f}M parameters, {TRAIN_STEPS} steps in {time.perf_counter() - started:.0f} s")
print(f"mean loss over the first 50 steps {np.mean(losses[:50]):.3f}, over the last 500 {np.mean(losses[-500:]):.4f}")
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(np.convolve(losses, np.ones(50) / 50, mode="valid"))
ax.set(yscale="log", xlabel="training step", ylabel="flow-matching loss (50-step mean)", title="Training the tiny diffusion transformer")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dit_training_loss.png" width="600">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Does it draw? Sample two of each colour with Euler steps and classifier-free guidance (written for you in `utils.sample_tiny_dit`) and look.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

want_colour = t.arange(4, device=device).repeat(2)
want_shape = t.tensor([0, 1, 2, 0, 1, 2, 0, 1], device=device)
drawn = utils.sample_tiny_dit(dit, want_colour, want_shape)
titles = [f"{utils.COLOUR_NAMES[c]} {utils.SHAPE_NAMES[s]}" for c, s in zip(want_colour.tolist(), want_shape.tolist())]
utils.show_images(drawn.cpu(), titles, columns=8, title="Drawn by the tiny DiT from noise (prompted colour and shape)")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dit_samples.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The layout is right: the named object on one side, a grey object on the other. In seven of the eight pictures the colour is the prompted one. The shapes are rough: circles and squares come out as blobs, and the green triangle is mostly grey with a few green specks.
A model this small, trained for 4,000 steps, has learned the part of the prompt that is easy to see (the colour and where the objects go) better than the rest. That is enough for what follows, since our questions are about where the maps point, not about picture quality.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

An image becomes a sequence of patch tokens on a $16\times16$ grid; an MM-DiT block modulates each stream with adaLN, lets image and text tokens attend to each other in one joint attention, and gates the result so that it starts as the identity.
Trained with flow matching, the 3.7M-parameter model draws rough blobs of the prompted colour on one side and a grey object on the other.
We never gave it a mask, but we know where every object is. Next we add tokens that only read.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Read-only concepts
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Concept tokens that only read

An MM-DiT's text tokens are *keys* the image reads, so the prompt steers the picture. The ordinary attention map for a word is the weight each image token gives that word: how strongly the word is being **read by the picture**.
ConceptAttention turns this around. We add a third stream of **concept tokens**, each the embedding of a word ("red", "square", "dog"), that run through the same layers with the *text stream's own weights*.
A concept token attends to the image tokens (and to the other concepts, so they can compete), and nothing attends to a concept:
image and text queries never see concept keys. So the concepts can't change the picture; they can only read it.

At each layer a concept token ends up with an attention output, a weighted mix of image *values*, and an image token has an output of its own. If the image token at some patch and the concept token carry similar vectors, the patch is "about" the concept.
The map for concept $c$ at patch $p$ is the softmax over concepts of the dot product of the two outputs,
$$\phi_{p,c}=\operatorname{softmax}_c\big(O^{\text{img}}_p\cdot O^{\text{con}}_c\big),$$
and we average these maps over layers. That is **output space**. The alternative is to read the concept's attention *weights* over the image, the usual attention map, which lives in **key space**: the dot products of the concept's queries with the image keys.

Two traps. The softmax is over the concepts at each patch, not over patches; and the layers are averaged after the softmax, as probabilities.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `readonly_concept_attention`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Given `(q, k, v)` for the image, text and concept streams (each `[batch, heads, tokens, head_dim]`), return `(img_out, txt_out, con_out, img_probs, con_probs)`.
Image and text queries attend to the image and text keys together; concept queries attend to the image keys and the concept keys. Concept keys and values must never reach the image or text queries, and the prompt must never reach the concept queries.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def readonly_concept_attention(img_qkv, txt_qkv, con_qkv):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    (q_img, k_img, v_img), (q_txt, k_txt, v_txt), (q_con, k_con, v_con) = img_qkv, txt_qkv, con_qkv
    k_main, v_main = t.cat([k_img, k_txt], 2), t.cat([v_img, v_txt], 2)  # what the picture and the prompt can see
    img_out, img_probs = scaled_attention(q_img, k_main, v_main)
    txt_out, _ = scaled_attention(q_txt, k_main, v_main)
    con_out, con_probs = scaled_attention(q_con, t.cat([k_img, k_con], 2), t.cat([v_img, v_con], 2))  # concepts read the image and each other
    return img_out, txt_out, con_out, img_probs, con_probs
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_readonly_concept_attention(readonly_concept_attention)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Three calls to `scaled_attention`. What the image and text queries see is the same pool, built from the image and text keys and values only.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `output_space_map`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Given the image attention outputs `[batch, patches, dim]` and the concept attention outputs `[batch, concepts, dim]` (heads merged), return the maps `[batch, patches, concepts]`: the softmax over concepts of their dot products.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def output_space_map(image_out: t.Tensor, concept_out: t.Tensor) -> t.Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (image_out @ concept_out.transpose(-1, -2)).softmax(-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_output_space_map(output_space_map)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`image_out @ concept_out.transpose(-1, -2)` has shape `[batch, patches, concepts]`; the softmax is over its last axis.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `average_layer_maps`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Average maps `[layers, batch, patches, concepts]` over the layer axis. They are already probabilities; don't average logits.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def average_layer_maps(maps: t.Tensor) -> t.Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return maps.mean(0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_average_layer_maps(average_layer_maps)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The layer axis is the first axis.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `raw_key_map`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The key-space baseline.
Given the concept queries `[batch, heads, concepts, head_dim]` and the image keys `[batch, heads, patches, head_dim]`, score each (patch, concept) pair by the scaled dot product of the concept's query and the patch's key, average over heads, and take the softmax over concepts at each patch:
`[batch, patches, concepts]`. Same normalisation as the output-space map, so the two are comparable.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def raw_key_map(concept_q: t.Tensor, image_k: t.Tensor) -> t.Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scores = image_k @ concept_q.transpose(-1, -2) / math.sqrt(image_k.shape[-1])  # [batch, heads, patches, concepts]
    return scores.mean(1).softmax(-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_raw_key_map(raw_key_map)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Keys times transposed queries gives `[batch, heads, patches, concepts]`; average the heads before the softmax.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Scoring a map against a mask

To say whether a map lands on the object we turn it into a mask and compare with the truth by **intersection over union**, $|P\cap G|/|P\cup G|$: the overlap divided by everything either mask covers.
The prediction $P$ is the patches where the map, rescaled to run from 0 to 1 over the picture, is above 0.5 (the same rule for every map we compare). If both masks are empty we call the score 1, by convention.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `segmentation_iou`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Score a predicted mask against a true mask (boolean or 0/1 tensors of the same shape) with intersection over union, and return a Python float. Both empty: 1.0.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def segmentation_iou(predicted: t.Tensor, truth: t.Tensor) -> float:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    p, g = predicted.bool(), truth.bool()
    union = (p | g).sum().item()
    return float((p & g).sum().item() / union) if union else 1.0
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_segmentation_iou(segmentation_iou)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Convert to booleans first. `(p & g).sum()` is the intersection and `(p | g).sum()` the union.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def map_to_mask(heat: t.Tensor, threshold: float = 0.5) -> t.Tensor:
    """[patches] -> boolean [grid, grid]: rescale to [0, 1] over the picture and keep what is above the threshold."""
    side = int(round(heat.numel() ** 0.5))
    heat = heat.reshape(side, side).float()
    return ((heat - heat.min()) / (heat.max() - heat.min() + 1e-9)) > threshold


def mean_iou(heats: t.Tensor, truths: t.Tensor) -> float:
    """Mean IoU of `map_to_mask(heat)` against each truth: heats [n, patches], truths [n, grid, grid]."""
    return float(np.mean([segmentation_iou(map_to_mask(h), g) for h, g in zip(heats.cpu(), truths.cpu())]))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does adding concepts really leave the picture alone?

Our model's `forward` takes `concepts` (tokens) and your `readonly_concept_attention`; the image and text tokens then update from *your function's* image and text outputs, not from the ordinary block. So there are two different code paths to the same prediction, one with concepts and one without.
Run both on the same noisy scenes. Their outputs agree up to the floating-point rounding of different matrix shapes, and two *different* concept sets give bit-for-bit identical predictions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

gen = t.Generator(device=device).manual_seed(123)
eval_images, eval_masks, eval_colour, eval_shape = utils.make_scenes(200, gen, device)
eval_truth = F.avg_pool2d(eval_masks[:, 0].float()[:, None], 2)[:, 0] > 0.5  # [200, 16, 16] exact patch masks of the named object
eval_other = F.avg_pool2d(eval_masks[:, 1].float()[:, None], 2)[:, 0] > 0.5  # ... and of the grey object the prompt does not name
TIME = 0.1  # how noisy the pictures are when we read them: 10% of the way to noise
eval_noisy = (1 - TIME) * eval_images + TIME * t.randn(eval_images.shape, device=device, generator=gen)
eval_times = t.full((200,), TIME, device=device)

colour_words = dit.concept_embeddings(colours=[0, 1, 2, 3])  # the model's own embeddings of "red", "green", "blue", "yellow"
t.backends.cuda.matmul.allow_tf32 = False  # full-precision matrix products, so rounding doesn't hide the comparison
with t.no_grad():
    plain = dit(eval_noisy, eval_times, eval_colour, eval_shape)
    with_a, records = dit(eval_noisy, eval_times, eval_colour, eval_shape, concepts=colour_words, readonly_fn=readonly_concept_attention)
    with_b, _ = dit(eval_noisy, eval_times, eval_colour, eval_shape, concepts=t.randn_like(colour_words) * 3, readonly_fn=readonly_concept_attention)
print("two different concept sets, same prediction bit for bit:", t.equal(with_a, with_b))
print(f"concepts vs no concepts, largest difference: {(with_a - plain).abs().max().item():.1e} (the prediction's scale is {plain.abs().mean().item():.2f})")
t.backends.cuda.matmul.allow_tf32 = True
del plain, with_a, with_b, records  # free the memory of the check


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="font-family: Menlo,monospace;font-size: 12px;line-height: 1.2;">two different concept sets, same prediction bit for bit: True
concepts vs no concepts, largest difference: 3.5e-06 (the prediction's scale is 1.04)</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which map finds the object?

Now we read the trained model. The scenes are 10% noised; the prompt names the object's colour and shape; the concepts are the four colour words.
For each scene we take the map of the concept that names the object's colour, from the output-space maps, averaged over the model's six layers, and ask where it is high.
We compare it with two other maps and two controls, all scored with the same rule against the exact mask:
the key-space map of the same concept, the **prompt's own attention** (how much each image token attends to the prompt's colour word), a **swapped concept** (the map of the next colour word, which names the wrong object), and a **random concept** (the map of a random vector of the same size).

**Make a prediction first:** a diffusion model has to know where the object is to draw it, so we expect the maps to find it. Rank the three maps by mean IoU: output space, key space, the prompt's own attention.
Which do you expect to win, and which do you expect to be near the swapped-concept control?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def tiny_maps(noisy, times, colour, shape, concepts, layers=None):
    """ConceptAttention maps of the tiny DiT, averaged over `layers`: the output-space and key-space maps [n, 256, concepts] and the prompt's attention onto the colour word [n, 256]."""
    with t.no_grad():
        _, recs = dit(noisy, times, colour, shape, concepts=concepts, readonly_fn=readonly_concept_attention)
    use = list(range(len(recs))) if layers is None else list(layers)
    out = average_layer_maps(t.stack([output_space_map(recs[i]["image_out"], recs[i]["concept_out"]) for i in use]))
    raw = average_layer_maps(t.stack([raw_key_map(recs[i]["concept_q"], recs[i]["image_k"]) for i in use]))
    prompt = t.stack([recs[i]["image_to_text"][:, :, :, 0].mean(1) for i in use]).mean(0)  # [n, 256]: attention onto the colour word
    return out, raw, prompt


# a random concept: a random vector as large as the colour words, from a fixed seed
random_words = t.randn(colour_words.shape, generator=t.Generator().manual_seed(1)).to(device) * colour_words.std()


def tiny_scores(layers=None, truth=None):
    truth = eval_truth if truth is None else truth
    n = t.arange(eval_noisy.shape[0], device=device)
    out, raw, prompt = tiny_maps(eval_noisy, eval_times, eval_colour, eval_shape, colour_words, layers)
    random_out, _, _ = tiny_maps(eval_noisy, eval_times, eval_colour, eval_shape, random_words, layers)
    return {
        "ConceptAttention (output space)": mean_iou(out[n, :, eval_colour], truth),
        "key-space map": mean_iou(raw[n, :, eval_colour], truth),
        "prompt's own attention": mean_iou(prompt, truth),
        "swapped concept": mean_iou(out[n, :, (eval_colour + 1) % 4], truth),
        "random concept": mean_iou(random_out[n, :, eval_colour], truth),
    }


tiny_result = tiny_scores()
tiny_other = tiny_scores(truth=eval_other)  # the same maps scored against the object the prompt does NOT name
print(f"{'':34s} named  distractor")
for name, value in tiny_result.items():
    print(f"{name:34s} {value:.3f}  {tiny_other[name]:.3f}")
per_layer = [tiny_scores([i]) for i in range(6)]
print("per layer, output space:", [round(r["ConceptAttention (output space)"], 3) for r in per_layer])
print("per layer, key space:   ", [round(r["key-space map"], 3) for r in per_layer])
print("per layer, prompt:      ", [round(r["prompt's own attention"], 3) for r in per_layer])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="font-family: Menlo,monospace;font-size: 12px;line-height: 1.2;">                                   named  distractor
ConceptAttention (output space)    0.122  0.233
key-space map                      0.158  0.270
prompt's own attention             0.728  0.000
swapped concept                    0.379  0.197
random concept                     0.049  0.215
per layer, output space: [0.185, 0.225, 0.056, 0.102, 0.008, 0.019]
per layer, key space:    [0.441, 0.002, 0.078, 0.114, 0.214, 0.099]
per layer, prompt:       [0.886, 0.811, 0.601, 0.659, 0.776, 0.404]</pre>
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

out, raw, prompt = tiny_maps(eval_noisy, eval_times, eval_colour, eval_shape, colour_words)
n = t.arange(eval_noisy.shape[0], device=device)
rows = [("exact mask", [eval_truth[i].float() for i in range(4)]), ("output space", [out[i, :, eval_colour[i]].reshape(16, 16) for i in range(4)]),
        ("key space", [raw[i, :, eval_colour[i]].reshape(16, 16) for i in range(4)]), ("prompt's attention", [prompt[i].reshape(16, 16) for i in range(4)])]
fig, axes = plt.subplots(4, 5, figsize=(11, 8.8))
for r, (name, maps) in enumerate(rows):
    for c_ in range(4):
        axes[r, c_ + 1].imshow(maps[c_].cpu(), vmin=0, cmap="viridis")
        axes[r, c_ + 1].set_title(name if c_ == 0 else "", fontsize=9)
    axes[r, 0].axis("off")
    axes[r, 0].text(0.5, 0.5, name, ha="center", va="center", fontsize=11)
    for c_ in range(5):
        axes[r, c_].set_xticks([])
        axes[r, c_].set_yticks([])
for c_ in range(4):
    axes[0, c_ + 1].set_title(f"{utils.COLOUR_NAMES[eval_colour[c_]]} {utils.SHAPE_NAMES[eval_shape[c_]]}", fontsize=9)
fig.suptitle("Maps of the named colour's concept on the tiny DiT, against the exact mask (patch grid 16 x 16)")
plt.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tiny_maps.png" width="800">
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.2, 1]})
names = list(tiny_result)
colors = ["tab:blue", "tab:orange", "tab:green", "tab:gray", "tab:gray"]
axes[0].bar(np.arange(5) - 0.2, [tiny_result[k] for k in names], width=0.4, color=colors, label="the named object")
axes[0].bar(np.arange(5) + 0.2, [tiny_other[k] for k in names], width=0.4, color=colors, alpha=0.4, hatch="//", label="the grey distractor (not named)")
axes[0].legend(fontsize=8, loc="upper right")
axes[0].set_xticks(range(len(names)), [k.replace(" (", "\n(").replace("'s ", "'s\n") for k in names], fontsize=8)
axes[0].set(ylabel="mean IoU with the exact mask", title="All six layers", ylim=(0, 1.05))
for name, color in (("ConceptAttention (output space)", "tab:blue"), ("key-space map", "tab:orange"), ("prompt's own attention", "tab:green")):
    axes[1].plot(range(6), [r[name] for r in per_layer], "o-", color=color, label=name)
axes[1].axhline(tiny_result["random concept"], color="tab:gray", ls=":", label="random concept (all layers)")
axes[1].set(xlabel="layer", ylabel="mean IoU", title="One layer at a time", ylim=(0, 1))
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tiny_scores.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

**The prompt's own attention finds the named object**: IoU 0.73 with the exact mask, and 0.00 with the grey distractor. The model puts the colour word where the object is.

**The concept maps don't.** Output space scores 0.12 against the named object and 0.23 against the distractor; key space 0.16 and 0.27. The swapped concept (the next colour word's map) scores 0.38 against the named object, more than three times the right concept's score,
and the random concept scores 0.05 on the named object and 0.22 on the distractor. A control that should fail beats the method, which is the sign that these maps mark *where an object is* (both of them, the grey one too), not where the *named* one is.
In the example maps the objects are lit or darkened relative to the background, depending on the picture, and the named colour doesn't pick one object out.

**Layer by layer (right)**, the prompt's attention stays between 0.40 and 0.89. The output-space map is best at layer 1 (0.23) and near zero in the last two layers (0.01 and 0.02); the key-space map is best at layer 0 (0.44) and at 0.00 at layer 1.
Layers whose maps disagree, in sign or in place, don't average to a good map.

We can guess why but didn't test it: nothing in training asked a text token to read the picture. The image reads the words; the words' own queries are never used to predict anything. A concept token is exactly such a query. (The Bonus has an experiment.)
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

A concept stream is a read-only third stream: its tokens attend to the image and to each other, nothing attends to them, so the picture can't change (we checked, bit for bit).
Its maps come from output space (the dot products of attention outputs, softmaxed over concepts) or key space (the concept's query against the image keys), averaged over layers.
On our tiny model the method does not work: the output-space map scores 0.12, the key-space map 0.16, the prompt's own attention 0.73, and a swapped concept (0.38) beats the right one.
That's one trained network, not the method's verdict. A model whose text stream has been trained for many more steps on many more words may read the picture differently, so next we run the same hook on one.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ A pretrained MM-DiT
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Stable Diffusion 3.5 on a plain background

Stable Diffusion 3.5 Medium is an MM-DiT with 24 joint-attention blocks, 24 heads and a 1,536-wide residual stream, trained with flow matching, like our tiny model but about 700 times larger. Its prompt is encoded by two CLIP text encoders (and a third, T5, which we drop;
the model then sees zeros in T5's place and still draws well).
We draw $512\times512$ pictures, which the model turns into $32\times32=1{,}024$ image tokens, with 28 sampling steps and guidance 4.5.

We have no true masks here, so we ask for **a single object on a plain white background** and take the object's mask by *background subtraction*: the pixels that differ from the colour of the picture's border by more than a threshold.
That's a judge-free scorer: no segmentation model, no human, and deterministic. It fails where the background isn't plain or the object is white, which is why the prompt asks for a white background and a non-white object, and why the Bonus says what this scorer can't tell.

The concepts are the eight object names we draw, plus "background" and two random vectors of the same size as a word embedding, for the control. Each concept is the mean of the CLIP embeddings of its word's tokens, passed through the model's own `context_embedder`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The hook

You wrote ConceptAttention's attention for the tiny model. Stable Diffusion 3.5 is a library model whose joint attention we don't want to edit, so we **hook** it: diffusers lets us replace each block's *attention processor*, the small function that computes the layer's attention.
Ours calls the original processor (so the picture is computed exactly as before), then runs the concept stream alongside.
`utils.ConceptState` does the bookkeeping:
it holds the concept tokens, reads each denoising step's conditioning vector with a forward hook on the first block (diffusers is not edited), gives each layer the concept tokens in the text stream's normalised form, and advances them through the text stream's output projection and MLP.
`utils.sd3_qkv` gives q, k, v with the layer's q/k norms.
You write what a processor does with them, using the functions from Part 2.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `concept_attention_hook`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Write `concept_attention_hook(pipe, concepts, layers)`. Build a `utils.ConceptState(pipe, concepts, layers, output_space_map, raw_key_map)`, then replace the attention processor of every block up to the last layer in `state.layers` by a function that:

1. calls the original processor and returns its result unchanged;
2. gets `con = state.concept_input(index)`, and q, k, v for the image (`hidden_states`), text (`encoder_hidden_states`) and concept streams with `utils.sd3_qkv(attn, x, "img" or "txt")` (concepts use the text stream's weights);
3. calls `readonly_concept_attention`, then `state.record(index, merged image output, merged concept output, concept q, image k, image probs, number of image tokens)` and `state.advance(index, merged concept output)`.

Merge heads with `utils.merge_heads`. Return `state`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def concept_attention_hook(pipe, concepts, layers=None):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    state = utils.ConceptState(pipe, concepts, layers, output_space_map, raw_key_map)

    def wrap(index, original):
        def processor(attn, hidden_states, encoder_hidden_states=None, *args, **kwargs):
            out = original(attn, hidden_states, encoder_hidden_states, *args, **kwargs)  # the picture is computed as before
            con = state.concept_input(index)
            img_qkv = utils.sd3_qkv(attn, hidden_states, "img")
            txt_qkv = utils.sd3_qkv(attn, encoder_hidden_states, "txt")
            con_qkv = utils.sd3_qkv(attn, con, "txt")
            img_out, _, con_out, img_probs, _ = readonly_concept_attention(img_qkv, txt_qkv, con_qkv)
            state.record(index, utils.merge_heads(img_out), utils.merge_heads(con_out), con_qkv[0], img_qkv[1], img_probs, hidden_states.shape[1])
            state.advance(index, utils.merge_heads(con_out))
            return out

        return processor

    for index, block in enumerate(state.blocks[: max(state.layers) + 1]):
        block.attn.processor = wrap(index, block.attn.processor)
    return state
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_concept_attention_hook(concept_attention_hook)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The wrapper must return exactly what the original processor returned. The concept tokens for block `index` come from `state.concept_input(index)`; update them with `state.advance` after the attention.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Load the model (this needs the Hugging Face login from the Setup note), and draw 40 pictures: eight objects, five seeds each, with the hook on all 24 layers.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

OBJECTS = ["cat", "dog", "horse", "apple", "banana", "teapot", "chair", "car"]
CONCEPTS = OBJECTS + ["background", "~random_a", "~random_b"]
PROMPT = "a photo of a {} on a plain white background"

t.cuda.empty_cache()
pipe = utils.load_sd35(device)
state = concept_attention_hook(pipe, CONCEPTS, list(range(24)))
t.cuda.reset_peak_memory_stats()
started = time.perf_counter()
singles = utils.run_sd35(pipe, state, [dict(prompt=PROMPT.format(o), seed=s, words=[o], obj=o) for o in OBJECTS for s in range(5)], desc="single objects")
print(f"40 pictures with the concept stream in {time.perf_counter() - started:.0f} s, peak GPU memory {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="font-family: Menlo,monospace;font-size: 12px;line-height: 1.2;">40 pictures with the concept stream in 173 s, peak GPU memory 7.6 GiB</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Is the picture unchanged by the hook? Draw one cat again with the hook removed and compare pixels.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

state.close()
generator = t.Generator(device=device).manual_seed(0)
unhooked = np.asarray(pipe(PROMPT.format("cat"), num_inference_steps=28, guidance_scale=4.5, height=utils.SD35_SIZE, width=utils.SD35_SIZE, generator=generator).images[0])
print("cat, seed 0: pictures identical with and without the hook:", bool((unhooked == singles[0]["image"]).all()))
state = concept_attention_hook(pipe, CONCEPTS, list(range(24)))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="font-family: Menlo,monospace;font-size: 12px;line-height: 1.2;">cat, seed 0: pictures identical with and without the hook: True</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Masks from the background, and the signature result

For each picture, the true mask is background subtraction (`utils.background_mask`) at full resolution, reduced to the $32\times32$ patch grid by majority.
The ConceptAttention map for the object is the output-space map of its own concept, averaged over layers all 24 layers and denoising steps (the hook has already averaged the steps), and we score it with the same threshold rule and IoU as in Part 2. The controls are the same five.

**Make a prediction first:** on the tiny model the prompt's own attention beat the concept maps (the prompt's own attention scored 0.73 against 0.12 for the concept map, and a swapped concept scored 0.38). A pretrained model has seen far more than coloured shapes.
Which will score higher on pretrained Stable Diffusion 3.5 pictures: the output-space concept map of the object's name, or the prompt's own attention to that word? And will the swapped concept (the "dog" map on a cat picture) land near zero?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def sd_truth(image: np.ndarray) -> t.Tensor:
    """The object's mask on the 32 x 32 patch grid: background subtraction at full resolution, then majority within each 16 x 16 block."""
    mask = t.from_numpy(utils.background_mask(image.astype(np.float32) / 255)).float()
    return F.avg_pool2d(mask[None, None], 512 // 32)[0, 0] > 0.5


for item in singles:
    item["truth"] = sd_truth(item["image"])
print("object covers", f"{np.mean([i['truth'].float().mean().item() for i in singles]):.0%} of the picture on average")


def sd_scores(items, layers=None, concepts=CONCEPTS):
    """Mean IoU over `items` of each map family and control (layers: indices into the hooked layers, None for all)."""
    use = list(range(24)) if layers is None else list(layers)
    names = {"ConceptAttention (output space)": [], "key-space map": [], "prompt's own attention": [], "swapped concept": [], "random concept": []}
    for item in items:
        out = average_layer_maps(item["output"][use][:, None])[0]  # [1024, concepts]
        raw = average_layer_maps(item["raw"][use][:, None])[0]
        prompt = item["prompt"][use].mean(0)[:, 0]
        own = concepts.index(item["obj"])
        other = concepts.index(OBJECTS[(OBJECTS.index(item["obj"]) + 1) % len(OBJECTS)])
        for name, heat in zip(names, [out[:, own], raw[:, own], prompt, out[:, other], out[:, concepts.index("~random_a")]]):
            names[name].append(segmentation_iou(map_to_mask(heat), item["truth"]))
    return {k: float(np.mean(v)) for k, v in names.items()}


sd_result = sd_scores(singles)
for name, value in sd_result.items():
    print(f"{name:34s} IoU {value:.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="font-family: Menlo,monospace;font-size: 12px;line-height: 1.2;">object covers 11% of the picture on average
ConceptAttention (output space)    IoU 0.493
key-space map                      IoU 0.413
prompt's own attention             IoU 0.436
swapped concept                    IoU 0.237
random concept                     IoU 0.041</pre>
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def sd_overlay(ax, item, heat, title):
    ax.imshow(item["image"])
    ax.imshow(F.interpolate(heat.reshape(1, 1, 32, 32).float(), size=512, mode="bilinear")[0, 0], alpha=0.55, cmap="viridis")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


examples = [singles[i] for i in (0, 10, 20, 30)]  # a cat, a horse, a teapot... one of four objects
fig, axes = plt.subplots(4, 4, figsize=(11, 11))
for col, item in enumerate(examples):
    own = CONCEPTS.index(item["obj"])
    axes[0, col].imshow(item["image"])
    axes[0, col].set_title(f"{item['obj']} (seed {item['seed']})", fontsize=9)
    axes[1, col].imshow(item["truth"], cmap="gray")
    axes[1, col].set_title("mask: background subtraction", fontsize=9)
    sd_overlay(axes[2, col], item, item["output"].mean(0)[:, own], "ConceptAttention (output space)")
    sd_overlay(axes[3, col], item, item["prompt"].mean(0)[:, 0], "prompt's own attention")
for ax in axes[:2].flat:
    ax.axis("off")
fig.suptitle("Stable Diffusion 3.5 Medium: the maps of the object's name against the mask (all 24 layers, all 28 steps)")
plt.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sd_examples.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

ConceptAttention's map follows each object's outline with a soft halo around it, and so does the prompt's own attention; on the banana and the chair they look alike. For the cat, both maps concentrate on the face while the mask covers the whole body, which costs both of them overlap.
The mask is imperfect too: the chair is thin and the mask is patchy, and the horse's mask is a small shape on a pale slope. These are the scorer's limits, and they apply to every map equally.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature result: output space against the controls

Both models, one figure. Left, the tiny DiT against its exact masks; right, Stable Diffusion 3.5 against background-subtraction masks. Bars are mean IoU over the 200 scenes and the 40 pictures, with 95% bootstrap intervals over pictures. The grey bars are the controls that should fail:
a swapped concept (another object's name) and a random concept vector.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def bootstrap_interval(values, n=2000, seed=0):
    values = np.asarray(values)
    draws = np.random.default_rng(seed).choice(values, size=(n, len(values))).mean(1)
    return np.percentile(draws, [2.5, 97.5])


def per_image_ious(items, layers=None):
    """Per-picture IoU of each map family and control, so we can put intervals on the means."""
    use = list(range(24)) if layers is None else list(layers)
    rows = {k: [] for k in sd_result}
    for item in items:
        out = average_layer_maps(item["output"][use][:, None])[0]
        raw = average_layer_maps(item["raw"][use][:, None])[0]
        own = CONCEPTS.index(item["obj"])
        other = CONCEPTS.index(OBJECTS[(OBJECTS.index(item["obj"]) + 1) % len(OBJECTS)])
        heats = [out[:, own], raw[:, own], item["prompt"][use].mean(0)[:, 0], out[:, other], out[:, CONCEPTS.index("~random_a")]]
        for name, heat in zip(rows, heats):
            rows[name].append(segmentation_iou(map_to_mask(heat), item["truth"]))
    return rows


sd_rows = per_image_ious(singles)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
colors = ["tab:blue", "tab:orange", "tab:green", "tab:gray", "tab:gray"]
for ax, (title, values) in zip(axes, [("tiny DiT, exact masks (200 scenes)", None), ("Stable Diffusion 3.5 Medium, background subtraction (40 pictures)", sd_rows)]):
    names = list(sd_result)
    means = [tiny_result[k] for k in names] if values is None else [float(np.mean(values[k])) for k in names]
    ax.bar(range(5), means, color=colors)
    if values is not None:
        for i, k in enumerate(names):
            lo, hi = bootstrap_interval(values[k])
            ax.plot([i, i], [lo, hi], "k-", lw=1.5)
    ax.set_xticks(range(5), [k.replace(" (", "\n(").replace("'s ", "'s\n") for k in names], fontsize=8)
    ax.set(title=title, ylim=(0, 1))
axes[0].set_ylabel("mean IoU with the mask")
plt.tight_layout()
plt.show()
for name in names:
    lo, hi = bootstrap_interval(sd_rows[name])
    print(f"Stable Diffusion 3.5, {name:34s} IoU {np.mean(sd_rows[name]):.3f}  (95% interval {lo:.3f} to {hi:.3f})")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/signature.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

**Right, Stable Diffusion 3.5.** ConceptAttention's output-space map scores 0.49 (95% interval 0.41 to 0.57), the prompt's own attention 0.44 (0.36 to 0.51) and the key-space map 0.41 (0.33 to 0.50). The three overlap:
on 40 pictures output space is ahead by a little, and the concept map beats the prompt's attention on 60% of the pictures, which is not a decisive win.
The controls are clear: the swapped concept (another object's name) scores 0.24 and the random vector 0.04. So the map is about the concept (swapped is half as good), but not only about it: a wrong animal's name still lights up somewhat.

**Left, the tiny DiT.** The order is the reverse: the prompt's attention scores 0.73, the concept maps 0.12 and 0.16, and the swapped concept 0.38 beats the right one. The same function, the same hook, opposite verdicts.
Whether concept tokens find the object depends on a text stream that has learned to read the picture.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

Hooked onto Stable Diffusion 3.5 Medium, the concept stream leaves the pictures exactly as they were (the pixels are identical with and without the hook) and its output-space maps score 0.49 against background-subtraction masks, against 0.44 for the prompt's own attention and 0.41 for the key-space map;
a swapped concept scores 0.24 and a random concept 0.04.
That is a modest lead for output space, within the pictures' spread, and a result the tiny model reversed. What the concept stream can do that the prompt's attention cannot is read words that are in no prompt, which we try next.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

The concepts are just words, so we can ask about ones that are in no prompt. Draw one picture and name anything: the hook computes a map for each. Change `TRY_CONCEPTS` ("sky", "fur", "shadow", "grass", "metal", "eyes") or the prompt and see which of the concepts claim which patches.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TRY_PROMPT = "a photo of a dog sitting on grass under a blue sky"
TRY_CONCEPTS = ["dog", "grass", "sky", "fur", "shadow"]

state.close()
state = concept_attention_hook(pipe, TRY_CONCEPTS, list(range(24)))
tried = utils.run_sd35(pipe, state, [dict(prompt=TRY_PROMPT, seed=1, words=["dog"], obj="dog")], desc="try it")[0]
fig, axes = plt.subplots(1, len(TRY_CONCEPTS) + 1, figsize=(3 * (len(TRY_CONCEPTS) + 1), 3.3))
axes[0].imshow(tried["image"])
axes[0].set_title("the picture")
axes[0].axis("off")
for i, word in enumerate(TRY_CONCEPTS):
    sd_overlay(axes[i + 1], tried, tried["output"].mean(0)[:, i], f'"{word}"')
plt.tight_layout()
plt.show()
state.close()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/try_it.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Each concept claims its own region. "Dog" is on the dog's face and chest, "grass" on the field up to the horizon, and "sky" on the sky, with a hole where the dog's head and ears are. "Fur" and "shadow" are in no prompt, yet they get maps too, concentrated on the dog's body and legs.
The maps come from a softmax over the five concepts, so they compete: a patch that "dog" claims is a patch "grass" does not. Add or remove a concept and every map changes.
</details>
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
You've trained a diffusion transformer, read its attention against exact masks, and run ConceptAttention on Stable Diffusion 3.5. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one setting beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and a neighbouring interval earns half; a ranking earns one point for each pair of runs you order correctly. There are 16 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson.
In your runs: on the tiny DiT, the output-space map of the named colour has an IoU of 0.12 with the exact mask (key space 0.16, the prompt's own attention 0.73, a random concept 0.05),
and on 40 Stable Diffusion 3.5 pictures of one object, ConceptAttention (all 24 layers, 28 steps) scores 0.49, the prompt's own attention 0.44 and a swapped concept 0.24.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. The last three blocks &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 you scored the output-space map of the named colour on the tiny DiT, averaged over all six blocks.

**This question changes.** Which blocks you average.

```diff
- result = tiny_scores()
+ result = tiny_scores(layers=[3, 4, 5])  # the last three blocks only
```

**What is the output-space map's mean IoU (the same 200 scenes)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.25 | 0.25 to 0.35 | 0.35 to 0.5 | above 0.5 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Two objects &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 each picture held one object and you scored its name's map against the background-subtraction mask.

**This question changes.** The prompt names two objects. The mask is still background subtraction, now covering both; the prediction is the union of the two objects' thresholded maps.

```diff
- PROMPT = "a photo of a {} on a plain white background"
+ PROMPT = "a photo of a {} and a {} on a plain white background"
```

**What is the mean IoU over 20 two-object pictures (ten pairs, two seeds)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.25 | 0.25 to 0.35 | 0.35 to 0.45 | 0.45 to 0.55 | above 0.55 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Early, middle or late blocks? &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you averaged the output-space maps of all 24 joint blocks.

**This question changes.** The blocks: the first eight (**A**), the middle eight (**B**) or the last eight (**C**).

```diff
- scores = sd_scores(singles)
+ scores = sd_scores(singles, layers=range(0, 8))  # or range(8, 16), range(16, 24)
```

**Rank the three by the output-space map's mean IoU, lowest to highest**, writing runs as e.g. `C < B = A`, with `=` for two within 0.05 of each other.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Four sampling steps &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 3 you drew each picture with 28 sampling steps and averaged the maps over all of them.

**This question changes.** The number of steps.

```diff
- singles = utils.run_sd35(pipe, state, items, steps=28)
+ singles = utils.run_sd35(pipe, state, items, steps=4)  # same 40 prompts and seeds
```

**What is the output-space map's mean IoU (all 24 layers, the same 40 prompts and seeds)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.25 | 0.25 to 0.35 | 0.35 to 0.45 | 0.45 to 0.55 | above 0.55 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A cat, a dog and the background &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 3 you wrote the concepts "cat", "dog" and "background" among others, and softmaxed over all of them at every patch.

**This question changes.** We look only at the 5 cat pictures, and only at the patches inside the cat's mask. At each such patch we compare two of the concepts' maps (averaged over layers and steps): the "dog" concept and the "background" concept.

```diff
- heat = out[:, concepts.index("cat")]
+ share = (out[:, concepts.index("dog")] > out[:, concepts.index("background")])[truth].float().mean()
```

**On those patches, which concept's map is the larger more often: `dog` or `background`?**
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
    "Q3": "",  # e.g. "C < B = A", from lowest to highest
    "Q4": "",
    "Q5": "",  # "dog" or "background"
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
# ! TAGS: []

quiz = Quiz({
    "Q1": Interval("a", points=2),
    "Q2": Interval("e", points=3),
    "Q3": Ranking("C < B < A"),
    "Q4": Interval("c", points=4),
    "Q5": Word("dog", points=4, choices=("dog", "background")),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: the last three blocks</summary>


From the last three tiny blocks, the output-space map's mean IoU is **0.101**, against 0.122 from all six (200 scenes, seed 123).

**Answer: a.**

**The mental model.** Part 2 found that on the tiny model the output-space map does not find the named object: 0.12 from all six blocks, with a swapped concept scoring 0.38.
The per-layer curve showed 0.10, 0.01 and 0.02 for blocks 3, 4 and 5 taken one at a time, so there was no reason to expect the last blocks to rescue it. Choosing blocks doesn't fix a map that isn't about the named object.

If you chose b, you expected the last blocks to be a little better than the average; they are a little worse. If you chose c, d or e, you expected the method to work on this model.

</details>

<details>
<summary>Reveal - Q2: two objects</summary>


Over 20 two-object pictures (ten pairs, two seeds), the union of the two objects' maps scores **0.587** against the union mask, against 0.493 for one object.

**Answer: e.**

**The mental model.** Two things change, and we didn't separate them. The mask is larger (it covers both objects), and the prediction is a union of two maps. Part 3 showed a soft halo around each object's map, and a halo costs less overlap against a bigger mask.
Nothing in Part 3 suggested that a second object takes anything away from the first: the maps are normalised over concepts at each patch, not over objects.

If you chose a, b or c, you expected a second object to dilute the maps, as it would if the softmax over concepts split a patch between two objects. If you chose d, you expected two objects to score about what one does (0.49 is in d); they score more.

</details>

<details>
<summary>Reveal - Q3: early, middle or late blocks?</summary>


The output-space map's mean IoU is **0.605 for the first eight blocks (A), 0.327 for the middle eight (B) and 0.267 for the last eight (C)**, against 0.493 for all 24.

**Answer: C < B < A.**

**The mental model.** Layers are not interchangeable, and the average over all 24 is a compromise: it is worse than the first eight alone and better than the later ones.
In the tiny model one layer was best (layer 1) and the others added little; on Stable Diffusion the early blocks give the best maps. We didn't test why.
One candidate is that early blocks keep the image tokens close to where the patches are, before the picture's content has been mixed across the whole canvas.

The gaps are 0.28 and 0.06, and the second is wider than the 0.05 tolerance, so `C = B < A` isn't right. If you chose `B < C < A`, you got one pair wrong.
If you chose `A < B < C`, you expected later blocks to carry more meaning, which is the usual intuition about depth, but it isn't what these maps show.

</details>

<details>
<summary>Reveal - Q4: four sampling steps</summary>


With four sampling steps, the mean IoU is **0.417**, against 0.493 with 28 (the same 40 prompts and seeds).

**Answer: c.**

**The mental model.** The maps are averaged over the denoising steps, so four steps give four passes to average instead of 28, and the pictures are rougher. Part 3's pictures were drawn with 28 steps.
The map didn't collapse: the concept stream reads whatever picture is there, and presumably most of the layout is settled early (we didn't test that). Fewer, rougher passes cost about 0.08.

If you chose b or a, you expected the maps to need a full run of steps. If you chose d or e, you expected four steps to cost nothing.

</details>

<details>
<summary>Reveal - Q5: a cat, a dog and the background</summary>


On the five cat pictures, the "dog" map is larger than the "background" map on **99.5%** of the cat's patches (per picture: 1.00, 0.98, 1.00, 0.99, 1.00).

**Answer: dog.**

**The mental model.** The background concept is, by construction, what the object is not: its map is low on any object.
A wrong animal still rises on a cat, a sign that the concept maps carry a little class similarity, which is why Part 3's swapped control (a "dog" map on a cat picture) scored 0.24 and not 0.
The random concept scored 0.04. The question compares only two of the concepts, the wrong animal and the background; it doesn't say that "dog" is the winner among all eleven.

If you chose background, you expected a wrong concept to be as quiet on the cat as the background concept, but the background concept is the quietest of all there.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q3 is the cheapest: it reuses the 40 pictures you already drew and needs no new generation.

```python
for name, layers in {"first eight": range(0, 8), "middle eight": range(8, 16), "last eight": range(16, 24)}.items():
    print(name, sd_scores(singles, layers=layers)["ConceptAttention (output space)"])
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
# Q1: the last three blocks of the tiny DiT
q1_value = tiny_scores(layers=[3, 4, 5])["ConceptAttention (output space)"]
q1_base = tiny_result["ConceptAttention (output space)"]
print(f"Q1: output-space IoU from the last three tiny blocks {q1_value:.3f} (all six: {q1_base:.3f})")
state.close()
state = concept_attention_hook(pipe, CONCEPTS, list(range(24)))
# Q2: two objects per picture
PAIRS = [("cat", "apple"), ("dog", "banana"), ("horse", "teapot"), ("chair", "car"), ("cat", "teapot"), ("dog", "chair"), ("apple", "car"), ("banana", "horse"), ("cat", "car"), ("dog", "apple")]
two = utils.run_sd35(pipe, state, [dict(prompt=f"a photo of a {a} and a {b} on a plain white background", seed=s, words=[a, b], obj=a, obj2=b) for a, b in PAIRS for s in range(2)], desc="two objects")
q2_scores = []
for item in two:
    truth = sd_truth(item["image"])
    out = average_layer_maps(item["output"][:, None])[0]
    predicted = map_to_mask(out[:, CONCEPTS.index(item["obj"])]) | map_to_mask(out[:, CONCEPTS.index(item["obj2"])])
    q2_scores.append(segmentation_iou(predicted, truth))
q2_value = float(np.mean(q2_scores))
print(f"Q2: IoU of the union of two objects' maps {q2_value:.3f} over {len(two)} pictures")
# Q3: early, middle and late blocks (the pictures from Part 3)
q3_values = {letter: sd_scores(singles, layers=layers)["ConceptAttention (output space)"] for letter, layers in zip("ABC", (range(0, 8), range(8, 16), range(16, 24)))}
print("Q3: output-space IoU from blocks 0-7, 8-15 and 16-23:", {k: round(v, 3) for k, v in q3_values.items()})
# Q4: four sampling steps
four = utils.run_sd35(pipe, state, [dict(prompt=PROMPT.format(o), seed=s, words=[o], obj=o) for o in OBJECTS for s in range(5)], steps=4, desc="four steps")
for item in four:
    item["truth"] = sd_truth(item["image"])
q4_value = sd_scores(four)["ConceptAttention (output space)"]
print(f"Q4: output-space IoU with 4 sampling steps {q4_value:.3f} (28 steps: {sd_result['ConceptAttention (output space)']:.3f})")
# Q5: dog against background on the patches of the cat
shares = []
for item in singles:
    if item["obj"] != "cat":
        continue
    out = average_layer_maps(item["output"][:, None])[0]
    shares.append((out[:, CONCEPTS.index("dog")] > out[:, CONCEPTS.index("background")])[item["truth"].reshape(-1)].float().mean().item())
q5_value = float(np.mean(shares))
print(f"Q5: on the cat's patches the dog map beats the background map on {q5_value:.1%} of them (per picture: {[round(s, 2) for s in shares]})")
print(f"key runs took {time.perf_counter() - started:.0f} s")
utils.plot_quiz_runs(
    q1={"all 6 blocks": q1_base, "last 3": q1_value},
    q2={"one object": sd_result["ConceptAttention (output space)"], "two objects": q2_value},
    q3={"first 8": q3_values["A"], "middle 8": q3_values["B"], "last 8": q3_values["C"]},
    q4={"28 steps": sd_result["ConceptAttention (output space)"], "4 steps": q4_value},
    q5={"dog > background": q5_value, "background > dog": 1 - q5_value},
)
# The written key must match what these runs produced.
EDGES = {"Q1": [0.15, 0.25, 0.35, 0.5], "Q2": [0.25, 0.35, 0.45, 0.55], "Q4": [0.25, 0.35, 0.45, 0.55]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert Ranking.from_values(q3_values, eps=0.05).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3_values, eps=0.05).key_text}"
assert quiz.questions["Q5"].key == ("dog" if q5_value > 0.5 else "background"), f"Q5: the key says {quiz.questions['Q5'].key}, the runs say {q5_value:.2f}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
if t.cuda.is_available():
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")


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
<details>
<summary>Help - how should I read this figure?</summary>

One panel per question; grey is the lesson's own value and blue the quiz run. **Q1:** the tiny DiT's output-space IoU from all six blocks and from the last three (0.12 and 0.10).
**Q2:** Stable Diffusion's IoU on one-object pictures (against the object's mask) and on two-object pictures (the union of two maps against the union of two objects: 0.49 and 0.59).
**Q3:** the IoU from the first, middle and last eight blocks (0.61, 0.33 and 0.27). **Q4:** the IoU with 28 sampling steps and with four (0.49 and 0.42). **Q5:** on the cat's patches, the share where the dog map is the larger and where the background map is (0.99 and 0.01).

</details>

## What this quiz tested

- **A weak method stays weak whichever blocks you pick** (Q1): on the tiny model, the last three blocks are no better than all six.
- **Two objects didn't hurt** (Q2): the union of two maps scored higher than one map did (we changed the mask too, and a bigger mask is easier to overlap).
- **Blocks differ a lot on the pretrained model** (Q3): the first eight blocks give the best output-space maps and the last eight the worst; averaging all 24 sits between.
- **Fewer steps cost a little** (Q4): four steps give a rougher picture and a map that is worse by about 0.08, not a collapse.
- **Concept maps carry class similarity** (Q5): on a cat, the "dog" concept's map beats the background concept's on nearly every patch, which is why the swapped control isn't at zero.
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
## What have we learned?

You built a diffusion transformer from patch tokens up: patchify, adaLN-Zero, a joint attention over image and text tokens and a flow-matching trainer, and drew coloured shapes with it.
You added a read-only stream of concept tokens, checked bit for bit that it cannot change the picture, and built output-space and key-space maps.
On the tiny model they didn't work: the output-space map scored 0.12 against the exact mask, the key-space map 0.16, the prompt's own attention 0.73, and a swapped concept beat the right one, so the controls told us the maps were about objects, not about names.
On Stable Diffusion 3.5 Medium, hooked without editing the library, the output-space map scored 0.49 against background-subtraction masks, a little ahead of the prompt's own attention (0.44) and the key-space map (0.41), with a swapped concept at 0.24 and a random one at 0.04.
The quiz then asked what changes with the blocks you read (the first eight are best), two objects, four sampling steps and which concept claims a cat's patches (the dog does).

## What this lesson doesn't show

- **That background subtraction finds the objects.** A mask made by subtraction includes shadows and the surface an object sits on, and drops parts of an object that are close to the background's colour (a white chest on a white background).
  It is a proxy, and a segmentation model such as SAM would give better masks, at the cost of a download and errors of its own.
- **That the tiny model's failure is the method's.** We trained one tiny network for a few minutes, on two words, and read it at one noise level. Its text stream never had a reason to read the picture; a model trained differently may behave differently.
- **Anything about other models.** We tested one pretrained transformer (Stable Diffusion 3.5 Medium at 512 pixels, without T5) on eight objects. Models with cross-attention only, such as PixArt and SANA, have no joint attention to hook;
  FLUX and Stable Diffusion XL are larger targets we did not run.
- **That output space is better than key space in general.** On the pretrained model it was, here; on the tiny one it wasn't.

## Further investigations

1. **Zero-shot segmentation on a labelled set.** The paper scores ConceptAttention on ImageNet-Segmentation. Take 50 labelled images, noise them to a middle time, run the hook on them (no generation), and compare with the prompt's own attention.
2. **Why do early blocks do best?** Per-layer IoU on Stable Diffusion 3.5 is not flat. Is the early-block map more local, and does the heads' attention pattern explain it? Look at single heads.
3. **A different readout.** We threshold at half of the map's maximum. Try the paper's other options (a fixed threshold, the arg-max over concepts) and see how much the ranking of methods depends on the rule.
4. **Make the tiny model's text stream read.** Add a loss that asks the text tokens to say which colour and shape are in the picture when the prompt is dropped. Does ConceptAttention on the tiny model improve?
5. **Concepts that are not objects.** In "Try it yourself", compare "fur" with "cat" on the picture: where do the maps differ, and is a part a different concept from the whole?

## Reading

- [ConceptAttention: Diffusion Transformers Learn Highly Interpretable Features](https://arxiv.org/abs/2502.04320) (Helbling et al.): the method, with output-space against cross-attention maps and the ImageNet-Segmentation benchmark.
- [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748) (Peebles and Xie): the DiT and adaLN-Zero.
- [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206) (Esser et al.): the MM-DiT and flow matching behind Stable Diffusion 3.
- [SANA: Efficient High-Resolution Image Synthesis with Linear Diffusion Transformers](https://arxiv.org/abs/2410.07427) (Xie et al.): a diffusion transformer whose text enters by cross-attention, where the output-space trick we used is not defined and only the ordinary map exists.
- Previous: [13.1] read a UNet's cross-attention against ground truth; the maps here are its successor for transformers.
'''
