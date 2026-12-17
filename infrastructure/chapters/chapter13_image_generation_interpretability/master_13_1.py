# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Diffusion from scratch", "icon": "1-circle-fill", "subtitle": "(28%)"},
    {"title": "Attention against ground truth", "icon": "2-circle-fill", "subtitle": "(18%)"},
    {"title": "DAAM on Stable Diffusion", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Correlation versus cause", "icon": "4-circle-fill", "subtitle": "(12%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(17%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [13.1] Diffusion Models and Cross-Attention Attribution
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-13-1.png" width="350">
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
Ask Stable Diffusion for "a red ball next to a blue cube, flat vector illustration, plain white background", and a picture appears. Somewhere inside the network the word "red" had to find its way to the pixels of the ball.
Cross-attention is where that happens: at every layer and every denoising step, each pixel looks at each word of the prompt, and averaging those looks over the whole run gives every word a heat map over the image.
For a colour word the map lands on the object: across 40 generated images, the map of a colour word overlaps the pixels of that colour with an intersection over union of 0.44,
against 0.32 for the word "a" and 0.20 when we deal the maps out to the wrong images.
That is the lesson's signature result, a figure of **IoU against ground truth with its controls**, and the figure's right-hand side is hard to read without its left-hand side, so we begin by building the thing the maps come from.

<img src="media/diffusion_opener.png" width="1000">

We study two models. The first is a **toy that you train yourself**: a tiny text-conditioned diffusion model on 32 × 32 pictures of coloured shapes, small enough to train in two minutes, with cross-attention to two words (a colour and a shape).
Because we draw the scenes, we know exactly where every object is, so we can ask whether the attention for "red" is on the red object without guessing. The second is **Stable Diffusion 1.5**
(`stable-diffusion-v1-5/stable-diffusion-v1-5`), a real model where we don't have such masks and use the pixels of each named colour as a stand-in.
The toy lets us debug the method; it doesn't tell us what Stable Diffusion does.

In this section you will:

- noise images with the forward process, and see why the network only has to predict the noise;
- train a tiny text-conditioned diffusion model and sample from it with DDPM and DDIM;
- read its cross-attention and check it against the true object masks, with controls that should fail;
- capture Stable Diffusion's cross-attention over every layer and step, and build DAAM heat maps for each word;
- test the heat maps against function-word, shuffled-map and null-prompt controls, then remove words and see what changes.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [0.2] CNNs & ResNets, [1.1] Transformers from Scratch and [12.1] CLIP and SigLIP from Scratch (for the text encoder).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
If autoencoders are new to you, [0.5.1] VAEs explains the compressed latent space that Stable Diffusion denoises in. You can skip it: Part 1 trains in pixel space.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Diffusion from scratch

You'll noise an image with the forward process, write the loss that trains a denoiser, write the cross-attention block that lets a text prompt steer it, and sample from the model you trained with DDPM and DDIM.

> ##### Learning Objectives
>
> - Implement the noising step and the noise-prediction loss, and understand why predicting the noise is enough
> - Implement cross-attention from image pixels to text tokens
> - Implement DDPM and DDIM sampling and compare 1,000 steps with 10

### 2️⃣ Attention against ground truth

You'll record the toy's attention at every layer and step, turn it into a heat map per word, and score it against the true object with intersection over union.

> ##### Learning Objectives
>
> - Capture cross-attention during sampling and aggregate it over steps and layers
> - Implement intersection over union for a thresholded heat map
> - Compare the named object's score with controls: a map from the wrong image, a random region of the same size, the start token and the other object

### 3️⃣ DAAM on Stable Diffusion

You'll read the cross-attention of the real model, build a heat map for every word of a prompt, and score it against the colour of the object it names.

> ##### Learning Objectives
>
> - Build per-word DAAM heat maps from Stable Diffusion's 16 cross-attention layers and 20 denoising steps
> - Implement colour masks as a stand-in segmentation
> - Compare colour words, object words, a function word, shuffled maps and a null prompt on 40 images

### 4️⃣ Correlation versus cause

You'll remove words from the prompt, regenerate with the same seed, and measure what changes in the picture, to see whether a map that points at an object is also a map that controls it.

> ##### Learning Objectives
>
> - Edit a prompt and measure the change in colour area against a function-word edit
> - Explain why attention is evidence about where a word acts, not proof that it does

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened.

> ##### Learning Objectives
>
> - Predict how attention overlap and token removal change when you train less, aggregate fewer steps, use other blocks, change the guidance or add an object
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Read what we learned and what this lesson doesn't show, and pick a further investigation.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The tests for every exercise run on a CPU in seconds. Training the toy in Part 1 needs a CUDA GPU (about two minutes there, hours on a CPU), and so does Stable Diffusion 1.5 in half precision in Parts 3 and 4 and the quiz, which needs about 6 GB of GPU memory.
A full run, quiz included, took 9 minutes 16 seconds on an NVIDIA RTX 5090 Laptop GPU, with a peak of 2.8 GiB of GPU memory, so a GPU with 8 GB is enough.
The first run downloads the pinned Stable Diffusion checkpoint (about 2.2 GB in half precision). Treat the difficulty ratings and time estimates as relative: try each exercise yourself, use the help when stuck, and read the solution when you would learn more by moving on.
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
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython import get_ipython
from IPython.display import display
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
from chapter13_image_generation_interpretability.exercises.part1_diffusion_cross_attention import (
    tests,
    utils,
)

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    t.backends.cudnn.deterministic = True  # the same seed gives the same trained model


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Diffusion from scratch
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Noising an image: the intuition

A diffusion model is trained on one simple game. Take a clean image $x_0$, mix in a controlled amount of Gaussian noise $\epsilon$, and ask a network which noise was added. At step $t = 0$ nothing has been added, and by the last step the picture is static.
The mix at step $t$ is set by one number, $\bar\alpha_t$ ("alpha bar"), the share of the original signal that is left:

$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \epsilon\sim\mathcal N(0, I).$$

With $\bar\alpha_t = 0.64$ the image is $0.8$ of the original plus $0.6$ of noise; with $\bar\alpha_t = 0.04$ it is $0.2$ of the picture and $0.98$ of noise. The square roots make the squared weights add to one, so a unit-variance image stays unit-variance at every step.
And $\bar\alpha_t$ is a running product: each step keeps a share $\alpha_s = 1-\beta_s$ of what was left, so $\bar\alpha_t = \alpha_1\alpha_2\cdots\alpha_t$ with a small noise rate $\beta_s$ that grows from $10^{-4}$ to $0.02$ over $T = 1000$ steps.
The trap is the edge: step $0$ means *no* noise, so we keep $\bar\alpha_0 = 1$ and number the real steps $1\ldots T$.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build the noise schedule

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Complete `make_schedule(T, beta_start, beta_end)`. It returns a dictionary with `betas` (`T` values rising linearly from `beta_start` to `beta_end`), `alphas` $=1-\beta$, `alpha_bar` with `T + 1` entries (a leading $1$ for step $0$, then the running product of the alphas), and `T` itself, which the training loss and the samplers read.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_schedule(T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> dict:
    """The noise schedule: betas [T], alphas [T] and alpha_bar [T + 1] (alpha_bar[0] = 1 means 'no noise yet')."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    betas = t.linspace(beta_start, beta_end, T)
    alphas = 1 - betas
    alpha_bar = t.cat([t.ones(1), t.cumprod(alphas, dim=0)])
    return {"betas": betas, "alphas": alphas, "alpha_bar": alpha_bar, "T": T}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_make_schedule(make_schedule)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.cumprod(alphas, dim=0)` is the running product. Put a `t.ones(1)` in front with `t.cat`: then `alpha_bar[t]` is the share of signal at step `t`, for `t = 0, 1, ..., T`.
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
### Exercise - add noise to an image

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Complete `q_sample(x0, t, noise, alpha_bar)`: given clean images `x0` of shape `[batch, 3, H, W]`, integer steps `t` of shape `[batch]` (each image gets its own step), noise of the same shape as `x0` and the `alpha_bar` array, return $x_t$ from the formula above.

The test checks that step $0$ returns the image unchanged, that the output matches the formula, and that the variance of unit-variance data stays one.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def q_sample(x0: t.Tensor, t: t.Tensor, noise: t.Tensor, alpha_bar: t.Tensor) -> t.Tensor:
    """Noise images x0 [batch, 3, H, W] to the integer steps t [batch]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    a = alpha_bar[t].view(-1, 1, 1, 1)
    return a.sqrt() * x0 + (1 - a).sqrt() * noise
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_q_sample(q_sample, make_schedule)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`alpha_bar[t]` picks one number per image, shape `[batch]`. Reshape it with `.view(-1, 1, 1, 1)` so it broadcasts over the channel and pixel axes.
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
Here is one scene from the data we'll train on (the next section explains it) noised to six steps, using your `q_sample`. By step 250 the shapes are hard to see, and by step 1000 nothing is left.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    schedule = make_schedule(1000)
    scene, _, _, _ = utils.make_scenes(1, t.Generator().manual_seed(11))
    steps = [0, 100, 250, 500, 750, 1000]
    noise = t.randn(1, 3, 32, 32, generator=t.Generator().manual_seed(0))
    noised = t.cat([q_sample(scene, t.tensor([s]), noise, schedule["alpha_bar"]) for s in steps])
    fig = utils.show_grid(noised, [f"t = {s}\nsignal {schedule['alpha_bar'][s].sqrt():.2f}" for s in steps], columns=6, scale=2.0, title="One scene, noised")
    plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_noising.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why predict the noise?

The network never sees $x_0$ during sampling, only $x_t$ and the step. If it can name the noise $\epsilon$ inside $x_t$, it can name the picture too: rearranging the formula, $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$.
So the training objective is the plain mean-squared error between the noise we added and the noise the network guesses, for a random step each time.
A network that always answers "zero" scores about 1, the variance of the noise; everything below that is the network telling the picture apart from the static.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the noise-prediction loss

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Complete `diffusion_loss(model, x0, colour, shape, schedule, generator)`.
Draw one integer step per image uniformly from $1\ldots T$ and Gaussian noise with `generator`, noise the images with your `q_sample`, run `model(x_t, t, colour, shape)` and return the mean-squared error against the noise (a scalar).

The test uses a "perfect" model that can see $x_0$: it must get zero loss. It also checks that predicting zero gives about 1, and that the steps you draw cover $1\ldots T$ and never $0$.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def diffusion_loss(model, x0: t.Tensor, colour: t.Tensor, shape: t.Tensor, schedule: dict, generator: t.Generator | None = None) -> t.Tensor:
    """Mean-squared error between the noise added to x0 at a random step and the model's guess of it."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    steps = t.randint(1, schedule["T"] + 1, (x0.shape[0],), device=x0.device, generator=generator)
    noise = t.randn(x0.shape, device=x0.device, generator=generator)
    x_t = q_sample(x0, steps, noise, schedule["alpha_bar"].to(x0.device))
    return F.mse_loss(model(x_t, steps, colour, shape), noise)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_diffusion_loss(diffusion_loss, make_schedule)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.randint(1, T + 1, (batch,), generator=generator)` draws integers from 1 to `T`. Pass the same `generator` to `t.randn`, and move the schedule's `alpha_bar` to the images' device with `.to(x0.device)`. The loss is the mean of the squared differences: `F.mse_loss`.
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
## Cross-attention: letting words steer pixels

The denoiser is a UNet, and we want a prompt to steer it. We use **cross-attention**. Self-attention (as in [1.1]) lets every position look at every other position of the same sequence. Cross-attention lets the *pixels* look at the *words*:

- every pixel of a feature map is a **query**, made from the image features;
- every word of the prompt gives a **key** and a **value**, made from the word's embedding;
- a pixel's attention is a softmax over the words, and its output is the attention-weighted mix of the words' values.

So for each pixel, the attention weights answer "which words matter to me here?". They sum to one over the words, and they are exactly what the rest of this lesson reads. With multiple heads, each head does this on its own slice of the channels and the outputs are concatenated.

$$\text{out} = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_\text{head}}}\right)V,\qquad Q\in\mathbb R^{\text{pixels}\times d},\; K,V\in\mathbb R^{\text{words}\times d}.$$

Our toy prompt has three "words" per picture: a learned **start token**, the colour and the shape. The start token plays the part of Stable Diffusion's start-of-text token, a place for attention to go when no word is relevant.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - cross-attention

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Complete `CrossAttention`. It has four linear layers we've named for you: `to_q` (from pixels), `to_k` and `to_v` (from words) and `to_out`. In `forward(x, text)`, `x` is `[batch, pixels, dim]` and `text` is `[batch, words, text_dim]`.

1. Project, then split the channels into `heads` slices: queries `[batch, heads, pixels, head_dim]`, keys and values `[batch, heads, words, head_dim]`.
2. Take scores $QK^\top/\sqrt{d_\text{head}}$ and a softmax **over the words**.
3. **Store the attention probabilities in `self.attn`**, detached, shape `[batch, heads, pixels, words]`. We'll read them in Part 2.
4. Mix the values with the probabilities, merge the heads and apply `to_out`.

The test compares your output with `F.scaled_dot_product_attention`, and checks that your stored attention sums to 1 over the words.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class CrossAttention(nn.Module):
    def __init__(self, dim: int, text_dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(text_dim, dim, bias=False)
        self.to_v = nn.Linear(text_dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.attn = None  # filled in by forward: the attention probabilities, kept for Part 2

    def forward(self, x: t.Tensor, text: t.Tensor) -> t.Tensor:
        """x: [batch, pixels, dim] (queries), text: [batch, words, text_dim] (keys and values) -> [batch, pixels, dim]."""
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        batch, pixels, dim = x.shape
        words = text.shape[1]
        head_dim = dim // self.heads
        q = self.to_q(x).view(batch, pixels, self.heads, head_dim).transpose(1, 2)
        k = self.to_k(text).view(batch, words, self.heads, head_dim).transpose(1, 2)
        v = self.to_v(text).view(batch, words, self.heads, head_dim).transpose(1, 2)
        probs = (q @ k.transpose(-1, -2) / math.sqrt(head_dim)).softmax(dim=-1)  # [batch, heads, pixels, words]
        self.attn = probs.detach()
        mixed = (probs @ v).transpose(1, 2).reshape(batch, pixels, dim)
        return self.to_out(mixed)
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_cross_attention(CrossAttention)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

After `self.to_q(x)` (shape `[batch, pixels, dim]`), `.view(batch, pixels, heads, head_dim).transpose(1, 2)` gives `[batch, heads, pixels, head_dim]`. Do the same for keys and values with `words` in place of `pixels`.
The softmax runs over the last axis of `q @ k.transpose(-1, -2)`, which is the words. A softmax over the pixel axis is the most common bug: your output would still have the right shape.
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
## The toy: coloured shapes with an unmentioned grey neighbour

Every training picture is 32 × 32 and holds **two** objects, one on the left and one on the right (the named one on either side), the *named* one a circle, a square or a triangle in red, green, blue or yellow, and the other a **grey** shape, the *distractor*.
The prompt names only the coloured one: its colour and its shape ("blue triangle"). The distractor never depends on the prompt: its shape is random and it is always grey.
The model has to learn that the words describe one object, and draw the grey one anyway. That makes the attention question sharp: if "blue" matters at the blue triangle's pixels, its heat map should sit there, and not on the grey object.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    scenes, masks, colour_ids, shape_ids = utils.make_scenes(16, t.Generator().manual_seed(1))
    names = [f"{utils.COLOUR_NAMES[c]} {utils.SHAPE_NAMES[s]}" for c, s in zip(colour_ids, shape_ids)]
    utils.show_grid(scenes, names, columns=8, title="Training scenes (the prompt names the coloured object; the grey one is a distractor)")
    plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_scenes.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - train the tiny diffusion model

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Complete `train_tiny_ddpm(model, schedule, steps, batch_size, lr, seed, progress)`. Each step:

1. draw a batch of scenes with `utils.make_scenes(batch_size, generator, device)`, which returns `images, masks, colour, shape`;
2. replace the prompt by the "no word" ids for a random 10% of the batch, **both words together** (`utils.NULL_COLOUR` and `utils.NULL_SHAPE`): this teaches the model what it draws with no prompt, which sampling will need for guidance;
3. compute your `diffusion_loss`, back-propagate, and take an AdamW step.

We've written the learning-rate schedule (a short warm-up, at most 200 steps, then a cosine decay to zero) for you. Return the list of per-step losses as floats. The test trains a one-layer stand-in for 60 steps, so you can run it in a second.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_tiny_ddpm(
    model, schedule: dict, steps: int, batch_size: int = 128, lr: float = 1e-3, seed: int = 0, progress: bool = False
) -> list[float]:
    """Train `model` on freshly drawn scenes; return the loss at every step."""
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
        images, _, colour, shape = utils.make_scenes(batch_size, generator, device)
        drop = t.rand(batch_size, device=device, generator=generator) < 0.1
        colour = t.where(drop, utils.NULL_COLOUR, colour)
        shape = t.where(drop, utils.NULL_SHAPE, shape)
        loss = diffusion_loss(model, images, colour, shape, schedule, generator)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
        # END SOLUTION
    return losses


# HIDE
if MAIN:
    tests.test_train_tiny_ddpm(train_tiny_ddpm, make_schedule)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.where(drop, utils.NULL_COLOUR, colour)` swaps the colour ids for the "no word" id wherever `drop` is true; use the same `drop` mask for the shapes. Don't forget `optimiser.zero_grad()` before `loss.backward()`.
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
Now train it. The model has 1.4 million parameters, and 8,000 steps of batch 128 take about two minutes on a GPU (120 seconds on ours). The loss starts near 1 (guessing zero) and ends near 0.004.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TRAIN_STEPS = 8000

t.manual_seed(0)
schedule = make_schedule(1000)
tiny = utils.TinyUNet(CrossAttention).to(device)
started = time.perf_counter()
losses = train_tiny_ddpm(tiny, schedule, steps=TRAIN_STEPS, batch_size=128, lr=1e-3, seed=0, progress=True)
tiny.eval()
print(f"{sum(p.numel() for p in tiny.parameters()) / 1e6:.2f}M parameters, {TRAIN_STEPS} steps in {time.perf_counter() - started:.0f} s")
print(f"mean loss over the first 50 steps {np.mean(losses[:50]):.3f}, over the last 500 {np.mean(losses[-500:]):.4f}")
fig, ax = plt.subplots(figsize=(7, 3.5))
smooth = np.convolve(losses, np.ones(50) / 50, mode="valid")
ax.plot(smooth)
ax.set(yscale="log", xlabel="training step", ylabel="noise-prediction loss (50-step mean)", title="Training the tiny diffusion model")
ax.axhline(1.0, color="gray", ls=":", label="predicting zero noise")
ax.legend()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_training_loss.png" width="600">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Sampling: from static back to a picture

To draw a picture we start from pure noise $x_T$ and walk back. Two samplers do it with the same network:

**DDPM** (the ancestral sampler) undoes one noising step at a time. Given the model's noise estimate $\hat\epsilon$, the mean of the previous image is
$\mu = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\hat\epsilon\right)$, and we add fresh noise of variance $\tilde\beta_t = \beta_t\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}$, except at the last step $t=1$. It needs all $T=1000$ steps.

**DDIM** (with no added noise, $\eta=0$) first guesses the clean image, $\hat x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\hat\epsilon)/\sqrt{\bar\alpha_t}$ (clipped to $[-1,1]$), and then jumps straight to *any* earlier step $t'$ by re-noising that guess with the same $\hat\epsilon$:
$x_{t'} = \sqrt{\bar\alpha_{t'}}\,\hat x_0 + \sqrt{1-\bar\alpha_{t'}}\,\hat\epsilon$. Nothing random happens after the first draw, so the same starting noise always gives the same picture, and a handful of well-spaced jumps can replace a thousand steps.

**Guidance.** We trained with the prompt dropped 10% of the time, so the model also knows how to draw with no prompt. Classifier-free guidance runs both and pushes the answer away from the "no prompt" one:
$\hat\epsilon = \hat\epsilon_\text{none} + w\,(\hat\epsilon_\text{prompt} - \hat\epsilon_\text{none})$. We've written that part for you.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def predict_noise(model, x: t.Tensor, steps: t.Tensor, colour: t.Tensor, shape: t.Tensor, guidance: float) -> t.Tensor:
    """The model's noise estimate with classifier-free guidance. The prompt and 'no word' branches run as one doubled batch (prompt first)."""
    if guidance == 1.0:
        return model(x, steps, colour, shape)
    n = x.shape[0]
    out = model(
        t.cat([x, x]),
        t.cat([steps, steps]),
        t.cat([colour, t.full_like(colour, utils.NULL_COLOUR)]),
        t.cat([shape, t.full_like(shape, utils.NULL_SHAPE)]),
    )
    prompt_branch, no_prompt_branch = out[:n], out[n:]
    return no_prompt_branch + guidance * (prompt_branch - no_prompt_branch)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - DDPM sampling

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Complete `ddpm_sample(model, colour, shape, schedule, guidance, generator)`. Start from `x = randn(batch, 3, 32, 32)` drawn with `generator` (on the same device as `colour`). For $t = T, T-1, \ldots, 1$:

1. $\hat\epsilon$ = `predict_noise(model, x, steps, colour, shape, guidance)`, with `steps` a tensor holding `t` for every image;
2. $\mu$ as above, and if $t>1$ add $\sqrt{\tilde\beta_t}$ times fresh noise from `generator`; at $t=1$ return the mean without noise.

Index carefully: `betas` and `alphas` have `T` entries (entry `t - 1` belongs to step `t`), while `alpha_bar` has `T + 1` (entry `t` belongs to step `t`). Return the image clamped to $[-1, 1]$.

The test uses a model that is *exactly right for a dataset with one image*. For such a model the reverse chain must land on that image.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def ddpm_sample(model, colour: t.Tensor, shape: t.Tensor, schedule: dict, guidance: float = 3.0, generator: t.Generator | None = None) -> t.Tensor:
    """Ancestral sampling: all T steps, with fresh noise at every step but the last."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    dev = colour.device
    betas, alphas, alpha_bar = (schedule[k].to(dev) for k in ("betas", "alphas", "alpha_bar"))
    x = t.randn(colour.shape[0], 3, utils.IMAGE_SIZE, utils.IMAGE_SIZE, device=dev, generator=generator)
    for step in range(schedule["T"], 0, -1):
        steps = t.full((x.shape[0],), step, device=dev)
        eps = predict_noise(model, x, steps, colour, shape, guidance)
        mean = (x - betas[step - 1] / (1 - alpha_bar[step]).sqrt() * eps) / alphas[step - 1].sqrt()
        if step > 1:
            variance = betas[step - 1] * (1 - alpha_bar[step - 1]) / (1 - alpha_bar[step])
            mean = mean + variance.sqrt() * t.randn(x.shape, device=dev, generator=generator)
        x = mean
    return x.clamp(-1, 1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ddpm_sample(ddpm_sample, make_schedule)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Step `t` uses `betas[t - 1]`, `alphas[t - 1]`, `alpha_bar[t]` and `alpha_bar[t - 1]`. Draw the starting noise first, then the noise for each step from the same generator, in order. If your test lands near the image but not on it, check the variance: it is $\tilde\beta_t$, not $\beta_t$.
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
### Exercise - DDIM sampling

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Complete `ddim_sample(model, colour, shape, schedule, steps, guidance, generator, callback)`. Use `steps` evenly spaced timesteps from $T$ down to $0$ (`t.linspace(T, 0, steps + 1).round().long()`), and for each consecutive pair $(t, t')$:

1. $\hat\epsilon$ from `predict_noise`, then `callback(i, t)` if there is one (`i` counts from 0); we'll use it in Part 2 to read the attention after each model call;
2. $\hat x_0$ clipped to $[-1, 1]$, then $x_{t'}$.

Return the final image, clamped. Nothing but the starting noise may be random. The test checks that your sampler reproduces the one-image dataset with 10 *and* 50 steps, and that two runs with the same seed agree even when the global random state differs.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def ddim_sample(
    model, colour: t.Tensor, shape: t.Tensor, schedule: dict, steps: int = 10, guidance: float = 3.0,
    generator: t.Generator | None = None, callback=None,
) -> t.Tensor:
    """Deterministic DDIM (eta = 0) with `steps` jumps from T to 0."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    dev = colour.device
    alpha_bar = schedule["alpha_bar"].to(dev)
    timesteps = t.linspace(schedule["T"], 0, steps + 1).round().long().tolist()
    x = t.randn(colour.shape[0], 3, utils.IMAGE_SIZE, utils.IMAGE_SIZE, device=dev, generator=generator)
    for i, (now, nxt) in enumerate(zip(timesteps[:-1], timesteps[1:])):
        eps = predict_noise(model, x, t.full((x.shape[0],), now, device=dev), colour, shape, guidance)
        if callback is not None:
            callback(i, now)
        x0_guess = ((x - (1 - alpha_bar[now]).sqrt() * eps) / alpha_bar[now].sqrt()).clamp(-1, 1)
        x = alpha_bar[nxt].sqrt() * x0_guess + (1 - alpha_bar[nxt]).sqrt() * eps
    return x.clamp(-1, 1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ddim_sample(ddim_sample, make_schedule)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`timesteps` is a list like `[1000, 900, ..., 100, 0]`. At the last jump `nxt = 0`, and `alpha_bar[0] = 1`: the "re-noised" image is exactly the clean guess. `callback(i, now)` goes right after the model call, so that anything the model stored during that call is still there.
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
**Make a prediction first:** we'll draw the same 24 prompts (every colour and shape, twice) three ways: DDPM with all 1,000 steps, DDIM with 50 steps and DDIM with 10. The check is whether the prompted colour appears as a solid shape in the picture.
Will 10 DDIM steps still give clean shapes, or will they look like a worse version of the 1,000-step pictures? And will the 1,000-step sampler give the highest rate of prompted colours?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

colour = (t.arange(24) % 4).to(device)
shape = ((t.arange(24) // 4) % 3).to(device)
drawn, seconds = {}, {}
for label, sampler in {
    "DDPM, 1000 steps": lambda g: ddpm_sample(tiny, colour, shape, schedule, 3.0, g),
    "DDIM, 50 steps": lambda g: ddim_sample(tiny, colour, shape, schedule, 50, 3.0, g),
    "DDIM, 10 steps": lambda g: ddim_sample(tiny, colour, shape, schedule, 10, 3.0, g),
}.items():
    started = time.perf_counter()
    drawn[label] = sampler(t.Generator(device=device).manual_seed(7))
    seconds[label] = time.perf_counter() - started
utils.plot_sampler_comparison(drawn, colour, shape)
plt.show()
rows = []
for label, images in drawn.items():
    present = utils.palette_pixels(images, colour).sum((1, 2)) >= 20
    rows.append({"sampler": label, "model calls": {"DDPM, 1000 steps": 1000, "DDIM, 50 steps": 50, "DDIM, 10 steps": 10}[label], "seconds": round(seconds[label], 1), "prompted colour present": f"{present.float().mean():.0%}"})
display(pd.DataFrame(rows))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tiny_samplers.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>


With 1,000 DDPM steps, all 24 pictures show the prompted colour as a crisp shape, and the batch took 2.2 seconds.
With 10 DDIM steps the prompted colour is also in all 24 pictures (100%), in a few hundredths of a second. The shapes are blotchier at the edges and the grey distractor is sometimes fuzzy, but they survive.
So 10 steps are enough here, and the 1,000-step sampler isn't ahead on this check.

The surprise is the middle row. DDIM with **50** steps loses the prompted colour in most pictures (it is present in only 42%), and the shapes turn into grey blobs: more steps made this deterministic sampler worse, not better. We haven't explained that.
It isn't the sampler's arithmetic, because your test passed for 10 and 50 steps with a perfect denoiser.
One guess is that this small model's noise estimates are least accurate at low noise levels, where 50 steps spend most of their calls, and a sampler with no fresh noise has no way to wash an error out.
That's a guess we didn't test; it is the first of the Bonus questions.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

You built the forward process, the noise-prediction loss and the cross-attention block, trained a tiny conditional model of your own, and drew from it with two samplers.
The noising step and the loss are all training needs; DDPM and DDIM are two ways of reading the same trained network, and DDIM's deterministic jumps trade a little accuracy for a hundredfold fewer model calls.
The cross-attention you wrote kept its probabilities in `self.attn`. Part 2 reads them.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Attention against ground truth
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The model we just trained attends from pixels to three words at five places in the network: three attention layers in the 8 × 8 middle and the layers either side of it at 16 × 16 (`attn_down2`, `attn_down3`, `attn_mid`, `attn_up3`, `attn_up2`), and it does so at every denoising step.
Each time it computes a `[batch, tokens, height, width]` picture of "how much did each pixel attend to this word". Reading them is a matter of recording them as the sampler runs.

## Recording the attention

Your `CrossAttention` saved its probabilities in `self.attn` on every call. The UNet's `cross_attention_layers()` returns the five modules by name. After each model call of a DDIM run, we read all five.
When guidance is on, the model runs a doubled batch, and the first half is the prompt branch. That is the half we want: the "no prompt" half is what the model attends to when it hears nothing.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - capture the attention while sampling

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Complete `capture_cross_attention(model, colour, shape, schedule, steps, guidance, generator)`.
It runs your `ddim_sample` with a `callback` that, after each model call, stores for every layer the **prompt branch** of the layer's `.attn`: average over heads, then reshape the pixel axis into a square, giving a `[batch, 3, h, h]` tensor (tokens first:
`start`, `colour`, `shape`).

Return `images, maps` where `maps` is a dictionary keyed by `(step, layer_name)` with `step` counting from 0, one entry per layer per step.

The test checks that each map sums to one over the tokens, that the maps are the prompt branch rather than the "no word" branch (it compares guidance 3 with guidance 1 at the first step), and that they depend on the prompt.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def capture_cross_attention(
    model, colour: t.Tensor, shape: t.Tensor, schedule: dict, steps: int = 10, guidance: float = 3.0, generator: t.Generator | None = None,
):
    """Sample with DDIM and record every cross-attention map: returns (images, {(step, layer name): [batch, tokens, h, w]})."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    layers = model.cross_attention_layers()
    batch = colour.shape[0]
    maps = {}

    def read_attention(step: int, timestep: int) -> None:
        for name, layer in layers.items():
            probs = layer.attn[:batch].mean(1)  # prompt branch (first half of a doubled batch), mean over heads: [batch, pixels, tokens]
            side = math.isqrt(probs.shape[1])
            maps[(step, name)] = probs.transpose(1, 2).reshape(batch, -1, side, side)

    images = ddim_sample(model, colour, shape, schedule, steps, guidance, generator, callback=read_attention)
    return images, maps
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_capture_cross_attention(capture_cross_attention, CrossAttention, make_schedule)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`layer.attn` is `[batch (or twice that with guidance), heads, pixels, tokens]`. Slice the first `batch` rows, average over the head axis, then `transpose(1, 2)` to put the tokens before the pixels and `reshape(batch, tokens, side, side)` with `side = math.isqrt(pixels)`.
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
## From many maps to one heat map

A single (step, layer) map is blurry and noisy, and its resolution depends on the layer (16 × 16 or 8 × 8).
DAAM's idea, from the paper *What the DAAM* (Tang et al.), is to **upsample every map to the image size and sum them**: the pixels a word matters to at every step and layer add up, and the noise averages out.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - aggregate the maps

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Complete `aggregate_maps(maps, size)`: `maps` is a list of tensors `[batch, tokens, h, w]` with different `h` and `w`. Upsample each to `size × size` with bilinear interpolation (`align_corners=False`) and **sum** them, returning `[batch, tokens, size, size]`.
You choose *which* maps to pass in (all steps? only the last few? one block?), which is how we'll ask questions about timing and depth later.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def aggregate_maps(maps: list[t.Tensor], size: int) -> t.Tensor:
    """Upsample each [batch, tokens, h, w] map to size x size and sum them."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return sum(F.interpolate(m, size=(size, size), mode="bilinear", align_corners=False) for m in maps)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_aggregate_maps(aggregate_maps)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`F.interpolate(m, size=(size, size), mode="bilinear", align_corners=False)` upsamples a 4D tensor. Python's `sum` over a list of tensors adds them up.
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
## Scoring a heat map against a mask

A heat map is a soft picture; a mask is a yes/no picture of where the object is.
To compare them we threshold the heat map: rescale it to the range $0$ to $1$ and keep the pixels above a threshold (DAAM uses a fraction of the maximum; we use $0.5$ of the range, which works better on maps with a floor).
Then we score the overlap with **intersection over union**:

$$\text{IoU} = \frac{|\text{kept pixels}\cap\text{mask}|}{|\text{kept pixels}\cup\text{mask}|}.$$

It is $1$ for a perfect match, $0$ for no overlap, and it punishes a map that lights up the whole picture (a large union) as much as one that misses the object. A heat map that covers everything doesn't get credit for containing the object.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - intersection over union of a heat map

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Complete `mask_iou(heatmap, mask, threshold)`. `heatmap` is `[batch, H, W]` (non-negative), `mask` is a boolean `[batch, H, W]`.
For each map: rescale it to $[0, 1]$ with $(h - \min h)/(\max h - \min h)$, keep pixels with value $\geq$ `threshold`, and return the intersection over union with the mask, one number per map `[batch]`.

Edge cases: a constant map has no range to rescale, so it keeps nothing and scores 0; if the union is empty the score is 0.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mask_iou(heatmap: t.Tensor, mask: t.Tensor, threshold: float = 0.5) -> t.Tensor:
    """IoU between the thresholded heat map and a boolean mask, per map: [batch, H, W] -> [batch]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    low = heatmap.amin(dim=(1, 2), keepdim=True)
    high = heatmap.amax(dim=(1, 2), keepdim=True)
    spread = high - low
    scaled = t.where(spread > 0, (heatmap - low) / spread.clamp(min=1e-12), t.zeros_like(heatmap))
    kept = scaled >= threshold
    kept = kept & (spread > 0)
    intersection = (kept & mask).sum(dim=(1, 2)).float()
    union = (kept | mask).sum(dim=(1, 2)).float()
    return t.where(union > 0, intersection / union.clamp(min=1), t.zeros_like(union))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mask_iou(mask_iou)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`heatmap.amin(dim=(1, 2), keepdim=True)` gives each map's minimum with the right shape for broadcasting. Guard the division with `.clamp(min=1e-12)` (or `t.where`), so a constant map doesn't give `nan`. `kept & mask` is the intersection and `kept | mask` the union.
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
## Does the colour word point at its object?

We now draw 200 pictures from the toy, each with a prompt (random colour and shape), recording the attention. To score against a mask, we need the mask of the named object *in the generated picture*.
The generated pictures draw the objects with the palette's exact colours, so the pixels closest to the named colour are the named object, and the grey pixels are the distractor.

Each score is the intersection over union between the aggregate heat map of one token (summed over all 10 steps and all 5 layers, upsampled to 32 × 32) and a mask. We compare:

- the **colour** and **shape** words' maps with the named object's mask;
- the **start token**'s map with the same mask: a token that carries no object information;
- the **colour** word's map with the **distractor's** mask: the grey object the prompt doesn't mention, where the map should not be;
- the colour word's map with the named-object mask **of a different picture** (shuffled): what overlap a heat map gets from where objects tend to be;
- the colour word's map with a **random region** of the same size as the named object (the mask shifted by a random offset).

**Make a prediction first:** will the colour word's map overlap the named object's mask with an IoU near 1, near 0.5 or lower than that? Which of the controls will come closest to it?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_TOY = 200
THRESHOLD = 0.5


def toy_study(model, seed: int = 2):
    """Draw N_TOY pictures from `model`, record the attention, and score the colour word and the controls (all means are over pictures that drew both objects)."""
    gen = t.Generator(device=device).manual_seed(seed)
    colour = t.randint(0, 4, (N_TOY,), device=device, generator=gen)
    shape = t.randint(0, 3, (N_TOY,), device=device, generator=gen)
    images, maps = capture_cross_attention(model, colour, shape, schedule, steps=10, guidance=3.0, generator=gen)
    heat = aggregate_maps(list(maps.values()), utils.IMAGE_SIZE)  # [N, 3 tokens, 32, 32]
    named = utils.palette_pixels(images, colour)
    distractor = utils.distractor_pixels(images)
    shifts = t.randint(-12, 13, (N_TOY, 2), device=device, generator=gen)
    random_region = t.stack([named[i].roll(tuple(shifts[i].tolist()), (0, 1)) for i in range(N_TOY)])
    usable = (named.sum((1, 2)) >= 20) & (distractor.sum((1, 2)) >= 20)  # both objects were drawn
    scores = {
        "colour word": mask_iou(heat[:, 1], named, THRESHOLD),
        "shape word": mask_iou(heat[:, 2], named, THRESHOLD),
        "start token (control)": mask_iou(heat[:, 0], named, THRESHOLD),
        "colour word vs the distractor (control)": mask_iou(heat[:, 1], distractor, THRESHOLD),
        "colour word vs another picture's object (control)": mask_iou(heat[:, 1], named.roll(1, 0), THRESHOLD),
        "colour word vs a random region (control)": mask_iou(heat[:, 1], random_region, THRESHOLD),
    }
    return SimpleNamespace(images=images, maps=maps, heat=heat, named=named, distractor=distractor, usable=usable, scores=scores)


toy = toy_study(tiny)
images, toy_maps, heat, named, distractor, usable, scores = (getattr(toy, k) for k in ("images", "maps", "heat", "named", "distractor", "usable", "scores"))
toy_table = pd.DataFrame({k: [float(v[usable].mean())] for k, v in scores.items()}, index=["mean IoU"]).T.round(3)
print(f"{int(usable.sum())} of {N_TOY} pictures drew both objects; scores are means over those.")
display(toy_table)
utils.plot_toy_maps(images, heat, named, distractor, usable)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_attention_maps.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>


Of 200 pictures, 158 drew both objects, and on those the colour word's map has an IoU of **0.67** with the object it names. The shape word's is lower (0.47), but it points at the same object.
The white outlines in the figure are the named objects: the colour map's bright patch sits inside the outline in every column.

The controls fail as they should. The start token, which names nothing, scores 0.00: its map is the *opposite* of the objects (the bottom row of the figure lights up everything but the objects: the start token soaks up the attention that no word needs).
The colour word's map scored against the grey distractor, the object the prompt never mentions, is 0.02. Scored against a different picture's object it is 0.12, and against a random region of the same size as the named object it is also 0.12.
So 0.67 is more than five times what layout alone gives, and it is specific to the object the word names.

"Colour" and "shape" are both words about the same object, so one isn't a control for the other: the other-token controls are the start token and the distractor.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Where and when does the attention point at the object?

The aggregate hides the structure that we'd see in a single (step, layer) map. Because `maps` is keyed by step and layer, we can ask the question "which layer, and which steps?" by choosing different maps to aggregate. Run the score separately for each layer, and for each step.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

layer_names = list(tiny.cross_attention_layers())
by_layer = {name: float(mask_iou(aggregate_maps([m for (s, n), m in toy_maps.items() if n == name], 32)[:, 1], named, THRESHOLD)[usable].mean()) for name in layer_names}
by_step = {s: float(mask_iou(aggregate_maps([m for (st, n), m in toy_maps.items() if st == s], 32)[:, 1], named, THRESHOLD)[usable].mean()) for s in range(10)}
print("colour-word IoU by layer:", {k: round(v, 3) for k, v in by_layer.items()})
print("colour-word IoU by step:", {k: round(v, 3) for k, v in by_step.items()})
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
axes[0].bar(layer_names, list(by_layer.values()), color="#37688c")
axes[0].axhline(float(scores["colour word vs a random region (control)"][usable].mean()), color="gray", ls=":", label="random region (control)")
axes[0].set(ylabel="colour word IoU", title="By layer (all 10 steps)")
axes[0].tick_params(axis="x", rotation=30)
axes[0].legend()
axes[1].plot(list(by_step), list(by_step.values()), marker="o", color="#37688c")
axes[1].axhline(float(scores["colour word vs a random region (control)"][usable].mean()), color="gray", ls=":", label="random region (control)")
axes[1].set(xlabel="DDIM step (0 = pure noise)", ylabel="colour word IoU", title="By step (all 5 layers)")
axes[1].legend()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_attention_layers_steps.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>


**By layer (left).** `attn_down2`, the first attention layer, scores 0.67, `attn_down3` 0.48 and the 8 × 8 middle layer 0.52; the two layers of the up path score 0.26 and 0.21, not far above the random-region control (0.12).
The layers nearest the input are the sharpest, and the sum over all five (0.67) is as good as the best single layer.

**By step (right).** In the first three steps, while the picture is mostly noise, the score is 0.22, 0.21 and 0.24: about twice the random-region level, but low. It then rises quickly, to 0.56 at step 5 and 0.64 at step 7, and stays there.
The attention doesn't point at an object until the model has begun to draw it.
Part 3 uses the sum over all the steps, and Q2 asks what happens in Stable Diffusion if you keep only the first few.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

We recorded the toy's cross-attention at every layer and step, aggregated it into one heat map per word, and scored it against ground truth.
The colour word's map overlaps the object it names (0.67) far more than any control does, but it is far from perfect, and the overlap builds up over the middle of sampling and is strongest in the layers nearest the input.
The start token, which carries no information about any object, scores near zero. Whatever Stable Diffusion's maps do next, we now know what the measurement can tell us when the answer is known.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ DAAM on Stable Diffusion
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the real thing. Stable Diffusion 1.5 is a *latent* diffusion model: it denoises a 64 × 64 grid of latent vectors (a compressed picture) and a decoder turns the final latents into a 512 × 512 image.
Its UNet has **16 cross-attention layers**, at resolutions 64, 32, 16 and 8 (6 in the down path, 1 in the middle, 9 in the up path), and each one lets every latent pixel attend to the CLIP text encoder's output for the 77 token positions of the prompt.
Position 0 is a start-of-text token, then come the words (a word can be more than one token), then an end token and padding. We run 20 DDIM steps with guidance 7.5, so DAAM aggregates over **16 layers × 20 steps = 320** attention maps per image.

To record them, we replace the cross-attention layers' processors with `CaptureProcessor` (in `utils.py`).
It does exactly the same computation as the original, and also stores each call's attention probabilities for the *prompt* half of the guided batch, averaged over heads. `utils.token_positions` finds where a word sits in the tokenised prompt.
This is the same bookkeeping as Part 2, on a bigger model: heads averaged, prompt branch only.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

started = time.perf_counter()
pipe, store = utils.load_sd15(device)
print(f"loaded Stable Diffusion 1.5 ({utils.SD_REVISION[:8]}) in {time.perf_counter() - started:.0f} s; "
      f"{sum(p.numel() for p in pipe.unet.parameters()) / 1e6:.0f}M UNet parameters")
prompt = utils.PROMPT_TEMPLATE.format(c1="red", o1="ball", c2="blue", o2="cube")
tokens = pipe.tokenizer.tokenize(prompt)
print(prompt)
print({word: utils.token_positions(pipe, prompt, word) for word in ("red", "ball", "blue", "cube", "a")})
image = utils.generate(pipe, store, prompt, seed=0)
layers = store.layer_names()
print(f"one image: {len(store.calls)} attention maps = {len(layers)} layers x {len(store.calls) // len(layers)} steps; first layer {layers[0]}, last {layers[-1]}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From captured attention to one word's heat map

Each captured call is a `[queries, tokens]` table: how much each of the layer's pixels attends to each token position. Building a word's heat map follows Part 2: pick the word's token column(s), reshape the pixel axis into a square, upsample to a common size, and sum.
When a word is split into several tokens, or appears twice, its positions are *added* before the reshaping.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a word's heat map

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Complete `word_heatmap(calls, positions, size)`.
`calls` is a list of `[queries, tokens]` tensors (one per layer and step; each has a square number of queries, but different calls have different numbers), `positions` is a list of token positions, and you return a single `[size, size]` heat map.
Use your `aggregate_maps`.

The test builds calls by hand at two resolutions with a known peak, and checks that every position of the word is used and nothing else.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def word_heatmap(calls: list[t.Tensor], positions: list[int], size: int = 64) -> t.Tensor:
    """Sum the attention to `positions` over all calls, upsampled to size x size: [size, size]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    maps = []
    for attention in calls:
        side = math.isqrt(attention.shape[0])
        maps.append(attention[:, positions].sum(dim=-1).reshape(1, 1, side, side))  # one [1, 1, side, side] map per call
    return aggregate_maps(maps, size)[0, 0]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_word_heatmap(word_heatmap)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`attention[:, positions]` selects the columns of the word's tokens (shape `[queries, len(positions)]`); `.sum(-1)` adds them. The queries are row by row of a `side × side` grid, so `reshape(1, 1, side, side)` gives an image.
`aggregate_maps` expects a list of `[batch, tokens, h, w]` maps, which this is with `batch = tokens = 1`.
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
## A stand-in for segmentation: colour masks

To score a heat map we need a mask of the object. We don't have one for generated pictures, so we use a stand-in: the pixels *of the colour the prompt names*. A red ball is the red pixels.
This is quick, judge-free and wrong in known ways (a shadow, a coloured background or a half-drawn object would shift it), which the Bonus returns to.
A pixel counts as a colour if its **hue** (the colour wheel angle, from the provided `utils.rgb_to_hsv`) is in the colour's range, it is **saturated** enough (not a pale pastel or grey) and **bright** enough (not nearly black).
Red is the awkward one: its hue range wraps around $0^\circ$ ($350^\circ$ and $10^\circ$ are both red).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - colour masks

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Complete `colour_mask(image, colour)`.
`image` is `[H, W, 3]` with values in $[0, 1]$, and `colour` one of `"red"`, `"yellow"`, `"green"`, `"blue"`; return a boolean `[H, W]` mask that is true where the hue is within `HUE_RANGES[colour]` (in degrees, red's range is `(-20, 20)`: map hues above $180^\circ$ down by $360^\circ$ first), saturation is above $0.5$ and value is above $0.35$.
An unknown colour name should raise an error.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

HUE_RANGES = {"red": (-20, 20), "yellow": (40, 70), "green": (90, 150), "blue": (200, 260)}  # degrees on the colour wheel


def colour_mask(image: t.Tensor, colour: str) -> t.Tensor:
    """Boolean [H, W] mask of the saturated, bright pixels whose hue is `colour`'s."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    low, high = HUE_RANGES[colour]
    hue, saturation, value = utils.rgb_to_hsv(image)
    if low < 0:  # red wraps around 0 degrees: treat hues above 180 as negative angles
        hue = t.where(hue > 180, hue - 360, hue)
    return (hue >= low) & (hue <= high) & (saturation > 0.5) & (value > 0.35)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_colour_mask(colour_mask)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`utils.rgb_to_hsv(image)` returns three `[H, W]` tensors: hue in degrees (0 to 360), saturation and value. Combine the four conditions with `&`. For red, `t.where(hue > 180, hue - 360, hue)` turns 350° into -10°, so the single range `(-20, 20)` covers both sides.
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
## Which will overlap the red pixels: "red" or "ball"?

We draw 20 two-object prompts ("a red ball next to a blue cube, ...": all 12 ordered pairs of different colours with the ball first, and 8 of them with the cube first) with two seeds each: 40 images.
For every colour that really appears in the picture (at least 0.5% of the pixels), we score the map of the **colour word** against that colour's mask, and four more maps against the same mask:

- the **object word** for that colour ("ball" for the red ball);
- the **function word** "a", which names nothing;
- a **shuffled** map: the colour word's map, scored against the same colour's mask in a *different* image;
- the **null prompt**: we redraw the same seed from an empty prompt and read the attention at the position where the colour word was.

**Make a prediction first:** which will overlap the red pixels more, the map for "red" or the map for "ball"? And where will the function word "a" land: near the colour word's score, near the shuffled map's, or somewhere in between?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

learner = SimpleNamespace(word_heatmap=word_heatmap, colour_mask=colour_mask, mask_iou=mask_iou)
specs = utils.sd_prompts()
started = time.perf_counter()
sd_gens = utils.generate_all(pipe, store, specs, seeds=(0, 1), desc="40 images with attention capture")
null_gens = utils.generate_null(pipe, store, sd_gens)
print(f"{len(sd_gens)} images and {len(null_gens)} empty-prompt redraws in {time.perf_counter() - started:.0f} s")
sd_scores = utils.score_daam(learner, pipe, sd_gens, null_gens)
sd_summary = utils.summarise(sd_scores)
drawn = sd_scores[sd_scores.kind == "colour"]
print(f"{len(drawn)} colour words were drawn as a coloured object (of {2 * len(sd_gens)}); each row below is a mean over those")
display(sd_summary)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>


Of the 80 colour words (20 prompts, 2 seeds, 2 colours each) only 54 were drawn as a coloured object: Stable Diffusion often draws one of the two objects, or draws one in another colour, and we score only colours that appear.
On those 54, the colour word's map has an IoU of **0.44** (95% interval 0.37 to 0.51).
The object word's is **0.52** (0.44 to 0.61), so to answer the prediction: "ball" overlaps the red pixels at least as well as "red" does, and the intervals overlap, so we can't call it better.

The controls come in below, but not all of them far below. A map shuffled to the wrong image scores 0.20 (0.15 to 0.25): that is the overlap you get from where things tend to be in these pictures. The null prompt's maps score 0.12 (0.10 to 0.14).
The function word "a" scores **0.32** (0.25 to 0.39), about halfway between the colour word and the shuffled maps. So the order a "pointing" map predicts holds (object and colour words, then the function word, then shuffled, then null), but the function word's map is not near the floor.
Its map also lands on the objects, which the next figure shows.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here are some of the images with their heat maps for each colour word and for "a", so you can see what these numbers look like.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

chosen = []
for g in sd_gens:
    if g.seed == 0 and all(float(colour_mask(g.pixels, c).float().mean()) >= utils.MIN_MASK_FRACTION for c in g.spec["colours"]) and g.spec["colours"][0] not in [c[0] for c in chosen]:
        chosen.append((g.spec["colours"][0], g))
    if len(chosen) == 4:
        break
utils.plot_daam_examples(learner, pipe, [g for _, g in chosen])
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sd_daam_examples.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>


In the first row (a green ball next to a red cube) the green object is cut off at the left edge and the "cube" is a thin red frame: "green" lights the left edge, "red" lights the frame, and "a" lights both.
In the second row the model drew three balls and no cube: "red" lights the two red balls, "blue" lights a diffuse area around the blue ball, and "a" lights the balls too. In the third row "yellow" lights the yellow ball and "red" the red cube, but "a" also lights the yellow ball.
Stable Diffusion's pictures here are not clean renderings of the prompt, and its maps are not clean either: they mostly sit on an object, and often on one that the word didn't name.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - read every word's heat map

Change `prompt` below (try a different pair of colours, shapes it hasn't seen like a cone, or an object without a colour) and `seed`, and read the heat map of every word. One picture takes about two seconds.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

prompt = "a yellow cone next to a green cube, simple flat illustration on a white background"
seed = 3
utils.show_word_maps(learner, pipe, store, prompt, seed)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sd_try_it.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>


With the prompt above (seed 3), Stable Diffusion draws a yellow cone cut off at the left edge and no green cube at all. The maps of "cone" and "yellow" sit on the cone, but so do the maps of "a", "next", "to", "green", "cube", "simple" and "on".
Only "flat" and "illustration" (and, less so, "white") behave differently: "illustration" lights the corners and the border of the picture, which is what a word about the style of the whole image should do.
"green" has no green object to find, and its map still lands on the cone. That is the lesson's limit in one picture: a heat map shows where the model looks for a word, which is often "the object", not what the word means.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

We aggregated Stable Diffusion's 320 attention maps per image into a heat map for every word and scored it against the pixels of the colour the word names.
The colour word's map (IoU 0.44) and the object word's (0.52) beat the controls, but the function word "a" (0.32) lands closer to them than a map shuffled to the wrong image (0.20) does, because in Stable Diffusion most words' maps light up the objects.
So a high IoU says "this word's attention sits on that object", and the controls tell us how much of that is the word and how much is the picture.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Correlation versus cause
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A heat map that sits on the red ball tells you where the word "red" is *attended*. It doesn't tell you that the word is what makes the ball red.
For that we intervene: remove the word, draw again from the **same seed** (so the starting noise is identical, and only the prompt changes), and measure what changed.
The edit has to be matched, so we compare removing the colour word with removing a word that names nothing, the first "a".
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - remove a word from a prompt

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Complete `remove_word(prompt, word)`: return the prompt with the **first whole word** equal to `word` removed, and spaces tidied. Words are separated by single spaces. "a" must remove the word `a`, not the letter inside "ball".
If the word isn't there, return the prompt unchanged. Punctuation stays attached to its word (the prompt's "cube," is the word `cube,` and isn't matched by "cube").
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def remove_word(prompt: str, word: str) -> str:
    """The prompt without the first occurrence of the whole word `word`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    words = prompt.split(" ")
    if word not in words:
        return prompt
    words.remove(word)  # removes the first equal element
    return " ".join(words)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_remove_word(remove_word)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Split the prompt into words with `prompt.split(" ")`, remove the first element equal to `word` (a list's `.remove` does that), and join with `" ".join`. A string `.replace` would also change the `a` inside "ball".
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
### Exercise - how much colour did the edit remove?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Complete `token_ablation_effect(original, edited, colour)`: using your `colour_mask`, return the **share of the original colour's pixels that disappeared**: $(n_\text{before} - n_\text{after})/n_\text{before}$, where $n$ counts the pixels in the colour's mask.
It is 1 if all of the colour vanished, 0 if nothing changed and negative if the colour grew. If the original has none of that colour, return 0.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def token_ablation_effect(original: t.Tensor, edited: t.Tensor, colour: str) -> float:
    """The share of the original's `colour` pixels that are gone in the edited image (both [H, W, 3] in [0, 1])."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    before = colour_mask(original, colour).sum().item()
    after = colour_mask(edited, colour).sum().item()
    return (before - after) / before if before > 0 else 0.0
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_token_ablation_effect(token_ablation_effect, colour_mask)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`colour_mask(image, colour).sum().item()` counts the colour's pixels. Divide by the original's count, and return `0.0` before dividing when that count is zero.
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
Here is the picture that opened this lesson: the red ball, the heat map of "red" over it, and the same seed with "red" removed.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

learner.remove_word, learner.token_ablation_effect = remove_word, token_ablation_effect
opener_prompt = utils.PROMPT_TEMPLATE.format(c1="red", o1="ball", c2="blue", o2="cube")
opener = next((g for g in sd_gens if g.prompt == opener_prompt and g.seed == 0), None) or utils.generate_all(pipe, store, [dict(prompt=opener_prompt, colours=("red", "blue"), objects=("ball", "cube"))], seeds=(0,))[0]
edited = t.tensor(np.asarray(utils.generate(pipe, store, remove_word(opener_prompt, "red"), 0, capture=False))).float() / 255
utils.plot_opener(opener, utils.daam_heatmap(learner, pipe, opener, "red"), edited, "red")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_opener.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** we'll remove each colour word in turn (and, as a control, the word "a") from all 40 prompts and redraw with the same seed.
When the colour word is removed, what share of that colour's pixels will disappear: most of them, about half or few?
And will it be about the same for all four colours, or will the blue object's colour survive the removal of "blue" more often than red's survives the removal of "red"?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

started = time.perf_counter()
ablation = utils.run_ablations(learner, pipe, store, sd_gens)
print(f"{len(sd_gens) * 3} redrawn images in {time.perf_counter() - started:.0f} s")
by_colour = utils.summarise(ablation[ablation.edit == "colour word"], "colour", "effect")
by_edit = utils.summarise(ablation, "edit", "effect")
display(by_colour)
display(by_edit)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>


Removing the colour word removes the colour: on average **75%** of the colour's pixels disappear (55 colours, 95% interval 0.51 to 0.93), against **1.5%** (-0.08 to 0.12) when we remove the first "a".
By colour, green (16) and blue (5) vanish completely (1.00), yellow (14) almost (0.94), and red only **0.37** (20 colours, interval -0.26 to 0.81): removing "red" often leaves red in the picture, and sometimes.
So the blue colour doesn't survive removal of "blue" better than red's survives removal of "red"; it is the other way round.
We didn't test why, but the picture at the top of this page hints at it: remove "red" and the ball is drawn blue, so the colour of an object that isn't specified is borrowed from somewhere (here, perhaps from the other object in the prompt), and a prior in which balls are often red is one candidate.
The matched function-word edit does almost nothing, so the colour word's effect is specific to the colour word.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does a better map mean a stronger edit?

If heat maps showed what words *do*, an image whose "red" map sits tightly on the ball should lose more of its red when we remove "red". We have both numbers for each (image, colour) pair, so we can look.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

joined = sd_scores[sd_scores.kind == "colour"].merge(ablation[ablation.edit == "colour word"], on=["prompt", "seed", "slot", "colour"])
r = float(np.corrcoef(joined.iou, joined.effect)[0, 1])
fig, ax = plt.subplots(figsize=(5.6, 4.2))
for colour_name, part in joined.groupby("colour"):
    ax.scatter(part.iou, part.effect, label=colour_name, color={"red": "#c0392b", "green": "#2e8b57", "blue": "#2c5aa0", "yellow": "#d4ac0d"}[colour_name], s=28, alpha=0.85)
ax.set(xlabel="IoU of the colour word's heat map", ylabel="share of the colour removed with the word", title=f"Attention versus intervention (r = {r:.2f}, n = {len(joined)})", xlim=(0, 1), ylim=(-0.2, 1.05))
ax.legend()
plt.show()
print(f"correlation {r:.2f} over {len(joined)} (image, colour) pairs")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attention_vs_intervention.png" width="560">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>


The correlation between the IoU of the colour word's map and the share of the colour removed is 0.10 over 54 pairs, which is nothing.
Most points sit at 1.00 whatever their IoU: pictures whose "red" or "green" map overlaps the object with an IoU below 0.2 lose their colour with the word just as completely as those with an IoU above 0.8.
The few that keep their colour are mostly red ones.
So a better-looking heat map is not a stronger control. The map and the edit measure different things, where the word is attended against what is lost when it is removed, and a word can have a modest map and a total effect.
With 54 pairs and most of them at the ceiling this is a weak test, but it is the right way to ask the question.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature result

Here is the whole result, with its controls on the same axes: on the left the toy, against exact object masks; on the right Stable Diffusion, against colour masks, with the token-removal effect as a second marker.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

toy_values = {k: v[usable].cpu().numpy() for k, v in scores.items()}
removal = {"colour": float(ablation[ablation.edit == "colour word"].effect.mean()), "function": float(ablation[ablation.edit == "function word"].effect.mean())}
utils.plot_signature(toy_values, sd_summary, removal)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_signature.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>


**Left, the tiny model.** The colour word's map overlaps the named object with an IoU of 0.67 and the shape word's with 0.47. Every control is far below: the start token 0.00, the grey distractor 0.02, another picture's object 0.12, a random region 0.12.
This is a result with an answer key: the maps are on the right object.

**Right, Stable Diffusion.** The colour word (0.44) and object word (0.52) are above the controls, but the function word "a" (0.32) is closer to them than the shuffled maps (0.20) and null prompt (0.12) are, and all the intervals are wide (54 words).
The orange diamonds are the second marker, from Part 4:
removing the colour word removes 0.75 of the colour, and removing "a" removes 0.02. The heat maps overlap the objects for most words; only the edit separates the colour word from the function word.

Read the two panels together: where the answer is known and the objects are simple, the maps single out the named object. Where it isn't, they mostly say "the object is here", and the claim that one word is responsible rests on the removal.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

Removing the colour word removed 75% of the colour (green, yellow and blue nearly all of it, red much less), and removing a function word removed 1.5%.
But the quality of a heat map didn't predict the size of the effect (r = 0.10), and the function word's map overlaps the object nearly as well as the colour word's.
Attention told us where; only the edit tells us that the word acts there, and the edit has its own controls: the function-word edit, the same seed and the same measure.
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
You've trained a diffusion model, read its attention against ground truth, and read Stable Diffusion's against colour masks. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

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

**Scoring.** The right interval earns full points and any other interval earns nothing; a ranking earns one point for each pair of runs you order correctly. There are 16 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson.
In your runs: the tiny model's colour-word map has an IoU of 0.67 with the named object (the start token: 0.00, a random region:
0.12), Stable Diffusion's colour-word maps, aggregated over all 20 steps and 16 layers, have an IoU of 0.44 with the colour's pixels, and removing the colour word from the prompt (guidance 7.5) removes 75% of that colour's pixels.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Half the training &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 1 you trained the tiny model for 8,000 steps, and in Part 2 scored its colour-word maps against the named object.

**This question changes.** The number of training steps.

```diff
- losses = train_tiny_ddpm(tiny, schedule, steps=8000, ...)
+ losses = train_tiny_ddpm(tiny, schedule, steps=4000, ...)
```

**What is the colour word's mean IoU (same 200 pictures, same scoring) for the half-trained model?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.5 | 0.5 to 0.6 | 0.6 to 0.7 | above 0.7 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Only the first five steps &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you aggregated each colour word's attention over all 20 denoising steps.

**This question changes.** Which steps you add up.

```diff
- heat = word_heatmap(store.attention(), positions)
+ heat = word_heatmap(store.attention(steps=range(5)), positions)  # the five noisiest steps
```

**What is the mean colour-word IoU on the same 40 images?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.35 | 0.35 to 0.5 | 0.5 to 0.65 | above 0.65 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Which blocks? &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you summed the attention of all 16 cross-attention layers.

**This question changes.** The layers: only the 6 in the UNet's down path (**A**), only the 1 in its middle (**B**), or only the 9 in its up path (**C**).

```diff
- heat = word_heatmap(store.attention(), positions)
+ heat = word_heatmap(store.attention(blocks=("down_blocks",)), positions)  # or "mid_block", "up_blocks"
```

**Rank the three by mean colour-word IoU, lowest to highest**, writing runs as e.g. `C < B = A`, with `=` for two within 0.05 of each other.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Weaker guidance &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 4 you removed each colour word and redrew with the same seed at guidance 7.5, and measured the share of that colour's pixels that disappeared.

**This question changes.** The guidance scale.

```diff
- ablation = utils.run_ablations(learner, pipe, store, sd_gens)
+ ablation = utils.run_ablations(learner, pipe, store, low_guidance_gens, guidance=3.0)
```

**What share of the colour's pixels disappears when the colour word is removed, on average (the same 20 prompts and 2 seeds, over the colours that were drawn)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.5 | 0.5 to 0.7 | 0.7 to 0.9 | above 0.9 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Three objects &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 3 the prompts named two objects ("a red ball next to a blue cube, ...").

**This question changes.** The prompt names three: a ball, a cube and a cone, each in a different colour.

```diff
- "a {c1} ball next to a {c2} cube, simple flat illustration on a white background"
+ "a {c1} ball, a {c2} cube and a {c3} cone, simple flat illustration on a white background"
```

**What is the mean colour-word IoU (all three colour words, seed 0, over the colours that were drawn)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.35 | 0.35 to 0.5 | 0.5 to 0.65 | above 0.65 |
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
# ! TAGS: []

quiz = Quiz({
    "Q1": Interval("d", points=2),
    "Q2": Interval("c", points=3),
    "Q3": Ranking("B < A < C"),
    "Q4": Interval("d", points=4),
    "Q5": Interval("c", points=4),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: half the training</summary>


The half-trained toy's colour-word IoU is **0.647** on 130 pictures that drew both objects (the 8,000-step model in Part 2: 0.671 on 158).

**Answer: d.**

**The mental model.** The model learns to place a colour at the named object because that is how it reduces the noise-prediction loss, and it learns it early: the attention is probably a by-product of learning to draw the object, not a separate skill that needs the rest of training.
Half the steps therefore cost a few points.
This is the Part 2 result at a different training length.

If you chose c, you expected the maps to blur noticeably with half the training; if you chose e, you expected them to be unchanged or better (they are a little worse). Both are neighbours of d. If you chose a or b, you expected attention to need the full training.

</details>

<details>
<summary>Reveal - Q2: only the first five steps</summary>


From the five noisiest steps alone, the mean colour-word IoU is **0.448** (54 words), against 0.435 from all 20 steps.

**Answer: c.**

**The mental model.** In the toy, Part 2's step curve is flat near chance for the first steps and rises once the picture takes shape, so a learner who carries it over expects poor maps from the first five of 20 steps.
Stable Diffusion's maps don't follow it: the first five steps already give a map as good as the full aggregate, presumably because where an object goes is settled early (we didn't test that).
This question tests whether you carried a result from the toy too far.

If you chose a or b (an IoU below 0.35), you applied the toy's step curve. If you chose d or e, you expected the early steps to be better than the whole run: they are no better than it, within the interval of about ±0.07 that 54 words give.

</details>

<details>
<summary>Reveal - Q3: which blocks?</summary>


The mean colour-word IoU is **0.299 for the 6 down-path layers (A), 0.139 for the single middle layer (B) and 0.403 for the 9 up-path layers (C)**, against 0.435 for all 16.

**Answer: B < A < C.**

**The mental model.** There are two parts. Layers are not interchangeable: a heat map from one block is a different, often worse, picture than the aggregate, and the aggregate beats each block alone.
And the toy's order doesn't transfer: in the toy, the down layers were best (0.67 for `attn_down2`) and the up layers worst. In Stable Diffusion the up path is best and the middle layer, a single 8 × 8 layer, is worst. We haven't isolated why.
Resolution is one candidate: the up path holds all of the 64 × 64 layers, and the middle layer is the coarsest.

The gaps are 0.16 and 0.10, wider than the 0.05 tolerance, so a tie isn't right. If you chose `A < B < C` or `B < C < A`, you got one pair wrong.

</details>

<details>
<summary>Reveal - Q4: weaker guidance</summary>


At guidance 3, **0.827** of the colour's pixels disappear when the colour word is removed (43 colours drawn on the 40 images), against 0.754 at guidance 7.5 (55 colours drawn).

**Answer: d.**

**The mental model.** Part 4 found that removing a colour word erases almost all of that colour, except for red. Weaker guidance changes which colours are drawn at all (43 colours against 55: the prompt pulls less) but not what happens to a colour that is drawn: it still goes with its word.
The effect doesn't scale with the guidance; it sits well above half at both settings, and we saw in Part 4 that red keeps it from the ceiling.

If you chose c, you expected weaker guidance to make the word matter less; the effect rises a little instead, perhaps because the colours that are still drawn at guidance 3 are the ones the word pulls hardest.
If you chose e, you expected a complete removal: red, which often survives its word's removal, keeps it below 0.9.

</details>

<details>
<summary>Reveal - Q5: three objects</summary>


With three objects in the prompt, the mean colour-word IoU is **0.411** (57 of 72 colour words drawn), against 0.435 for two objects.

**Answer: c.**

**The mental model.** A colour word's heat map is not shared out between objects: each colour word still lands on its own object about as often as before.
More objects don't dilute the maps. They didn't make colour words go missing more often either: 57 of 72 were drawn (79%), against 54 of 80 (68%) with two objects.
Those counts are per colour word, not per image, so they don't tell you how often a whole object is left out.
The result is Part 3's number (0.44) at a new prompt shape.

If you chose b or a, you expected the third object to pull each map apart; if you chose d or e, you expected the maps to sharpen when a prompt has more to say. Neither happens within the interval that 57 words give.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q2 is the cheapest: it reuses the 40 images you already have and needs no new generation.

```python
early = utils.score_daam(learner, pipe, sd_gens, steps=range(5), kinds=("colour",))
print(early.iou.mean())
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
# Q1: the tiny model trained for half as many steps
t.manual_seed(0)
half_model = utils.TinyUNet(CrossAttention).to(device)
train_tiny_ddpm(half_model, schedule, steps=TRAIN_STEPS // 2, batch_size=128, lr=1e-3, seed=0)
half_model.eval()
half_study = toy_study(half_model)
q1_value = float(half_study.scores["colour word"][half_study.usable].mean())
q1_base = float(scores["colour word"][usable].mean())
print(f"Q1: colour-word IoU of the half-trained toy {q1_value:.3f} (8,000 steps in Part 2: {q1_base:.3f}); pictures with both objects: {int(half_study.usable.sum())}")
# Q2: attention from the five noisiest steps only
early = utils.score_daam(learner, pipe, sd_gens, steps=range(5), kinds=("colour",))
q2_value = float(early.iou.mean())
q2_base = float(sd_scores[sd_scores.kind == "colour"].iou.mean())
print(f"Q2: colour-word IoU from steps 0 to 4 only {q2_value:.3f} (all 20 steps in Part 3: {q2_base:.3f}; {len(early)} words)")
# Q3: attention from one block at a time
q3_values = {
    letter: float(utils.score_daam(learner, pipe, sd_gens, blocks=(block,), kinds=("colour",)).iou.mean())
    for letter, block in zip("ABC", ("down_blocks", "mid_block", "up_blocks"))
}
print("Q3: colour-word IoU from the down, mid and up blocks:", {k: round(v, 3) for k, v in q3_values.items()})
# Q4: colour-word removal at guidance 3 on the same 40 (prompt, seed) pairs
low_gens = utils.generate_all(pipe, store, utils.sd_prompts(), seeds=(0, 1), capture=False, guidance=3.0, desc="guidance 3")
low_ablation = utils.run_ablations(learner, pipe, store, low_gens, guidance=3.0, control=False)
q4_value = float(low_ablation.effect.mean())
q4_base = float(ablation[ablation.edit == "colour word"].effect.mean())
print(f"Q4: colour removed with its word at guidance 3: {q4_value:.3f} (guidance 7.5, same prompts: {q4_base:.3f}; {len(low_ablation)} colour words drawn, against {len(ablation[ablation.edit == 'colour word'])} at guidance 7.5)")
# Q5: three-object prompts
three = utils.generate_all(pipe, store, utils.three_object_prompts(), seeds=(0,), desc="three objects")
q5_scores = utils.score_daam(learner, pipe, three, kinds=("colour",))
q5_value = float(q5_scores.iou.mean())
print(f"Q5: colour-word IoU with three objects {q5_value:.3f} ({len(q5_scores)} words drawn of {3 * len(three)})")
print(f"key runs took {time.perf_counter() - started:.0f} s")
utils.plot_quiz_runs(
    q1={"8,000 steps": q1_base, "4,000 steps": q1_value},
    q2={"all 20 steps": q2_base, "steps 0-4": q2_value},
    q3={"down": q3_values["A"], "mid": q3_values["B"], "up": q3_values["C"]},
    q4={"guidance 7.5": q4_base, "guidance 3": q4_value},
    q5={"two objects": q2_base, "three objects": q5_value},
)
# The written key must match what these runs produced.
EDGES = {"Q1": [0.3, 0.5, 0.6, 0.7], "Q2": [0.2, 0.35, 0.5, 0.65], "Q4": [0.3, 0.5, 0.7, 0.9], "Q5": [0.2, 0.35, 0.5, 0.65]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert Ranking.from_values(q3_values, eps=0.05).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3_values, eps=0.05).key_text}"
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


One panel per question; grey is the lesson's own value and blue the quiz run. **Q1:** the toy's colour-word IoU after 8,000 and after 4,000 training steps (0.67 and 0.65).
**Q2:** Stable Diffusion's colour-word IoU from all 20 steps and from the first five (0.43 and 0.45). **Q3:** the same from the down, middle and up blocks (0.30, 0.14 and 0.40).
**Q4:** the share of the colour removed with its word, at guidance 7.5 and 3 (0.75 and 0.83). **Q5:** the colour-word IoU with two and with three objects in the prompt (0.43 and 0.41).

</details>

## What this quiz tested


- **Attention is learned early** (Q1): the toy's maps are nearly as good after half the training.
- **The toy's step curve is not Stable Diffusion's** (Q2): in the toy the first steps score near chance; in Stable Diffusion the first five steps score as well as all 20.
- **Not every layer is equal** (Q3): the nine up-path layers give the best colour-word maps, the single middle layer the worst, and the order is not the toy's.
- **A word's effect doesn't need strong guidance** (Q4): removing the colour word removes most of the colour at guidance 3 as at 7.5.
- **More objects don't dilute the maps** (Q5): a colour word points at its object about as well with three objects as with two.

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


You built a diffusion model from the noising step up: a schedule, a loss, a cross-attention block, a trainer and two samplers.
On a toy where we knew where every object was, the colour word's attention overlapped the object it names with an IoU of 0.67 and every control failed, the shape word did less well (0.47), and the overlap builds up over the middle of sampling and was best in the early layers of the UNet.
On Stable Diffusion the same measurement gave a weaker and less specific result: the colour word 0.44, the object word 0.52, but also 0.32 for a function word, whose map lands on objects too.
Removing the colour word removed 75% of the colour and removing a function word 1.5%, but red resisted, and how well a map scored didn't predict how much of the colour the word controlled.
The quiz then asked what changes when we train less, aggregate fewer steps or layers, change the guidance and add an object.


## What this lesson doesn't show

- **That colour masks are the objects.** A colour mask is a proxy for segmentation: a shadow, a coloured background or a half-drawn object moves it, and an object with no single colour can't be scored this way.
  A segmentation model such as SAM would give better masks, at the cost of a download and errors of its own.
- **That attention is the mechanism.** Until Part 4 it is correlational: it tells us where a word is attended, and Part 4's edit is one test with one control word, not the whole causal story.
  The heat maps also average over heads, layers and steps, which hides any head or step that does something different.
- **Anything about other models.** We tested one toy, whose objects are always on opposite sides of the picture, and one version of Stable Diffusion (1.5, with 20 DDIM steps and guidance 7.5), on prompts about balls and cubes.
  Newer models with different text encoders and transformer denoisers (13.5 reads one of them) need their own check.
- **How good the generated pictures are.** About half the images drew both objects; we scored only the colours that were drawn.

## Further investigations


1. **Why do more DDIM steps hurt?** In Part 1, 50 steps were worse than 10 for the prompted colour. Try 5, 20, 100 and 250 steps, with guidance 1 and 3, and plot the share of pictures with the prompted colour.
   If the guess about low noise levels is right, what would you change in training (a noise schedule that spends more steps near zero, an exponential average of the weights)?
2. **Where does the map of an undrawn colour point?** 26 of the 80 colour words weren't drawn as an object. Score each of their maps against the mask of the objects that *were* drawn. Does a word without an object still find one?
3. **Why does "red" survive its own removal?** Draw "a ball" and "a cube" with 20 seeds each and no colour at all. Which colours appear? Compare with what the other colours do when removed.
4. **Object words beat colour words.** "ball" scored 0.52 and "red" 0.44 against the red pixels. A colour mask follows the colour, not the object's outline. Score both maps against a silhouette from a segmentation model such as SAM, and see whether the gap closes.
5. **The toy's layer and step curves, on Stable Diffusion.** In Part 2 you scored each layer and each step of the toy. Do the same on SD's 16 layers and 20 steps. Which layers are the sharpest, and does Part 3's "first five steps are as good as all 20" (Q2) hold for every layer?


## Reading

- [What the DAAM: Interpreting Stable Diffusion Using Cross Attention](https://arxiv.org/abs/2210.04885) (Tang et al.): the heat-map aggregation this lesson implements, with its own segmentation experiments.
- [Prompt-to-Prompt Image Editing with Cross Attention Control](https://arxiv.org/abs/2208.01626) (Hertz et al.): edit a picture by editing the attention maps, the converse of reading them.
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (Ho et al.) and [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) (Song et al.): the noising step, the loss and the two samplers.
- Next: [13.2] Denoising-Time Causal Patching asks *when* in the denoising process a prompt decides what appears, with an intervention instead of a reading.
'''

