# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "A map for every word", "icon": "1-circle-fill", "subtitle": "(12%)"},
    {"title": "Build the thing the maps come from", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "Lie to a small model", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Colours that weren't drawn", "icon": "4-circle-fill", "subtitle": "(14%)"},
    {"title": "Take the word away", "icon": "5-circle-fill", "subtitle": "(19%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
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
Ask Stable Diffusion for *a yellow cone next to a green cube*, and sometimes you get this:

<img src="media/sd_first_picture.png" width="260">

A yellow cone, cut off at the edge, and nothing green anywhere.

While the network was drawing, every cell of the picture kept looking at the words of the prompt. We can collect those looks and print a heat map for each word: here is where "yellow" was looked at, here is where "cone" was.
Such maps are one of the most popular ways to explain an image generator.
**So what does the map of "green" look like, in a picture with nothing green in it?**

- **Flat.** The word found nothing to attach to, so it went nowhere in particular.
- **Bright in an empty place**, where the cube should have been.
- **Bright on something else** that was drawn, as if the word belonged there.

You'll see the answer in the first part. The rest of the lesson is about the question behind it: what would have to be true for a map like this to tell you *where a word acts*, and how do you find out whether it is true?

We study two models. One is **Stable Diffusion 1.5**, the real thing, where we have to judge the pictures from their pixels.
The other is a **toy that you build and train yourself**: a tiny diffusion model on 32 × 32 pictures of coloured shapes. We draw those pictures ourselves, so we know exactly where everything is.

In this section you will:

- turn Stable Diffusion's cross-attention into a heat map for every word (the method is called DAAM), and look at words whose object is missing;
- write the parts that make a diffusion model: the noising step, the loss, cross-attention and the DDIM sampler;
- show your model a picture and lie about it in the prompt, and compare the maps of true and false words with a map that has never read a word;
- fix a rule for when a word's object is missing, and compare the maps of drawn and missing words over a whole set of pictures;
- take words away, draw again from the same noise, and test whether the picture changes where the map said it would.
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
If autoencoders are new to you, [0.5.1] VAEs explains the compressed latent space that Stable Diffusion denoises in. You can skip it: the model you train in Part 2 works on pixels.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A map for every word

You'll read the cross-attention of Stable Diffusion, turn it into a heat map for every word of a prompt, and meet a map that is hard to explain.

> ##### Learning Objectives
>
> - Build DAAM heat maps from Stable Diffusion's 16 cross-attention layers and 20 denoising steps
> - State rival readings of a heat map, and an experiment that separates each from the others

### 2️⃣ Build the thing the maps come from

You'll noise an image with the forward process, write the loss that trains a denoiser and the cross-attention block that lets a prompt steer it, and draw from the model you trained with DDPM and DDIM.

> ##### Learning Objectives
>
> - Implement the noising step and the noise-prediction loss, and understand why predicting the noise is enough
> - Implement cross-attention from image cells to words, and say what its softmax can't express
> - Implement DDIM sampling, and compare 1,000 steps with 10

### 3️⃣ Lie to a small model

You'll show your model a scene, tell it something false about the scene, and score both sets of maps against exact masks, next to a competitor that can't read.

> ##### Learning Objectives
>
> - Implement intersection over union for a heat map
> - Design a comparison in which one word is the only thing that differs
> - Build a competitor that never sees the prompt, and use it to say what a map on the right object does and doesn't show

### 4️⃣ Colours that weren't drawn

You'll fix a rule for "this word's object is missing", apply it to 80 pictures of Stable Diffusion, and count where the maps of missing words point.

> ##### Learning Objectives
>
> - Decide which cases count before you look at the result, and report all of them
> - Compare each map with a control map of the same word from another picture

### 5️⃣ Take the word away

You'll delete words and draw again from the same noise, test whether a word's own map predicts the change better than another word's map does, and then take the ways in which a word can act apart from each other.

> ##### Learning Objectives
>
> - Measure where an edit changed a picture, and how well a map predicts it
> - Use a matched control and a baseline without attention, with intervals over prompts
> - Test whether one map adds something to another, on prompts that the fit hasn't seen
> - Design a contest between two possible causes, in which both are changed in the same way and only one can win

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened.

> ##### Learning Objectives
>
> - Predict what happens to the toy and to Stable Diffusion under interventions you haven't tried
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Read what this lesson doesn't show, and pick a further investigation.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The tests for every exercise run on a CPU in seconds. Training the toy in Part 2 and drawing with Stable Diffusion 1.5 in Parts 1, 4, 5 and the quiz need a CUDA GPU; one with 8 GB of memory is enough.
The first run downloads the pinned Stable Diffusion checkpoint (about 2.2 GB in half precision). Later cells draw between a few dozen and a few hundred pictures each.
Some of them take several minutes, which is a good time to write down your predictions. Running every cell from top to bottom takes roughly half an hour on a laptop GPU.
Treat the difficulty ratings and time estimates as relative: try each exercise yourself, use the hint when you're stuck, and read the solution when you would learn more by moving on.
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
from bisect import bisect_right
from pathlib import Path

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
# 1️⃣ A map for every word
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The only door between words and pixels

Stable Diffusion draws a picture by starting from random noise and removing a little of it at each of 20 steps. The network that removes the noise is a UNet.
It works on a small grid of numbers (a compressed 64 × 64 version of the picture), and a decoder turns the final grid into 512 × 512 pixels.
You'll build a small one yourself in Part 2. For now we need one fact about it: how the prompt gets in.

At 16 places in the UNet there is a **cross-attention** layer.
Every cell of the image grid looks at every token of the prompt and splits its attention between them: so much for "yellow", so much for "cone", so much for "next".
The shares add up to one, and the cell then receives the tokens' information in those proportions.
In this UNet the prompt has no other way in. So the shares look like a record of which word went where, and it's tempting to read them that way.

At one layer and one step, the record is a table of shape `[cells, tokens]`. A layer that works at 16 × 16 has 256 rows, one per cell, in reading order.
If you take the column that belongs to "cone" and fold it back into a 16 × 16 square, you get a small picture of where "cone" was looked at.

Let's draw something and look at a few of those squares before we average anything. The prompt asks for two objects.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pipe, store = utils.load_sd15(device)
prompt = "a yellow cone next to a green cube, simple flat illustration on a white background"
picture = utils.generate(pipe, store, prompt, seed=3)
positions = {word: utils.token_positions(pipe, prompt, word) for word in ("a", "yellow", "cone", "green", "cube")}
print("token positions:", positions)
print(f"{len(store.calls)} attention tables = {len(store.layer_names())} layers x {utils.SD_STEPS} steps; shapes:", sorted({tuple(a.shape) for _, _, a in store.calls}))
fig, ax = plt.subplots(figsize=(3, 3))
ax.imshow(picture)
ax.axis("off")
plt.show()
utils.show_single_maps(picture, store, {"cone": positions["cone"], "green": positions["green"]}, steps=(1, 10, 19))
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sd_first_picture.png" width="260">
<img src="media/sd_first_look.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - what do you notice?

Look at the picture first: which of the two objects did the model draw? Then compare the squares of "cone" across layers and steps, and do the same for "green".

<details>
<summary>Answer</summary>

The model drew the cone and left out the cube. The squares of "cone" agree with each other: the cone's place is already bright at step 2 of 20, when the picture is still mostly noise, in the coarse layer and in the fine one.

The squares of "green" don't agree. In the two coarser layers they are blotches all over the picture at step 2, and the coarsest layer never gets beyond that.
But in the middle layer a triangle appears later on, and the finest layer traces it from the start. It has the outline of the *yellow* cone.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From 320 small squares to one map

One square is blurry, and the 320 of them come in four sizes.
DAAM, the method of *[What the DAAM](https://arxiv.org/abs/2210.04885)* (Tang et al., 2022), turns them into one picture per word: enlarge every square to a common size and add them all up.
Places that a word was looked at again and again pile up, and accidents of a single layer average out.
We follow that recipe with small changes: we enlarge with bilinear instead of bicubic interpolation, to 64 × 64 (the UNet's own finest grid) instead of the full picture, and we include the one layer in the middle of the UNet.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - one word's heat map

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Two functions. The first adds up squares of different sizes, and the second uses it to turn the tables of a word into one map.

Complete `aggregate_maps(maps, size)`. `maps` is a list of tensors `[batch, tokens, h, w]` whose `h` and `w` differ from one tensor to the next.
Enlarge (or shrink) each one to `size × size` with bilinear interpolation (`align_corners=False`) and return their **sum**, `[batch, tokens, size, size]`.

You choose which maps go into the list (all steps, a few steps, one layer), and that is how we'll ask about timing and depth later.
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

`F.interpolate` does the resizing. It wants a 4D tensor and a `size` pair, and takes `mode` and `align_corners` as keywords.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the map itself. Complete `word_heatmap(calls, positions, size)`. `calls` is a list of `[cells, tokens]` tables, one per layer and step; each has a square number of cells, but the number differs between calls.
`positions` lists the token positions of the word you're interested in. Return one `[size, size]` heat map.

A word can own several tokens, because the tokenizer split it or because it occurs twice. Add those columns up. Then fold the cells back into a square, row by row, and hand the squares to your `aggregate_maps`.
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

Work out the side of the square with `math.isqrt`. `aggregate_maps` expects a batch and a token axis in front of the two image axes, and here both have length 1.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the whole prompt. Each panel below is one word's map, laid over the picture. As in DAAM's figures, every map is stretched to fill the colour scale, from its own lowest value (dark) to its own highest (bright).

##### Question - what do you notice?

Before you open the answer, look for the brightest spot of "yellow" and of "cone", and then of "green" and "cube". Which panels would you show a colleague as evidence that the maps work?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.show_word_maps(pipe, store, word_heatmap, prompt, seed=3)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sd_word_maps.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer</summary>

"yellow" and "cone" light up the cone. That is what everybody expects, and those are the panels you'd put on a slide.

But "green" and "cube" light up the yellow cone too, and so do "a", "next" and "to". The picture has no green cube, and its map doesn't tell you so: it is as bright as the others and it lies on a definite object, the yellow cone.
A few words do something else: "white" finds the white rim of the cone, and words about the style, such as "illustration", light the edges of the picture.

So the third option from the introduction is the one we got, at least in this picture. We don't know yet how often it happens, or why.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what could the "green" map mean?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

There is no code in this one. Here are three readings of the bright "green" map on the yellow cone:

1. **It's nothing.** The word got tiny shares everywhere, and stretching the colour scale turned a flicker into a bright spot.
2. **It's about the picture, not the word.** Every word lights up whatever happens to be there.
3. **It's where the word acts.** "green" really does something to the cone.

For each reading, write down an experiment on this model that would come out differently if the reading were wrong. You can read any number out of the network, and draw any prompt again from the same noise.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer</summary>

There is more than one good answer. These are the ones we'll carry out:

1. Leave out the stretching and compare the raw shares of words that were drawn with those of words that weren't. If reading 1 is right, the raw numbers of a missing word are much smaller (Parts 3 and 4).
2. Compare the map with the map of *another* word of the same kind in the same picture. If the reading is right, swapping them makes no difference to anything we predict from them (Part 5).
3. Take the word out of the prompt and draw again from the same noise. If the reading is right, the picture changes where the map was bright (Part 5).

The second experiment is the control for the third. If the picture changes on the cone, that alone proves little: something has to change somewhere, and the cone is the only thing there is.
The map of "green" has to predict the change *better than the map of another word does*. Otherwise the word's own map told us nothing about this word.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

You added up Stable Diffusion's 320 attention tables into one heat map per word. In your picture, the words that were drawn point at their object, and words that were never drawn light up on that same object.
A stretched map always has a brightest spot, so a bright spot alone is no evidence.

To find out what the map of an absent word means, it would help to have a model where we know everything: how the attention is computed, and what is in the picture. We'll build that next.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Build the thing the maps come from
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Part 1 ended with a map we can't interpret, from a network we haven't looked into, over a picture whose contents we had to judge by eye.
So we take a step back and build a small diffusion model where nothing is hidden: we write the attention layer ourselves, and we draw the training pictures, so we know which pixel belongs to which object.
In Part 3 we'll ask it our question.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Noising an image: the intuition

A diffusion model is trained on one simple game. Take a clean image $x_0$, mix in a controlled amount of Gaussian noise $\epsilon$, and ask a network which noise was added.
At step $t = 0$ nothing has been added, and by the last step the picture is static.
The mix at step $t$ is set by one number, $\bar\alpha_t$ ("alpha bar"), the share of the original signal that is left:

$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \epsilon\sim\mathcal N(0, I).$$

With $\bar\alpha_t = 0.64$ the image is $0.8$ of the original plus $0.6$ of noise; with $\bar\alpha_t = 0.04$ it is $0.2$ of the picture and $0.98$ of noise.
The square roots make the squared weights add to one, so a unit-variance image stays unit-variance at every step.
And $\bar\alpha_t$ is a running product: each step keeps a share $\alpha_s = 1-\beta_s$ of what was left,
so $\bar\alpha_t = \alpha_1\alpha_2\cdots\alpha_t$ with a small noise rate $\beta_s$ that grows from $10^{-4}$ to $0.02$ over $T = 1000$ steps.
The trap is the edge: step $0$ means *no* noise, so we keep $\bar\alpha_0 = 1$ and number the real steps $1\ldots T$.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The schedule needs no idea beyond the formula, so here it is. `alpha_bar[t]` is the share of the signal that is left at step `t`, for `t = 0, 1, ..., T`.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_schedule(T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> dict:
    """The noise schedule: betas [T], alphas [T] and alpha_bar [T + 1] (alpha_bar[0] = 1 means 'no noise yet')."""
    betas = t.linspace(beta_start, beta_end, T)
    alphas = 1 - betas
    alpha_bar = t.cat([t.ones(1), t.cumprod(alphas, dim=0)])
    return {"betas": betas, "alphas": alphas, "alpha_bar": alpha_bar, "T": T}


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - noise a picture, and ask for the noise

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Two short functions: the noising step, and the loss that trains a network to undo it.

First complete `q_sample(x0, t, noise, alpha_bar)`: given clean images `x0` of shape `[batch, 3, H, W]`, integer steps `t` of shape `[batch]` (each image gets its own step),
noise of the same shape as `x0` and the `alpha_bar` array, return $x_t$ from the formula above.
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

Indexing `alpha_bar` with the tensor `t` picks one number per image. Give it three extra axes of length 1, so that it broadcasts over the channels and pixels.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why predict the noise?

The network never sees $x_0$ during sampling, only $x_t$ and the step.
If it can name the noise $\epsilon$ inside $x_t$, it can name the picture too: rearranging the formula, $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$.
So the training objective is the plain mean-squared error between the noise we added and the noise the network guesses, for a random step each time.
A network that always answers "zero" scores about 1, the variance of the noise; everything below that is the network telling the picture apart from the static.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the loss. Complete `diffusion_loss(model, x0, colour, shape, schedule, generator)`.
Draw one whole-numbered step per image, uniformly from $1\ldots T$, and Gaussian noise, both with `generator`.
Noise the images with your `q_sample`, ask the model with `model(x_t, steps, colour, shape)`, and return the mean-squared error between its answer and the noise (a scalar that still carries its gradient).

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

`t.randint` excludes its upper end. The schedule lives on the CPU: move `alpha_bar` to the images' device before you index it.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is one scene from the data we'll train on (we'll explain it below), noised to six steps with your `q_sample`.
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
##### Question - at which step would you start to believe that a network can still see what kind of picture this is?

<details>
<summary>Answer</summary>

There's no sharp line. At step 100 both shapes are obvious, at 250 you can still make them out, and at 500 the eye gives up, although a quarter of the original amplitude is still in there.
A network can average over more cells than your eye does, but the last few hundred steps are close to pure static for it as well.
So the early steps of *drawing* a picture, which go backwards from step 1000, are decided almost without seeing anything. All that the network has there is the prompt.

</details>

## Cross-attention: the door, from the inside

The denoiser is a UNet, and the prompt has to steer it. In Part 1 we read the attention table of a finished model; now we write the layer that fills it in.
Self-attention (as in [1.1]) lets every position of a sequence look at every other position. In cross-attention the two sides are different: the image cells look, and the words are looked at.

- every cell of the feature map makes a **query** from its own features;
- every word offers a **key** (what it can be found by) and a **value** (what it hands over);
- a cell compares its query with all the keys, turns the scores into shares with a softmax over the words, and receives the values in those shares.

$$\text{out} = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_\text{head}}}\right)V,\qquad Q\in\mathbb R^{\text{cells}\times d},\; K,V\in\mathbb R^{\text{words}\times d}.$$

A cell whose query matches no word still has to hand out shares that sum to one. Keep that in mind: a softmax has no way to say "none of these".
With several heads, each one does this on its own slice of the channels, and the results are put side by side.

Our toy prompt has three "words": a learned **start token**, a colour and a shape. The start token plays the part of Stable Diffusion's start-of-text token, which comes first in every prompt and means nothing.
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

Complete `CrossAttention.forward`. We've named four linear layers for you: `to_q` (applied to the image cells), `to_k` and `to_v` (applied to the words) and `to_out`.
In `forward(x, text)`, `x` is `[batch, cells, dim]` and `text` is `[batch, words, text_dim]`; return `[batch, cells, dim]`.

1. Project, and split the channels into `heads` slices of size `head_dim`.
2. Compute the shares from the formula above, separately for each head.
3. Keep a detached copy of the shares in `self.attn`, shape `[batch, heads, cells, words]`. Part 3 reads it.
4. Mix the values, put the heads back together and apply `to_out`.

The test compares your output with `F.scaled_dot_product_attention`, checks that your shares sum to one over the words, and checks that gradients still reach all four layers.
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
        self.attn = None  # filled in by forward: the attention probabilities, kept for Part 3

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

Bring queries, keys and values to `[batch, heads, positions, head_dim]`, with a `view` and a `transpose`.
If the output has the right shape but the wrong values, look at which axis your softmax sums over, and at whether you undid the transpose before merging the heads.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The toy: coloured shapes with an unmentioned grey neighbour

Every training picture is 32 × 32 and holds **two** objects, one on the left and one on the right. One is a circle, a square or a triangle in red, green, blue or yellow. The other is a **grey** shape.
The prompt names only the coloured object ("blue triangle"). The grey one is never mentioned, and its shape and place don't depend on the prompt.

We draw these scenes ourselves, so for every picture we also have two exact masks: the cells of the named object, and the cells of the grey one.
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
The training loop is an ordinary one, so we've written it. At every step it draws a fresh batch of scenes and calls your `diffusion_loss`.
One line is special: for a random 10% of the pictures it replaces **both** words by "no word" ids. This teaches the model what to draw without a prompt, and we'll need that when we sample.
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
        images, _, colour, shape = utils.make_scenes(batch_size, generator, device)
        drop = t.rand(batch_size, device=device, generator=generator) < 0.1
        colour = t.where(drop, utils.NULL_COLOUR, colour)
        shape = t.where(drop, utils.NULL_SHAPE, shape)
        loss = diffusion_loss(model, images, colour, shape, schedule, generator)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    return losses


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now train it. The model has 1.4 million parameters, and 8,000 steps of batch 128 take a few minutes on a GPU. A model that always answers "zero" stays on the dotted line.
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
fresh, _, right_colour, right_shape = utils.make_scenes(1000, t.Generator(device=device).manual_seed(99), device)
no_words = t.full_like(right_colour, utils.NULL_COLOUR), t.full_like(right_shape, utils.NULL_SHAPE)
for label, prompts in {"the right words": (right_colour, right_shape), "no words": no_words}.items():
    with t.no_grad():
        loss = diffusion_loss(tiny, fresh, *prompts, schedule, t.Generator(device=device).manual_seed(0))
    print(f"loss on 1,000 fresh scenes with {label}: {float(loss):.4f}")
fig, ax = plt.subplots(figsize=(7, 3.5))
smooth = np.convolve(losses, np.ones(50) / 50, mode="valid")
ax.plot(smooth)
ax.set(yscale="log", ylim=(None, 2), xlabel="training step", ylabel="noise-prediction loss (50-step mean)", title="Training the tiny diffusion model")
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
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">1.42M parameters, 8000 steps
mean loss over the first 50 steps 0.774, over the last 500 0.0038
loss on 1,000 fresh scenes with the right words: 0.0039
loss on 1,000 fresh scenes with no words: 0.0043</pre>

</details>

##### Question - how much of the drop below the dotted line does the model owe to the prompt? Compare the last two printed numbers.

<details>
<summary>Answer</summary>

Next to nothing. Without any words the loss is 0.0043, and with the right words 0.0039, while a model that always answers "zero" scores 1.
Most of the noise can be recognised without knowing what the picture shows. The background is flat, for example, so whatever varies there is noise.
The words can only help where the scene itself is hard to see, at the noisiest steps.

A low loss therefore doesn't tell you that the prompt works. For that we have to draw.

</details>

## Sampling: from static back to a picture

To draw a picture we start from pure noise $x_T$ and walk back. Two samplers do it with the same network.

**DDPM** (the ancestral sampler) undoes one noising step at a time. Given the model's noise estimate $\hat\epsilon$, the mean of the previous image is

$$\mu = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\hat\epsilon\right),$$

and we add fresh noise of variance $\tilde\beta_t = \beta_t\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}$, except at the last step $t=1$. It needs all $T=1000$ steps.

**DDIM** (without added noise, $\eta=0$) first guesses the clean image, $\hat x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\hat\epsilon)/\sqrt{\bar\alpha_t}$, clipped to $[-1,1]$,
and then jumps straight to *any* earlier step $t'$ by noising that guess again with the same $\hat\epsilon$:

$$x_{t'} = \sqrt{\bar\alpha_{t'}}\,\hat x_0 + \sqrt{1-\bar\alpha_{t'}}\,\hat\epsilon.$$

After the first draw nothing random happens, so **the same starting noise always gives the same picture**.
In Part 5 this property becomes our measuring instrument: change one word, keep the noise, and every difference between the two pictures is due to the word.

**Guidance.** We trained with the prompt dropped 10% of the time, so the model also knows how to draw without one. Classifier-free guidance runs both and pushes the answer away from the one without a prompt:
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
DDPM follows its formula line by line, so we give it to you. Look at the two places where it draws random numbers: once at the start, and then again at every step but the last.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def ddpm_sample(model, colour: t.Tensor, shape: t.Tensor, schedule: dict, guidance: float = 3.0, generator: t.Generator | None = None) -> t.Tensor:
    """Ancestral sampling: all T steps, with fresh noise at every step but the last."""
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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - draw with DDIM

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

This is the sampler that we'll use as a measuring instrument later on, so you should know exactly what it does.

Complete `ddim_sample(model, colour, shape, schedule, steps, guidance, generator)`. Use `steps + 1` evenly spaced timesteps from $T$ down to $0$, rounded to whole numbers. For each consecutive pair $(t, t')$:

1. get $\hat\epsilon$ from `predict_noise`;
2. guess the clean image $\hat x_0$ and clip it to $[-1, 1]$;
3. **make the two agree again.** Clipping changed $\hat x_0$, so $\hat x_0$ and $\hat\epsilon$ no longer add up to the $x_t$ we have. Solve the noising formula for the noise once more, with the clipped $\hat x_0$;
4. jump to $x_{t'}$ with the clipped guess and the corrected noise.

Return the final image, clamped. Nothing but the starting noise may be random.

Step 3 isn't in the DDIM paper, which doesn't clip. With guidance, the guesses often leave the range that pictures live in, and then it matters.
The test checks that you reproduce the one-image dataset with 10 *and* 50 steps, and that two runs with the same seed agree.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def ddim_sample(
    model, colour: t.Tensor, shape: t.Tensor, schedule: dict, steps: int = 10, guidance: float = 3.0, generator: t.Generator | None = None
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
    for now, nxt in zip(timesteps[:-1], timesteps[1:]):
        eps = predict_noise(model, x, t.full((x.shape[0],), now, device=dev), colour, shape, guidance)
        guess = ((x - (1 - alpha_bar[now]).sqrt() * eps) / alpha_bar[now].sqrt()).clamp(-1, 1)
        eps = (x - alpha_bar[now].sqrt() * guess) / (1 - alpha_bar[now]).sqrt()
        x = alpha_bar[nxt].sqrt() * guess + (1 - alpha_bar[nxt]).sqrt() * eps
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

With `steps = 10` the timesteps are 1000, 900, ..., 100, 0. At the last jump `alpha_bar[0] = 1`, so what comes out is the clean guess itself.
For step 3, rearrange $x_t = \sqrt{\bar\alpha_t}\,\hat x_0 + \sqrt{1-\bar\alpha_t}\,\hat\epsilon$.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** we'll draw the same 24 prompts three ways, with 1,000 DDPM steps, 50 DDIM steps and 10 DDIM steps. 
The check looks for one connected patch of at least 20 pixels in the prompted colour. To see what the check is worth, we also run it for a colour that we did *not* ask for, and on pictures of pure static.
How much do you lose when you call the network 100 times less often?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

colour = (t.arange(24) % 4).to(device)
shape = ((t.arange(24) // 4) % 3).to(device)
samples = {}
for label, sampler in {
    "DDPM, 1000 steps": lambda g: ddpm_sample(tiny, colour, shape, schedule, 3.0, g),
    "DDIM, 50 steps": lambda g: ddim_sample(tiny, colour, shape, schedule, 50, 3.0, g),
    "DDIM, 10 steps": lambda g: ddim_sample(tiny, colour, shape, schedule, 10, 3.0, g),
}.items():
    samples[label] = sampler(t.Generator(device=device).manual_seed(7))
samples["random static"] = t.rand(samples["DDIM, 10 steps"].shape, device=device) * 2 - 1
for label, pictures in samples.items():
    asked, other = (int(utils.solid_patch(pictures, wanted).sum()) for wanted in (colour, (colour + 1) % 4))
    print(f"{label:17s} a solid patch in the prompted colour: {asked:2d} of 24   in the next colour of the list: {other:2d} of 24")
del samples["random static"]
utils.plot_sampler_comparison(samples, colour, shape)
plt.show()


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
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">
DDPM, 1000 steps  a solid patch in the prompted colour: 24 of 24   in the next colour of the list:  0 of 24
DDIM, 50 steps    a solid patch in the prompted colour: 24 of 24   in the next colour of the list:  0 of 24
DDIM, 10 steps    a solid patch in the prompted colour: 24 of 24   in the next colour of the list:  0 of 24
random static     a solid patch in the prompted colour:  0 of 24   in the next colour of the list:  0 of 24</pre>

</details>

##### Question - what did the faster sampler cost, and which rows show the same pictures?

<details>
<summary>Answer</summary>

You lose next to nothing here: the prompted colour is present in all 24 pictures with each of the three samplers.
(A model that ignores the prompt and picks one of the four colours would get about 6.)
The 10-step shapes have rougher edges, and once in a while a smudge where two shapes compete.

The toy makes mistakes, too: "blue circle" gives two blue circles in every row.

All three start from the same noise, but DDPM adds fresh noise at every step and ends up somewhere else.
The two DDIM rows share everything but the number of steps, and you can see that they are nearly the same pictures: with the noise fixed, the prompt and the starting noise decide what you get.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

You built the forward process, the noise-prediction loss and the cross-attention block, trained a conditional diffusion model of your own, and drew from it with two samplers.
DDPM and DDIM are two ways of reading the same trained network.

You also know what the attention table is now: a softmax over the words, one row per cell. Each row sums to one whatever the words are, so a cell can't refuse to look. What does it do when the prompt names something that isn't there?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Lie to a small model
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Part 1 left three readings of the "green" map on the table, and on Stable Diffusion we couldn't separate them, because we had to judge the picture by eye and had no idea what the network does inside.
The toy has neither problem. We drew the scenes, so we know every mask exactly, and we can do something Stable Diffusion never lets us do: **show the model a picture and lie about it.**

Take a scene with a red circle in it, noise it with the forward process, and ask the denoiser for the noise twice: once with the true prompt "red circle", once with "blue circle". Same picture, same noise, one word changed.
The word "blue" now has no object anywhere in the picture.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - read the attention on a scene you drew

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Complete `attention_on_scenes(model, scenes, colour, shape, step, schedule, generator)`.

Noise all the scenes to the same `step` with your `q_sample` and noise from `generator`, and run the model once with the given words.
During that call your `CrossAttention` layers filled in their `.attn` (`[batch, heads, cells, words]`); `model.cross_attention_layers()` returns the five layers by name.
Average each layer over its heads, fold the cells back into a square with the words in front, and add the five layers up with your `aggregate_maps` at the pictures' own size.

Return `[batch, 3, 32, 32]`: one map for the start token, one for the colour word and one for the shape word, in that order.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def attention_on_scenes(
    model, scenes: t.Tensor, colour: t.Tensor, shape: t.Tensor, step: int, schedule: dict, generator: t.Generator | None = None
) -> t.Tensor:
    """Noise `scenes` to `step`, run `model` once with these words, and return each word's heat map: [batch, 3 words, 32, 32]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    steps = t.full((len(scenes),), step, device=scenes.device)
    noise = t.randn(scenes.shape, device=scenes.device, generator=generator)
    model(q_sample(scenes, steps, noise, schedule["alpha_bar"].to(scenes.device)), steps, colour, shape)
    maps = []
    for layer in model.cross_attention_layers().values():
        shares = layer.attn.mean(dim=1)  # over the heads: [batch, cells, words]
        side = math.isqrt(shares.shape[1])
        maps.append(shares.transpose(1, 2).reshape(len(scenes), -1, side, side))
    return aggregate_maps(maps, scenes.shape[-1])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_attention_on_scenes(attention_on_scenes, CrossAttention, make_schedule, q_sample)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

This is `word_heatmap` for all words at once, so the word axis stays: move it in front of the cells before you fold them. If your maps look like noise, you probably reshaped without moving the axis.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Scoring a map against a mask

Before we compare maps we need a number for "the map is on the object". The map is a soft picture and the mask a yes/no picture.
We turn the map into a yes/no picture as well: rescale it to run from $0$ to $1$ and keep the cells above a threshold.
(DAAM keeps everything above 0.4 of the map's maximum. We use half of the range between the lowest and the highest value, because our maps don't start at zero.) Then we measure **intersection over union**:

$$\text{IoU} = \frac{|\text{kept cells}\cap\text{mask}|}{|\text{kept cells}\cup\text{mask}|}.$$

It is $1$ for a perfect match and $0$ without overlap.

##### Question - before you trust a score, ask what it gives to a map that knows nothing about the word. How much would you get, roughly, in our scenes for (a) a map that keeps the whole picture, and (b) a map that keeps both objects?

<details>
<summary>Answer</summary>

(a) About 0.07, the share of the picture that the coloured object fills. Averaging the masks of thousands of scenes and using that as a map in every scene brings you to about 0.2.

(b) About 0.5, because half of what it keeps is wrong. That's a respectable number for a map that can't tell the two objects apart. So the IoU with the coloured object isn't enough: we'll report the IoU with the *grey* object next to it.
Map (b) would score 0.5 there as well.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - lie about the colour, and keep score

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 35-40 minutes on this exercise.
> ```

Two functions again: the score, and then the comparison that you'll score with it.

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

`amin` and `amax` accept several axes and `keepdim=True`. A constant map has a range of zero: make sure that it ends up with nothing kept and without a `nan`.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the comparison itself. Complete `lie_about_the_colour(model, scenes, colour, shape, schedule, steps, seed)`:

1. For every scene, draw a **false colour**: one of the other three, each equally likely, and never the true one. Use a generator seeded with `seed`.
2. For each noise level in `steps`, get the maps with the true colour word and with the false one. The shape word stays true. Everything except the colour word has to be the same in both runs. Think about what that means for the noise.
3. For each prompt, take the colour word's map, average it over the noise levels, and divide by the number of attention layers, so that a value in the map is a share between 0 and 1.

Return `false_colour, true_maps, false_maps`, where the maps are `[batch, 32, 32]`.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def lie_about_the_colour(
    model, scenes: t.Tensor, colour: t.Tensor, shape: t.Tensor, schedule: dict, steps: tuple[int, ...] = (100, 200, 300, 400), seed: int = 0
) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """The colour word's map under a true and a false prompt, on the same noisy scenes: (false_colour, true_maps, false_maps)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator(device=scenes.device).manual_seed(seed)
    offset = t.randint(1, 4, colour.shape, device=colour.device, generator=generator)  # 1, 2 or 3 colours further on
    false_colour = (colour + offset) % 4
    n_layers = len(model.cross_attention_layers())
    averages = []
    for word in (colour, false_colour):
        total = t.zeros(len(scenes), *scenes.shape[-2:], device=scenes.device)
        for step in steps:
            same_noise = t.Generator(device=scenes.device).manual_seed(seed + step)  # one seed per level, for both prompts
            total += attention_on_scenes(model, scenes, word, shape, step, schedule, same_noise)[:, 1]
        averages.append(total / (len(steps) * n_layers))
    return false_colour, *averages
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_lie_about_the_colour(lie_about_the_colour, CrossAttention, make_schedule)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Adding 1, 2 or 3 to a colour id and wrapping around at 4 never gives the same colour back. If the test says that something other than the word differs between the two runs, look at where each run gets its noise from.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the scene has one coloured object and one grey one. Where will the map of a false colour word be bright: on the coloured object, on the grey one, on the empty background, or nowhere?
And how will its shares compare with those of the true word?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

scenes, masks, scene_colour, scene_shape = utils.make_scenes(200, t.Generator(device=device).manual_seed(10), device)
false_colour, true_maps, false_maps = lie_about_the_colour(tiny, scenes, scene_colour, scene_shape, schedule)
true_words, false_words = ([utils.COLOUR_NAMES[c] for c in ids] for ids in (scene_colour, false_colour))
utils.plot_true_and_false_maps(scenes, masks, true_maps, false_maps, true_words, false_words)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_true_and_false.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In the second and third row, each column has one colour scale for both maps, so there you can compare brightness. The last row shows the false word's maps again, each stretched to its own range as in Part 1.
The white outline is the coloured object, the blue dashes are the grey one.

##### Question - what do you notice?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer</summary>

The false word lights up **the coloured object** in most columns. In a scene with a red square, the map of "blue" lies on the red square. It avoids the grey shape, which has a dashed outline here.
It isn't always that clean: in the last column, "green" lights up the grey triangle as well as the blue circle.

It is also dimmer than the true word's map, though the difference varies from scene to scene. With a colour scale of its own (the last row) you'd find it hard to tell from the map of a true word.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A rival that can't read

It's tempting to conclude that the network knows where a colour word belongs, and that the map shows us this knowledge. Before we say so, let's ask how good a map can get *without* the word.

##### Question - could you mark the coloured object in these noisy scenes yourself, without the prompt and without the network? What would you look for?

<details>
<summary>Answer</summary>

The coloured object is the only thing in the scene that isn't grey. In a grey cell the three channels are equal, and in a coloured cell they aren't.
Noise hides that in a single cell, but it averages out over neighbouring cells and over several noisy pictures of the same scene.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a map that never reads the word

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Turn this idea into a competitor. Complete `map_without_words(scenes, schedule, steps, seed)`:

1. noise the scenes to each of the `steps`, with fresh noise each time from one generator seeded with `seed` (on the scenes' device), and average the noisy pictures;
2. replace each cell by the average over its 3 × 3 neighbourhood (at the border, over the neighbours that exist);
3. return the difference between the largest and the smallest of the three channels, `[batch, 32, 32]`.

There is no prompt in the arguments, and no model either.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def map_without_words(scenes: t.Tensor, schedule: dict, steps: tuple[int, ...] = (100, 200, 300, 400), seed: int = 0) -> t.Tensor:
    """How colourful is each place of the noisy scenes? A heat map made without any prompt or network: [batch, 32, 32]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator(device=scenes.device).manual_seed(seed)
    total = t.zeros_like(scenes)
    for step in steps:
        noise = t.randn(scenes.shape, device=scenes.device, generator=generator)
        total += q_sample(scenes, t.full((len(scenes),), step, device=scenes.device), noise, schedule["alpha_bar"].to(scenes.device))
    smooth = F.avg_pool2d(total / len(steps), kernel_size=3, stride=1, padding=1, count_include_pad=False)
    return smooth.amax(dim=1) - smooth.amin(dim=1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_map_without_words(map_without_words, make_schedule)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`F.avg_pool2d` with a stride of 1 averages over neighbourhoods. By default it counts the padding as zeros: look for the option that turns this off.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** we now score three maps on 200 scenes: that of the true word, that of the false word, and yours, which has read neither. In which order will they come out, and how far apart?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

named, grey = masks[:, 0], masks[:, 1]
rows = {}
for label, maps in {"true word": true_maps, "false word": false_maps, "no word, no network": map_without_words(scenes, schedule)}.items():
    rows[label] = {
        "coloured object": mask_iou(maps, named),
        "grey object": mask_iou(maps, grey),
        "object of the next scene": mask_iou(maps, named.roll(1, 0)),
    }
toy_table = pd.DataFrame({label: {k: float(v.mean()) for k, v in row.items()} for label, row in rows.items()}).T
display(toy_table.round(3))
highest_true, highest_false = (maps.amax((1, 2)) for maps in (true_maps, false_maps))
print(f"highest share, on average: true word {float(highest_true.mean()):.2f}, false word {float(highest_false.mean()):.2f}")
print(f"the true word's is above the false word's in {float((highest_true > highest_false).float().mean()):.0%} of the scenes (guessing would give 50%)")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                     coloured object  grey object  object of the next scene
true word                      0.693        0.000                     0.153
false word                     0.599        0.019                     0.148
no word, no network            0.817        0.000                     0.127
highest share, on average: true word 0.30, false word 0.24
the true word's is above the false word's in 79% of the scenes (guessing would give 50%)</pre>

</details>

##### Question - what may you conclude from the fact that the map of a word lies exactly on the right object?

<details>
<summary>Answer</summary>

Only that there is something to find in that place, not that the word did the finding. Your map has read no prompt, and it fits the coloured object *better* than the true word's map does.
The false word's map says the same from the other side: its word describes nothing in the scene, and it still scores 0.60 where the true word gets 0.69.
The last column shows what a map is worth that knows nothing about this scene: about 0.15.

Does the network use the same trick as your map, "look for something that isn't grey"? We haven't shown that. But as long as such a simple explanation fits, the *place* of the map is no evidence that the network understood the word.

Two things do depend on the word: a little of the overlap (0.69 against 0.60) and the **size** of the shares, 0.30 against 0.24, and the true word's is higher in 79% of the scenes.
That figure compares two words on the same scene. It doesn't mean that you could look at a single map and tell whether its word is true.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

You showed your model scenes and lied about them. The map of a false colour word overlaps the coloured object almost as well as the map of the true one, and leaves the grey object alone.
And a map that never read the prompt overlaps it better than both.
So in these scenes, the place where a colour word's map lights up tells you "**here is the coloured object**". It doesn't tell you "**this word is true here**". Of that there are only weak traces: a little more overlap, and larger raw shares.

Remember the competitor that can't read. Whenever a map looks convincing, ask what a map without the word would have shown.

The toy was trained by us on two-object scenes, with three words per prompt. Stable Diffusion was trained on photographs and captions. What do its maps show for a word that the picture doesn't match?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Colours that weren't drawn
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Back to Stable Diffusion. In Part 1 we looked at one picture, and we picked it because it was odd. One odd picture proves nothing.
So how often does it happen that a word isn't drawn, and what do the maps of those words do as a rule?

To count, we need a rule that decides whether a word was drawn, and we need it *before* we look at the maps. Otherwise we'd be tempted to call a word "missing" whenever its map looks wrong. We don't have exact masks here.
But our prompts name their objects by colour, and colours can be measured: if the prompt says "green" and no pixel is green, there is no green cube.
(There may still be a cube in another colour. The rule is about the word "green", and not about the word "cube".)
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a rule for "drawn", "missing" and "unclear"

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

The rule looks for a colour, so it starts with a colour mask.

Complete `colour_mask(image, colour, min_saturation, min_value)`.
`image` is `[H, W, 3]` with values in $[0, 1]$, and `colour` is one of `"red"`, `"yellow"`, `"green"`, `"blue"`. Return a boolean `[H, W]` mask that is true where

- the **hue** (the angle on the colour wheel, in degrees) lies within `HUE_RANGES[colour]`, ends included;
- the **saturation** is above `min_saturation`, so that greys and pale pastels don't count;
- the **value** is above `min_value`, so that near-black doesn't count.

`utils.rgb_to_hsv(image)` returns the three as `[H, W]` tensors, with hues from 0 to 360. Red is the awkward one: it sits at the point where the circle closes, so its range is written as `(-20, 10)`.
The range ends at 10° because brown begins just above it, and this model likes to draw brown walls and wooden floors.
With an upper limit of 20°, a brown wall would count as something red.
An unknown colour name should raise an error.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

HUE_RANGES = {"red": (-20, 10), "yellow": (40, 70), "green": (90, 150), "blue": (200, 260)}  # degrees on the colour wheel


def colour_mask(image: t.Tensor, colour: str, min_saturation: float = 0.5, min_value: float = 0.35) -> t.Tensor:
    """Boolean [H, W] mask of the pixels whose hue is `colour`'s and that are saturated and bright enough."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    low, high = HUE_RANGES[colour]
    hue, saturation, value = utils.rgb_to_hsv(image)
    if low < 0:  # red wraps around 0 degrees: treat hues above 180 as negative angles
        hue = t.where(hue > 180, hue - 360, hue)
    return (hue >= low) & (hue <= high) & (saturation > min_saturation) & (value > min_value)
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

350° and -10° are the same red. Move the upper half of the circle down by 360° before you compare.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A single threshold would force a decision on every picture, including those with a dark green edge that might or might not be somebody's cube. So we use two. Complete `word_status(picture, colour)`:

- `"drawn"` if the colour fills at least `MIN_SHARE` (0.5%) of the cells of a 64 × 64 grid, by your `colour_mask` with its default limits;
- `"missing"` if it stays below `MIN_SHARE` even by a **lenient** mask with `min_saturation=0.3` and `min_value=0.1`, which also accepts pale and dark versions of the colour;
- `"unclear"` otherwise. We'll leave these words out, and say how many there were.

`utils.shrink(mask)` turns a `[512, 512]` mask into the 64 × 64 grid on which we also keep the heat maps. Deciding on that grid, and nowhere else, makes sure that every later comparison is about the same words.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

MIN_SHARE = 0.005


def word_status(picture: t.Tensor, colour: str) -> str:
    """Was something drawn in this colour? "drawn", "missing" or "unclear", for a [512, 512, 3] picture."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if utils.shrink(colour_mask(picture, colour)).float().mean() >= MIN_SHARE:
        return "drawn"
    lenient = colour_mask(picture, colour, min_saturation=0.3, min_value=0.1)
    return "unclear" if utils.shrink(lenient).float().mean() >= MIN_SHARE else "missing"
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_word_status(word_status)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Shrink the mask first and take the share of cells afterwards. Test the strict rule before the lenient one.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we draw. The prompts are all 12 ordered pairs of two different colours in "a ... ball next to a ... cube", and 8 of them again with the cube first, always followed by "simple flat illustration on a white background".
Each is drawn from the seeds 0 to 3. That makes 80 pictures with two colour words each.
`words` holds one record per colour word. Its fields are `prompt`, `seed`, `colour`, `noun`, `position` (of the token), `picture`, `status`, `heatmap`, `noun_heatmap` (the map of its object word), `mask` (the cells with its colour)
and `rival`, the record of the other colour word of the same prompt.

Before we use the rule, we try it where we know the answer: each prompt leaves out two of our four colours. How often does the rule call one of *those* "drawn"?

**Make a prediction first:** in Part 1, the map of the missing "green" was brightest on the yellow cone. Of all the missing words, what share will have its map on something in the *other* word's colour?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

words = utils.draw_colour_words(pipe, store, utils.sd_prompts(), (0, 1, 2, 3), word_heatmap, colour_mask, word_status)
print(pd.Series([word.status for word in words]).value_counts().to_dict(), "of", len(words), "colour words")
unasked = [word_status(word.picture, colour) for word in words[::2] for colour in HUE_RANGES if colour not in word.prompt.split()]
print(f'colours that the prompt does not name: {unasked.count("drawn")} of {len(unasked)} are "drawn"')
missing = [word for word in words if word.status == "missing"]
print(missing[0])
utils.show_colour_words(missing)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sd_missing_words.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">{'drawn': 108, 'missing': 38, 'unclear': 14} of 160 colour words
colours that the prompt does not name: 0 of 160 are "drawn"
ColourWord('yellow' in 'a red ball next to a yellow cube', seed 0: missing)</pre>

</details>

The rule never finds a colour that nobody asked for, so it isn't fooled by what else is in these pictures.

The figure shows **all** the missing words, in the order in which we drew them, not a selection. Above each map stands its picture with the prompt.

##### Question - what do you notice? Count the maps whose brightest part lies on something in the other word's colour, and compare with your prediction.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer</summary>

38 of the 160 words are missing, and 14 more are unclear. Sometimes the model leaves out one of the two objects, and sometimes it seems to give both the same colour.
The literature calls the first **catastrophic neglect** and the second a failure of **attribute binding** ([Chefer et al., 2023](https://arxiv.org/abs/2301.13826)). Our rule can't tell them apart, because it only knows colours.
More than half of the missing words are "blue", so keep in mind that we learn most about "blue" here.

The maps come in two kinds. Some clearly lie on something in the other word's colour: "yellow" lies on three red balls, "red" on a green block, "blue" on a yellow ball. Others are close to noise, with the faint outline of an object at best.
Hardly any of them marks an empty place where the missing object could have stood.

Did you also see that the pictures repeat? From the same starting noise, different prompts often give nearly the same layout, for example a single object cut off at the left edge.
So these aren't 38 independent cases. From here on, we print the main differences for each seed as well.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From looking to counting

You've just counted by eye, and somebody else would have counted a little differently. Let's hand the job to a rule: does the map's brightest spot fall inside the mask?
This is known as the **pointing game** ([Zhang et al., 2016](https://arxiv.org/abs/1608.00507)).
It says less than IoU about a map's shape, but it can be counted, and it asks the question we care about: where does the map *point*?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - where do the maps point?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25-30 minutes on this exercise.
> ```

Write the comparison and its control.
First, `points_into(heatmap, mask)`: average the `[64, 64]` map over each cell's 5 × 5 neighbourhood, so that one noisy cell can't win (at the border, average over the neighbours that exist),
and return whether the brightest cell of the result lies in the mask, as a `bool`.

Then `where_maps_point(words)`, a `DataFrame` with one row per word that can be judged:

- a **drawn** word has a target of its own, `word.mask`;
- for a **missing** word the target is what the picture shows *instead*, the rival's mask, provided that the rival was drawn. If it wasn't, skip the word;
- skip the unclear words.

Columns: `prompt`, `seed`, `colour`, `status`, then

- `own map`: does the word's map point into the target? Write 1.0 for yes and 0.0 for no, so that we can average;
- `other pictures`: a control for "maps tend to be bright where objects tend to be".
  Take the maps of the *same colour word* from the pictures that have **another prompt and another seed**, whatever their status, and give the share of them that points into this target. (Why another seed as well?
  Two pictures that start from the same noise often share their layout, even if the prompts differ.)
- `highest share`: the highest value of the word's map before any stretching, as a share per table. The maps are sums over `utils.N_TABLES` tables.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def points_into(heatmap: t.Tensor, mask: t.Tensor) -> bool:
    """Does the brightest spot of a [64, 64] heat map, smoothed over 5 x 5 cells, lie in the mask?"""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    smooth = F.avg_pool2d(heatmap[None, None], kernel_size=5, stride=1, padding=2, count_include_pad=False)
    return bool(mask.flatten()[smooth.argmax()])
    # END SOLUTION


def where_maps_point(words: list) -> pd.DataFrame:
    """One row per drawn word (target: its own mask) and per missing word whose rival was drawn (target: the rival's mask)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows = []
    for word in words:
        if word.status == "drawn":
            target = word.mask
        elif word.status == "missing" and word.rival.status == "drawn":
            target = word.rival.mask
        else:
            continue
        others = [w for w in words if w.colour == word.colour and w.prompt != word.prompt and w.seed != word.seed]
        rows.append({
            "prompt": word.prompt,
            "seed": word.seed,
            "colour": word.colour,
            "status": word.status,
            "own map": float(points_into(word.heatmap, target)),
            "other pictures": np.mean([points_into(w.heatmap, target) for w in others]),
            "highest share": float(word.heatmap.max()) / utils.N_TABLES,
        })
    return pd.DataFrame(rows)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_points_into(points_into)
    tests.test_where_maps_point(where_maps_point, points_into)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

You've smoothed over neighbourhoods before, in `map_without_words`. Here zeros from the padding would push the peak away from the border.
`argmax` without an axis gives a position in the flattened map. The control is a mean over a list of yes/no answers.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You have a count by eye for the missing words. Now the rule counts, with the control beside it, and for the drawn words too.

We add a competitor that can't read, as in Part 3. `utils.colourful_places(picture)` measures for each cell how far apart its three colour channels are. It's the same for both words of a prompt, because it knows neither.

**Make a prediction first:** for which words will the attention map beat the competitor that can't read: for the drawn ones, for the missing ones, for both or for neither?

(The error bars are 95% bootstrap intervals, as in [0.7]. `utils.bootstrap_by_prompt` resamples whole *prompts*, because the pictures of one prompt aren't independent of each other.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pointing = where_maps_point(words)
judged = [word for word in words if word.status == "drawn" or (word.status == "missing" and word.rival.status == "drawn")]  # the same words, in the same order
targets = [word.mask if word.status == "drawn" else word.rival.mask for word in judged]
pointing.insert(6, "no word", [float(points_into(utils.colourful_places(word.picture), target)) for word, target in zip(judged, targets)])
table = pointing.groupby("status")[["own map", "other pictures", "no word", "highest share"]].mean()
table.insert(0, "words", pointing.groupby("status").size())
display(table.round(3))
pointing["gap"] = pointing["own map"] - pointing["other pictures"]
for status, part in pointing.groupby("status"):
    mean, low, high = utils.bootstrap_by_prompt(part, "gap")
    print(f"{status:8s} own map - other pictures = {mean:+.2f}, 95% interval {low:+.2f} to {high:+.2f}; by seed {part.groupby('seed')['gap'].mean().round(2).tolist()}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
for x, status in enumerate(("drawn", "missing")):
    part = pointing[pointing.status == status]
    for offset, column, shade in ((-0.26, "own map", utils.BLUE), (0, "other pictures", utils.GREY), (0.26, "no word", "#d9c27a")):
        mean, low, high = utils.bootstrap_by_prompt(part, column)
        axes[0].bar(x + offset, mean, width=0.24, color=shade, label={"no word": "a map that can't read"}.get(column, column) if x == 0 else None)
        axes[0].errorbar(x + offset, mean, yerr=[[mean - low], [high - mean]], color="black", capsize=3, lw=1)
    spread = np.random.default_rng(0).uniform(-0.12, 0.12, len(part))
    axes[1].scatter(x + spread, part["highest share"], s=22, alpha=0.7, color=utils.BLUE if status == "drawn" else utils.ORANGE)
axes[0].set(ylim=(0, 1.2), ylabel="share of maps that point into the target", title="Where does the map point?")
axes[0].set_xticks([0, 1], ["drawn words,\ntarget: own colour", "missing words,\ntarget: the other word's colour"])
axes[0].legend(fontsize=8.5, loc="upper center", ncols=3)
axes[1].set(ylabel="highest share in the map", title="How bright is it before stretching?", ylim=(0, None))
axes[1].set_xticks([0, 1], ["drawn words", "missing words"])
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sd_where_maps_point.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">         words  own map  other pictures  no word  highest share
status                                                         
drawn      108    0.815           0.186    0.676          0.012
missing     34    0.471           0.142    0.941          0.007
drawn    own map - other pictures = +0.63, 95% interval +0.53 to +0.72; by seed [0.71, 0.55, 0.71, 0.56]
missing  own map - other pictures = +0.33, 95% interval +0.10 to +0.51; by seed [0.44, 0.37, 0.47, 0.15]</pre>

</details>

##### Question - what does each panel say about the three readings from Part 1?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer</summary>

**Left.** 81% of the drawn words point at a place that has their colour. Almost half of the missing words (16 of 34) point at the *other* word's colour, which is not what they ask for.
Maps of the same word from other pictures hit these targets in only 19% and 14% of the cases, so this isn't just a habit of being bright in certain places.
The interval of the difference is wide for the missing words (+0.10 to +0.51) but stays above zero, and the difference is positive for each of the four seeds.

**The competitor that can't read** says what these hits are worth. For the missing words it finds the other word's colour in 94% of the cases, because that colour is usually the only one in the picture.
The attention map does nothing there that would need the word.
For the drawn words it gets 68%, so there the attention map (81%) is ahead, though we haven't tested whether that lead would hold up on more pictures. In Part 5 we'll put the word's map up against the map of another word from the same picture.

A map that lands on something is no evidence that the word was drawn.

**Right.** The missing words have smaller shares: their highest value is 0.007 on average, against 0.012 for the drawn words. That supports a weak form of reading 1 ("it's nothing"), and it's what we saw in the toy.
But the two groups overlap, and no threshold separates them. Look at the scale as well: even a drawn colour word gets one or two percent of a cell's attention. Most of it goes to the start token.

Reading 2 ("it's about the picture, not the word") and reading 3 ("it's where the word acts") are both still possible. To separate them, we have to do something to the word.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

You fixed a rule for missing words before looking at their maps, applied it to 160 colour words, and looked at every one that the rule picked.
Almost half of the missing words' maps point at something that the word doesn't describe, more than three times the rate in other pictures, and half as often as a map that can't read.
Their raw shares are smaller, but not by enough to tell them apart one by one.

So a map can show a definite place for a word that has no place in the picture. The next question is whether the word nevertheless *does* something there.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Take the word away
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In Part 4, a map of "blue" lay on a yellow ball, and nothing in the picture was blue. Does the word do anything to the ball?

A map can be right about where a word was *looked at* and still say nothing about what the word *does*. To find that out we have to interfere.
The instrument is the property of DDIM from Part 2: from the same starting noise, the same prompt gives the same picture. If we change one word and keep the noise, then whatever changes in the picture was caused by that word.

##### Question - a colleague measures the effect of deleting "red" by the share of red pixels that disappear. Can you think of an edit that changes every single red pixel, and that scores zero?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer</summary>

Move the ball. If the red ball jumps from the left to the right, the number of red pixels is the same before and after, and the colleague reports "no effect".

The total area of a colour says *how much* of it there is and forgets *where*. But our question is about places: does the picture change where the map was bright? So we have to compare two maps, cell by cell.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - where did the picture change, and did the map know?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Three short functions: delete the word, find out where the picture changed, and compare that with the map.

Complete `remove_word(prompt, word)`: return the prompt without the **first whole word** equal to `word`. Words are separated by single spaces, and the result should be too.
"a" must remove the word `a`, not a letter inside "ball". Punctuation belongs to its word: "cube" doesn't match `cube,`. If the word isn't there, return the prompt unchanged.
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

Split into words and work on the list. A string's `.replace` would also hit the `a` in "ball".

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the other two:

- `change_map(before, after, size)`: how much each place changed.
  Take the absolute difference of two `[H, W, 3]` pictures, average it over the three colour channels, and average that over the pixels of each cell of a `size × size` grid.
- `agreement(heatmap, change)`: the Pearson correlation between two maps of the same shape, over all their cells.
  It is 1 if the change follows the map exactly, 0 if they have nothing to do with each other, and it doesn't care how either map is scaled. If one of the maps is constant, return 0.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def change_map(before: t.Tensor, after: t.Tensor, size: int = 64) -> t.Tensor:
    """Mean absolute difference between two [H, W, 3] pictures in each cell of a size x size grid."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    difference = (after - before).abs().mean(dim=-1)
    return F.avg_pool2d(difference[None, None], (before.shape[0] // size, before.shape[1] // size))[0, 0]
    # END SOLUTION


def agreement(heatmap: t.Tensor, change: t.Tensor) -> float:
    """Pearson correlation between two maps, over their cells."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    a, b = heatmap - heatmap.mean(), change - change.mean()
    norms = a.norm() * b.norm()
    return float((a * b).sum() / norms) if norms > 1e-12 else 0.0
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_change_map(change_map)
    tests.test_agreement(agreement)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Take the absolute value before you average anything, or an increase in one channel cancels a decrease in another. For the correlation, subtract each map's mean and divide the sum of the products by both norms.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we delete each colour word in turn, drawn and missing alike, and draw again from the same noise.
The figure shows the first drawn and the first missing word of the list: the picture, the word's map, the picture without the word, and where it changed.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

drawn = [word for word in judged if word.status == "drawn"]
deleted = utils.redraw(pipe, store, judged, lambda word: dict(prompt=remove_word(word.prompt, word.colour)), "without the word")

fig, axes = plt.subplots(2, 4, figsize=(9.5, 5))
for row, word in zip(axes, (drawn[0], next(word for word in judged if word.status == "missing"))):
    after = deleted[word.key]
    for ax, image, title in zip(
        row,
        (word.picture, word.heatmap, after, change_map(word.picture, after)),
        (word.prompt.split(",")[0], f'map of "{word.colour}" ({word.status})', f'same noise, no "{word.colour}"', "where it changed"),
    ):
        ax.imshow(image, cmap="inferno")
        ax.set_title(title, fontsize=8.5)
        ax.axis("off")
plt.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sd_delete_two_words.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - what do you notice? Did each map know where the picture would change?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer</summary>

Top row: we deleted "red", and the balls are gone altogether. The change is large where the map was bright, on the three balls.
But it's large on the left as well, where the green block got a new shape, and the map of "red" had nothing to say about that.

Bottom row: we deleted "yellow", a word that wasn't drawn. The map was bright on the red balls. The balls moved a little and are still red; what changed are thin strips along their edges.

One example of each kind proves nothing, of course. Let's score them all.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - own map against rival

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25-30 minutes on this exercise.
> ```

Something always changes, and it tends to change where something is drawn. So a high agreement by itself is cheap. The word's own map has to beat competitors that know less than it does.

Write `own_against_rival(words, after)`. `after[word.key]` is the picture drawn without the word.
Return a `DataFrame` with one row per word, the columns `prompt`, `seed`, `colour`, `status`, and the agreement of the change with four maps:

- `own`: the word's own map;
- `rival`: the map of the other colour word of the same prompt. This is the matched control: the same kind of word, in the same picture, looked at by the same cells;
- `other pictures`: the maps of the same colour word from the pictures with another prompt and another seed, as in `where_maps_point`. Give the mean of their agreements;
- `colour mask`: `word.mask` as numbers, 1 where the picture has the word's colour and 0 elsewhere. This one uses no attention at all: whoever wants to know where "red" acts just looks for red things.

Add a last column, `own - rival`, the difference *within* each row. It's the number we'll build the conclusion on.
Two averages with overlapping intervals can hide a difference that shows up in almost every pair, so we take the difference first and average afterwards.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def own_against_rival(words: list, after: dict) -> pd.DataFrame:
    """How well four maps agree with the change that deleting each word caused, and the paired difference own - rival."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows = []
    for word in words:
        change = change_map(word.picture, after[word.key])
        others = [w for w in words if w.colour == word.colour and w.prompt != word.prompt and w.seed != word.seed]
        row = {
            "prompt": word.prompt,
            "seed": word.seed,
            "colour": word.colour,
            "status": word.status,
            "own": agreement(word.heatmap, change),
            "rival": agreement(word.rival.heatmap, change),
            "other pictures": np.mean([agreement(w.heatmap, change) for w in others]),
            "colour mask": agreement(word.mask.float(), change),
        }
        row["own - rival"] = row["own"] - row["rival"]
        rows.append(row)
    return pd.DataFrame(rows)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_own_against_rival(own_against_rival, change_map, agreement)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Compute each word's change map once and reuse it for all four columns. If the test complains about the other pictures, compare with your `where_maps_point`: the same colour, a different prompt *and* a different seed.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One more thing decides whether this is a fair fight. If the rival itself wasn't drawn, its map has no object of its own, and it's a weak opponent.
So we report the words whose rival was drawn separately, and **those are the main result**.

**Make a prediction first:** for which words will `own - rival` be clearly above zero: for the drawn ones, for the missing ones, for both or for neither?
And will the word's map do better than the `colour mask`, which knows nothing about attention?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

scored = own_against_rival(judged, deleted)
scored["average change"] = [float(change_map(word.picture, deleted[word.key]).mean()) for word in judged]
scored["group"] = [word.status + (", rival drawn" if word.rival.status == "drawn" else ", rival not drawn") for word in judged]
groups = scored.groupby("group")
table = groups[["own", "rival", "other pictures", "colour mask", "average change"]].mean()
table.insert(0, "words", groups.size())
display(table.round(3))
for group, part in groups:
    mean, low, high = utils.bootstrap_by_prompt(part, "own - rival")
    print(f"{group:24s} own - rival = {mean:+.2f}, 95% interval {low:+.2f} to {high:+.2f}; own map ahead in {float((part['own - rival'] > 0).mean()):.0%}")
    print(f"{'':24s} by seed {part.groupby('seed')['own - rival'].mean().round(2).tolist()}")

fig, ax = plt.subplots(figsize=(4.8, 4.4))
for status, shade in (("drawn", utils.BLUE), ("missing", utils.ORANGE)):
    part = scored[scored.group == f"{status}, rival drawn"]
    ax.scatter(part["rival"], part["own"], s=24, alpha=0.75, color=shade, label=f"{status} words (rival drawn)")
ax.axline((0, 0), slope=1, color="black", ls=":", lw=1)
ax.set(xlabel="agreement of the rival word's map", ylabel="agreement of the word's own map", title="Whose map knows where the deletion acts?", xlim=(-0.5, 1), ylim=(-0.5, 1))
ax.legend(loc="lower right")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sd_own_against_rival.png" width="480">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                        words    own  rival  other pictures  colour mask  average change
group
drawn, rival drawn         62  0.432  0.206           0.043        0.516           0.119
drawn, rival not drawn     46  0.414  0.318           0.059        0.431           0.130
missing, rival drawn       34  0.154  0.208           0.021        0.006           0.051
drawn, rival drawn       own - rival = +0.23, 95% interval +0.16 to +0.29; own map ahead in 81%
                         by seed [0.12, 0.29, 0.15, 0.29]
drawn, rival not drawn   own - rival = +0.10, 95% interval +0.01 to +0.18; own map ahead in 59%
                         by seed [0.05, 0.02, 0.14, 0.15]
missing, rival drawn     own - rival = -0.05, 95% interval -0.12 to +0.01; own map ahead in 35%
                         by seed [-0.06, -0.01, -0.11, -0.05]</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - when can you trust the map of a colour word, going by these numbers? And what does the "colour mask" column do to that trust?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer</summary>

**For a drawn word, the map does know something about this word.** Where both words were drawn, its agreement with the change is 0.43, against 0.21 for the rival's map.
The difference is +0.23, its interval (+0.16 to +0.29) excludes zero, and it's positive for each of the four seeds. Maps from other pictures are close to zero.
Where the rival wasn't drawn, the difference is smaller (+0.10). So the result doesn't come from weak opponents.

**For a missing word, we found no sign that it does.** The word's own map does no better than the rival's (-0.05), and the interval ends just above zero (+0.01), so if the word's own map has an advantage, it's a tiny one.
Both maps still beat the maps from other pictures. That is reading 2: these maps know the *picture*, but not the *word*.
Deleting a missing word also changes the picture less than half as much as deleting a drawn one.

**And the colour mask is sobering.** Whoever just looks for red things predicts the effect of deleting "red" *better* than the attention map does: 0.52 against 0.43 where both words were drawn.
For missing words you'd need the map, because there are no red things to look for, and there it doesn't beat another word's map.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the map add anything?

The colour mask wins the direct comparison. That doesn't mean yet that the map is useless next to it: the loser of a comparison can still know something that the winner doesn't.

##### Question - how would you find out whether the attention map knows something that the colour mask doesn't? And which map would you try in its place, to make sure that it's *this word's* map that helps?

<details>
<summary>Answer</summary>

Predict the change from both maps together, and see whether that beats the mask alone. A second map can never make a fit worse on the data it was fitted to, so the comparison only counts on prompts that weren't used for the fit.
As controls, put another map in the same place: the rival word's map from the same picture, and the map of the same word from another picture.

</details>

The next cell does this. For each prompt, `utils.held_out_agreement` fits a weighted sum of the maps on the *other* 19 prompts and measures its agreement with the change on this one.

**Make a prediction first:** which of the three additions will help: the word's own map, the rival's map, or the map from another picture?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def from_another_picture(word):
    """The first map of the same colour word from a picture with another prompt and another seed."""
    return next(w.heatmap for w in words if w.colour == word.colour and w.prompt != word.prompt and w.seed != word.seed)


changes = {word.key: change_map(word.picture, deleted[word.key]) for word in drawn}
held_out = utils.held_out_agreement(drawn, changes, {
    "colour mask alone": lambda word: [word.mask],
    "mask + own map": lambda word: [word.mask, word.heatmap],
    "mask + rival's map": lambda word: [word.mask, word.rival.heatmap],
    "mask + map from another picture": lambda word: [word.mask, from_another_picture(word)],
})
for name in held_out.columns[2:]:
    held_out["gain"] = held_out[name] - held_out["colour mask alone"]
    mean, low, high = utils.bootstrap_by_prompt(held_out, "gain")
    print(f"{name:32s} agreement {held_out[name].mean():.3f}, gain {mean:+.3f}, 95% interval {low:+.3f} to {high:+.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">colour mask alone                agreement 0.480, gain +0.000, 95% interval +0.000 to +0.000
mask + own map                   agreement 0.502, gain +0.022, 95% interval +0.012 to +0.032
mask + rival's map               agreement 0.502, gain +0.022, 95% interval +0.011 to +0.032
mask + map from another picture  agreement 0.481, gain +0.001, 95% interval -0.001 to +0.002</pre>

</details>

<details>
<summary>Answer: what do the three gains say?</summary>

The word's own map does add something: +0.022, and the interval excludes zero. If we had stopped at "the mask wins" and called the map useless, we would have been wrong.

But the *rival's* map adds exactly as much. So what the mask was missing is something about the picture, for example where the other objects are, and nothing about this particular word.
A map from another picture adds nothing, which shows that the gain isn't just the freedom of one more weight.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Delete the word, or only the looks at it

So as a guide to where an edit will land, the attention map loses to a plain search for the word's colour. But the map was never made to compete with a colour search.
It's supposed to show how the word gets into the picture, so let's test that directly.

Deleting a word from the prompt is a big step. The text encoder then reads a different sentence, and anything it writes may change.
The heat map claims something narrower: it shows the *looks* at one token, the column of the attention table that belongs to "red".

We can take away exactly that and nothing else. Keep the prompt, let the encoder read all of it, but forbid every cell, in all 16 layers and at all 20 steps, to look at the token "red".
The cells share their attention between the other tokens instead. If the map shows how the word gets into the picture, then blocking the looks should do what deleting the word does.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - block the looks at a token

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Complete `block_looks(scores, positions)`. `scores` is `[heads, cells, tokens]`, the values of $QK^\top/\sqrt{d_\text{head}}$ *before* the softmax. Return the shares, `[heads, cells, tokens]`, such that

- the tokens in `positions` get exactly 0 from every cell and head;
- each cell's other shares keep their proportions, and add up to 1 again.

Don't change `scores` itself. `utils.CaptureProcessor` calls your function inside Stable Diffusion, for the half of the batch that sees the prompt.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def block_looks(scores: t.Tensor, positions: list[int]) -> t.Tensor:
    """Attention shares [heads, cells, tokens] when no cell may look at the tokens in `positions`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    blocked = scores.clone()
    blocked[..., positions] = -float("inf")
    return blocked.softmax(dim=-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_block_looks(block_looks)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

What score does a token need so that its exponential is zero? If you set the *shares* to zero after the softmax, the rest no longer adds up to one.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We measure both interventions with the rule from Part 4: after the change, is the word's colour still `"drawn"`?
We ask this for the drawn words only, where there is a colour to lose, and to save time only in the pictures from the seeds 0 and 1. As a control we block the looks at a token that names nothing, the prompt's first "a".

**Make a prediction first:** you'll see how many of the colours survive when their word is deleted. How many will survive when the word stays in the prompt and only the looks at it are blocked: fewer, about as many, or more?

First the pictures themselves, for the first drawn word of each colour in our list.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

store.block_looks = block_looks
two_seeds = [word for word in drawn if word.seed < 2]
blocked = utils.redraw(pipe, store, two_seeds, lambda word: dict(blocked=[word.position]), "looks blocked")
first_a = utils.redraw(pipe, store, two_seeds, lambda word: dict(blocked=[1]), "looks at 'a' blocked")

one_each = [next(word for word in two_seeds if word.colour == colour) for colour in HUE_RANGES]
utils.show_blocked_words(one_each, {"word deleted": deleted, "word there,\nlooks blocked": blocked})
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sd_blocked_words.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - what do you notice? Compare the second and the third row.

<details>
<summary>Answer</summary>

With the word deleted, its colour is gone in all four columns. (The last two pictures of that row are the same, because without their colour words both prompts read "a ball next to a red cube".)

With the word in the prompt and all looks at it blocked, the three red balls are back in the same places, there's yellow in the second picture, and the green block stands at the left edge again. Only the blue ball is missing.

</details>

Four pictures aren't a result. Here is the count for all 54 words, by colour.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def survives(word, after: dict) -> bool:
    return word_status(after[word.key], word.colour) == "drawn"


survivors = pd.DataFrame({
    label: {colour: sum(survives(word, after) for word in two_seeds if word.colour == colour) for colour in HUE_RANGES}
    for label, after in {"word deleted": deleted, "looks at the word blocked": blocked, "looks at the first 'a' blocked": first_a}.items()
}).T
survivors["all"] = survivors.sum(axis=1)
survivors.loc["(words)"] = [sum(word.colour == colour for word in two_seeds) for colour in HUE_RANGES] + [len(two_seeds)]
print("How many of the colours are still drawn?")
display(survivors)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">How many of the colours are still drawn?
                                red  yellow  green  blue  all
word deleted                      0       1      0     0    1
looks at the word blocked        17       9     10     3   39
looks at the first 'a' blocked   18      14     15     4   51
(words)                          20      14     16     4   54</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - no cell has looked at the word, and its colour is still there. How can that be? Name a place where the information could come from, and an experiment that would check it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer</summary>

Deleting the word removes 53 of the 54 colours. Blocking every look at it removes 15.
The control removes 3, so blocking the word does have an effect, but in **39 of 54 pictures the colour is still there, although no cell has ever looked at its word**.
For each of the four colours, more than half survive.

So the map of "red" can't be the whole story of how "red" gets into the picture. In both experiments no cell sees the word's own token. They differ in the vectors of the *other* tokens:
after the deletion the encoder has never read "red", and under the block it has.
So something in those vectors must keep the colour alive.
The text encoder is a transformer, and it reads the prompt before the UNet sees it. The vector that it writes for "ball" can depend on the "red" in front of it.

To check this, look at whether the vectors of the other tokens change when the colour word changes. Then give the UNet vectors that contradict each other: the word's own token says one colour, and the others have heard of another.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Who else knows about "red"?

The UNet never sees the words themselves. It sees 77 vectors, one per token position, and the text encoder that writes them is a transformer that reads from left to right (as in [1.1]).
Let's look at which of those vectors depend on the colour word: encode the prompt twice, once with "red" and once with "blue", and compare the two position by position.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

text = drawn[0].prompt
names = ["(start)", *(token.removesuffix("</w>") for token in pipe.tokenizer.tokenize(text)), "(end)", "(padding)"]
one, two = (utils.embed(pipe, text.replace(drawn[0].colour, colour, 1)).float() for colour in ("red", "blue"))
change = 1 - F.cosine_similarity(one, two, dim=-1)[: len(names)].cpu()
utils.plot_who_knows(names, change, 'How much each token\'s vector changes when "red" becomes "blue"')
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sd_who_knows.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - what do you notice on the left and on the right of the colour word?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer</summary>

To the left of the colour word nothing changes at all: the encoder reads from left to right, so "a" was written before it had seen the colour. To the right **everything** changes.
"ball" is a different vector in a prompt about a red ball than in one about a blue ball, and so are "next", "to" and even "cube", the end token and the padding.

So the prompt doesn't have one token that says "red". It has one that says it by name, and dozens that have heard of it. The heat map of "red" shows the looks at the first kind only.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a contest between the two routes

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25-30 minutes on this exercise.
> ```

So there are two routes by which "red" can reach the picture: through **its own token**, whose looks the heat map shows, and through **the other tokens**, whose vectors were written after the encoder had read "red".
Which of the two does the picture follow? We can find out by making them contradict each other.

Take a prompt with "red" in it, and a second prompt that has "blue" in the same place and is the same otherwise.
Both have the same number of tokens, so every vector of one prompt has a partner at the same position in the other. Now exchange a single pair, the vectors of the two colour words:

| | the word's own token says | all the other tokens have heard |
|---|---|---|
| **mixture 1** | "red" | "blue" |
| **mixture 2** | "blue" | "red" |

First complete `swap_tokens(base, donor, positions)`. Both inputs are `[77, 768]`. Return a new tensor with the vectors of `donor` at `positions`, and those of `base` everywhere else.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def swap_tokens(base: t.Tensor, donor: t.Tensor, positions: list[int]) -> t.Tensor:
    """`base` with the vectors at `positions` taken from `donor`: [77, 768]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    out = base.clone()
    out[positions] = donor[positions]
    return out
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_swap_tokens(swap_tokens)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Then the referee. Complete `who_wins(words, mixture_1, mixture_2)`. `mixture_1[word.key]` is the picture that mixture 1 gave for `word`, drawn from the seed of the original picture.
The first colour is `word.colour`, and `utils.second_colour(word)` is the one that the second prompt names instead. (It's one of the two colours that the original prompt doesn't use.)

Return a `DataFrame` with two rows per word, mixture 1 before mixture 2, and the columns `prompt`, `seed`, `mixture` (1 or 2), then

- `own token`: 1.0 if the colour that the word's **own** token names is `"drawn"` in this picture, by your `word_status`, and 0.0 otherwise;
- `other tokens`: the same for the colour that all the **other** tokens have heard of. Both columns can be 1, and both can be 0;
- `other word`: a control. A mixture could simply wreck the picture, and then the loss of a colour wouldn't tell us anything. So look for the colour of the prompt's other colour word, `word.rival`, which nobody contradicts.
  If the rival wasn't drawn in the *original* picture, there's nothing to lose, so use `np.nan`.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def who_wins(words: list, mixture_1: dict, mixture_2: dict) -> pd.DataFrame:
    """Two rows per word: whose colour is drawn when the word's own token and the other tokens contradict each other?"""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows = []
    for word in words:
        second = utils.second_colour(word)
        for number, after, own, others in ((1, mixture_1, word.colour, second), (2, mixture_2, second, word.colour)):
            picture = after[word.key]
            drawn = {colour: float(word_status(picture, colour) == "drawn") for colour in (own, others, word.rival.colour)}
            rows.append({
                "prompt": word.prompt,
                "seed": word.seed,
                "mixture": number,
                "own token": drawn[own],
                "other tokens": drawn[others],
                "other word": drawn[word.rival.colour] if word.rival.status == "drawn" else np.nan,
            })
    return pd.DataFrame(rows)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_who_wins(who_wins)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Write down for each mixture which of the two colours belongs to which column: they trade places between mixture 1 and mixture 2. `word.rival.status` is about the original picture, and `word_status(picture, ...)` about the new one.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** one vector says "red" by name. The others only stand near it, and they have read "blue". Whose colour will be drawn more often?
And where will the heat map of the token "red" be bright in a picture in which the others win? Write down which difference would convince you before you run the cell.

We use all the drawn words of the four seeds. The top of the figure isn't a selection of nice pictures: it shows the first word in our list for which the other tokens win, and the first one for which the word's own token wins.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def mixtures(word) -> tuple[t.Tensor, t.Tensor]:
    """Mixture 1 (own token: first colour, the others: second colour) and mixture 2 (the other way round)."""
    first, second = utils.embed(pipe, word.prompt), utils.embed(pipe, utils.second_prompt(word))
    return swap_tokens(second, first, [word.position]), swap_tokens(first, second, [word.position])


second_pictures = utils.redraw(pipe, store, drawn, lambda word: dict(prompt=utils.second_prompt(word)), "second prompt")
mixture_1, own_token_maps = utils.redraw(pipe, store, drawn, lambda word: dict(embedding=mixtures(word)[0]), "mixture 1", word_heatmap)
mixture_2 = utils.redraw(pipe, store, drawn, lambda word: dict(embedding=mixtures(word)[1]), "mixture 2")
contest = who_wins(drawn, mixture_1, mixture_2)
one, two = (contest[contest["mixture"] == number].reset_index(drop=True) for number in (1, 2))

winners = {"The other tokens win": one["other tokens"] > one["own token"], "The word's own token wins": one["own token"] > one["other tokens"]}
examples = {f"{title} (the first of {sum(won)} such pictures out of {len(one)})": drawn[int(won.argmax())] for title, won in winners.items() if won.any()}

# Mixture 1, where the others win: what does the losing token look at?
losers = []
for word, won in zip(drawn, winners["The other tokens win"]):
    if won:
        target = utils.shrink(colour_mask(mixture_1[word.key], utils.second_colour(word)))
        others = [w for w in drawn if w.colour == word.colour and w.prompt != word.prompt and w.seed != word.seed]
        own = float(points_into(own_token_maps[word.key], target))
        losers.append({"prompt": word.prompt, "own map": own, "other pictures": np.mean([points_into(own_token_maps[w.key], target) for w in others])})
losers = pd.DataFrame(losers)
utils.plot_contest(examples, second_pictures, mixture_1, own_token_maps, contest, losers)
plt.show()

for number, part in contest.groupby("mixture"):
    won, lost = (int((part[a] > part[b]).sum()) for a, b in (("other tokens", "own token"), ("own token", "other tokens")))
    both, kept = int((part["own token"] * part["other tokens"]).sum()), part["other word"].dropna()
    print(f"mixture {number}: only the others' colour {won}, only the own token's colour {lost}, both {both}, neither {len(part) - won - lost - both}")
    print(f"    control: the prompt's other colour word keeps its colour in {int(kept.sum())} of {len(kept)}")
one["difference"] = two["other tokens"] - one["own token"]  # the same colour for the same word, brought in by the others or by its own token
mean, low, high = utils.bootstrap_by_prompt(one, "difference")
print(f"the first colour is drawn in {two['other tokens'].mean():.0%} if the others bring it, and in {one['own token'].mean():.0%} if its own token does")
print(f"difference {mean:+.2f}, 95% interval {low:+.2f} to {high:+.2f}; by seed {one.groupby('seed')['difference'].mean().round(2).tolist()}")
print("    by colour", one["difference"].groupby([word.colour for word in drawn]).mean().round(2).to_dict())
before = [word_status(second_pictures[word.key], word.colour) == "drawn" for word in drawn]
agreed = [word_status(second_pictures[word.key], utils.second_colour(word)) == "drawn" for word in drawn]
chance = [word_status(word.picture, utils.second_colour(word)) == "drawn" for word in drawn]
print(f"without any swap: the second prompt gives the first colour in {np.mean(before):.0%} and the second in {np.mean(agreed):.0%}; the first prompt gives the second colour in {np.mean(chance):.0%}")
nearer = [(mixture_1[w.key] - second_pictures[w.key]).abs().mean() < (mixture_1[w.key] - w.picture).abs().mean() for w in drawn]
print(f"pixel by pixel, mixture 1 is closer to the picture of the second prompt than to that of the first in {sum(nearer)} of {len(nearer)}")
losers["gap"] = losers["own map"] - losers["other pictures"]
mean, low, high = utils.bootstrap_by_prompt(losers, "gap")
print(f"where the others win, the losing token's map points at the winner's colour in {losers['own map'].mean():.0%} of {len(losers)} pictures")
print(f"    maps from other pictures: {losers['other pictures'].mean():.0%}; gap {mean:+.2f}, 95% interval {low:+.2f} to {high:+.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sd_signature.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">mixture 1: only the others' colour 50, only the own token's colour 7, both 4, neither 47
    control: the prompt's other colour word keeps its colour in 51 of 62
mixture 2: only the others' colour 60, only the own token's colour 9, both 6, neither 33
    control: the prompt's other colour word keeps its colour in 52 of 62
the first colour is drawn in 61% if the others bring it, and in 10% if its own token does
difference +0.51, 95% interval +0.42 to +0.60; by seed [0.45, 0.78, 0.43, 0.31]
    by colour {'blue': 0.42, 'green': 0.37, 'red': 0.69, 'yellow': 0.47}
without any swap: the second prompt gives the first colour in 0% and the second in 71%; the first prompt gives the second colour in 0%
pixel by pixel, mixture 1 is closer to the picture of the second prompt than to that of the first in 94 of 108
where the others win, the losing token's map points at the winner's colour in 50% of 50 pictures
    maps from other pictures: 12%; gap +0.38, 95% interval +0.24 to +0.53</pre>

</details>

##### Question - what does the first row of the figure show, and what do the bars add to it?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer</summary>

**The first row.** The third picture was made with the token "red" in the prompt, and it's almost the picture that the second prompt gives without it. One vector says "red" by name, the others have heard "green", and the picture is green.
Yet the cells did look at the token "red", and its map is brightest along the *green* block.

**The bars.** That row isn't an exception. Mixture 1 is closer to the second prompt's picture than to the first one's, pixel by pixel, in 94 of 108 cases.
In mixture 1, only the others' colour is drawn in 50 of 108 pictures, and only the own token's in 7. With the roles exchanged, it's 60 against 9. (In most of the remaining pictures you find neither colour.)
For the same colour and the same word, it's drawn in 61% of the pictures if the others bring it, and in 10% if its own token does.
The difference (+0.51, 95% interval +0.42 to +0.60) is positive for each of the four seeds and each of the four colours.
The other object kept its colour in 51 and 52 of 62 pictures, so the mixtures don't simply wreck the picture.
Our choice of words doesn't explain it either. We only took colours that the original picture had, so every seed is known to be friendly to the first colour. In mixture 1 that helps the word's own token, and it loses all the same.

**The word's own token isn't useless.** Without it, the second prompt never draws the first colour, and with it 10% of the pictures have it. And the second colour drops from 71% to 50%.
The second row shows such a case: everything in the prompt has heard "blue", one token says "yellow", and a yellow ball appears.

**What the contest doesn't say** is that each of the other tokens is stronger than the word's own. The tokens in front of the word are the same in both prompts, so they take no side, but that still leaves one against 69 to 74.
It says that the token whose looks we draw as "the map of red" is rarely the one that decides whether you get red.

**And the map of the token that lost?** In the 50 pictures that the others win, it points at the *winner's* colour in half of the cases, against 12% for maps from other pictures.
So you've now built on purpose what we found by accident in Part 1: a map that marks a definite object for a word that didn't get its way there.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Choose a prompt, a word and a seed. The cell shows the word's map, and what happens when you delete the word and when you block the looks at it.
Two suggestions: a word that isn't a colour ("cube", "white", "flat"), and a word that isn't drawn.
(The map only covers the first 23 tokens after the start token, so keep your word near the front.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

MY_PROMPT = "a red ball next to a yellow cube, simple flat illustration on a white background"
MY_WORD, MY_SEED = "cube", 0

before = utils.to_pixels(utils.generate(pipe, store, MY_PROMPT, MY_SEED))
my_positions = utils.token_positions(pipe, MY_PROMPT, MY_WORD)
panels = {"your picture": before, f'map of "{MY_WORD}"': word_heatmap(store.tables(), my_positions, 64)}
without = MY_PROMPT.replace(",", " ,")  # CLIP reads "cube ," and "cube," as the same two tokens
while MY_WORD in without.split(" "):  # the map and the block cover every occurrence of the word, so delete them all
    without = remove_word(without, MY_WORD)
panels[f'"{MY_WORD}" deleted'] = utils.generate(pipe, store, without, MY_SEED)
panels[f'looks at "{MY_WORD}" blocked'] = utils.generate(pipe, store, MY_PROMPT, MY_SEED, blocked=my_positions)
fig, axes = plt.subplots(1, len(panels), figsize=(11, 3))
for ax, (title, image) in zip(axes, panels.items()):
    ax.imshow(image, cmap="inferno")
    ax.set_title(title, fontsize=9)
    ax.axis("off")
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
## Summary of 5️⃣

Five things one might say about the heat map of "red", and what you found when you tested them:

| Claim | The test | What we found |
|---|---|---|
| "Here is where cells looked at the word." | None needed: this is how the map is computed. | True, and it's all that the map shows by itself. |
| "Here is something red." | Words without anything in their colour should point nowhere in particular. | False. 16 of 34 missing words point at the other word's colour. A map that can't read does so for 32 of them. |
| "Here is where the word acts." | Its map should predict the effect of deleting it better than another word's map. | True on average for drawn words (+0.23 where the rival was drawn, too), no sign of it for missing words (-0.05). |
| "This is how the word gets into the picture." | Blocking the looks should do the same as deleting the word. | False. 39 of 54 colours survive the block, and 1 of 54 the deletion. |
| "The picture gets the colour from the token that names it." | If this token and all the others contradict each other, the token should win. | Rarely. Its colour alone is drawn in 7 of 108 pictures, and the others' colour alone in 50. |

**A plain colour mask beats the attention map.** Looking for red pixels predicts where deleting "red" changes the picture better (0.52) than the heat map of "red" does (0.43), and it needs no access to the model.
The map adds a little to the mask, but the map of another word adds just as much. For missing words there are no such pixels to find, and there the map does no better than another word's map.

If you want to show somebody a heat map, show the map of another word from the same picture next to it.
If the two look alike, the map tells you about the picture, and not about the word.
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
We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried.
A wrong answer here isn't a failure. It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one setting beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing; a ranking earns one point for each pair of runs you order correctly.
There are 16 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson, and tells you what that call gave.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Block the toy's colour word &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** With 10 DDIM steps, your toy drew the prompted colour in all 24 pictures. In Stable Diffusion, 39 of 54 colours survived when no cell could look at their word.

**This question changes.** Now nobody can look at the colour word in the *toy*. Its text encoder is a lookup table: each word is replaced by its own learned vector. As before, only the half of the batch that sees the prompt is blocked.

```diff
- ddim_sample(tiny, colour, shape, schedule, steps=10)
+ with colour_word_blocked(tiny):  # every layer calls your block_looks(scores, [1])
+     ddim_sample(tiny, colour, shape, schedule, steps=10)
```

**In what share of 96 pictures (8 of each colour and shape) is there a solid patch of the prompted colour, by the check from Part 2?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.35 | 0.35 to 0.5 | 0.5 to 0.65 | 0.65 to 0.9 | 0.9 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Erase the object &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Every training picture had a coloured object in one half and a grey one in the other, on random sides.
With the coloured object in the picture, the colour word's map is brightest in that object's half in all of the scenes (a baseline from this quiz's own run).

**This question changes.** The scenes: we paint background over the coloured object before we add the noise. Only the grey shape is left. The prompt still names the coloured object.

```diff
+ scenes = t.where(masks[:, :1], 2 * utils.BACKGROUND - 1, scenes)
  lie_about_the_colour(tiny, scenes, scene_colour, scene_shape, schedule)  # we use the maps of the true prompt
```

**In what share of the 200 scenes is the colour word's map brightest in the half where the coloured object *was*, and not in the half with the grey shape?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.4 | 0.4 to 0.6 | 0.6 to 0.85 | 0.85 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Before the word, or behind it? &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** With only the looks at the colour word blocked, 39 of the 54 drawn colours of the seeds 0 and 1 survived.

**This question changes.** Which other tokens are blocked along with the word, now for the 108 drawn words of all four seeds.
B and C block the same number of tokens: one more for the first colour word of a prompt (position 2), and six more for the second one (position 7).

```diff
- change = lambda word: dict(blocked=[word.position])                                      # the lesson: the word alone
+ change = lambda word: dict(blocked=list(range(1, word.position + 1)))                    # B: the word and all tokens before it
+ change = lambda word: dict(blocked=list(range(word.position, 2 * word.position)))        # C: the word and as many tokens behind it
  after = utils.redraw(pipe, store, drawn, change, "...")
```

(The start token is never blocked, so that every cell has something left to look at.)

**Take the share of colours that survive under C, and subtract the share that survives under B. What do you get?** Below zero means that blocking what stands *behind* the word costs more colours.

| a | b | c | d | e |
|---|---|---|---|---|
| below -0.6 | -0.6 to -0.05 | -0.05 to 0.05 | 0.05 to 0.6 | 0.6 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Leave out the correction &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** Your DDIM sampler works out the noise again after it has clipped its guess (step 3 of the exercise). All 24 pictures had a solid patch of the prompted colour, with 10 steps and with 50.

**This question changes.** We leave step 3 out and jump with the clipped guess and the *old* noise estimate. With 10 steps, that still gives the prompted colour in about nine out of ten pictures. Now we take 50 steps.

```diff
      guess = ((x - (1 - alpha_bar[now]).sqrt() * eps) / alpha_bar[now].sqrt()).clamp(-1, 1)
-     eps = (x - alpha_bar[now].sqrt() * guess) / (1 - alpha_bar[now]).sqrt()
      x = alpha_bar[nxt].sqrt() * guess + (1 - alpha_bar[nxt]).sqrt() * eps
```

**In what share of the 96 pictures is there a solid patch of the prompted colour after 50 steps?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.35 | 0.35 to 0.65 | 0.65 to 0.85 | 0.85 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. The object words &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** Of the maps of missing colour words, 47% pointed at the place with the *other* word's colour, by your `points_into`. Maps of the same words from other pictures did so in 14% of the cases.

**This question changes.** Whose map we read: for the same missing words, we take the *object* word that follows. In "a blue cube" without anything blue in the picture, that is "cube" instead of "blue". The target stays the same.

```diff
- points_into(word.heatmap, word.rival.mask)
+ points_into(word.noun_heatmap, word.rival.mask)
```

**What share of these object words' maps points at the place with the other word's colour?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.35 | 0.35 to 0.55 | 0.55 to 0.95 | 0.95 or more |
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

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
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
# ! FILTERS: [colab]
# ! TAGS: []

r'''
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''


# ! CELL TYPE: markdown
# ! FILTERS: [st]
# ! TAGS: []

r'''
The next cell of the notebook has the key and scores your answers. This page leaves it out, so that you don't read the answers by accident. The **Reveal** dropdowns below have them too.
'''


# ! CELL TYPE: code
# ! FILTERS: [~st]
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz

quiz = Quiz({
    "Q1": Interval("a", points=3),
    "Q2": Interval("e", points=3),
    "Q3": Interval("b", points=3),
    "Q4": Interval("c", points=4),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: block the toy's colour word</summary>

**0.00**: not one of the pictures has a solid patch of the prompted colour, with any of five seeds. Without the block it's 1.00.

**Answer: a.**

**The mental model.** In Stable Diffusion the colour got past the block through the other tokens, whose vectors the text encoder had written after reading it. The toy's text encoder is a lookup table.
The vector of "circle" is the same in "red circle" and in "blue circle", so nobody but the colour word knows the colour, and there is no second route.
In the toy, blocking the looks *is* deleting the word.

If you chose d, you carried the number over from Stable Diffusion. Ask of every model: where else could this information be?
Did you expect the model to guess one of the four colours, and to be right in a quarter of the pictures? That's a good reason for the same answer.
In fact it doesn't guess: there's no solid patch of *any* of the four colours in these pictures, and both shapes come out grey.

</details>

<details>
<summary>Reveal - Q2: erase the object</summary>

**0.97** over five sets of scenes (from 0.96 to 0.98). With the object in the picture it's 1.00.

**Answer: e.**

**The mental model.** In the lesson, the map marked the coloured object whether the word was true or not. Here there's nothing coloured left to mark, and the map still finds the place.
The pictures that the toy knows always have the two objects on opposite sides. So the grey shape gives the answer away: the coloured object belongs in the other half.

Don't conclude that the map shows what the model "expects". Apply the lesson of Part 3 and ask what a competitor that can't read would get: the rule "take the darker half", which never sees the prompt, is right in every scene.
What the run does show is that a map can be brightest where there is nothing at all.

If you chose a or b, you expected the map to jump to the only object in the picture, as it often does in Stable Diffusion. The toy has never seen a grey object that the prompt describes.
If you chose c, you expected it to have no preference.

</details>

<details>
<summary>Reveal - Q3: before the word, or behind it?</summary>

**-0.30**: 0.85 of the colours survive under B, and only 0.56 under C. In the pictures of the four seeds taken alone, the difference lies between -0.09 and -0.50.

**Answer: b.** (Two of the four seeds lie at -0.09 and -0.15, so after the run we moved the inner edge of b from -0.15 to -0.05. The answer is b with either edge.)

**The mental model.** The text encoder reads from left to right, so the tokens *before* the word were written without knowing about it. Blocking them as well costs no colours.
The tokens *behind* the word have heard of it, and they are the second route. Both runs block equally many tokens, so it isn't the number that does it.

The first colour word loses only one token behind it, "ball" or "cube", and the difference is -0.17. The second one loses six, and there it's -0.50.
That still leaves the end token and the padding, which have heard of the colour too. So more than half of the colours survive even under C, and answer a goes too far.

Did you notice that B (0.85) is higher than blocking the word alone (0.72)? Without the tokens in front, the cells give more of their attention to those that have heard of the colour. That may be the reason, but we haven't tested it.

If you chose c, you relied on the word's own token as the only route, or expected a token's place in the prompt not to matter. If you chose d, you had the reading direction the wrong way round.

</details>

<details>
<summary>Reveal - Q4: leave out the correction</summary>

**0.47** over five seeds (from 0.41 to 0.55). With 10 steps it's 0.92, and with the correction 1.00 at both.

**Answer: c.**

**The mental model.** A DDIM jump takes the current picture apart into a guess and a noise estimate, and puts them together again at a lower noise level.
If you clip the guess and keep the old noise, the parts no longer add up to the picture you had: a piece of it is lost at every jump.
With 10 steps this happens 10 times, with 50 steps 50 times, so taking *more* steps makes it worse.
Guidance matters here as well, because it is what pushes the guesses out of range: at guidance 1, the same 50 steps give the prompted colour in more than 90% of the pictures.

If you chose e, you relied on "more steps are more accurate". That holds for a sampler whose single step is right.

</details>

<details>
<summary>Reveal - Q5: the object words</summary>

**0.76** (26 of 34), against 0.47 for the colour words in front of them. In the pictures of the four seeds taken alone, it lies between 0.62 and 0.88.

**Answer: d.**

**The mental model.** Object words have stronger and cleaner maps than colour words. You saw it in Part 1:
"cone" had found its place at the second of 20 steps, when "green" was still scattered, and the map of the missing "cube" was as clear as that of "cone".
And a ball and a cube are both simple objects, so if there's only one of them, the word for the other one finds it. The DAAM paper describes the same mix-up for pairs of similar things.
So a clean map doesn't tell you that the prompted thing was drawn: here, the words with the *cleaner* maps land on the place with the other word's colour more often.
It doesn't follow that these maps are wrong. If the model drew the blue cube in red, then "cube" is right to lie on it. Our rule knows colours, and not what kind of object it's looking at.

If you chose c, you expected nothing to change. If you chose a or b, you trusted object words more because their maps look better.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q2 is the cheapest, because it only needs the toy. Look at some of the maps, and try your own edits: paint the grey shape over as well, or give the coloured object a second copy.

```python
no_object = t.where(masks[:, :1], 2 * utils.BACKGROUND - 1, scenes)
_, my_maps, my_false_maps = lie_about_the_colour(tiny, no_object, scene_colour, scene_shape, schedule)
utils.plot_true_and_false_maps(no_object, masks, my_maps, my_false_maps, true_words, false_words)
plt.show()
```

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which also checks the key. You don't need to run it. It draws about 270 more pictures with Stable Diffusion.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from contextlib import contextmanager


def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


class BlockedCrossAttention(CrossAttention):
    """Your cross-attention, but no cell of the prompt half may look at the colour word."""

    def forward(self, x: t.Tensor, text: t.Tensor) -> t.Tensor:
        batch, cells, dim = x.shape
        q, k, v = (
            layer(inputs).view(batch, -1, self.heads, dim // self.heads).transpose(1, 2)
            for layer, inputs in ((self.to_q, x), (self.to_k, text), (self.to_v, text))
        )
        scores = q @ k.transpose(-1, -2) / math.sqrt(dim // self.heads)
        half = batch // 2  # guidance runs the prompt half first, then the "no word" half
        with_prompt = block_looks(scores[:half].flatten(0, 1), [1]).unflatten(0, (half, self.heads))
        shares = t.cat([with_prompt, scores[half:].softmax(dim=-1)])
        return self.to_out((shares @ v).transpose(1, 2).reshape(batch, cells, dim))


@contextmanager
def colour_word_blocked(model):
    """Inside this block, every cross-attention layer of the toy uses `BlockedCrossAttention`."""
    layers = list(model.cross_attention_layers().values())
    original = type(layers[0])
    try:
        for layer in layers:
            layer.__class__ = BlockedCrossAttention
        yield
    finally:
        for layer in layers:
            layer.__class__ = original


@t.no_grad()
def ddim_without_correction(model, colour, shape, schedule, steps: int, guidance: float, generator) -> t.Tensor:
    """Your DDIM sampler without step 3: it jumps with the clipped guess and the old noise estimate."""
    alpha_bar = schedule["alpha_bar"].to(colour.device)
    timesteps = t.linspace(schedule["T"], 0, steps + 1).round().long().tolist()
    x = t.randn(len(colour), 3, utils.IMAGE_SIZE, utils.IMAGE_SIZE, device=colour.device, generator=generator)
    for now, nxt in zip(timesteps[:-1], timesteps[1:]):
        eps = predict_noise(model, x, t.full((len(x),), now, device=x.device), colour, shape, guidance)
        guess = ((x - (1 - alpha_bar[now]).sqrt() * eps) / alpha_bar[now].sqrt()).clamp(-1, 1)
        x = alpha_bar[nxt].sqrt() * guess + (1 - alpha_bar[nxt]).sqrt() * eps
    return x.clamp(-1, 1)


quiz_colour, quiz_shape = (t.arange(96) % 4).to(device), ((t.arange(96) // 4) % 3).to(device)


def share_present(images: t.Tensor) -> float:
    """Share of the 96 pictures with one solid patch of the prompted colour, as in Part 2."""
    return float(utils.solid_patch(images, quiz_colour).float().mean())


def share_any_colour(images: t.Tensor) -> float:
    """Share of the pictures with a solid patch of any of the four colours, asked for or not."""
    return float(t.stack([utils.solid_patch(images, t.full_like(quiz_colour, c)) for c in range(4)]).any(0).float().mean())


def five_seeds(sampler, score=share_present) -> list[float]:
    return [score(sampler(t.Generator(device=device).manual_seed(seed))) for seed in range(5)]


# Q1 and Q4: the toy's sampler
q1_plain = five_seeds(lambda g: ddim_sample(tiny, quiz_colour, quiz_shape, schedule, 10, 3.0, g))
with colour_word_blocked(tiny):
    q1 = five_seeds(lambda g: ddim_sample(tiny, quiz_colour, quiz_shape, schedule, 10, 3.0, g))
    q1_any = five_seeds(lambda g: ddim_sample(tiny, quiz_colour, quiz_shape, schedule, 10, 3.0, g), share_any_colour)
q4_ten, q4 = (five_seeds(lambda g: ddim_without_correction(tiny, quiz_colour, quiz_shape, schedule, n, 3.0, g)) for n in (10, 50))
q4_corrected = five_seeds(lambda g: ddim_sample(tiny, quiz_colour, quiz_shape, schedule, 50, 3.0, g))
q4_guidance_1 = five_seeds(lambda g: ddim_without_correction(tiny, quiz_colour, quiz_shape, schedule, 50, 1.0, g))


# Q2: scenes without the coloured object
def share_in_object_half(seed: int, erase: bool, read: bool = True) -> float:
    """Share of 200 scenes whose colour map is brightest in the half where the coloured object is (or was). With read=False: "take the darker half"."""
    scenes, masks, colour, shape = utils.make_scenes(200, t.Generator(device=device).manual_seed(10 + seed), device)
    if erase:
        scenes = t.where(masks[:, :1], 2 * utils.BACKGROUND - 1, scenes)
    _, maps, _ = lie_about_the_colour(tiny, scenes, colour, shape, schedule, seed=seed)
    peak_on_left = maps.flatten(1).argmax(dim=1) % 32 < 16
    if not read:
        generator = t.Generator(device=device).manual_seed(seed)
        noisy = 0
        for step in (100, 200, 300, 400):
            noise = t.randn(scenes.shape, device=device, generator=generator)
            noisy = noisy + q_sample(scenes, t.full_like(colour, step), noise, schedule["alpha_bar"].to(device))
        left, right = (noisy[..., half].mean((1, 2, 3)) for half in (slice(0, 16), slice(16, 32)))
        peak_on_left = left < right
    object_on_left = masks[:, 0, :, :16].sum((1, 2)) > masks[:, 0, :, 16:].sum((1, 2))
    return float((peak_on_left == object_on_left).float().mean())


q2_drawn, q2 = ([share_in_object_half(seed, erase) for seed in range(5)] for erase in (False, True))
q2_cannot_read = [share_in_object_half(seed, erase=True, read=False) for seed in range(5)]

# Q3 and Q5: Stable Diffusion with more tokens blocked
q3_pictures = {
    "B": utils.redraw(pipe, store, drawn, lambda word: dict(blocked=list(range(1, word.position + 1))), "word and before"),
    "C": utils.redraw(pipe, store, drawn, lambda word: dict(blocked=list(range(word.position, 2 * word.position))), "word and behind"),
}
other_seeds = [word for word in drawn if word.seed >= 2]
q3_pictures["word alone"] = blocked | utils.redraw(pipe, store, other_seeds, lambda word: dict(blocked=[word.position]), "word alone, seeds 2 and 3")


def q3_share(name: str, **only) -> float:
    """Share of the drawn colours that survive under B, C or with the word alone blocked, e.g. only for the words with seed=0."""
    chosen = [word for word in drawn if all(getattr(word, field) == value for field, value in only.items())]
    return float(np.mean([survives(word, q3_pictures[name]) for word in chosen]))


q3 = q3_share("C") - q3_share("B")
q3_by_seed = [q3_share("C", seed=seed) - q3_share("B", seed=seed) for seed in range(4)]

missing_words = [word for word in judged if word.status == "missing"]
q5 = float(np.mean([points_into(word.noun_heatmap, word.rival.mask) for word in missing_words]))
q5_base = float(np.mean([points_into(word.heatmap, word.rival.mask) for word in missing_words]))
for name, value in {
    "Q1: blocked": q1, "    any of the four colours": q1_any, "    not blocked": q1_plain, "Q2: erased": q2, "    drawn": q2_drawn, "    erased, darker half": q2_cannot_read, "Q4: 50 steps, no correction": q4, "    10 steps": q4_ten,
    "    50 steps, corrected": q4_corrected, "    50 steps, guidance 1": q4_guidance_1,
}.items():
    print(f"{name:28s} five seeds: {[round(v, 2) for v in value]}")
print(f"Q3: C - B = {q3:+.2f}, by seed {[round(value, 2) for value in q3_by_seed]}")
for name in q3_pictures:
    print(f"    {name}: {q3_share(name):.2f} survive, by position in the prompt", {position: round(q3_share(name, position=position), 2) for position in (2, 7)})
q5_by_seed = [np.mean([points_into(word.noun_heatmap, word.rival.mask) for word in missing_words if word.seed == seed]) for seed in range(4)]
print(f"Q5: object words {q5:.3f}, colour words {q5_base:.3f} ({len(missing_words)} words); object words by seed {[round(float(v), 2) for v in q5_by_seed]}")
utils.plot_quiz_runs({
    "Q1: colour present (toy)": {"not blocked": np.mean(q1_plain), "blocked": np.mean(q1)},
    "Q2: brightest in that half (toy)": {"object there": np.mean(q2_drawn), "erased": np.mean(q2)},
    "Q3: colour survives": {"word alone": q3_share("word alone"), "B: + before": q3_share("B"), "C: + behind": q3_share("C")},
    "Q4: colour present (toy)": {"with step 3": np.mean(q4_corrected), "without, 10 steps": np.mean(q4_ten), "without, 50 steps": np.mean(q4)},
    "Q5: points at the other colour": {"colour word": q5_base, "object word": q5},
})
plt.show()

# The written key must match what these runs produced.
EDGES = {"Q1": [0.35, 0.5, 0.65, 0.9], "Q2": [0.15, 0.4, 0.6, 0.85], "Q3": [-0.6, -0.05, 0.05, 0.6], "Q4": [0.15, 0.35, 0.65, 0.85], "Q5": [0.15, 0.35, 0.55, 0.95]}
for name, value in {"Q1": np.mean(q1), "Q2": np.mean(q2), "Q3": q3, "Q4": np.mean(q4), "Q5": q5}.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, the run says {letter} ({value:.4g})"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})


# ! CELL TYPE: markdown
# ! FILTERS: [soln,st]
# ! TAGS: [html,st-dropdown[Click to see the runs]]

r'''
<img src="media/quiz_runs.png" width="1200">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
There is one panel per question. Grey bars are runs from the lesson, and blue bars are the new ones. The height is always a share of pictures or scenes, from 0 to 1.

## What this quiz tested

- **Whether a second route exists depends on the text encoder** (Q1): without an encoder that mixes the words, blocking the looks is the same as deleting the word.
- **A map can be brightest where there is nothing** (Q2), and a rule that never reads the prompt finds the same place.
- **Knowledge of a word flows in one direction** (Q3): only the tokens behind it can carry it.
- **A sampler's step has to be consistent** (Q4), or more steps add more error.
- **A clean map isn't a true one** (Q5): the object words' maps look better, and land on the other word's colour more often.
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
## What this lesson doesn't show

- **How often other prompts go wrong.** We used 20 prompts about red, green, blue and yellow balls and cubes, four seeds, and one model (Stable Diffusion 1.5 with 20 DDIM steps and guidance 7.5).
  More than half of our missing words are "blue", and the results for the other colours alone are noisier.
- **Whether the *object* is missing.** Our rule looks at colours. If the prompt says "blue cube" and the picture has a second red cube, the word "blue" is missing, but the word "cube" isn't.
  Object words need a detector or a segmentation model, or your eyes.
- **That missing words do nothing.** We have 34 of them, and the interval still has room for a tiny advantage of the word's own map.
  And deleting a missing word does change the picture; we only failed to find the change where the map was.
- **What a single layer or head does.** We added up 16 layers, 8 heads and 20 steps. A head that behaves differently would be invisible here.
- **Anything about newer image generators.** Stable Diffusion 3 and FLUX process words and image patches in one joint attention, so there the words can change while the picture is drawn. [13.5] reads such a model.

## Further investigations

1. **Who are "the others"?** In the contest, about 70 tokens stood against one. Give the second colour to fewer of them: only the noun behind the colour word, only the end token, or only the comma.
   How few are enough to win? Fix the number that would convince you before you draw. `swap_tokens` takes any list of positions.
2. **Object words.** Repeat Part 4 for the nouns. `word.noun_heatmap` holds their maps, and `utils.show_colour_words(missing, noun=True)` shows them.
   Decide by eye which objects are missing, and write your decisions down before you look at the maps.
3. **The missing word's effect.** Deleting a missing word changed the picture less than half as much as deleting a drawn one. Is it still more than deleting the word "a" does? Which control would you choose?
4. **Early and late steps.** The blocking function gets no step number, but `store.step` has it. Block the looks only in the first five steps, or only in the last ten. When does the colour get decided?
5. **Repair the neglect.** *Attend-and-Excite* pushes up the highest attention value of the most neglected word while the picture is being drawn.
   After Part 5, what do you expect this to do to the *other* tokens' knowledge of the word? Compare the paper's examples with your answer.
6. **A map that includes the other route.** Add up the maps of all tokens, each weighted by how much its vector changes when the word is deleted. Does this map predict the change better than the word's own map?
   Does it beat the colour mask?

## Reading links

- [What the DAAM: Interpreting Stable Diffusion Using Cross Attention](https://arxiv.org/abs/2210.04885): the heat maps of this lesson.
  The authors compare them with segmentations, and they also describe pairs of similar objects whose maps get mixed up.
- [Attend-and-Excite](https://arxiv.org/abs/2301.13826): missing objects, and a way to bring them back by changing the attention during sampling.
- [Prompt-to-Prompt Image Editing with Cross Attention Control](https://arxiv.org/abs/2208.01626): edits pictures by keeping or replacing the attention tables, which is another intervention on the same object.
- [Towards Understanding the Working Mechanism of Text-to-Image Diffusion Model](https://arxiv.org/abs/2405.15330): how much of the picture the end token decides, and when.
- [Padding Tone: A Mechanistic Analysis of Padding Tokens in T2I Models](https://arxiv.org/abs/2501.06751): when padding carries information from the prompt.
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) and [Classifier-Free Diffusion
  Guidance](https://arxiv.org/abs/2207.12598): the two samplers and the guidance you used.
'''
