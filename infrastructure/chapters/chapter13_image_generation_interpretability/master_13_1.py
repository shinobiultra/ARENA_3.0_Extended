# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "A map for every word", "icon": "1-circle-fill", "subtitle": "(12%)"},
    {"title": "Build the thing the maps come from", "icon": "2-circle-fill", "subtitle": "(28%)"},
    {"title": "Lie to a small model", "icon": "3-circle-fill", "subtitle": "(15%)"},
    {"title": "Words without an object", "icon": "4-circle-fill", "subtitle": "(13%)"},
    {"title": "Take the word away", "icon": "5-circle-fill", "subtitle": "(17%)"},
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
- write a diffusion model from scratch: the noising step, the loss, cross-attention, and the DDPM and DDIM samplers;
- show your model a picture and lie about it in the prompt, and compare the maps of true and false words against exact masks;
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
> - Implement DDPM and DDIM sampling, and compare 1,000 steps with 10

### 3️⃣ Lie to a small model

You'll show your model a scene, tell it something false about the scene, and compare the two sets of maps against exact masks.

> ##### Learning Objectives
>
> - Implement intersection over union for a heat map
> - Design a comparison in which one word is the only thing that differs
> - Say what a bright map tells you about a word, and what it leaves open

### 4️⃣ Words without an object

You'll fix a rule for "this word's object is missing", apply it to 40 pictures of Stable Diffusion, and count where the maps of missing words point.

> ##### Learning Objectives
>
> - Decide which cases count before you look at the result, and report all of them
> - Compare each map with a control map of the same word from another picture

### 5️⃣ Take the word away

You'll delete words and draw again from the same noise, test whether a word's own map predicts the change better than another word's map does, and then take away only the looks that the map shows.

> ##### Learning Objectives
>
> - Measure where an edit changed a picture, and how well a map predicts it
> - Use a matched control and a baseline without attention, with intervals over prompts
> - Separate two routes by which a word can reach the picture, with one intervention for each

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
The first run downloads the pinned Stable Diffusion checkpoint (about 2.2 GB in half precision). Later cells draw a few dozen pictures each, and some of them take a few minutes, which is a good time to write down your predictions.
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

FIRSTLOOK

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
### Exercise - add up maps of different sizes

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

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
### Exercise - one word's heat map

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Complete `word_heatmap(calls, positions, size)`. `calls` is a list of `[cells, tokens]` tables, one per layer and step; each has a square number of cells, but the number differs between calls.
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

But "green" and "cube" light up the yellow cone too, and so do "a", "next" and "to". The picture has no green cube, and its map doesn't tell you so: it is as bright as the others and it points at a definite object, the wrong one.
Only the words about style, such as "illustration", do something else and light the edges.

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

You added up Stable Diffusion's 320 attention tables into one heat map per word. The words that were drawn point at their object, and so do words that have no object in the picture.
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
### Exercise - build the noise schedule

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Complete `make_schedule(T, beta_start, beta_end)`. It returns a dictionary with four entries:

- `betas`: `T` values rising linearly from `beta_start` to `beta_end`;
- `alphas`: $1-\beta$;
- `alpha_bar`: `T + 1` values, a leading $1$ for step $0$ and then the running product of the alphas;
- `T`: the number of steps itself, which the loss and the samplers read later.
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

PyTorch has a cumulative product. Glue the 1 for step 0 in front of it, so that `alpha_bar[t]` is the share of signal at step `t` for `t = 0, 1, ..., T`.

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

Complete `q_sample(x0, t, noise, alpha_bar)`: given clean images `x0` of shape `[batch, 3, H, W]`, integer steps `t` of shape `[batch]` (each image gets its own step),
noise of the same shape as `x0` and the `alpha_bar` array, return $x_t$ from the formula above.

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

Indexing `alpha_bar` with the tensor `t` picks one number per image. Give it three extra axes of length 1, so that it broadcasts over the channels and pixels.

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

The network never sees $x_0$ during sampling, only $x_t$ and the step.
If it can name the noise $\epsilon$ inside $x_t$, it can name the picture too: rearranging the formula, $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$.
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
### Exercise - train the tiny diffusion model

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Complete the training step of `train_tiny_ddpm(model, schedule, steps, batch_size, lr, seed, progress)`:

1. draw a fresh batch with `utils.make_scenes(batch_size, generator, device)`, which returns `images, masks, colour, shape`;
2. for a random 10% of the pictures, replace **both** words by the "no word" ids `utils.NULL_COLOUR` and `utils.NULL_SHAPE` (decide for each picture separately, with `generator`).
   This teaches the model what to draw without a prompt, which guidance will need when we sample;
3. compute your `diffusion_loss`, take an optimiser step, and append the loss to `losses` as a float.

The learning-rate schedule (a short warm-up, then a cosine decay to zero) is written for you. The test trains a one-layer stand-in for 60 steps, so it takes a second.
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

`t.where(condition, a, b)` picks between two tensors element by element, and `a` may be a plain number. Use one random mask for both words. If the test says that gradients pile up, you know which line is missing.

</details>
'''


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
### Exercise - DDPM sampling

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Complete `ddpm_sample(model, colour, shape, schedule, guidance, generator)`. Start from `x = randn(batch, 3, 32, 32)` drawn with `generator` (on the same device as `colour`). For $t = T, T-1, \ldots, 1$:

1. get $\hat\epsilon$ from `predict_noise(model, x, steps, colour, shape, guidance)`, where `steps` holds `t` once per image;
2. compute $\mu$, and if $t>1$ add fresh noise of variance $\tilde\beta_t$, also drawn with `generator`.

Mind the indices: `betas` and `alphas` have `T` entries, so entry `t - 1` belongs to step `t`, while `alpha_bar` has `T + 1`, so entry `t` belongs to step `t`. Return the last mean, clamped to $[-1, 1]$.

The test uses a model that is *exactly right for a dataset with one image*. With such a model the chain must land on that image.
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

Draw the starting noise first and then one noise per step, in order, from the same generator. If you land near the image but not on it, look at the variance: it is $\tilde\beta_t$, not $\beta_t$.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - DDIM sampling

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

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
**Make a prediction first:** we'll draw the same 24 prompts three ways, with 1,000 DDPM steps, 50 DDIM steps and 10 DDIM steps. The check is whether the prompted colour appears as a solid shape.
How much do you lose when you call the network 100 times less often?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

colour = (t.arange(24) % 4).to(device)
shape = ((t.arange(24) // 4) % 3).to(device)
drawn = {}
for label, sampler in {
    "DDPM, 1000 steps": lambda g: ddpm_sample(tiny, colour, shape, schedule, 3.0, g),
    "DDIM, 50 steps": lambda g: ddim_sample(tiny, colour, shape, schedule, 50, 3.0, g),
    "DDIM, 10 steps": lambda g: ddim_sample(tiny, colour, shape, schedule, 10, 3.0, g),
}.items():
    drawn[label] = sampler(t.Generator(device=device).manual_seed(7))
    present = utils.palette_pixels(drawn[label], colour).sum((1, 2)) >= 20
    print(f"{label:17s} prompted colour present in {int(present.sum())} of {len(present)} pictures")
utils.plot_sampler_comparison(drawn, colour, shape)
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
SAMPLERS_ANSWER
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

It is $1$ for a perfect match and $0$ without overlap. A map that lights up the whole picture contains the object, but its union is large, so it scores low as well.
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

`amin` and `amax` accept several axes and `keepdim=True`. A constant map has a range of zero: make sure that it ends up with nothing kept and without a `nan`.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - lie about the colour

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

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
Each column has one colour scale for both maps, so here you can compare brightness. The white outline is the coloured object, the blue dashes are the grey one.

##### Question - what do you notice?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
TOY_ANSWER1
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

named, grey = masks[:, 0], masks[:, 1]
rows = {}
for label, maps in {"true word": true_maps, "false word": false_maps}.items():
    rows[label] = {
        "coloured object": mask_iou(maps, named),
        "grey object": mask_iou(maps, grey),
        "object of the next scene": mask_iou(maps, named.roll(1, 0)),
        "highest share": maps.amax((1, 2)),
    }
toy_table = pd.DataFrame({label: {k: float(v.mean()) for k, v in row.items()} for label, row in rows.items()}).T
display(toy_table.round(3))
print(f"the true word's highest share is above the false word's in {float((true_maps.amax((1, 2)) > false_maps.amax((1, 2))).float().mean()):.0%} of the scenes")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
TOY_ANSWER2
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

SUMMARY3
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Words without an object
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Back to Stable Diffusion. In Part 1 we looked at one picture, and we picked it because it was odd. One odd picture proves nothing.
So how often does it happen that a word's object is missing, and what do the maps of those words do as a rule?

To count, we need a rule that decides whether a word was drawn, and we need it *before* we look at the maps. Otherwise we'd be tempted to call a word "missing" whenever its map looks wrong. We don't have exact masks here.
But our prompts name their objects by colour, and colours can be measured: if the prompt says "green" and no pixel is green, there is no green cube.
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

Complete `colour_mask(image, colour, min_saturation, min_value)`.
`image` is `[H, W, 3]` with values in $[0, 1]$, and `colour` is one of `"red"`, `"yellow"`, `"green"`, `"blue"`. Return a boolean `[H, W]` mask that is true where

- the **hue** (the angle on the colour wheel, in degrees) lies within `HUE_RANGES[colour]`, ends included;
- the **saturation** is above `min_saturation`, so that greys and pale pastels don't count;
- the **value** is above `min_value`, so that near-black doesn't count.

`utils.rgb_to_hsv(image)` returns the three as `[H, W]` tensors, with hues from 0 to 360. Red is the awkward one: it sits at the point where the circle closes, so its range is written as `(-20, 20)`.
An unknown colour name should raise an error.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

HUE_RANGES = {"red": (-20, 20), "yellow": (40, 70), "green": (90, 150), "blue": (200, 260)}  # degrees on the colour wheel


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
### Exercise - the rule: drawn, missing or unclear

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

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
Each is drawn from seeds 0 and 1. That makes 40 pictures with two colour words each.
`words` holds one record per colour word, with its picture, its status, its heat map and a link to its **rival**, the other colour word of the same prompt.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

words = utils.draw_colour_words(pipe, store, utils.sd_prompts(), (0, 1), word_heatmap, colour_mask, word_status)
print(pd.Series([word.status for word in words]).value_counts().to_dict(), "of", len(words), "colour words")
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
These are **all** the missing words, in the order in which we drew them, not a selection. Above each map stands its picture with the prompt.

##### Question - what do you notice? On how many of these pictures does the brightest part of the map lie on something that was drawn, but isn't what the word asks for?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
MISSING_ANSWER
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

- `own map`: does the word's map point into the target?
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
            "own map": points_into(word.heatmap, target),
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

`F.avg_pool2d` with a stride of 1 averages over neighbourhoods. By default it counts the padding as zeros, which would push the peak away from the border: look for the option that turns this off.
`argmax` without an axis gives a position in the flattened map. The control is a mean over a list of yes/no answers.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** drawn words should point at their own object most of the time. For the missing words, how often will the map point at the *other* object?
Think of the pictures you've just looked at, and of what the control would give.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pointing = where_maps_point(words)
table = pointing.groupby("status")[["own map", "other pictures", "highest share"]].mean()
table.insert(0, "words", pointing.groupby("status").size())
display(table.round(3))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
for x, status in enumerate(("drawn", "missing")):
    part = pointing[pointing.status == status]
    for offset, column, shade in ((-0.18, "own map", utils.BLUE), (0.18, "other pictures", utils.GREY)):
        mean, low, high = utils.bootstrap_by_prompt(part, column)
        axes[0].bar(x + offset, mean, width=0.34, color=shade, label=column if x == 0 else None)
        axes[0].errorbar(x + offset, mean, yerr=[[mean - low], [high - mean]], color="black", capsize=3, lw=1)
    spread = np.random.default_rng(0).uniform(-0.12, 0.12, len(part))
    axes[1].scatter(x + spread, part["highest share"], s=22, alpha=0.7, color=utils.BLUE if status == "drawn" else utils.ORANGE)
axes[0].set(ylim=(0, 1.02), ylabel="share of maps that point into the target", title="Where does the map point?")
axes[0].set_xticks([0, 1], ["drawn words,\ntarget: own object", "missing words,\ntarget: the other object"])
axes[0].legend()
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
##### Question - what does each panel say about the three readings from Part 1?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
POINTING_ANSWER
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
SUMMARY4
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
PART5_OPEN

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
### Exercise - remove a word from a prompt

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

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
### Exercise - where did the picture change, and did the map know?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Two small functions:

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
    return F.avg_pool2d(difference[None, None], before.shape[0] // size)[0, 0]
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

judged = [word for word in words if word.status == "drawn" or (word.status == "missing" and word.rival.status == "drawn")]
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
DELETE_LOOK_ANSWER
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
**Make a prediction first:** for which words will `own - rival` be clearly above zero: for the drawn ones, for the missing ones, for both or for neither?
And will the word's map do better than the `colour mask`, which knows nothing about attention?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

scored = own_against_rival(judged, deleted)
columns = ["own", "rival", "other pictures", "colour mask"]
display(scored.groupby("status")[columns].mean().round(3))
for status, part in scored.groupby("status"):
    mean, low, high = utils.bootstrap_by_prompt(part, "own - rival")
    print(f"{status:8s} ({len(part)} words): own - rival = {mean:+.3f}, 95% interval {low:+.3f} to {high:+.3f}; own map ahead in {float((part['own - rival'] > 0).mean()):.0%}")
    part = part.assign(gap=part["own"] - part["colour mask"])
    mean, low, high = utils.bootstrap_by_prompt(part, "gap")
    print(f"{'':8s} own - colour mask = {mean:+.3f}, 95% interval {low:+.3f} to {high:+.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
RIVAL_EXPECTED
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - when can you trust the map of a colour word, going by these numbers? And what does the last column of the table do to that trust?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
RIVAL_ANSWER
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Delete the word, or only the looks at it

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
We measure both interventions with the rule from Part 4: after the change, is the word's colour still `"drawn"`? We ask this for the drawn words only, where there is a colour to lose.
As a control we block the looks at a token that names nothing, the prompt's first "a".

**Make a prediction first:** you'll see how many of the colours survive when their word is deleted. How many will survive when the word stays in the prompt and only the looks at it are blocked: about as many, or many more?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

store.block_looks = block_looks
blocked = utils.redraw(pipe, store, drawn, lambda word: dict(blocked=[word.position]), "looks blocked")
first_a = utils.redraw(pipe, store, drawn, lambda word: dict(blocked=[1]), "looks at 'a' blocked")

def survives(word, after: dict) -> bool:
    return word_status(after[word.key], word.colour) == "drawn"

for label, after in {"word deleted": deleted, "looks at the word blocked": blocked, "looks at the first 'a' blocked": first_a}.items():
    print(f"{label:32s} colour still drawn: {sum(survives(word, after) for word in drawn):2d} of {len(drawn)}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
BLOCK_EXPECTED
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
BLOCK_ANSWER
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
KNOWS_ANSWER
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - keep only the word's own token

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

So there are two routes by which "red" can reach the picture: through **its own token**, whose looks the heat map shows, and through **the other tokens**, whose vectors were written after the encoder had read "red".
Blocking the looks closed the first route and left the second one open. Now do the opposite.

Complete `only_own_token(full, without, position)`. `full` is `[77, 768]`, the encoder's output for the whole prompt, and `without` its output for the prompt with the word deleted.
In `without`, every token behind the word has moved one place forward.
Build a `[77, 768]` tensor for the *whole* prompt in which the word at `position` has its own vector from `full`, and every other token has the vector that the encoder writes when it has never seen the word,
at its original place. (The last vector of `without` is padding and falls off the end.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def only_own_token(full: t.Tensor, without: t.Tensor, position: int) -> t.Tensor:
    """The prompt's vectors [77, 768] when only the word's own token knows about the word."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return t.cat([without[:position], full[position : position + 1], without[position:-1]])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_only_own_token(only_own_token)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Write down the two token lists of a short prompt, one above the other, and draw arrows from the places in `without` to the places in the result.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
That completes a 2 × 2 design: the word's own token knows or doesn't, and the other tokens know or don't.

| | the other tokens know | the other tokens don't know |
|---|---|---|
| **cells see the word's own token** | the original picture | only its own token |
| **cells don't see it** | looks blocked | word deleted |

**Make a prediction first:** in which of the two mixed cells will more colours survive?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the whole result in one figure

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Draw the pictures for the missing cell of the design, and then the figure that sums up this part. There is no test for it. It should show

1. on top, one example that you didn't pick for its looks: the first drawn word, with its picture, its heat map, and the pictures after the three interventions;
2. at the bottom left, for every judged word, the agreement of its own map with the change against the agreement of the rival's map, with drawn and missing words in different colours and the diagonal as a guide;
3. at the bottom right, the share of colours that survive each intervention, with 95% intervals over prompts, next to the control.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# raise NotImplementedError()
# END EXERCISE
# SOLUTION
own_only = utils.redraw(
    pipe, store, drawn,
    lambda word: dict(embedding=only_own_token(utils.embed(pipe, word.prompt), utils.embed(pipe, remove_word(word.prompt, word.colour)), word.position)),
    "only the own token",
)
example = drawn[0]
fig = plt.figure(figsize=(11.5, 7), constrained_layout=True)
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.45])
for ax, (title, image) in zip(top.subplots(1, 5), {
    example.prompt.split(",")[0]: example.picture,
    f'map of "{example.colour}"': example.heatmap,
    f'"{example.colour}" deleted': deleted[example.key],
    f'looks at "{example.colour}" blocked': blocked[example.key],
    "only its own token knows": own_only[example.key],
}.items()):
    ax.imshow(image, cmap="inferno")
    ax.set_title(title, fontsize=9)
    ax.axis("off")

left, right = bottom.subplots(1, 2, width_ratios=[1, 1.35])
for status, shade in (("drawn", utils.BLUE), ("missing", utils.ORANGE)):
    part = scored[scored.status == status]
    mean, low, high = utils.bootstrap_by_prompt(part, "own - rival")
    left.scatter(part["rival"], part["own"], s=24, alpha=0.75, color=shade, label=f"{status}: own - rival = {mean:+.2f} [{low:+.2f}, {high:+.2f}]")
left.axline((0, 0), slope=1, color="black", ls=":", lw=1)
left.set(xlabel="agreement of the rival word's map", ylabel="agreement of the word's own map", title="Does the map know where deleting the word acts?", xlim=(-0.45, 1), ylim=(-0.45, 1.2))
left.legend(loc="upper left", fontsize=8)

survival = {"word deleted": deleted, "only its own\ntoken knows": own_only, "looks at the\nword blocked": blocked, "looks at the\nfirst 'a' blocked": first_a}
outcomes = pd.DataFrame([{"prompt": word.prompt, **{label: survives(word, after) for label, after in survival.items()}} for word in drawn])
for x, label in enumerate(survival):
    mean, low, high = utils.bootstrap_by_prompt(outcomes, label)
    right.bar(x, mean, width=0.65, color=utils.GREY if "'a'" in label else utils.BLUE)
    right.errorbar(x, mean, yerr=[[mean - low], [high - mean]], color="black", capsize=4, lw=1)
    right.text(x + 0.06, mean + 0.02, f"{int(outcomes[label].sum())}/{len(drawn)}", fontsize=9)
right.set_xticks(range(len(survival)), list(survival), fontsize=8.5)
right.set(ylim=(0, 1.08), ylabel="share of colours still drawn", title="Does the colour survive?")
plt.show()
# END SOLUTION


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
##### Question - what does the right panel say about what a heat map shows?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
SIGNATURE_ANSWER
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
TRY_IT
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
SUMMARY5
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

**From the lesson.** With 10 DDIM steps, your toy drew the prompted colour in all 24 pictures. In Stable Diffusion, Q1_BASE colours survived when no cell could look at their word.

**This question changes.** Now nobody can look at the colour word in the *toy*. Its text encoder is a lookup table: each word is replaced by its own learned vector. As before, only the half of the batch that sees the prompt is blocked.

```diff
- ddim_sample(tiny, colour, shape, schedule, steps=10)
+ with colour_word_blocked(tiny):  # every layer calls your block_looks(scores, [1])
+     ddim_sample(tiny, colour, shape, schedule, steps=10)
```

**In what share of 96 pictures (8 of each colour and shape) is the prompted colour present?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.35 | 0.35 to 0.6 | 0.6 to 0.9 | 0.9 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Erase the object &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Every training picture had a coloured object in one half and a grey one in the other, on random sides.
With the coloured object in the picture, the colour word's map was brightest in the coloured object's half in all of the scenes.

**This question changes.** The scenes: we paint background over the coloured object before we add the noise. Only the grey shape is left. The prompt still names the coloured object.

```diff
+ scenes = t.where(masks[:, :1], 2 * utils.BACKGROUND - 1, scenes)
  lie_about_the_colour(tiny, scenes, scene_colour, scene_shape, schedule)  # we use the maps of the true prompt
```

**In what share of the 200 scenes is the colour word's map brightest in the empty half, and not in the half with the grey shape?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.4 | 0.4 to 0.6 | 0.6 to 0.85 | 0.85 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
QUIZ_Q3
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Leave out the correction &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** Your DDIM sampler works out the noise again after it has clipped its guess (step 3 of the exercise). The prompted colour was present in all 24 pictures, with 10 steps and with 50.

**This question changes.** We leave step 3 out and jump with the clipped guess and the *old* noise estimate. With 10 steps, that still gives the prompted colour in most pictures: Q4_TEN of 96. Now we take 50.

```diff
      guess = ((x - (1 - alpha_bar[now]).sqrt() * eps) / alpha_bar[now].sqrt()).clamp(-1, 1)
-     eps = (x - alpha_bar[now].sqrt() * guess) / (1 - alpha_bar[now]).sqrt()
      x = alpha_bar[nxt].sqrt() * guess + (1 - alpha_bar[nxt]).sqrt() * eps
```

**In what share of the 96 pictures is the prompted colour present after 50 steps?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.35 | 0.35 to 0.65 | 0.65 to 0.85 | 0.85 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
QUIZ_Q5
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

quiz = None


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
QUIZ_REVEAL
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
QUIZ_TRY
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

quiz_runs = None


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
QUIZ_FIGHELP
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
BONUS
'''
