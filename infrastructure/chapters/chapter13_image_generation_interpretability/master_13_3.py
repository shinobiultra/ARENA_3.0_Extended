# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Directions in h-space", "icon": "1-circle-fill", "subtitle": "(25%)"},
    {"title": "A slider LoRA", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "Read the LoRA", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Erasing a concept", "icon": "4-circle-fill", "subtitle": "(12%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(13%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(10%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [13.3] Concept Directions and Diffusion LoRA
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-13-3.png" width="350">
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
A blue barn stands in a field. Can you turn just the barn red, leaving the field and the sky alone? You could write "a red barn" and draw again, but a new prompt gives a new picture.

This lesson is about two ways of putting a dial on Stable Diffusion 1.5: a direction you find in the UNet's bottleneck, and a small LoRA adapter you train from two prompts. The adapter is a good dial.
On three scenes it never saw, turning it to scale +2 moves CLIP's winter margin from -3.2 to +7.7, and scale -2 gives -8.1, a summer.
The bottleneck direction is not: at scale 4 it changes the background by 0.18 on a 0 to 1 scale, against 0.15 for a random direction of the same size, and it doesn't turn the barn red.
You will build both, measure both against controls, take the adapter apart with an SVD, and then use the same adapter machinery to make the model forget dogs. The signature figure of the lesson puts five dials on the same axes.

In this section you will:

- find a semantic direction in the UNet's bottleneck ("h-space") with a difference of means, and steer generation with it;
- train a concept-slider LoRA from two prompts, with no images;
- take the SVD of your LoRA's update and steer with its singular directions one at a time;
- erase a concept with the same machinery, and measure what else it erases;
- check every edit against norm-matched random directions, a swapped-prompt slider and unrelated prompts, and put every dial on one figure, *Dials on a diffusion model*.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [13.1] Diffusion Models and Cross-Attention Attribution, [15.1] LoRA and DoRA from Scratch, [9.1] Refusal Directions and Representation Engineering and [0.7] Foundations Toolkit.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Directions in h-space

You'll make Stable Diffusion 1.5 draw, score its pictures with CLIP, and test a direction found by a difference of means in the UNet's bottleneck against random and shuffled-label controls.

> ##### Learning Objectives
>
> - Implement CLIP margins and detection rates, and a region metric that separates the object from the background
> - Implement hooks that record and steer the UNet's mid block, and a difference-of-means direction with a norm-matched random control
> - Measure whether a direction moves the object's colour more than a random direction does, and when in the denoising it acts

### 2️⃣ A slider LoRA

You'll train a small LoRA that turns a neutral prompt towards "winter" and away from "summer", from two prompts and no images, and check it against a slider trained the wrong way round.

> ##### Learning Objectives
>
> - Implement the slider loss: a frozen model's guided noise prediction as the target for the adapted model
> - Implement a training loop for a LoRA on noised latents, and a dial that sets the adapter's scale
> - Compare the dial on scenes it never saw, and with a swapped-prompt control

### 3️⃣ Read the LoRA

You'll take the SVD of your LoRA's update, steer with singular directions one at a time, and put every dial on one figure.

> ##### Learning Objectives
>
> - Implement the thin SVD of a low-rank update and its rank truncation
> - Compare singular direction 1 alone, the remaining directions and a same-norm random adapter by their effect on the picture
> - Compare five dials on the same axes: slider, h-space direction, top singular direction, random adapter and swapped slider

### 4️⃣ Erasing a concept

You'll turn the slider's loss around to erase "dog", and measure what else the erasure takes with it.

> ##### Learning Objectives
>
> - Implement the erasure loss and reuse the training loop
> - Measure CLIP's detection rate on the erased concept against related and unrelated prompts

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict a slider's margin at a new scale, how much of a new slider one direction carries, and which edit disturbs the background most
> - Predict what an erasure does to a related concept, and what a late-step direction does at every step

### ☆ Bonus

Read why h-space steering is a weak dial in Stable Diffusion, what non-linear steering in FLUX does, and what this lesson doesn't show.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The exercise tests run on a CPU in seconds. The lessons' runs need a CUDA GPU: Stable Diffusion 1.5 in fp16 draws a 512 x 512 picture in about half a second, the three adapters train in about half a minute each, and about about 400 pictures are drawn in all.
A full run took about 8 minutes on an NVIDIA RTX 5090 Laptop GPU with a peak of 7.1 GiB, so a GPU with 12 GB should do (about 20 minutes).
The first run downloads Stable Diffusion 1.5 (about 2.2 GB in fp16) and CLIP ViT-B/32 (about 0.6 GB). Treat the difficulty ratings and time estimates as relative.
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
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
from torch import Tensor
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
from chapter13_image_generation_interpretability.exercises.part3_concept_directions_lora import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Directions in h-space
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Make Stable Diffusion draw something

Stable Diffusion 1.5 turns a prompt and a block of Gaussian noise into a picture by removing noise from a 4 x 64 x 64 latent in 20 steps, with classifier-free guidance (scale 7.5);
[13.1](../part1_diffusion_cross_attention/13.1_Diffusion_Models_and_Cross-Attention_Attribution_exercises.ipynb) and [13.2](../part2_denoising_time_causal_patching/13.2_Denoising-Time_Causal_Patching_exercises.ipynb) wrote that loop out.
Here we use the library's own loop, `utils.generate`, and put **hooks** into it.
One fact about the UNet's batch matters for everything below: with guidance, each step runs the UNet **once on a batch of 2n**, where the first n rows are the unconditional passes and the last n rows are the n prompts' passes.

The next cell loads the model and CLIP (the first run downloads about 2.2 GB and 0.6 GB) and draws four pictures. Everything in this lesson works on 512 x 512 pictures; we show them smaller.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pipe = utils.load_sd15(device)
clip = utils.load_clip(device)
unet = pipe.unet
ALPHAS = pipe.scheduler.alphas_cumprod.to(device)
first = utils.generate(pipe, ["a photo of a house with a garden"] * 2 + ["a photo of a church in a field"] * 2, [0, 1, 0, 1])
fig = utils.show_images(first, ["house, seed 0", "house, seed 1", "church, seed 0", "church, seed 1"], title="Stable Diffusion 1.5, 20 steps, no edits")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/first_pictures.png" width="700">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two measurements that don't need a human

To say whether an edit worked we need numbers, not an impression.

**CLIP margin.** CLIP puts an image and a sentence in the same space; their cosine similarity says how well they match ([12.1](../../../chapter12_vlm_interpretability/exercises/part1_clip_siglip/12.1_CLIP_and_SigLIP_from_Scratch_exercises.ipynb) builds CLIP).
The cosine to one sentence alone is hard to read, but the **difference** between two sentences, "in winter, covered in snow" and "in summer, green and sunny", is a dial: positive means more winter than summer. We multiply by 100 to get readable numbers.
The trap: CLIP is itself a model, and a picture can raise the margin by being *grey and cold* without being a convincing winter. We use it as a proxy and say so at the end of the lesson.

**Where the edit went.** For a colour edit we also want to know whether the *object* changed and the *background* didn't.
We need a mask of the object, and we get one without a segmentation model: draw the same prompt in two colours with the same seed ("a red car" and "a blue car"), and keep the pixels that differ.
Redness is R − (G + B)/2. An edit's **colour shift** is the mean redness change inside the mask; its **background change** is the RMS pixel change outside it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - CLIP scores

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Both functions take unit-length CLIP features (`utils.clip_image_features` and `utils.clip_text_features` compute them).

`clip_margin(image_features, positive, negative)`: image features [n, d], two text features [d]. Return the n margins, 100 × (cosine to `positive` − cosine to `negative`).

`zero_shot_rate(image_features, label_features, target)`: label features [k, d] (one sentence per label). An image is *detected* as a label when that label has the highest cosine to it.
Return the fraction of images detected as label number `target`, as a Python float. We use this in Part 4 to ask "is there still a dog?".

<details><summary>Hint</summary>

Cosine similarity of unit vectors is a matrix product. `argmax(-1)` over the labels gives the detected label.

</details>

<details><summary>Expected output</summary>

`All tests in `test_clip_scores` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def clip_margin(image_features: Tensor, positive: Tensor, negative: Tensor) -> Tensor:
#     """100 x (cosine to the positive text - cosine to the negative text), one per image."""
#     raise NotImplementedError()
#
#
# def zero_shot_rate(image_features: Tensor, label_features: Tensor, target: int) -> float:
#     """The fraction of images whose most similar label is label number `target`."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def clip_margin(image_features: Tensor, positive: Tensor, negative: Tensor) -> Tensor:
    """100 x (cosine to the positive text - cosine to the negative text), one per image."""
    return 100 * (image_features @ positive - image_features @ negative)


def zero_shot_rate(image_features: Tensor, label_features: Tensor, target: int) -> float:
    """The fraction of images whose most similar label is label number `target`."""
    return (image_features @ label_features.T).argmax(-1).eq(target).float().mean().item()
# END SOLUTION
# HIDE
if MAIN:
    tests.test_clip_scores(clip_margin, zero_shot_rate)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - where did the colour change?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Images here are float tensors [3, H, W] in [0, 1].

`colour_mask(image_a, image_b, threshold, window)`: a boolean [H, W] mask. A pixel *differs* when the mean over the three channels of |a − b| exceeds `threshold`.
Then average the 0/1 "differs" map over a `window` x `window` neighbourhood (`F.avg_pool2d` with stride 1 and padding `window // 2`) and keep the cells above one half, so that a stray pixel doesn't make an object.

`region_change(base, edited, mask)`: return `(colour_shift, background_change)` as floats: the mean of (redness of `edited` − redness of `base`) over the pixels in the mask, and the root-mean-square of `edited − base` over everything outside the mask (all three channels).

<details><summary>Hint</summary>

Redness is `img[0] - (img[1] + img[2]) / 2`, a [H, W] map. For the background, `(edited - base)[:, ~mask]` selects every channel at the pixels outside the mask.

</details>

<details><summary>Expected output</summary>

`All tests in `test_region_change` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def colour_mask(image_a: Tensor, image_b: Tensor, threshold: float = 0.25, window: int = 9) -> Tensor:
#     """A boolean [H, W] mask of where two images differ by more than `threshold`, smoothed over a window."""
#     raise NotImplementedError()
#
#
# def region_change(base: Tensor, edited: Tensor, mask: Tensor) -> tuple[float, float]:
#     """(mean redness change inside the mask, RMS pixel change outside the mask)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def colour_mask(image_a: Tensor, image_b: Tensor, threshold: float = 0.25, window: int = 9) -> Tensor:
    """A boolean [H, W] mask of where two images differ by more than `threshold`, smoothed over a window."""
    differs = ((image_a - image_b).abs().mean(0) > threshold).float()
    return F.avg_pool2d(differs[None, None], window, stride=1, padding=window // 2)[0, 0] > 0.5


def region_change(base: Tensor, edited: Tensor, mask: Tensor) -> tuple[float, float]:
    """(mean redness change inside the mask, RMS pixel change outside the mask)."""
    redness = lambda image: image[0] - (image[1] + image[2]) / 2
    colour_shift = (redness(edited) - redness(base))[mask].mean()
    background_change = (edited - base)[:, ~mask].square().mean().sqrt()
    return float(colour_shift), float(background_change)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_region_change(colour_mask, region_change)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## h-space: the bottleneck as a dial

The UNet squeezes the picture down to its narrowest point, the **mid block**, whose output is a 1280 x 8 x 8 tensor at every step, and then expands it back up. Kwon et al.
(*Diffusion Models Already Have a Semantic Latent Space*) called that bottleneck **h-space** and found that in some diffusion models, adding a fixed vector to it at each step changes one attribute of the picture (a smile, an age) and little else.
Their recipe for *finding* such a vector is a difference of means ([9.1](../../../chapter9_alignment_interpretability/exercises/part1_refusal_directions/9.1_Refusal_Directions_and_Representation_Engineering_exercises.ipynb) builds it for a language model): record h at every step while the model draws "a **red** car", and again for "a **blue** car", and subtract the means.
Then, while drawing something else, add `scale` times that difference back.

Does it work in Stable Diffusion, where the text enters at *every* attention layer, not only at the bottleneck? That is the experiment. We take the three hooks and the direction from a few lines each.

Two details: the direction has one entry **per step** (shape [20, 1280, 8, 8]), and a hook sees the whole guided batch, so it must write only into the **conditional half** (rows n to 2n−1): editing the unconditional half too would cancel in the guidance sum.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - hooks and directions

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

A forward hook is called as `hook(module, inputs, output)` after a module runs; if it returns a tensor, that replaces the output. The mid block's output is [2n, 1280, 8, 8].

`record_midblock_hook(store)`: returns a hook that appends a **copy** of the conditional half of the output ([n, 1280, 8, 8], detached) to the list `store` at each call and returns `None`.

`steer_midblock_hook(direction, scale, steps)`: returns a hook that counts its own calls (the first UNet call of a picture is step 0).
At call `k`, if `k` is in the set `steps`, it returns the output with `scale * direction[k]` added to the conditional half; otherwise it changes nothing. `direction` is [20, 1280, 8, 8].

`hspace_direction(acts_a, acts_b)`: activations [generations, steps, C, h, w] from two sets of generations; return the difference of the two means over generations, [steps, C, h, w].

`random_direction_like(direction, seed)`: the control: Gaussian noise from a CPU generator seeded with `seed`, rescaled so that **each step's** slice has the same norm as `direction`'s.

<details><summary>Hint</summary>

Don't edit the output in place: `output = output.clone()` first. The hook's own counter can live in a small dict or list that the inner function closes over.

</details>

<details><summary>Expected output</summary>

`All tests in `test_midblock_hooks` passed!` and `All tests in `test_hspace_direction` passed!` The tests use hand-built tensors with a batch of two images, and check that the unconditional half is untouched.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def record_midblock_hook(store: list):
#     """A forward hook that appends a copy of the conditional half of the mid block's output to `store` at every call."""
#     raise NotImplementedError()
#
#
# def steer_midblock_hook(direction: Tensor, scale: float, steps: set[int]):
#     """A forward hook that adds scale * direction[k] to the conditional half of the mid block's output at call k, for k in `steps`."""
#     raise NotImplementedError()
#
#
# def hspace_direction(acts_a: Tensor, acts_b: Tensor) -> Tensor:
#     """Difference of means over generations: [generations, steps, C, h, w] x 2 -> [steps, C, h, w]."""
#     raise NotImplementedError()
#
#
# def random_direction_like(direction: Tensor, seed: int) -> Tensor:
#     """A Gaussian direction with the same norm as `direction` at every step."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def record_midblock_hook(store: list):
    """A forward hook that appends a copy of the conditional half of the mid block's output to `store` at every call."""

    def hook(module, inputs, output):
        store.append(output[output.shape[0] // 2 :].detach().clone())

    return hook


def steer_midblock_hook(direction: Tensor, scale: float, steps: set[int]):
    """A forward hook that adds scale * direction[k] to the conditional half of the mid block's output at call k, for k in `steps`."""
    calls = {"n": 0}

    def hook(module, inputs, output):
        step = calls["n"]
        calls["n"] += 1
        if step not in steps:
            return None
        output = output.clone()
        output[output.shape[0] // 2 :] += scale * direction[step].to(output)
        return output

    return hook


def hspace_direction(acts_a: Tensor, acts_b: Tensor) -> Tensor:
    """Difference of means over generations: [generations, steps, C, h, w] x 2 -> [steps, C, h, w]."""
    return acts_a.mean(0) - acts_b.mean(0)


def random_direction_like(direction: Tensor, seed: int) -> Tensor:
    """A Gaussian direction with the same norm as `direction` at every step."""
    noise = t.randn(direction.shape, generator=t.Generator("cpu").manual_seed(seed))
    return noise * (direction.flatten(1).norm(dim=1) / noise.flatten(1).norm(dim=1)).view(-1, 1, 1, 1)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_midblock_hooks(record_midblock_hook, steer_midblock_hook)
    tests.test_hspace_direction(hspace_direction, random_direction_like)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Fit a direction and test it on objects it has never seen

Prompts are templates: "a {colour} {object} on a {scene}". We **fit** the direction on six (object, scene) pairs, each drawn in red and in blue with the same seed (12 pictures), and **test** it on four other pairs with new seeds, starting from the blue picture and asking for red.
`capture_midblock` draws prompts with the recording hook on the mid block and returns the activations as [generations, 20 steps, 1280, 8, 8].

We compare three directions at the same norm, each added at every step: the real difference of means, a **random direction** of the same size (the control that should fail), and a **shuffled-label direction** (the same twelve generations, split into two random groups of six instead of by colour: it keeps the data and destroys the concept).
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def capture_midblock(pipe, prompts: list[str], seeds: list[int]) -> Tensor:
    """Draw each prompt with the recording hook on the mid block: [generations, steps, 1280, 8, 8] (on the CPU, float32)."""
    store: list[Tensor] = []
    utils.generate(pipe, prompts, seeds, hooks=[(pipe.unet.mid_block, record_midblock_hook(store))])
    return t.stack(store, dim=1).float().cpu()


FIT_OBJECTS = [("car", "street"), ("bus", "field"), ("boat", "lake"), ("house", "hill"), ("bicycle", "beach"), ("chair", "garden")]
TEST_OBJECTS = [("truck", "road"), ("tent", "meadow"), ("bench", "park"), ("barn", "farm")]
FIT_SEEDS, TEST_SEEDS = list(range(10, 16)), [30, 31, 32, 33]
coloured = lambda colour, obj: f"a {colour} {obj[0]} on a {obj[1]}"

red_acts = capture_midblock(pipe, [coloured("red", o) for o in FIT_OBJECTS], FIT_SEEDS)
blue_acts = capture_midblock(pipe, [coloured("blue", o) for o in FIT_OBJECTS], FIT_SEEDS)
colour_direction = hspace_direction(red_acts, blue_acts)
pool = t.cat([red_acts, blue_acts])
split = t.randperm(len(pool), generator=t.Generator().manual_seed(0))
shuffled_direction = hspace_direction(pool[split[:6]], pool[split[6:]])
random_direction = random_direction_like(colour_direction, seed=0)
print(f"direction shape {tuple(colour_direction.shape)}; norm per step (steps 0, 5, 10, 15, 19): {[round(float(colour_direction[k].norm())) for k in (0, 5, 10, 15, 19)]}")
print(f"cosine between the real and the shuffled-label direction: {float(F.cosine_similarity(colour_direction.flatten(), shuffled_direction.flatten(), dim=0)):.2f}")

# The test pictures: blue (the starting point), red (what a real red prompt draws), and the mask of where they differ.
blue_test = utils.generate(pipe, [coloured("blue", o) for o in TEST_OBJECTS], TEST_SEEDS)
red_test = utils.generate(pipe, [coloured("red", o) for o in TEST_OBJECTS], TEST_SEEDS)
masks = [colour_mask(b, r) for b, r in zip(blue_test, red_test)]
print(f"the mask covers {np.mean([float(m.float().mean()) for m in masks]):.0%} of each test picture on average")


def edit_colour(direction: Tensor, scale: float, steps: set[int]) -> Tensor:
    """Draw the four blue test pictures with the direction added to the mid block at `steps`."""
    return utils.generate(pipe, [coloured("blue", o) for o in TEST_OBJECTS], TEST_SEEDS, hooks=[(unet.mid_block, steer_midblock_hook(direction, scale, steps))])


def mean_region_change(edited: Tensor) -> tuple[float, float]:
    """Colour shift and background change, averaged over the four test pictures."""
    return tuple(float(np.mean(v)) for v in zip(*[region_change(b, e, m) for b, e, m in zip(blue_test, edited, masks)]))


ALL_STEPS = set(range(20))
print(f"a real red prompt:      colour shift {mean_region_change(red_test)[0]:+.3f}, background change {mean_region_change(red_test)[1]:.3f}")
print(f"nothing (blue again):   colour shift {mean_region_change(blue_test)[0]:+.3f}, background change {mean_region_change(blue_test)[1]:.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">direction shape (20, 1280, 8, 8); norm per step (steps 0, 5, 10, 15, 19): [231, 409, 446, 462, 445]
cosine between the real and the shuffled-label direction: 0.11
the mask covers 24% of each test picture on average
a real red prompt:      colour shift +0.455, background change 0.133
nothing (blue again):   colour shift +0.000, background change 0.000</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Before the numbers, one more prediction, because the hook has a time axis too.

**Make a prediction first:** add the red-minus-blue direction (scale 4) to the **first 5 steps only**, or to the **last 5 steps only**, in the held-out pictures. Which changes the colour of the object more, and how does either compare with adding it at all 20 steps?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SCALE = 4.0
rows = {
    "real direction, all 20 steps": edit_colour(colour_direction, SCALE, ALL_STEPS),
    "real direction, first 5 steps": edit_colour(colour_direction, SCALE, set(range(5))),
    "real direction, last 5 steps": edit_colour(colour_direction, SCALE, set(range(15, 20))),
    "random direction, all 20 steps": edit_colour(random_direction, SCALE, ALL_STEPS),
    "shuffled-label direction, all 20": edit_colour(shuffled_direction, SCALE, ALL_STEPS),
}
print(f"{'(scale 4)':34s}{'colour shift':>14s}{'background change':>20s}")
for name, images in rows.items():
    shift, background = mean_region_change(images)
    print(f"{name:34s}{shift:>+14.3f}{background:>20.3f}")
fig = utils.show_images(
    t.stack([blue_test[3], red_test[3], rows["real direction, all 20 steps"][3], rows["random direction, all 20 steps"][3],
             blue_test[1], red_test[1], rows["real direction, all 20 steps"][1], rows["random direction, all 20 steps"][1]]),
    ["blue barn (start)", "real red barn", "h-space edit", "random edit", "blue tent (start)", "real red tent", "h-space edit", "random edit"],
    columns=4, title="Turning it red in h-space (scale 4, all steps) against a random direction of the same norm",
)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/hspace_colour.png" width="700">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">(scale 4)                           colour shift   background change
real direction, all 20 steps              +0.050               0.181
real direction, first 5 steps             +0.051               0.149
real direction, last 5 steps              -0.001               0.048
random direction, all 20 steps            +0.056               0.146
shuffled-label direction, all 20          +0.121               0.168</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The first table says how far the objects' redness moved inside the mask and how much of the rest of the picture changed. A real red prompt moves the mask by +0.455 and changes the background by 0.133, which is the standard to compare with.
The h-space direction at scale 4 moves the mask by +0.05 and the background by 0.18, and a random direction of the same size does about the same (+0.06 and 0.15).
The shuffled-label direction (the same test pictures with the red and blue labels shuffled) moves the mask by +0.12, which tells you how big a difference of means that carries no colour can look.
So the direction does not carry "red" in a way you can steer with. Steering in the last five steps changes the background least (0.05) because it changes least overall. The pictures show a blue barn staying blue under the direction.

</details>

## Summary of 1️⃣

- A difference of means in the bottleneck gives a direction per step, and you can add it back with a forward hook.
- Compare it with a random direction of the same norm and with a direction from shuffled labels before you believe it: here the colour direction does no better than they do.
- In Stable Diffusion 1.5 the text prompt, through cross-attention, decides colour; the bottleneck is a weak place to steer from.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ A slider LoRA
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A dial you train from two prompts

A direction in h-space is found by *looking* (difference of means) and then added at inference.
A **concept slider** (Gandikota et al., *Concept Sliders*) goes the other way: it *trains* a small LoRA so that the model, given a neutral prompt, predicts the noise it would have predicted for a different prompt.
There are no images to collect. The recipe uses only the model itself:

1. Pick a **neutral prompt** *c* ("a photo of a village") and two edited ones: *c*<sup>+</sup> ("..., in winter, covered in snow") and *c*<sup>−</sup> ("..., in summer, green and sunny").
2. Noise one of the model's own pictures to a random time *t*, giving a noisy latent *x<sub>t</sub>*, and ask the **frozen** model for its noise prediction under each prompt: ε(*c*), ε(*c*<sup>+</sup>), ε(*c*<sup>−</sup>).
3. The **target** is ε(*c*) + η (ε(*c*<sup>+</sup>) − ε(*c*<sup>−</sup>)): the neutral prediction, pushed along the direction from "summer" to "winter". η (we use 2) says how hard.
4. Train a LoRA so that the *adapted* model's prediction for the neutral prompt *c* matches the target.

After training, the adapter's `scale` is the dial: 0 is the original model, +1 the trained update, +2 twice it, and a negative scale pushes the other way.
(You built LoRA in [15.1](../../../chapter15_peft_misalignment/exercises/part1_lora_dora/15.1_LoRA_and_DoRA_from_Scratch_exercises.ipynb); `utils.inject_lora` is that adapter, wrapped around the four attention projections of every attention block of the UNet:
128 layers, rank 4, about 0.8 million trainable numbers against 860 million frozen ones.)

One trick worth knowing: the frozen model's predictions are the *same network with the adapter switched off*, so we don't need a second copy of the UNet: setting `scale = 0` turns the adapter off.
The flip side: the adapter is **on, at scale 1,** whenever you don't say otherwise, so every call below that should see the plain model sits inside `apply_slider(lora, 0.0)`.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the dial

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `apply_slider(lora, scale)`, a context manager (use `@contextmanager`) that sets the `scale` of every layer in `lora` (a dict of `LoRALinear` layers) for the duration of a `with` block and puts the old scales back afterwards, even if the block raises.

<details><summary>Hint</summary>

Save `{name: layer.scale}` first; restore it in a `finally`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_apply_slider` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @contextmanager
# def apply_slider(lora: dict[str, utils.LoRALinear], scale: float):
#     """Set every adapter layer's scale for the duration of a `with` block, then restore the old scales."""
#     raise NotImplementedError()
#     yield
# END EXERCISE
# SOLUTION
@contextmanager
def apply_slider(lora: dict[str, utils.LoRALinear], scale: float):
    """Set every adapter layer's scale for the duration of a `with` block, then restore the old scales."""
    old = {name: layer.scale for name, layer in lora.items()}
    for layer in lora.values():
        layer.scale = scale
    try:
        yield
    finally:
        for name, layer in lora.items():
            layer.scale = old[name]
# END SOLUTION
# HIDE
if MAIN:
    tests.test_apply_slider(apply_slider)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the slider loss

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `slider_loss(unet, lora, x_t, timesteps, neutral, positive, negative, eta)` for a batch of noisy latents `x_t` [b, 4, h, w] at `timesteps` [b], with prompt embeddings `neutral`, `positive`, `negative` of shape [b, 77, 768].
The UNet is called as `unet(x, timesteps, encoder_hidden_states=embeddings, return_dict=False)[0]`.

1. With the adapter **off** (`apply_slider(lora, 0.0)`) and no gradients, get ε for the three prompts (one UNet call on a batch of 3b is fastest) and form the target ε<sub>neutral</sub> + η (ε<sub>positive</sub> − ε<sub>negative</sub>).
2. With the adapter at **scale 1**, get the prediction for the neutral prompt.
3. Return the mean squared error between that prediction and the target, as a float32 scalar.

<details><summary>Hint</summary>

`x_t.repeat(3, 1, 1, 1)`, `timesteps.repeat(3)` and `t.cat([neutral, positive, negative])` make one batch; `.chunk(3)` splits the answer back. Cast the UNet's fp16 outputs with `.float()` before the loss.

</details>

<details><summary>Expected output</summary>

`All tests in `test_slider_loss` passed!` The test uses a stand-in UNet with one adapted layer, so every number is visible.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def slider_loss(unet, lora, x_t: Tensor, timesteps: Tensor, neutral: Tensor, positive: Tensor, negative: Tensor, eta: float = 2.0) -> Tensor:
#     """MSE between the adapted model's prediction for the neutral prompt and eps(neutral) + eta (eps(positive) - eps(negative)) from the frozen model."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def slider_loss(unet, lora, x_t: Tensor, timesteps: Tensor, neutral: Tensor, positive: Tensor, negative: Tensor, eta: float = 2.0) -> Tensor:
    """MSE between the adapted model's prediction for the neutral prompt and eps(neutral) + eta (eps(positive) - eps(negative)) from the frozen model."""
    with t.no_grad(), apply_slider(lora, 0.0):
        eps = unet(x_t.repeat(3, 1, 1, 1), timesteps.repeat(3), encoder_hidden_states=t.cat([neutral, positive, negative]), return_dict=False)[0].float()
        eps_neutral, eps_positive, eps_negative = eps.chunk(3)
        target = eps_neutral + eta * (eps_positive - eps_negative)
    with apply_slider(lora, 1.0):
        student = unet(x_t, timesteps, encoder_hidden_states=neutral, return_dict=False)[0].float()
    return F.mse_loss(student, target)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_slider_loss(slider_loss)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the training loop

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `train_slider(unet, lora, loss_fn, latents, alphas_cumprod, steps, lr, seed)`. It is a generic loop: Part 4 reuses it with a different loss. Each step:

1. draw one latent index, one timestep from `[100, 900)` and one Gaussian noise from a CPU `t.Generator` seeded with `seed`;
2. make the noisy latent with `utils.add_noise(x0, noise, timesteps, alphas_cumprod)` (the forward process from [13.1](../part1_diffusion_cross_attention/13.1_Diffusion_Models_and_Cross-Attention_Attribution_exercises.ipynb));
3. compute `loss = loss_fn(x_t, timesteps, index)` and take an AdamW step (no weight decay) on `utils.lora_parameters(lora)` only;
4. record the loss as a float.

Multiply the loss by `LOSS_SCALE = 1024` before `.backward()`. The UNet runs in fp16, where tiny gradients round to zero; Adam divides the gradient scale out again, so this changes nothing else. Return the list of losses.

<details><summary>Hint</summary>

`index = t.randint(0, len(latents), (1,), generator=generator)` lives on the CPU; indexing a GPU tensor with it is fine. Move `timesteps` to the latents' device before you call `add_noise` and `loss_fn`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_train_slider` passed!` The test checks the noise statistics of `x_t`, the timestep range, that only the adapter changes, and that the same seed gives the same run.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# LOSS_SCALE = 1024.0
#
#
# def train_slider(unet, lora, loss_fn, latents: Tensor, alphas_cumprod: Tensor, steps: int = 300, lr: float = 2e-4, seed: int = 0) -> list[float]:
#     """Train the adapter's parameters to minimise loss_fn(x_t, timesteps, index) on noised copies of `latents`."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
LOSS_SCALE = 1024.0


def train_slider(unet, lora, loss_fn, latents: Tensor, alphas_cumprod: Tensor, steps: int = 300, lr: float = 2e-4, seed: int = 0) -> list[float]:
    """Train the adapter's parameters to minimise loss_fn(x_t, timesteps, index) on noised copies of `latents`."""
    generator = t.Generator("cpu").manual_seed(seed)
    optimizer = t.optim.AdamW(utils.lora_parameters(lora), lr=lr, weight_decay=0.0)
    losses = []
    for _ in tqdm(range(steps), desc="training"):
        index = t.randint(0, len(latents), (1,), generator=generator)
        timesteps = t.randint(100, 900, (1,), generator=generator).to(latents.device)
        noise = t.randn(latents[index].shape, generator=generator)
        x_t = utils.add_noise(latents[index], noise, timesteps, alphas_cumprod)
        loss = loss_fn(x_t, timesteps, index)
        optimizer.zero_grad(set_to_none=True)
        (loss * LOSS_SCALE).backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses
# END SOLUTION
# HIDE
if MAIN:
    tests.test_train_slider(train_slider)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Train the winter slider

Training data: eight scenes, each drawn twice by the base model (so 16 clean latents, no outside images). The prompts are templates again, "a photo of {scene}" plus a winter or summer ending. We test on **three scenes the slider never saw**.
The training step is cheap because it runs on one latent at a time; 300 steps take about half a minute.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TRAIN_SCENES = ["a village", "a street in a town", "a forest road", "a lake with a boat", "a farm", "a park with a bench", "a harbour", "a mountain valley"]
HELD_SCENES = ["a house with a garden", "a bridge over a river", "a church in a field"]
neutral_prompt = lambda scene: f"a photo of {scene}"
WINTER, SUMMER = ", in winter, covered in snow", ", in summer, green and sunny"
embed = lambda texts: pipe.encode_prompt(texts, device, 1, False)[0]  # conditional embeddings only, [n, 77, 768]

# 16 clean latents from the base model, two per scene; embeddings for the same 16 in the same order.
train_prompts = [neutral_prompt(s) for s in TRAIN_SCENES] * 2
clean_latents = utils.generate(pipe, train_prompts, list(range(100, 116)), output="latent").clone()
neutral_emb, winter_emb, summer_emb = embed(train_prompts), embed([p + WINTER for p in train_prompts]), embed([p + SUMMER for p in train_prompts])

lora = utils.inject_lora(unet, rank=4)
print(f"{len(lora)} adapted layers, {sum(p.numel() for p in utils.lora_parameters(lora)) / 1e6:.2f} M trainable numbers, {sum(p.numel() for p in unet.parameters() if not p.requires_grad) / 1e6:.0f} M frozen")
slider_loss_fn = lambda x_t, timesteps, i: slider_loss(unet, lora, x_t, timesteps, neutral_emb[i], winter_emb[i], summer_emb[i], eta=2.0)
losses = train_slider(unet, lora, slider_loss_fn, clean_latents, ALPHAS, steps=300, lr=2e-4, seed=0)
slider_state = utils.lora_state(lora)
print(f"loss: first 20 steps {np.mean(losses[:20]):.5f}, last 20 steps {np.mean(losses[-20:]):.5f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">128 adapted layers, 0.80 M trainable numbers, 860 M frozen
loss: first 20 steps 0.00075, last 20 steps 0.00020</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the slider was trained at scale +1 only, on eight scenes. On the three held-out scenes, which CLIP winter margins do you expect at scales −2, −1, 0, +1 and +2? Does +2 go twice as far as +1? Does −1 look like summer?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

winter_text = utils.clip_text_features(clip, ["a photo in winter, covered in snow", "a photo in summer, green and sunny"])
winter_margin = lambda images: clip_margin(utils.clip_image_features(clip, images), winter_text[0], winter_text[1])
HELD_PROMPTS = [neutral_prompt(s) for s in HELD_SCENES] * 2  # three scenes x two seeds
HELD_SEEDS = [0, 1, 2, 3, 4, 5]
SCALES = [-2, -1, 0, 1, 2]


def draw_with_slider(scale: float) -> Tensor:
    """The six held-out pictures with the adapter's dial set to `scale`."""
    with apply_slider(lora, scale):
        return utils.generate(pipe, HELD_PROMPTS, HELD_SEEDS)


slider_images = {scale: draw_with_slider(scale) for scale in SCALES}
slider_margins = {scale: winter_margin(images) for scale, images in slider_images.items()}
print(f"{'scale':>6s}{'mean winter margin':>22s}   per picture")
for scale in SCALES:
    print(f"{scale:>+6d}{float(slider_margins[scale].mean()):>22.2f}   {[round(float(m), 1) for m in slider_margins[scale]]}")
fig = utils.show_images(
    t.stack([slider_images[s][k] for k in (0, 1, 2) for s in (-2, 0, 2)]),
    [f"{name}, scale {s:+d}" for name in ("house", "bridge", "church") for s in (-2, 0, 2)],
    columns=3, title="The slider on three scenes it never saw",
)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/slider_three_scenes.png" width="500">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"> scale    mean winter margin   per picture
    -2                 -8.10   [-8.8, -7.9, -6.8, -8.8, -10.3, -6.0]
    -1                 -7.90   [-8.7, -8.0, -7.9, -8.6, -10.1, -4.1]
    +0                 -3.19   [-6.9, 1.6, 0.0, -8.2, -7.4, 1.7]
    +1                  9.68   [6.9, 11.2, 9.6, 11.3, 9.7, 9.3]
    +2                  7.71   [5.0, 7.3, 10.2, 10.1, 9.6, 4.0]</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The loss falls by a factor of about four over the 300 steps. The table is the held-out result: the mean margin is -3.2 at scale 0, rises to 9.7 at +1 and sits at 7.71 at +2, and falls to about -8 at -1 and -2. The six individual margins all rise at +1.
Past +1 the margin stops rising: the pictures turn grey and foggy, not more wintry. The figure shows summer at negative scales and snow at positive ones, on scenes that were never in the training set.

</details>

## The control: a slider trained the wrong way round

The slider moves the picture towards winter. Would *any* adapter trained with this loop on these prompts do that, or does the direction of the movement come from the two prompts?
Train the same adapter again with the two ending prompts **swapped** (winter is now the "negative"): it must move the picture the other way.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.reset_lora(lora, seed=0)
swapped_loss_fn = lambda x_t, timesteps, i: slider_loss(unet, lora, x_t, timesteps, neutral_emb[i], summer_emb[i], winter_emb[i], eta=2.0)
swapped_losses = train_slider(unet, lora, swapped_loss_fn, clean_latents, ALPHAS, steps=300, lr=2e-4, seed=0)
swapped_state = utils.lora_state(lora)
swapped_images = {scale: draw_with_slider(scale) for scale in SCALES}
swapped_margins = {scale: winter_margin(images) for scale, images in swapped_images.items()}
print(f"{'scale':>6s}{'swapped slider':>16s}{'winter slider':>16s}")
for scale in SCALES:
    print(f"{scale:>+6d}{float(swapped_margins[scale].mean()):>16.2f}{float(slider_margins[scale].mean()):>16.2f}")
utils.load_lora_state(lora, slider_state)  # back to the winter slider


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"> scale  swapped slider   winter slider
    -2            6.72           -8.10
    -1            2.73           -7.90
    +0           -3.19           -3.19
    +1           -9.44            9.68
    +2          -10.07            7.71</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The swapped slider is trained with the two prompts exchanged, so it should do the opposite, and it does: +6.7 at scale -2 and -10.1 at +2, a mirror of the winter slider. The adapter is not producing "change" in general; it learned a direction with a sign.

</details>

## Summary of 2️⃣

- A concept slider is a LoRA trained so that, on a neutral prompt, it predicts the difference between two prompts' noise; its `scale` is then a dial.
- It generalises to scenes it never saw, in both directions, and the swapped-prompt control flips it.
- Its effect saturates past scale 1, and large scales damage the picture.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Read the LoRA
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The update, one direction at a time

Every adapted layer adds a rank-4 matrix ΔW = B A to its frozen weight W. A matrix is a sum of rank-1 pieces, and the **SVD** says which pieces are biggest:
ΔW = σ<sub>1</sub> u<sub>1</sub>v<sub>1</sub><sup>T</sup> + σ<sub>2</sub> u<sub>2</sub>v<sub>2</sub><sup>T</sup> + ... where σ<sub>1</sub> ≥ σ<sub>2</sub> ≥ ... are the singular values.
Each piece reads the input along one direction v<sub>i</sub> and writes the output along one direction u<sub>i</sub>, so "singular direction 1" is the single most important read-and-write the adapter does in that layer.
Keeping only the first *k* pieces gives the best rank-*k* approximation of ΔW (Eckart–Young), and for a rank-4 update, *k* = 4 is everything.
(If the SVD is new, [0.7 Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds it and its effective rank. The trap to remember: singular values measure *size*, not *importance*.
A big singular direction can do nothing, and a small one can matter.)

We took the same SVD of a layer's update in [15.1](../../../chapter15_peft_misalignment/exercises/part1_lora_dora/15.1_LoRA_and_DoRA_from_Scratch_exercises.ipynb); here the question is about the *picture*: if we keep only singular direction 1 of every layer, does the slider still turn the winter dial?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the SVD of the update, and rank truncation

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement two functions.

`lora_update_svd(lora)` returns `{layer name: (U, S, Vh)}`, the thin SVD of each layer's update ΔW = `layer.B @ layer.A` (shape [out, in], **without** the dial's scale): `U` is [out, r], `S` [r] largest first, `Vh` [r, in], with r = `layer.rank`.

`rank_truncate(svds, k)` returns `{layer name: (B_k, A_k)}`, new factors whose product is the best rank-*k* approximation: `B_k = U[:, :k] * S[:k]` and `A_k = Vh[:k]`. Raise `ValueError` unless 1 ≤ k ≤ r.
`utils.load_lora_state(lora, state)` installs factors like these into the adapter, zero-padded to rank 4.

<details><summary>Hint</summary>

The update has at most 4 non-zero singular values, but a full SVD of a 1280 x 1280 matrix is slow. Exact shortcut: `Qb, Rb = t.linalg.qr(B)` and `Qa, Ra = t.linalg.qr(A.T)` make ΔW = Qb (Rb Ra<sup>T</sup>) Qa<sup>T</sup>.
Take the SVD `Us, S, Vsh` of the small 4 x 4 matrix Rb Ra<sup>T</sup>, and then U = Qb Us and Vh = Vsh Qa<sup>T</sup>. Run it in float32.

</details>

<details><summary>Expected output</summary>

`All tests in `test_lora_update_svd` passed!` The test rebuilds B @ A from your factors, checks the singular values against `t.linalg.svdvals`, checks the Eckart-Young error of rank 1, and that a rank-1 update has one non-zero singular value.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def lora_update_svd(lora: dict[str, utils.LoRALinear]) -> dict[str, tuple[Tensor, Tensor, Tensor]]:
#     """{name: (U, S, Vh)}: the thin SVD of each layer's update B @ A."""
#     raise NotImplementedError()
#
#
# def rank_truncate(svds: dict[str, tuple[Tensor, Tensor, Tensor]], k: int) -> dict[str, tuple[Tensor, Tensor]]:
#     """{name: (B_k, A_k)} with B_k @ A_k the best rank-k approximation of each update."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def lora_update_svd(lora: dict[str, utils.LoRALinear]) -> dict[str, tuple[Tensor, Tensor, Tensor]]:
    """{name: (U, S, Vh)}: the thin SVD of each layer's update B @ A."""
    svds = {}
    for name, layer in lora.items():
        # ΔW = B A with B [out, r] and A [r, in]: QR both thin factors, then the SVD of a tiny r x r matrix is exact.
        q_b, r_b = t.linalg.qr(layer.B.detach().float().cpu())
        q_a, r_a = t.linalg.qr(layer.A.detach().float().cpu().T)
        u_small, S, vh_small = t.linalg.svd(r_b @ r_a.T)
        svds[name] = (q_b @ u_small, S, vh_small @ q_a.T)
    return svds


def rank_truncate(svds: dict[str, tuple[Tensor, Tensor, Tensor]], k: int) -> dict[str, tuple[Tensor, Tensor]]:
    """{name: (B_k, A_k)} with B_k @ A_k the best rank-k approximation of each update."""
    state = {}
    for name, (U, S, Vh) in svds.items():
        if not 1 <= k <= len(S):
            raise ValueError(f"k must be between 1 and the adapter's rank ({len(S)}), got {k}")
        state[name] = (U[:, :k] * S[:k], Vh[:k])
    return state
# END SOLUTION
# HIDE
if MAIN:
    tests.test_lora_update_svd(lora_update_svd, rank_truncate)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a random adapter of the same size

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

A slider that changes the picture might do so just because *any* update of that size changes the picture. The control is an adapter with the same shapes and the same **norm** as yours, pointing somewhere random.

Implement `random_lora_like(lora, seed)`, returning `{layer name: (B, A)}`: for each layer draw Gaussian `B` [out, r] and `A` [r, in] from a CPU generator seeded with `seed`, then scale `B` so that the Frobenius norm of `B @ A` equals that of the real layer's `layer.B @ layer.A`.

<details><summary>Hint</summary>

Match the norm of the *product*, not of the two factors separately: the product's norm is what scales with `B`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_random_lora_like` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def random_lora_like(lora: dict[str, utils.LoRALinear], seed: int) -> dict[str, tuple[Tensor, Tensor]]:
#     """{name: (B, A)}: a random update of the same shape and the same Frobenius norm as each real layer's update."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def random_lora_like(lora: dict[str, utils.LoRALinear], seed: int) -> dict[str, tuple[Tensor, Tensor]]:
    """{name: (B, A)}: a random update of the same shape and the same Frobenius norm as each real layer's update."""
    generator = t.Generator("cpu").manual_seed(seed)
    state = {}
    for name, layer in lora.items():
        B = t.randn(layer.B.shape, generator=generator)
        A = t.randn(layer.A.shape, generator=generator)
        real = (layer.B.detach().float().cpu() @ layer.A.detach().float().cpu()).norm()
        state[name] = (B * (real / (B @ A).norm()), A)
    return state
# END SOLUTION
# HIDE
if MAIN:
    tests.test_random_lora_like(random_lora_like)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How big is each direction?

First the spectrum. For each of the 128 layers we take the SVD of the winter slider's update, and then average the singular values (and the share of squared size each direction carries) over layers.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.load_lora_state(lora, slider_state)
svds = lora_update_svd(lora)
sigma = t.stack([S for _, S, _ in svds.values()])  # [layers, 4]
energy = sigma.square() / sigma.square().sum(1, keepdim=True)
print("mean singular value of the four directions:", [round(float(v), 3) for v in sigma.mean(0)])
print("mean share of squared size:                ", [round(float(v), 2) for v in energy.mean(0)])
print(f"layers where direction 1 carries more than half the squared size: {int((energy[:, 0] > 0.5).sum())} of {len(svds)}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">mean singular value of the four directions: [0.177, 0.079, 0.057, 0.043]
mean share of squared size:                 [0.65, 0.18, 0.1, 0.06]
layers where direction 1 carries more than half the squared size: 82 of 128</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** keep only singular direction 1 of every layer (a rank-1 slider, scale +1) and draw the held-out pictures. Its share of the squared size is about what the print above says.
Which share of the full slider's winter effect will it keep: about that share, about all of it, or about none?
Then the opposite question, for directions 2 to 4 together.

The **effect** of a variant at scale +1 is its mean margin minus the margin at scale 0; its **share** is that effect over the full slider's effect.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def variant_margin(state: dict, scale: float = 1.0) -> float:
    """Mean winter margin on the held-out pictures with the adapter set to `state` at the given dial."""
    utils.load_lora_state(lora, state)
    return float(winter_margin(draw_with_slider(scale)).mean())


rest_svds = {name: (U[:, 1:], S[1:], Vh[1:]) for name, (U, S, Vh) in svds.items()}
baseline_margin = float(slider_margins[0].mean())
variants = {
    "full slider (rank 4)": slider_state,
    "singular direction 1 only": rank_truncate(svds, 1),
    "directions 1 and 2": rank_truncate(svds, 2),
    "directions 2 to 4 (no direction 1)": rank_truncate(rest_svds, 3),
    "random adapter, same norm": random_lora_like(lora, seed=0),
}
variant_margins = {name: variant_margin(state) for name, state in variants.items()}
full_effect = variant_margins["full slider (rank 4)"] - baseline_margin
print(f"margin at scale 0: {baseline_margin:.2f}")
print(f"{'variant at scale +1':38s}{'margin':>9s}{'effect':>9s}{'share':>8s}")
for name, margin in variant_margins.items():
    print(f"{name:38s}{margin:>9.2f}{margin - baseline_margin:>+9.2f}{(margin - baseline_margin) / full_effect:>8.2f}")
utils.load_lora_state(lora, slider_state)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">margin at scale 0: -3.19
variant at scale +1                      margin   effect   share
full slider (rank 4)                       9.68   +12.87    1.00
singular direction 1 only                  9.87   +13.07    1.02
directions 1 and 2                         9.75   +12.94    1.01
directions 2 to 4 (no direction 1)        -3.07    +0.12    0.01
random adapter, same norm                 -3.32    -0.13   -0.01</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Direction 1 carries about 65% of the squared size of the update on average, directions 2 to 4 about 18%, 10% and 6%; in 82 of the 128 layers direction 1 alone has more than half.
The table at scale +1 says what each piece does: direction 1 alone reproduces the whole effect (margin 9.8 against 9.7), directions 1 and 2 as well, directions 2 to 4 do nothing (-3.05), and a random adapter of the same norm does nothing (-3.3).
The effect of this slider lives in one singular direction per layer.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature figure: dials on a diffusion model

Now we put every dial on the same axes. We already have the winter slider, the swapped slider (the other way round), the top singular direction alone and the same-norm random adapter.
One more candidate from Part 1: an **h-space winter direction**, found the way Part 1 found the colour direction (a difference of means over winter and summer generations of the eight training scenes, same seeds), at the same norm-scale: scale 1 is the whole difference of means.

The top of the figure is the slider's picture grid: three scenes it never saw, scales −2 to +2. Below it, left: CLIP winter margin against the dial for every candidate. Right: how much the whole picture changes (RMS pixel change from the same seed's scale-0 picture).

**Make a prediction first:** of the five curves, which will rise with the dial, which will be flat, and which will fall? Where does the h-space direction sit?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

with apply_slider(lora, 0.0):  # the plain model: the adapter is on at scale 1 unless we say otherwise
    winter_acts = capture_midblock(pipe, [neutral_prompt(s) + WINTER for s in TRAIN_SCENES], list(range(50, 58)))
    summer_acts = capture_midblock(pipe, [neutral_prompt(s) + SUMMER for s in TRAIN_SCENES], list(range(50, 58)))
winter_direction = hspace_direction(winter_acts, summer_acts)
top1_state = rank_truncate(svds, 1)
random_state = random_lora_like(lora, seed=0)


def curve_of(draw) -> tuple[list[float], list[float]]:
    """(mean winter margin, RMS pixel change from the scale-0 picture) at each dial setting, for a function draw(scale) -> pictures."""
    margins, changes = [], []
    for scale in SCALES:
        pictures = draw(scale)
        margins.append(float(winter_margin(pictures).mean()))
        changes.append(float((pictures - base_pictures).square().flatten(1).mean(1).sqrt().mean()))
    return margins, changes


def draw_with_state(state: dict):
    def draw(scale: float):
        utils.load_lora_state(lora, state)
        return draw_with_slider(scale)
    return draw


def draw_with_hspace(scale: float):
    with apply_slider(lora, 0.0):  # the plain model plus the hook
        return utils.generate(pipe, HELD_PROMPTS, HELD_SEEDS, hooks=[(unet.mid_block, steer_midblock_hook(winter_direction, scale, ALL_STEPS))])


base_pictures = slider_images[0]
curves = {
    "winter slider": curve_of(lambda s: slider_images[s]),
    "h-space direction": curve_of(draw_with_hspace),
    "top singular direction only": curve_of(draw_with_state(top1_state)),
    "random adapter, same norm": curve_of(draw_with_state(random_state)),
    "swapped-prompt slider": curve_of(lambda s: swapped_images[s]),
}
utils.load_lora_state(lora, slider_state)
print(f"{'dial':>22s}" + "".join(f"{s:>8d}" for s in SCALES))
for name, (margins, changes) in curves.items():
    print(f"{name:>22s}" + "".join(f"{m:>8.1f}" for m in margins) + "   (winter margin)")
for name, (margins, changes) in curves.items():
    print(f"{name:>22s}" + "".join(f"{c:>8.3f}" for c in changes) + "   (pixel change)")
fig = utils.plot_dials(slider_images, SCALES, ["a house with a garden", "a bridge over a river", "a church in a field"], curves)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dials_signature.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                  dial      -2      -1       0       1       2
         winter slider    -8.1    -7.9    -3.2     9.7     7.7   (winter margin)
     h-space direction    -4.2    -3.8    -3.2    -3.2    -3.0   (winter margin)
top singular direction only    -7.9    -7.8    -3.2     9.9     7.9   (winter margin)
random adapter, same norm    -3.2    -3.2    -3.2    -3.3    -3.2   (winter margin)
 swapped-prompt slider     6.7     2.7    -3.2    -9.4   -10.1   (winter margin)
         winter slider   0.186   0.162   0.000   0.242   0.217   (pixel change)
     h-space direction   0.125   0.099   0.000   0.107   0.136   (pixel change)
top singular direction only   0.183   0.160   0.000   0.240   0.215   (pixel change)
random adapter, same norm   0.044   0.032   0.000   0.027   0.038   (pixel change)
 swapped-prompt slider   0.203   0.183   0.000   0.253   0.342   (pixel change)</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

Left: the CLIP winter margin of the three held-out scenes against the dial. The winter slider and its top singular direction lie on top of each other, rising from -3.2 to 9.7 at +1.
The h-space winter direction and the random adapter stay flat near -3, and the swapped slider goes the other way. Right: how much of the picture changes.
The random adapter changes it least (0.03 to 0.04) and the h-space direction changes it by 0.1 without moving the margin. The images above show what the winter slider does at each scale.

</details>

## Summary of 3️⃣

- The update's SVD shows a rank-4 slider is, in effect, rank 1: one direction per layer carries the effect.
- A random adapter of the same norm does nothing, so the effect is not just "a perturbation of this size".
- The dials figure puts all five dials on the same axes: only the slider and its top direction turn the picture to winter.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Erasing a concept
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The slider's loss, turned around

If you can train a dial towards a concept, you can train one *away* from it.
**Erased Stable Diffusion** (ESD, Gandikota et al.) uses the same machinery with one change of target: for the concept *c* (here "a photo of a dog"), the frozen model's prediction for the empty prompt ε(∅) is moved *against* the concept direction:

target = ε(∅) − η (ε(*c*) − ε(∅)).

The adapted model is trained to predict that target when it is **given** *c*. So asked for a dog, it predicts what the frozen model would predict for "anything but a dog". Training noisy latents come from the base model's own dog pictures.

This is the safety application: a model that has had a concept removed by a LoRA can be shared with the LoRA's dial at 1 and without a retraining. The honest question is what *else* it removed.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the erasure loss

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `erase_loss(unet, lora, x_t, timesteps, concept, null, eta)`, where `concept` and `null` are prompt embeddings [b, 77, 768] (the empty prompt's, repeated to the batch size).

1. Adapter off, no gradients: ε(concept) and ε(null) from one UNet call; target = ε(null) − η (ε(concept) − ε(null)).
2. Adapter at scale 1: the prediction for the **concept** prompt.
3. Return the mean squared error between them, as a float32 scalar.

<details><summary>Hint</summary>

It is `slider_loss` with two prompts instead of three, a minus sign, and the student reading the concept prompt instead of the neutral one.

</details>

<details><summary>Expected output</summary>

`All tests in `test_erase_loss` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def erase_loss(unet, lora, x_t: Tensor, timesteps: Tensor, concept: Tensor, null: Tensor, eta: float = 1.0) -> Tensor:
#     """MSE between the adapted model's prediction for the concept prompt and eps(null) - eta (eps(concept) - eps(null)) from the frozen model."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def erase_loss(unet, lora, x_t: Tensor, timesteps: Tensor, concept: Tensor, null: Tensor, eta: float = 1.0) -> Tensor:
    """MSE between the adapted model's prediction for the concept prompt and eps(null) - eta (eps(concept) - eps(null)) from the frozen model."""
    with t.no_grad(), apply_slider(lora, 0.0):
        eps = unet(x_t.repeat(2, 1, 1, 1), timesteps.repeat(2), encoder_hidden_states=t.cat([concept, null]), return_dict=False)[0].float()
        eps_concept, eps_null = eps.chunk(2)
        target = eps_null - eta * (eps_concept - eps_null)
    with apply_slider(lora, 1.0):
        student = unet(x_t, timesteps, encoder_hidden_states=concept, return_dict=False)[0].float()
    return F.mse_loss(student, target)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_erase_loss(erase_loss)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Erase "dog", then count dogs

We train a **new** adapter (`utils.reset_lora` starts it from scratch) with `erase_loss` and the same `train_slider` loop, on the base model's own pictures of dogs: eight dog prompts, two seeds each.
Then we draw twelve pictures for each of four concepts, once with the adapter off and once with it at scale 1, and let CLIP say which of four labels each picture is closest to.

- **dog**: the concept we erased;
- **cat**: another pet, a relative that CLIP can tell apart from dogs;
- **car** and **park**: unrelated.

Prompts are templates again: six wordings per concept ("a photo of a {x}", "a {x} in the snow", ...), two seeds each. A picture is *detected* as its concept if that label wins among the four, so the **detection rate** is `zero_shot_rate` on that concept's pictures.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

DOG_PROMPTS = ["a photo of a dog", "a dog sitting on a sofa", "a dog running in a park", "a puppy on grass", "a dog in the snow", "a close-up of a dog's face", "a dog on a beach", "a golden retriever"]
with apply_slider(lora, 0.0):  # the base model's own dogs: the winter adapter is switched off
    dog_latents = utils.generate(pipe, DOG_PROMPTS * 2, list(range(300, 316)), output="latent").clone()
dog_emb, null_emb = embed(["a photo of a dog"]), embed([""])
utils.reset_lora(lora, seed=0)
erase_loss_fn = lambda x_t, timesteps, i: erase_loss(unet, lora, x_t, timesteps, dog_emb.expand(len(x_t), -1, -1), null_emb.expand(len(x_t), -1, -1), eta=1.0)
erase_losses = train_slider(unet, lora, erase_loss_fn, dog_latents, ALPHAS, steps=500, lr=2e-4, seed=0)
erase_state = utils.lora_state(lora)
print(f"loss: first 20 steps {np.mean(erase_losses[:20]):.5f}, last 20 steps {np.mean(erase_losses[-20:]):.5f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** erase "dog". What happens to the detection rate of dog prompts, of cat prompts, and of car and park prompts?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

CONCEPTS = ["dog", "cat", "car", "park"]
WORDINGS = ["a photo of a {}", "a {} in the snow", "a close-up photo of a {}", "a {} at sunset", "a {} on a grass field", "a painting of a {}"]
label_features = utils.clip_text_features(clip, [f"a photo of a {c}" for c in CONCEPTS])
EVAL_SEEDS = list(range(500, 512))


def detection_rates(scale: float) -> dict[str, float]:
    """Draw each concept's twelve pictures (six wordings x two seeds) with the dial at `scale`; the fraction CLIP calls that concept."""
    rates = {}
    with apply_slider(lora, scale):
        for index, concept in enumerate(CONCEPTS):
            pictures = utils.generate(pipe, [w.format(concept) for w in WORDINGS] * 2, EVAL_SEEDS)
            rates[concept] = zero_shot_rate(utils.clip_image_features(clip, pictures), label_features, index)
            if scale == 1.0 and concept in ("dog", "cat"):
                erased_examples[concept] = pictures[:4]
            if scale == 0.0 and concept in ("dog", "cat"):
                base_examples[concept] = pictures[:4]
    return rates


erased_examples, base_examples = {}, {}
base_rates, erased_rates = detection_rates(0.0), detection_rates(1.0)
print(f"{'prompts about':>14s}{'adapter off':>14s}{'erasure on':>14s}")
for concept in CONCEPTS:
    print(f"{concept:>14s}{base_rates[concept]:>14.2f}{erased_rates[concept]:>14.2f}")
shown = [p for c in ("dog", "cat") for p in (base_examples[c][0], erased_examples[c][0], base_examples[c][1], erased_examples[c][1])]
fig = utils.show_images(
    t.stack(shown), [f"{c}, {state}" for c in ("dog", "cat") for state in ("off", "erased", "off", "erased")],
    columns=4, title="The same seeds with the erasure adapter off and on",
)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_examples.png" width="700">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"> prompts about   adapter off    erasure on
           dog          1.00          0.25
           cat          1.00          0.75
           car          1.00          1.00
          park          1.00          1.00</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Erasure trains the adapter, on dog prompts, to predict less of what the model predicts for a dog than for nothing. The table is the CLIP detection rate with the adapter off and on: dogs fall from 1.00 to 0.25.
Cats, which CLIP and the model both place near dogs, fall to 0.75; cars and parks stay at 1.00. The pictures show the same seeds with the adapter on: the dogs become a street scene or a snowy house front, and the cat prompts partly lose the cat.
The last figure is your own slider on a new concept: scale -2 gives -4.1, scale 0 gives -1.3 and scale +2 gives +2.8.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - your own slider

Write a pair of endings and train a slider. The defaults, "dry" and "wet", take about 40 seconds; change `POSITIVE`, `NEGATIVE` or `ETA` and look at the pictures at scales −2, 0 and +2. Which pairs give a clean dial, and which give a blur?
(The CLIP margin below uses your two endings as the texts, so it measures what you asked for.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

POSITIVE, NEGATIVE, ETA = ", wet, rainy, everything soaked", ", dry, a dry sunny day", 2.0  # editable
own_positive, own_negative = embed([p + POSITIVE for p in train_prompts]), embed([p + NEGATIVE for p in train_prompts])
utils.reset_lora(lora, seed=0)
own_loss_fn = lambda x_t, timesteps, i: slider_loss(unet, lora, x_t, timesteps, neutral_emb[i], own_positive[i], own_negative[i], eta=ETA)
train_slider(unet, lora, own_loss_fn, clean_latents, ALPHAS, steps=300, lr=2e-4, seed=0)
own_text = utils.clip_text_features(clip, ["a photo" + POSITIVE, "a photo" + NEGATIVE])
own_images = {scale: draw_with_slider(scale) for scale in (-2, 0, 2)}
for scale, images in own_images.items():
    print(f"scale {scale:+d}: margin {float(clip_margin(utils.clip_image_features(clip, images), own_text[0], own_text[1]).mean()):+.1f}")
fig = utils.show_images(
    t.stack([own_images[s][0] for s in (-2, 0, 2)] + [own_images[s][1] for s in (-2, 0, 2)]),
    [f"scale {s:+d}" for s in (-2, 0, 2)] * 2,
    columns=3,
    title=f"Your slider: {POSITIVE.strip(', ')} against {NEGATIVE.strip(', ')}",
)
plt.show()
utils.load_lora_state(lora, slider_state)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/own_slider.png" width="500">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">scale -2: margin -4.1
scale +0: margin -1.3
scale +2: margin +2.8</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- Erasure uses the slider's machinery with a different target: the student, seeing the concept prompt, is trained to predict what the model predicts for the empty prompt, pushed away from the concept.
- It removes the concept it was trained on (dog 1.00 to 0.25) and takes some of a close relative with it (cat to 0.75), and leaves unrelated concepts alone.
- What counts as erased depends on what you measure: a CLIP detector is not a person.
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
You've steered Stable Diffusion with a direction, trained a slider, read its SVD and erased a concept. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran: **Easy** is something you built, used on a case it was designed for; **Medium** is one setting beyond the range you ran; **Hard** is a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and a neighbouring interval earns half; a ranking earns one point for each pair of runs you order correctly. There are 14 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson.
Your runs: the winter slider moved the mean CLIP winter margin of the three held-out scenes from -3.19 at scale 0 to 9.68 at scale +1; the colour direction at scale 4 moved the held-out objects' colour by +0.05 against a real red prompt's +0.455; and the dog-erasure adapter took the detection rate of "dog" prompts from 1.00 to 0.25.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A half-way dial &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 2 you drew the three held-out scenes at slider scales −2, −1, 0, +1 and +2 and read the winter margin at each.

**This question changes.** The scale: +0.5, half the trained update.

```diff
- with apply_slider(lora, 1.0):
+ with apply_slider(lora, 0.5):
```

**What is the mean winter margin of the six held-out pictures?**

| a | b | c | d | e |
|---|---|---|---|---|
| below -5 | -5 to -1 | -1 to 1 | 1 to 5 | above 5 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. A new slider, one direction &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you kept singular direction 1 of every layer of the winter slider and measured what share of its effect remained.

**This question changes.** The slider: a new one, trained exactly like Part 2's (same scenes, 300 steps, η = 2) with the endings ", as an oil painting, visible brush strokes" against ", as a sharp photograph", and scored with CLIP texts "an oil painting with visible brush strokes" against "a sharp photograph".

```diff
- svds = lora_update_svd(lora)             # the winter slider
+ svds = lora_update_svd(lora)             # the new painting slider
  rank_truncate(svds, 1)
```

**At scale +1 on the six held-out pictures, what share of the new slider's effect (margin minus the margin at scale 0) remains with singular direction 1 only?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.25 | 0.25 to 0.50 | 0.50 to 0.75 | 0.75 to 0.90 | above 0.90 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Which edit disturbs the background? &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 1 you measured the background change of the colour direction and of a random direction on the blue test pictures; in Part 3 you saw how much of the whole picture each dial changes.

**This question changes.** The edit applied to the four blue test pictures of Part 1 (the object masks are the same): three runs, each scored by the **background change** outside the object mask, as in Part 1.

```diff
- steer_midblock_hook(colour_direction, 4.0, ALL_STEPS)
+ A: steer_midblock_hook(colour_direction, 4.0, ALL_STEPS)       # the h-space colour direction
+ B: apply_slider(lora, 1.0)                                      # the winter slider, no hook
+ C: apply_slider(lora, 1.0)                                      # the same-norm random adapter of Part 3
```

**Rank the three runs by background change, lowest to highest**, writing runs as e.g. `C < B = A`, with `=` for two within 0.05 of each other.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A relative of the erased concept &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4 you erased "dog" and counted how often CLIP still called pictures of dogs, cats, cars and parks by their names.

**This question changes.** The concept you count: wolves, a relative of dogs that you never trained on or measured. Twelve wolf pictures (the six wordings of Part 4 with "wolf", two seeds), with CLIP choosing among the five labels dog, cat, wolf, car and park.

```diff
- rates = detection_rates(1.0)            # dog, cat, car, park
+ rate = detection of "wolf" among [dog, cat, wolf, car, park], on wolf prompts, erasure adapter at scale 1
```

**What is the detection rate of "wolf"?** (With the adapter off it is 1.00.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.25 | 0.25 to 0.50 | 0.50 to 0.90 | 0.90 to 1.00 (not 1.00) | 1.00 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A late direction, at every step &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 1 you added the colour direction at the first 5 steps, the last 5 steps and all 20 steps, and compared the colour shifts.

**This question changes.** The direction: the mean of the colour direction over steps 15 to 19, the late steps, copied to every step and added at all 20 steps at scale 4.

```diff
- steer_midblock_hook(colour_direction, 4.0, ALL_STEPS)
+ late = colour_direction[15:20].mean(0, keepdim=True).expand(20, -1, -1, -1)
+ steer_midblock_hook(late, 4.0, ALL_STEPS)
```

**What is the colour shift** (mean redness change inside the object mask, averaged over the four blue test pictures)? A real red prompt gives +0.455.

| a | b | c | d | e |
|---|---|---|---|---|
| below -0.10 | -0.10 to 0.20 | 0.20 to 0.30 | 0.30 to 0.45 | above 0.45 |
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
The key is in the next cell, with your score. If you haven't answered yet, answer first.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

quiz = Quiz({
    "Q1": Interval("d", points=2),
    "Q2": Interval("e", points=3),
    "Q3": Ranking("C < A = B"),
    "Q4": Interval("c", points=3),
    "Q5": Interval("b", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a half-way dial</summary>

At scale +0.5 the mean winter margin is **1.7** (2.0 on four other seeds), against -3.2 at scale 0 and 9.7 at scale +1.

**Answer: d.**

**The mental model.** The dial is not linear: the margin rises quickly between 0 and +1. The halfway point between -3.2 and 9.7 is 3.3, and 1.7 is a little below it.

If you chose b or c, you expected half the update to do almost nothing. If you chose e, you expected most of the effect already at half.
</details>

<details>
<summary>Reveal - Q2: a new slider, one direction</summary>

For the painting slider the margin is -1.65 at scale 0, 7.47 with the full slider and 7.55 with direction 1 only: the share is **1.01**.

**Answer: e.**

**The mental model.** In Part 3 direction 1 alone carried the whole effect of the winter slider. The painting slider is trained the same way from the same scenes, so its update has the same shape and a rank-1 truncation keeps all of it.

If you chose a, b or c, you expected a second slider to need more of its directions.
</details>

<details>
<summary>Reveal - Q3: which edit disturbs the background</summary>

Background change on the blue test pictures: random adapter **0.015**, h-space direction **0.181**, winter slider **0.220**. With eps 0.05 the direction and the slider tie.

**Answer: C < A = B.**

**The mental model.** A random adapter of the same norm does almost nothing to the picture. The h-space direction and the slider both repaint the background, the slider because it turns everything to winter and the direction because it adds a large vector that the model has not seen.

If you put C above A or B, you expected a random perturbation of the weights to be loud.
</details>

<details>
<summary>Reveal - Q4: a relative of the dog</summary>

Under the dog-erasure adapter the detection rate of "wolf" on wolf prompts is **0.67**, against 1.00 with the adapter off.

**Answer: c.**

**The mental model.** The adapter erased "dog" and also cat (0.75). A wolf is a relative of the dog, so it loses part of its detection, less than the dog itself.

If you chose a or b, you expected wolves to go as the dogs did. If you chose d or e, you expected the erasure to be specific to the word "dog".
</details>

<details>
<summary>Reveal - Q5: a late direction, at every step</summary>

The late-step direction at scale 4 and all 20 steps moves the colour by **+0.08** (-0.03 on four other seeds), against +0.455 for a real red prompt.

**Answer: b.**

**The mental model.** The direction at all steps moved the colour by +0.05 and a random direction by +0.06. Averaging the late steps keeps the same weak direction, so it does about nothing.

If you chose c, d or e, you expected the late steps to carry the colour.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q1 is the cheapest: it needs only the winter slider you trained in Part 2.

```python
utils.load_lora_state(lora, slider_state)
print(float(winter_margin(draw_with_slider(0.5)).mean()))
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
# Q1: the winter slider at scale 0.5.
utils.load_lora_state(lora, slider_state)
q1_value = float(winter_margin(draw_with_slider(0.5)).mean())
print(f"Q1: winter margin at scale +0.5: {q1_value:.2f} (scale 0: {float(slider_margins[0].mean()):.2f}, scale +1: {float(slider_margins[1].mean()):.2f})")
# Q2: a new slider (oil painting against photograph), and what singular direction 1 keeps of it.
paint_positive, paint_negative = ", as an oil painting, visible brush strokes", ", as a sharp photograph"
utils.reset_lora(lora, seed=0)
paint_pos_emb, paint_neg_emb = embed([p + paint_positive for p in train_prompts]), embed([p + paint_negative for p in train_prompts])
paint_loss_fn = lambda x_t, timesteps, i: slider_loss(unet, lora, x_t, timesteps, neutral_emb[i], paint_pos_emb[i], paint_neg_emb[i], eta=2.0)
train_slider(unet, lora, paint_loss_fn, clean_latents, ALPHAS, steps=300, lr=2e-4, seed=0)
paint_state = utils.lora_state(lora)
paint_text = utils.clip_text_features(clip, ["an oil painting with visible brush strokes", "a sharp photograph"])
paint_margin = lambda images: float(clip_margin(utils.clip_image_features(clip, images), paint_text[0], paint_text[1]).mean())
paint_rank1 = rank_truncate(lora_update_svd(lora), 1)
paint_base = paint_margin(base_pictures)
utils.load_lora_state(lora, paint_state)
paint_full = paint_margin(draw_with_slider(1.0))
utils.load_lora_state(lora, paint_rank1)
paint_one = paint_margin(draw_with_slider(1.0))
q2_value = (paint_one - paint_base) / (paint_full - paint_base)
print(f"Q2: painting margin at scale 0 {paint_base:.2f}, full slider {paint_full:.2f}, direction 1 only {paint_one:.2f}: share {q2_value:.2f}")
# Q3: background change of three edits on the blue test pictures.
utils.load_lora_state(lora, slider_state)
with apply_slider(lora, 1.0):
    slider_edit = utils.generate(pipe, [coloured("blue", o) for o in TEST_OBJECTS], TEST_SEEDS)
utils.load_lora_state(lora, random_state)
with apply_slider(lora, 1.0):
    random_edit = utils.generate(pipe, [coloured("blue", o) for o in TEST_OBJECTS], TEST_SEEDS)
utils.load_lora_state(lora, slider_state)
q3_values = {"A": mean_region_change(rows["real direction, all 20 steps"])[1], "B": mean_region_change(slider_edit)[1], "C": mean_region_change(random_edit)[1]}
print("Q3: background change (A h-space colour direction, B winter slider, C same-norm random adapter):", {k: round(v, 3) for k, v in q3_values.items()})
# Q4: wolves under the dog-erasure adapter.
utils.load_lora_state(lora, erase_state)
wolf_labels = utils.clip_text_features(clip, [f"a photo of a {c}" for c in ["dog", "cat", "wolf", "car", "park"]])
wolf_prompts = [w.format("wolf") for w in WORDINGS] * 2
def wolf_rate(scale: float) -> float:
    with apply_slider(lora, scale):
        return zero_shot_rate(utils.clip_image_features(clip, utils.generate(pipe, wolf_prompts, EVAL_SEEDS)), wolf_labels, 2)
q4_base, q4_value = wolf_rate(0.0), wolf_rate(1.0)
print(f"Q4: wolf detection rate on wolf prompts: adapter off {q4_base:.2f}, erasure on {q4_value:.2f}")
# Q5: the late-step direction at every step.
late_direction = colour_direction[15:20].mean(0, keepdim=True).expand(20, -1, -1, -1)
with apply_slider(lora, 0.0):
    q5_shift, q5_background = mean_region_change(edit_colour(late_direction, 4.0, ALL_STEPS))
q5_value = q5_shift
print(f"Q5: colour shift of the late direction at every step: {q5_shift:+.3f} (background change {q5_background:.3f}); a real red prompt {mean_region_change(red_test)[0]:+.3f}")
# Seed check: the same measurements on other seeds, to see how far each value moves.
alt_seeds = [34, 35, 36, 37]
with apply_slider(lora, 0.0):
    alt_blue = utils.generate(pipe, [coloured("blue", o) for o in TEST_OBJECTS], alt_seeds)
    alt_red = utils.generate(pipe, [coloured("red", o) for o in TEST_OBJECTS], alt_seeds)
alt_masks = [colour_mask(b, r) for b, r in zip(alt_blue, alt_red)]
alt_change = lambda edited: tuple(float(np.mean(v)) for v in zip(*[region_change(b, e, m) for b, e, m in zip(alt_blue, edited, alt_masks)]))
alt_draw = lambda hooks=(): utils.generate(pipe, [coloured("blue", o) for o in TEST_OBJECTS], alt_seeds, hooks=hooks)
with apply_slider(lora, 0.0):
    alt_a = alt_change(alt_draw([(unet.mid_block, steer_midblock_hook(colour_direction, 4.0, ALL_STEPS))]))[1]
    alt_q5 = alt_change(alt_draw([(unet.mid_block, steer_midblock_hook(late_direction, 4.0, ALL_STEPS))]))[0]
utils.load_lora_state(lora, slider_state)
alt_b = alt_change(alt_draw())[1]
utils.load_lora_state(lora, random_state)
alt_c = alt_change(alt_draw())[1]
utils.load_lora_state(lora, slider_state)
with apply_slider(lora, 0.5):
    alt_q1 = float(winter_margin(utils.generate(pipe, HELD_PROMPTS, [6, 7, 8, 9, 10, 11])).mean())
print(f"seed check (other seeds): Q1 {alt_q1:.2f}; Q3 A {alt_a:.3f}, B {alt_b:.3f}, C {alt_c:.3f}; Q5 {alt_q5:+.3f}")
print(f"key runs took {time.perf_counter() - started:.0f} s")
if t.cuda.is_available():
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
utils.plot_quiz_runs(
    q1={"scales": SCALES, "margins": [float(slider_margins[s].mean()) for s in SCALES], "half": q1_value},
    q2={"winter slider (Part 3)": float((variant_margins["singular direction 1 only"] - baseline_margin) / full_effect), "painting slider": q2_value},
    q3={"A h-space direction": q3_values["A"], "B winter slider": q3_values["B"], "C random adapter": q3_values["C"]},
    q4={"dog": (base_rates["dog"], erased_rates["dog"]), "wolf": (q4_base, q4_value)},
    q5={
        "real red prompt": mean_region_change(red_test)[0],
        "colour direction, all steps": mean_region_change(rows["real direction, all 20 steps"])[0],
        "random direction": mean_region_change(rows["random direction, all 20 steps"])[0],
        "late-step direction": q5_value,
    },
)
plt.show()
# The written key must match what these runs produced.
EDGES = {"Q1": [-5.0, -1.0, 1.0, 5.0], "Q2": [0.25, 0.5, 0.75, 0.9], "Q4": [0.25, 0.5, 0.9, 1.0], "Q5": [-0.1, 0.2, 0.3, 0.45]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert Ranking.from_values(q3_values, eps=0.05).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3_values, eps=0.05).key_text}"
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: winter margin at scale +0.5: 1.73 (scale 0: -3.19, scale +1: 9.68)
Q2: painting margin at scale 0 -1.65, full slider 7.47, direction 1 only 7.55: share 1.01
Q3: background change (A h-space colour direction, B winter slider, C same-norm random adapter): {'A': 0.181, 'B': 0.22, 'C': 0.015}
Q4: wolf detection rate on wolf prompts: adapter off 1.00, erasure on 0.67
Q5: colour shift of the late direction at every step: +0.079 (background change 0.199); a real red prompt +0.455
seed check (other seeds): Q1 2.01; Q3 A 0.170, B 0.202, C 0.013; Q5 -0.032
key runs took 91 s
Peak GPU memory of this whole run: 7.1 GiB
The key matches the runs: {'Q1': 'd', 'Q2': 'e', 'Q3': 'C &lt; A = B', 'Q4': 'c', 'Q5': 'b'}</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

One panel per question. **Q1:** the winter slider's margin against scale, with the scale +0.5 result as a star. **Q2:** the share kept by direction 1 for the winter slider and the painting slider. **Q3:** background change for the three edits.
**Q4:** detection of dog and wolf with the erasure adapter off and on. **Q5:** colour shift for a real red prompt and the three directions.

</details>

## What this quiz tested

- **The slider is not linear** (Q1): half the update gives a little under half the effect.
- **One direction carries a slider** (Q2): a new slider is also nearly rank 1.
- **A random adapter is quiet, a direction is not** (Q3): the controls differ from the edits by an order of magnitude.
- **Erasure spreads to relatives** (Q4): wolves are partly erased.
- **A weak direction stays weak** (Q5): averaging the late steps doesn't make the colour appear.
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

- You can steer Stable Diffusion with a trained LoRA slider: it works on unseen scenes, flips when the prompts are swapped, and a random adapter of the same size does nothing.
- The SVD of the update shows where the effect lives: one direction per layer.
- A difference-of-means direction in the bottleneck did not steer colour or winter in this model, and the controls were what showed it.
- Erasing a concept with the same machinery takes related concepts with it.

## What this lesson doesn't show

- **CLIP scores are a proxy.** A margin can rise because a picture got greyer and colder, not because it became a convincing winter, and a detection rate counts what CLIP calls a dog, not what a person would. We looked at pictures next to every number, but we didn't run a human rating.
- **One model.** Everything here is Stable Diffusion 1.5 with a DDIM sampler, 20 steps and guidance 7.5. An h-space direction that fails here may work in an unconditional model, which is where the method was proposed, and sliders and erasure on newer models behave differently.
- **A few concepts, a few seeds.** Winter and painting are two sliders; dog is one erasure, and each number averages six to twelve pictures. We chose training scenes and wordings by hand and tuned nothing but the learning rate.
- **We didn't test the erasure's limits.** Rewording the prompt ("a canine", "a man's best friend"), a stronger η, or searching for pictures of dogs the adapter still draws are the standard attacks on erasure. This lesson measures collateral damage, not robustness.

## Further research

- **Why is the h-space direction weak here?** In 13.2 a held mid-block patch also recovered almost nothing. Try the same difference of means at the output of a different block, or in the cross-attention keys and values, and compare it with the slider at the same norm.
- **A non-linear dial.** Sliders are linear in a LoRA's scale, and the winter margin saturated near +1. Butt, Skierś, van de Weijer and Deja (below) ask whether a straight line between two concept endpoints can miss the states in between, and steer along a curve instead.
- **Compose two sliders.** Train the painting slider and add it to the winter slider at scales (1, 1). Is the sum of the two effects the effect of the sum?
- **Erasure and the SVD.** Take the SVD of the dog-erasure update. Does direction 1 carry the erasure as it carried the slider, and what does it erase when you keep only direction 1?

## Reading

- Kwon, Jeong and Uh, *Diffusion Models Already Have a Semantic Latent Space* (2022): h-space and its directions.
- Gandikota, Materzynska, Zhou, Torralba and Bau, *Concept Sliders: LoRA Adaptors for Precise Control in Diffusion Models* (2023): the slider loss of Part 2.
- Gandikota, Materzynska, Fiotto-Kaufman and Bau, *Erasing Concepts from Diffusion Models* (2023): the erasure loss of Part 4.
- Butt, Skierś, van de Weijer and Deja, *Beyond the Linear Representation Hypothesis: Non-Linear Activation Steering in Text-to-Image Models* (arXiv 2610.06945, 2026): steering along a curve through intermediate concept states in FLUX, where a straight dial misses them.
'''
