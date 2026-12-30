# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "The Image World", "icon": "1-circle-fill", "subtitle": "(10%)"},
    {"title": "Latent Prediction", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "Falsify Easy Explanations", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "Real Images", "icon": "4-circle-fill", "subtitle": "(25%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(15%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [14.1] I-JEPA from Scratch
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-14-1.png" width="350">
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
Hide a block of a picture. Show the rest to a network and ask it for something odd: not the missing pixels, but the *representation* a second network would assign to the hidden block if it could see the whole picture. This is **I-JEPA**
(Assran et al., 2023), the image member of the Joint-Embedding Predictive Architecture family, and it is the first model in this chapter. Its appeal is that predicting in representation space lets the model ignore what is unpredictable (the exact noise in a background) and keep what isn't.
The danger is just as simple. A network that is asked to match a target it also controls can make the loss small by making the target boring.

We begin with a world small enough to check by hand. Every scene is a 32 x 32 picture with a coloured key patch at the top and one object (a red square, a blue circle or a green diamond) in one of four places.
The key has the object's colour, so it is the *only* thing in the visible part of the picture that names the hidden object. We train an I-JEPA on eight of the twelve object-and-place combinations and test on the four it never saw.
We then compare it with an identical system whose target encoder is not slowly averaged and not shielded from the gradient.
**Make a prediction first:** for each condition below, will the accuracy at naming the hidden object's class be high, near chance (1 in 3), or near zero? Will the latent loss be low or high?

| condition | accuracy at naming the hidden object | latent loss |
| --- | --- | --- |
| correct context, trained I-JEPA, new combinations | ? | ? |
| the visible key replaced by another object's key | ? | ? |
| trained like the first row, but with no EMA and no stop-gradient | ? | ? |
| the same network, untrained | ? | ? |

Then the real question:
**does predicting in latent space teach an encoder anything about real images?** We train a tiny vision transformer with I-JEPA on the 50,000 CIFAR-10 training pictures, with no labels, for 20 epochs (about a minute and a half on a laptop GPU), then fit a linear classifier on its frozen features.
It names the class of 52.6% of the 10,000 test pictures. The same network with random weights gets 36.6%, and a linear classifier on the raw pixels gets 38.2%.
The same run with no EMA and no stop-gradient reaches a loss of almost zero and a classifier no better than the untrained network: 36.6%. Its features have collapsed: their spread across pictures is 0.001, where the real run's is 0.48.

In this section you will:

- build I-JEPA's pieces: block masks, a context encoder, an EMA target encoder and a latent predictor;
- show on a world you control that the predictor uses its context, by swapping and erasing the key, and that switching off EMA and stop-gradient gives a lower loss and a worse model;
- train I-JEPA on CIFAR-10 with the paper's multi-block masks, and probe what it learned against a random encoder and raw pixels;
- watch representations collapse, and see the signature result of the section: a lower loss from the control, and a worse classifier, drawn against the real run on the same axes.

The toy world is a toy. It exists so that the mechanics can be checked exactly: we know where every object pixel is, so we can prove the predictor isn't peeking.
Part 4 then moves to real pictures, where there is no such proof and the controls have to do the work. This is a small I-JEPA (about 1.6 million trained parameters in the CIFAR model), not Meta's released one.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [0.2] CNNs & ResNets and [1.1] Transformers from Scratch.

You can do this section without any of the following, but they help. [12.1] CLIP and SigLIP from Scratch shows another way to learn image representations, with a contrastive loss that needs no EMA.
[0.7] Foundations Toolkit, Part 2 covers effective rank and Part 4 covers linear probes, and we link to both where we use them.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ The Image World

You'll build the scene world and the patch arithmetic that everything else stands on: scenes whose hidden pixels have an exact meaning, patches in a fixed order, block masks, and a gather that keeps images and positions aligned.

> ##### Learning Objectives
>
> - Build scenes in which a hidden target block holds every object pixel and a visible key patch is the only cue to its class
> - Turn images into patches and masks into patch selections, and check that the patch order is the one you think it is
> - Sample random block masks and masks located at the object, and understand why a context must never contain the pixels it is asked to predict

### 2️⃣ Latent Prediction

You'll write the three networks of I-JEPA (a context encoder, a predictor and a target encoder that is an exponential moving average of the first), the loss between their outputs and the EMA update, and assemble them so that no gradient reaches the target.

> ##### Learning Objectives
>
> - Implement a patch encoder that keeps each visible patch's position, and a predictor that places context latents back into a grid of mask tokens
> - Implement the normalised latent loss and the exponential moving average update, and test them against hand-worked numbers
> - Assemble I-JEPA, and enforce the gradient boundary that keeps the target encoder out of the optimiser
> - Understand why the target is a slowly moving average, and what the target would do if you let it chase the loss

### 3️⃣ Falsify Easy Explanations

You'll train the toy I-JEPA and ask four questions it must pass: is it collapsed, does it predict better than chance on combinations it never saw, does the prediction change when only the key changes, and does the same system without EMA and stop-gradient do as well?

> ##### Learning Objectives
>
> - Measure collapse with a feature spread, an effective rank and a mean cosine, and learn when each of them can mislead
> - Write the training epoch for latent prediction, and train a matched control that differs in exactly one thing
> - Intervene on the one visible cue (swap and erase the key) and measure what the prediction does, with an untrained model and a zero context as controls
> - Read a lower loss as a possible symptom of failure

### 4️⃣ Real Images

You'll move to CIFAR-10: sample the paper's multi-block masks, train a tiny vision transformer with I-JEPA, and decide what it learned by fitting a linear probe, against a random encoder with the same architecture and a probe on raw pixels.

> ##### Learning Objectives
>
> - Implement the multi-block masking of I-JEPA (four target blocks, one large context block with the targets removed)
> - Implement a ridge-regression linear probe, and use it with controls that decide whether a probe accuracy means anything
> - Train I-JEPA with and without EMA and stop-gradient and read the loss, the probe accuracy and the feature spread together
> - Predict how a change to the target blocks changes what is learned

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. Each changes one thing in a run you made, and you predict the result before you see it.

> ##### Learning Objectives
>
> - Predict the result of a change to a training run from the results you have already measured
> - Name the result your prediction rests on
> - Find the place where your picture of EMA, masking or predictor depth breaks

### ☆ Bonus

What this lesson doesn't show, the anomaly hunts, the differences between this I-JEPA and the released one, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The tests run on a CPU in seconds. The toy trains in seconds on a CPU too.
Part 4 and the quiz train a vision transformer 13 times, which needs a CUDA GPU: a full run, quiz included, took 20 minutes 38 seconds on an NVIDIA RTX 5090 Laptop GPU, with a peak of 4.1 GiB of GPU memory, so a GPU with 8 GB is enough.
On a CPU, Part 4 and the quiz are much too slow: use fewer epochs (the Try it cell shows how) and expect a weaker result.
The first run downloads CIFAR-10 (about 170 MB, pinned revision).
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

import copy
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display
from jaxtyping import Bool, Float, Int
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter14_jepa_world_models"
section = "part1_ijepa_from_scratch"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part1_ijepa_from_scratch.tests as tests
import part1_ijepa_from_scratch.utils as utils
from part1_ijepa_from_scratch.utils import Scenes

pd.set_option("display.width", 200)

MAIN = __name__ == "__main__"

IMAGE_SIZE = 32
PATCH_SIZE = 4
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE  # 8 x 8 patches
N_PATCHES = GRID_SIZE**2
OBJECT_NAMES = ("red square", "blue circle", "green diamond")
POSITION_NAMES = ("top left", "top right", "bottom left", "bottom right")
OBJECT_COLOURS = ((0.95, 0.10, 0.10), (0.10, 0.35, 0.98), (0.10, 0.90, 0.32))
KEY_ROWS = slice(0, PATCH_SIZE)  # the key is the patch in row 0, column 3
KEY_COLS = slice(3 * PATCH_SIZE, 4 * PATCH_SIZE)
ALL_TEMPLATES = tuple((obj, pos) for obj in range(3) for pos in range(4))  # 12 object-and-place combinations
HELD_OUT_TEMPLATES = ((0, 0), (0, 1), (1, 2), (2, 3))  # four we never train on
TRAIN_TEMPLATES = tuple(template for template in ALL_TEMPLATES if template not in HELD_OUT_TEMPLATES)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ The Image World
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A world where we know what is hidden

I-JEPA works on a picture cut into a grid of **patches**. Ours are 32 x 32 pixels, cut into an 8 x 8 grid of 4 x 4 patches, so each picture is 64 patches and each patch is a vector of 3 x 4 x 4 = 48 numbers.
A **mask** says which patches the online network may see (the **context**) and which patches it must predict (the **target**).

To check a masking scheme exactly, we need a world where we know what every hidden pixel is. So we build one.
A scene has a near-black noisy background, one object (a red square, a blue circle or a green diamond) in one of four places (top left, top right, bottom left, bottom right), and a **key**: one patch at the top (row 0, column 3) filled with the object's colour.
The key is the *only* trace of the object's class in the visible part of the picture. The object itself always sits inside one of four 2 x 2 blocks of patches, and during training we hide exactly that block.

So a predictor that does well has to read the key. It can't see the object, and nothing else in the picture says which object it is. If we swap the key for another object's key and the prediction changes with it, we have shown that the model uses its context (Part 3 does exactly this).

Each of the twelve combinations of object and place is a **template**. We'll train on eight templates and test on four that the model never saw, with new background noise, so that a model that memorised pictures can't pass.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build the scenes

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `draw_scene`, which returns one `(3, 32, 32)` picture, and `build_scene_dataset`, which stacks pictures into a `Scenes` object. The test has a leak check, and it is the point of the exercise:
**no pixel with the object's colour may sit outside the object's own 2 x 2 target block and the key patch**. If one does, hiding the target block doesn't hide the object, and a good prediction would prove nothing.

`draw_scene(object_id, position_id, seed)`:

- the background is `0.04` plus uniform noise of size `0.015` (use a `torch.Generator` seeded with `seed`, so a scene is reproducible);
- the object is centred on `(8, 8)`, `(23, 8)`, `(8, 23)` or `(23, 23)` for positions 0 to 3, given as `(x, y)` = `(column, row)`.
  The square is the pixels with `|x - cx| <= 3` and `|y - cy| <= 3`, the circle those with `(x - cx)² + (y - cy)² <= 9`, and the diamond those with `|x - cx| + |y - cy| <= 3`;
- the object and the key (patch rows 0 to 3, columns 12 to 15) are painted in `OBJECT_COLOURS[object_id]`.

`build_scene_dataset(templates, examples_per_template, seed)` returns `Scenes(images, objects, positions)`: for each template in order, `examples_per_template` scenes, each drawn with a different seed (use `seed + 1000 * template_index + example_index`).
Two calls with the same arguments must return the same scenes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def draw_scene(object_id: int, position_id: int, seed: int) -> Float[Tensor, "channel height width"]:
    """One 3 x 32 x 32 scene: noisy background, one object in its place, and the object's colour in the key patch."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    noise = t.rand((3, IMAGE_SIZE, IMAGE_SIZE), generator=generator)
    image = 0.04 + 0.015 * noise
    cx, cy = ((8, 8), (23, 8), (8, 23), (23, 23))[position_id]
    yy, xx = t.meshgrid(t.arange(IMAGE_SIZE), t.arange(IMAGE_SIZE), indexing="ij")
    if object_id == 0:
        region = ((xx - cx).abs() <= 3) & ((yy - cy).abs() <= 3)
    elif object_id == 1:
        region = (xx - cx).square() + (yy - cy).square() <= 9
    else:
        region = (xx - cx).abs() + (yy - cy).abs() <= 3
    colour = t.tensor(OBJECT_COLOURS[object_id])
    image[:, region] = colour[:, None]
    image[:, KEY_ROWS, KEY_COLS] = colour[:, None, None]
    return image.clamp(0, 1)
    # END SOLUTION


def build_scene_dataset(templates: tuple[tuple[int, int], ...], examples_per_template: int = 24, seed: int = 0) -> Scenes:
    """Scenes for every (object, position) template in order, `examples_per_template` of each."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    images, objects, positions = [], [], []
    for index, (object_id, position_id) in enumerate(templates):
        for example in range(examples_per_template):
            images.append(draw_scene(object_id, position_id, seed + 1000 * index + example))
            objects.append(object_id)
            positions.append(position_id)
    return Scenes(t.stack(images), t.tensor(objects), t.tensor(positions))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_build_scene_dataset(build_scene_dataset)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Start from the background, then paint the object with `image[:, region] = colour[:, None]` where `region` is a boolean `(32, 32)` mask built from `torch.meshgrid` coordinates. The key is the slice `image[:, KEY_ROWS, KEY_COLS]`.
</details>

<details>
<summary>Help - the leak check fails for the circle or the diamond.</summary>

The object has radius 3 around its centre, and the target block is 8 pixels wide, covering pixels 4 to 11 (for the top-left place). A centre of `(8, 8)` puts the object on pixels 5 to 11. If you moved the centres, an object that pokes out of the block makes the test fail.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train_scenes = build_scene_dataset(TRAIN_TEMPLATES, 24, seed=0)
held_out_scenes = build_scene_dataset(HELD_OUT_TEMPLATES, 24, seed=50_000)  # new templates AND new noise
seen_scenes = build_scene_dataset(TRAIN_TEMPLATES, 24, seed=50_000)  # old templates, new noise
print(f"{len(train_scenes.images)} training scenes from {len(TRAIN_TEMPLATES)} templates; {len(held_out_scenes.images)} test scenes from the {len(HELD_OUT_TEMPLATES)} held-out templates")
utils.show_scenes(build_scene_dataset(ALL_TEMPLATES, 1, seed=7), HELD_OUT_TEMPLATES)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ijepa_scenes.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">192 training scenes from 8 templates; 96 test scenes from the 4 held-out templates</pre>
</details>

Each column is one template: the key patch is outlined in white at the top, and the 2 x 2 block that holds the object is outlined in yellow. The four templates marked "held out" are never trained on.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - patchify

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Write `patchify`, which cuts a batch of images `(batch, 3, 32, 32)` into patches `(batch, 64, 48)`. Patch number $j$ is the block at patch row $j$ // 8 and patch column $j$ % 8 (row-major order), flattened in the order `(channel, row, column)`.

The order matters more than it looks. A mask is a list of booleans over those 64 positions, and every later exercise relies on patch 3 being the key and patch 9 being the one below and to the right of patch 0.
The test builds a picture whose pixel values encode their coordinates, so a transposed order fails.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def patchify(images: Float[Tensor, "batch channel height width"], patch_size: int = PATCH_SIZE) -> Float[Tensor, "batch patch dim"]:
    """Cut images into non-overlapping patch_size x patch_size patches, row-major, each flattened to channel * patch_size**2 numbers."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    batch, channels, height, width = images.shape
    grid_h, grid_w = height // patch_size, width // patch_size
    blocks = images.reshape(batch, channels, grid_h, patch_size, grid_w, patch_size)
    return blocks.permute(0, 2, 4, 1, 3, 5).reshape(batch, grid_h * grid_w, channels * patch_size * patch_size)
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

`reshape` the image into `(batch, channel, grid_h, patch_size, grid_w, patch_size)`, so that the two grid axes come apart from the two within-patch axes. Then `permute` so that the grid axes come first, then the channel and within-patch axes, and `reshape` once more.
</details>

<details>
<summary>Help - my patches are the right shape but the test fails.</summary>

A reshape straight from `(B, 3, 32, 32)` to `(B, 64, 48)` is the right shape and the wrong content: it cuts the picture into strips of rows, not blocks. The first patch should be the 4 x 4 corner of the picture, not the first 48 numbers of its first channel.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - random block masks and object masks

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

I-JEPA predicts **blocks**: contiguous squares or rectangles of patches, not random patches. Neighbouring patches in a picture are so alike that if single random patches were hidden, the predictor could copy a neighbour and learn nothing about objects.
A block is big enough that its neighbours don't give it away.

Write two mask functions. Both return a boolean tensor `(batch, 64)` which is `True` where a patch is **hidden** (is a target).

- `sample_block_masks(batch_size, block_size, generator)` hides one random `block_size` x `block_size` square in each image, with its own random position (a top-left corner between 0 and `8 - block_size`, so the square always fits in the grid).
- `object_target_masks(position_labels)` hides the 2 x 2 block that holds the object, for each image's position label: the top-left corners, for positions 0 to 3, are patch `(row, column)` = `(1, 1)`, `(1, 5)`, `(5, 1)` and `(5, 5)`. The key patch is never hidden.

We train with `object_target_masks` in Parts 2 and 3, so that the hidden block always holds the object. `sample_block_masks` is the warm-up for Part 4's multi-block masks.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def sample_block_masks(batch_size: int, block_size: int = 2, generator: t.Generator | None = None) -> Bool[Tensor, "batch patch"]:
    """For each image, hide one square block of patches at a random position. True = hidden."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    corners = t.randint(0, GRID_SIZE - block_size + 1, (batch_size, 2), generator=generator)
    masks = t.zeros(batch_size, GRID_SIZE, GRID_SIZE, dtype=t.bool)
    for i, (top, left) in enumerate(corners.tolist()):
        masks[i, top : top + block_size, left : left + block_size] = True
    return masks.flatten(1)
    # END SOLUTION


def object_target_masks(position_labels: Int[Tensor, " batch"]) -> Bool[Tensor, "batch patch"]:
    """For each image, hide the 2 x 2 block of patches that holds its object. True = hidden."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    corners = ((1, 1), (1, 5), (5, 1), (5, 5))
    masks = t.zeros(len(position_labels), GRID_SIZE, GRID_SIZE, dtype=t.bool)
    for i, position in enumerate(position_labels.tolist()):
        top, left = corners[position]
        masks[i, top : top + 2, left : left + 2] = True
    return masks.flatten(1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_sample_block_masks(sample_block_masks)
    tests.test_object_target_masks(object_target_masks)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Draw the corners with `t.randint(0, GRID_SIZE - block_size + 1, (batch_size, 2), generator=generator)`: the `+ 1` is because `randint`'s upper end is exclusive, and it keeps the block inside the grid.
Fill an `(8, 8)` mask by slicing, then `flatten(1)` to get 64 positions in the same row-major order as `patchify`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - gather the patches you want

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

The online encoder only sees the visible patches, so we need to pull them out of the full set of 64, and later pull the target patches out of the target encoder's output.
Write `gather_masked_tokens(tokens, mask)`: given `tokens` of shape `(batch, 64, width)` and a boolean `mask` `(batch, 64)`, return a tensor `(batch, k, width)` that holds, for each image, the tokens at the `True` positions, **in position order**.

Every image must select the same number `k` of tokens, because the output is one tensor. If the counts differ, raise an error rather than returning something that looks right: mixing up which tokens belong to which image is the quietest bug in this whole section.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def gather_masked_tokens(tokens: Float[Tensor, "batch patch width"], mask: Bool[Tensor, "batch patch"]) -> Float[Tensor, "batch selected width"]:
    """The tokens at the True positions of `mask`, per image, in position order. Every row must select the same number."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    counts = mask.sum(dim=1)
    if not (counts == counts[0]).all():
        raise ValueError(f"every image must select the same number of tokens, got {counts.tolist()}")
    return tokens[mask].view(tokens.shape[0], int(counts[0]), tokens.shape[-1])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_gather_masked_tokens(gather_masked_tokens)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Boolean indexing `tokens[mask]` returns one flat list of the selected tokens, image after image, each in position order. If every image selects `k` of them, a `view` gives them back their batch axis.
</details>

## Summary of 1️⃣

We have a world where the hidden block holds every object pixel, a key that is the only visible cue, patches in a fixed row-major order, and two kinds of mask.
The leak check is the part to remember: a self-supervised result is only worth as much as the proof that the context doesn't contain what it predicts.
Part 2 builds the networks.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Latent Prediction
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From masked patches to a predicted representation

Why predict a representation and not the pixels? Pixel reconstruction (a masked autoencoder) rewards every detail, including the background noise, which nobody can predict.
I-JEPA asks a gentler question: can the visible context predict what a *target encoder* would say about the hidden block? The noise isn't predictable, but the encoder is free to leave it out of its answer.
In our scenes the visible key determines the hidden object's class, so a useful predictor has something real to find, and doesn't need to guess the noise.

There are three networks, and one rule about who may learn from whom:

```text
full picture ──► TARGET encoder (slow copy, no gradient) ──► all 64 patch latents ──► keep the target block  ───────┐
                                                                                                                  ├─► loss: 1 - cos(predicted, target)
visible patches ──► ONLINE encoder ──► context latents ──► PREDICTOR (+ mask tokens at the hidden positions) ──► predicted ┘
```

- The **online encoder** is a small transformer. It sees only the visible patches (a gather at the `True` positions of the context mask) and returns one latent per visible patch.
- The **predictor** is another small transformer.
  It puts the context latents back at their own positions in a grid of 64 slots, fills every other slot with one learned **mask token**, adds a position embedding to each slot so it knows where everything is, and mixes. We read off the slots of the target block.
- The **target encoder** has the same shape as the online one. It sees the *whole* picture, and only the target block's latents are kept. It never receives a gradient. Its weights are an **exponential moving average** (EMA) of the online encoder's weights, which is the second half of this part.

The loss compares the predictor's output with the target's latents, after scaling both to unit length, so only direction counts:

$$\mathcal{L} = \frac{1}{|M|} \sum_{j \in M} \left\| \frac{\hat z_j}{\|\hat z_j\|} - \frac{z_j}{\|z_j\|} \right\|^2 = \frac{1}{|M|} \sum_{j \in M} \left(2 - 2\cos(\hat z_j, z_j)\right),$$

where $M$ is the set of target patches, $\hat z$ is a prediction and $z$ a target. It is 0 when every prediction points the same way as its target, 2 when they are at right angles, and 4 when they point opposite ways.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the encoder and the predictor

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Write the two modules. Use these attribute names, because the tests reach inside:

`PatchTransformerEncoder(d_model, depth, n_heads)`:

- `patch_projection`: a `Linear` from the 48 numbers of a patch to `d_model`;
- `position`: a learned parameter `(1, 64, d_model)`, initialised with small random numbers (`0.02 * randn`), added to **every** patch's projection (all 64, before anything is gathered);
- `transformer`: `depth` pre-norm transformer layers (use `make_transformer(d_model, depth, n_heads)` below), applied to the tokens that are kept;
- `norm`: a `LayerNorm` applied to the output.

`forward(patches, visible_mask=None)` returns `(batch, k, d_model)`: with a `visible_mask` (`True` = visible), only the visible tokens go through the transformer (use your `gather_masked_tokens`); with no mask it returns all 64.

`LatentPredictor(d_model, depth, n_heads)`:

- `mask_token`: a learned `(1, 1, d_model)` parameter, initialised at zero;
- `position`: a learned `(1, 64, d_model)` parameter like the encoder's;
- `transformer` and `norm` as above.

`forward(context, context_mask, target_mask)` takes the context latents `(batch, k, d_model)` and the two boolean masks, builds the grid of 64 slots (context latents at their positions, `mask_token` everywhere else), adds `position`, runs `transformer` and `norm`, and returns the slots at the target positions `(batch, |M|, d_model)`.

Notice that the predictor's grid has a slot for *every* patch, including ones that are neither context nor target. Part 4 needs that: with the paper's multi-block masks there are patches that are in neither set.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_transformer(d_model: int, depth: int, n_heads: int) -> nn.TransformerEncoder:
    """`depth` pre-norm transformer layers (GELU MLP of width 4 * d_model, no dropout) over a batch of token sequences."""
    layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class PatchTransformerEncoder(nn.Module):
    """Embed patches, add positions, keep only the visible tokens, mix them with a transformer."""

    def __init__(self, d_model: int = 48, depth: int = 2, n_heads: int = 4) -> None:
        super().__init__()
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        self.patch_projection = nn.Linear(3 * PATCH_SIZE**2, d_model)
        self.position = nn.Parameter(t.randn(1, N_PATCHES, d_model) * 0.02)
        self.transformer = make_transformer(d_model, depth, n_heads)
        self.norm = nn.LayerNorm(d_model)
        # END SOLUTION

    def forward(self, patches: Float[Tensor, "batch patch dim"], visible_mask: Bool[Tensor, "batch patch"] | None = None) -> Float[Tensor, "batch kept width"]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        tokens = self.patch_projection(patches) + self.position
        if visible_mask is not None:
            tokens = gather_masked_tokens(tokens, visible_mask)
        return self.norm(self.transformer(tokens))
        # END SOLUTION


class LatentPredictor(nn.Module):
    """Put the context latents back at their positions among mask tokens, mix, and read off the target slots."""

    def __init__(self, d_model: int = 48, depth: int = 1, n_heads: int = 4) -> None:
        super().__init__()
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        self.mask_token = nn.Parameter(t.zeros(1, 1, d_model))
        self.position = nn.Parameter(t.randn(1, N_PATCHES, d_model) * 0.02)
        self.transformer = make_transformer(d_model, depth, n_heads)
        self.norm = nn.LayerNorm(d_model)
        # END SOLUTION

    def forward(
        self, context: Float[Tensor, "batch kept width"], context_mask: Bool[Tensor, "batch patch"], target_mask: Bool[Tensor, "batch patch"]
    ) -> Float[Tensor, "batch target width"]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        batch, n_patches = context_mask.shape
        slots = self.mask_token.to(context.dtype).expand(batch, n_patches, -1).clone()
        slots[context_mask] = context.reshape(-1, context.shape[-1])
        slots = self.norm(self.transformer(slots + self.position))
        return gather_masked_tokens(slots, target_mask)
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_patch_transformer_encoder(PatchTransformerEncoder)
    tests.test_latent_predictor(LatentPredictor)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

In the encoder, add the position embedding to all 64 projected patches **first**, and gather the visible ones **second**. A patch must carry the position it has in the full picture.
If you gather first and add `position[:, :k]` after, the 40th visible patch gets the position of patch 40, wherever it really was.

In the predictor, `slots[context_mask] = context.reshape(-1, d_model)` writes the context latents into their slots: boolean assignment fills the `True` positions in row-major order, which is the order the encoder returned them in.
</details>

<details>
<summary>Help - the predictor test fails but the shapes are right.</summary>

Concatenating the context latents and some mask tokens would give the right shape and lose the positions: the predictor wouldn't know which slot is which.
The test replaces your transformer with a function that shifts every slot by one position, so the only way to pass is to have each latent in its own slot.
</details>

### Intuition - why the target is a moving average

> **What EMA does, and the trap.** A target encoder has to be something to aim at. If it were fixed at its random starting weights, the online network would learn to predict a random function.
> If it were *the same* network as the online encoder, then the cheapest way to lower the loss is to change the target: make every patch's latent identical, and any prediction is perfect. The compromise is a target that follows the online encoder slowly.
> Each step, every target weight moves a fraction $1 - \tau$ of the way towards the online weight: $\xi \leftarrow \tau \xi + (1-\tau)\theta$.
> With $\tau = 0.996$ that is 0.4% per step, so the target is, roughly, the online network averaged over the last few hundred steps.
> The trap is that an EMA target is not, by itself, a proof that nothing has collapsed: Part 3 measures that.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the loss and the EMA update

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Write two functions.

`normalized_prediction_loss(predicted, target)` takes two tensors of latents with the same shape (the last axis is the latent), scales every vector to unit length, and returns the mean over all vectors of the **squared distance**: the formula above.
The loss is a plain function of its two arguments, and gradients may flow into both: **don't detach anything inside it**.
Who gets a gradient is decided by the model that produces the two tensors (next exercise), not by the loss, and you will need that to build the control of Part 3.

`update_target_encoder(online, target, ema_decay)` moves every parameter of `target` in place towards the matching parameter of `online`: `target = decay * target + (1 - decay) * online`.
It must not touch `online`, must not build a graph, and should raise a `ValueError` if the decay isn't in $[0, 1]$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def normalized_prediction_loss(predicted: Float[Tensor, "... width"], target: Float[Tensor, "... width"]) -> Float[Tensor, ""]:
    """Mean squared distance between unit-length predicted and target latents. Gradients flow into both arguments."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    predicted_unit = F.normalize(predicted, dim=-1)
    target_unit = F.normalize(target, dim=-1)
    return (predicted_unit - target_unit).square().sum(dim=-1).mean()
    # END SOLUTION


@t.no_grad()
def update_target_encoder(online: nn.Module, target: nn.Module, ema_decay: float) -> None:
    """target <- decay * target + (1 - decay) * online, parameter by parameter, in place."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not 0.0 <= ema_decay <= 1.0:
        raise ValueError(f"ema_decay must lie in [0, 1], got {ema_decay}")
    for online_parameter, target_parameter in zip(online.parameters(), target.parameters()):
        target_parameter.lerp_(online_parameter, 1.0 - ema_decay)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_normalized_prediction_loss(normalized_prediction_loss)
    tests.test_update_target_encoder(update_target_encoder)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`F.normalize(x, dim=-1)` scales each vector to length 1. After that the squared distance of two unit vectors is `(a - b).square().sum(-1)`. For the update, `p.lerp_(q, w)` sets `p = p + w * (q - p)`, which is exactly `(1 - w) * p + w * q`.
</details>

<details>
<summary>Help - why does the loss normalise the vectors?</summary>

Without it the loss could be lowered by shrinking both sides. With it, only the *direction* of a latent counts. The price is one fewer way to see collapse: a loss of zero can mean "all latents point the same way", and Part 3's diagnostics are there to tell that apart from real prediction.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - assemble I-JEPA

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Put the pieces together in `IJEPAModel`. The constructor builds `online_encoder`, `target_encoder` and `predictor`. The target encoder starts as a **separate copy** of the online encoder (same weights, `copy.deepcopy`) and takes no gradients (`requires_grad_(False)`).

`forward(patches, context_mask, target_masks)` takes the patches `(batch, 64, 48)`, a context mask `(batch, 64)` and **several** target masks `(batch, K, 64)`, one per target block. Part 4 uses four blocks per picture, and the toy uses one.
It returns `(predicted, target)`, both `(batch, K, |M|, d_model)`:

1. encode the visible patches with the online encoder, **once**;
2. encode the *whole* picture with the target encoder, under no gradient;
3. for each block, predict with the predictor and gather the same block's tokens from the target encoder's output.

`representations(patches)` returns the target encoder's output averaged over patches, `(batch, d_model)`: the features we probe later.

The constructor also takes `joint_target`, for the control of Part 3. If it is `True`, `target_encoder` **is** `online_encoder` (the same module), and the target is *not* detached from the gradient. That is the system with no EMA and no stop-gradient: the target can move to meet the prediction.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class IJEPAModel(nn.Module):
    """Online encoder, EMA target encoder and predictor. `joint_target=True` is the control with no EMA and no stop-gradient."""

    def __init__(self, d_model: int = 48, depth: int = 2, predictor_depth: int = 1, n_heads: int = 4, joint_target: bool = False) -> None:
        super().__init__()
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        self.joint_target = joint_target
        self.online_encoder = PatchTransformerEncoder(d_model, depth, n_heads)
        if joint_target:
            self.target_encoder = self.online_encoder
        else:
            self.target_encoder = copy.deepcopy(self.online_encoder)
            self.target_encoder.requires_grad_(False)
        self.predictor = LatentPredictor(d_model, predictor_depth, n_heads)
        # END SOLUTION

    def forward(
        self, patches: Float[Tensor, "batch patch dim"], context_mask: Bool[Tensor, "batch patch"], target_masks: Bool[Tensor, "batch blocks patch"]
    ) -> tuple[Float[Tensor, "batch blocks target width"], Float[Tensor, "batch blocks target width"]]:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        context = self.online_encoder(patches, context_mask)
        with t.set_grad_enabled(self.joint_target and t.is_grad_enabled()):
            everything = self.target_encoder(patches)
        predicted = t.stack([self.predictor(context, context_mask, target_masks[:, k]) for k in range(target_masks.shape[1])], dim=1)
        target = t.stack([gather_masked_tokens(everything, target_masks[:, k]) for k in range(target_masks.shape[1])], dim=1)
        return predicted, target
        # END SOLUTION

    @t.no_grad()
    def representations(self, patches: Float[Tensor, "batch patch dim"]) -> Float[Tensor, "batch width"]:
        """The features we read out later: the target encoder's patch latents, averaged over patches."""
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        return self.target_encoder(patches).mean(dim=1)
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_ijepa_model(IJEPAModel)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For the target branch, wrap the call in `with t.no_grad():` (for the joint-target control you want the opposite, gradients on: `t.set_grad_enabled(self.joint_target)` does both). Don't detach the *online* branch: the loss must reach the online encoder and the predictor.
</details>

<details>
<summary>Help - the test says a gradient reached the target encoder.</summary>

Two things can send a gradient there: forgetting the `no_grad` around the target branch, or putting the target encoder's parameters into the optimiser. The `requires_grad_(False)` on the target copy guards against the second.
</details>

## Summary of 2️⃣

You have I-JEPA's three networks, the loss between a predicted and a target latent, and the EMA rule that keeps the target out of the optimiser's reach. One gradient boundary does most of the work: the loss only reaches the online encoder and the predictor.
Part 3 trains it and asks whether it learned anything.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Falsify Easy Explanations
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A low loss can mean anything

Suppose the loss goes down. Four explanations are on the table, and only one of them is the one we want:

1. **The predictor uses its context.** It reads the key and predicts the hidden object's latent.
2. **The target went boring.** Every target latent points the same way, and any prediction matches it. This is *collapse*.
3. **The architecture does it for free.** A random transformer might already separate these three objects, whatever training does.
4. **The model memorised the pictures.** It has seen exactly these combinations and exactly this noise.

Each explanation makes a different prediction, so each can be tested: collapse shows in the features (this exercise), the free ride shows in an untrained model, memorisation shows in held-out templates, and the question "does the predictor use the key?" is answered by changing only the key.
We do all four in this part. First we need to measure collapse.

> **Effective rank, the feature spread, and the trap.** Take a matrix of features, one row per image. If the rows are all the same, nothing varies and the representation is useless. If they vary along one direction, we have effectively one number per image.
> The **effective rank** counts how many directions the variation really uses: centre the features, take the squared singular values, turn them into a probability distribution, and report $\exp(\text{entropy})$.
> It is 1 for variation along a line and equals $d$ when all $d$ directions are used equally.
> The trap: it ignores *scale*. A representation whose variation has shrunk to a thousandth of its size keeps exactly the same effective rank, so a collapsed model can look rich.
> That is why we measure the **feature spread** (the standard deviation across images of each feature, averaged) next to it, and a mean pairwise cosine. Go deeper:
> [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - collapse diagnostics

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Write `collapse_diagnostics(features)` for a matrix `(n_images, width)`. Return a `Collapse` with three numbers, the first two computed on the features after subtracting their mean over images:

- `feature_std`: the standard deviation across images of each feature (use `unbiased=False`), averaged over features;
- `effective_rank`: $\exp(-\sum_i p_i \log p_i)$, where $p_i = s_i^2 / \sum_j s_j^2$ and $s$ are the singular values of the centred features (`torch.linalg.svdvals`; work in float64, since tiny singular values matter here);
- `mean_cosine`: the mean cosine similarity between the (uncentred) feature vectors of two *different* images. Features that all point the same way score near 1.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass
class Collapse:
    feature_std: float
    effective_rank: float
    mean_cosine: float


def collapse_diagnostics(features: Float[Tensor, "n width"]) -> Collapse:
    """Spread, effective rank and mean pairwise cosine of centred features."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    centred = features.float() - features.float().mean(dim=0, keepdim=True)
    feature_std = centred.std(dim=0, unbiased=False).mean().item()
    spectrum = t.linalg.svdvals(centred.double()).square()
    probabilities = spectrum / spectrum.sum().clamp_min(1e-30)
    effective_rank = (-(probabilities * probabilities.clamp_min(1e-30).log()).sum()).exp().item()
    unit = F.normalize(features.float(), dim=-1)
    similarities = unit @ unit.T
    off_diagonal = similarities[~t.eye(len(features), dtype=t.bool, device=features.device)]
    return Collapse(feature_std, effective_rank, off_diagonal.mean().item())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_collapse_diagnostics(collapse_diagnostics)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`probabilities.clamp_min(1e-30).log()` keeps a zero singular value from producing `nan` in `0 * log 0`. For the cosine, normalise the rows of the original features, take `unit @ unit.T`, and average the entries that are not on the diagonal.
</details>

<details>
<summary>Help - why is the test checking an offset and a scale?</summary>

Because those are the two ways these diagnostics are commonly wrong. A large common offset must not count as variation (centre first), and a tiny scale must not change the effective rank while it does change the spread. The first is a bug, the second is the trap in the box above.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - one training epoch

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Write `train_one_epoch`, one pass over the data. We write it generally, because Part 4 uses the same function on photographs with different masks.
The masks come from a function `make_masks(indices)`, which takes the indices of the images in a batch and returns `(context_mask, target_masks)` for them.

For each batch of `batch_size` images in a random order (draw the order with the generator, `t.randperm(n, generator=generator)`, and split it):

1. get the patches of the batch and its masks, and run the model: `predicted, target = model(...)`;
2. compute the loss with `normalized_prediction_loss`;
3. zero the gradients, backpropagate, clip the gradient norm of the optimiser's parameters to 1.0, and step;
4. update the target encoder with `update_target_encoder(model.online_encoder, model.target_encoder, ema_decay)`.

Return the mean loss over the epoch as a Python float. For the `joint_target` control step 4 changes nothing, since the target *is* the online encoder: the same function trains both systems, and the control differs in exactly one thing.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_one_epoch(
    model: "IJEPAModel",
    optimizer: t.optim.Optimizer,
    patches: Float[Tensor, "n patch dim"],
    make_masks: Callable[[Tensor], tuple[Tensor, Tensor]],
    batch_size: int,
    ema_decay: float,
    generator: t.Generator,
    autocast: bool = False,
) -> float:
    """One epoch of I-JEPA training. Returns the mean latent loss."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    model.train()
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    losses = []
    for indices in t.randperm(len(patches), generator=generator).split(batch_size):
        batch = patches[indices.to(patches.device)]
        context_mask, target_masks = make_masks(indices)
        with t.autocast(patches.device.type, dtype=t.bfloat16, enabled=autocast):
            predicted, target = model(batch, context_mask.to(patches.device), target_masks.to(patches.device))
        loss = normalized_prediction_loss(predicted.float(), target.float())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        update_target_encoder(model.online_encoder, model.target_encoder, ema_decay)
        losses.append(loss.detach())
    return t.stack(losses).mean().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_train_one_epoch(train_one_epoch, IJEPAModel, patchify)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The `indices` you pass to `make_masks` are the batch's positions in the data, and the batch of patches is `patches[indices]`.
The `autocast` argument is for Part 4 (it runs the model in bfloat16 on a GPU, which is faster): wrap only the model call in `with t.autocast(...)`, and compute the loss in float32 on the `.float()` outputs.
Keep the losses as tensors in the loop and convert to a float once at the end, so the GPU never waits for a Python number at every step.
</details>

<details>
<summary>Help - the test says the target encoder did not move.</summary>

You need `update_target_encoder` after `optimizer.step()`. The online weights have just changed, and the target follows them.
</details>

## Train the toy, and a control that differs in one thing

Now we train. `train_toy` (given, below) builds an `IJEPAModel`, an AdamW optimiser on the online encoder and the predictor, and the label-located target masks, and calls your `train_one_epoch` for 30 epochs, measuring the collapse diagnostics at the end of each epoch.

We train **two** systems on the same eight templates. Everything is matched: seed (so the same initial weights), data order, optimiser, learning rate, epochs, masks. They differ in one thing.
In the first the target encoder is an EMA copy that takes no gradient. In the second, `joint_target=True`, one encoder serves as both branches and nothing stops the target from moving to meet the prediction.

**Make a prediction first:** after 30 epochs, which system has the lower training loss, and which names the hidden object's class better on the four held-out templates?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_toy(
    scenes: Scenes, *, seed: int = 0, epochs: int = 30, batch_size: int = 48, lr: float = 2e-3, ema_decay: float = 0.995, joint_target: bool = False
) -> tuple["IJEPAModel", dict[str, list[float]]]:
    """Train a toy I-JEPA on the object-located masks. Returns the model and its per-epoch loss, feature spread and effective rank."""
    t.manual_seed(seed)
    model = IJEPAModel(joint_target=joint_target).to(device)
    optimizer = t.optim.AdamW([*model.online_encoder.parameters(), *model.predictor.parameters()], lr=lr, weight_decay=1e-4)
    patches = patchify(scenes.images).to(device)
    generator = t.Generator().manual_seed(seed + 1)

    def make_masks(indices: Tensor) -> tuple[Tensor, Tensor]:
        target = object_target_masks(scenes.positions[indices])
        return ~target, target[:, None]

    trace: dict[str, list[float]] = {"loss": [], "feature_std": [], "effective_rank": []}
    for _ in range(epochs):
        trace["loss"].append(train_one_epoch(model, optimizer, patches, make_masks, batch_size, ema_decay, generator))
        sample = t.randperm(len(patches), generator=generator)[:96].to(device)
        diagnostics = collapse_diagnostics(model.representations(patches[sample]))
        trace["feature_std"].append(diagnostics.feature_std)
        trace["effective_rank"].append(diagnostics.effective_rank)
    return model, trace


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

toy_model, toy_trace = train_toy(train_scenes, joint_target=False)
joint_model, joint_trace = train_toy(train_scenes, joint_target=True)
for name, trace in (("EMA + stop-gradient", toy_trace), ("joint target (control)", joint_trace)):
    print(f"{name:<24} loss {trace['loss'][0]:.3f} -> {trace['loss'][-1]:.4f}   feature spread {trace['feature_std'][-1]:.4f}   effective rank {trace['effective_rank'][-1]:.2f}")
utils.plot_toy_training(toy_trace, joint_trace)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_training.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">EMA + stop-gradient      loss 0.991 -&gt; 0.0028   feature spread 0.0589   effective rank 1.82
joint target (control)   loss 0.886 -&gt; 0.0004   feature spread 0.0021   effective rank 4.40</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

The control ends with the *lower* loss (0.0004 against 0.0028). If a lower loss meant a better model, we could stop here. Look at the feature spread instead: the control's fell to 0.0021 within a few epochs, 28 times below the real run's 0.0589.
When the target can move to meet the prediction, the easiest way to make the two sides agree is for both to say the same thing about every picture, and a constant is trivially easy to predict.

Two things to notice. The real run keeps its spread, while the control's never recovers.
And the **effective rank does not flag the control**: it is 4.40 for the control and 1.82 for the real run, because the rank ignores scale, which is the trap in the box above. A world with three classes has little variation for the rank to measure in any case.
Part 4 repeats the comparison on photographs, where the two diagnostics have more to say.
</details>

## Does the predictor use the key?

The training loss can't answer this, and neither can the feature spread. Only an intervention can: change the key and nothing else, and see whether the prediction follows. We'll use two interventions, each applied to the visible part of a picture:

- **swap**: paint the key patch in another object's colour (the object that is `shift` classes along, modulo 3);
- **erase**: replace the key patch with a flat grey, the mean of a background patch in the same picture.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - swap and erase the key

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write `swap_keys(images, new_objects)`, which returns a copy of the images with the key patch (rows `KEY_ROWS`, columns `KEY_COLS`) painted in the colour `OBJECT_COLOURS[new_objects[i]]` for image `i`, and `erase_keys(images)`, which returns a copy with the key patch set to the mean of that image's top-left background patch (rows and columns 0 to 3).
**Nothing outside the key patch may change**: the test checks every other pixel. If anything else changed, an effect on the prediction would not prove that the key is the cause.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def swap_keys(images: Float[Tensor, "batch channel height width"], new_objects: Int[Tensor, " batch"]) -> Float[Tensor, "batch channel height width"]:
    """Copies of the images with the key patch painted in the colour of `new_objects[i]`. Nothing else changes."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    swapped = images.clone()
    colours = t.tensor(OBJECT_COLOURS, device=images.device)[new_objects]
    swapped[:, :, KEY_ROWS, KEY_COLS] = colours[:, :, None, None]
    return swapped
    # END SOLUTION


def erase_keys(images: Float[Tensor, "batch channel height width"]) -> Float[Tensor, "batch channel height width"]:
    """Copies of the images with the key patch replaced by the mean of the top-left background patch. Nothing else changes."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    erased = images.clone()
    erased[:, :, KEY_ROWS, KEY_COLS] = images[:, :, :PATCH_SIZE, :PATCH_SIZE].mean(dim=(1, 2, 3), keepdim=True)
    return erased
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_swap_and_erase_keys(swap_keys, erase_keys)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`images.clone()` first, so the caller's images are untouched. `t.tensor(OBJECT_COLOURS)[new_objects]` has shape `(batch, 3)`: one colour per image. It needs two trailing axes to broadcast into a `(batch, 3, 4, 4)` patch.
</details>

## Measuring what the prediction says

The predictor outputs a latent, not a class. To read a class from it we need a reference. For each object we take the **centroid** of the target encoder's latents of the hidden block, on training scenes.
We pool a prediction (average over the block's four patches), and say it "names" the class whose centroid is nearest in cosine. The accuracy of that guess is the number we want. It is high only if the predicted latent really carries the hidden object's class.

`evaluate_prediction` (given) runs a scene through the model under five conditions and
reports the latent loss against the real target and the accuracy at naming the class: correct context; the key **swapped** (it also
reports how often the prediction now names the *original* object and how often the key's *new* object); the key **erased**; and a **zero context** (every context latent replaced by zeros, so there is nothing to read).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass
class Prediction:
    loss: float  # latent loss against the true target, correct context
    swapped_loss: float
    erased_loss: float
    zero_loss: float
    accuracy: float  # accuracy at naming the hidden object's class from the predicted latent
    swapped_original: float  # after the key swap: how often the prediction still names the ORIGINAL object
    swapped_alternate: float  # after the key swap: how often it names the object of the NEW key
    erased_accuracy: float


@t.no_grad()
def evaluate_prediction(model: "IJEPAModel", centroid_scenes: Scenes, scenes: Scenes, key_shift: int = 1) -> Prediction:
    """Score `model` on `scenes`, with class centroids from `centroid_scenes`. `key_shift` is how many objects along the swapped key is."""
    model.eval()

    def run(images: Tensor, positions: Tensor, zero_context: bool = False) -> tuple[Tensor, Tensor]:
        patches = patchify(images.to(device))
        target_mask = object_target_masks(positions).to(device)
        context = model.online_encoder(patches, ~target_mask)
        if zero_context:
            context = t.zeros_like(context)
        predicted = model.predictor(context, ~target_mask, target_mask)
        return predicted, gather_masked_tokens(model.target_encoder(patches), target_mask)

    _, centroid_targets = run(centroid_scenes.images, centroid_scenes.positions)
    pooled = centroid_targets.mean(dim=1)
    centroids = F.normalize(t.stack([pooled[centroid_scenes.objects.to(device) == obj].mean(dim=0) for obj in range(3)]), dim=-1)

    def names(latents: Tensor) -> Tensor:
        return (F.normalize(latents.mean(dim=1), dim=-1) @ centroids.T).argmax(dim=-1)

    labels = scenes.objects.to(device)
    alternate = (scenes.objects + key_shift) % 3
    predicted, target = run(scenes.images, scenes.positions)
    swapped, _ = run(swap_keys(scenes.images, alternate), scenes.positions)
    erased, _ = run(erase_keys(scenes.images), scenes.positions)
    zeros, _ = run(scenes.images, scenes.positions, zero_context=True)
    accuracy = lambda latents, truth: (names(latents) == truth).float().mean().item()
    loss = lambda latents: normalized_prediction_loss(latents, target).item()
    return Prediction(loss(predicted), loss(swapped), loss(erased), loss(zeros), accuracy(predicted, labels), accuracy(swapped, labels), accuracy(swapped, alternate.to(device)), accuracy(erased, labels))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we have the table from the start of the section to fill. **Make a prediction first:** when only the key is swapped for the next object's, what happens to the accuracy at naming the *original* object, and to the accuracy at naming the *key's* object?
On the four held-out templates, and on the eight we trained on?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

untrained_model = IJEPAModel().to(device)
rows = {}
for name, model in (("trained I-JEPA", toy_model), ("joint target (control)", joint_model), ("untrained (control)", untrained_model)):
    for split, scenes in (("held-out templates", held_out_scenes), ("seen templates", seen_scenes)):
        rows[(name, split)] = evaluate_prediction(model, train_scenes, scenes, key_shift=1)
table = pd.DataFrame(
    {
        "names hidden object": {k: v.accuracy for k, v in rows.items()},
        "after key swap: still the original": {k: v.swapped_original for k, v in rows.items()},
        "after key swap: the key's object": {k: v.swapped_alternate for k, v in rows.items()},
        "key erased": {k: v.erased_accuracy for k, v in rows.items()},
        "loss, correct": {k: v.loss for k, v in rows.items()},
        "loss, key swapped": {k: v.swapped_loss for k, v in rows.items()},
        "loss, key erased": {k: v.erased_loss for k, v in rows.items()},
        "loss, zero context": {k: v.zero_loss for k, v in rows.items()},
    }
)
display(table.round(3))
utils.plot_key_interventions(rows)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/key_interventions.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                                           names hidden object  after key swap: still the original  after key swap: the key's object  key erased  loss, correct  loss, key swapped  loss, key erased  \
trained I-JEPA         held-out templates                 1.00                                0.00                             1.000        0.50          0.013              0.043             0.024   
                       seen templates                     1.00                                0.00                             1.000        0.25          0.003              0.039             0.019   
joint target (control) held-out templates                 0.00                                0.00                             0.500        0.00          0.001              0.001             0.001   
                       seen templates                     0.50                                0.50                             0.250        0.50          0.000              0.000             0.000   
untrained (control)    held-out templates                 0.50                                0.50                             0.250        0.50          1.792              1.783             1.785   
                       seen templates                     0.25                                0.25                             0.375        0.25          1.802              1.799             1.799   

                                           loss, zero context  
trained I-JEPA         held-out templates               0.084  
                       seen templates                   0.077  
joint target (control) held-out templates               0.105  
                       seen templates                   0.104  
untrained (control)    held-out templates               2.205  
                       seen templates                   2.153  </pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

Read the table in four steps.

1. **Correct context.** On the four templates it never trained on, the trained model names the hidden object in **100%** of the scenes. It hasn't memorised templates, since these combinations of object and place are new, and the noise is new as well.
2. **Swap.** With only the key replaced, the prediction names the *key's* object in **100%** of the scenes and the *original* object in **0%**, and the loss against the real target rises from 0.013 to 0.043. That is the causal result: the model reads the key.
   The object is still hidden in the same place, and `swap_keys` changes no other pixel.
3. **Erase.** Without a key the accuracy falls to 0.50, and the loss rises. Nothing else in the visible picture says which object is hidden, so the model has to guess, and the guess depends on the place.
4. **Controls.** The untrained model has a loss of 1.79 (more than a hundred times the trained model's) and names the hidden object at 0.50 on the held-out templates and 0.25 on the seen ones, which is guessing.
   The joint-target control has a loss of 0.001, lower than the trained model's, and names the hidden object in 0% of the held-out scenes. Its loss is the same whether the key is correct, swapped or erased (0.001 for a swap): it isn't reading the key at all.

The right-hand panel of the figure puts the four conditions of one model side by side on a log scale. The trained model's four bars differ, which is how a model that uses its context behaves, and the control's don't.

If you predicted that the control would predict worse *and* have a higher loss, the table is the surprise: it has the lowest loss of the three models on every condition but the zero context, and it is the worst predictor.
</details>

## Try it yourself - choose the wrong key

Retrain the toy on a fresh world and swap the key for another object's. Set `KEY_SHIFT` to 1 or 2 (the key then belongs to the object that many classes along, modulo 3), and change `PLAY_SEED` for a different set of scenes.
**Make a prediction first:** will the prediction follow the new key for both shifts, and which loss will rise more, the swap or the erase?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_SEED = 17
KEY_SHIFT = 1  # try 2

play_train = build_scene_dataset(TRAIN_TEMPLATES, 24, seed=PLAY_SEED)
play_test = build_scene_dataset(HELD_OUT_TEMPLATES, 24, seed=PLAY_SEED + 50_000)
play_model, _ = train_toy(play_train, seed=PLAY_SEED)
play = evaluate_prediction(play_model, play_train, play_test, key_shift=KEY_SHIFT)
print(f"correct context: names the hidden object {play.accuracy:.3f}, latent loss {play.loss:.4f}")
print(f"key shifted by {KEY_SHIFT}: still the original {play.swapped_original:.3f}, the key's object {play.swapped_alternate:.3f}, latent loss {play.swapped_loss:.4f}")
print(f"key erased: names the hidden object {play.erased_accuracy:.3f}, latent loss {play.erased_loss:.4f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">correct context: names the hidden object 1.000, latent loss 0.0246
key shifted by 1: still the original 0.000, the key's object 1.000, latent loss 0.1030
key erased: names the hidden object 0.500, latent loss 0.0622</pre>
</details>

With seed 17 the prediction follows the key (it names the key's object for every scene and the original for none), and the swap does more damage than the erase: a latent loss of 0.1030 against 0.0622, from 0.0246 with the correct key.
A wrong key is worse than no key, because the model trusts it. Erasing leaves it guessing, and it guesses right for half the scenes.

## Summary of 3️⃣

A low latent loss was never the result.
The result is a prediction that changes when only the key changes, on combinations the model never saw, set beside controls that fail: an untrained model at chance, and a system without EMA and stop-gradient that gets a lower loss and doesn't use the key at all.
The feature spread caught the collapse that the loss hid, and the effective rank didn't, which is the trap in the box above.
Part 4 asks the same question of a model on real pictures, where there is no key to swap.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Real Images
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From a toy to photographs

CIFAR-10 has 50,000 training pictures and 10,000 test pictures, 32 x 32 pixels, in ten classes (aeroplane, car, bird, cat, deer, dog, frog, horse, ship, truck).
Its pictures have the same size as our scenes, so they cut into the same 8 x 8 grid of patches, and everything you built carries over: `patchify`, `gather_masked_tokens`, `IJEPAModel`, the loss, the EMA update and `train_one_epoch`.
We make the networks bigger (a 6-layer encoder of width 128 and a 2-layer predictor, about 1.6 million trained parameters) and nothing else about the model changes.

What changes is the world:

- **No label says where the object is.** In the toy, `object_target_masks` read the position label to hide the object. Nothing like that exists here, and a self-supervised method can't use labels anyway. I-JEPA's answer is to hide *random blocks*.
- **There is no key.** No single patch tells the predictor what the hidden block holds. It has to use whatever the visible parts of a picture say about the rest: the colour of a sky, the shape of a wheel, the texture of fur.
- **There is no exact leak check or intervention**, so the controls have to do the work. The question "did it learn anything?" is answered with a linear probe against baselines.

### The paper's multi-block masks

I-JEPA's masks make a hard prediction problem, one that can't be solved by copying a neighbour. For each picture:

- four **target blocks**, each covering 15% to 20% of the picture (9 to 16 of our 64 patches once the sizes are rounded to whole patches) with an aspect ratio between 0.75 and 1.5, at random positions (they may overlap);
- one large **context block** covering 85% to 100% of the picture (7 x 7 or the whole 8 x 8 grid), with **every target patch removed from it**. Four large targets take most of an 8 x 8 picture, so a typical context here is only about 18 patches.

The predictor is asked to predict each of the four blocks from the same context.
A few details keep a batch rectangular: the four blocks of a batch share one shape, redrawn at every call, though each image gets its own positions; and every image in a batch keeps the same number of context patches, with the extras dropped at random.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - multi-block masks

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this exercise.
> ```

Write `multiblock_masks(batch_size, generator, n_targets, target_scale, context_scale)`. It returns a boolean `context` mask `(batch, 64)` and boolean `targets` masks `(batch, n_targets, 64)`, with `True` marking patches that belong to the set.
Two helpers are given:
`sample_block_shape(scale, aspect, generator)` returns a block's `(height, width)` in patches, and `rectangle(height, width, tops, lefts)` returns the patch indices `(batch, height * width)` of a rectangle whose top-left corners are given.

1. Draw one target shape with `sample_block_shape(target_scale, (0.75, 1.5), generator)`. For each of the `n_targets` blocks, draw a top-left corner for every image, so that the block fits inside the grid, and mark its patches in `targets[:, k]`.
2. Draw the context block's shape with `sample_block_shape(context_scale, (1.0, 1.0), generator)` and a corner for every image, and mark its patches.
3. Remove from the context every patch that is in *any* target block of that image.
4. The images now have different numbers of context patches. Find the smallest count in the batch, and for each image keep a random subset of that many context patches.

Use only `generator` for randomness, so the same generator state gives the same masks.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def sample_block_shape(scale: tuple[float, float], aspect: tuple[float, float], generator: t.Generator) -> tuple[int, int]:
    """(height, width) in patches of a block covering a random fraction `scale` of the grid, with a random aspect ratio (height / width)."""
    area = t.empty(()).uniform_(*scale, generator=generator).item() * N_PATCHES
    ratio = t.empty(()).uniform_(*aspect, generator=generator).item()
    height = min(GRID_SIZE, max(1, round((area * ratio) ** 0.5)))
    width = min(GRID_SIZE, max(1, round((area / ratio) ** 0.5)))
    return height, width


def rectangle(height: int, width: int, tops: Int[Tensor, " batch"], lefts: Int[Tensor, " batch"]) -> Int[Tensor, "batch cells"]:
    """Patch indices (row * 8 + column) of a height x width rectangle with the given top-left corners, one row per image."""
    rows = (tops[:, None] + t.arange(height))[:, :, None]
    columns = (lefts[:, None] + t.arange(width))[:, None, :]
    return (rows * GRID_SIZE + columns).reshape(len(tops), height * width)


def multiblock_masks(
    batch_size: int,
    generator: t.Generator,
    n_targets: int = 4,
    target_scale: tuple[float, float] = (0.15, 0.2),
    context_scale: tuple[float, float] = (0.85, 1.0),
) -> tuple[Bool[Tensor, "batch patch"], Bool[Tensor, "batch blocks patch"]]:
    """I-JEPA's masks: a context mask and `n_targets` target masks per image. The context never contains a target patch."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    height, width = sample_block_shape(target_scale, (0.75, 1.5), generator)
    targets = t.zeros(batch_size, n_targets, N_PATCHES, dtype=t.bool)
    for k in range(n_targets):
        tops = t.randint(0, GRID_SIZE - height + 1, (batch_size,), generator=generator)
        lefts = t.randint(0, GRID_SIZE - width + 1, (batch_size,), generator=generator)
        targets[:, k].scatter_(1, rectangle(height, width, tops, lefts), True)
    height, width = sample_block_shape(context_scale, (1.0, 1.0), generator)
    tops = t.randint(0, GRID_SIZE - height + 1, (batch_size,), generator=generator)
    lefts = t.randint(0, GRID_SIZE - width + 1, (batch_size,), generator=generator)
    context = t.zeros(batch_size, N_PATCHES, dtype=t.bool)
    context.scatter_(1, rectangle(height, width, tops, lefts), True)
    context &= ~targets.any(dim=1)
    keep = int(context.sum(dim=1).min())
    scores = t.rand(batch_size, N_PATCHES, generator=generator) + context.float()  # context patches score above 1
    chosen = scores.topk(keep, dim=1).indices
    kept = t.zeros_like(context)
    kept.scatter_(1, chosen, True)
    return kept, targets
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_multiblock_masks(multiblock_masks)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`mask.scatter_(1, indices, True)` sets `mask[i, indices[i, j]] = True` for every `i` and `j`: exactly what `rectangle` gives you.
For the last step, give every patch a random score in $[0, 1)$ and add 1 to the scores of context patches; the top `keep` scores of each image are then a random subset of its context patches (and `keep` is at most the number of context patches of every image).
</details>

<details>
<summary>Help - the test says the context contains a target patch.</summary>

Remove the targets from the context **before** you count and drop patches: `context &= ~targets.any(dim=1)` (any target block of the image, not just the first). A predictor that can see the patch it is asked to predict has nothing to learn, so this is the leak check of Part 4.
</details>

<details>
<summary>Help - my blocks differ in size from image to image.</summary>

The shape is drawn once per call and shared by the whole batch, so the target latents of all images can be gathered into one tensor. Only the *positions* are drawn per image.
</details>

Let's look at masks drawn on real pictures.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

cifar_train_images, cifar_train_labels, cifar_test_images, cifar_test_labels = utils.load_cifar10()
print(f"CIFAR-10: {len(cifar_train_images)} training and {len(cifar_test_images)} test pictures, {utils.CIFAR10_CLASSES}")
utils.show_multiblock_masks(cifar_train_images[:6], multiblock_masks(6, t.Generator().manual_seed(3)))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/multiblock_masks.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">CIFAR-10: 50000 training and 10000 test pictures, ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']</pre>
</details>

Each column is one picture. The coloured patches are the four target blocks (they may overlap), the pictures stay visible only where the context is, and the grey patches are in neither set: the predictor has a slot for them, but is not asked to predict them.

## What did it learn? A probe, and the controls that give it meaning

After training, we freeze the encoder and ask a simple question: can a *linear* classifier read the picture's class from the encoder's features? We use the target encoder's latents averaged over the 64 patches, a 128-number feature vector per picture.
This **linear probe** is the standard way to judge a self-supervised representation. Its accuracy means nothing alone, though.

> **A linear probe, and the trap.** A probe fits a linear map from features to labels on training pictures and scores it on held-out ones. If the features hold the class in an easily readable form the accuracy is high. The trap is a missing baseline.
> A randomly initialised network is already a rich random projection of the picture, so it can score well without any training, and even the raw pixels give a probe something to work with.
> So "the probe reached 55%" is only a result next to "an untrained network of the same shape reached 42%, and the pixels 39%". Go deeper:
> [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a linear probe

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Write `linear_probe(train_features, train_labels, test_features, test_labels, ridge)`. It fits a **ridge regression** from standardised features to one-hot labels in closed form, and returns the accuracy on the test features as a Python float.

1. Standardise: subtract the mean and divide by the standard deviation of each feature, **using the training features only**, and apply the same numbers to the test features. (Add `1e-6` to the standard deviation.)
2. Append a column of ones to both sets, for the bias.
3. Solve $(X^\top X + \lambda I) W = X^\top Y$ with $\lambda = \text{ridge} \times n_\text{train}$, where $Y$ is the one-hot labels (use `F.one_hot`, with as many classes as the largest training label plus one) and the entry of $I$ that belongs to the bias column is zero, so the bias isn't penalised.
   Do the algebra in float64.
4. Predict with the argmax of $X_\text{test} W$ and return the fraction that matches the test labels.

The test has two traps for you: features at very different scales, and test features that leak the label (a probe must never be fitted on them).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def linear_probe(
    train_features: Float[Tensor, "n_train width"],
    train_labels: Int[Tensor, " n_train"],
    test_features: Float[Tensor, "n_test width"],
    test_labels: Int[Tensor, " n_test"],
    ridge: float = 1e-3,
) -> float:
    """Test accuracy of a closed-form ridge-regression probe fitted on the training features only."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mean, std = train_features.mean(dim=0), train_features.std(dim=0) + 1e-6
    ones = lambda x: t.ones(len(x), 1, device=x.device)
    train = t.cat([(train_features - mean) / std, ones(train_features)], dim=1).double()
    test = t.cat([(test_features - mean) / std, ones(test_features)], dim=1).double()
    targets = F.one_hot(train_labels, int(train_labels.max()) + 1).double()
    penalty = ridge * len(train) * t.eye(train.shape[1], device=train.device, dtype=t.double)
    penalty[-1, -1] = 0.0  # the bias is not penalised
    weights = t.linalg.solve(train.T @ train + penalty, train.T @ targets)
    return (test @ weights).argmax(dim=1).eq(test_labels).float().mean().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_linear_probe(linear_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The closed form is `t.linalg.solve(X.T @ X + penalty, X.T @ Y)`. `X.T @ X` is `(width + 1, width + 1)` and the solution `W` is `(width + 1, n_classes)`. Standardise the test features with the training mean and standard deviation: `(test_features - mean) / std`.
</details>

## Training I-JEPA on CIFAR-10

`train_ijepa` (given) trains an `IJEPAModel` on CIFAR-10 patches with your `multiblock_masks`, your `train_one_epoch` and your probe.
It uses AdamW with a warm-up and a cosine learning-rate schedule, bfloat16 autocast on a GPU, and **after every epoch** it measures the thing we care about on 10,000 test pictures: the loss, the probe accuracy (fitted on the features of 10,000 training pictures), the feature spread and the effective rank of the features.
We can then watch the representation change while the loss changes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def extract_features(model: "IJEPAModel", patches: Tensor, batch_size: int = 1000) -> Tensor:
    """The model's `representations` for every picture, in batches, as float32."""
    model.eval()
    with t.autocast(patches.device.type, dtype=t.bfloat16, enabled=patches.device.type == "cuda"):
        features = t.cat([model.representations(chunk) for chunk in patches.split(batch_size)])
    return features.float()


def train_ijepa(
    cifar: utils.CifarPatches,
    *,
    epochs: int,
    ema_decay: float = 0.996,
    n_targets: int = 4,
    target_scale: tuple[float, float] = (0.15, 0.2),
    predictor_depth: int = 2,
    joint_target: bool = False,
    seed: int = 0,
    batch_size: int = 256,
    lr: float = 1e-3,
    show_progress: bool = True,
) -> tuple["IJEPAModel", list[dict[str, float]]]:
    """Train a CIFAR-10 I-JEPA. Returns the model and, for every epoch, the loss, probe accuracy, feature spread and effective rank."""
    t.manual_seed(seed)
    generator = t.Generator().manual_seed(seed)
    model = IJEPAModel(d_model=128, depth=6, predictor_depth=predictor_depth, joint_target=joint_target).to(device)
    optimizer = t.optim.AdamW([*model.online_encoder.parameters(), *model.predictor.parameters()], lr=lr, weight_decay=0.05, fused=device.type == "cuda")
    make_masks = lambda indices: multiblock_masks(len(indices), generator, n_targets, target_scale)
    history = []
    for epoch in tqdm(range(epochs), disable=not show_progress, desc="I-JEPA epochs"):
        scale = min(1.0, (epoch + 1) / 2) * 0.5 * (1 + math.cos(math.pi * epoch / epochs))  # warm-up, then cosine decay
        for group in optimizer.param_groups:
            group["lr"] = lr * scale
        loss = train_one_epoch(model, optimizer, cifar.train, make_masks, batch_size, ema_decay, generator, autocast=device.type == "cuda")
        test_features = extract_features(model, cifar.test)
        diagnostics = collapse_diagnostics(test_features)
        probe = linear_probe(extract_features(model, cifar.probe_train), cifar.probe_train_labels, test_features, cifar.test_labels)
        history.append({"epoch": epoch + 1, "loss": loss, "probe": probe, "feature_std": diagnostics.feature_std, "effective_rank": diagnostics.effective_rank})
    return model, history


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
First the controls that need no training. The **random encoder** is an `IJEPAModel` of the same shape that we never train. The **pixel probe** is the same `linear_probe` on the raw 3,072 pixel values, with its ridge strength picked on a dev split of its training pictures, never on the test set.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

cifar = utils.CifarPatches.from_arrays(cifar_train_images, cifar_train_labels, cifar_test_images, cifar_test_labels, patchify, device)

t.manual_seed(0)
random_model = IJEPAModel(d_model=128, depth=6, predictor_depth=2).to(device)
random_features = collapse_diagnostics(extract_features(random_model, cifar.test))
random_probe = linear_probe(extract_features(random_model, cifar.probe_train), cifar.probe_train_labels, extract_features(random_model, cifar.test), cifar.test_labels)
# The pixel probe gets its best ridge strength, so the baseline is not a straw man. The strength is picked on a dev split
# of the probe's own training pictures (fit on the first 8,000, score on the last 2,000): the test pictures stay unseen until the end.
pixels_train, pixels_test = cifar.probe_train.flatten(1), cifar.test.flatten(1)
dev_accuracy = {
    ridge: linear_probe(pixels_train[:8_000], cifar.probe_train_labels[:8_000], pixels_train[8_000:], cifar.probe_train_labels[8_000:], ridge=ridge)
    for ridge in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
}
pixel_ridge = max(dev_accuracy, key=dev_accuracy.get)
pixel_probe = linear_probe(pixels_train, cifar.probe_train_labels, pixels_test, cifar.test_labels, ridge=pixel_ridge)
print(f"random encoder, same shape: probe accuracy {random_probe:.3f}   feature spread {random_features.feature_std:.3f}   effective rank {random_features.effective_rank:.1f}")
print(f"raw pixels:                 probe accuracy {pixel_probe:.3f}   (chance 0.100; ridge {pixel_ridge:g}, the best of six on the dev split)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">random encoder, same shape: probe accuracy 0.366   feature spread 0.683   effective rank 3.7
raw pixels:                 probe accuracy 0.382   (chance 0.100; ridge 10, the best of six on the dev split)</pre>
</details>

Now the training run, with EMA and stop-gradient as designed. It takes about a minute and a half on a laptop GPU. Watch the printed table as it trains: the probe accuracy at the end of each epoch.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

EPOCHS = 20
ijepa_model, ijepa_history = train_ijepa(cifar, epochs=EPOCHS)
display(pd.DataFrame(ijepa_history).set_index("epoch").iloc[[0, 1, 2, 4, 9, EPOCHS - 1]].round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">        loss  probe  feature_std  effective_rank
epoch                                           
1      0.329  0.355        0.687           3.642
2      0.224  0.359        0.696           4.279
3      0.205  0.380        0.700           4.951
5      0.228  0.425        0.676           6.832
10     0.226  0.488        0.583          13.120
20     0.207  0.526        0.482          20.858</pre>
</details>

After the first epoch the probe sits at 0.355, a little *below* the untrained network's 0.366: the weights have barely left their starting point, and this is the same network.
It then climbs steadily to 0.526 after 20 epochs, 16 points above the untrained network and 14 above the raw pixels (0.382).
The effective rank grows from 3.6 to 20.9 as the features start to use more directions, and the feature spread stays large (0.48 at the end).

Look at the loss: 0.329 after one epoch, about 0.2 from the second epoch on, and 0.207 at the end, while the probe accuracy keeps climbing for another eighteen epochs. This isn't a bug.
The target is an average of the online encoder, so as the encoder improves, its targets change and the predictor keeps chasing them. The loss doesn't tell you how good the features are, which is the first hint that a lower loss can't be the result we read.

Now the control, which is the point of the section. We rerun the same training with `joint_target=True`: one encoder serves as both branches, there is no EMA and there is no stop-gradient. Same seed, same masks, same data order, same optimiser.

**Make a prediction first:** without EMA and stop-gradient, will the probe accuracy go up with the lower loss, or down? And will the feature spread, the number that measures collapse, be larger or smaller than in the real run?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

joint_model_cifar, joint_history = train_ijepa(cifar, epochs=EPOCHS, joint_target=True)
display(pd.DataFrame(joint_history).set_index("epoch").iloc[[0, 1, 2, 4, 9, EPOCHS - 1]].round(3))
utils.plot_signature(ijepa_history, joint_history, random_probe, pixel_probe, random_features.feature_std, random_features.effective_rank)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ijepa_signature.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">        loss  probe  feature_std  effective_rank
epoch                                           
1      0.027  0.400        0.006          21.254
2      0.000  0.404        0.003          28.385
3      0.000  0.396        0.002          30.606
5      0.000  0.389        0.002          32.493
10     0.000  0.374        0.001          35.264
20     0.000  0.366        0.001          37.805</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

Read the four panels together.

- **Probe accuracy.** I-JEPA ends at 0.526 (blue). The random encoder (dashed grey) gets 0.366 and the raw pixels (dash-dot) 0.382. The control (red) ends at 0.366: no better than the untrained network it started as.
- **Latent loss.** The control's loss is essentially zero from the second epoch (0.027 after one epoch, and 0.000 to three decimals after that), against 0.207 for the real run after 20 epochs. A far lower loss, and a worse model.
- **Feature spread.** The control's features collapse to a spread of 0.001 across pictures, against 0.48 for the real run: every picture gets nearly the same representation, so the prediction is trivially easy.
- **Effective rank.** This one *misses* the collapse, as it did in the toy. The control's rank is 37.8, higher than the real run's 20.9 and far above the untrained network's 3.7, because the rank ignores scale: tiny variations still point in many directions.

Two cautions. Each curve is one seed: the quiz below uses two seeds per setting, and they differ by about 0.01 in probe accuracy, so a difference of that size isn't a result (the difference here is 16 points).
And the control removes EMA and stop-gradient together, so this figure doesn't say which of the two does the work.
</details>

## Try it yourself - change the target blocks

The target blocks are the hardest part of the design to get right. They need to be big enough that guessing from a neighbour fails, and not so big that nothing is left to predict from.
Change `TARGET_SCALE` (the fraction of the picture each target block covers) and retrain for 10 epochs, about 45 seconds each. Compare with the default `(0.15, 0.2)` at the same 10 epochs, and predict first: do smaller target blocks help or hurt the probe?
(Try `(0.25, 0.3)` as well, and look at how many context patches are left.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TARGET_SCALE = (0.05, 0.08)  # try (0.25, 0.3) too: four blocks that big leave almost no context
for scale in ((0.15, 0.2), TARGET_SCALE):
    _, short_history = train_ijepa(cifar, epochs=10, target_scale=scale, show_progress=False)
    print(f"target blocks cover {scale[0]:.0%}-{scale[1]:.0%} of the picture: probe {short_history[-1]['probe']:.3f}, loss {short_history[-1]['loss']:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">target blocks cover 15%-20% of the picture: probe 0.479, loss 0.193
target blocks cover 5%-8% of the picture: probe 0.467, loss 0.048</pre>
</details>

With ten epochs and a single seed, the default blocks give a probe accuracy of 0.479 and the smaller ones 0.467. The difference is about as large as the difference between two seeds (about 0.01), so it is a hint and not a result.
The losses are not comparable in the same way: the small blocks make the prediction much easier (0.048 against 0.193), and an easier task isn't a better one. Try `(0.25, 0.3)`: four blocks that big leave almost no context to predict from.

## Summary of 4️⃣

On real pictures there is no key to swap, so the controls carried the argument. I-JEPA's features read out at 0.526 with a linear probe on the CIFAR-10 test set, against 0.366 for the untrained network of the same shape and 0.382 for the raw pixels.
The same training without EMA and stop-gradient reached a loss of almost zero, a collapsed representation (feature spread 0.001, against 0.48) and a probe at 0.366, no better than the untrained network: a lower loss and a worse model, which is the signature of the section.
The effective rank rose instead of falling, so the spread and the probe told us what the loss and the rank did not.
The quiz asks you to predict what happens when we change the training.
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
You've trained a toy I-JEPA and a CIFAR-10 one, each next to a control. We trained the CIFAR-10 model nine more times, changing one thing each time, and we haven't shown you any of those runs. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A ranking gives one point for every pair of runs you put in the right order. Write `=` when you think two runs land within 0.02 of each other.
There are 21 points in total. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Q2, Q4 and Q5 change this call from Part 4, which you ran once with seed 0:

```python
ijepa_model, ijepa_history = train_ijepa(cifar, epochs=EPOCHS)   # EMA 0.996, four target blocks, a 2-layer predictor
```

It ended at a probe accuracy of 0.526 and an effective rank of 20.9. The random encoder gets 0.366. For these three CIFAR-10 questions, predict the mean over two seeds.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. The key of the next-but-one object &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you swapped the visible key for the next object's (`key_shift=1`) and measured what the trained toy I-JEPA named.

**This question changes.** The shift becomes 2, so the key now belongs to the object two classes along, modulo 3. We evaluate the trained toy on its four held-out templates, as before.

```diff
- evaluate_prediction(toy_model, train_scenes, held_out_scenes, key_shift=1)
+ evaluate_prediction(toy_model, train_scenes, held_out_scenes, key_shift=2)
```

**(a)** After the swap, the prediction names mostly: the **original** object (the one that is really hidden in the block), the **key** object (the one the swapped key belongs to), or **neither** (the accuracy for both is near chance).

**(b)** In what fraction of the held-out scenes does the prediction name the object indicated by the *new key*?

| a | b | c | d | e |
|---|---|---|---|---|
| below 5% | 5% to 20% | 20% to 50% | 50% to 80% | 80% or more |

## Q2. A fast-moving target &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 5 points

**From the lesson.** You trained with `ema_decay=0.996`: the target moves 0.4% of the way towards the online encoder at every step. The feature spread and the effective rank of its features are in your history table.

**This question changes.** The decay drops to 0.9, a target that follows the online encoder 25 times faster and averages over only the last ten steps or so. Both runs keep stop-gradient: the target still takes no gradient.

```diff
- ijepa_model, ijepa_history = train_ijepa(cifar, epochs=EPOCHS)
+ ijepa_model, ijepa_history = train_ijepa(cifar, epochs=EPOCHS, ema_decay=0.9, seed=seed)   # two seeds
```

The effective rank of the features after the last epoch is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 8 | 8 to 14 | 14 to 28 | 28 to 50 | 50 or more |

## Q3. A shortcut in the training set &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 5 points

**From the lesson.** You trained the toy on eight of the twelve templates and tested it on the four others. The place of the object was never a perfect cue to its class: every place was seen with two different objects.

**This question changes.** We train the toy on only four templates, in which every place always shows the same object: red square top left, blue circle top right, green diamond bottom left, red square bottom right.
We evaluate on the other eight templates, each with an object that this place never showed in training.

```diff
- train_toy(build_scene_dataset(TRAIN_TEMPLATES, 24, seed=0))
+ train_toy(build_scene_dataset(((0, 0), (1, 1), (2, 2), (0, 3)), 24, seed=0))   # a place always means the same object
```

On the eight new templates, the fraction of scenes for which the predicted latent names the hidden object is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 10% | 10% to 35% | 35% to 65% | 65% to 90% | 90% or more |

## Q4. One target block instead of four &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**This question changes.** Everything stays as in your Part 4 run, but each picture gets a single target block instead of four. The context is built as before (one large block with the target's patches removed).

```diff
- ijepa_model, ijepa_history = train_ijepa(cifar, epochs=EPOCHS)
+ ijepa_model, ijepa_history = train_ijepa(cifar, epochs=EPOCHS, n_targets=1, seed=seed)   # two seeds
```

The linear-probe accuracy after the last epoch is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.30 | 0.30 to 0.40 | 0.40 to 0.46 | 0.46 to 0.51 | 0.51 or more |

## Q5. A shallower and a deeper predictor &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**This question changes.** The predictor has 1, 2 or 4 transformer layers. Everything else is as in your Part 4 run (two seeds each).

```diff
- ijepa_model, ijepa_history = train_ijepa(cifar, epochs=EPOCHS)
+ ijepa_model, ijepa_history = train_ijepa(cifar, epochs=EPOCHS, predictor_depth=depth, seed=seed)
+ # A: depth 1        B: depth 2 (your run)        C: depth 4
```

**Rank A, B and C** by the mean linear-probe accuracy after the last epoch, lowest first, for example `A < B = C`. Use `=` for runs within 0.02 of each other.

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_answers = {
    "Q1a": "",  # "original", "key" or "neither"
    "Q1b": "",  # "a" to "e"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # "a" to "e"
    "Q4": "",  # "a" to "e"
    "Q5": "",  # e.g. "A < B = C"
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
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1a": Word("key", points=1, choices=("original", "key", "neither")),
        "Q1b": Interval("e", points=2),
        "Q2": Interval("c", points=5),
        "Q3": Interval("a", points=5),
        "Q4": Interval("d", points=5),
        "Q5": Ranking("A = B = C"),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

The numbers below come from the runs behind this quiz, at the end of the section. Q1 and Q3 are toy runs, and the rest are CIFAR-10 runs of 20 epochs.

<details>
<summary>Reveal - Q1: the key of the next-but-one object</summary>

On the four held-out templates, the prediction names the object indicated by the new key in **100%** of scenes. It names the original hidden object in **0%**. **(a) The key object. (b) e, 80% or more.**

**The mental model.** The predictor can't see the hidden object. The only thing in its context that names a class is the key, so it reports what the key says, whichever of the other two objects the key belongs to.
A shift of 2 is the same intervention as a shift of 1 with a different colour in the key patch, and the Part 3 result predicts it: the prediction follows the key.

If you chose "original", you pictured a model that has worked out what is hidden. Nothing visible says what is hidden except the key, and the swap removes exactly that.
If you chose "neither" or put the new key near chance in (b), compare the two columns after the swap in Part 3. A confused model would name each object about a third of the time. This model follows the new key on every scene.
</details>

<details>
<summary>Reveal - Q2: a fast-moving target</summary>

| run | effective rank, each seed | probe accuracy, each seed |
| --- | --- | --- |
| EMA 0.996 (your run, and seed 1) | 20.9, 22.0 | 0.526, 0.538 |
| EMA 0.9 | 21.5, 23.8 | 0.534, 0.534 |

The mean effective rank with EMA 0.9 is **22.7**. **Answer: c.**

**The mental model.** The control of Part 4 had no stop-gradient and no lag, and it collapsed. A decay of 0.9 keeps the stop-gradient and adds a short lag: the target averages over about the last ten steps, and not the last few hundred.
A target that is always a few steps behind is still not something the prediction can reach for in the same step, so the representation stays as rich as with 0.996, within the spread between two seeds.
Over this range the speed of the average isn't what matters. What matters is that the target can't move to meet the prediction.

If you chose a or b, you expected a faster target to collapse.
That is a reasonable guess from the word "EMA": a decay of 0 would remove the lag completely, and Bonus question 1 asks you to predict that one, and to work out which half of the control (the lag or the shield from the gradient) your result supports.
</details>

<details>
<summary>Reveal - Q3: a shortcut in the training set</summary>

On the eight templates the model never saw, the fraction of scenes for which the predicted latent names the hidden object is **0%**, for each of three seeds (0.000, 0.000 and 0.000). Chance would be one in three. **Answer: a.**

**The mental model.** In this training set, the place of the hidden block predicts its object perfectly, and so does the key. The model can use either, and nothing in training says which.
On the new templates the two disagree, and the model follows the place: it predicts, confidently, the object that this place always showed. That is *worse* than chance, because it is wrong by construction.
Your Part 3 model had no such shortcut, because every place appeared with two different objects, and the held-out templates are the check that would have caught one.
This is the toy version of a shortcut in real data: when two cues agree throughout training, an accuracy measured on more of the same can't tell them apart.

If you chose b, chance (one third) falls just below the 35% edge. A model that guesses would sometimes be right. If you chose d or e, you assumed that a model that can read the key always does.
</details>

<details>
<summary>Reveal - Q4: one target block instead of four</summary>

| run | probe accuracy, each seed | effective rank | feature spread |
| --- | --- | --- | --- |
| four target blocks (your run, and seed 1) | 0.526, 0.538 | 20.9, 22.0 | 0.482, 0.513 |
| one target block | 0.495, 0.497 | 22.4, 21.9 | 0.225, 0.230 |

The mean probe accuracy with one block is **0.496**, against 0.532 with four. **Answer: d.**

**The mental model.** One block gives a quarter of the training signal per picture: the predictor is asked once per picture and not four times, with the same context. Each step teaches less, so after the same number of epochs the encoder is a little behind.
But it is not collapse. The probe is still well above the random encoder's 0.366, and the features still vary (their spread is about half as large). What a single block can't do is change what the task asks of the model, which is the same sort of prediction.

If you chose b, you put the probe near the random encoder (0.366). If you chose e, you expected it to reach at least 0.51. The one-block runs cleared the random encoder by about 13 percentage points, but both fell short of 0.51.
</details>

<details>
<summary>Reveal - Q5: a shallower and a deeper predictor</summary>

| run | predictor depth | probe accuracy, each seed | mean |
| --- | --- | --- | --- |
| A | 1 | 0.525, 0.526 | 0.526 |
| B | 2 (your run) | 0.526, 0.538 | 0.532 |
| C | 4 | 0.527, 0.526 | 0.527 |

**Answer: `A = B = C`.**

**The mental model.** The predictor's job is to carry information from the visible patches to the hidden ones, and in this small world that takes one layer's worth of mixing.
Extra layers add capacity that this task and these 20 epochs don't use, and the three runs sit within the spread between two seeds of one another. The encoder, which is where the representation we probe lives, has the same six layers in all three.

If you ranked deeper above shallower, you applied a rule that is true of encoders and not of this component: a bigger predictor isn't a better representation, and it can even absorb work that the encoder should do.
This result is for a tiny model and a short run, so don't extend it to the released I-JEPA, whose predictor is a separate design choice.
</details>

## What this quiz tested

- **The prediction follows the only visible cue** (Q1). The key swap of Part 3 is a causal result, and it generalises across shifts.
- **How fast the target follows doesn't matter much, over a wide range** (Q2). The control of Part 4 removed both the lag and the shield from the gradient; a lag of ten steps with the shield in place is as good as one of several hundred.
- **Held-out data catches shortcuts** (Q3). When two cues agree in training, only a test where they disagree can tell you which one the model uses.
- **A number can be judged against its control** (Q4). One block is worse than four and far better than a random encoder.
- **Not every knob matters** (Q5). The predictor's depth didn't change what the encoder learned here, and "no effect" is a result too.

## Try it yourself - reproduce one result

Q3 is the cheapest to reproduce: the toy trains in seconds. Train the shortcut model and look at which cue the prediction follows, by swapping the key on one of the *training* templates, where the key and the place disagree after the swap.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

shortcut_train = build_scene_dataset(((0, 0), (1, 1), (2, 2), (0, 3)), 24, seed=0)  # every place always shows the same object
shortcut_model, _ = train_toy(shortcut_train, seed=0)
on_training_templates = evaluate_prediction(shortcut_model, shortcut_train, shortcut_train, key_shift=1)
print(f"training templates, correct context: names the hidden object {on_training_templates.accuracy:.3f}")
print(f"training templates, key swapped:     still the original {on_training_templates.swapped_original:.3f}, the key's object {on_training_templates.swapped_alternate:.3f}")  # does it follow the key or the place?

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">training templates, correct context: names the hidden object 1.000
training templates, key swapped:     still the original 1.000, the key's object 0.000</pre>
</details>

The model follows the place and ignores the key: with the key swapped, the prediction still names the original object for every scene, and the key's object for none. On these templates the key and the place agree during training, so the place is enough, and it is what the model picked up.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

Every number in the reveals above comes from the next cell. It reruns the toy runs of Q1 and Q3, and trains the CIFAR-10 model nine more times (about 13 minutes in all). You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the answers written in the key above are still the ones these runs produce.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    """Which of five intervals a-e the value falls in, for four ascending edges. A value that isn't a number falls in e."""
    return "e" if not np.isfinite(value) else "abcde"[sum(value >= edge for edge in edges)]


# Q1 and Q3 are toy runs, so they are cheap
q1 = evaluate_prediction(toy_model, train_scenes, held_out_scenes, key_shift=2)
print(f"Q1: after the swap (shift 2): names the original {q1.swapped_original:.3f}, the key's object {q1.swapped_alternate:.3f}")
shortcut_templates = ((0, 0), (1, 1), (2, 2), (0, 3))  # every place always shows the same object
shortcut_train = build_scene_dataset(shortcut_templates, 24, seed=0)
new_templates = build_scene_dataset(tuple(tm for tm in ALL_TEMPLATES if tm not in shortcut_templates), 24, seed=50_000)
q3_accuracy = []
for seed in range(3):
    shortcut_model, _ = train_toy(shortcut_train, seed=seed)
    q3_accuracy.append(evaluate_prediction(shortcut_model, shortcut_train, new_templates).accuracy)
    print(f"Q3 seed {seed}: names the hidden object on the eight other templates {q3_accuracy[-1]:.3f}")

# Q2, Q4 and Q5 are CIFAR-10 runs: "your run" is the call you made in Part 4 (seed 0), plus seed 1
key_runs: dict[str, list[list[dict[str, float]]]] = {"your run (depth 2)": [ijepa_history, train_ijepa(cifar, epochs=EPOCHS, seed=1, show_progress=False)[1]]}
quiz_configs = {"EMA 0.9": dict(ema_decay=0.9), "one target block": dict(n_targets=1), "predictor depth 1": dict(predictor_depth=1), "predictor depth 4": dict(predictor_depth=4)}
for name, kwargs in quiz_configs.items():
    key_runs[name] = [train_ijepa(cifar, epochs=EPOCHS, seed=seed, show_progress=False, **kwargs)[1] for seed in (0, 1)]
final = lambda name, key: [history[-1][key] for history in key_runs[name]]
for name in key_runs:
    print(f"{name:<20} probe {np.round(final(name, 'probe'), 3)}   effective rank {np.round(final(name, 'effective_rank'), 1)}   feature spread {np.round(final(name, 'feature_std'), 3)}")

q2_rank = float(np.mean(final("EMA 0.9", "effective_rank")))
q4_probe = float(np.mean(final("one target block", "probe")))
q5_means = {"A": float(np.mean(final("predictor depth 1", "probe"))), "B": float(np.mean(final("your run (depth 2)", "probe"))), "C": float(np.mean(final("predictor depth 4", "probe")))}
print(f"Q2: effective rank with EMA 0.9: {q2_rank:.1f}")
print(f"Q4: probe accuracy with one target block: {q4_probe:.3f}")
print("Q5: mean probe accuracy " + ", ".join(f"{k} {v:.3f}" for k, v in q5_means.items()))
utils.plot_quiz_runs(
    {"your run\n(0.996)": final("your run (depth 2)", "effective_rank"), "EMA 0.9": final("EMA 0.9", "effective_rank")},
    {"Part 3: 8 of 12\ntemplates": [held_out_accuracy for held_out_accuracy in [evaluate_prediction(toy_model, train_scenes, held_out_scenes).accuracy]], "Q3: 4 templates,\nplace = object": q3_accuracy},
    {
        "your run\n(depth 2)": final("your run (depth 2)", "probe"),
        "one target\nblock": final("one target block", "probe"),
        "predictor\ndepth 1": final("predictor depth 1", "probe"),
        "predictor\ndepth 4": final("predictor depth 4", "probe"),
    },
    random_probe,
)

# the written key must still be what these runs produce
assert quiz.questions["Q1a"].key == ("key" if q1.swapped_alternate > 0.8 else "original" if q1.swapped_original > 0.8 else "neither"), "Q1a key has drifted"
assert letter(q1.swapped_alternate, [0.05, 0.20, 0.50, 0.80]) == quiz.questions["Q1b"].key, "Q1b key has drifted"
assert letter(q2_rank, [8, 14, 28, 50]) == quiz.questions["Q2"].key, "Q2 key has drifted"
assert letter(float(np.mean(q3_accuracy)), [0.10, 0.35, 0.65, 0.90]) == quiz.questions["Q3"].key, "Q3 key has drifted"
assert letter(q4_probe, [0.30, 0.40, 0.46, 0.51]) == quiz.questions["Q4"].key, "Q4 key has drifted"
q5_order = Ranking.from_values(q5_means, eps=0.02)
assert q5_order.grade(quiz.questions["Q5"].key_text)[0] == q5_order.out_of, "Q5 key has drifted"
print("The written key matches these runs.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1000">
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

This section shows that the I-JEPA mechanism works as designed on a small scale, and it checks that against controls. It doesn't show:

- **That latent prediction beats pixel reconstruction.** We never trained a masked autoencoder on the same pictures, so there is no pixel-space run to compare with.
  The claim that predicting latents gives better features than predicting pixels is the paper's, at ImageNet scale; here we only show that latent prediction learns features that beat a random encoder and raw pixels.
- **That this is I-JEPA at scale.** The model has about 1.6 million trained parameters and saw 50,000 pictures of 32 x 32 pixels for 20 epochs. The released model is a vision transformer a few hundred times larger, trained on ImageNet at 224 pixels.
  A probe accuracy of 52.6% on CIFAR-10 says that the mechanism learns something real, not how well I-JEPA works.
- **Which half of the control matters.** The joint-target run removes EMA and stop-gradient together, so it can't say which one prevents collapse. Q2 shows that a lag of ten steps does as well as one of several hundred; Bonus question 1 asks about no lag at all.
- **Anything about other readouts.** We read the representation with a linear probe on the average of the patch latents. A nearest-neighbour classifier, a probe on one patch, or fine-tuning might rank the same models differently.
- **Seed-to-seed stability.** The signature figure is one seed per curve. The quiz runs use two seeds and differ by up to about 0.01 in probe accuracy, so differences smaller than that aren't results.
- **That the toy's key reflects real images.** The key is a deliberately easy, exact cue. It lets us prove the predictor reads its context; real pictures have no such cue, and Part 4's controls are weaker evidence than a key swap.

## Questions to try

1. **Pull the compound control apart.** The joint-target run removed EMA and stop-gradient together, so it can't say which one matters. Train a run with `ema_decay=0.0`: the target is a copy of the online encoder one step behind, and takes no gradient.
   Predict first: does the stop-gradient alone prevent the collapse? Then decide which half of the control (the lag, or the shield from the gradient) your result supports, and what run would separate them.
2. **A flat loss.** In the real run the latent loss hardly moves after the first few epochs, while the probe accuracy keeps climbing. Why can a better representation leave the loss where it is? (Think about what the target is made of.) What would you plot to check your answer?
3. **Which diagnostic flags the collapse?** In the toy and in Part 4 alike, the control's feature spread collapsed while its effective rank went *up*. The rank ignores scale and the spread ignores direction, so each can miss a different kind of collapse.
   Can you build one number that flags both, for instance by dividing the spread by the mean feature norm, or by whitening with the real run's statistics? Does it flag the control and not the real run?
4. **Where is the information?** The probe reads the *average* of the 64 patch latents. Fit a probe on the latents of one patch instead, or on the concatenation of all 64. Which part of the picture carries the class?
5. **A probe on the toy.** Fit `linear_probe` on the toy's features, a trained model against an untrained one, to predict the object class of a scene. A world this simple may be easy to read out of random features. Is the trained model any better?
   What does this say about when a probe means something?
6. **Block shape.** The target blocks of one batch share one shape. Draw all four shapes independently (use a list of target tensors rather than a stacked one) and compare. Does it change the probe accuracy?

## How this I-JEPA differs from the released one

The model you trained follows the paper's recipe in its masks, its EMA target and its loss on latents, but it is simplified in ways that are worth knowing about when you read the paper or its code:

- the released code **normalises the targets**: it applies a layer norm (without learned scale) to the target encoder's output before the loss. Our encoder already ends in a layer norm, and the loss compares directions only;
- it uses a **smooth-L1 loss** on the raw latents, not the squared distance between unit vectors;
- it uses fixed **sine-cosine position embeddings** and not learned ones;
- the predictor is **narrower** than the encoder, and the EMA decay is **ramped** from 0.996 towards 1 during training;
- the real model is a ViT-Huge or Large on ImageNet at 224 x 224 pixels, a few hundred times the size and the data of this one.

## Further reading

- Assran et al., [*Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*](https://arxiv.org/abs/2301.08243) (2023), the I-JEPA paper, and its [code](https://github.com/facebookresearch/ijepa).
- LeCun, [*A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf) (2022), the argument that JEPAs are the way to world models.
- Next in this chapter: [14.4] The JEPA Family builds the same pieces for other kinds of data, and the later section on the Platonic Representation Hypothesis (19.3) asks whether the features of models like this one converge.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Photo credits</summary>

The real pictures, 32 × 32 pixels each, are from [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (Krizhevsky, 2009, [*Learning Multiple Layers of Features from Tiny Images*](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf)). The dataset doesn't record who took a picture or under which licence. We enlarged them and laid coloured blocks and a grey mask over them to show the I-JEPA masks.

</details>
'''
