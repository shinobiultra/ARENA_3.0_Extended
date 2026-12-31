# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Keep the Spatial Grid", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Visualise and Match Parts", "icon": "2-circle-fill", "subtitle": "(30%)"},
    {"title": "Find the Norm Artifact", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Ask a Mask Decoder What It Reads", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [12.7] Dense Vision Features: DINO and SAM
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
Here is a photo of an aeroplane, and next to it two small squares cut out of its sky, side by side and enlarged.

<img src="media/two_squares.png" width="800">

*Photos: COCO 13348 (credits at the end of the lesson)*

A vision transformer called DINOv2 cuts the photo into 256 such squares, called **patches**, and turns each patch into one vector
of 768 numbers, a **token**. Nobody told it what an aeroplane is: it learned from photos without any labels.

Now suppose we give you one token and nothing else. Can you tell what the photo shows? Here are three answers, and each has a good reason behind it:

- **Neither square can tell.** A patch token describes its patch, and these two patches are empty sky.
- **Both can tell.** The model has 12 layers of attention, so every patch has had 12 chances to look at the aeroplane.
- **Only one of them can**, although you can hardly tell the two squares apart.

Which one do you believe? Write it down. By the end of Part 3 you'll have measured it on every photo where the question can be asked, and
you'll have tried to talk yourself out of the answer.

On the way you'll build the tools people use to look inside models like this one. We study DINOv2 (small and base) on 1,000 COCO photos, and
then SAM, a model that draws the outline of whatever you click on. Both keep a **grid** of features instead of one summary per
photo, and a great deal of current work, from robotics to medical imaging, builds on such grids. It pays to know what a cell of the grid really holds.

**In this section you will:**

- turn DINOv2's patch tokens into a colour map with PCA, and check with a mask from the wrong photo whether the colours mean anything;
- match patches between a photo and a warped copy, where you know the right answer because you made the warp yourself;
- find patch tokens that are far longer than the others, pair each one with its closest-looking neighbour, and measure what each of the two knows;
- attack your own result with the simplest explanations you can think of;
- click on an object in SAM, swap parts of the photo's features for another photo's, and see which parts the mask depends on.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [12.1] CLIP and SigLIP from Scratch, [0.7] Foundations Toolkit.

Part 2 of [0.7] (PCA) and Part 3 (mutual nearest neighbours) are the tools this section uses most.

**Setup:** about 4 minutes on a GPU, and it uses about 7 GB of its memory. The first run downloads
DINOv2-small (about 0.1 GB), DINOv2-base and DINOv2-base with registers (about 0.35 GB each), SAM-B (about 0.4 GB), and
1,000 COCO photos (about 170 MB, shared with the rest of this chapter).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Keep the Spatial Grid

A vision transformer cuts a photo into patches and gives every patch its own vector, but the models you met in [12.1]
squeeze all of them into one embedding per photo. Here we keep the grid. You'll pull DINOv2's patch features out of the
model, turn them into colours with PCA, and score how well the colours separate an object from its background, against
the same network with its weights left at random.

> ##### Learning Objectives
>
> - Implement patch feature extraction that drops the class token and any register tokens, and keeps the 16 × 16 grid
> - Implement PCA from the covariance matrix, and draw patch features as RGB part maps
> - Measure figure-ground separation of the colours, and compare a trained ViT with an untrained one

### 2️⃣ Visualise and Match Parts

If the colours mean something, the same part should get the same feature in a different photo. You'll test that
exactly, with warps you apply yourself: because you know where every patch of a flipped, cropped or rotated photo came
from, the score needs no human labels. Then you'll match two different buses, which is the version nobody can score
exactly.

> ##### Learning Objectives
>
> - Implement a warp as a map from output cells to source locations, and read off each patch's true partner
> - Implement nearest-neighbour and mutual nearest-neighbour matching, and score them under flip, crop and rotation
> - Compare DINOv2 with an untrained ViT and with raw pixels, on the same axes

### 3️⃣ Find the Norm Artifact

A few patch tokens are far longer than the rest, and they sit on patches where there is nothing to see. You'll find them, and pair each one
with the ordinary patch beside it that looks most like it. Then you'll ask both tokens the question from the introduction, and try to
explain your own answer away.

> ##### Learning Objectives
>
> - Implement an outlier detector for token norms, and measure how common outliers are in two models
> - Implement a matched pair: same photo, same place, same look, and only the norm differs
> - Implement a paired comparison of two linear probes, with an interval for the difference
> - Test rival explanations: token length, amount of training data, and the photo itself

### 4️⃣ Ask a Mask Decoder What It Reads

SAM turns a photo into an embedding once, and then a small decoder turns a point into a mask. You'll prompt it with one
point per COCO photo, score the masks against COCO's, and then replace the embedding inside the object with another
photo's to ask: is what the decoder reads in the object, or somewhere else? And then the other way round: keep the object, and replace all the rest.

> ##### Learning Objectives
>
> - Implement a prompt point, a mask IoU and an embedding replacement
> - Measure how much a mask depends on the embedding inside the object, against a background region of the same shape and against everything else
> - Understand what these replacements can and can't tell you about what the decoder reads

### 🎯 Held-out Quiz

Six questions about runs you haven't seen: a stricter threshold, a bigger rotation, 1,000 mirrored photos, a background averaged into one
token, a blurred SAM embedding, and a PCA borrowed from other photos.

### ☆ Bonus

Metamers, further reading, and what this lesson doesn't show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code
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
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython.display import display
from jaxtyping import Bool, Float, Int
from PIL import Image
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter12_vlm_interpretability"
section = "part7_dense_vision_features"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
for folder in [exercises_dir, root_dir / "infrastructure" / "extension" / "learner"]:
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

import part7_dense_vision_features.tests as tests
import part7_dense_vision_features.utils as utils
import photo_credits

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Keep the Spatial Grid
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The photos

We use the chapter's 1,000 photos from COCO's 2017 validation set (the same ones as [12.2] and [12.5]). Each has one
dominant object, which covers at least 10% of the photo, and COCO outlines it with a polygon. `utils.load_coco` gives you
the photos squashed to 448 × 448 (`coco.images[i]`), the name of the dominant object (`coco.labels[i]`) and its mask
(`coco.masks[i]`, a boolean array of shape 448 × 448). The photos are split once and for all: **fit** (600 photos) is
where we fit PCA and probes, and **test** (400) is where every number comes from.

`utils.to_pixels` turns photos into the tensors DINOv2 reads: 224 × 224, with ImageNet's colour normalisation. DINOv2's
patches are 14 × 14 pixels, so a photo becomes a **16 × 16 grid of patches**.

Every number in this lesson uses all the photos. A few photographers don't allow edited versions of their photos (NoDerivs
licences), and squashing or drawing on a photo is an edit, so the figures leave those photos out. All photographers are
credited at the end of the lesson.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

coco = utils.load_coco()
pixels = utils.to_pixels(coco.images)
fit, test = coco.splits["fit"], coco.splits["test"]
print(f"{len(coco.images)} photos: {len(fit)} to fit, {len(test)} to test; pixel tensor {tuple(pixels.shape)}")
shown = [coco.image_ids.index(i) for i in (285, 785, 1296, 84170, 1993, 2006)]  # six test photos, two of them buses
utils.show_grid(
    [[np.asarray(coco.images[i]) for i in shown], [np.asarray(coco.images[i]) * coco.masks[i][..., None] for i in shown]],
    [coco.labels[i] for i in shown],
    row_labels=["photo", "dominant object"],
)
print(photo_credits.pointer(coco.image_ids[i] for i in shown))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/photos.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 285, 785, 1296, 84170, 1993, 2006 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">1000 photos: 600 to fit, 400 to test; pixel tensor (1000, 3, 224, 224)</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
And here are the two squares from the introduction. Look at them closely: is there anything in either one that says "aeroplane"?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

hero = coco.image_ids.index(13348)
squares = {"square A": (1, 6), "square B": (1, 7)}  # (row, column) on the 16 x 16 grid
utils.show_two_squares(coco.images[hero], squares)
print(photo_credits.pointer([coco.image_ids[hero]]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/two_squares.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 13348 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## DINOv2's patch features

**DINOv2** ([Oquab et al., 2023](https://arxiv.org/abs/2304.07193)) is a vision transformer trained with no labels at
all: it learns by making the features of two different crops of a photo agree. We use the small model
(`facebook/dinov2-small`: 12 layers, 384 dimensions, 22M parameters), which is quick enough to run on every photo
here. Its output is one token per patch plus a **class token**, and the Hugging Face model returns them in one tensor,
class token first: `(batch, 1 + 256, 384)`. Models with **register tokens** (Part 3) put them right after the class token.

To use the tokens as a picture, we drop everything that isn't a patch and fold the 256 patches back into the 16 × 16
grid they came from, row by row.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `patch_features`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write `patch_features(model, pixels, pre_norm=False)`. It runs the model on a batch of photos and returns the patch
tokens as a tensor of shape `(batch, 16, 16, d)`.

- The number of tokens to drop in front of the patches is 1 (the class token) plus `model.config.num_register_tokens`
  if the model has that attribute (`getattr(model.config, "num_register_tokens", 0)`).
- By default, return `last_hidden_state`, the output after the model's final layer norm. With `pre_norm=True`, return
  the last layer's output *before* that norm: call the model with `output_hidden_states=True` and take
  `hidden_states[-1]`. (We need that version in Part 3: the final norm hides what we're looking for.)
- Don't hard-code 16: the number of patches per side is the square root of the number of patch tokens.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def patch_features(model, pixels: Float[Tensor, "batch 3 h w"], pre_norm: bool = False) -> Float[Tensor, "batch grid grid d"]:
    """The patch tokens of a DINOv2 model as a (batch, grid, grid, d) tensor."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    skip = 1 + getattr(model.config, "num_register_tokens", 0)
    out = model(pixel_values=pixels, output_hidden_states=pre_norm)
    tokens = out.hidden_states[-1] if pre_norm else out.last_hidden_state
    patches = tokens[:, skip:]
    side = math.isqrt(patches.shape[1])
    return patches.reshape(len(pixels), side, side, -1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_patch_features(patch_features)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`tokens[:, skip:]` drops the leading tokens, and `.reshape(batch, side, side, -1)` folds the rest into a grid, because
the patches are stored row by row.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

dino = utils.load_dino(utils.DINO_SMALL, device)
untrained = utils.load_dino(utils.DINO_SMALL, device, trained=False)  # the same architecture, weights left at random


@t.no_grad()
def all_features(model, pix: Tensor, pre_norm: bool = False, batch_size: int = 50) -> Tensor:
    """patch_features for many photos, in batches, kept on the CPU."""
    return t.cat([patch_features(model, b.to(device), pre_norm).float().cpu() for b in pix.split(batch_size)])


feats = {"DINOv2": all_features(dino, pixels), "untrained ViT": all_features(untrained, pixels)}
feats["pixels"] = utils.pixel_patches(pixels)
print({name: tuple(f.shape) for name, f in feats.items()})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">{'DINOv2': (1000, 16, 16, 384), 'untrained ViT': (1000, 16, 16, 384), 'pixels': (1000, 16, 16, 588)}</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Something odd

Before we go on, point your new function at the aeroplane. We use the next bigger model, `dinov2-base`, and draw one number for each patch: the **length** (norm) of its token, just before
the model's final layer norm.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

base = utils.load_dino(utils.DINO_BASE, device)
hero_tokens = all_features(base, pixels[[hero]], pre_norm=True)[0]  # (16, 16, 768)
hero_norms = hero_tokens.norm(dim=-1)
utils.show_norm_map(coco.images[hero], hero_norms, squares)
print(f"Token lengths: square A {hero_norms[squares['square A']]:.0f}, square B {hero_norms[squares['square B']]:.0f}, median of the photo {hero_norms.median():.0f}")
print(photo_credits.pointer([coco.image_ids[hero]]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/odd_token.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 13348 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Token lengths: square A 229, square B 43, median of the photo 54
Photos: COCO 13348 (credits at the end of the lesson)</pre>

</details>

One token sticks out, and it isn't on the aeroplane. It sits in the sky, on square A, where there is nothing to see. Square B, right next to it, is perfectly
ordinary. Write down a guess: what could the model be doing there?
We need a few tools before we can find out. We'll come back to this token in Part 3.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The control is an **untrained ViT**: the same architecture, with its weights left at their random initial values. It
still has convolutions, attention and positional embeddings, so it can tell nearby patches apart and keep their
layout. Anything DINOv2 shows that this doesn't was learned. We also keep **raw pixels**: each 14 × 14 × 3 patch of the
photo, flattened to 588 numbers, as a model-free control for Part 2.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## PCA: patch features as colours

Each patch is a point in a 384-dimensional space. We can't draw that, but we can draw its **three biggest directions
of variation**. PCA finds them: centre the cloud of points, compute its covariance matrix, and take the eigenvectors with
the largest eigenvalues. Projecting a patch onto three of them gives three numbers, which we use as red, green and blue.
Patches with similar features get similar colours. (Go deeper: [0.7] Part 2 builds PCA from the same pieces.)

The point cloud we fit on is every patch of the 600 *fit* photos. We then use the same three directions on every photo,
so a colour means the same thing in all of them.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `fit_pca` and `project_pca`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`fit_pca(x, k)` takes `x` of shape `(n, d)` and returns the mean `(d,)` and the top `k` principal directions
`(k, d)`, as unit vectors, the one with the most variance first. Use the eigendecomposition of the covariance matrix.
`project_pca(x, mean, components)` returns the coordinates `(x - mean) @ components.T`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fit_pca(x: Float[Tensor, "n d"], k: int = 3) -> tuple[Float[Tensor, "d"], Float[Tensor, "k d"]]:
    """Mean and top-k principal directions of the rows of x."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mean = x.mean(0)
    centred = x - mean
    cov = centred.T @ centred / (len(x) - 1)
    eigenvalues, eigenvectors = t.linalg.eigh(cov)  # ascending
    return mean, eigenvectors[:, -k:].flip(-1).T.contiguous()
    # END SOLUTION


def project_pca(x: Float[Tensor, "n d"], mean: Float[Tensor, "d"], components: Float[Tensor, "k d"]) -> Float[Tensor, "n k"]:
    """Coordinates of the rows of x along the principal directions."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (x - mean) @ components.T
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_pca(fit_pca, project_pca)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.linalg.eigh` returns eigenvalues in ascending order, so the top `k` directions are the last `k` columns of the
eigenvector matrix, in reverse. The directions are the columns; the function returns them as rows.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now fit one PCA per kind of feature on the fit photos, project the test photos, and draw the first three components as
red, green and blue. (`utils.pca_rgb` stretches each component to the range 0 to 1 using one set of limits for all the
photos, so colours stay comparable across rows.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pcas = {}
for name, f in feats.items():
    flat = f[fit].reshape(-1, f.shape[-1])
    pcas[name] = fit_pca(flat, 3)
proj = {name: project_pca(f[test].reshape(-1, f.shape[-1]), *pcas[name]).view(len(test), 16, 16, 3) for name, f in feats.items()}

rows = [[np.asarray(coco.images[i]) for i in shown]]
for name in ["DINOv2", "untrained ViT", "pixels"]:
    maps = utils.pca_rgb(proj[name])
    rows.append([maps[test.tolist().index(i)] for i in shown])  # `proj` holds the test photos only
utils.show_grid(rows, [coco.labels[i] for i in shown], row_labels=["photo", "DINOv2", "untrained ViT", "pixels"],
                suptitle="First three PCA components of the patch features, as RGB")
print(photo_credits.pointer(coco.image_ids[i] for i in shown))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/pca_maps.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 285, 785, 1296, 84170, 1993, 2006 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Each row is the first three PCA components of the patch features, drawn as red, green and blue. In the DINOv2 row the bear, the skier and the buses stand out
as one patch of colour, and the two buses get nearly the same olive green although one is purple and the other black. It isn't perfect: you can hardly find the bed. And look at the backgrounds. They are
bluish at the top and pink at the bottom in several photos, so the three colours say something about *height in the photo* too, not only about things.

The untrained ViT's colours follow the photo's own brightness and colour, because that's about all it has to go on. The pixel row is the plain version of that.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `figure_ground_accuracy`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Pictures can flatter. To put a number on "the colours pick out the object", use COCO's mask. `figure_ground_accuracy(proj, mask)`
takes the projected patches of one photo, `proj` of shape `(n, k)`, and a boolean `mask` of shape `(n,)` that is true
for the patches that lie on the object. It places a centroid at the mean of the object patches and another at the mean
of the background patches, calls every patch whichever centroid is closer, and returns the **balanced accuracy**: the
mean of the share of object patches called object and the share of background patches called background. (Balanced,
because an object that covers a fifth of the photo would otherwise let "always background" score 80%.)

`utils.mask_to_grid` gives us the mask on the patch grid: it marks the patches that the object covers by at least half.

A coin scores 0.5, but a coin is the wrong thing to compare with. The two centroids are computed from the same patches that
they are then scored on, so they can always find *some* difference. The fair control is a mask that has nothing to do with the photo.
We'll use two: the **mask of another photo** (an object-shaped blob in the wrong place), and the photo's own mask with its patches
**shuffled**. Each gets its own centroids, exactly like the real mask.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def figure_ground_accuracy(proj: Float[Tensor, "n k"], mask: Bool[Tensor, "n"]) -> Float[Tensor, ""]:
    """Balanced accuracy of nearest-centroid object/background classification of the rows of proj."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    c_obj, c_bg = proj[mask].mean(0), proj[~mask].mean(0)
    called_obj = (proj - c_obj).norm(dim=-1) < (proj - c_bg).norm(dim=-1)
    return 0.5 * (called_obj[mask].float().mean() + (~called_obj)[~mask].float().mean())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_figure_ground_accuracy(figure_ground_accuracy)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

grid_masks = t.from_numpy(np.stack([utils.mask_to_grid(m) for m in coco.masks]))  # (1000, 16, 16)
test_masks = grid_masks[test].view(len(test), -1)


def mean_figure_ground(projection: Tensor, masks: Tensor) -> float:
    scores = [figure_ground_accuracy(p.reshape(-1, p.shape[-1]), m) for p, m in zip(projection, masks) if m.any() and not m.all()]
    return t.stack(scores).mean().item()


shuffle = t.randperm(256, generator=t.Generator().manual_seed(0))
fg_masks = {"own mask": test_masks, "another photo's mask": test_masks.roll(1, 0), "shuffled mask": test_masks[:, shuffle]}
fg_table = pd.DataFrame({kind: {name: mean_figure_ground(proj[name], m) for name in feats} for kind, m in fg_masks.items()})
fg = fg_table["own mask"].to_dict()
print("Figure-ground balanced accuracy of the first three PCA components:")
print(fg_table.round(3).to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Figure-ground balanced accuracy of the first three PCA components:
               own mask  another photo's mask  shuffled mask
DINOv2            0.881                 0.721          0.540
untrained ViT     0.717                 0.620          0.532
pixels            0.720                 0.619          0.533</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Look at the last column first. The score fits its two average colours on the very photo it scores, so even a meaningless mask gets a little more than 0.5: here 0.53 to 0.54.

Now the middle column, which is the surprise. A mask from *another photo* gets 0.72 with DINOv2, as much as raw pixels get with the right mask. It knows nothing about this photo. But objects tend to sit
near the middle, and DINOv2's colours change smoothly over the photo, so any blob near the middle picks something up. A score of 0.88 sounds like a long way from 0.5. The fair distance is the one to 0.72.

That distance is still there, and it's larger for DINOv2 (0.88 against 0.72) than for the untrained ViT (0.72 against 0.62) and for pixels (0.72 against 0.62). So training did add something about the object itself. It is
just less than the first column suggests.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A ViT's patch tokens, folded back into a 16 × 16 grid, are a dense feature map. `patch_features` drops the class token and the registers.
- PCA turns that map into colours: the first three components of DINOv2's patches separate objects from background with balanced accuracy 0.88, against 0.72 for
  an untrained ViT with the same architecture and 0.72 for raw pixels.
- A mask from the wrong photo already gets 0.72 with DINOv2. Part of a good score is only "objects sit near the middle", and you see that part only if you measure it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Visualise and Match Parts
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Warps with a known answer

If the same colour means the same part, then the part should keep its colour when we move the photo around. The test is
only as good as our knowledge of where each patch went, so we only use warps we can compute exactly. We define a warp as a
**map from output to source**: for each cell of the warped photo's grid, the location in the original photo that it shows.
Locations are `(x, y)` pairs in $[0, 1]^2$, with `(0, 0)` the top-left corner, and the cell in row `r`, column `c` of an
`n × n` grid has its centre at $((c + \tfrac12)/n,\ (r + \tfrac12)/n)$.

It is easiest to turn and mirror around the middle of the photo. So take the output cell's centre and subtract the middle:
$q = (q_x, q_y) = (x - \tfrac12,\ y - \tfrac12)$. Then the source is

$$
\text{source} = (\tfrac12, \tfrac12) + \text{crop} \cdot R(\text{angle}) \cdot F(q), \qquad
F(q) = (-q_x, q_y)\ \text{if flipped, else } (q_x, q_y), \qquad
R(\theta) = \begin{pmatrix}\cos\theta & -\sin\theta \\ \sin\theta & \cos\theta\end{pmatrix}.
$$

`crop = 1` shows the whole photo and `crop = 0.5` zooms in on its central half. A source outside $[0, 1]^2$ is a cell
that shows nothing from the photo (a rotated photo has empty corners), and we leave those cells out of every score.

The same map builds the warped photo, by looking up each output pixel in the source (`F.grid_sample`), and gives the true
partner of each warped patch. Because both come from one function, the answer can't be off by a pixel.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `warp_map` and `true_patches`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`warp_map(flip, crop, angle, n)` returns a tensor of shape `(n, n, 2)`: for the output cell in row `r`, column `c`, the
`(x, y)` location of its source, using the formula above (`angle` is in degrees). Flip first, then rotate, then crop.

`true_patches(xy, n)` takes such a map for an `n × n` grid and returns two tensors of length `n * n` (row-major): the
index `row * n + col` of the source patch that contains each location, and a boolean saying whether the location is
inside the photo at all.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def warp_map(flip: bool, crop: float, angle: float, n: int = 16) -> Float[Tensor, "n n 2"]:
    """For each cell of an n x n output grid, the (x, y) location in the source photo that it shows."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    c = (t.arange(n) + 0.5) / n - 0.5
    y, x = t.meshgrid(c, c, indexing="ij")
    if flip:
        x = -x
    a = math.radians(angle)
    rx = math.cos(a) * x - math.sin(a) * y
    ry = math.sin(a) * x + math.cos(a) * y
    return 0.5 + crop * t.stack([rx, ry], dim=-1)
    # END SOLUTION


def true_patches(xy: Float[Tensor, "n n 2"], n: int = 16) -> tuple[Int[Tensor, "cells"], Bool[Tensor, "cells"]]:
    """The source patch (flattened row-major index) of each output cell, and whether the cell shows the photo at all."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x, y = xy[..., 0].reshape(-1), xy[..., 1].reshape(-1)
    valid = (x >= 0) & (x < 1) & (y >= 0) & (y < 1)
    col = (x * n).floor().clamp(0, n - 1).long()
    row = (y * n).floor().clamp(0, n - 1).long()
    return row * n + col, valid
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_warp_map(warp_map)
    tests.test_true_patches(true_patches, warp_map)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.meshgrid(c, c, indexing="ij")` gives `(y, x)` grids where `y` changes down the rows and `x` along the columns. The
source patch of a location `(x, y)` is the cell containing it: `floor(x * n)` is its column and `floor(y * n)` its row.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is `warp_pair`, which warps a batch of photo tensors with the map you wrote, and the three warps we'll score. Look at
what they do to one photo before trusting them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def warp_pair(pix: Tensor, flip: bool = False, crop: float = 1.0, angle: float = 0.0) -> Tensor:
    """Warp a batch of photo tensors (b, 3, h, w) with `warp_map`; cells with no source are filled with the mean colour."""
    xy = warp_map(flip, crop, angle, n=pix.shape[-1])
    grid = (xy * 2 - 1).expand(len(pix), -1, -1, -1)
    return F.grid_sample(pix, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


WARPS = {"flip": dict(flip=True), "crop 0.7": dict(crop=0.7), "rotate 15°": dict(angle=15.0)}
i0 = int(test[0])
views = [pixels[i0 : i0 + 1]] + [warp_pair(pixels[i0 : i0 + 1], **kw) for kw in WARPS.values()]
mean_t, std_t = t.tensor(utils.IMAGENET_MEAN).view(3, 1, 1), t.tensor(utils.IMAGENET_STD).view(3, 1, 1)
utils.show_grid([[(v[0] * std_t + mean_t).clamp(0, 1).permute(1, 2, 0).numpy() for v in views]], ["original", *WARPS], scale=2.6)
print(photo_credits.pointer([coco.image_ids[i0]]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/warps.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 285 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Nearest-neighbour matching

To find where a warped patch went, compare its feature with every patch of the original photo, and take the most similar
one. "Similar" means **cosine similarity**, the angle between the two feature vectors, which ignores how long they are.
(Go deeper: [0.7] Part 3 builds mutual k-NN.)

There is a stricter version. A **mutual** match is one where the patch's best match also has that patch as *its* best
match, looking back the other way. Patches with no clear partner (sky, say, or a blank wall) tend to point at some patch
that prefers a different one, so the mutual filter drops them. It buys accuracy at the price of coverage, and we'll
report both.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `cosine_matches` and `mutual_matches`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`cosine_matches(a, b)` takes features `a` of shape `(na, d)` and `b` of shape `(nb, d)` and returns, for each row of `a`,
the index of the row of `b` with the highest cosine similarity and that similarity. `mutual_matches(a, b)` returns the
same indices and a boolean for each row of `a`: is the best match of `b[idx]`, among the rows of `a`, that row itself?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def cosine_matches(a: Float[Tensor, "na d"], b: Float[Tensor, "nb d"]) -> tuple[Int[Tensor, "na"], Float[Tensor, "na"]]:
    """For each row of a: the index of its most cosine-similar row of b, and the similarity."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    sim = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T
    best = sim.max(dim=1)
    return best.indices, best.values
    # END SOLUTION


def mutual_matches(a: Float[Tensor, "na d"], b: Float[Tensor, "nb d"]) -> tuple[Int[Tensor, "na"], Bool[Tensor, "na"]]:
    """cosine_matches(a, b), and for each row of a whether its match also picks it back."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    sim = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T
    forward = sim.argmax(dim=1)  # (na,)
    backward = sim.argmax(dim=0)  # (nb,)
    return forward, backward[forward] == t.arange(len(a), device=a.device)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_cosine_matches(cosine_matches)
    tests.test_mutual_matches(mutual_matches)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Normalise the rows, and the cosine similarities are one matrix product. `argmax(dim=1)` gives each row of `a`'s best
match, and `argmax(dim=0)` each row of `b`'s best match. The match of `a_i` is mutual when `backward[forward[i]] == i`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `correspondence_accuracy`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Now the score. For one photo, `feat_warped` holds the features of the 256 warped patches, `feat_orig` those of the
original photo's 256 patches, and `truth` and `valid` come from `true_patches`. A warped patch is **correct** if the
original patch it matches lies within `tol` cells of its true partner (a Chebyshev distance on the grid, so the eight
neighbours count at `tol=1`: a crop resamples the photo, and a patch can't be expected to land on one exact cell).

Return `(accuracy, coverage)`: the share of scored patches that are correct, and the share of *all* `n * n` patches
that were scored. Score a patch if it is valid and, with `mutual=True`, if its match is mutual.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def correspondence_accuracy(
    feat_warped: Float[Tensor, "cells d"],
    feat_orig: Float[Tensor, "cells d"],
    truth: Int[Tensor, "cells"],
    valid: Bool[Tensor, "cells"],
    n: int = 16,
    tol: int = 1,
    mutual: bool = False,
) -> tuple[Float[Tensor, ""], Float[Tensor, ""]]:
    """(accuracy, coverage) of matching each warped patch to its true partner in the original photo."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    idx, is_mutual = mutual_matches(feat_warped, feat_orig)
    keep = valid & is_mutual if mutual else valid
    distance = t.maximum((idx // n - truth // n).abs(), (idx % n - truth % n).abs())
    hit = distance <= tol
    accuracy = hit[keep].float().mean() if keep.any() else t.tensor(0.0)
    return accuracy, keep.float().mean()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_correspondence_accuracy(correspondence_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The grid row of patch `k` is `k // n` and its column is `k % n`. `hit[keep].float().mean()` is the accuracy over the scored
patches only.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** after a horizontal flip, what share of patches will find their true partner (within one
cell) for DINOv2, for the untrained ViT, and for raw pixels? Which of the three do you expect to fail?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_PHOTOS = 200
eval_ids = test[:N_PHOTOS]


def warp_scores(model, pix: Tensor, warp: dict, mutual: bool = False, pixel_features: bool = False) -> tuple[float, float]:
    """Mean (accuracy, coverage) over the photos in `pix` of matching warped patches to their sources."""
    warped = warp_pair(pix, **warp)
    truth, valid = true_patches(warp_map(warp.get("flip", False), warp.get("crop", 1.0), warp.get("angle", 0.0), 16), 16)
    if pixel_features:
        f_orig, f_warp = utils.pixel_patches(pix), utils.pixel_patches(warped)
    else:
        f_orig, f_warp = all_features(model, pix), all_features(model, warped)
    scores = [correspondence_accuracy(w.reshape(256, -1), o.reshape(256, -1), truth, valid, 16, 1, mutual) for w, o in zip(f_warp, f_orig)]
    return t.stack([s[0] for s in scores]).mean().item(), t.stack([s[1] for s in scores]).mean().item()


MODELS = {"DINOv2": dino, "untrained ViT": untrained, "pixels": None}
pix_eval = pixels[eval_ids]
acc = {}
for wname, warp in WARPS.items():
    for mname, model in MODELS.items():
        acc[mname, wname] = warp_scores(model, pix_eval, warp, pixel_features=model is None)
table = pd.DataFrame({w: {m: acc[m, w][0] for m in MODELS} for w in WARPS})


def same_cell_guess(flip: bool = False, crop: float = 1.0, angle: float = 0.0) -> float:
    """The control that uses no features at all: guess that every patch stayed in its own cell."""
    truth, valid = true_patches(warp_map(flip, crop, angle, 16), 16)
    own = t.arange(256)
    near = t.maximum((own // 16 - truth // 16).abs(), (own % 16 - truth % 16).abs()) <= 1
    return ((near & valid).sum() / valid.sum()).item()


table.loc["same cell (no features)"] = [same_cell_guess(**w) for w in WARPS.values()]
print(f"Correspondence accuracy (within one cell) over {N_PHOTOS} test photos:")
print(table.round(3).to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Correspondence accuracy (within one cell) over 200 test photos:
                          flip  crop 0.7  rotate 15°
DINOv2                   0.792     0.768       0.772
untrained ViT            0.407     0.323       0.354
pixels                   0.361     0.303       0.321
same cell (no features)  0.125     0.391       0.552</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

A patch counts as correct when its best match is within one cell of its true partner. DINOv2 gets 79% after a flip, 77% after a 0.7 crop and
77% after a 15° rotation. The untrained ViT gets 41%, 32% and 35%, and raw pixels 36%, 30% and 32%.

The last row of the table is a control that uses no features at all: guess that every patch stayed in its own cell.
It scores 12% after a flip (a flip moves almost every patch), but 39% after a crop and 55% after a 15° rotation, because near the middle of the photo those
warps move a patch by less than a cell, so "within one cell" forgives doing nothing.
Read the other rows against it.
The untrained ViT and raw pixels are *below* the do-nothing guess for the crop and the rotation: their matches are worse than assuming nothing moved.
DINOv2 is above it in all three, by 22 points for the rotation, and well above for the flip.
Its patches are matched by what they show, and what they show moves with the object.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Mutual matches

The table keeps every valid patch, including patches of sky or wall that have no distinctive partner, and a wrong guess there
costs as much as a wrong guess on an eye. Keeping only **mutual** matches (a patch and its match pick each other) trades coverage
for accuracy. Run it for all three feature types and read both numbers: how accurate the surviving matches are, and how
many patches survive.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

mutual_table = {}
for mname, model in MODELS.items():
    for wname, warp in WARPS.items():
        a_, c_ = warp_scores(model, pix_eval, warp, mutual=True, pixel_features=model is None)
        mutual_table[mname, wname] = (a_, c_)
rows = {m: {**{f"{w} acc": mutual_table[m, w][0] for w in WARPS}, **{f"{w} kept": mutual_table[m, w][1] for w in WARPS}} for m in MODELS}
print("Mutual matches only: accuracy and the share of patches kept")
print(pd.DataFrame(rows).T.round(3).to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Mutual matches only: accuracy and the share of patches kept
               flip acc  crop 0.7 acc  rotate 15° acc  flip kept  crop 0.7 kept  rotate 15° kept
DINOv2            0.900         0.818           0.885      0.748          0.435            0.488
untrained ViT     0.722         0.561           0.623      0.335          0.222            0.256
pixels            0.751         0.595           0.645      0.309          0.214            0.218</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Keeping only mutual matches raises every model's accuracy on the patches it keeps: DINOv2's goes from 79% to 90% after a flip, the untrained ViT's from 41% to 72%. And it drops the share it keeps: 75% of
patches for DINOv2 after a flip, but only 34% for the untrained ViT and 31% for pixels. DINOv2 has far more patches that find each other. Under a crop the kept share falls for all three
(44% for DINOv2), because a crop changes the scale of everything the patches see.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Two different buses

A flip tests a part against itself. The harder, more interesting case is two *different* objects of the same kind. Nobody
can say exactly which patch of one bus is the "same" as a patch of another, but COCO's masks let us ask a weaker thing we
can score: if we take a patch on bus A and find its best match in photo B, does it land on bus B (and not the street)? We use the kind of object with the most test photos, and we can look at the matches themselves.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def object_matches(f_a: Tensor, f_b: Tensor, mask_a: Tensor, mask_b: Tensor, mutual: bool = True) -> tuple[Tensor, Tensor, float]:
    """Match the object patches of photo A into photo B. Returns the matched cells (in A and B) and the share of
    matches that land on the object in B."""
    src = t.where(mask_a)[0]
    idx, is_mutual = mutual_matches(f_a.reshape(256, -1)[src], f_b.reshape(256, -1))
    keep = is_mutual if mutual else t.ones_like(is_mutual)
    return src[keep], idx[keep], mask_b[idx[keep]].float().mean().item() if keep.any() else float("nan")


label = max(set(coco.labels), key=lambda c: len(coco.by_label(c)))
a_id, b_id = [coco.image_ids.index(i) for i in (2006, 84170)]  # two of the test photos' buses
buses = coco.by_label(label)[:20]
pair_scores = {}
for mname, f in feats.items():
    vals = []
    for i in buses:
        for j in buses:
            if i != j:
                vals.append(object_matches(f[i], f[j], grid_masks[i].view(-1), grid_masks[j].view(-1))[2])
    pair_scores[mname] = np.nanmean(vals)
print(f"Share of mutual matches from a {label}'s patches that land on another {label}, over all pairs of {len(buses)} test photos:")
for mname, v in pair_scores.items():
    print(f"  {mname:>14}: {v:.3f}")
print(f"  {'random patch':>14}: {grid_masks[buses].float().mean():.3f}   (the share of these photos that their {label} covers)")
src, dst, _ = object_matches(feats["DINOv2"][a_id], feats["DINOv2"][b_id], grid_masks[a_id].view(-1), grid_masks[b_id].view(-1))
utils.show_matches(coco.images[a_id], coco.images[b_id], src, dst, title=f"DINOv2: mutual matches between two {label} photos")
print(photo_credits.pointer([coco.image_ids[a_id], coco.image_ids[b_id]]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dog_matches.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 2006, 84170 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Share of mutual matches from a bus's patches that land on another bus, over all pairs of 20 test photos:
          DINOv2: 0.823
   untrained ViT: 0.488
          pixels: 0.457
    random patch: 0.378   (the share of these photos that their bus covers)
Photos: COCO 2006, 84170 (credits at the end of the lesson)</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

For two different buses nobody knows the exact answer, but the masks set a limit: a match that misses the other bus is certainly wrong. Of the mutual matches from a bus's
patches, 82% land on the other bus for DINOv2, against 49% for the untrained ViT and 46% for pixels. A patch picked at random lands there 38% of the time, because these buses fill much of their photos.

The limit works in one direction only. A match from a wheel to a windscreen counts as a hit here, so 82% is the most that DINOv2 can have got right, not what it
did get right. In the figure you can check the parts by eye.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Pick a patch on one photo (`query_cell`, a `(row, column)` pair on the 16 × 16 grid) and see which patches of another photo
look most like it. Move the query onto an eye, a wheel, a leaf, the sky, then change `query_photo` and `other_photo` to
photos of other objects. Where does the heat map light up, and where does it fail?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

query_photo, other_photo = a_id, b_id  # try other photos: any two indices into coco.images
query_cell = (7, 11)  # (row, column) of the patch to follow, on a 16 x 16 grid: here the windscreen
sims = F.normalize(feats["DINOv2"][other_photo].reshape(256, -1), dim=-1) @ F.normalize(feats["DINOv2"][query_photo][query_cell], dim=-1)
utils.show_query(coco.images[query_photo], coco.images[other_photo], query_cell, sims.view(16, 16))
print(photo_credits.pointer([coco.image_ids[query_photo], coco.image_ids[other_photo]]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/query_patch.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 2006, 84170 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- A warp can be written as a map from output cells to source locations, so the true partner of every patch is known exactly. That gives a correspondence test with no human labels.
- DINOv2 finds a patch's partner 79% of the time after a flip, 77% after a crop and 77% after a 15° rotation, against 41%, 32% and 35% for the untrained ViT,
  36%, 30% and 32% for pixels, and 12%, 39% and 55% for guessing that nothing moved.
- Mutual matches are more accurate and cover fewer patches. Between two different buses, 82% of DINOv2's mutual matches land on the other bus (38% by luck).
  Whether they land on the right *part* of it, this score can't say.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Find the Norm Artifact
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In Part 1 one patch of empty sky had a token about four times as long as the tokens around it. Is that a fluke of one photo? And if the
model does it on purpose, what is such a token for?

From here on we use `dinov2-base` (86M parameters). (We looked for such tokens in `dinov2-small` too, in 200 of these photos, and found none.) We also load a second model of the same size,
`dinov2-with-registers-base`. It was trained with four extra tokens that belong to no patch, called **registers**. We'll see at the end of this part why somebody
thought that was a good idea.

One detail matters: look at the tokens *before* the model's final layer norm (`pre_norm=True`). That norm rescales every token to about the same length,
so after it there is nothing left to find.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `norm_outliers`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

`norm_outliers(tokens, factor=2.5)` takes patch tokens of shape `(batch, grid, grid, d)` and returns a boolean tensor of shape
`(batch, grid, grid)`: true where a token's norm is more than `factor` times the **median norm of the tokens in its own
photo**. (The median, not the mean: a few giants would drag the mean up and hide themselves.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def norm_outliers(tokens: Float[Tensor, "batch grid grid d"], factor: float = 2.5) -> Bool[Tensor, "batch grid grid"]:
    """True where a patch token's norm exceeds `factor` times its photo's median patch norm."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    norms = tokens.norm(dim=-1)
    median = norms.flatten(1).median(dim=1).values.view(-1, 1, 1)
    return norms > factor * median
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_norm_outliers(norm_outliers)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

base_reg = utils.load_dino(utils.DINO_BASE_REG, device)
raw = {"dinov2-base": all_features(base, pixels, pre_norm=True), "dinov2-base + registers": all_features(base_reg, pixels, pre_norm=True)}
with t.no_grad():
    registers = t.cat([utils.register_features(base_reg, b.to(device)).float().cpu() for b in pixels.split(50)])
print({k: tuple(v.shape) for k, v in raw.items()}, "registers:", tuple(registers.shape))

outliers = {name: norm_outliers(tok) for name, tok in raw.items()}
ratios = {name: utils.norm_ratio(tok) for name, tok in raw.items()}  # each token's norm / its photo's median norm
for name, out in outliers.items():
    print(f"{name:>24}: the largest token is {ratios[name].max():.1f} x its photo's median; {out.float().mean():.2%} of the tokens are outliers, "
          f"in {out.flatten(1).any(1).float().mean():.0%} of the photos")

norm_ids = utils.show_norms(coco.images, raw, outliers, grid_masks, n_photos=4)
print(photo_credits.pointer(coco.image_ids[i] for i in norm_ids))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/norm_maps.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 161820, 248810, 154339, 522940 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">{'dinov2-base': (1000, 16, 16, 768), 'dinov2-base + registers': (1000, 16, 16, 768)} registers: (1000, 4, 768)
             dinov2-base: the largest token is 4.8 x its photo's median; 0.26% of the tokens are outliers, in 62% of the photos
 dinov2-base + registers: the largest token is 1.6 x its photo's median; 0.00% of the tokens are outliers, in 0% of the photos
Photos: COCO 161820, 248810, 154339, 522940 (credits at the end of the lesson)</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

Each column is a photo, and the red circles are the tokens your detector flags. The colours show each token's norm, divided by the photo's median norm. The histogram counts
all 256,000 patch tokens, on a log scale. `dinov2-base` has two bumps: ordinary tokens around 1, and a second group around 4. The registers model has only the first bump.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
From here on we call these outliers **giants**. That is our own word. The papers say outlier tokens, high-norm tokens or artifacts.

**Make a prediction first:** we now count, for each of the 256 cells of the grid, how many of the 1,000 photos have a giant in exactly that cell. What will the map look like?
Spread evenly? Dense at the top, where photos have their sky? Or something else?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

giants = outliers["dinov2-base"]
places = giants.sum(0)  # (16, 16): in how many photos is this cell a giant?
popular = places.flatten().sort(descending=True).values
print(f"{int(giants.sum())} giants in 1,000 photos. The 20 most popular of the 256 cells hold {popular[:20].sum() / popular.sum():.0%} of them.")
print(f"On the dominant object: {grid_masks[giants].float().mean():.0%} of the giants, but {grid_masks.float().mean():.0%} of all patches.")
texture = feats["pixels"].view(1000, 16, 16, 3, -1).std(-1).mean(-1)  # how much the pixels inside a patch vary
print(f"Contrast inside the patch (standard deviation of its pixels), median: {texture[giants].median():.2f} for giants, {texture.median():.2f} for all patches.")
utils.show_places(places)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/giant_places.png" width="480">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">675 giants in 1,000 photos. The 20 most popular of the 256 cells hold 70% of them.
On the dominant object: 10% of the giants, but 29% of all patches.
Contrast inside the patch (standard deviation of its pixels), median: 0.07 for giants, 0.38 for all patches.</pre>

</details>

<details>
<summary>Answer - what does the map say?</summary>

It isn't even, and it isn't simply "the sky" either. A handful of cells are used again and again, in photos that have nothing to do with each other. One cell
in the top row is a giant in 91 of the 1,000 photos, and the cells beside it almost never are. The model seems to have favourite places, and it prefers them when the patch there is plain:
giants sit on patches with little contrast, and rarely on the object.

This matters for everything that follows. If you compare giants with patches from just anywhere, you also compare different places, different photos and different contents. A fair
comparison has to hold all of that fixed.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A matched pair

What does a giant know? To find out, we need something to compare it with, and the comparison is where this experiment is won or lost. Our partner for each giant is
its **twin**, the ordinary patch next to it that looks most like it. Same photo, same corner of the photo, nearly the same pixels. Only the norm is different.

We also want both patches to be **clean**: not a single pixel of the object may lie in them. `coco.clean` marks the patches that contain no pixel of *any* object of the
photo's class. (If the photo shows two aeroplanes, both count.) So whatever a clean token knows about the aeroplane, it must have got through attention.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `find_pair`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

`find_pair` works on one photo. It gets

- `ratio`, shape `(grid, grid)`: each token's norm divided by the photo's median norm;
- `patches`, shape `(grid, grid, p)`: the pixels of each patch;
- `clean`, shape `(grid, grid)`: true where the patch has no pixel of the object.

It returns two cells, `(row, column)` of the giant and `(row, column)` of its twin:

- the **giant** is the clean cell with the largest ratio, and the ratio must be above `factor`;
- the **twin** is one of the giant's neighbours (up to eight, diagonal ones included). It must be clean, its ratio must be below `ordinary`, and among those it is
  the one whose pixels are closest to the giant's (smallest sum of squared differences).

If the photo has no such pair, return `None`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def find_pair(
    ratio: Float[Tensor, "grid grid"],
    patches: Float[Tensor, "grid grid p"],
    clean: Bool[Tensor, "grid grid"],
    factor: float = 2.5,
    ordinary: float = 1.5,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """The photo's largest clean giant and the clean, ordinary neighbour that looks most like it, as (row, col) cells."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    side = len(ratio)
    giants = t.where(clean & (ratio > factor), ratio, 0.0)
    if giants.max() == 0:
        return None
    row, col = divmod(int(giants.argmax()), side)
    near = [(r, c) for r in range(max(row - 1, 0), min(row + 2, side)) for c in range(max(col - 1, 0), min(col + 2, side))]
    near = [(r, c) for r, c in near if clean[r, c] and ratio[r, c] < ordinary]  # this drops the giant itself too
    if not near:
        return None
    twin = min(near, key=lambda cell: (patches[cell] - patches[row, col]).square().sum().item())
    return (row, col), twin
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_find_pair(find_pair)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`divmod(k, side)` turns the position in a flattened grid into a row and a column. What happens to the neighbours of a cell in the first row, or in the last column?
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

is_clean = t.from_numpy(coco.clean)
found = {i: find_pair(ratios["dinov2-base"][i], feats["pixels"][i], is_clean[i]) for i in range(len(pixels))}
found = {i: pair for i, pair in found.items() if pair is not None}
photos = t.tensor(list(found))  # the photos that have a pair
giant_at = t.tensor([pair[0] for pair in found.values()])  # (row, column) of each giant
twin_at = t.tensor([pair[1] for pair in found.values()])

tok = raw["dinov2-base"]
x_giant, x_twin = tok[photos, giant_at[:, 0], giant_at[:, 1]], tok[photos, twin_at[:, 0], twin_at[:, 1]]
train_images = t.zeros(len(pixels), dtype=t.bool)
train_images[fit] = True
is_fit = train_images[photos]
print(f"{len(photos)} photos have a pair: {int(is_fit.sum())} fit photos and {int((~is_fit).sum())} test photos")

look = feats["pixels"]
apart = lambda a, b: (a - b).square().mean(-1).sqrt().median().item()  # noqa: E731  (typical pixel difference between two patches)
g_px, t_px = look[photos, giant_at[:, 0], giant_at[:, 1]], look[photos, twin_at[:, 0], twin_at[:, 1]]
print(f"Typical pixel difference: {apart(g_px, t_px):.2f} between a giant and its twin, {apart(g_px, look[photos, 8, 8]):.2f} between a giant and the middle of its photo")
print(f"Typical norm: {x_giant.norm(dim=-1).median():.0f} for giants, {x_twin.norm(dim=-1).median():.0f} for twins")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">550 photos have a pair: 339 fit photos and 211 test photos
Typical pixel difference: 0.09 between a giant and its twin, 1.46 between a giant and the middle of its photo
Typical norm: 204 for giants, 51 for twins</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Ask both tokens the same question

To ask a token "what does this photo show?", we use a **linear probe**: a ridge regression from tokens to the photo's class. (You built one in Part 4 of
[0.7], so it's given here.) It is fitted on tokens from the *fit* photos and asked about tokens from the *test* photos, which it has never seen. The question has 80 possible answers, one for each COCO class.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ridge_probe(x_train: Tensor, y_train: Tensor, x_test: Tensor, lam: float = 10.0) -> Tensor:
    """Ridge regression with an unpenalised intercept: fit on (x_train, y_train), predict x_test."""
    x, y, xt = x_train.double(), y_train.double(), x_test.double()
    mx, my = x.mean(0), y.mean(0)
    xc = x - mx
    w = t.linalg.solve(xc.T @ xc + lam * t.eye(x.shape[1], dtype=t.float64, device=x.device), xc.T @ (y - my))
    return ((xt - mx) @ w + my).to(x_train.dtype)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `paired_probe` and `paired_gap`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

`paired_probe(x_a, x_b, y, is_fit, lam)` is the experiment. Row `i` of `x_a` and row `i` of `x_b` are the two tokens of photo `i`, `y` holds the photos' classes (one-hot), and `is_fit` says which photos are fit photos.
Each kind of token gets **its own probe**, fitted on the fit photos. Return two tensors: the class number that the first probe names for each test photo, and the class number that the second probe names.

`paired_gap(a, b, n_draws, seed)` compares two scores. `a` and `b` hold one score per test photo. Here that is True or False (was the probe right?), which counts as 1 or 0; in Part 4 we'll reuse the function
for scores between 0 and 1. Return

- the gap: the mean of `a` minus the mean of `b`;
- a 95% interval for it, from a bootstrap. Draw as many photos as there are, with replacement, and compute the gap again. Do this `n_draws` times, and take the 2.5% and 97.5% quantiles.

What exactly do you draw? The two tokens of a photo belong together, because some photos are simply easier than others.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def paired_probe(
    x_a: Float[Tensor, "photos d"], x_b: Float[Tensor, "photos d"], y: Float[Tensor, "photos classes"], is_fit: Bool[Tensor, "photos"], lam: float = 10.0
) -> tuple[Int[Tensor, "test"], Int[Tensor, "test"]]:
    """The class that each kind of token's own probe names, for every test photo."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    guess_a, guess_b = [ridge_probe(x[is_fit], y[is_fit], x[~is_fit], lam).argmax(1) for x in (x_a, x_b)]
    return guess_a, guess_b
    # END SOLUTION


def paired_gap(a: Tensor, b: Tensor, n_draws: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """(gap, low, high): the difference in the mean score, and a 95% bootstrap interval over photos."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    difference = a.float() - b.float()  # one number per photo; for True/False it is +1, 0 or -1
    draws = t.randint(len(difference), (n_draws, len(difference)), generator=t.Generator().manual_seed(seed))
    low, high = difference[draws].mean(1).quantile(t.tensor([0.025, 0.975])).tolist()
    return difference.mean().item(), low, high
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_paired_probe(paired_probe)
    tests.test_paired_gap(paired_gap)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For `paired_gap`: what can a single photo contribute to the gap? Once you have that one number per photo, there is nothing left to pair.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** go back to the three answers in the introduction. A probe that always names the most common class is right on about 8% of these photos. How often will the probe on
giants be right? And the probe on their twins?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

class_onehot = F.one_hot(t.from_numpy(coco.class_ids), len(coco.class_names)).float()
class_ids = t.from_numpy(coco.class_ids)
y = class_onehot[photos]
truth = class_ids[photos][~is_fit]

guess_giant, guess_twin = paired_probe(x_giant, x_twin, y, is_fit)
hit_giant, hit_twin = guess_giant == truth, guess_twin == truth
wrong_photo = t.randperm(len(y), generator=t.Generator().manual_seed(0))  # control: every photo gets another photo's class
hit_shuffled = paired_probe(x_giant, x_twin, y[wrong_photo], is_fit)[0] == y[wrong_photo][~is_fit].argmax(1)
print(f"Which class does the photo show? {len(truth)} test photos, one giant and one twin in each")
for name, hit in [("giant", hit_giant), ("its twin", hit_twin), ("giant, shuffled classes", hit_shuffled)]:
    print(f"{name:>26}: right on {hit.float().mean():.3f}")
print(f"{'most common class':>26}: right on {truth.bincount().max() / len(truth):.3f}")
print("Gap between giant and twin: {:.3f} (95% interval {:.3f} to {:.3f})".format(*paired_gap(hit_giant, hit_twin)))
both, only_giant = int((hit_giant & hit_twin).sum()), int((hit_giant & ~hit_twin).sum())
only_twin, neither = int((~hit_giant & hit_twin).sum()), int((~hit_giant & ~hit_twin).sum())
print(f"Photo by photo: both right {both}, only the giant {only_giant}, only the twin {only_twin}, neither {neither}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Which class does the photo show? 211 test photos, one giant and one twin in each
                     giant: right on 0.787
                  its twin: right on 0.346
   giant, shuffled classes: right on 0.038
         most common class: right on 0.081
Gap between giant and twin: 0.441 (95% interval 0.374 to 0.507)
Photo by photo: both right 71, only the giant 95, only the twin 2, neither 43</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now look at it. The next cell draws the first test photos of each kind: only the giant is right, both are right, neither is right.
(It skips photos whose licence doesn't let us show them here.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def bar(hit: Tensor) -> tuple[float, float, float]:
    """An accuracy with its 95% bootstrap interval."""
    return paired_gap(hit, t.zeros_like(hit))


test_rows = t.where(~is_fit)[0]
kinds = [("only the giant is right", hit_giant & ~hit_twin, 3), ("both are right", hit_giant & hit_twin, 1), ("neither is right", ~hit_giant & ~hit_twin, 1)]
columns = []
for kind, rows_of_kind, how_many in kinds:
    order = [int(j) for j in t.where(rows_of_kind)[0] if photo_credits.may_show(coco.image_ids[int(photos[test_rows[j]])])][:how_many]
    for j in order:
        row, i = test_rows[j], int(photos[test_rows[j]])
        columns.append(dict(image=coco.images[i], title=f"{kind}\n({int(rows_of_kind.sum())} photos): {coco.labels[i]}", truth=coco.labels[i], id=coco.image_ids[i],
                            giant=tuple(giant_at[row].tolist()), twin=tuple(twin_at[row].tolist()),
                            giant_says=coco.class_names[guess_giant[j]], twin_says=coco.class_names[guess_twin[j]]))
bars = {"giant": bar(hit_giant), "twin": bar(hit_twin), "giant,\nshuffled classes": bar(hit_shuffled)}
utils.plot_signature(columns, bars, len(truth))
print(photo_credits.pointer(c["id"] for c in columns))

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
*Photos: COCO 285, 8021, 9483, 3553, 74200 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer - so which of the three answers was right?</summary>

So far, the third one. Look at the second and the third photo: two squares of a plain wall or a plain screen, one cell apart, and only one of them tells you
that there is a person in the photo. (In our aeroplane photo the giant's token says "airplane" and its twin's says "truck". You'll meet it again below.) Over
all the test photos, the giant's probe is right on 79% of the photos, the twin's on 35%.
There are 95 photos where only the giant is right, and 2 where only the twin is. With shuffled classes the probe falls to 4%, so the procedure itself doesn't leak the answer.

"So far", because a surprising result deserves an attack.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Attack it

A gap this large is easy to fall in love with. Before you do, look for a boring reason.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what else could explain the gap?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise. No code.
> ```

Write down at least two explanations for the gap in which the giant does **not** know more about the photo than its twin. For each one, name an experiment, and say what it would show if the explanation were right.
Think about what a ridge probe does with long vectors, and about what it needs to find a weak signal.

<details>
<summary>Answer</summary>

Here are the two we find most dangerous.

1. **Loud, not wise.** Ridge regression punishes large weights. A long token needs only small weights, so the penalty hurts it less. *Test:* give all tokens the same length, and fit again. If this
   is the explanation, the gap closes.
2. **Hard to read, not ignorant.** The twin may hold the class too, but buried under everything else it says about its patch. A few hundred examples may be too few to dig it out. *Test:* train the
   ordinary token's probe on far more tokens. We only have a few hundred giants, but more than eighty thousand ordinary ones. If this is the explanation, the twin catches up.

A third one, "the photos with giants are easier photos", is already dealt with: the twin comes from the same photo, and from the same region of it. That is what the pairing was for.

A fourth one is *not* dealt with. Your map showed that giants return to a few favourite cells, and that the cells beside them are almost never giants. So the twin comes from the same region, but
hardly ever from a favourite cell. Perhaps those cells carry the summary of the photo whether their token is long or not. We don't test that here, so keep it in mind.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Attack 1 takes two lines. We rescale every token to length 50, which is about the length of an ordinary token, so the same penalty still makes sense.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

same_length = lambda x: 50 * F.normalize(x, dim=-1)  # noqa: E731
hits_1 = [guess == truth for guess in paired_probe(same_length(x_giant), same_length(x_twin), y, is_fit)]
print(f"All tokens the same length: giant {hits_1[0].float().mean():.3f}, twin {hits_1[1].float().mean():.3f}, "
      "gap {:.3f} (95% interval {:.3f} to {:.3f})".format(*paired_gap(*hits_1)))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tokens the same length: giant 0.796, twin 0.355, gap 0.441 (95% interval 0.374 to 0.512)</pre>

</details>

The gap survives. The giant's length is how we found it, but it isn't why its probe does well: what counts is the direction it points in.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `many_token_guesses`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Attack 2 gives the ordinary tokens a much bigger training set. `many_token_guesses(tokens, usable, y, x_test, k, lam, seed)`:

- `tokens`, shape `(photos, cells, d)`: all the patch tokens of the fit photos, and `usable`, shape `(photos, cells)`: which of them are ordinary and clean;
- draw up to `k` usable tokens from every photo, at random (a photo with fewer gives all it has);
- fit **one** `ridge_probe` on all the drawn tokens together. Each token's target is the class of its own photo, a row of `y`;
- return the class number that this probe names for each row of `x_test`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def many_token_guesses(
    tokens: Float[Tensor, "photos cells d"],
    usable: Bool[Tensor, "photos cells"],
    y: Float[Tensor, "photos classes"],
    x_test: Float[Tensor, "test d"],
    k: int,
    lam: float = 10.0,
    seed: int = 0,
) -> Int[Tensor, "test"]:
    """Fit one probe on up to k random usable tokens per photo, and name a class for each row of x_test."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    order = t.rand(usable.shape, generator=t.Generator().manual_seed(seed)).masked_fill(~usable.cpu(), -1.0)  # unusable cells come last
    top = order.argsort(dim=1, descending=True)[:, :k].to(usable.device)
    drawn = t.zeros_like(usable).scatter(1, top, True) & usable
    photo = t.where(drawn)[0]
    return ridge_probe(tokens[drawn], y[photo], x_test, lam).argmax(1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_many_token_guesses(many_token_guesses)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Give every cell a random number, and push the unusable cells to the end. Which cells are then the first `k` of each row? Watch out for photos with fewer than `k` usable cells.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the giant's probe has seen a few hundred giants. We now let the ordinary probe train on up to 256 tokens from *every* fit photo. And we do it a favour that nobody
should get in a fair contest: of four penalties we keep the one that does best **on the test photos**. Does the twin catch up with the giant? Sketch the curve from `k = 1` to `k = 256` before you run the cell.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ordinary = (ratios["dinov2-base"] < 1.5) & is_clean
fit_photos = t.from_numpy(fit)
fit_tokens, fit_usable = tok[fit_photos].flatten(1, 2).to(device), ordinary[fit_photos].flatten(1).to(device)
fit_y, twin_test = class_onehot[fit_photos].to(device), x_twin[~is_fit].to(device)

budget_hits = {}
for k in [1, 3, 10, 30, 100, 256]:
    tries = [many_token_guesses(fit_tokens, fit_usable, fit_y, twin_test, k, lam).cpu() == truth for lam in (10.0, 100.0, 1000.0, 10000.0)]
    budget_hits[k] = max(tries, key=lambda hit: hit.float().mean().item())  # the favour: the best penalty on the test photos
    n_tokens = int(fit_usable.sum(1).clamp(max=k).sum())
    print(f"{k:>4} per photo, {n_tokens:>6,} ordinary tokens: twin right on {budget_hits[k].float().mean():.3f}; "
          "the giant is still ahead by {:.3f} ({:.3f} to {:.3f})".format(*paired_gap(hit_giant, budget_hits[k])))
utils.plot_budget({int(fit_usable.sum(1).clamp(max=k).sum()): bar(hit) for k, hit in budget_hits.items()}, bar(hit_giant), int(is_fit.sum()), bar(hit_twin))
del fit_tokens  # 0.5 GB of GPU memory

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/budget.png" width="640">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">   1 per photo,    591 ordinary tokens: twin right on 0.431; the giant is still ahead by 0.355 (0.284 to 0.422)
   3 per photo,  1,768 ordinary tokens: twin right on 0.588; the giant is still ahead by 0.199 (0.137 to 0.261)
  10 per photo,  5,870 ordinary tokens: twin right on 0.635; the giant is still ahead by 0.152 (0.095 to 0.209)
  30 per photo, 17,523 ordinary tokens: twin right on 0.668; the giant is still ahead by 0.118 (0.062 to 0.180)
 100 per photo, 54,861 ordinary tokens: twin right on 0.664; the giant is still ahead by 0.123 (0.062 to 0.185)
 256 per photo, 85,654 ordinary tokens: twin right on 0.654; the giant is still ahead by 0.133 (0.076 to 0.190)</pre>

</details>

<details>
<summary>Answer - did the attack succeed?</summary>

Mostly. The twin isn't ignorant at all: with enough training tokens its class can be read off up to 67% of the time, against 35% before. So a patch of empty sky *does* carry the aeroplane. It is hard to hear,
because most of what the token says is about the sky.

It isn't the whole story, though. Even with 17,523 training tokens and a penalty picked on the test photos, the twin stays 0.12 behind a giant whose probe has seen only 339 examples, and the interval doesn't
reach zero. The curve has flattened out, so more tokens from these photos wouldn't close the gap.

So the honest answer to the question in the introduction is between the second and the third. Both squares know something about the aeroplane. One of them says it out loud.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What did the giant give up?

A token has 768 numbers. If a giant fills them with news about the whole photo, does it still know its own patch? We ask both tokens for the mean colour of the
patch they sit on. The two patches look almost the same, so the
two questions are equally hard. The score is $R^2$: 1 is perfect, and 0 is no better than always answering the average colour. Again, each side gets the best of three penalties.

**Make a prediction first:** which of the two knows its own colour better?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

patch_colour = feats["pixels"].view(len(pixels), 16, 16, 3, -1).mean(-1)  # each patch's mean colour (photos, 16, 16, 3)


def colour_r2(x: Tensor, at: Tensor) -> float:
    """R^2 of a probe for the mean colour of the token's own patch, on the test photos; the best of three penalties."""
    colour = patch_colour[photos, at[:, 0], at[:, 1]]
    target = colour[~is_fit]
    spread = (target - target.mean(0)).square().sum()
    return max(1 - ((ridge_probe(x[is_fit], colour[is_fit], x[~is_fit], lam) - target).square().sum() / spread).item() for lam in (100.0, 1000.0, 10000.0))


print(f"Own patch's colour, R^2 on test photos: giant {colour_r2(x_giant, giant_at):.2f}, twin {colour_r2(x_twin, twin_at):.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Own patch's colour, R^2 on test photos: giant 0.37, twin 0.59</pre>

</details>

The order is reversed. The giant knows more about the photo and less about its own square. The twin knows its square, and mumbles about the photo.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Swap the object, leave the sky alone

One doubt is left. Perhaps the giant never "saw" the aeroplane. Aeroplanes are photographed on airfields, so an airfield is enough to guess one. So we change
the object and nothing else: cut the box around the object out of
*another* photo, and paste it over the box around this photo's object. The two squares keep every pixel they had. (We leave out photos where the box touches one of them.) Then we run the model
again and read the same two cells, with the same two probes as before.

**Make a prediction first:** how often will the giant's cell now name the *pasted* object? And the twin's cell?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def object_box(i: int) -> tuple[int, int, int, int]:
    """(top, bottom, left, right) of the dominant object, in the pixels of the 224 x 224 photo."""
    rows, cols = np.nonzero(coco.masks[i])
    return rows.min() // 2, rows.max() // 2 + 1, cols.min() // 2, cols.max() // 2 + 1


def paste_object(host: int, guest: int) -> Tensor:
    """The host photo, with the box around its object replaced by the box around the guest photo's object."""
    top, bottom, left, right = object_box(host)
    g_top, g_bottom, g_left, g_right = object_box(guest)
    piece = F.interpolate(pixels[None, guest, :, g_top:g_bottom, g_left:g_right], size=(bottom - top, right - left), mode="bilinear", antialias=True)
    out = pixels[host].clone()
    out[:, top:bottom, left:right] = piece[0]
    return out


def touches(i: int, cell: Tensor) -> bool:
    """Does the object's box overlap this 14 x 14 pixel patch?"""
    top, bottom, left, right = object_box(i)
    y0, x0 = (cell * 14).tolist()
    return top < y0 + 14 and bottom > y0 and left < x0 + 14 and right > x0


hosts = [int(r) for r in test_rows if not touches(int(photos[r]), giant_at[r]) and not touches(int(photos[r]), twin_at[r])]  # rows of `photos`
guests = []
for n in range(len(hosts)):  # the guest is the next host whose object is of another class
    m = next(m % len(hosts) for m in range(n + 1, n + len(hosts)) if class_ids[photos[hosts[m % len(hosts)]]] != class_ids[photos[hosts[n]]])
    guests.append(int(photos[hosts[m]]))
host_ids = photos[hosts]
swapped = t.stack([paste_object(int(i), g) for i, g in zip(host_ids, guests)])
tok_swapped = all_features(base, swapped, pre_norm=True)


def reads(x: Tensor, at: Tensor, tokens: Tensor, rows: Tensor) -> Tensor:
    """The class that the probe fitted on x's fit photos names, for the hosts' cells `at` in `tokens`."""
    return ridge_probe(x[is_fit], y[is_fit], tokens[rows, at[hosts, 0], at[hosts, 1]]).argmax(1)


old, new, n_hosts = class_ids[host_ids], class_ids[guests], t.arange(len(hosts))
swap_reads = {}
print(f"{len(hosts)} test photos.   {'original photo':>34}{'object swapped':>32}")
for name, x, at in [("giant's cell", x_giant, giant_at), ("twin's cell", x_twin, twin_at)]:
    before, after = reads(x, at, tok, host_ids), reads(x, at, tok_swapped, n_hosts)
    swap_reads[name] = (before, after)
    print(f"{name:>16}: names the old object {(before == old).float().mean():.3f}, the new {(before == new).float().mean():.3f}   |   "
          f"old {(after == old).float().mean():.3f}, new {(after == new).float().mean():.3f}")
gap_new = paired_gap(swap_reads["giant's cell"][1] == new, swap_reads["twin's cell"][1] == new)
print("The giant's cell names the new object more often than the twin's, by {:.3f} (95% interval {:.3f} to {:.3f})".format(*gap_new))
still = utils.norm_ratio(tok_swapped)[n_hosts, giant_at[hosts, 0], giant_at[hosts, 1]] > 2.5
print(f"The giant is still a giant after the swap in {int(still.sum())} of the {len(hosts)} photos")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">170 test photos.                       original photo                  object swapped
    giant's cell: names the old object 0.776, the new 0.000   |   old 0.188, new 0.347
     twin's cell: names the old object 0.341, the new 0.006   |   old 0.118, new 0.094
The giant's cell names the new object more often than the twin's, by 0.253 (95% interval 0.182 to 0.324)
The giant is still a giant after the swap in 119 of the 170 photos</pre>

</details>

<details>
<summary>Answer - what does the swap add?</summary>

Until now we only compared. This time we changed something and watched. The two squares are the same pixels as before, in the same place, read by the same
probes. Only the object is new. And the giant's cell follows it: it names
the pasted class in 35% of the photos, where it never did before, and the old class drops from 78% to 19%. So what the giant says depends on what is somewhere
*else* in the photo.

The twin's cell names the pasted class in only 9%. Be careful with that number. Its probe was right on just 34% of these photos to begin with, and a probe that
can't read the old object can't follow the new one either. So we repeated the swap outside this notebook, and read the twin with the probe that was trained on
85,654 ordinary tokens. That one names the original object in 56% of these photos, and the pasted one in 21%. The twin follows too, then, and the fairer comparison is
35% against 21%. Even that isn't quite even, because the giant's probe is still the better reader (78% against 56%).

Why only 35%? The pasted box is an odd picture, with hard edges, the wrong proportions and a bit of its old surroundings. And in 51 of the 170 photos the cell
is no longer a giant after the swap, so the giant's probe is reading an ordinary token there.
The 19% where the old class survives has an easy explanation too: the airfield is still an airfield, and sometimes a second object of the same class is still in the photo.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Paste any object into any photo, and read the two cells before and after. The list below names the photos you can use, by their COCO number. We start you off with a pair that we picked because it works.

- Find a pair where the giant's cell ignores the new object. What does it say instead, and why that?
- Which photos keep naming their old object after it's gone? What gives it away?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

showable = {coco.image_ids[i]: n for n, i in enumerate(host_ids.tolist()) if photo_credits.may_show(coco.image_ids[i])}
print("Photos you can use:", ", ".join(f"{c} ({coco.labels[host_ids[n]]})" for c, n in showable.items()))
my_host, my_guest = 13348, 201676  # COCO numbers from this list: the photo, and the photo whose object goes into it

h, i_host, i_guest = showable[my_host], coco.image_ids.index(my_host), coco.image_ids.index(my_guest)
edited = paste_object(i_host, i_guest)
tok_edited = all_features(base, edited[None], pre_norm=True)
says = {}
for name, x, at in [("giant", x_giant, giant_at), ("twin", x_twin, twin_at)]:
    r, c = at[hosts[h]].tolist()
    after = ridge_probe(x[is_fit], y[is_fit], tok_edited[:, r, c]).argmax(1)
    says[name] = ((r, c), coco.class_names[swap_reads[f"{name}'s cell"][0][h]], coco.class_names[after[0]])
    print(f"The {name}'s cell said {says[name][1]!r}, and now says {says[name][2]!r}")
utils.show_swap(coco.images[i_host], utils.to_picture(edited), says)
print(photo_credits.pointer([my_host, my_guest]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/swap.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 13348, 201676 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What are the giants for?

[Darcet et al. (2023)](https://arxiv.org/abs/2309.16588) found these tokens first, in several large vision transformers, and proposed an explanation. While it computes, the model needs a place to keep information about the
whole photo. It has no spare token for that, so it takes over patches that carry little of their own, and uses them as **scratch space**. Your results fit this
story: giants sit on plain patches, know a lot about the photo
and have partly forgotten their own square.

The story makes a prediction. Give the model some scratch space on purpose, and it should leave the patches alone. That is what registers are: extra tokens,
belonging to no patch, that are thrown away at the end. You have already seen the
first half of the answer, since the registers model has no giants. Here is the second half. What do the registers know? And what does the patch know that *would* have been a giant?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

at_giant = raw["dinov2-base + registers"][photos, giant_at[:, 0], giant_at[:, 1]]  # the same cell of the same photo, in the registers model
hits_reg = {}
for name, x in [("register token", registers[photos, 0]), ("the giant's cell, registers model", at_giant)]:
    hits_reg[name] = paired_probe(x, x_twin, y, is_fit)[0] == truth
for name, hit in [("giant", hit_giant), ("its twin", hit_twin), *hits_reg.items()]:
    print(f"{name:>36}: names the class on {hit.float().mean():.3f} of the {len(truth)} test photos")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                               giant: names the class on 0.787 of the 211 test photos
                            its twin: names the class on 0.346 of the 211 test photos
                      register token: names the class on 0.825 of the 211 test photos
   the giant's cell, registers model: names the class on 0.441 of the 211 test photos</pre>

</details>

<details>
<summary>Answer - does the prediction hold?</summary>

Both halves fit. A register, a token with no patch at all, names the class 83% of the time, about as often as a giant. And the cell that would have been a giant names it 44% of the time, far less than a giant.
That is what you'd expect if the extra tokens had taken over the job.

But 44% is also more than the twin's 35%. The two numbers come from different models, so the difference may mean nothing. It may also be a hint that this *cell* is special, even when its token isn't long.

Be careful with the last step, though. The two models were trained separately, and we only *read* their tokens. "The model uses giants as
scratch space" is a claim about what the rest of the network does with them, and nothing here tests that.
There is an open question about it in the Bonus.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- In `dinov2-base`, 0.26% of the patch tokens are giants, more than 2.5 times as long as the median of their photo. 62% of the photos have at least one. They sit on plain patches, and they return to the same few cells.
- Pair a giant with the ordinary neighbour that looks most like it, and ask both for the class of the photo: 79% against 35%, a gap of 0.44 (95% interval 0.37 to 0.51). Their length doesn't explain it.
- A result about a probe is a result about a probe *and its training set*. With many more training tokens the twin gets up to 67%. It knew more than the first experiment showed, and the giant still leads.
- A giant knows less about its own square than its twin does ($R^2$ of 0.37 against 0.59 for colour), and when the object in the photo is swapped,
  the giant's cell names the new one in 35% of the photos. The twin's cell does so in 9%, or in 21% with a probe trained on far more tokens (a separate check).
- The model with registers has no giants, and its registers name the class as well as giants do.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Ask a Mask Decoder What It Reads
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**SAM** ([Kirillov et al., 2023](https://arxiv.org/abs/2304.02643)) is a segmentation model made of three parts. A big
**image encoder** (a ViT) turns a 1,024 × 1,024 photo into an **image embedding**: a 64 × 64 grid of 256-dimensional vectors, one for each
16 × 16 block of pixels. A **prompt encoder** turns a click into a vector. And a small **mask decoder** (two transformer layers) reads the embedding
and the prompt and draws a mask. The encoder runs once per photo; the decoder is cheap enough to run on every click.

That split gives us something to do. Everything the decoder knows about the photo is in the embedding, so if we change the
embedding, we change what the decoder can see. We'll use `facebook/sam-vit-base` (91M parameters in the encoder) on 200 of the test photos, with one click each,
and ask where in the embedding the decoder looks for the object.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `prompt_point`, `mask_iou` and `replace_region`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Three small pieces:

- `prompt_point(mask)` returns the `(x, y)` pixel to click for an object whose boolean mask has shape `(H, W)`: the object pixel
  **farthest from the background** (the maximum of the Euclidean distance transform, `scipy.ndimage.distance_transform_edt`).
  (The object's mean position can fall outside it, on a horseshoe or a ring.)
- `mask_iou(pred, gt)` returns the intersection over union of two boolean masks, per mask if you pass a stack `(n, H, W)`.
  Two empty masks have IoU 0.
- `replace_region(emb, donor, region)` returns a copy of the embeddings `emb` of shape `(n, 256, 64, 64)` in which, at every
  cell where the boolean `region` `(n, 64, 64)` is true, the 256-vector is taken from `donor` instead.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def prompt_point(mask: np.ndarray) -> tuple[float, float]:
    """The (x, y) pixel of the object that is farthest from its boundary."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    from scipy.ndimage import distance_transform_edt

    depth = distance_transform_edt(mask)
    y, x = np.unravel_index(depth.argmax(), depth.shape)
    return float(x), float(y)
    # END SOLUTION


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Intersection over union of boolean masks (H, W), or of two stacks (n, H, W) one by one."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    inter = (pred & gt).sum((-2, -1))
    union = (pred | gt).sum((-2, -1))
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    # END SOLUTION


def replace_region(emb: Tensor, donor: Tensor, region: Tensor) -> Tensor:
    """A copy of emb with the vectors at the cells of `region` taken from `donor`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return t.where(region[:, None], donor, emb)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_prompt_point(prompt_point)
    tests.test_mask_iou(mask_iou)
    tests.test_replace_region(replace_region)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`region[:, None]` has shape `(n, 1, 64, 64)` and broadcasts over the 256 channels in `t.where`. For `mask_iou`, sum over
the last two axes so both a single mask and a stack work.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sam = utils.SAM(device)
sam_ids = [int(i) for i in test[:200]]
sam_images = [coco.images[i] for i in sam_ids]
gt = np.stack([coco.masks[i] for i in sam_ids])
points = [prompt_point(m) for m in gt]
emb = sam.embed(sam_images)
print("SAM image embeddings:", tuple(emb.shape), " one 256-vector per 16 x 16 pixel block of the 1024 x 1024 input")


def decode_masks(embeddings: Tensor, which: str | int = "best") -> np.ndarray:
    """Prompt every embedding with its photo's point and return boolean masks at 448 x 448. SAM returns three masks
    per click; `which` is "best" (the one SAM scores highest) or 0, 1, 2."""
    logits, scores = sam.decode(embeddings, points)
    pick = scores.argmax(1) if which == "best" else t.full((len(logits),), which)
    chosen = logits[t.arange(len(logits)), pick]
    return (F.interpolate(chosen[:, None], size=(448, 448), mode="bilinear", align_corners=False)[:, 0] > 0).numpy()


clean = decode_masks(emb)
iou_clean = mask_iou(clean, gt)
print(f"Point-prompted masks against COCO's, SAM's own best of three: mean IoU {iou_clean.mean():.3f}; "
      f"{(iou_clean > 0.5).mean():.2f} of photos above 0.5, {(iou_clean > 0.8).mean():.2f} above 0.8")
for k in range(3):
    m = decode_masks(emb, k)
    print(f"  always mask {k}: mean IoU {mask_iou(m, gt).mean():.3f}, mean area {m.mean() / gt.mean():.2f} x the COCO object's")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">SAM image embeddings: (200, 256, 64, 64)  one 256-vector per 16 x 16 pixel block of the 1024 x 1024 input
Point-prompted masks against COCO's, SAM's own best of three: mean IoU 0.488; 0.52 of photos above 0.5, 0.33 above 0.8
  always mask 0: mean IoU 0.707, mean area 0.81 x the COCO object's
  always mask 1: mean IoU 0.461, mean area 0.43 x the COCO object's
  always mask 2: mean IoU 0.233, mean area 0.20 x the COCO object's</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

SAM's own best of three masks agrees with COCO's whole-object mask with a mean IoU of 0.49. That's lower than you might expect, and the three masks say why: the
one SAM scores highest is often a part (a jacket on a person), while
the first mask, which covers 0.81 times the object's area, has a mean IoU of 0.71. A click is ambiguous, and SAM's score doesn't know that COCO means the whole thing.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A single click is ambiguous: a click on a dog's body could mean the body, the dog or the dog on the sofa. SAM answers with
three masks and its own estimate of each one's quality. We use the one it scores highest. COCO's mask is the whole object, so the IoU measures
how often SAM and COCO agree on what "the object" means as well as how good SAM's boundary is.

Now the experiment. Take each photo's embedding and overwrite some of its cells with the embedding of a *different* photo, which shows
a different kind of object. Then decode the same click. We overwrite three different sets of cells:

- the **object's cells**: the cells of the 64 × 64 grid that COCO's mask covers;
- a **background region of exactly that shape**, moved to a place where it touches none of the object's cells. This is the control for "any
  overwriting of that size would do damage". A big object leaves no room for such a place, so only some photos have this control, and
  **we compare all the conditions on those photos only**;
- **everything except the object's cells**. If the decoder needs only what is under the object, this shouldn't matter either.

**Make a prediction first:** rank the three by how much they change the mask. The third one overwrites far more cells than the first.
Is it worse, or is it harmless?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rng = np.random.default_rng(0)
labels_ = [coco.labels[i] for i in sam_ids]
donor_of = []
for k in range(len(sam_ids)):
    j = (k + 1) % len(sam_ids)
    while labels_[j] == labels_[k]:
        j = (j + 1) % len(sam_ids)
    donor_of.append(j)
donor = emb[donor_of]
region_obj = t.from_numpy(np.stack([utils.mask_to_grid(m, 64) for m in gt]))  # (200, 64, 64): the object's cells


def same_shape_background(region: np.ndarray) -> np.ndarray | None:
    """The shape of `region`, moved to a random place where it touches no cell of `region` (None if there is no such place)."""
    ys, xs = np.nonzero(region)
    places = [
        (dy, dx)
        for dy in range(-ys.min(), 64 - ys.max())
        for dx in range(-xs.min(), 64 - xs.max())
        if not region[ys + dy, xs + dx].any()
    ]
    if not places:
        return None
    dy, dx = places[rng.integers(len(places))]
    moved = np.zeros_like(region)
    moved[ys + dy, xs + dx] = True
    return moved


moved = [same_shape_background(r.numpy()) for r in region_obj]
has_ctrl = np.array([m is not None for m in moved])
region_bg = t.from_numpy(np.stack([m if m is not None else np.zeros((64, 64), dtype=bool) for m in moved]))
print(f"{has_ctrl.sum()} of {len(moved)} photos have room for a background region of the object's exact shape.")

regions = {"object cells": region_obj, "same-shape background": region_bg, "everything but the object": ~region_obj}
masks_out = {"unedited": clean} | {f"{name} <- another photo": decode_masks(replace_region(emb, donor, r)) for name, r in regions.items()}


def sam_scores(rows: np.ndarray) -> pd.DataFrame:
    """Every condition, scored on the same photos."""
    return pd.DataFrame(
        {
            "IoU with COCO mask": {n: mask_iou(m, gt)[rows].mean() for n, m in masks_out.items()},
            "IoU with unedited mask": {n: mask_iou(m, clean)[rows].mean() for n, m in masks_out.items()},
            "mask area / object area": {n: m[rows].sum((1, 2)).mean() / gt[rows].sum((1, 2)).mean() for n, m in masks_out.items()},
        }
    )


sam_table = sam_scores(has_ctrl)
sam_all = sam_scores(np.ones(len(gt), dtype=bool)).drop("same-shape background <- another photo")
print(f"\nThe {has_ctrl.sum()} photos with all the conditions:\n{sam_table.round(3).to_string()}")
print(f"\nAll {len(gt)} photos (no same-shape control):\n{sam_all.round(3).to_string()}")
print(f"\nHow much IoU with COCO's mask each edit costs on the {has_ctrl.sum()} photos (95% interval over photos):")
score = lambda masks: t.from_numpy(mask_iou(masks, gt)[has_ctrl])  # noqa: E731
for name, r in regions.items():
    cost = paired_gap(score(clean), score(masks_out[f"{name} <- another photo"]))
    print(f"  {name:>26} ({r[has_ctrl].float().mean():.0%} of the cells): " + "{:.3f} ({:.3f} to {:.3f})".format(*cost))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">71 of 200 photos have room for a background region of the object's exact shape.

The 71 photos with all the conditions:
                                            IoU with COCO mask  IoU with unedited mask  mask area / object area
unedited                                                 0.466                   1.000                    0.587
object cells &lt;- another photo                            0.222                   0.196                    0.898
same-shape background &lt;- another photo                   0.464                   0.945                    0.620
everything but the object &lt;- another photo               0.400                   0.810                    0.735

All 200 photos (no same-shape control):
                                            IoU with COCO mask  IoU with unedited mask  mask area / object area
unedited                                                 0.488                   1.000                    0.522
object cells &lt;- another photo                            0.228                   0.180                    0.481
everything but the object &lt;- another photo               0.413                   0.834                    0.608

How much IoU with COCO's mask each edit costs on the 71 photos (95% interval over photos):
                object cells (16% of the cells): 0.244 (0.158 to 0.330)
       same-shape background (16% of the cells): 0.002 (-0.020 to 0.022)
   everything but the object (84% of the cells): 0.066 (0.031 to 0.104)</pre>

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

show = [k for k in range(len(sam_ids)) if has_ctrl[k]][:5]
utils.show_sam_edits(sam_images, points, gt, masks_out, show)
print(photo_credits.pointer(coco.image_ids[sam_ids[k]] for k in show))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sam_edits.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 785, 1993, 3553, 5529, 8021 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Start with the 71 photos that have all the conditions. Before any edit, SAM's mask has an IoU of 0.47 with COCO's mask. With another photo's cells **under the object** it's 0.22, and the new
mask has little in common with the old one (0.20). With the same shape moved to the **background**, nothing happens: the cost is 0.00, with an interval from
−0.02 to 0.02. So it matters *where* you replace, not just how much.

The last condition replaces **everything but the object**, 84% of the cells against 16%. It costs 0.07 (0.03 to 0.10). That is about a quarter of the damage for
five times as many cells. The mask depends mostly on the cells under the object, and a little on the rest.

Now look at the skier in the fourth column. SAM first drew the jacket only. After we replaced the object's cells, it drew the *whole* skier. How can it, if the
skier is gone? We pasted the foreign cells in exactly the skier's shape, so the shape is now written
into the embedding as an edge. That is a weakness of this kind of edit: it takes one thing away and brings another in. Read it as "the mask depends on these cells", not as "this is what the object's cells said".
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- SAM splits into an image encoder (run once per photo) and a mask decoder (run per click); the decoder sees the photo only through the 64 × 64 embedding.
- A click gives three masks. The one SAM scores highest has a mean IoU of 0.49 with COCO's whole-object mask; always taking the first gives 0.71.
- On the 71 photos with a fair control, replacing the embedding under the object costs 0.24 of IoU. The same shape in the background costs nothing we can measure, and replacing everything but the object costs 0.07.
- A replacement also puts something *in*. Here it's the outline of the region, and sometimes SAM draws exactly that.

## What you know now, and how

| You can say | because you measured | and it would be wrong to add |
|---|---|---|
| DINOv2's colours follow objects | the right mask beats a mask from another photo, 0.88 against 0.72 | "0.88 is far above chance": most of the way there is layout |
| A part keeps its feature when the photo is mirrored, cropped or turned | matches under warps with a known answer, 77% to 79% | "it finds the same part in *different* buses": there we only know that it finds the bus |
| A giant tells you what the photo shows, and its twin tells you much less | a paired comparison, a swap of the object, equal lengths | "the twin knows nothing": with more training data it gets up to 67%, and it follows the swap too |
| SAM's mask depends mostly on the cells under the object | replacing them, the same shape elsewhere, and everything else | "the rest is ignored": it costs 0.07 |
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
You've turned DINOv2's patches into colours, matched them under warps, found the artifact tokens and asked what they know,
and replaced SAM's embedding to see where its decoder looks. We ran six more experiments, each changing one thing, and
we haven't shown you any of them. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding:
if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a
failure. It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is
off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result
   from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental
   model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval or the right word gives full points, and anything else gives nothing. The score is for
you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. A stricter threshold &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In `dinov2-base`, 0.26% of the patch tokens had a norm more than 2.5 times their photo's median.

**This question changes.** The threshold: an outlier must be more than 4 times the median.

```diff
- norm_outliers(raw["dinov2-base"])
+ norm_outliers(raw["dinov2-base"], factor=4)
```

The share of patch tokens counted as outliers is:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.02% | 0.02% to 0.05% | 0.05% to 0.09% | 0.09% to 0.18% | 0.18% or more |

## Q2. A bigger rotation &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** DINOv2-small matched a patch to its true partner (within one cell) 79% of the time after a flip, 77% after a 0.7 crop and
77% after a 15° rotation.

**This question changes.** The rotation is 30°.

```diff
- WARPS = {"flip": dict(flip=True), "crop 0.7": dict(crop=0.7), "rotate 15°": dict(angle=15.0)}
+ warp = dict(angle=30.0)
```

The correspondence accuracy for DINOv2-small is:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.6 | 0.6 to 0.75 | 0.75 to 0.8 | 0.8 to 0.9 | 0.9 or more |

## Q3. A thousand mirrored photos &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** Your map of `dinov2-base` showed that giants prefer a few cells. The most popular one was in the top row (row 0), column 9.
Its mirror image, row 0, column 6, was almost never used.

**This question changes.** Every photo is mirrored left to right before it goes into the model. Then we make the same map again.

```diff
- giants = norm_outliers(all_features(base, pixels, pre_norm=True))
+ giants = norm_outliers(all_features(base, pixels.flip(-1), pre_norm=True))
```

Where is the popular cell of the top row now? Answer with one word: **stays** (column 9 is still far ahead of column 6), **moves** (column 6 is far ahead of column 9),
or **both** (the two are within a factor of two).

## Q4. The whole background in one token &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** On the test photos with a pair, the giant's probe named the class 79% of the time, the twin's 35%. Both probes were trained on a few hundred tokens, one per photo.

**This question changes.** The twin is replaced by the **average of all the clean, ordinary tokens** of its photo, often more than a hundred of them. There is
still one token per photo, and the same photos, probe and penalty.

```diff
- guess = paired_probe(x_giant, x_twin, y, is_fit)[1]
+ guess = paired_probe(x_giant, x_background_mean, y, is_fit)[1]
```

The averaged background names the class of this share of the test photos:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.5 | 0.5 to 0.72 | 0.72 to 0.85 | 0.85 or more |

## Q5. A blurred embedding &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** On all 200 photos, SAM's best mask for one click had a mean IoU of 0.49 with COCO's mask. Replacing the embedding under the object with another photo's
brought it to 0.23.

**This question changes.** The replacement is the photo's *own* embedding, blurred: each cell under the object is replaced by the mean of the 5 × 5 cells around it.

```diff
- decode_masks(replace_region(emb, donor, region_obj))
+ decode_masks(replace_region(emb, F.avg_pool2d(emb, 5, 1, 2), region_obj))
```

The mean IoU with COCO's mask, on the same 200 photos, is:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.4 | 0.4 to 0.6 | 0.6 to 0.75 | 0.75 or more |

## Q6. A borrowed PCA &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** With the PCA fitted on all 600 fit photos, the first three components separated object from background with a
balanced accuracy of 0.88 for DINOv2.

**This question changes.** The PCA is fitted only on the fit photos whose dominant object is a **dog**, and applied to the test photos whose dominant object is a **cat**.

```diff
- pcas["DINOv2"] = fit_pca(feats["DINOv2"][fit].reshape(-1, 384), 3)
+ pca_dogs = fit_pca(feats["DINOv2"][dog_photos].reshape(-1, 384), 3)   # then project and score the cat photos
```

The balanced figure-ground accuracy on the cats is:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.6 | 0.6 to 0.7 | 0.7 to 0.8 | 0.8 to 0.85 | 0.85 or more |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and
the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # "stays", "moves" or "both"
    "Q4": "",
    "Q5": "",
    "Q6": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
    "Q6": "",
}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Word

quiz = Quiz(
    {
        "Q1": Interval("c", points=2),
        "Q2": Interval("b", points=3),
        "Q3": Word("stays", points=2, choices=("stays", "moves", "both")),
        "Q4": Interval("c", points=3),
        "Q5": Interval("d", points=4),
        "Q6": Interval("e", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Q1. A stricter threshold</summary>

**Answer.** c, 0.05% to 0.09%.

At a threshold of 4 times the median, 158 of the 256,000 tokens are still outliers: 0.062%, about a quarter of the 0.26% at 2.5 times.
The artifact tokens aren't a smooth tail that thins out as you raise the bar: they form a second bump in the histogram, at about 3.5 to 4.5 times the median, so
a stricter threshold removes the lower flank of that bump and leaves most of its core.
(At 5 times, none are left.) If you answered a or b, you expected the threshold to remove almost everything; d or e, that it hardly matters.
</details>

<details>
<summary>Q2. A bigger rotation</summary>

**Answer.** b, 0.6 to 0.75.

At 30° DINOv2-small still matches 0.688 of the patches to their true partner (within one cell), after 0.772 at 15°.
Correspondence falls off gradually with the size of the warp rather than collapsing: the features describe what a patch shows, and a rotated ear is still an ear.
If you answered a, you expected the larger turn to cost at least 17 percentage points. If you answered c, you expected about the same accuracy as at 15°.
</details>

<details>
<summary>Q3. A thousand mirrored photos</summary>

**Answer.** stays.

In the mirrored photos, 89 giants sit in row 0, column 9, and 9 in column 6. In the original photos it was 91 and 3. We mirrored everything that the photos show, and the favourite cell didn't move.
So the preference belongs to the *position in the grid*, not to something that photographers like to put there. The photo decides whether there is a giant, and the model has its own few places to put it.
If you answered "moves", you expected the content of the photos to pick the cell. That was a reasonable guess: skies are at the top of photos for a reason, and
a map like yours can't tell the two stories apart. This experiment can.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Q4. The whole background in one token</summary>

**Answer.** c, 0.5 to 0.72.

The averaged background names the class on 0.63 of the test photos. That's far more than one twin (0.35), and less than one giant (0.79). The giant is ahead by 0.16, with an interval from 0.10 to 0.21.
Every background token carries a little about the photo, under a lot about its own patch. Averaging removes much of the second and keeps the first. You saw the
same thing from the other side in the budget curve, where many training tokens helped the probe to ignore what differs from patch to patch.
If you answered a or b, you took the twin's score for the amount it knows. If you answered d or e, you expected more than a hundred quiet voices to add up to a loud one. They come close.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Q5. A blurred embedding</summary>

**Answer.** d, 0.6 to 0.75.

Replacing the cells under the object with a blurred copy of themselves gives a mean IoU of 0.689 with COCO's mask, *higher* than the unedited 0.488 and far above the 0.23 that another photo's embedding gave.
The blurred masks cover 0.78 of the object's area, against 0.52 unedited.
One reading: a blur takes out fine detail that makes the decoder prefer a part (a jacket, a face) and keeps the broad "something is here" signal, which is what
COCO's whole-object mask wants. We haven't tested that reading; the number is what we measured.
If you answered a or b, you treated any edit under the object as destructive; the lesson's replacement with another photo's embedding doesn't tell you that a gentle edit helps.
</details>

<details>
<summary>Q6. A borrowed PCA</summary>

**Answer.** e, 0.85 or more.

The PCA fitted on 15 dog photos gives a balanced accuracy of 0.919 on the 10 cat photos. The first three components still let us separate foreground from background on these cats.
If you answered b or c, you may have expected the components to pick out dog-specific details. Remember what the nearest-centroid score measures. The colours
needn't match across photos for foreground and background to separate within each one.
</details>

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them. It runs about
a minute of extra computation.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {"Q1": [0.0002, 0.0005, 0.0009, 0.0018], "Q2": [0.6, 0.75, 0.8, 0.9], "Q4": [0.3, 0.5, 0.72, 0.85], "Q5": [0.2, 0.4, 0.6, 0.75], "Q6": [0.6, 0.7, 0.8, 0.85]}
q = {}

# Q1: a stricter outlier threshold on dinov2-base
q["Q1"] = norm_outliers(raw["dinov2-base"], factor=4).float().mean().item()

# Q2: DINOv2-small under a 30 degree rotation
q["Q2"] = warp_scores(dino, pix_eval, dict(angle=30.0))[0]

# Q3: where the giants sit when every photo is mirrored
places_mirrored = norm_outliers(all_features(base, pixels.flip(-1), pre_norm=True)).sum(0)
column_9, column_6 = int(places_mirrored[0, 9]), int(places_mirrored[0, 6])
q3_word = "stays" if column_9 > 2 * column_6 else "moves" if column_6 > 2 * column_9 else "both"

# Q4: one probe on the average of each photo's clean, ordinary tokens
weights = ordinary[photos].float()[..., None]
x_background_mean = (tok[photos] * weights).sum((1, 2)) / weights.sum((1, 2))
hit_mean = paired_probe(x_giant, x_background_mean, y, is_fit)[1] == truth
q["Q4"] = hit_mean.float().mean().item()

# Q5: SAM with the object's embedding replaced by a blurred copy of itself
blurred = decode_masks(replace_region(emb, F.avg_pool2d(emb, 5, 1, 2), region_obj))
q["Q5"] = mask_iou(blurred, gt).mean()

# Q6: PCA fitted on dog photos, applied to cat photos
dog_photos = [i for i in fit if coco.labels[i] == "dog"]
cat_photos = coco.by_label("cat", "test")
dog_pca = fit_pca(feats["DINOv2"][dog_photos].reshape(-1, feats["DINOv2"].shape[-1]), 3)
q["Q6"] = np.mean([figure_ground_accuracy(project_pca(feats["DINOv2"][i].reshape(-1, feats["DINOv2"].shape[-1]), *dog_pca), grid_masks[i].view(-1)).item() for i in cat_photos])

for name, value in q.items():
    print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
    assert letter(value, EDGES[name]) == quiz.questions[name].key, name
print(f"Q3: in the mirrored photos, row 0 has {column_9} giants in column 9 and {column_6} in column 6 (originals: {int(places[0, 9])} and {int(places[0, 6])}) -> {q3_word}")
assert q3_word == quiz.questions["Q3"].key, "Q3"
print(f"Q1 counts {int(norm_outliers(raw['dinov2-base'], factor=4).sum())} of {raw['dinov2-base'].shape[:3].numel()} tokens; {int(norm_outliers(raw['dinov2-base'], factor=5).sum())} at a factor of 5.")
print("Q4: the giant is ahead of the averaged background by {:.3f} (95% interval {:.3f} to {:.3f}).".format(*paired_gap(hit_giant, hit_mean)))
print(f"Q5's masks cover {blurred.sum((1, 2)).mean() / gt.sum((1, 2)).mean():.2f} of the object's area (unedited: {clean.sum((1, 2)).mean() / gt.sum((1, 2)).mean():.2f}).")
print(f"Q6 uses {len(dog_photos)} dog photos to fit and {len(cat_photos)} cat photos to score.")
print("The written key matches these runs.")
if t.cuda.is_available():
    print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 1e9:.1f} GB")
REFERENCE = {
    "Q1": [("factor 2.5", outliers["dinov2-base"].float().mean().item())],
    "Q2": [("Part 2 warps" if w == "rotate 15°" else "", acc["DINOv2", w][0]) for w in WARPS],
    "Q4": [("twin", hit_twin.float().mean().item()), ("giant", hit_giant.float().mean().item())],
    "Q5": [("unedited", iou_clean.mean()), ("other photo", sam_all.loc["object cells <- another photo", "IoU with COCO mask"])],
    "Q6": [("all photos", fg["DINOv2"])],
}
utils.plot_quiz_runs(q, EDGES, REFERENCE, ranking={"column 9": column_9, "column 6": column_6}, ranking_title="Q3: giants in row 0, mirrored photos")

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
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: 0.0006 -&gt; c
Q2: 0.6881 -&gt; b
Q4: 0.6303 -&gt; c
Q5: 0.6895 -&gt; d
Q6: 0.9189 -&gt; e
Q3: in the mirrored photos, row 0 has 89 giants in column 9 and 9 in column 6 (originals: 91 and 3) -&gt; stays
Q1 counts 158 of 256000 tokens; 0 at a factor of 5.
Q4: the giant is ahead of the averaged background by 0.156 (95% interval 0.104 to 0.213).
Q5's masks cover 0.78 of the object's area (unedited: 0.52).
Q6 uses 15 dog photos to fit and 10 cat photos to score.
The written key matches these runs.
Peak GPU memory in this notebook: 2.9 GB</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

Each interval question has a panel: the five intervals a to e, the key run's value (red dot) and, as grey diamonds, the
numbers from the lesson the question builds on. The Q2 diamonds nearly overlap. From left to right they show the
0.7 crop, the 15° rotation and the flip. The Q3 panel counts the giants in the two cells of the top row, in the mirrored photos.
</details>

**What this quiz tested.**

- Q1: whether you know how heavy the tail of the norm distribution is.
- Q2: whether you see correspondence degrading gradually with the size of the warp, not falling off a cliff.
- Q3: whether you think of the favourite cells as a property of the photos or of the model.
- Q4: whether you took the twin's score for everything the background knows.
- Q5: whether you know what the mask needs from the cells under an object, beyond "something".
- Q6: whether the colours depend on what the PCA was fitted on.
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
## Metamers: what does a layer's activation pin down?

A **metamer** is a stimulus that a system can't tell apart from the original: here, a photo made of noise whose features
match a photo's features at one layer. If DINOv2-small's layer keeps everything that matters about a photo, a metamer of it
should look like the same photo to *another* model. If it keeps only some of it, the metamer will match the small model and
fool nobody else. This is how [Feather et al. (2023)](https://www.nature.com/articles/s41593-023-01442-0) compared models with each other and with
people, and [Freeman and Simoncelli (2011)](https://www.nature.com/articles/nn.2889) first used them on the visual cortex.

Below, you synthesise metamers of 40 test photos from DINOv2-small's patch features, at the last layer and at layer 4, and
ask `dinov2-base` (which was not matched) whether it recognises them: does the nearest original, by class-token cosine
similarity, turn out to be the right one?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `synthesise`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`synthesise(feature_fn, target, shape, steps, lr, seed)` starts from noise `0.5 * randn(shape)` (draw it with
`t.Generator().manual_seed(seed)`) and takes `steps` Adam steps on the pixels to make `feature_fn(pixels)` match `target`, with
the mean squared error as the loss. It returns the pixels, detached, and the list of losses.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def synthesise(feature_fn: Callable, target: Tensor, shape: tuple, steps: int = 200, lr: float = 0.05, seed: int = 0) -> tuple[Tensor, list[float]]:
    """Optimise noise until feature_fn(noise) matches target. Returns the pixels and the loss at every step."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    g = t.Generator().manual_seed(seed)
    x = (0.5 * t.randn(shape, generator=g)).to(target.device).requires_grad_()
    opt = t.optim.Adam([x], lr=lr)
    losses = []
    for _ in range(steps):
        loss = F.mse_loss(feature_fn(x), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return x.detach(), losses
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_synthesise(synthesise)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

metamer_ids = [int(i) for i in test[:40]]
originals = pixels[metamer_ids].to(device)
metamers = {}
for layer_name, hook_layer in [("final layer", None), ("layer 4", 4)]:
    def feature_fn(x, hook_layer=hook_layer):
        if hook_layer is None:
            return patch_features(dino, x)
        return dino(pixel_values=x, output_hidden_states=True).hidden_states[hook_layer][:, 1:]

    with t.no_grad():
        target = feature_fn(originals)
    metamers[layer_name] = t.cat([synthesise(feature_fn, target[i : i + 10], originals[i : i + 10].shape, steps=300, lr=0.05)[0] for i in range(0, 40, 10)])
metamers["noise"] = 0.5 * t.randn(originals.shape, generator=t.Generator().manual_seed(0)).to(device)


@t.no_grad()
def class_tokens(model, pix: Tensor) -> Tensor:
    return F.normalize(model(pixel_values=pix.to(device)).last_hidden_state[:, 0].float(), dim=-1).cpu()


reference = class_tokens(base, originals)  # another model's view of the originals: dinov2-base
print("Does dinov2-base (not the model we matched) recognise each synthesised photo as its original? (40 photos, chance 0.025)")
for name, m in metamers.items():
    sims = class_tokens(base, m) @ reference.T
    print(f"  {name:>12}: retrieval accuracy {(sims.argmax(1) == t.arange(40)).float().mean():.3f}, "
          f"mean cosine to its original {sims.diag().mean():.3f} (to other photos: {(sims.sum() - sims.diag().sum()) / (40 * 39):.3f})")
utils.show_grid(
    [[(x * std_t.to(device) + mean_t.to(device)).clamp(0, 1).permute(1, 2, 0).cpu().numpy() for x in [originals[k], metamers["final layer"][k], metamers["layer 4"][k]]] for k in range(3)],
    ["original", "matches final layer", "matches layer 4"],
)
print(photo_credits.pointer(coco.image_ids[i] for i in metamer_ids[:3]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/metamers.png" width="600">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 285, 785, 1296 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Does dinov2-base (not the model we matched) recognise each synthesised photo as its original? (40 photos, chance 0.025)
   final layer: retrieval accuracy 0.550, mean cosine to its original 0.218 (to other photos: 0.016)
       layer 4: retrieval accuracy 1.000, mean cosine to its original 0.859 (to other photos: 0.028)
         noise: retrieval accuracy 0.025, mean cosine to its original -0.004 (to other photos: -0.004)
Photos: COCO 285, 785, 1296 (credits at the end of the lesson)</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Matching DINOv2-small's **final** layer gives photos that `dinov2-base` recognises as the right original 55% of the time (chance 2.5%), with a mean class-token cosine of 0.22 to the original (0.02 to the others).
Matching **layer 4** gives photos it recognises every time (1.00, cosine 0.86), and plain noise gets chance. So the early layer pins down
more of the photo's identity than the final one does: later layers throw away detail that the metamer then doesn't need to reproduce. (This is the opposite of
the intuition that a deeper layer is a more complete description.)
</details>

## Open questions

- **Which patches matter for the metamer?** Match only the patches inside the object's mask, or only outside it. Which half does the other model need?
- **Does the untrained ViT have metamers too?** Its features keep layout and colour. Do they keep enough to fool `dinov2-base`?
- **Where do giants form?** Plot the norm ratio at each layer of `dinov2-base`, and the probe accuracy of the tokens that will be giants, layer by layer. When
  do they stop being ordinary tokens? Does the knowledge come first, or the length?
- **Does the model use its giants?** Everything you did *reads* giants. Overwrite a giant with its twin a few layers before the end, and see what happens to the
  class token. "Scratch space" predicts that something breaks.
- **Why those cells?** The favourite places are the same few cells in photo after photo. Look at the positional embedding of these cells. Is it unusual in any way?
- **Do registers carry what the giants carried?** Take a photo, ablate each register in turn, and see which patch features change. Do the registers divide the global information between them?
- **Is there a prompt-like part inside SAM's embedding?** Replace the cells under a *second* object instead of the clicked one. Does the mask move to it?
- **SAM 2.** SAM 2 (Ravi et al., 2024) reads a video's frames and carries a memory between them. Its image embeddings come from a Hiera encoder. Replace regions
  of one frame's embedding and ask whether later frames' masks notice.

## What this lesson doesn't show

- **Warps, not semantic keypoints.** The correspondence score is exact because we made the warp. It says that a part keeps its features when
  the photo moves; it doesn't say that DINOv2 puts a dog's left eye and a cat's left eye in the same place, which is
  the reason people use these features. Two photos of different objects can only be scored against keypoints that humans labelled
  (SPair and CUB are the usual sets), and we haven't.
- **Reading isn't using.** A probe shows that a giant's class *can* be read. It doesn't show that the model reads it. "Scratch space" is the paper's
  explanation, and our results fit it, but none of them tests it directly.
- **A probe has a budget.** You saw one twin score very differently depending on how many tokens its probe was trained on. The gap between giant and twin is a
  gap for a given budget, not a fixed property of the two tokens.
- **Only photos with a clean pair.** Photos without a giant, or with a giant only on the object, are left out of the comparison. They may be different kinds of photos.
- **One size of each model.** Parts 1 and 2 use `dinov2-small`, Part 3 the two base models. We don't know how the numbers change in bigger ones.
- **One image set, one resolution.** 1,000 COCO photos, 224 × 224 for DINOv2. The favourite cells may well be different ones at another resolution.
- **Objects, not parts.** COCO's masks cover whole objects. "The head turns the same colour" is something you can see in the PCA
  maps but that we haven't scored with part labels.
- **SAM v1 only.** One click, the base encoder, one replacement donor per photo. We saw which cells the mask depends on, not what the decoder reads from them.
- **Replacing an embedding isn't a clean intervention.** The donor's vectors came from a different photo, so the edited embedding has never been seen by the decoder.
  The blurred copy in the quiz is a gentler edit; neither tells you which direction in the embedding carries "object".

## Further reading

- Oquab et al. (2023), [*DINOv2: Learning Robust Visual Features without Supervision*](https://arxiv.org/abs/2304.07193). The model, and the PCA figures this lesson reproduces.
- Caron et al. (2021), [*Emerging Properties in Self-Supervised Vision Transformers*](https://arxiv.org/abs/2104.14294). DINO, where the attention maps that segment objects were first seen.
- Darcet et al. (2023), [*Vision Transformers Need Registers*](https://arxiv.org/abs/2309.16588). The norm artifact, its probes, and the registers fix.
- Kirillov et al. (2023), [*Segment Anything*](https://arxiv.org/abs/2304.02643). The model and its three-mask answer to an ambiguous click.
- Ravi et al. (2024), [*SAM 2: Segment Anything in Images and Videos*](https://arxiv.org/abs/2408.00714). Reading list: the video successor.
- Amir et al. (2021), [*Deep ViT Features as Dense Visual Descriptors*](https://arxiv.org/abs/2112.05814). Dense correspondence from DINO features, scored on semantic keypoints.
- Tumanyan et al. (2022), [*Splicing ViT Features for Semantic Appearance Transfer*](https://arxiv.org/abs/2201.02767). Using the structure DINO features keep.
- Ensemble metamers: [*Understanding Cross-Model Perceptual Invariances Through Ensemble Metamers*](https://arxiv.org/abs/2504.01739) (2025). Optimises one image against several networks at once: the Bonus asks whether a second network recognises a metamer of the first.
- Rust and DiCarlo (2010), [*Selectivity and Tolerance ("Invariance") Both Increase as Visual Information Propagates from Cortical Area V4 to IT*](https://www.jneurosci.org/content/30/39/12978) . "Invariance" is two things, selectivity and tolerance, and the visual cortex raises both.
- Feather et al. (2023), [*Model metamers reveal divergent invariances between biological and artificial neural networks*](https://www.nature.com/articles/s41593-023-01442-0). The Bonus's method.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Photo credits</summary>

The photos come from [COCO](https://cocodataset.org), which collected them on Flickr and recorded their licences. Title and author are from the photo's Flickr page, read in December 2026.

| COCO photo | Title and author | Licence, as recorded by COCO | Shown in |
|---|---|---|---|
| 285 | [Brown Bear II](https://www.flickr.com/photos/derek-john-lee/9138147604/) by Derek Lee | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the photos and their dominant objects; the PCA maps; the three warps; giants and their twins; the metamers in the Bonus |
| 785 | [Han](https://www.flickr.com/photos/nickwebb/6795644157/) by Nick J Webb | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the photos and their dominant objects; the PCA maps; SAM's masks; the metamers in the Bonus |
| 1296 | [Thai Festival 2010 - 13](https://www.flickr.com/photos/garryknight/4690487654/) by Garry Knight | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | the photos and their dominant objects; the PCA maps; the metamers in the Bonus |
| 1993 | [Hôtel Le Priori](https://www.flickr.com/photos/joeshlabotnik/3223600591/) by Joe Shlabotnik | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the photos and their dominant objects; the PCA maps; SAM's masks |
| 2006 | [image file](https://farm9.staticflickr.com/8257/8654672225_f697267374_z.jpg), author not recorded (page no longer available) | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | the photos and their dominant objects; the PCA maps; the matches between two buses; one patch and its best match |
| 3553 | [photo's page](https://www.flickr.com/photo.gne?id=3863384254), author not recorded (couldn't be looked up) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | giants and their twins; SAM's masks |
| 5529 | [Valley Off Sluice Box](https://www.flickr.com/photos/dczwick/6906499706/) by Doug Zwick | [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/) | SAM's masks |
| 8021 | [image file](https://farm7.staticflickr.com/6117/6240308255_77782d0723_z.jpg), author not recorded (page no longer available) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | giants and their twins; SAM's masks |
| 9483 | [Richard Griffiths in Brighton University's New Usability Lab](https://www.flickr.com/photos/yandle/2986591710/) by Yandle | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | giants and their twins |
| 13348 | [JAL 777](https://www.flickr.com/photos/39551170@N02/7733450942/) by Simon_sees | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the two squares of sky; the token that sticks out; the swapped object |
| 74200 | [photo's page](https://www.flickr.com/photo.gne?id=2768765218), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | giants and their twins |
| 84170 | [MAN A22 SMB3012G 985 BSEP](https://www.flickr.com/photos/sgtransport/8134254727/) by SgTransport | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the photos and their dominant objects; the PCA maps; the matches between two buses; one patch and its best match |
| 154339 | [image file](https://farm6.staticflickr.com/5066/5684142028_d6d565f494_z.jpg), author not recorded (page no longer available) | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | the norm maps |
| 161820 | [කෙසෙල්](https://www.flickr.com/photos/wmharshana/5729252733/) by Harshana W | [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/) | the norm maps |
| 201676 | [photo's page](https://www.flickr.com/photo.gne?id=2316855213), author not recorded (couldn't be looked up) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | the swapped object |
| 248810 | [untitled](https://www.flickr.com/photos/jennyellenbrown/490309492/) by jenny-bee | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the norm maps |
| 522940 | [photo's page](https://www.flickr.com/photo.gne?id=8560913618), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the norm maps |

Some Flickr pages show another licence today: 285 (all rights reserved), 1296 (CC BY 2.0). The recorded licence stays valid for copies made under it.

**What we changed:**

- The photos and their dominant objects: squashed to a square; in the second row, everything but the object is black.
- The two squares of sky: squashed to a square; two patches outlined, cut out and enlarged.
- The token that sticks out: squashed to a square, two patches outlined, next to a map computed from it.
- The PCA maps: squashed to a square, next to maps computed from it.
- The three warps: squashed to a square, then mirrored, cropped or rotated.
- The matches between two buses: squashed to a square, put side by side, and lines drawn on them.
- One patch and its best match: squashed to a square; a box and a heat map drawn on them.
- The norm maps: squashed to a square, next to maps computed from it.
- Giants and their twins: squashed to a square; two patches outlined, cut out and enlarged.
- The swapped object: squashed to a square; a box from the second photo pasted into the first.
- SAM's masks: squashed to a square; a click and coloured masks drawn on it.
- The metamers in the Bonus: squashed to a square, next to images we optimised to have the same features.

ShareAlike: our edited versions of 1296, 3553, 201676 are under the same licence, [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/).

ShareAlike: our edited versions of 2006, 154339 are under the same licence, [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/).

NonCommercial: 2006, 5529, 154339, 161820 may not be used commercially, edited or not.

</details>
'''
