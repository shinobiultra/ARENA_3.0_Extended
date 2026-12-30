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
Take a photo of a dog, and run it through DINOv2, a vision transformer trained with no labels at all. Out comes a grid of
256 patch vectors, one for every 14 × 14 pixel square. Project them onto their three biggest directions of variation, and
draw those as red, green and blue. In the picture you get, the dog's head is one colour, its body another, and the grass a
third; and in a *different* photo of a different dog, the head is the same colour again. Nobody told the model what a head was.

Then look at the same grid in a slightly bigger DINOv2 model and the picture holds a surprise: about 0.26% of the
patch vectors have norms several times their neighbours', and they cluster in the background, away from the objects. Those
**artifact tokens** turn up in 62% of the photos, and a linear probe says an artifact token knows which of 80 classes
the photo's main object belongs to 0.77 of the time, against 0.43 for an ordinary token next to it. They are scratch space the model
made for itself. A model trained with a few extra "register" tokens doesn't make them: its outlier share is 0%.

You'll build all of this on COCO photos with your own code: the PCA part maps, a correspondence test that needs no human labels
because you apply the warps yourself (DINOv2 finds a patch's partner after a horizontal flip 79% of the time, an untrained ViT with the
same architecture 41%, raw pixels 36%), the artifact detector and its probes, and a look inside SAM, the segmentation model, to see where its mask decoder
reads the object.

**In this section you will:**

- turn DINOv2's patch features into part maps with PCA, and match parts across images;
- measure correspondence exactly, under warps you apply yourself, against an untrained ViT and raw pixels;
- find the high-norm artifact tokens, see what they carry, and watch registers remove them;
- prompt SAM with a point and test what its mask decoder reads, by replacing image features inside and outside the object.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [12.1] CLIP and SigLIP from Scratch, [0.7] Foundations Toolkit.

Part 2 of [0.7] (PCA) and Part 3 (mutual nearest neighbours) are the tools this section uses most.

**Setup:** about 4 minutes on a GPU, and it uses about 8 GB. The first run downloads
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

A few patch features are far bigger than the rest. You'll find them, test what they carry with a linear probe (about the
patch they sit on, or about the whole photo?), and see them disappear in a model trained with extra "register" tokens.
Then you'll draw the lesson's signature figure.

> ##### Learning Objectives
>
> - Implement an outlier detector for token norms and measure how common outliers are in two models
> - Implement a ridge probe and use it to compare what outlier, normal and register tokens know
> - Understand what the registers change, and what the signature figure shows

### 4️⃣ Ask a Mask Decoder What It Reads

SAM turns a photo into an embedding once, and then a small decoder turns a point into a mask. You'll prompt it with one
point per COCO photo, score the masks against COCO's, and then replace the embedding inside the object with another
photo's to ask: is what the decoder reads in the object, or somewhere else?

> ##### Learning Objectives
>
> - Implement a prompt point, a mask IoU and an embedding replacement
> - Measure how much a mask depends on the embedding inside the object, against a same-shape region of background
> - Understand what the decoder does and doesn't read

### 🎯 Held-out Quiz

Five questions about runs you haven't seen: a smaller DINOv2, a bigger rotation, three kinds of token compared, a blurred
SAM embedding, and a PCA borrowed from other photos.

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

Each row is the first three PCA components of the patch features, drawn as red, green and blue. In the DINOv2 row, an
object's patches tend to share a few colours that the background doesn't have, and the same kind of object gets
similar colours in different photos. The untrained ViT's colours follow the photo's own brightness and colour, because
that's about all it has to go on. The pixel row is the plain version of that.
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

Chance is 0.5. We'll compute it with `utils.mask_to_grid`, which marks the 14 × 14-pixel patches that the object covers
by at least half.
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


fg = {name: mean_figure_ground(proj[name], test_masks) for name in feats}
print("Figure-ground balanced accuracy of the first three PCA components (chance 0.5):")
for name, value in fg.items():
    print(f"  {name:>14}: {value:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Figure-ground balanced accuracy of the first three PCA components (chance 0.5):
          DINOv2: 0.881
   untrained ViT: 0.717
          pixels: 0.720</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

All three are above chance (0.5), because an object's colours generally differ from its surroundings' (pixels
get there through colour alone). DINOv2's colours separate object from background with a balanced accuracy of 0.88,
against 0.72 for the untrained ViT and 0.72 for raw pixels. The gap is what training added.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A ViT's patch tokens, folded back into a 16 × 16 grid, are a dense feature map. `patch_features` drops the class token and the registers.
- PCA turns that map into colours: the first three components of DINOv2's patches separate objects from background with balanced accuracy 0.88, against 0.72 for an untrained ViT with the same architecture and 0.72 for raw pixels.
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

With $q = (x, y) - (\tfrac12, \tfrac12)$ the output cell's centre relative to the middle of the photo, the source is

$$
\text{source} = \tfrac12 + \text{crop} \cdot R(\text{angle}) \cdot F(q), \qquad
F(q) = (-x, y)\ \text{if flipped, else } (x, y), \qquad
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
It scores 12% after a flip (a flip moves almost every patch), but 39% after a crop and 55% after a 15° rotation, because near the middle of the photo those warps move a patch by less than a cell, so "within one cell" forgives doing nothing.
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
## Mutual matches, and two different dogs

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
pair_scores = {}
for mname, f in feats.items():
    vals = []
    ids = coco.by_label(label)
    for i in ids[:20]:
        for j in ids[:20]:
            if i != j:
                vals.append(object_matches(f[i], f[j], grid_masks[i].view(-1), grid_masks[j].view(-1))[2])
    pair_scores[mname] = np.nanmean(vals)
print(f"Share of mutual matches from a {label}'s patches that land on another {label} (object covers about "
      f"{grid_masks.view(len(coco.images), -1).float().mean():.2f} of a photo):")
for mname, v in pair_scores.items():
    print(f"  {mname:>14}: {v:.3f}")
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Share of mutual matches from a bus's patches that land on another bus (object covers about 0.29 of a photo):
          DINOv2: 0.823
   untrained ViT: 0.488
          pixels: 0.457</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

For two different buses there's no exact answer, but the masks give a lower bound: of the mutual matches from a bus's
patches, 82% land on another bus for DINOv2, against 49% for the untrained ViT and 46% for pixels. Buses cover about 29% of a photo, so landing on one by luck would be right about
a third of the time at most.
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
- DINOv2 finds a patch's partner 79% of the time after a flip, 77% after a crop and 77% after a 15° rotation, against 41%, 32% and 35% for the untrained ViT, 36%, 30% and 32% for pixels, and 12%, 39% and 55% for guessing that nothing moved.
- Mutual matches are more accurate and cover fewer patches. Between two different buses, 82% of DINOv2's mutual matches land on the other bus.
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
Plot the norm of every patch token, and you'd expect a smooth spread. In some ViTs you don't get one. A small number
of tokens (a fraction of a percent) have norms several times the median, and they sit in the same few kinds of place in
every photo: [Darcet et al. (2023)](https://arxiv.org/abs/2309.16588) call them **artifacts** and explain them as follows. The
model needs somewhere to park global information while it computes, and it picks patches that carry little of their own
(a stretch of sky, say), and turns them into scratch space. The authors' fix is to give the model that scratch space on
purpose: a few extra **register** tokens that are fed in with the patches and thrown away at the end.

Two things to check, in the models we have: how common the artifacts are (they need a big enough model, so we use
`dinov2-base` and `dinov2-with-registers-base`, 86M parameters each, from here on), and where. One detail first: look at the
tokens *before the model's final layer norm* (`pre_norm=True`). The norm divides each token by its own size, so afterwards every
token has about the same length and there is nothing left to find.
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

base = utils.load_dino(utils.DINO_BASE, device)
base_reg = utils.load_dino(utils.DINO_BASE_REG, device)
raw = {"dinov2-base": all_features(base, pixels, pre_norm=True), "dinov2-base + registers": all_features(base_reg, pixels, pre_norm=True)}
with t.no_grad():
    registers = t.cat([utils.register_features(base_reg, b.to(device)).float().cpu() for b in pixels.split(50)])
print({k: tuple(v.shape) for k, v in raw.items()}, "registers:", tuple(registers.shape))

outliers = {name: norm_outliers(tok) for name, tok in raw.items()}
for name, tok in raw.items():
    norms = tok.norm(dim=-1)
    ratio = norms / norms.flatten(1).median(1).values.view(-1, 1, 1)
    out = outliers[name]
    inside = grid_masks[out].float().mean().item() if out.any() else float("nan")
    top = (out[:, :3].sum() / out.sum()).item() if out.any() else float("nan")
    print(f"{name:>24}: median norm {norms.median():6.1f}, largest {norms.max():6.1f}, outlier share {out.float().mean():.4f} "
          f"({out.flatten(1).any(1).float().mean():.2f} of photos have one), {inside:.2f} of outliers inside the object "
          f"(objects cover {grid_masks.float().mean():.2f}), {top:.2f} in the top 3 rows of 16")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">{'dinov2-base': (1000, 16, 16, 768), 'dinov2-base + registers': (1000, 16, 16, 768)} registers: (1000, 4, 768)
             dinov2-base: median norm   54.6, largest  257.2, outlier share 0.0026 (0.62 of photos have one), 0.10 of outliers inside the object (objects cover 0.29), 0.49 in the top 3 rows of 16
 dinov2-base + registers: median norm  138.8, largest  217.6, outlier share 0.0000 (0.00 of photos have one), nan of outliers inside the object (objects cover 0.29), nan in the top 3 rows of 16</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

In `dinov2-base`, 0.26% of tokens exceed 2.5 times their photo's median norm, and 62% of photos have at least one.
Only 10% of them sit on the dominant object, which covers 29% of the patches, and 49% sit in the top three rows of the 16 (three rows would hold 19% of them if they were scattered at random). They are mostly in
the background, near the top. The registers model has none: its largest token is 1.6 times its photo's median norm.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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
<summary>Help - how should I interpret this?</summary>

Each column is a photo with outliers in `dinov2-base`, and the red circles are the tokens the detector flags: in all four they are at the top of the grid. In the
registers model the same photos have a smooth norm map and no circles. The histogram shows two bumps for `dinov2-base`: the bulk of ordinary tokens (about 1 on this scale) and a second group at about 3.5 to 4.5.
The registers model has only the bulk.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What do the outlier tokens know?

If the outlier tokens are scratch space, they should know something about the whole photo and little about the patch
they sit on. We test that with a **linear probe**: fit a ridge regression from a group of tokens to a target, and score it on
tokens from photos it never saw (Go deeper: [0.7] Part 3 has the probe recipe and its controls). Two targets:

- **global**: which of the 80 COCO classes the photo's dominant object belongs to (one target per photo, the same for all its tokens);
- **local**: the mean colour of the 14 × 14 pixel patch the token sits on.

For a fair comparison, each group gets the same number of training tokens and the same number of test tokens. We compare
three groups: the outlier tokens of `dinov2-base`; normal tokens of the same model; and, in the registers model, the register
tokens themselves.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ridge_probe` and `group_probe`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

`ridge_probe(x_train, y_train, x_test, lam)` fits a **ridge regression** from tokens to targets and predicts the test
tokens: with the training mean of `x` subtracted, $W = (X^\top X + \lambda I)^{-1} X^\top (Y - \bar Y)$, and the
prediction is $(x - \bar x) W + \bar Y$. Subtracting the means is how the intercept stays out of the penalty. (Do the
algebra in float64.) For a classification probe, pass one-hot targets and take the argmax.

`group_probe(x, y, image_of, train_images, n, kind, lam, seed)` is the experiment around it. `x` holds one group's tokens
`(m, d)`, `y` their targets `(m, k)`, `image_of` the photo each token came from, and `train_images` is a boolean over
photos. Draw `n` tokens from the training photos and `n` from the other photos at random (with
`t.Generator().manual_seed(seed)`), fit on the first and score on the second. With `kind="class"` return the accuracy
(`y` is one-hot); with `kind="colour"` return $R^2 = 1 - \text{SSE}/\text{SST}$, where SST is the squared distance of the test
targets from their own mean. **Test tokens are always from photos the probe never saw**, so it can't just memorise photos.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ridge_probe(x_train: Tensor, y_train: Tensor, x_test: Tensor, lam: float = 10.0) -> Tensor:
    """Ridge regression with an unpenalised intercept: fit on (x_train, y_train), predict x_test."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x, y, xt = x_train.double(), y_train.double(), x_test.double()
    mx, my = x.mean(0), y.mean(0)
    xc = x - mx
    w = t.linalg.solve(xc.T @ xc + lam * t.eye(x.shape[1], dtype=t.float64), xc.T @ (y - my))
    return ((xt - mx) @ w + my).to(x_train.dtype)
    # END SOLUTION


def group_probe(
    x: Tensor, y: Tensor, image_of: Tensor, train_images: Tensor, n: int, kind: str = "class", lam: float = 10.0, seed: int = 0
) -> Tensor:
    """Accuracy ("class") or R^2 ("colour") of a ridge probe from one group of tokens to its targets, on unseen photos."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    g = t.Generator().manual_seed(seed)
    is_train = train_images[image_of]
    tr, te = t.where(is_train)[0], t.where(~is_train)[0]
    tr = tr[t.randperm(len(tr), generator=g)[:n]]
    te = te[t.randperm(len(te), generator=g)[:n]]
    pred = ridge_probe(x[tr], y[tr], x[te], lam)
    if kind == "class":
        return (pred.argmax(1) == y[te].argmax(1)).float().mean()
    sse = ((pred - y[te]) ** 2).sum()
    sst = ((y[te] - y[te].mean(0)) ** 2).sum()
    return 1 - sse / sst
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ridge_probe(ridge_probe)
    tests.test_group_probe(group_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.linalg.solve(A, B)` solves `A W = B`. `t.randperm(len(tr), generator=g)[:n]` picks `n` random positions without
replacement. If a group has fewer than `n` tokens in a split, you get all of them.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** a token that sits on one patch and has become a giant: does it know more about its own patch
(its mean colour), or about the whole photo (which of the 80 COCO classes the dominant object is)? Compare it with
a normal token of the same model, and with a register token.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

class_onehot = F.one_hot(t.from_numpy(coco.class_ids), len(coco.class_names)).float()
patch_colour = utils.pixel_patches(pixels).view(len(pixels), 16, 16, 3, -1).mean(-1)  # each patch's mean colour (b, 16, 16, 3)
train_images = t.zeros(len(pixels), dtype=t.bool)
train_images[fit] = True
photo_of = t.arange(len(pixels)).view(-1, 1, 1).expand(-1, 16, 16)

tok = raw["dinov2-base"]
out_mask = outliers["dinov2-base"]
n_probe = min(int(out_mask[train_images].sum()), int(out_mask[~train_images].sum()), 1000)
groups = {
    "outlier tokens": (tok[out_mask], photo_of[out_mask], patch_colour[out_mask]),
    "normal tokens": (tok[~out_mask], photo_of[~out_mask], patch_colour[~out_mask]),
    "register tokens": (registers.reshape(-1, registers.shape[-1]), t.arange(len(pixels)).repeat_interleave(registers.shape[1]), None),
}
results = {}
for gname, (x_g, img_g, col_g) in groups.items():
    glob = [group_probe(x_g, class_onehot[img_g], img_g, train_images, n_probe, "class", seed=s).item() for s in range(3)]
    loc = [group_probe(x_g, col_g, img_g, train_images, n_probe, "colour", lam=1000.0, seed=s).item() for s in range(3)] if col_g is not None else None
    results[gname] = (glob, loc)
x_o, img_o, _ = groups["outlier tokens"]
shuffled = class_onehot[t.randperm(len(pixels), generator=t.Generator().manual_seed(0))]  # photo classes dealt to the wrong photos
control = [group_probe(x_o, shuffled[img_o], img_o, train_images, n_probe, "class", seed=s).item() for s in range(3)]
print(f"Probes on {n_probe} training and {n_probe} test tokens per group; mean and range over 3 draws")
print(f"{'':>26}{'photo class (accuracy)':>26}{'own patch colour (R^2)':>26}")
for gname, (glob, loc) in results.items():
    loc_s = f"{np.mean(loc):.3f} ({min(loc):.3f}-{max(loc):.3f})" if loc else "n/a (no patch)"
    print(f"{gname:>26}{np.mean(glob):>12.3f} ({min(glob):.3f}-{max(glob):.3f}){loc_s:>26}")
print(f"{'outliers, shuffled labels':>26}{np.mean(control):>12.3f} ({min(control):.3f}-{max(control):.3f})")
print(f"(chance for the photo class: {1 / len(coco.class_names):.3f}; the most common class is {np.bincount(coco.class_ids).max() / len(coco.class_ids):.3f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Probes on 264 training and 264 test tokens per group; mean and range over 3 draws
                              photo class (accuracy)    own patch colour (R^2)
            outlier tokens       0.768 (0.754-0.777)       0.179 (0.168-0.195)
             normal tokens       0.432 (0.409-0.447)       0.084 (0.065-0.118)
           register tokens       0.760 (0.742-0.792)            n/a (no patch)
 outliers, shuffled labels       0.034 (0.027-0.045)
(chance for the photo class: 0.013; the most common class is 0.040)</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

An outlier token alone names its photo's class 0.77 of the time, against 0.43 for an ordinary token and
0.76 for a register token (a probe on outlier tokens with shuffled labels gets 0.03, so the control behaves).
For the patch's own colour, the picture is less clear-cut: outlier tokens get R² 0.18 against 0.08 for ordinary tokens, with a strong ridge penalty because 264 tokens are few for 768 dimensions. So outlier tokens carry about as much
global information as the register tokens that replace them, and what they say about their own patch isn't what makes them special.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature figure: parts, partners and outliers

Everything is in place for the lesson's one figure. Its top half shows what DINOv2's patch features look like next to an
untrained ViT's. Its bottom half has three panels: how often a warped patch still finds its partner, for the three kinds of
feature; the norm map of a photo with outliers in `dinov2-base`, and the same photo in the registers model; and
the outlier share of each model.

**Make a prediction first:** after a flip, DINOv2's patches find their partners 79% of the time. Will the untrained ViT's bars be closer to DINOv2's, or to the "same cell" bar that uses no features at all, and will they be above it?
And in the norm maps, will the registers model's photo look like `dinov2-base`'s with the outliers smoothed out, or different all over?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sig_ids = utils.pick_signature_photos(outliers["dinov2-base"], test, grid_masks, k=2)
utils.plot_signature(
    coco.images, sig_ids, proj, table, raw, outliers, WARPS, test,
)
print(photo_credits.pointer(coco.image_ids[i] for i in sig_ids))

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
*Photos: COCO 5477, 26926 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Top: DINOv2's three PCA colours pick the plane and the hydrant out from their surroundings; the untrained ViT's follow
local colour and texture. Bottom left: after a flip, a crop or a 15° rotation, DINOv2's patches find their partners about twice as often as the untrained ViT's (after the flip), and the "same cell" control (no features) is the bar to beat: the untrained ViT and raw pixels fall below it for the crop and the rotation.
Bottom right: `dinov2-base` has a few giant tokens in the background (red circles, here at the top of the grid), and the registers model has none: 0.26% of its tokens are outliers without registers against 0% with.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- `dinov2-base` has outlier tokens (about 0.26% of all tokens, in 62% of photos), mostly in the background and near the top of the grid; the registers model has none.
- An outlier token names its photo's class with accuracy 0.77, against 0.43 for an ordinary token and 0.76 for a register token: scratch space for global information.
- One figure summarises the lesson so far: part maps, correspondence under warps with a no-feature control, and the artifact with and without registers.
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

SAM's own best of three masks agrees with COCO's whole-object mask with a mean IoU of 0.49. That's lower than you might expect, and the three masks say why: the one SAM scores highest is often a part (a jacket on a person), while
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

Now the experiment. Take each photo's embedding and replace some of its cells with the embedding of a *different* photo of
a different kind of object, then decode the same click. We try two replacements of the same size and shape:

- the **object's cells**: the embedding cells (of the 64 × 64 grid) that COCO's mask covers;
- a **background region of exactly that shape**, moved to somewhere that touches no object cell (the control). We can only
  place it for photos where the shape fits somewhere else, so we score those photos.

**Make a prediction first:** if the decoder reads the object from the embedding under the object, what happens to the mask
when we replace those cells with another photo's? And what happens when we replace the same number of background cells?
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


def shifted_background(region: np.ndarray, tries: int = 400) -> np.ndarray | None:
    """The same shape as `region`, moved somewhere it touches no object cell (None if it fits nowhere)."""
    for _ in range(tries):
        dy, dx = rng.integers(-63, 64, 2)
        moved = np.zeros_like(region)
        ys, xs = np.nonzero(region)
        ys, xs = ys + dy, xs + dx
        ok = (ys >= 0) & (ys < 64) & (xs >= 0) & (xs < 64)
        if ok.all() and not region[ys, xs].any():
            moved[ys, xs] = True
            return moved
    return None


moved = [shifted_background(r.numpy()) for r in region_obj]
has_ctrl = np.array([m is not None for m in moved])
region_bg = t.from_numpy(np.stack([m if m is not None else np.zeros((64, 64), dtype=bool) for m in moved]))
print(f"{has_ctrl.sum()} of {len(moved)} photos have a background region of the object's exact shape; scoring those.")

conds = {
    "unedited": emb,
    "object cells <- another photo": replace_region(emb, donor, region_obj),
    "same-shape background <- another photo": replace_region(emb, donor, region_bg),
}
masks_out = {name: decode_masks(e) for name, e in conds.items()}
sam_table = pd.DataFrame(
    {
        "IoU with COCO mask": {n: mask_iou(m, gt)[has_ctrl].mean() for n, m in masks_out.items()},
        "IoU with unedited mask": {n: mask_iou(m, clean)[has_ctrl].mean() for n, m in masks_out.items()},
        "mask area / object area": {n: m[has_ctrl].sum((1, 2)).mean() / gt[has_ctrl].sum((1, 2)).mean() for n, m in masks_out.items()},
    }
)
print(sam_table.round(3).to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">55 of 200 photos have a background region of the object's exact shape; scoring those.
                                        IoU with COCO mask  IoU with unedited mask  mask area / object area
unedited                                             0.465                   1.000                    0.596
object cells &lt;- another photo                        0.217                   0.193                    1.052
same-shape background &lt;- another photo               0.457                   0.966                    0.618</pre>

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
*Photos: COCO 785, 1993, 5529, 8021, 9483 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

On these 55 photos, SAM's mask has an IoU of 0.47 with COCO's mask before any edit. Replacing the embedding **under the object** with another photo's cuts it to 0.22, and the
edited mask agrees with the unedited one at only 0.19: it is a different mask, not just a worse one (its area is 1.05 times the object's, against 0.60 before).
Replacing a same-shape region of **background** leaves it at 0.46, and the mask agrees with the unedited one at 0.97. So the decoder reads the object from the embedding
cells under it, and the cells elsewhere aren't needed to draw it. (The mask doesn't vanish when the object's cells are replaced: the point prompt and the cells around the object still give the decoder something to draw. It's the wrong thing.)
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- SAM splits into an image encoder (run once per photo) and a mask decoder (run per click); the decoder sees the photo only through the 64 × 64 embedding.
- A click gives three masks. The one SAM scores highest has a mean IoU of 0.49 with COCO's whole-object mask; always taking the first gives 0.71.
- Replacing the embedding under the object with another photo's brings the IoU from 0.47 to 0.22; replacing a same-shape background region leaves it at 0.46.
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
and replaced SAM's embedding to see where its decoder looks. We ran five more experiments, each changing one thing, and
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

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A ranking
gives one point per pair of runs you put in the right order, where `=` means "within the stated ε". The score is for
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

## Q3. Do registers make ordinary tokens global too? &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** A linear probe on an outlier token of `dinov2-base` named its photo's class with accuracy 0.77,
against 0.43 for a normal token of the same model.

**This question changes.** A third group: the ordinary patch tokens of the registers model (the same probe, the same number of tokens).

```diff
- groups = {"outlier tokens": ..., "normal tokens": ..., "register tokens": ...}
+ groups = {"outlier tokens": ..., "normal tokens": ..., "normal tokens, registers model": (raw["dinov2-base + registers"], ...)}  # photo-class probe
```

Rank the three groups' accuracy (smallest first): **A** (outlier tokens, `dinov2-base`), **B**
(normal tokens, `dinov2-base`), **C** (normal tokens, registers model). Two values within 0.1 of each other count as tied, e.g. `"A < B = C"`.

## Q4. A blurred embedding &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** SAM's best mask for one click had an IoU of 0.49 with COCO's mask. Replacing the embedding under the object with another photo's
brought it to 0.22.

**This question changes.** The replacement is the photo's *own* embedding, blurred: each cell under the object is replaced by the mean of the 5 × 5 cells around it.

```diff
- conds["object cells <- another photo"] = replace_region(emb, donor, region_obj)
+ blurred = replace_region(emb, F.avg_pool2d(emb, 5, 1, 2), region_obj)
```

The mean IoU with COCO's mask is:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.4 | 0.4 to 0.6 | 0.6 to 0.75 | 0.75 or more |

## Q5. A borrowed PCA &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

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
    "Q3": "",  # e.g. "A < B = C"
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
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("c", points=2),
        "Q2": Interval("b", points=3),
        "Q3": Ranking("B = C < A"),
        "Q4": Interval("d", points=4),
        "Q5": Interval("e", points=4),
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
The artifact tokens aren't a smooth tail that thins out as you raise the bar: they form a second bump in the histogram, at about 3.5 to 4.5 times the median, so a stricter threshold removes the lower flank of that bump and leaves most of its core.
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
<summary>Q3. Do registers make ordinary tokens global too?</summary>

**Answer.** B = C &lt; A.

Outlier tokens name their photo's class with accuracy 0.768, ordinary tokens of `dinov2-base` with 0.432 and ordinary tokens of the registers model with 0.524.
The ordinary tokens of the two models are within 0.1 of each other, so they count as tied, and both sit far below the outlier tokens.
The registers take over the job of holding global information (their own tokens score 0.760, from Part 3), but they don't make the ordinary patch tokens carry much more of it: the difference of about 0.09 is small next to the 0.24 to 0.34 that separates either from an outlier.
If you answered with C above A, you expected the registers to push global information into the other tokens; if all three tied, that outliers aren't special.
</details>

<details>
<summary>Q4. A blurred embedding</summary>

**Answer.** d, 0.6 to 0.75.

Replacing the cells under the object with a blurred copy of themselves gives a mean IoU of 0.689 with COCO's mask, *higher* than the unedited 0.488 and far above the 0.22 that another photo's embedding gave.
The blurred masks cover 0.78 of the object's area, against 0.52 unedited.
One reading: a blur takes out fine detail that makes the decoder prefer a part (a jacket, a face) and keeps the broad "something is here" signal, which is what COCO's whole-object mask wants. We haven't tested that reading; the number is what we measured.
If you answered a or b, you treated any edit under the object as destructive; the lesson's replacement with another photo's embedding doesn't tell you that a gentle edit helps.
</details>

<details>
<summary>Q5. A borrowed PCA</summary>

**Answer.** e, 0.85 or more.

The PCA fitted on 15 dog photos gives a balanced accuracy of 0.919 on the 10 cat photos. The first three components still let us separate foreground from background on these cats.
If you answered b or c, you may have expected the components to pick out dog-specific details. Remember what the nearest-centroid score measures. The colours needn't match across photos for foreground and background to separate within each one.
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


EDGES = {"Q1": [0.0002, 0.0005, 0.0009, 0.0018], "Q2": [0.6, 0.75, 0.8, 0.9], "Q4": [0.2, 0.4, 0.6, 0.75], "Q5": [0.6, 0.7, 0.8, 0.85]}
EPS_Q3 = 0.1
q = {}

# Q1: a stricter outlier threshold on dinov2-base
q["Q1"] = norm_outliers(raw["dinov2-base"], factor=4).float().mean().item()

# Q2: DINOv2-small under a 30 degree rotation
q["Q2"] = warp_scores(dino, pix_eval, dict(angle=30.0))[0]

# Q3: the photo-class probe, on three groups of tokens (the same number of tokens as in Part 3)
reg_tokens = raw["dinov2-base + registers"]
q3_runs = {
    "A": results["outlier tokens"][0],
    "B": results["normal tokens"][0],
    "C": [group_probe(reg_tokens.reshape(-1, reg_tokens.shape[-1]), class_onehot[photo_of.reshape(-1)], photo_of.reshape(-1), train_images, n_probe, "class", seed=s_).item() for s_ in range(3)],
}
q3 = {k: float(np.mean(v)) for k, v in q3_runs.items()}

# Q4: SAM with the object's embedding replaced by a blurred copy of itself
blurred = decode_masks(replace_region(emb, F.avg_pool2d(emb, 5, 1, 2), region_obj))
q["Q4"] = mask_iou(blurred, gt).mean()

# Q5: PCA fitted on dog photos, applied to cat photos
dog_photos = [i for i in fit if coco.labels[i] == "dog"]
cat_photos = coco.by_label("cat", "test")
dog_pca = fit_pca(feats["DINOv2"][dog_photos].reshape(-1, feats["DINOv2"].shape[-1]), 3)
q["Q5"] = np.mean([figure_ground_accuracy(project_pca(feats["DINOv2"][i].reshape(-1, feats["DINOv2"].shape[-1]), *dog_pca), grid_masks[i].view(-1)).item() for i in cat_photos])

for name, value in q.items():
    print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
    assert letter(value, EDGES[name]) == quiz.questions[name].key, name
print("Q3 accuracy over 3 draws: " + ", ".join(f"{k}: {v:.3f} ({min(q3_runs[k]):.3f}-{max(q3_runs[k]):.3f})" for k, v in q3.items()))
assert Ranking.from_values(q3, eps=EPS_Q3)._order == quiz.questions["Q3"]._order, "Q3"
print(f"Q1 counts {int(norm_outliers(raw['dinov2-base'], factor=4).sum())} of {raw['dinov2-base'].shape[:3].numel()} tokens; Q4's masks cover "
      f"{blurred.sum((1, 2)).mean() / gt.sum((1, 2)).mean():.2f} of the object's area (unedited: {clean.sum((1, 2)).mean() / gt.sum((1, 2)).mean():.2f}).")
print(f"Q5 uses {len(dog_photos)} dog photos to fit and {len(cat_photos)} cat photos to score.")
print("The written key matches these runs.")
if t.cuda.is_available():
    print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 1e9:.1f} GB")
REFERENCE = {
    "Q1": [("factor 2.5", outliers["dinov2-base"].float().mean().item())],
    "Q2": [("Part 2 warps" if w == "rotate 15°" else "", acc["DINOv2", w][0]) for w in WARPS],
    "Q4": [("unedited", iou_clean.mean()), ("other photo", sam_table.iloc[1, 0])],
    "Q5": [("all photos", fg["DINOv2"])],
}
utils.plot_quiz_runs(q, EDGES, REFERENCE, ranking=q3)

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
Q4: 0.6895 -&gt; d
Q5: 0.9189 -&gt; e
Q3 accuracy over 3 draws: A: 0.768 (0.754-0.777), B: 0.432 (0.409-0.447), C: 0.524 (0.511-0.534)
Q1 counts 158 of 256000 tokens; Q4's masks cover 0.78 of the object's area (unedited: 0.52).
Q5 uses 15 dog photos to fit and 10 cat photos to score.
The written key matches these runs.
Peak GPU memory in this notebook: 8.1 GB</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

Each interval question has a panel: the five intervals a to e, the key run's value (red dot) and, as grey diamonds, the
numbers from the lesson the question builds on. The Q2 diamonds nearly overlap. From left to right they show the
0.7 crop, the 15° rotation and the flip. The Q3 panel shows the three accuracies being ranked.
</details>

**What this quiz tested.**

- Q1: whether you know how heavy the tail of the norm distribution is.
- Q2: whether you see correspondence degrading gradually with the size of the warp, not falling off a cliff.
- Q3: whether registers change what the ordinary patch tokens know about the photo, or only remove the outliers.
- Q4: whether you know what the decoder reads from the embedding under an object, beyond "something".
- Q5: whether the colours depend on what the PCA was fitted on.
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
    metamers[layer_name] = t.cat([synthesise(feature_fn, target[i : i + 20], originals[i : i + 20].shape, steps=300, lr=0.05)[0] for i in range(0, 40, 20)])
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
   final layer: retrieval accuracy 0.600, mean cosine to its original 0.242 (to other photos: 0.017)
       layer 4: retrieval accuracy 1.000, mean cosine to its original 0.830 (to other photos: 0.027)
         noise: retrieval accuracy 0.025, mean cosine to its original -0.004 (to other photos: -0.004)</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Matching DINOv2-small's **final** layer gives photos that `dinov2-base` recognises as the right original 60% of the time (chance 2.5%), with a mean class-token cosine of 0.24 to the original (0.02 to the others).
Matching **layer 4** gives photos it recognises every time (1.00, cosine 0.83), and plain noise gets chance. So the early layer pins down
more of the photo's identity than the final one does: later layers throw away detail that the metamer then doesn't need to reproduce. (This is the opposite of the intuition that a deeper layer is a more complete description.)
</details>

## Open questions

- **Which patches matter for the metamer?** Match only the patches inside the object's mask, or only outside it. Which half does the other model need?
- **Does the untrained ViT have metamers too?** Its features keep layout and colour. Do they keep enough to fool `dinov2-base`?
- **Where do artifact tokens form?** Plot the norm ratio at each layer of `dinov2-base`, and the probe accuracy of the tokens that will be outliers, layer by layer. When do they stop being ordinary tokens?
- **Do registers carry what the outliers carried?** Take a photo, ablate each register in turn, and see which patch features change. Do the registers divide the global information between them?
- **Is there a prompt-like part inside SAM's embedding?** Replace the cells under a *second* object instead of the clicked one. Does the mask move to it?
- **SAM 2.** SAM 2 (Ravi et al., 2024) reads a video's frames and carries a memory between them. Its image embeddings come from a Hiera encoder. Replace regions of one frame's embedding and ask whether later frames' masks notice.

## What this lesson doesn't show

- **Warps, not semantic keypoints.** The correspondence score is exact because we made the warp. It says that a part keeps its features when
  the photo moves; it doesn't say that DINOv2 puts a dog's left eye and a cat's left eye in the same place, which is
  the reason people use these features. Two photos of different objects can only be scored against keypoints that humans labelled
  (SPair and CUB are the usual sets), and we haven't.
- **One size of each model.** Part 1 and 2 use `dinov2-small`; Part 3 uses the base models because the small one has no outliers
  (the quiz asks about it). Bigger DINOv2 models have more outliers, and we don't know how the
  numbers here change with them.
- **One image set, one resolution.** 1,000 COCO photos, 224 × 224 for DINOv2. Outliers depend on the photo: more of them appear in photos with large empty regions.
- **Objects, not parts.** COCO's masks cover whole objects. "The head turns the same colour" is something you can see in the PCA
  maps but that we haven't scored with part labels.
- **SAM v1 only.** One click, the base encoder, one replacement donor per photo. We saw where the decoder reads, not what it reads from there.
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
| 285 | [Brown Bear II](https://www.flickr.com/photos/derek-john-lee/9138147604/) by Derek Lee | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the photos and their dominant objects; the PCA maps; the three warps; the metamers in the Bonus |
| 785 | [Han](https://www.flickr.com/photos/nickwebb/6795644157/) by Nick J Webb | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the photos and their dominant objects; the PCA maps; SAM's masks; the metamers in the Bonus |
| 1296 | [Thai Festival 2010 - 13](https://www.flickr.com/photos/garryknight/4690487654/) by Garry Knight | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | the photos and their dominant objects; the PCA maps; the metamers in the Bonus |
| 1993 | [Hôtel Le Priori](https://www.flickr.com/photos/joeshlabotnik/3223600591/) by Joe Shlabotnik | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the photos and their dominant objects; the PCA maps; SAM's masks |
| 2006 | [image file](https://farm9.staticflickr.com/8257/8654672225_f697267374_z.jpg), author not recorded (page no longer available) | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | the photos and their dominant objects; the PCA maps; the matches between two buses; one patch and its best match |
| 5477 | [image file](https://farm3.staticflickr.com/2100/5804511453_4473d4ce98_z.jpg), author not recorded (page no longer available) | [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/) | parts, partners and outliers |
| 5529 | [Valley Off Sluice Box](https://www.flickr.com/photos/dczwick/6906499706/) by Doug Zwick | [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/) | SAM's masks |
| 8021 | [image file](https://farm7.staticflickr.com/6117/6240308255_77782d0723_z.jpg), author not recorded (page no longer available) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | SAM's masks |
| 9483 | [Richard Griffiths in Brighton University's New Usability Lab](https://www.flickr.com/photos/yandle/2986591710/) by Yandle | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | SAM's masks |
| 26926 | [Smiley Hydrant](https://www.flickr.com/photos/smalleraperture/2799068320/) by Eric Osmundson | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | parts, partners and outliers |
| 84170 | [MAN A22 SMB3012G 985 BSEP](https://www.flickr.com/photos/sgtransport/8134254727/) by SgTransport | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the photos and their dominant objects; the PCA maps; the matches between two buses; one patch and its best match |
| 154339 | [image file](https://farm6.staticflickr.com/5066/5684142028_d6d565f494_z.jpg), author not recorded (page no longer available) | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | the norm maps |
| 161820 | [කෙසෙල්](https://www.flickr.com/photos/wmharshana/5729252733/) by Harshana W | [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/) | the norm maps |
| 248810 | [untitled](https://www.flickr.com/photos/jennyellenbrown/490309492/) by jenny-bee | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the norm maps |
| 522940 | [photo's page](https://www.flickr.com/photo.gne?id=8560913618), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the norm maps |

Some Flickr pages show another licence today: 285 (all rights reserved), 1296 (CC BY 2.0). The recorded licence stays valid for copies made under it.

**What we changed:**

- The photos and their dominant objects: squashed to a square; in the second row, everything but the object is black.
- The PCA maps: squashed to a square, next to maps computed from it.
- The three warps: squashed to a square, then mirrored, cropped or rotated.
- The matches between two buses: squashed to a square, put side by side, and lines drawn on them.
- One patch and its best match: squashed to a square; a box and a heat map drawn on them.
- The norm maps: squashed to a square, next to maps computed from it.
- Parts, partners and outliers: squashed to a square, next to maps computed from it.
- SAM's masks: squashed to a square; a click and coloured masks drawn on it.
- The metamers in the Bonus: squashed to a square, next to images we optimised to have the same features.

ShareAlike: our edited versions of 1296 are under the same licence, [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/).

ShareAlike: our edited versions of 2006, 26926, 154339 are under the same licence, [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/).

NonCommercial: 2006, 5477, 5529, 26926, 154339, 161820 may not be used commercially, edited or not.

</details>
'''
