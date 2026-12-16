# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "A world with physics and occlusion", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "V-JEPA from scratch", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Latent against pixel objectives", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Released video models", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(13%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(7%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [14.2] V-JEPA and Video World Models
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-14-2.png" width="350">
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
A red ball rolls behind a grey bar and is gone for the last few frames of the clip. Does a video model still know where it is?

We'll ask on a world we generate, with small models we train ourselves and two released ones.
A linear probe reads the hidden ball's position out of V-JEPA 2's features with R² 0.47 and out of VideoMAE's with 0.46; a random network's features give 0.28, and so do the raw pixels.
The V-JEPA you build from scratch does no better than the random network (0.28 on average over two seeds).
Asked to predict the future of a clip in feature space, it retrieves the true future 13% and 6% of the time (two seeds), against 61% and 62% for the baseline that just copies the last frame it was shown. It loses, and that is a result we keep.

You will build V-JEPA and a pixel-reconstruction twin on the same network, and answer *what did each objective learn?* in one figure, with a random encoder and the raw pixels as controls.

In this section you will:

- build V-JEPA from tubelets, spatiotemporal masks, a context encoder, an EMA target and a predictor, and train it on bouncing balls;
- train the same network to reconstruct pixels instead, and compare what each objective learns about position, velocity and hidden balls;
- test both against persistence baselines that cheat: copy the last frame, or blank the future;
- extract features from released V-JEPA 2 and VideoMAE and ask the same questions, including object permanence behind the occluder;
- put every encoder on one figure, *What did each objective learn?*, next to a random encoder and raw pixels.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [14.1] I-JEPA from Scratch and [0.7] Foundations Toolkit.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A world with physics and occlusion

You'll build a small world of bouncing balls behind an occluder bar, with exact labels for position, velocity and whether a ball is hidden, and check that no clip leaks from train to test, not even backwards in time.

> ##### Learning Objectives
>
> - Implement elastic wall bounces and a geometric occlusion label, and check the label against the rendered picture
> - Understand why a time-reversed clip is the same physical clip, and implement a split audit that catches it
> - Generate a second world, Moving MNIST, from the same physics

### 2️⃣ V-JEPA from scratch

You'll build the pieces of V-JEPA on video: tubelets, spatial tube masks, a visible-only encoder, a predictor, an EMA target and the L1 loss, and train a small one.

> ##### Learning Objectives
>
> - Implement tubelet embedding, tube masks, a context encoder that drops masked tokens, and a latent predictor
> - Implement the EMA update and the L1 loss with a stop-gradient target
> - Measure whether the learned features collapsed, with and without a batch-standardised target

### 3️⃣ Latent against pixel objectives

You'll train the same network to reconstruct pixels (a VideoMAE-style twin), probe both for position, velocity and hidden balls, and test the V-JEPA predictor against persistence baselines that cheat.

> ##### Learning Objectives
>
> - Implement a pixel-reconstruction objective on the same backbone and budget
> - Implement held-out ridge probes with the penalty chosen on a dev split
> - Compare a latent predictor with copy-last-frame and blank-future baselines using a tie-aware retrieval score

### 4️⃣ Released video models

You'll extract features from released V-JEPA 2 and VideoMAE, ask the same questions, and test object permanence behind the occluder with a random-token control. Then you'll draw the signature figure of the lesson.

> ##### Learning Objectives
>
> - Implement feature extraction for a released video encoder, and map a box in the picture to tokens in its grid
> - Measure whether a hidden ball changes the tokens where it is, against tokens where nothing happens
> - Compare six encoders and two controls on the same probes and the same axes

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict what a probe reads from a model in a setting you didn't run, and how three models rank on a probe
> - Predict what longer occlusion does to the tokens of a released model, and what a 90% mask does to a scratch V-JEPA

### ☆ Bonus

Read about VideoPrism and V-JEPA 2-AC, take on open questions, and see what this lesson doesn't show.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The exercise tests run on a CPU in seconds. The lesson's own runs need a CUDA GPU: five small scratch models train for about 30 seconds each, and the two released models run on clips we render at their native size.
A full run took about 6.5 minutes on an NVIDIA RTX 5090 Laptop GPU with a peak of 2.0 GB of GPU memory, so a GPU with 4 GB should do.
The first run downloads V-JEPA 2 ViT-L (about 1.3 GB), VideoMAE-base (about 0.4 GB) and the MNIST digits (about 12 MB). Treat the difficulty ratings and time estimates as relative.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import copy
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
from torch import Tensor, nn
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "chapter14_jepa_world_models").exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter14_jepa_world_models.exercises.part2_vjepa import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ A world with physics and occlusion
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A world where the answer is known

To ask what a video model has learned, we need videos whose truth we know exactly. Our world is a unit square with two balls, one red and one blue, flying at constant speed and bouncing elastically off the four walls.
A grey **occluder bar** covers the middle half of the picture and is drawn *over* the balls, so a ball that flies behind it vanishes and comes out the other side.
Because we generate the clips, we have for every frame each ball's position, its velocity, and whether it is hidden.

That last label is what makes **object permanence** a measurable question: when the red ball is behind the bar, nothing in the pixels says where it is. A model that still knows must have carried that fact across frames.
We use 16 frames of 32 x 32 pixels for the models we train ourselves, and draw the same world at the size the released models want (256 and 224 pixels) later.

The physics comes first. A ball has a position `pos` and a velocity `vel` (both `[n, balls, 2]`, in unit-square coordinates). Each frame it moves by `vel`.
A ball is a disc of radius 0.08, so its centre must stay between 0.08 and 0.92. When a move would take it past a wall, the ball is mirrored back inside (it lands as far inside as it would have been outside) and the velocity component normal to that wall flips sign.
We record each frame's position and the velocity the ball has *in that frame*.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `simulate_bounces`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`simulate_bounces(pos0, vel0, frames)` returns `(pos, vel)`, each `[n, frames, balls, 2]`. Frame 0 is the starting state. Reflect each coordinate separately at `radius` and `1 - radius`, and keep the speed unchanged.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def simulate_bounces(pos0: Tensor, vel0: Tensor, frames: int, radius: float = utils.RADIUS) -> tuple[Tensor, Tensor]:
#     """Move balls for `frames` frames with elastic reflection at the walls. Returns positions and velocities, [n, frames, balls, 2]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def simulate_bounces(pos0: Tensor, vel0: Tensor, frames: int, radius: float = utils.RADIUS) -> tuple[Tensor, Tensor]:
    """Move balls for `frames` frames with elastic reflection at the walls. Returns positions and velocities, [n, frames, balls, 2]."""
    pos, vel = pos0.clone(), vel0.clone()
    positions, velocities = [], []
    for _ in range(frames):
        positions.append(pos)
        velocities.append(vel)
        pos = pos + vel
        too_low, too_high = pos < radius, pos > 1 - radius
        pos = t.where(too_low, 2 * radius - pos, pos)
        pos = t.where(too_high, 2 * (1 - radius) - pos, pos)
        vel = t.where(too_low | too_high, -vel, vel)
    return t.stack(positions, 1), t.stack(velocities, 1)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_simulate_bounces(simulate_bounces)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Loop over frames. After each move, `t.where(pos < radius, 2 * radius - pos, pos)` mirrors a coordinate that went too low; do the same for the high wall, and flip `vel` wherever either happened.

</details>

<details><summary>Expected output</summary>

`All tests in `test_simulate_bounces` passed!` One ball launched at 0.1 per frame from x = 0.8 passes 0.9, lands at 0.84 after the wall and then goes back to 0.74.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the occlusion label. The bar covers `x` from 0.25 to 0.75. We call a ball **hidden** when the whole disc is behind the bar, so that no pixel of it can be seen: its centre must be at least a radius inside both edges.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `hidden_by_bar`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

`hidden_by_bar(pos)` takes positions `[..., 2]` and returns a boolean `[...]`: true when the whole disc is behind the bar. Only the x coordinate matters.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def hidden_by_bar(pos: Tensor, radius: float = utils.RADIUS, bar: tuple[float, float] = utils.BAR) -> Tensor:
#     """True where the whole disc of a ball at `pos` (x, y) lies behind the bar."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def hidden_by_bar(pos: Tensor, radius: float = utils.RADIUS, bar: tuple[float, float] = utils.BAR) -> Tensor:
    """True where the whole disc of a ball at `pos` (x, y) lies behind the bar."""
    x = pos[..., 0]
    return (x - radius >= bar[0]) & (x + radius <= bar[1])
# END SOLUTION


# HIDE
if MAIN:
    tests.test_hidden_by_bar(hidden_by_bar)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

A disc is behind the bar when its left edge, `x - radius`, is past the bar's left side and its right edge, `x + radius`, is before the bar's right side.

</details>

<details><summary>Expected output</summary>

`All tests in `test_hidden_by_bar` passed!` The test also draws 200 random balls and checks that none of the ones you call hidden leaves a red pixel.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we can make the world. `make_bouncing_balls` draws random starting positions and velocities (speed between 0.025 and 0.05 per frame, any direction), runs your simulation, computes your labels, and renders the clips with `utils.render_balls`.
It returns a `BallWorld`: the videos `[n, 16, 3, 32, 32]`, positions and velocities `[n, 16, balls, 2]` and the hidden flags `[n, 16, balls]`.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass
class BallWorld:
    videos: Tensor  # [n, frames, 3, size, size], values in [0, 1]
    pos: Tensor  # [n, frames, balls, 2], (x, y) in the unit square
    vel: Tensor  # [n, frames, balls, 2], the velocity in each frame
    hidden: Tensor  # [n, frames, balls], True when the ball is completely behind the bar

    def subset(self, rows: Tensor) -> "BallWorld":
        return BallWorld(self.videos[rows], self.pos[rows], self.vel[rows], self.hidden[rows])


def make_bouncing_balls(n: int, seed: int, n_balls: int = 2, frames: int = 16, size: int = 32, occluder: bool = True) -> BallWorld:
    """`n` clips of bouncing balls: ball 0 is red, ball 1 blue, ball 2 green."""
    g = t.Generator().manual_seed(seed)
    pos0 = utils.RADIUS + (1 - 2 * utils.RADIUS) * t.rand(n, n_balls, 2, generator=g)
    speed = 0.025 + 0.025 * t.rand(n, n_balls, 1, generator=g)
    angle = 2 * np.pi * t.rand(n, n_balls, 1, generator=g)
    pos, vel = simulate_bounces(pos0, speed * t.cat([angle.cos(), angle.sin()], -1), frames)
    hidden = hidden_by_bar(pos) & occluder
    return BallWorld(utils.render_balls(pos, size, occluder), pos, vel, hidden)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

demo = make_bouncing_balls(3, seed=7)
fig = utils.plot_clip_strip(demo.videos, [f"clip {i}\nred hidden {int(demo.hidden[i, :, 0].sum())}/16" for i in range(3)], title="Bouncing balls behind an occluder bar (16 frames each)")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/world_clips.png" width="700">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Each row is one clip. The grey bar is the occluder; a ball that enters it disappears, and the title says in how many of the 16 frames the red ball was completely behind it.
The balls bounce off the walls but pass through each other: we simulate walls only, so the two balls never interact.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Leaks, and the same clip run backwards

We train on one set of clips and test on another, and the test is only fair if no test clip is a train clip in disguise.
In a world like ours a clip can hide in two ways: a copy, or the same trajectory **run backwards**.
A reversed bouncing-ball clip is a perfectly legal bouncing-ball clip (elastic bounces are time-symmetric), so a random split can put a clip in train and its reversal in test, and a model that memorised the first has seen the second.
A clip is fixed by where its balls start. A clip's reversal *starts* where it ends, so a test clip leaks if its first or its last frame has the same ball positions (to 0.01) as the first or the last frame of any training clip.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `audit_clip_splits`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`audit_clip_splits(train_pos, test_pos)` takes positions `[n, frames, balls, 2]` and returns a boolean `[n_test]`: true for each test clip that is a copy or a time reversal of a training clip.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def audit_clip_splits(train_pos: Tensor, test_pos: Tensor) -> Tensor:
#     """True for each test clip whose first or last frame matches the first or last frame of a training clip (to 0.01)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def audit_clip_splits(train_pos: Tensor, test_pos: Tensor) -> Tensor:
    """True for each test clip whose first or last frame matches the first or last frame of a training clip (to 0.01)."""
    cell = lambda frame: (frame * 100).round().long().flatten(1).tolist()
    known = {tuple(row) for row in cell(train_pos[:, 0]) + cell(train_pos[:, -1])}
    return t.tensor([tuple(first) in known or tuple(last) in known for first, last in zip(cell(test_pos[:, 0]), cell(test_pos[:, -1]))], dtype=t.bool)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_audit_clip_splits(audit_clip_splits)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Round the positions to the nearest 0.01 so they can be compared exactly, put the train clips' first and last frames in one set, and look up each test clip's first and last frames in it.

</details>

<details><summary>Expected output</summary>

`All tests in `test_audit_clip_splits` passed!` A test clip made of a training clip played backwards is flagged; a clip that only starts where another one starts is also flagged (that is the price of a cheap audit).

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_disjoint_worlds(n_train: int, n_test: int, seed: int, **kwargs) -> tuple[BallWorld, BallWorld]:
    """A train world and a test world, with every leaking test clip dropped."""
    train = make_bouncing_balls(n_train, seed, **kwargs)
    test = make_bouncing_balls(n_test + 30, seed + 1000, **kwargs)
    keep = (~audit_clip_splits(train.pos, test.pos)).nonzero()[:, 0][:n_test]
    return train, test.subset(keep)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A second world: Moving MNIST

One world can be a coincidence of its own details, so we make a second one with the same physics: **Moving MNIST**, a handwritten digit bouncing around a 64 x 64 canvas.
A digit is 28 pixels wide, so its centre has to stay 14 pixels (0.22) from every wall, and we reuse `simulate_bounces` with that radius. There is no occluder; the label we use is the digit's position and velocity.
The digits come from the MNIST training set, downloaded once.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass
class MovingMNIST:
    videos: Tensor  # [n, frames, 3, 64, 64]
    pos: Tensor  # [n, frames, 1, 2]
    vel: Tensor  # [n, frames, 1, 2]


def make_moving_mnist(n: int, seed: int, frames: int = 16, size: int = 64) -> MovingMNIST:
    """`n` clips of one MNIST digit bouncing around a `size` x `size` canvas."""
    g = t.Generator().manual_seed(seed)
    radius = 14 / size
    pos0 = radius + (1 - 2 * radius) * t.rand(n, 1, 2, generator=g)
    speed = 0.015 + 0.015 * t.rand(n, 1, 1, generator=g)
    angle = 2 * np.pi * t.rand(n, 1, 1, generator=g)
    pos, vel = simulate_bounces(pos0, speed * t.cat([angle.cos(), angle.sin()], -1), frames, radius=radius)
    return MovingMNIST(utils.render_digits(utils.load_mnist_digits(n, seed), pos[:, :, 0], size), pos, vel)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

mnist_demo = make_moving_mnist(2, seed=3)
fig = utils.plot_clip_strip(mnist_demo.videos, ["digit 0", "digit 1"], title="Moving MNIST: one digit, same elastic walls")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/moving_mnist.png" width="700">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A world we generate has exact labels: position, velocity and a geometric hidden flag, and we checked the flag against the picture.
- A split audit has to know the symmetries of the world: a reversed clip is the same physical clip.
- The same `simulate_bounces` makes a second world, Moving MNIST, so later results can be checked on more than one world.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ V-JEPA from scratch
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What V-JEPA does

An image JEPA (14.1) hides some patches and predicts their *features*, not their pixels. V-JEPA does the same for video, and three details differ.

- **Tubelets.** A video is cut into small blocks of space and time, here 2 frames x 4 x 4 pixels. Each block becomes one token, so our 16 frames of 32 x 32 pixels make 8 x 8 x 8 = 512 tokens.
- **Tube masks.** If we hid a random patch in one frame, the model could copy it from the next frame. V-JEPA hides the same spatial region in *every* frame, a tube through time, so the model has to infer the hidden region from what surrounds it.
- **Visible-only encoding.** The context encoder never sees the masked tokens, not even as blanks. A predictor then receives the encoder's tokens plus one learned **mask token** for each position it must predict, and outputs a feature for each.

The target is the **EMA target encoder**'s feature of the same tokens, computed on the whole clip, with no gradient (14.1 showed what goes wrong without the stop-gradient and the moving average). The loss is the mean absolute difference.
We'll build the pieces in that order, then train.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `TubeletEmbedding`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`TubeletEmbedding(d_model, tubelet=(2, 4, 4))` is a module. Its input is `[n, frames, 3, H, W]`; its output is `[n, tokens, d_model]` with tokens ordered by time slice, then row, then column. One 3D convolution with kernel = stride = the tubelet does it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class TubeletEmbedding(nn.Module):
#     def __init__(self, d_model: int, tubelet: tuple[int, int, int] = (2, 4, 4)):
#         super().__init__()
#         raise NotImplementedError()
#
#     def forward(self, videos: Tensor) -> Tensor:
#         """[n, frames, 3, H, W] -> [n, tokens, d_model]."""
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class TubeletEmbedding(nn.Module):
    def __init__(self, d_model: int, tubelet: tuple[int, int, int] = (2, 4, 4)):
        super().__init__()
        self.proj = nn.Conv3d(3, d_model, tubelet, stride=tubelet)

    def forward(self, videos: Tensor) -> Tensor:
        """[n, frames, 3, H, W] -> [n, tokens, d_model]."""
        x = self.proj(videos.permute(0, 2, 1, 3, 4))  # Conv3d wants channels before time: [n, d, T', H', W']
        return x.flatten(2).transpose(1, 2)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_tubelet_embedding(TubeletEmbedding)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`nn.Conv3d(3, d_model, tubelet, stride=tubelet)` expects `[n, 3, frames, H, W]`; permute the input first. `flatten(2)` merges time, height and width in that order.

</details>

<details><summary>Expected output</summary>

`All tests in `test_tubelet_embedding` passed!` Eight frames of 16 x 16 pixels with 2 x 4 x 4 tubelets give 4 x 4 x 4 = 64 tokens.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the mask. A **tube mask** is a spatial mask, repeated through time (`utils.expand_tube_mask` does the repeating).
We build the spatial part from random rectangles on the token grid (here 8 x 8): keep adding a rectangle of random height and width (2 to half the grid) at a random position until the masked share reaches `mask_ratio`.
Never let a rectangle hide the whole grid, because some context must remain, and use the `generator` for every random draw so a run can be repeated.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `sample_tube_mask`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`sample_tube_mask(grid_hw, mask_ratio, generator)` returns a boolean `[height, width]` tensor, true where masked, covering at least `mask_ratio` of the grid and never all of it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def sample_tube_mask(grid_hw: tuple[int, int], mask_ratio: float, generator: t.Generator) -> Tensor:
#     """A random union of rectangles on a height x width token grid, covering at least `mask_ratio` of it (True = masked)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def sample_tube_mask(grid_hw: tuple[int, int], mask_ratio: float, generator: t.Generator) -> Tensor:
    """A random union of rectangles on a height x width token grid, covering at least `mask_ratio` of it (True = masked)."""
    height, width = grid_hw
    mask = t.zeros(height, width, dtype=t.bool)
    draw = lambda low, high: int(t.randint(low, high, (1,), generator=generator))
    while mask.float().mean() < mask_ratio:
        h, w = draw(2, max(3, height // 2 + 1)), draw(2, max(3, width // 2 + 1))
        top, left = draw(0, height - h + 1), draw(0, width - w + 1)
        proposal = mask.clone()
        proposal[top : top + h, left : left + w] = True
        if not proposal.all():
            mask = proposal
    return mask
# END SOLUTION


# HIDE
if MAIN:
    tests.test_sample_tube_mask(sample_tube_mask)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Loop `while mask.float().mean() < mask_ratio`. Draw a height, a width, a top and a left with `t.randint(low, high, (1,), generator=generator)`, set that block of a copy of the mask to `True`, and keep the copy unless it covers everything.

</details>

<details><summary>Expected output</summary>

`All tests in `test_sample_tube_mask` passed!` Masks at 30%, 60% and 90% each cover at least their ratio and leave some of the grid visible.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The encoder takes the clip and the indices of the tokens it may see. It embeds all tubelets, adds a fixed position code (`utils.sincos_3d`, so each token knows where and when it is), **keeps only the visible tokens**, runs a few transformer blocks (`utils.Block`) and normalises.
Dropping the masked tokens before attention is the whole point: if they were only zeroed, the model could still see where the mask is.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `VideoEncoder`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`VideoEncoder(grid, d_model, depth, heads)` has `forward(videos, visible_idx=None)`. With `visible_idx=None` it returns every token `[n, tokens, d_model]`; with indices it returns only those tokens, `[n, len(visible_idx), d_model]`, and pixels under the mask must not influence them.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class VideoEncoder(nn.Module):
#     def __init__(self, grid: tuple[int, int, int], d_model: int = 96, depth: int = 3, heads: int = 4, tubelet: tuple[int, int, int] = (2, 4, 4)):
#         super().__init__()
#         raise NotImplementedError()
#
#     def forward(self, videos: Tensor, visible_idx: Tensor | None = None) -> Tensor:
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class VideoEncoder(nn.Module):
    def __init__(self, grid: tuple[int, int, int], d_model: int = 96, depth: int = 3, heads: int = 4, tubelet: tuple[int, int, int] = (2, 4, 4)):
        super().__init__()
        self.embed = TubeletEmbedding(d_model, tubelet)
        self.register_buffer("pos", utils.sincos_3d(grid, d_model), persistent=False)
        self.blocks = nn.ModuleList(utils.Block(d_model, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, videos: Tensor, visible_idx: Tensor | None = None) -> Tensor:
        x = self.embed(videos) + self.pos
        if visible_idx is not None:
            x = x[:, visible_idx]  # drop the masked tokens before any attention
        for block in self.blocks:
            x = block(x)
        return self.norm(x)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_video_encoder(VideoEncoder)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Embed, add `self.pos` (`[tokens, d_model]`, broadcast over the batch), then `x[:, visible_idx]` before the blocks.

</details>

<details><summary>Expected output</summary>

`All tests in `test_video_encoder` passed!` The test edits a masked tubelet and checks that the visible tokens do not move.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The **predictor** is a smaller transformer. Its input is the encoder's visible tokens (projected to the predictor's narrower width and given their position codes) plus one learned mask token for each masked position, with that position's code added.
It runs the blocks over all of them together, keeps the outputs at the mask-token slots, and projects them to `out_dim` (the encoder's width for V-JEPA; Part 3 will use another).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `VideoPredictor`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`VideoPredictor(grid, d_model, d_pred, depth, heads, out_dim)` has `forward(context, visible_idx, masked_idx)`: `context` is `[n, len(visible_idx), d_model]` and the result is `[n, len(masked_idx), out_dim]`.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class VideoPredictor(nn.Module):
#     def __init__(self, grid: tuple[int, int, int], d_model: int = 96, d_pred: int = 64, depth: int = 2, heads: int = 4, out_dim: int | None = None):
#         super().__init__()
#         raise NotImplementedError()
#
#     def forward(self, context: Tensor, visible_idx: Tensor, masked_idx: Tensor) -> Tensor:
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class VideoPredictor(nn.Module):
    def __init__(self, grid: tuple[int, int, int], d_model: int = 96, d_pred: int = 64, depth: int = 2, heads: int = 4, out_dim: int | None = None):
        super().__init__()
        self.inp = nn.Linear(d_model, d_pred)
        self.mask_token = nn.Parameter(t.zeros(1, 1, d_pred))
        self.register_buffer("pos", utils.sincos_3d(grid, d_pred), persistent=False)
        self.blocks = nn.ModuleList(utils.Block(d_pred, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d_pred)
        self.out = nn.Linear(d_pred, out_dim or d_model)

    def forward(self, context: Tensor, visible_idx: Tensor, masked_idx: Tensor) -> Tensor:
        visible = self.inp(context) + self.pos[visible_idx]
        masked = self.mask_token.expand(len(context), len(masked_idx), -1) + self.pos[masked_idx]
        x = t.cat([visible, masked], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x[:, -len(masked_idx) :]))
# END SOLUTION


# HIDE
if MAIN:
    tests.test_video_predictor(VideoPredictor)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Project the context to `d_pred` and add `self.pos[visible_idx]`; the mask tokens are `self.mask_token` expanded to the batch, plus `self.pos[masked_idx]`. Concatenate visible first, then masked, and read the last `len(masked_idx)` outputs.

</details>

<details><summary>Expected output</summary>

`All tests in `test_video_predictor` passed!` Predicting token 1 alone and token 2 alone from the same context gives different outputs, because the mask tokens carry their positions.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Two small functions are left. The **EMA update** moves each target parameter a little towards the online one, $\theta' \leftarrow m\,\theta' + (1-m)\,\theta$, and does not touch the online network.
The **loss** is the mean absolute difference between the prediction and the target, where the target is detached so that no gradient reaches the EMA encoder.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ema_update and vjepa_l1_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`ema_update(target, online, momentum)` updates `target`'s parameters in place. `vjepa_l1_loss(pred, target)` returns the mean absolute error, one number, with the target detached.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @t.no_grad()
# def ema_update(target: nn.Module, online: nn.Module, momentum: float) -> None:
#     """target <- momentum * target + (1 - momentum) * online, parameter by parameter."""
#     raise NotImplementedError()
#
#
# def vjepa_l1_loss(pred: Tensor, target: Tensor) -> Tensor:
#     """Mean absolute error between the prediction and the (detached) target."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.no_grad()
def ema_update(target: nn.Module, online: nn.Module, momentum: float) -> None:
    """target <- momentum * target + (1 - momentum) * online, parameter by parameter."""
    for p_target, p_online in zip(target.parameters(), online.parameters()):
        p_target.mul_(momentum).add_(p_online.detach(), alpha=1 - momentum)


def vjepa_l1_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Mean absolute error between the prediction and the (detached) target."""
    return (pred - target.detach()).abs().mean()
# END SOLUTION


# HIDE
if MAIN:
    tests.test_ema_and_l1(ema_update, vjepa_l1_loss)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`p.mul_(m).add_(q, alpha=1 - m)` updates in place. For the loss, `.detach()` the target first, then `(pred - target).abs().mean()`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_ema_and_l1` passed!` Momentum 0.75 takes a target weight of 1 and an online weight of 3 to 1.5.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The whole model, and a question about the target

`SmallVJEPA` holds three modules: the **context encoder** (trained), the **target encoder** (a frozen copy that only moves by EMA) and the **predictor**. Its `loss(videos, mask)` does one V-JEPA step on a batch, where `mask` is a flat boolean `[tokens]` (True = masked) shared by the batch:

1. the context encoder sees the visible tokens only;
2. the target encoder sees the *whole* clip, with no gradient, and we keep its outputs at the masked positions;
3. the predictor maps the context tokens to a prediction for each masked position, and the L1 loss compares it with the target.

The target needs one more choice. The V-JEPA papers layer-normalise it, each token on its own. On our small world we'll find that this can fail, so `target_norm` lets you build both:
`"layer"` is that layer norm over the feature axis, and `"batch"` standardises each feature across the clips in the batch (subtract the batch mean, divide by the batch standard deviation plus 0.001, separately for every token and feature).
The second one cannot be satisfied by the same constant for every clip, because its target always has unit variance across clips. We'll measure what each does to the features.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `SmallVJEPA`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

`SmallVJEPA(grid, d_model, depth, heads, momentum, target_norm)` with `.loss(videos, mask)`, `.after_step()` (the EMA update) and `.features(videos)` (the target encoder's tokens for a whole clip). Build `context_encoder`, `target_encoder` (a deep copy with gradients off) and `predictor`.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class SmallVJEPA(nn.Module):
#     def __init__(self, grid: tuple[int, int, int], d_model: int = 96, depth: int = 3, heads: int = 4, momentum: float = 0.99, target_norm: str = "batch"):
#         super().__init__()
#         raise NotImplementedError()
#
#     def loss(self, videos: Tensor, mask: Tensor) -> Tensor:
#         """One V-JEPA loss on a batch; `mask` is a flat boolean [tokens], True = masked."""
#         raise NotImplementedError()
#
#     def after_step(self) -> None:
#         raise NotImplementedError()
#
#     def features(self, videos: Tensor) -> Tensor:
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class SmallVJEPA(nn.Module):
    def __init__(self, grid: tuple[int, int, int], d_model: int = 96, depth: int = 3, heads: int = 4, momentum: float = 0.99, target_norm: str = "batch"):
        super().__init__()
        self.grid, self.momentum, self.target_norm = grid, momentum, target_norm
        self.context_encoder = VideoEncoder(grid, d_model, depth, heads)
        self.target_encoder = copy.deepcopy(self.context_encoder).requires_grad_(False)
        self.predictor = VideoPredictor(grid, d_model, heads=heads)

    def loss(self, videos: Tensor, mask: Tensor) -> Tensor:
        """One V-JEPA loss on a batch; `mask` is a flat boolean [tokens], True = masked."""
        visible_idx, masked_idx = (~mask).nonzero()[:, 0], mask.nonzero()[:, 0]
        context = self.context_encoder(videos, visible_idx)
        with t.no_grad():
            z = self.target_encoder(videos)[:, masked_idx]
            if self.target_norm == "layer":
                target = F.layer_norm(z, z.shape[-1:])
            else:
                target = (z - z.mean(0)) / (z.std(0) + 1e-3)
        return vjepa_l1_loss(self.predictor(context, visible_idx, masked_idx), target)

    def after_step(self) -> None:
        ema_update(self.target_encoder, self.context_encoder, self.momentum)

    def features(self, videos: Tensor) -> Tensor:
        return self.target_encoder(videos)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_small_vjepa(SmallVJEPA)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`copy.deepcopy(self.context_encoder).requires_grad_(False)` is the target. Inside `t.no_grad()`, run the target encoder on the whole clip and index its tokens with `masked_idx`. For the batch target, `z.mean(0)` and `z.std(0)` reduce over the clip axis only.

</details>

<details><summary>Expected output</summary>

`All tests in `test_small_vjepa` passed!` The test checks that no gradient reaches the target encoder and that editing masked pixels changes the loss (through the target) but not what the context encoder sees.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Training

The training loop is plumbing and we give it to you.
Each step samples a batch of clips, one tube mask for the whole batch (`mask_ratio` of the token grid, repeated through time), computes the loss in bf16 on the GPU, takes an AdamW step with a one-cycle learning-rate schedule, clips the gradient norm and calls `after_step` for the EMA.
It works for any model with `loss`, `after_step` and `grid`, so Part 3 reuses it for the pixel objective.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

GRID = (8, 8, 8)  # token grid of a 16-frame, 32 x 32 clip with 2 x 4 x 4 tubelets


def train_video_model(model: nn.Module, videos: Tensor, steps: int, batch_size: int = 64, lr: float = 1e-3, mask_ratio: float = 0.6, seed: int = 0) -> list[float]:
    """Train `model` on `videos` [n, frames, 3, H, W] with tube masks; returns the loss at every step."""
    g = t.Generator().manual_seed(seed)
    model.to(device).train()
    videos = videos.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = t.optim.AdamW(params, lr=lr, weight_decay=0.04)
    schedule = t.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    losses = []
    for _ in tqdm(range(steps), leave=False):
        batch = videos[t.randint(0, len(videos), (batch_size,), generator=g).to(device)]
        mask = utils.expand_tube_mask(sample_tube_mask(model.grid[1:], mask_ratio, g), model.grid[0]).to(device)
        with t.autocast(device.type, dtype=t.bfloat16, enabled=device.type == "cuda"):
            loss = model.loss(batch, mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        schedule.step()
        model.after_step()
        losses.append(loss.item())
    return losses


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We train on 2400 clips that nobody labels, for 3000 steps, and keep a separate 1200-clip world for probing. Three models: V-JEPA with the batch-standardised target on two seeds, and V-JEPA with the layer-norm target on one.
Afterwards we ask the cheapest question about any self-supervised model: do its features still differ from clip to clip? We measure the standard deviation across clips of each token's features, averaged over tokens and features.
A model that collapsed to the same output for every clip has a standard deviation near zero, even while its loss looks wonderful.

**Make a prediction first:** which of the two targets gives the lower training loss at the end, and which gives features that differ more from clip to clip?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

STEPS = 3000
train_world = make_bouncing_balls(2400, seed=0)
probe_world, retrieval_world = make_disjoint_worlds(1200, 300, seed=1)


def clip_feature_std(model, videos: Tensor) -> float:
    """Standard deviation across clips of every token feature, averaged: near zero means every clip gets the same features."""
    model.eval()
    with t.no_grad():
        tokens = t.cat([model.features(videos[i : i + 200].to(device)).float().cpu() for i in range(0, len(videos), 200)])
    return tokens.std(0).mean().item()


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

vjepa_models, vjepa_losses = {}, {}
for name, seed, target_norm in [("V-JEPA, batch target, seed 0", 0, "batch"), ("V-JEPA, batch target, seed 1", 1, "batch"), ("V-JEPA, layer-norm target, seed 0", 0, "layer")]:
    t.manual_seed(seed)
    start = time.perf_counter()
    model = SmallVJEPA(GRID, target_norm=target_norm)
    vjepa_losses[name] = train_video_model(model, train_world.videos, STEPS, seed=seed)
    vjepa_models[name] = model.eval()
    print(f"{name}: final loss {np.mean(vjepa_losses[name][-100:]):.4f}, feature std across clips {clip_feature_std(model, probe_world.videos):.4f}, {time.perf_counter() - start:.0f} s")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">V-JEPA, batch target, seed 0: final loss 0.5141, feature std across clips 0.7069, 29 s
V-JEPA, batch target, seed 1: final loss 0.4697, feature std across clips 0.8609, 26 s
V-JEPA, layer-norm target, seed 0: final loss 0.0043, feature std across clips 0.0070, 26 s</pre>

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for name, losses in vjepa_losses.items():
    axes[0].plot(np.convolve(losses, np.ones(50) / 50, mode="valid"), label=name)
axes[0].set(xlabel="training step", ylabel="L1 loss (50-step average)", title="The loss alone cannot tell the targets apart", yscale="log")
axes[0].legend(fontsize=8)
stds = {name: clip_feature_std(m, probe_world.videos) for name, m in vjepa_models.items()}
axes[1].bar(range(len(stds)), list(stds.values()), color=["#1b6ca8", "#6aa6d8", "#c0392b"])
axes[1].set_xticks(range(len(stds)), ["batch\nseed 0", "batch\nseed 1", "layer norm\nseed 0"])
axes[1].set(ylabel="feature std across clips", title="Do the features still depend on the clip?")
fig.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/training_curves.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Both V-JEPA runs with the batch-standardised target end near a loss of 0.5, and their features differ from clip to clip (standard deviation 0.71 and 0.86). The layer-norm target reaches a loss of 0.004, over a hundred times lower, and its features hardly depend on the clip at all (0.007).
Nothing is wrong with the optimiser: the encoder found a shortcut. If every clip gets almost the same features, the target for a masked token is almost the same for every clip, so the predictor can output that constant and the loss goes to zero.
This is **feature collapse**, and the loss curve gives no hint of it: the lower loss belongs to the collapsed model.
The batch-standardised target forbids the shortcut, because its variance across clips is one by construction, so the loss stays high and the features stay informative.
This is a change from the papers, which layer-normalise the target; at our scale it is the change that makes the objective work, and we keep it for the rest of the lesson.
The pixel-MAE of Part 3 has features with a small spread too (about 0.02), but a pixel loss cannot be satisfied by a constant, so there it is only a scale.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- V-JEPA on video is I-JEPA with tubelet tokens and tube masks: the same region is hidden in every frame, and the context encoder never sees masked tokens.
- The loss is an L1 distance to an EMA target encoder's features. It does not look at pixels at all.
- A low loss is not evidence of learning: a target that every clip can match with one constant gives a tiny loss and features that no longer depend on the clip. Measure the feature variation, as we did.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Latent against pixel objectives
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The same network, a different target

V-JEPA predicts the *features* of what it cannot see. The older idea, from masked autoencoders and VideoMAE, predicts the *pixels*. The two make different bets.
A pixel target rewards getting every detail right, including the ones that don't matter; a latent target lets the target encoder decide which details are worth predicting, at the price that there is no fixed answer to compare with.

To compare them fairly we keep everything else the same: the same encoder class (`VideoEncoder`), the same tube masks, the same 2400 clips, the same 3000 steps and the same optimiser. Only the head and the target change.
The decoder is a `VideoPredictor` with `out_dim = 96`, the number of pixel values in one 2 x 4 x 4 x 3 tubelet, and the target is those pixels for the masked tubelets, **normalised within each tubelet** (subtract its mean, divide by its standard deviation plus a small constant), as in the VideoMAE paper.
The loss is the mean squared error.
`utils.patchify_video` cuts a clip into tubelets in the same order as the tokens.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `PixelMAE`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

`PixelMAE(grid, d_model, depth, heads)` has the same interface as `SmallVJEPA`: `.loss(videos, mask)`, `.after_step()` (nothing to do) and `.features(videos)` (the encoder's tokens for a whole clip).
The encoder sees the visible tokens only; the decoder predicts normalised pixels for the masked ones.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class PixelMAE(nn.Module):
#     def __init__(self, grid: tuple[int, int, int], d_model: int = 96, depth: int = 3, heads: int = 4):
#         super().__init__()
#         raise NotImplementedError()
#
#     def loss(self, videos: Tensor, mask: Tensor) -> Tensor:
#         """Mean squared error between decoded and per-tubelet-normalised pixels of the masked tubelets."""
#         raise NotImplementedError()
#
#     def after_step(self) -> None:
#         pass
#
#     def features(self, videos: Tensor) -> Tensor:
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class PixelMAE(nn.Module):
    def __init__(self, grid: tuple[int, int, int], d_model: int = 96, depth: int = 3, heads: int = 4):
        super().__init__()
        self.grid = grid
        self.encoder = VideoEncoder(grid, d_model, depth, heads)
        self.decoder = VideoPredictor(grid, d_model, heads=heads, out_dim=2 * 4 * 4 * 3)

    def loss(self, videos: Tensor, mask: Tensor) -> Tensor:
        """Mean squared error between decoded and per-tubelet-normalised pixels of the masked tubelets."""
        visible_idx, masked_idx = (~mask).nonzero()[:, 0], mask.nonzero()[:, 0]
        target = utils.patchify_video(videos)[:, masked_idx]
        target = (target - target.mean(-1, keepdim=True)) / (target.var(-1, keepdim=True) + 1e-6).sqrt()
        decoded = self.decoder(self.encoder(videos, visible_idx), visible_idx, masked_idx)
        return F.mse_loss(decoded, target)

    def after_step(self) -> None:
        pass

    def features(self, videos: Tensor) -> Tensor:
        return self.encoder(videos)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_pixel_mae(PixelMAE)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Same pattern as `SmallVJEPA.loss`, with two changes: the target is `utils.patchify_video(videos)[:, masked_idx]` normalised over its last axis, and there is no target encoder, so nothing is frozen.

</details>

<details><summary>Expected output</summary>

`All tests in `test_pixel_mae` passed!` Changing the masked pixels changes the loss; the decoder is trained from the encoder's visible tokens only.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

mae_models, mae_losses = {}, {}
for seed in [0, 1]:
    t.manual_seed(seed)
    start = time.perf_counter()
    model = PixelMAE(GRID)
    mae_losses[seed] = train_video_model(model, train_world.videos, STEPS, seed=seed)
    mae_models[seed] = model.eval()
    print(f"pixel-MAE, seed {seed}: final loss {np.mean(mae_losses[seed][-100:]):.4f}, feature std across clips {clip_feature_std(model, probe_world.videos):.4f}, {time.perf_counter() - start:.0f} s")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">pixel-MAE, seed 0: final loss 0.0495, feature std across clips 0.0162, 19 s
pixel-MAE, seed 1: final loss 0.0491, feature std across clips 0.0191, 19 s</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What can a linear probe read out?

A representation is only as good as what you can read out of it, so we probe.
For each clip we pool the token features into a coarse grid of cells (2 time halves x 4 x 4 positions, so a cell is a block of 8 frames and 8 x 8 pixels), flatten, and fit a ridge regression to three labels of the **red ball in the last frame**:

- **position** `(x, y)`, over all clips;
- **velocity** `(vx, vy)`, over all clips;
- **occluded position**: its position, fit and scored on the clips where the red ball is completely hidden in the last frame (about a third of all clips).

Every probe is scored by **R²** on clips it was not fit on. The clips are split 60% fit, 20% dev and 20% test. The ridge penalty is chosen from a fixed list by the dev R², then the probe is refit on fit + dev and scored once on test.
(`utils.ridge_predict` does the regression in its dual form and `utils.r2_score` is the score; [0.7](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) built probes like this.)
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `state_probes`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

`state_probes(features, pos, vel, hidden, seed=0, ridges=...)` takes pooled features `[n, D]`, the red ball's last-frame position and velocity `[n, 2]` and its hidden flag `[n]`, and returns `{"position": r2, "velocity": r2, "occluded position": r2}`.
Use `t.randperm(n, generator=...)` for a reproducible 60/20/20 split.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def state_probes(features: Tensor, pos: Tensor, vel: Tensor, hidden: Tensor, seed: int = 0, ridges: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0)) -> dict[str, float]:
#     """Held-out R^2 of ridge probes for the last-frame position, velocity and hidden-ball position."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def state_probes(features: Tensor, pos: Tensor, vel: Tensor, hidden: Tensor, seed: int = 0, ridges: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0)) -> dict[str, float]:
    """Held-out R^2 of ridge probes for the last-frame position, velocity and hidden-ball position."""
    n = len(features)
    order = t.randperm(n, generator=t.Generator().manual_seed(seed))
    fit, dev, test = order[: int(0.6 * n)], order[int(0.6 * n) : int(0.8 * n)], order[int(0.8 * n) :]
    features = features.double()
    scores = {}
    for name, labels, keep in [("position", pos, t.ones(n, dtype=t.bool)), ("velocity", vel, t.ones(n, dtype=t.bool)), ("occluded position", pos, hidden)]:
        fit_rows, dev_rows, test_rows = (idx[keep[idx]] for idx in (fit, dev, test))
        if len(fit_rows) < 10 or len(test_rows) < 5:
            scores[name] = float("nan")
            continue
        labels = labels.double()
        best = max(ridges, key=lambda r: utils.r2_score(utils.ridge_predict(features[fit_rows], labels[fit_rows], features[dev_rows], r), labels[dev_rows]))
        both = t.cat([fit_rows, dev_rows])
        scores[name] = utils.r2_score(utils.ridge_predict(features[both], labels[both], features[test_rows], best), labels[test_rows])
    return scores
# END SOLUTION


# HIDE
if MAIN:
    tests.test_state_probes(state_probes)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Split once with a seeded `randperm`. For each label, restrict every split to the rows the label applies to (`idx[keep[idx]]`), pick the ridge with the best dev R², refit on fit + dev and score on test. The test rows must not influence the choice of ridge.

</details>

<details><summary>Expected output</summary>

`All tests in `test_state_probes` passed!` Features that contain the labels score near 1; pure noise scores near 0, because the score is on clips the probe never saw.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** which encoder will decode the red ball's **velocity** better, the latent-prediction one (V-JEPA) or the pixel-reconstruction one (MAE)?
And how will both compare with a **random encoder**, the same network with its weights left at initialisation? (Careful: a random network still keeps a lot of information about the picture.)
We also give the probe the **raw pixels** pooled into the same cells, so that we can see what the encoders add to the picture itself.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def pooled_features(encode, videos: Tensor, grid: tuple[int, int, int] = GRID, cells: tuple[int, int, int] = (2, 4, 4)) -> Tensor:
    """Run `encode` (clips -> [n, tokens, d]) on `videos` in chunks and pool the token grid into `cells`: [n, cells * d]."""
    out = []
    with t.no_grad():
        for i in range(0, len(videos), 200):
            tokens = encode(videos[i : i + 200].to(device)).float().cpu()
            out.append(utils.pool_cells(tokens.reshape(len(tokens), *grid, -1), cells))
    return t.cat(out)


def last_frame_labels(world, ball: int = 0) -> tuple[Tensor, Tensor, Tensor]:
    """Position, velocity and hidden flag of one ball in the last frame."""
    return world.pos[:, -1, ball], world.vel[:, -1, ball], world.hidden[:, -1, ball]


PROBE_LABELS = last_frame_labels(probe_world)
scratch_probes: dict[str, dict[str, float]] = {}
scratch_features = {}
for name, model in vjepa_models.items():
    scratch_features[name] = pooled_features(model.features, probe_world.videos)
for seed, model in mae_models.items():
    scratch_features[f"pixel-MAE, seed {seed}"] = pooled_features(model.features, probe_world.videos)
for name, feats in scratch_features.items():
    scratch_probes[name] = state_probes(feats, *PROBE_LABELS)
t.manual_seed(0)
random_encoder = SmallVJEPA(GRID).to(device).eval()
scratch_probes["random encoder"] = state_probes(pooled_features(random_encoder.features, probe_world.videos), *PROBE_LABELS)
scratch_probes["raw pixels"] = state_probes(utils.pool_pixels(probe_world.videos), *PROBE_LABELS)
print(f"{'encoder':36s} {'position':>9s} {'velocity':>9s} {'occluded position':>18s}")
for name, scores in scratch_probes.items():
    print(f"{name:36s} {scores['position']:9.3f} {scores['velocity']:9.3f} {scores['occluded position']:18.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">encoder                               position  velocity  occluded position
V-JEPA, batch target, seed 0             0.684     0.324              0.266
V-JEPA, batch target, seed 1             0.670     0.425              0.298
V-JEPA, layer-norm target, seed 0        0.698     0.340              0.247
pixel-MAE, seed 0                        0.699     0.340              0.268
pixel-MAE, seed 1                        0.670     0.355              0.222
random encoder                           0.709     0.340              0.282
raw pixels                               0.618     0.311              0.276</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Start with velocity. The pixel-MAE decodes it at R² 0.34 and 0.36 (two seeds), V-JEPA at 0.32 and 0.43, the random encoder at 0.34, and the raw pixels, with no encoder at all, at 0.31.
Neither objective made velocity much more readable than a random network does.
Position and occluded position tell the same story: every scratch encoder lands within a few hundredths of the random encoder (position 0.67 to 0.70 against 0.71; occluded position 0.22 to 0.30 against 0.28).
The V-JEPA numbers are not stable. The GPU is not bit-exact and this objective amplifies the difference, so when we rerun the whole notebook the same seed gives probe scores that move by a few tenths. Read the pattern, not the second digit.
The layer-norm model, the collapsed one, probes as well as the random encoder (0.70, 0.34, 0.25): its features are nearly constant across clips, but what variation is left is still a function of the picture, and the probe standardises features before it fits.
**A probe does not see a collapse**, which is why Part 2 measured the feature spread directly.
On a world this simple a random network plus a ridge probe is a strong baseline, and at this scale neither objective beats it. Part 4 asks whether models trained at scale do.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Controls that cheat: copy the last frame, blank the future

A world model is supposed to predict the future, so the real test of V-JEPA's predictor is a **future mask**: show the first 12 frames (6 of the 8 time slices of tokens) and ask for the features of the last 4 frames (the last 2 slices), a mask the model never trained on.
We score predicted features against the target encoder's features of the true future by **retrieval**: for each of 300 test clips, is the true future's feature the nearest of the 300 to the predicted one?

A prediction can look good for the wrong reason, so we need baselines that cheat. Both use the same target encoder, on a *doctored clip* in place of a prediction:

- **copy-last-frame**: the last 4 frames are replaced with copies of frame 11. This is the persistence baseline: "nothing moves".
- **blank-future**: the last 4 frames are replaced with an empty background. It contains no information about the future at all.

If the predictor learned dynamics it must beat both.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `persistence_videos`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

`persistence_videos(videos, context_frames=12)` returns `(copy, blank)`, two clips of the same shape as `videos`. Both keep the first `context_frames` frames.
In `copy` every later frame repeats frame `context_frames - 1`; in `blank` every later frame is `utils.BACKGROUND` everywhere. Do not modify the input.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def persistence_videos(videos: Tensor, context_frames: int = 12) -> tuple[Tensor, Tensor]:
#     """(copy-last-frame, blank-future) versions of `videos` [n, frames, 3, H, W]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def persistence_videos(videos: Tensor, context_frames: int = 12) -> tuple[Tensor, Tensor]:
    """(copy-last-frame, blank-future) versions of `videos` [n, frames, 3, H, W]."""
    last = videos[:, context_frames - 1 : context_frames].expand(-1, videos.shape[1] - context_frames, -1, -1, -1)
    copy = t.cat([videos[:, :context_frames], last], dim=1)
    blank = t.cat([videos[:, :context_frames], t.full_like(last, utils.BACKGROUND)], dim=1)
    return copy, blank
# END SOLUTION


# HIDE
if MAIN:
    tests.test_persistence_videos(persistence_videos)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Slice out the last context frame with `videos[:, k - 1 : k]` (keeping the time axis), `expand` it over the future frames and `t.cat` along dim 1; `t.full_like` makes the blank frames.

</details>

<details><summary>Expected output</summary>

`All tests in `test_persistence_videos` passed!`

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Retrieval needs care, for two reasons. First, features from a network share a large component that is the same for every clip (the position code, the background), and cosine similarity would be dominated by it, so we **subtract the gallery mean** from queries and gallery before the cosine.
Second, ties: if several gallery items are equally close (for example when every blank-future clip gives identical features) the query is not "right". It gets credit $1/k$ when $k$ items tie for the best, which is the expected accuracy of breaking the tie at random.
Queries and gallery are flattened token features, `[n, ...]`, with row $i$ of each belonging to clip $i$.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `future_retrieval`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`future_retrieval(queries, gallery)` returns top-1 retrieval accuracy as a float: the mean over clips of (1/k if the true gallery row is among the k best cosines, else 0), after subtracting the gallery mean from both and flattening everything after the first axis.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def future_retrieval(queries: Tensor, gallery: Tensor) -> float:
#     """Top-1 retrieval accuracy of `queries` against `gallery` (row i matches row i), centred on the gallery mean, with ties shared."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def future_retrieval(queries: Tensor, gallery: Tensor) -> float:
    """Top-1 retrieval accuracy of `queries` against `gallery` (row i matches row i), centred on the gallery mean, with ties shared."""
    mean = gallery.flatten(1).double().mean(0)
    q = F.normalize(queries.flatten(1).double() - mean, dim=-1)
    g = F.normalize(gallery.flatten(1).double() - mean, dim=-1)
    sims = q @ g.T
    own = sims.diagonal()[:, None]
    strictly_better = (sims > own + 1e-9).sum(1)
    tied = ((sims - own).abs() <= 1e-9).sum(1)  # includes the true item itself
    return float(((strictly_better == 0).double() / tied).mean())
# END SOLUTION


# HIDE
if MAIN:
    tests.test_future_retrieval(future_retrieval)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`sims[i, j]` is the cosine of query i with gallery j and `sims.diagonal()` the true match. The true item is a winner if nothing is strictly better; divide by the number of items within 1e-9 of it.

</details>

<details><summary>Expected output</summary>

`All tests in `test_future_retrieval` passed!` A query tied with all four identical gallery rows scores 0.25.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

future = utils.future_mask(GRID, 2).to(device)
visible_idx, masked_idx = (~future).nonzero()[:, 0], future.nonzero()[:, 0]
retrieval_videos = retrieval_world.videos.to(device)
copy_videos, blank_videos = persistence_videos(retrieval_videos)
retrieval = {}
with t.no_grad():
    for name, model in vjepa_models.items():
        gallery = model.target_encoder(retrieval_videos)[:, masked_idx]
        predicted = model.predictor(model.context_encoder(retrieval_videos, visible_idx), visible_idx, masked_idx)
        retrieval[name] = {
            "predictor": future_retrieval(predicted, gallery),
            "copy-last-frame": future_retrieval(model.target_encoder(copy_videos)[:, masked_idx], gallery),
            "blank future": future_retrieval(model.target_encoder(blank_videos)[:, masked_idx], gallery),
            "random features": future_retrieval(t.randn_like(predicted), gallery),
        }
for name, row in retrieval.items():
    print(f"{name:36s}", "  ".join(f"{k} {v:.3f}" for k, v in row.items()))
fig, ax = plt.subplots(figsize=(9, 3.6))
width = 0.8 / len(retrieval)
for i, (name, row) in enumerate(retrieval.items()):
    ax.bar(np.arange(len(row)) + (i - 1) * width, list(row.values()), width * 0.92, label=name)
ax.set_xticks(np.arange(len(next(iter(retrieval.values())))), list(next(iter(retrieval.values()))))
ax.axhline(1 / len(retrieval_videos), color="black", ls=":", label="chance (1/300)")
ax.set(ylabel="top-1 retrieval of the true future (300 clips)", title="Latent prediction of the future against baselines that cheat")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/retrieval.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">V-JEPA, batch target, seed 0         predictor 0.127  copy-last-frame 0.610  blank future 0.037  random features 0.003
V-JEPA, batch target, seed 1         predictor 0.063  copy-last-frame 0.623  blank future 0.403  random features 0.003
V-JEPA, layer-norm target, seed 0    predictor 0.003  copy-last-frame 0.200  blank future 0.003  random features 0.003</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The predictor retrieves the true future of 300 clips with accuracy 0.127 and 0.063: far above chance (0.003), and far below copy-last-frame (0.610 and 0.623). The cheat wins by a wide margin.
The target encoder, run on a clip whose future is the last context frame repeated, already produces features close to those of the true future, because in 4 frames a ball moves only a little.
This is the honest result of this lesson: **our scratch V-JEPA does not beat persistence**. A model that loses to "nothing moves" has not learned dynamics yet.
The blank future is the surprise: seed 1 retrieves 0.403 from a clip with no future at all, and seed 0 only 0.037. The target encoder is bidirectional, so even blank future tokens carry information about the clip through attention to the context, and how much depends on the training run.
A retrieval score without this control would be uninterpretable. The collapsed layer-norm model retrieves 0.003 with its predictor and 0.200 with copy-last-frame; random features sit at chance.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- The pixel objective and V-JEPA run on the same backbone, masks, data and budget; only the head and the target differ.
- A ridge probe scored on held-out clips tells you what is *linearly readable*, and it must be compared with a random encoder and with raw pixels, because both read a lot.
- The future-mask test is the question a world model has to answer. Persistence baselines are the controls: a model that loses to "copy the last frame" has not learned dynamics yet.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Released video models
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two released encoders

Two models trained at scale, by their authors, on millions of real videos:

- **V-JEPA 2** (`facebook/vjepa2-vitl-fpc64-256`), a ViT-L with 16 x 16 pixel patches and 2-frame tubelets, trained with the objective you built, on 256 x 256 pixel clips. Our 16-frame clip becomes 8 x 16 x 16 = 2048 tokens of width 1024.
- **VideoMAE-base** (`MCG-NJU/videomae-base`), a ViT-B trained with the pixel objective of Part 3 on Kinetics-400, on 224 x 224 clips: 8 x 14 x 14 = 1568 tokens of width 768. Its weights are licensed CC BY-NC 4.0 (fine for working through this course).

Neither has seen our world. We render the same clips (same positions, same hidden flags) at the size each model wants, normalise with the ImageNet mean and standard deviation, and run the encoder.
The first job is plumbing that you write: batch the clips, normalise them, run the encoder under `no_grad`, and reshape the flat token axis back into the grid.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `extract_video_features`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`extract_video_features(encode, clips, mean, std, grid, batch_size, device, dtype)` returns the encoder's tokens as a float32 CPU tensor `[n, T', H', W', d]`. `encode` maps a normalised batch `[b, frames, 3, H, W]` to `[b, tokens, d]`; `mean` and `std` are per-channel tuples.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def extract_video_features(encode, clips: Tensor, mean: tuple, std: tuple, grid: tuple[int, int, int], batch_size: int = 16, device="cpu", dtype=t.float32) -> Tensor:
#     """Normalise `clips` [n, frames, 3, H, W] (values in [0, 1]), run `encode` in batches and return float32 CPU tokens [n, *grid, d]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def extract_video_features(encode, clips: Tensor, mean: tuple, std: tuple, grid: tuple[int, int, int], batch_size: int = 16, device="cpu", dtype=t.float32) -> Tensor:
    """Normalise `clips` [n, frames, 3, H, W] (values in [0, 1]), run `encode` in batches and return float32 CPU tokens [n, *grid, d]."""
    mean_t = t.tensor(mean, device=device, dtype=dtype).view(1, 1, 3, 1, 1)
    std_t = t.tensor(std, device=device, dtype=dtype).view(1, 1, 3, 1, 1)
    out = []
    with t.no_grad():
        for i in range(0, len(clips), batch_size):
            batch = clips[i : i + batch_size].to(device=device, dtype=dtype)
            tokens = encode((batch - mean_t) / std_t)
            out.append(tokens.reshape(len(batch), *grid, -1).float().cpu())
    return t.cat(out)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_extract_video_features(extract_video_features)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Per batch: move to the device and dtype, subtract `mean` and divide by `std` (shape `[1, 1, 3, 1, 1]`), call `encode`, and `reshape(b, *grid, -1)`. Do it all under `t.no_grad()`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_extract_video_features` passed!` The test uses a stand-in encoder whose tokens are tubelet means, so a wrong token order or a missing normalisation fails.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

VJEPA2_GRID, VIDEOMAE_GRID = (8, 16, 16), (8, 14, 14)
FROZEN = {
    "V-JEPA 2": dict(loader=utils.load_vjepa2, encoder=utils.vjepa2_encoder, size=256, grid=VJEPA2_GRID),
    "VideoMAE": dict(loader=utils.load_videomae, encoder=utils.videomae_encoder, size=224, grid=VIDEOMAE_GRID),
}


def frozen_clip_features(name: str, pos: Tensor, ball_on_top: bool = False, chunk: int = 64, cells: tuple[int, int, int] = (2, 4, 4)) -> Tensor:
    """Render the clips with ball positions `pos` at the model's own size, extract tokens with your function and pool them into cells."""
    spec = FROZEN[name]
    out = []
    for i in range(0, len(pos), chunk):
        clips = utils.render_balls(pos[i : i + chunk], spec["size"], ball_on_top=ball_on_top)
        tokens = extract_video_features(spec["encoder"](frozen_models[name]), clips, utils.IMAGENET_MEAN, utils.IMAGENET_STD, spec["grid"], device=device, dtype=t.float16)
        out.append(utils.pool_cells(tokens, cells))
    return t.cat(out)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now run both models on the 1200 probe clips, on the GPU, and ask them the questions of Part 3. The pooling into 2 x 4 x 4 cells is the same, so the probes see the same number of cells per model, but the features have the models' own widths.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

frozen_models = {}
frozen_probes: dict[str, dict[str, float]] = {}
frozen_features: dict[str, Tensor] = {}
for name, spec in FROZEN.items():
    start = time.perf_counter()
    frozen_models[name] = spec["loader"](device)
    frozen_features[name] = frozen_clip_features(name, probe_world.pos)
    frozen_probes[name] = state_probes(frozen_features[name], *PROBE_LABELS)
    print(f"{name}: " + ", ".join(f"{k} {v:.3f}" for k, v in frozen_probes[name].items()) + f" ({time.perf_counter() - start:.0f} s)")
if device.type == "cuda":
    print(f"Peak GPU memory so far: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">V-JEPA 2: position 0.685, velocity 0.411, occluded position 0.470 (72 s)
VideoMAE: position 0.824, velocity 0.523, occluded position 0.463 (25 s)
Peak GPU memory so far: 1.8 GiB</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the model know a hidden ball is there?

The probes ask what is readable. A sharper question is the cold open's: when the ball is behind the bar, **do the model's tokens at that place change at all?**
For each of 12 heights we render three 16-frame clips that differ only in the ball:

- **visible**: the ball rolls right and, in the last 4 frames, passes *in front of* the bar (the bar is drawn under the ball);
- **occluded**: the same path, but the bar hides the ball in the last 4 frames;
- **absent**: the same scene with no ball at all.

In the last 4 frames the occluded and the absent clips are identical in pixels. Any difference between their tokens there is the model's memory of the earlier frames, where the ball approached.
To read it we need a **target token set**, the tokens where the ball is in the last 4 frames, and a **control set** of the same size drawn at random from the other tokens of the same time slices, where there is nothing to remember.
`bbox_to_tokens` maps a box to token indices, and `paired_cosine` is the similarity we'll use.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `bbox_to_tokens and paired_cosine`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`bbox_to_tokens(box, frames, grid)` takes a box `(x0, y0, x1, y1)` in unit coordinates, a frame range `(f0, f1)` (end exclusive) and a token grid `(T', H', W')` with tubelets of 2 frames.
It returns a `long` tensor of the flat indices (time slice, then row, then column) of every token the box touches in those frames. `paired_cosine(a, b)` is the mean over rows of the cosine similarity between `a[i]` and `b[i]` (a float).
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def bbox_to_tokens(box: tuple[float, float, float, float], frames: tuple[int, int], grid: tuple[int, int, int], tubelet_t: int = 2) -> Tensor:
#     """Flat token indices touched by a box in a range of frames."""
#     raise NotImplementedError()
#
#
# def paired_cosine(a: Tensor, b: Tensor) -> float:
#     """Mean cosine similarity between matching rows of `a` and `b` (arrays [..., width])."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def bbox_to_tokens(box: tuple[float, float, float, float], frames: tuple[int, int], grid: tuple[int, int, int], tubelet_t: int = 2) -> Tensor:
    """Flat token indices touched by a box in a range of frames."""
    slices_t, height, width = grid
    x0, y0, x1, y1 = box
    col_lo, row_lo = int(np.floor(x0 * width)), int(np.floor(y0 * height))
    col_hi, row_hi = max(col_lo, int(np.ceil(x1 * width)) - 1), max(row_lo, int(np.ceil(y1 * height)) - 1)
    slices = range(frames[0] // tubelet_t, (frames[1] - 1) // tubelet_t + 1)
    return t.tensor([s * height * width + r * width + c for s in slices for r in range(row_lo, row_hi + 1) for c in range(col_lo, min(col_hi, width - 1) + 1)], dtype=t.long)


def paired_cosine(a: Tensor, b: Tensor) -> float:
    """Mean cosine similarity between matching rows of `a` and `b` (arrays [..., width])."""
    return F.cosine_similarity(a, b, dim=-1).mean().item()
# END SOLUTION


# HIDE
if MAIN:
    tests.test_bbox_and_cosine(bbox_to_tokens, paired_cosine)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Columns run from `floor(x0 * W)` to `ceil(x1 * W) - 1` (at least one), rows the same with `y` and `H`. The time slices are `f0 // 2` to `(f1 - 1) // 2`. A token's flat index is `slice * H * W + row * W + col`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_bbox_and_cosine` passed!` Frames 4 to 7 are time slices 2 and 3; a box over x in [0.5, 0.75] and y in [0.25, 0.5] on an 8 x 8 grid touches columns 4-5 and rows 2-3 in both.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `permanence_test`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

`permanence_test(visible, occluded, absent, target_idx, control_idx)` takes token arrays `[n, tokens, d]` for the three conditions and returns a dict with `visible_vs_absent`, `occluded_vs_absent` (paired cosines on the target tokens), `control_vs_absent` (the occluded clips against the absent ones on the control tokens) and `gap = (1 - occluded_vs_absent) - (1 - control_vs_absent)`.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def permanence_test(visible: Tensor, occluded: Tensor, absent: Tensor, target_idx: Tensor, control_idx: Tensor) -> dict[str, float]:
#     """Cosines between conditions on the target tokens, the same-size random-token control, and the gap between them."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def permanence_test(visible: Tensor, occluded: Tensor, absent: Tensor, target_idx: Tensor, control_idx: Tensor) -> dict[str, float]:
    """Cosines between conditions on the target tokens, the same-size random-token control, and the gap between them."""
    visible_vs_absent = paired_cosine(visible[:, target_idx], absent[:, target_idx])
    occluded_vs_absent = paired_cosine(occluded[:, target_idx], absent[:, target_idx])
    control_vs_absent = paired_cosine(occluded[:, control_idx], absent[:, control_idx])
    return {
        "visible_vs_absent": visible_vs_absent,
        "occluded_vs_absent": occluded_vs_absent,
        "control_vs_absent": control_vs_absent,
        "gap": (1 - occluded_vs_absent) - (1 - control_vs_absent),
    }
# END SOLUTION


# HIDE
if MAIN:
    tests.test_permanence_test(permanence_test)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Index the token axis (`x[:, target_idx]`) and use `paired_cosine`. The control compares the *occluded* clips with the absent ones at the control tokens.

</details>

<details><summary>Expected output</summary>

`All tests in `test_permanence_test` passed!` When occluded equals absent on the target tokens the cosine is 1, and the gap measures how much further apart the target tokens are than the control tokens.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

PERMANENCE_HEIGHTS = np.linspace(0.15, 0.85, 12)


def permanence_clips(y: float, hidden_frames: int, size: int, frames: int = 16) -> dict[str, Tensor]:
    """Visible / occluded / absent clips of a red ball rolling right at height `y`, hidden in the last `hidden_frames` frames; and the ball's positions."""
    speed = (utils.BAR[0] + utils.RADIUS + 0.005 - 0.095) / (frames - hidden_frames)
    x = 0.095 + speed * t.arange(frames)
    pos = t.stack([x, t.full((frames,), y)], -1)[None, :, None]  # [1, frames, 1, 2]
    assert hidden_by_bar(pos)[0, -hidden_frames:, 0].all() and not hidden_by_bar(pos)[0, : frames - hidden_frames, 0].any()
    return {"visible": utils.render_balls(pos, size, ball_on_top=True), "occluded": utils.render_balls(pos, size), "absent": utils.render_balls(pos + 10.0, size), "pos": pos}


def run_permanence(name: str, hidden_frames: int = 4, seed: int = 0) -> dict[str, float]:
    """The permanence test for one released model, averaged over the 12 heights."""
    spec, g = FROZEN[name], t.Generator().manual_seed(seed)
    rows = []
    for y in PERMANENCE_HEIGHTS:
        clips = permanence_clips(float(y), hidden_frames, spec["size"])
        tokens = {
            c: extract_video_features(spec["encoder"](frozen_models[name]), clips[c], utils.IMAGENET_MEAN, utils.IMAGENET_STD, spec["grid"], device=device, dtype=t.float16).flatten(1, 3)
            for c in ("visible", "occluded", "absent")
        }
        pos = clips["pos"][0, :, 0]
        box = (float(pos[16 - hidden_frames, 0] - utils.RADIUS), float(y - utils.RADIUS), float(pos[-1, 0] + utils.RADIUS), float(y + utils.RADIUS))
        target = bbox_to_tokens(box, (16 - hidden_frames, 16), spec["grid"])
        slice_of = lambda idx: idx // (spec["grid"][1] * spec["grid"][2])
        per_slice = spec["grid"][1] * spec["grid"][2]
        in_target = set(target.tolist())
        pool = t.tensor([i for s in sorted(set(slice_of(target).tolist())) for i in range(s * per_slice, (s + 1) * per_slice) if i not in in_target])
        control = pool[t.randperm(len(pool), generator=g)[: len(target)]]
        rows.append(permanence_test(tokens["visible"], tokens["occluded"], tokens["absent"], target, control))
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** at the tokens where the ball is in the last 4 frames, how similar to the *absent* clip will V-JEPA 2's tokens be in each condition?
(1) All three conditions above 0.9: a ball, visible or hidden, barely changes the tokens. (2) The visible ball differs a lot; the hidden one is as close to absent as the control tokens are. (3) The visible ball differs a lot and the hidden one differs too, clearly more than the control tokens do.
Which is it, and does VideoMAE agree?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

permanence = {name: run_permanence(name) for name in FROZEN}
for name, row in permanence.items():
    print(f"{name:10s}", "  ".join(f"{k} {v:+.3f}" for k, v in row.items()))
fig, ax = plt.subplots(figsize=(8, 3.6))
labels = ["visible vs absent\n(target tokens)", "occluded vs absent\n(target tokens)", "occluded vs absent\n(random-token control)"]
for i, (name, row) in enumerate(permanence.items()):
    ax.bar(np.arange(3) + (i - 0.5) * 0.38, [row["visible_vs_absent"], row["occluded_vs_absent"], row["control_vs_absent"]], 0.36, label=name)
ax.set_xticks(range(3), labels)
ax.set(ylabel="mean cosine with the absent clip", title="Does a hidden ball change the tokens where it is?", ylim=(0, 1))
ax.legend()
fig.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/permanence.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">V-JEPA 2   visible_vs_absent +0.167  occluded_vs_absent +0.342  control_vs_absent +0.420  gap +0.078
VideoMAE   visible_vs_absent +0.756  occluded_vs_absent +0.990  control_vs_absent +0.994  gap +0.004</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Start with the left pair of bars. At the tokens where the ball is in the last 4 frames, V-JEPA 2's tokens for a *visible* ball have a cosine of only 0.17 with the absent clip: it sees the ball. VideoMAE's is 0.76.
Now the hidden ball, the middle pair. The pixels in these frames are identical to the absent clip's, so any difference is the model's memory of the frames before. V-JEPA 2's cosine is 0.34 and VideoMAE's is 0.99:
VideoMAE's tokens are almost identical to the empty scene's, so it keeps no trace of a ball that went behind the bar.
V-JEPA 2's 0.34 looks low, and the right pair shows why we need the control.
At the same number of tokens drawn at random from the other places in the same time slices, where there is no ball, the cosine is also only 0.42: for V-JEPA 2 the occluded and absent clips differ almost everywhere, because its tokens carry clip-level information.
The gap that counts is the difference, (1 - 0.34) - (1 - 0.42) = 0.08: a hidden ball changes V-JEPA 2's tokens a little more where it is than elsewhere, and VideoMAE's gap is 0.004.
It is a small effect, and it does not grow when the ball is hidden for 6 frames instead of 4 (Q4 below). We don't claim object permanence from it; the occluded-position probe in the signature figure is the stronger evidence.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature figure: what did each objective learn?

Everything is in place: two scratch models per objective, two released models, a random encoder, the raw pixels, and the copy-last-frame control.
The last one needs a word. It is the scratch V-JEPA's target encoder run on the doctored clip of Part 3, whose last 4 frames repeat frame 11, then probed for the *true* last-frame labels.
It shows how much of the answer is in the first 12 frames alone, which is what a "nothing moves" model has.

All seven rows use the same 1200 probe clips, the same pooled cells and the same held-out R². The black lines on the scratch models are the range over two seeds.

**Make a prediction first:** in the *occluded position* group, which bar will be tallest, and will any trained encoder beat the raw pixels? Then the *velocity* group: do the released models beat the scratch ones?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

copy_features = pooled_features(vjepa_models["V-JEPA, batch target, seed 0"].features, persistence_videos(probe_world.videos)[0])
probe_names = ["position", "velocity", "occluded position"]
mean_of = lambda rows: {p: float(np.mean([r[p] for r in rows])) for p in probe_names}
range_of = lambda rows: {p: (min(r[p] for r in rows), max(r[p] for r in rows)) for p in probe_names}
vjepa_rows = [scratch_probes["V-JEPA, batch target, seed 0"], scratch_probes["V-JEPA, batch target, seed 1"]]
mae_rows = [scratch_probes["pixel-MAE, seed 0"], scratch_probes["pixel-MAE, seed 1"]]
signature = {
    "scratch V-JEPA (2 seeds)": mean_of(vjepa_rows),
    "scratch pixel-MAE (2 seeds)": mean_of(mae_rows),
    "V-JEPA 2 (released)": frozen_probes["V-JEPA 2"],
    "VideoMAE (released)": frozen_probes["VideoMAE"],
    "random encoder": scratch_probes["random encoder"],
    "copy-last-frame features": state_probes(copy_features, *PROBE_LABELS),
    "raw pixels": scratch_probes["raw pixels"],
}
spreads = {"scratch V-JEPA (2 seeds)": range_of(vjepa_rows), "scratch pixel-MAE (2 seeds)": range_of(mae_rows)}
print(f"{'encoder':30s}" + "".join(f"{p:>20s}" for p in probe_names))
for name, row in signature.items():
    print(f"{name:30s}" + "".join(f"{row[p]:20.3f}" for p in probe_names))
fig = utils.plot_signature(signature, spreads, "What did each objective learn? Held-out R$^2$ of a ridge probe on the red ball, last frame")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/signature.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">encoder                                   position            velocity   occluded position
scratch V-JEPA (2 seeds)                     0.677               0.375               0.282
scratch pixel-MAE (2 seeds)                  0.684               0.347               0.245
V-JEPA 2 (released)                          0.685               0.411               0.470
VideoMAE (released)                          0.824               0.523               0.463
random encoder                               0.709               0.340               0.282
copy-last-frame features                     0.478               0.384               0.286
raw pixels                                   0.618               0.311               0.276</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Four things to see.

**The scratch encoders are the controls.** On every probe the scratch V-JEPA and the scratch pixel-MAE sit within a few hundredths of the random encoder (position 0.68, 0.68 and 0.71; occluded position 0.28, 0.25 and 0.28), and the black lines, the range over two seeds, are as wide as the differences.
After 3000 steps on this tiny world, neither objective has learned something a linear probe can read and a random network does not already provide.

**The released models are the only encoders above the controls, and only on some probes.** Hidden-ball position is the clearest: 0.47 for V-JEPA 2 and 0.46 for VideoMAE, against 0.28 for the random encoder and the raw pixels.
The ball is not in the last frame's pixels, so a model that reads where it is has carried information over from earlier frames.

**No objective wins everywhere.** VideoMAE, a pixel objective, is best at position (0.82) and velocity (0.52); V-JEPA 2, a latent objective, is no better than the random network at position (0.69) and behind VideoMAE on velocity (0.41).
That is not the ranking the V-JEPA papers report on real video, which is one reason to be careful about what a synthetic world and a linear probe measure; the Bonus lists the limits.

**The copy-last-frame features** are the features of a clip whose last 4 frames were replaced by the 12th, so a probe reading them is reading the stale position. They still reach 0.48 on the position of the last frame, which tells you how much of this task is just persistence.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Change one input and watch the released model. `play_hidden_frames` is how many of the last frames the ball spends behind the bar (it must stay between 2 and 8), and `play_y` its height.
First predict whether the target-token cosine between occluded and absent moves towards 1 or away from it as the ball spends longer behind the bar, then run it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

play_hidden_frames = 6
play_y = 0.4
play = permanence_clips(play_y, play_hidden_frames, FROZEN["V-JEPA 2"]["size"])
play_tokens = {
    c: extract_video_features(utils.vjepa2_encoder(frozen_models["V-JEPA 2"]), play[c], utils.IMAGENET_MEAN, utils.IMAGENET_STD, VJEPA2_GRID, device=device, dtype=t.float16).flatten(1, 3)
    for c in ("visible", "occluded", "absent")
}
play_pos = play["pos"][0, :, 0]
play_box = (float(play_pos[16 - play_hidden_frames, 0] - utils.RADIUS), play_y - utils.RADIUS, float(play_pos[-1, 0] + utils.RADIUS), play_y + utils.RADIUS)
play_target = bbox_to_tokens(play_box, (16 - play_hidden_frames, 16), VJEPA2_GRID)
print(f"hidden for the last {play_hidden_frames} frames at height {play_y}: {len(play_target)} target tokens")
print({k: round(v, 3) for k, v in permanence_test(play_tokens["visible"], play_tokens["occluded"], play_tokens["absent"], play_target, t.randperm(2048)[: len(play_target)]).items()})
utils.plot_clip_strip(t.cat([play["visible"], play["occluded"], play["absent"]]), ["visible", "occluded", "absent"], frames=(0, 4, 8, 10, 12, 15), title="The three conditions")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- Released encoders are used with a few lines of plumbing: normalise, batch, run, reshape the tokens into their grid. The same probes then compare them with models you trained.
- Object permanence needs a control: a hidden ball changes the tokens where it is only if it changes them more than it changes tokens elsewhere.
- The signature figure puts every objective on the same axes, with a random encoder and raw pixels as controls, because what a probe reads is a property of the features *and* of the picture.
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
You've built V-JEPA and a pixel twin, probed them and two released models, and tested a hidden ball. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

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
Your runs: scratch V-JEPA's position probe was 0.68 (R², two seeds);
V-JEPA 2's occluded-position probe was 0.47 and VideoMAE's 0.46; with the ball hidden for the last 4 frames, V-JEPA 2's occluded-against-absent gap was +0.08; and the scratch V-JEPA's predictor retrieved the true future 0.13 (0.06 for the other seed) of the time, against 0.61 for copy-last-frame.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Three balls &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 3 you trained V-JEPA on the two-ball world and probed the red ball's last-frame position.

**This question changes.** The world: three balls (red, blue and green), the same clips otherwise, two fresh models with the same settings (seeds 0 and 1, 3000 steps each), probed on 1200 new three-ball clips; report the mean.

```diff
- train_world = make_bouncing_balls(2400, seed=0)
+ train_world = make_bouncing_balls(2400, seed=0, n_balls=3)
```

**What is the scratch V-JEPA's position probe (held-out R², red ball, last frame)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.45 | 0.45 to 0.60 | 0.60 to 0.75 | above 0.75 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Moving MNIST &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4 you extracted V-JEPA 2 features for the bouncing-ball clips and fit a velocity probe.

**This question changes.** The world: 800 Moving MNIST clips (one digit, 64 x 64 pixels, resized to V-JEPA 2's 256), with the digit's last-frame velocity as the label.

```diff
- frozen_clip_features("V-JEPA 2", probe_world.pos)
+ features of the Moving MNIST clips, resized to 256 x 256
```

**What is V-JEPA 2's velocity probe (held-out R²)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.40 | 0.40 to 0.60 | 0.60 to 0.80 | above 0.80 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. The other ball &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4 you probed the red ball's position on the clips where it is completely hidden in the last frame.

**This question changes.** The label: the same probe, on the **blue** ball (ball 1), fit and scored on the clips where the blue ball is hidden in the last frame, with the same features.

```diff
- PROBE_LABELS = last_frame_labels(probe_world)
+ PROBE_LABELS = last_frame_labels(probe_world, ball=1)
```

**Rank the occluded-position probes (R²) of V-JEPA 2, VideoMAE and the scratch V-JEPA (mean of seeds 0 and 1), lowest to highest**, writing runs as e.g. `C < B = A`, with `=` for two within 0.05 of each other. A is V-JEPA 2, B is VideoMAE, C is scratch V-JEPA.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Longer occlusion &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4 you computed the occluded-against-absent gap with the ball hidden for the last 4 frames.

**This question changes.** The occlusion: the ball is hidden for the last 6 frames.

```diff
- run_permanence("V-JEPA 2", hidden_frames=4)
+ run_permanence("V-JEPA 2", hidden_frames=6)
```

**What is V-JEPA 2's gap** (positive when the target tokens are further from the absent clip than the control tokens)?

| a | b | c | d | e |
|---|---|---|---|---|
| below -0.05 | -0.05 to 0.03 | 0.03 to 0.12 | 0.12 to 0.25 | above 0.25 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A 90% mask &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you scored the scratch V-JEPA's predictor by retrieval of the true future, against copy-last-frame.

**This question changes.** The mask ratio of training: 90% of the token grid masked instead of 60% (two fresh models, seeds 0 and 1, 3000 steps each; report the mean).

```diff
- train_video_model(model, train_world.videos, STEPS, seed=seed)
+ train_video_model(model, train_world.videos, STEPS, seed=seed, mask_ratio=0.9)
```

**What is the predictor's top-1 retrieval accuracy on the 300 test futures?** (Chance is 0.003.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.03 | 0.03 to 0.10 | 0.10 to 0.30 | 0.30 to 0.60 | above 0.60 |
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
    "Q1": Interval("b", points=2),
    "Q2": Interval("e", points=3),
    "Q3": Ranking("C < A < B"),
    "Q4": Interval("c", points=3),
    "Q5": Interval("a", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: three balls</summary>

With three balls the scratch V-JEPA's position probe is **0.37** (seeds 0.38 and 0.35), against 0.68 with two balls (seeds 0.68 and 0.67).

**Answer: b.**

**The mental model.** A third ball adds a second distractor to every cell of the pooled features, and the probe has to find the red ball among them.
A drop is expected; a collapse to nothing is not, because the red ball is still in the pixels, and the random encoder was no better than this model on two balls.

If you chose a, you expected the probe to fail altogether. If you chose c, d or e, you expected the extra ball to cost little.
</details>

<details>
<summary>Reveal - Q2: Moving MNIST</summary>

V-JEPA 2's velocity probe on Moving MNIST is **0.86** (position 0.99), against 0.41 on the bouncing balls.

**Answer: e.**

**The mental model.** The digit is large (28 of 64 pixels), bright, never hidden and always moving across the frame, so its displacement between the two time halves of the pooled features is easy to read.
In the balls world the red ball is small, often behind the bar, and bounces, so the same probe on the same model had much less to read. Part of the 0.41 was the world, not the model.

If you chose a, b or c, you expected V-JEPA 2 to read velocity no better on digits than on balls.
</details>

<details>
<summary>Reveal - Q3: the other ball</summary>

The occluded-position probes for the blue ball: V-JEPA 2 **0.29**, VideoMAE **0.39**, scratch V-JEPA **0.07** (mean of seeds 0.17 and -0.02).

**Answer: C < A < B.**

**The mental model.** The signature figure showed the released models above the scratch ones at reading the hidden red ball, and the blue ball is the same kind of object.
The two released models tied on the red ball (0.47 and 0.46); on the blue ball VideoMAE is ahead by 0.10, more than the 0.05 we call a tie, so the order is not the same as on the red ball.

If you wrote C above A or B, you expected a model trained on 2400 clips to carry more about a hidden ball than a released model. If you tied A and B, you expected the red-ball tie to repeat.
</details>

<details>
<summary>Reveal - Q4: longer occlusion</summary>

With the ball hidden for the last 6 frames V-JEPA 2's gap is **+0.084** (+0.078 with 4 hidden frames; 0.084 and 0.085 with two other draws of the control tokens). The cosines are 0.364 on the target tokens and 0.448 on the control tokens.

**Answer: c.**

**The mental model.** The gap is a difference of two cosines, and both moved together when we hid the ball for longer (target 0.34 to 0.36, control 0.42 to 0.45): most of what separates the occluded clip from the empty one is clip-level, not about the ball.
A longer occlusion does not strengthen the trace of a hidden ball in the tokens at its place.

If you chose d or e, you expected longer hiding to widen the gap. If you chose a or b, you expected the trace to vanish or reverse.
</details>

<details>
<summary>Reveal - Q5: a 90% mask</summary>

With a 90% training mask the predictor's retrieval is **0.007** (both seeds), against 0.127 and 0.063 with a 60% mask, and 0.610 and 0.623 for copy-last-frame. Chance is 0.003.

**Answer: a.**

**The mental model.** The scratch predictor was already far below copy-last-frame at 60%.
A mask that hides 90% of every frame's tokens leaves the context encoder with a few tokens to infer a whole clip from, and at our scale the predictor ends up near chance: more masking makes the task harder, not the representation better.

If you chose c, d or e, you expected a harder pretext task to produce a better predictor, which is true of the papers' much larger models and was not true here.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q4 is the cheapest: it needs only the released V-JEPA 2 you already loaded.

```python
print(run_permanence("V-JEPA 2", hidden_frames=6))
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


def retrieval_of(model: SmallVJEPA) -> float:
    with t.no_grad():
        predicted = model.predictor(model.context_encoder(retrieval_videos, visible_idx), visible_idx, masked_idx)
        return future_retrieval(predicted, model.target_encoder(retrieval_videos)[:, masked_idx])


started = time.perf_counter()
# Q1: three balls, two seeds.
three_train, three_probe = make_bouncing_balls(2400, seed=0, n_balls=3), make_bouncing_balls(1200, seed=11, n_balls=3)
q1_seeds = []
for seed in [0, 1]:
    t.manual_seed(seed)
    three_model = SmallVJEPA(GRID)
    train_video_model(three_model, three_train.videos, STEPS, seed=seed)
    three_model.eval()
    q1_seeds.append(state_probes(pooled_features(three_model.features, three_probe.videos), *last_frame_labels(three_probe))["position"])
q1_value, q1_base = float(np.mean(q1_seeds)), float(np.mean([r["position"] for r in vjepa_rows]))
print(
    f"Q1: scratch V-JEPA position probe with three balls: {q1_value:.3f} (seeds {q1_seeds[0]:.3f} and {q1_seeds[1]:.3f}); "
    f"with two balls {q1_base:.3f} (seeds {vjepa_rows[0]['position']:.3f} and {vjepa_rows[1]['position']:.3f})"
)
# Q2: Moving MNIST, V-JEPA 2 velocity.
mnist = make_moving_mnist(800, seed=5)
mnist_features = []
for i in range(0, len(mnist.videos), 64):
    clips = utils.resize_clips(mnist.videos[i : i + 64], FROZEN["V-JEPA 2"]["size"])
    tokens = extract_video_features(utils.vjepa2_encoder(frozen_models["V-JEPA 2"]), clips, utils.IMAGENET_MEAN, utils.IMAGENET_STD, VJEPA2_GRID, device=device, dtype=t.float16)
    mnist_features.append(utils.pool_cells(tokens))
mnist_probes = state_probes(t.cat(mnist_features), mnist.pos[:, -1, 0], mnist.vel[:, -1, 0], t.zeros(len(mnist.videos), dtype=t.bool))
q2_value = mnist_probes["velocity"]
print(f"Q2: V-JEPA 2 on Moving MNIST: position {mnist_probes['position']:.3f}, velocity {q2_value:.3f} (bouncing balls: velocity {frozen_probes['V-JEPA 2']['velocity']:.3f})")
# Q3: the occluded-position probe of the blue ball, three models (scratch: mean of the two seeds).
blue_labels = last_frame_labels(probe_world, ball=1)
scratch_blue = [state_probes(scratch_features[f"V-JEPA, batch target, seed {s}"], *blue_labels)["occluded position"] for s in (0, 1)]
q3_values = {
    "A": state_probes(frozen_features["V-JEPA 2"], *blue_labels)["occluded position"],
    "B": state_probes(frozen_features["VideoMAE"], *blue_labels)["occluded position"],
    "C": float(np.mean(scratch_blue)),
}
print(
    "Q3: blue-ball occluded position (A V-JEPA 2, B VideoMAE, C scratch V-JEPA, mean of seeds):",
    {k: round(v, 3) for k, v in q3_values.items()},
    f"(scratch seeds {scratch_blue[0]:.3f} and {scratch_blue[1]:.3f})",
)
# Q4: six hidden frames (and two other draws of the control tokens, to see their spread).
q4_row = run_permanence("V-JEPA 2", hidden_frames=6)
q4_value = q4_row["gap"]
q4_other = [run_permanence("V-JEPA 2", hidden_frames=6, seed=s)["gap"] for s in (1, 2)]
print(
    f"Q4: V-JEPA 2 occluded-against-absent gap with 6 hidden frames: {q4_value:+.3f} (4 hidden frames: {permanence['V-JEPA 2']['gap']:+.3f}); "
    f"cosines {q4_row['occluded_vs_absent']:.3f} on the target tokens, {q4_row['control_vs_absent']:.3f} on the control; "
    f"other control draws {q4_other[0]:+.3f}, {q4_other[1]:+.3f}"
)
# Q5: a 90% mask, two seeds.
q5_seeds = []
for seed in [0, 1]:
    t.manual_seed(seed)
    heavy_model = SmallVJEPA(GRID)
    train_video_model(heavy_model, train_world.videos, STEPS, seed=seed, mask_ratio=0.9)
    heavy_model.eval()
    q5_seeds.append(retrieval_of(heavy_model))
q5_value = float(np.mean(q5_seeds))
q5_base = [retrieval[f"V-JEPA, batch target, seed {s}"]["predictor"] for s in (0, 1)]
copy_scores = [retrieval[f"V-JEPA, batch target, seed {s}"]["copy-last-frame"] for s in (0, 1)]
print(
    f"Q5: retrieval with a 90% training mask: {q5_value:.3f} (seeds {q5_seeds[0]:.3f} and {q5_seeds[1]:.3f}); "
    f"with 60%: {q5_base[0]:.3f} and {q5_base[1]:.3f}; copy-last-frame {copy_scores[0]:.3f} and {copy_scores[1]:.3f}"
)
print(f"key runs took {time.perf_counter() - started:.0f} s")
if t.cuda.is_available():
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
axes[0].bar(["2 balls", "3 balls"], [q1_base, q1_value], color=["#6aa6d8", "#1b6ca8"])
axes[0].set(title="Q1: position probe", ylabel="held-out R$^2$")
axes[1].bar(["balls", "MNIST"], [frozen_probes["V-JEPA 2"]["velocity"], q2_value], color=["#6aa6d8", "#c0392b"])
axes[1].set(title="Q2: V-JEPA 2 velocity probe")
axes[2].bar(["A V-JEPA 2", "B VideoMAE", "C scratch"], [q3_values[k] for k in "ABC"], color=["#c0392b", "#e59866", "#1b6ca8"])
axes[2].set(title="Q3: blue-ball occluded position")
axes[3].bar(["4 hidden", "6 hidden"], [permanence["V-JEPA 2"]["gap"], q4_value], color=["#6aa6d8", "#c0392b"])
axes[3].set(title="Q4: occluded-vs-absent gap")
axes[4].bar(["60% mask", "90% mask", "copy-last"], [float(np.mean(q5_base)), q5_value, retrieval["V-JEPA, batch target, seed 0"]["copy-last-frame"]], color=["#6aa6d8", "#1b6ca8", "#7f8c8d"])
axes[4].set(title="Q5: future retrieval")
fig.tight_layout()
plt.show()
# The written key must match what these runs produced.
EDGES = {"Q1": [0.1, 0.45, 0.6, 0.75], "Q2": [0.15, 0.4, 0.6, 0.8], "Q4": [-0.05, 0.03, 0.12, 0.25], "Q5": [0.03, 0.1, 0.3, 0.6]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
q3_key = Ranking.from_values(q3_values, eps=0.05).key_text
assert q3_key == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {q3_key}"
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: scratch V-JEPA position probe with three balls: 0.367 (seeds 0.383 and 0.350); with two balls 0.677 (seeds 0.684 and 0.670)
Q2: V-JEPA 2 on Moving MNIST: position 0.987, velocity 0.860 (bouncing balls: velocity 0.411)
Q3: blue-ball occluded position (A V-JEPA 2, B VideoMAE, C scratch V-JEPA, mean of seeds): {'A': 0.292, 'B': 0.389, 'C': 0.072} (scratch seeds 0.165 and -0.021)
Q4: V-JEPA 2 occluded-against-absent gap with 6 hidden frames: +0.084 (4 hidden frames: +0.078); cosines 0.364 on the target tokens, 0.448 on the control; other control draws +0.084, +0.085
Q5: retrieval with a 90% training mask: 0.007 (seeds 0.007 and 0.007); with 60%: 0.127 and 0.063; copy-last-frame 0.610 and 0.623
key runs took 149 s
Peak GPU memory of this whole run: 2.0 GiB
The key matches the runs: {'Q1': 'b', 'Q2': 'e', 'Q3': 'C &lt; A &lt; B', 'Q4': 'c', 'Q5': 'a'}</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

One panel per question. **Q1:** the scratch V-JEPA position probe with two and three balls. **Q2:** V-JEPA 2's velocity probe on the bouncing balls and on Moving MNIST.
**Q3:** the blue ball's occluded-position probe for the three models. **Q4:** the occluded-against-absent gap with 4 and 6 hidden frames. **Q5:** the future-retrieval accuracy of the predictor with a 60% and a 90% mask, and of copy-last-frame.

</details>

## What this quiz tested

- **A new world is harder** (Q1): with three balls the scratch V-JEPA's position probe falls.
- **A big, always-visible object is easy** (Q2): V-JEPA 2 reads the velocity of a Moving MNIST digit far better than that of a ball.
- **Released models carry more about hidden objects than scratch ones** (Q3): the blue ball's occluded position ranks scratch below V-JEPA 2 below VideoMAE.
- **The permanence gap is small and does not grow** (Q4): hiding the ball for longer does not widen it.
- **More masking does not rescue the predictor** (Q5): at a 90% mask it retrieves at chance.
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

- V-JEPA's pieces (tubelets, tube masks, a visible-only encoder, a predictor, an EMA target and an L1 loss) fit in about 150 lines, and a small one trains in 30 seconds.
- Its loss can be driven to nearly zero by collapse, so the feature spread has to be measured. The batch-standardised target avoids the collapse at this scale.
- Scratch V-JEPA did not beat copy-last-frame at predicting the future, and neither scratch objective beat a random encoder on the probes. Rerunning moves the V-JEPA numbers by more than most of the gaps.
- Released V-JEPA 2 and VideoMAE read the position of a hidden ball better than a random network or the pixels do. VideoMAE's tokens keep no trace of the hidden ball, and V-JEPA 2's keep a small one.

## What this lesson doesn't show

- **Generated worlds, not video.** Two balls and one digit on a flat background are far simpler than any real video, and the released models were never trained on anything like them. A released model that decodes the world badly here may do well on the footage it was trained on.
- **Small scratch models.** The scratch encoders have about 1 million parameters, 2400 clips and 3000 steps. V-JEPA's published results need orders of magnitude more, and our result that the latent objective trails the pixel one says nothing about that scale.
  We changed the target normalisation to avoid collapse, which is a departure from the paper.
- **Probes are not dynamics.** A ridge probe on pooled features reads what is linearly present in one clip. It doesn't test whether a model can roll a world forward, take an action into account or plan. That is 14.3's question.
- **Permanence by feature similarity is indirect.** A gap between target and control tokens shows that the tokens carry some trace of a hidden ball. It does not show that the model represents *where* the ball is; the occluded-position probe is the better evidence for that, and it was weak.

## Further research

- **Why does the scratch V-JEPA lose?** The predictor's retrieval is near chance while the copy-last-frame baseline is high. Try a lower mask ratio, a longer run, or predicting only the next time slice, and see which of them brings the predictor above the baseline.
- **A harder world.** Make the balls collide, or add a ball that appears only behind the bar. Which of the three probes breaks first?
- **Anomaly hunt.** Find a clip where V-JEPA 2's tokens at the hidden ball differ from the absent clip's more than the control tokens do by a large margin, and one where they differ less. What is different about the two clips (the height, the speed, the colour)?
- **Fine-tune the probe.** Replace the pooled ridge with a small attentive probe, as the V-JEPA papers do, and see how much of the gap between released and scratch models was the probe's limit.

## Reading

- Bardes et al., *Revisiting Feature Prediction for Learning Visual Representations from Video* (V-JEPA, 2024): tubelets, tube masks and the latent L1 loss.
- Assran et al., *V-JEPA 2:
  Self-Supervised Video Models Enable Understanding, Prediction and Planning* (2025): the released model of Part 4, and the V-JEPA 2-AC action-conditioned variant that [14.3](../part3_action_conditioned_planning/14.3_Action-Conditioned_World_Models_and_Latent_Planning_exercises.ipynb) builds towards.
- Tong et al., *VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training* (2022): the pixel objective of Part 3.
- Zhao et al., *VideoPrism: A Foundational Visual Encoder for Video Understanding* (2024): a third family. Its public release is a JAX checkpoint, so we only read about it here.
'''

