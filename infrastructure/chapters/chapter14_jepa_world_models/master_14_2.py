# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Two clips that end the same", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Put the picture to the test", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "Ask the predictor", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Change what it learns from", "icon": "4-circle-fill", "subtitle": "(15%)"},
    {"title": "Build the rest of V-JEPA", "icon": "5-circle-fill", "subtitle": "(15%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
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
A ball rolls towards a gray bar, slips behind it, and is gone. You still know roughly where it is, because you saw how fast it was going. **Does a video model keep track of a ball it can't see?**

**V-JEPA 2** is a good model to ask. It learned from about a million hours of video, and it was never trained to draw a pixel: it hides parts of a video from itself and predicts how it would have *represented* them.
People call such a model a **world model**, because to fill in what's missing it should have to know how things move.

We'll film the ball twice. In one clip it's slow, in the other it's fast, and both times it slips behind the bar at the same place, in the same frame. From then on the two clips are identical, pixel for pixel.
If the model's representation of the hidden part differs between them, the difference can't come from the picture. It has to come from what the model saw before.

Three things could happen behind the bar:

- the ball's trace **moves on** at the ball's own speed;
- the trace **stays** at the place where the ball was last seen;
- the trace **ends** where the ball disappears.

Before you read on, which one would you bet on?

In this section you will:

- design the pair of clips, and write a detector that finds a ball in the model's tokens;
- look at the ball's trace as a heatmap of time against position, with both true paths and "it stays where it was" on top;
- put what you see to the test, with an interval, a control that must show a trace, and a detector that gets every advantage;
- cut the future out of the clip and ask V-JEPA 2's other half, its **predictor**, where the ball will be. The heatmaps of both halves side by side are this lesson's signature figure;
- change what a predictor learns from, and see what that does to the ball;
- build the rest of V-JEPA from scratch;
- predict five experiments you haven't seen, in a held-out quiz.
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

### 1️⃣ Two clips that end the same

You'll design two clips that differ only while the ball can be seen, run V-JEPA 2 on them, and learn to find the ball in its tokens.

> ##### Learning Objectives
>
> - Design a pair of inputs in which one thing differs and everything you'll measure later is identical
> - Keep track of which token of a released video encoder looks at which place and time
> - Build a detector for a ball from the difference of two means, and calibrate it
> - Read a trace in a heatmap of time against position, next to the paths it could have followed

### 2️⃣ Put the picture to the test

You'll turn the picture into a number with an interval, and then do your best to prove it wrong.

> ##### Learning Objectives
>
> - Write a score for a trace, fool it, and build the control that catches you
> - Find out how faint a trace your method would still have seen
> - Give the rival explanation its best chance: a new detector, and another model

### 3️⃣ Ask the predictor

V-JEPA 2 has a second half that fills in what's missing. You'll run it on a clip whose future you've cut out, and look for the ball there.

> ##### Learning Objectives
>
> - Run a released predictor on any set of hidden tokens
> - Measure the speed at which a trace moves, and compare it with the speed of the ball
> - Find an experiment that separates two explanations before you run it

### 4️⃣ Change what it learns from

Some questions about a model can't be settled by showing it other clips. You'll train a small predictor of your own on V-JEPA 2's tokens, and change nothing but the answers it's trained to give.

> ##### Learning Objectives
>
> - Implement a latent predictor, and train it on top of a frozen encoder
> - Design training runs that differ in one thing only, with a control that must fail, and compare them scene by scene
> - Say what such a pair shows about the released model, and what it doesn't

### 5️⃣ Build the rest of V-JEPA

You'll build what's left: an encoder that cuts a clip into tubelets and only sees some of them, and a target that learns together with the model.

> ##### Learning Objectives
>
> - Implement a video encoder that only sees the visible tubelets, and train it against a slowly moving copy of itself
> - Work out on paper when the training loss can be cheated, and check it
> - Tell a predictor that got better from a target that got easier

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict what a model does with a ball in a situation you haven't tried
> - Say which result of this lesson your prediction rests on

### ☆ Bonus

Open questions, the limits of what we did, and what to read next.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The exercise tests run on a CPU in seconds. The lesson's own runs need a CUDA GPU with at least 4 GB of memory. On our laptop GPU the whole notebook took about 25 minutes: 3 for the clips of Part 4, 12 for the six small models of Part 5, and 8 for the runs behind the quiz, which you can skip.
The first run downloads V-JEPA 2 ViT-L (about 1.3 GB), VideoMAE-base (about 0.4 GB) and MNIST digits for the quiz (about 12 MB). Treat the difficulty ratings and time estimates as relative.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import copy
import itertools
import sys
from pathlib import Path
from typing import Callable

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
t.set_float32_matmul_precision("high")  # faster on recent GPUs
if MAIN:
    plt.style.use("seaborn-v0_8-white")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Two clips that end the same
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A fair question for a video model

Suppose you show a model a ball that rolls behind a wall, and you find *something* in its features that differs from a clip without the ball. Does the model keep track of the ball?
You can't tell. The features may differ because the model still remembers the last place where it saw the ball, or simply because the first half of the clip was different.

So we need two clips with the **same ending**: same place where the ball was last seen, same picture in every frame after that. Only the speed of the ball differs. A model that keeps track has to put the ball in two different places.
A model that remembers "last seen here" has to put it in the same place twice.

Our scene is one ball, rolling from left to right along a horizontal line, and a wide gray bar. Positions are fractions of the picture's width: 0 is the left edge and 1 the right edge.
The ball's radius is 0.08, the left edge of the bar is at 0.33, and a clip has 16 frames, numbered 0 to 15. We want frame 7 to be the last one in which any part of the ball can be seen.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - design the pair

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`matched_paths` returns the ball's centre in every frame, once for each speed (in picture widths per frame). Both balls roll at constant speed, and both are at the same place in `last_frame`.

What is left for you to decide is that place. Some of the ball has to show in `last_frame`, and from the next frame on neither ball may show at all.
There's a whole range of places that work. Take the one furthest to the right, so that the ball disappears as late as it can.

<details><summary>Hint</summary>

The slow ball is the difficult one, because it's the last to get out of sight. Where does its *left* edge have to be, one frame after `last_frame`?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def matched_paths(slow: float, fast: float, bar_left: float, radius: float = utils.RADIUS, last_frame: int = 7, frames: int = 16) -> tuple[Tensor, Tensor]:
#     """The ball's centre in every frame, for the slow and for the fast ball."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def matched_paths(slow: float, fast: float, bar_left: float, radius: float = utils.RADIUS, last_frame: int = 7, frames: int = 16) -> tuple[Tensor, Tensor]:
    """The ball's centre in every frame, for the slow and for the fast ball."""
    last_x = bar_left + radius - slow  # one slow step later, the ball's left edge touches the edge of the bar
    steps = t.arange(frames) - last_frame
    return last_x + slow * steps, last_x + fast * steps
# END SOLUTION


# HIDE
if MAIN:
    tests.test_matched_paths(matched_paths)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Let's film it. `utils.draw_clip` draws one clip from a path, and `show_through` says how much of the ball you see where it meets the bar: 0 means it rolls *behind* the bar, 1 means it rolls *in front of* it.
A `Scene` holds everything else about the picture: the height and colour of the ball, two gray levels, and whether the whole clip is mirrored. We use 32 random scenes, so that nothing we find depends on one of them.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

SLOW, FAST, LAST_FRAME = 0.015, 0.05, 7  # speeds in picture widths per frame
NOWHERE = t.full((16,), 10.0)  # a ball far outside the picture: a clip without a ball

if MAIN:
    slow_path, fast_path = matched_paths(SLOW, FAST, utils.WIDE_BAR[0], last_frame=LAST_FRAME)
    scenes = utils.random_scenes(32)
    show = {
        "slow, behind the bar": utils.draw_clip(slow_path, scenes[0], 256, utils.WIDE_BAR),
        "fast, behind the bar": utils.draw_clip(fast_path, scenes[0], 256, utils.WIDE_BAR),
        "fast, in front of the bar": utils.draw_clip(fast_path, scenes[0], 256, utils.WIDE_BAR, show_through=1.0),
    }
    utils.plot_clip_strip(list(show.values()), list(show), frames=(0, 3, 6, 7, 8, 11, 15))
    plt.show()
    same = [utils.draw_clip(slow_path, s, 256, utils.WIDE_BAR)[f].equal(utils.draw_clip(fast_path, s, 256, utils.WIDE_BAR)[f]) for s in scenes for f in range(LAST_FRAME, 16)]
    print(f"frames {LAST_FRAME} to 15 are identical in the slow and the fast clip: {sum(same)} of {len(same)} pairs of frames")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/matched_clips.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - you're shown frames 8 to 15 only. What can you say about the ball?

<details><summary>Answer</summary>

Nothing, not even whether there is one. In the first two rows these frames show the same empty bar. That's what we wanted: whatever a model says about the ball in these frames, it can only know from frames 0 to 7.

The third row is our **control**. The ball takes the fast path here too, but it stays visible. When we go looking for a trace of the ball, we must be able to find this one. If we can't, then not finding the hidden ball will mean nothing.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From clips to tokens

V-JEPA 2 (`facebook/vjepa2-vitl-fpc64-256`) consists of two networks, an **encoder** and a **predictor**, like the I-JEPA you built in [14.1]. We start with the encoder, the half that almost everybody uses. It's a vision transformer with 300 million parameters.

It cuts a clip into blocks of 2 frames x 16 x 16 pixels, called **tubelets**, and turns each of them into a token. Our clip has 16 frames of 256 x 256 pixels, which makes 8 time slices with 16 x 16 tokens in each, or 2048 tokens of width 1024.
So every token has an address: a time slice, a row and a column. The network keeps the tokens in that order and lets all of them look at each other.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
`extract_video_features` runs an encoder over a set of clips and puts the tokens back in their places. It normalises the colours, calls `encode`, which returns `[batch, tokens, d]`, and unfolds the token axis into the `grid` (time, height, width).
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def extract_video_features(encode, clips: Tensor, mean: tuple, std: tuple, grid: tuple[int, int, int], batch_size: int = 16, device="cpu", dtype=t.float32) -> Tensor:
    """Normalise `clips` [n, frames, 3, H, W] (values in [0, 1]), run `encode` in batches and return float32 CPU tokens [n, *grid, d]."""
    mean = t.tensor(mean, device=device, dtype=dtype).view(3, 1, 1)
    std = t.tensor(std, device=device, dtype=dtype).view(3, 1, 1)
    out = []
    for batch in clips.split(batch_size):
        tokens = encode((batch.to(device=device, dtype=dtype) - mean) / std)
        out.append(tokens.reshape(len(batch), *grid, -1).float().cpu())
    return t.cat(out)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The ball rolls along a horizontal line, so we only need the two rows of tokens that it touches. `utils.ball_rows` cuts them out, and mirrors the scenes in which the ball rolls from right to left, so that from here on **every ball moves from left to right**.
What remains of a clip is `[8 time slices, 2 rows, 16 columns, 1024]`.

One more detail: V-JEPA's training code applies a layer norm to every token before it's compared with anything. We do the same, so we look at the tokens the way the model's own training does.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

GRID, IMAGENET = (8, 16, 16), (utils.IMAGENET_MEAN, utils.IMAGENET_STD)
DTYPE = t.float16 if device.type == "cuda" else t.float32


def ball_tokens(path: Tensor, scenes: list[utils.Scene], show_through: float = 0.0, bar: tuple[float, float] | None = utils.WIDE_BAR) -> Tensor:
    """Draw the ball on `path` in every scene, run V-JEPA 2's encoder, and keep the two rows the ball touches: [scenes, 8, 2, 16, 1024]."""
    out = []
    for i in range(0, len(scenes), 4):
        clips = t.stack([utils.draw_clip(path.to(device), scene, 256, bar, show_through) for scene in scenes[i : i + 4]])
        tokens = extract_video_features(utils.vjepa2_encoder(vjepa2), clips, *IMAGENET, GRID, batch_size=4, device=device, dtype=DTYPE)
        out.append(utils.ball_rows(F.layer_norm(tokens, tokens.shape[-1:]), scenes[i : i + 4]))
    return t.cat(out)


if MAIN:
    vjepa2 = utils.load_vjepa2(device).to(DTYPE)
    no_ball = ball_tokens(NOWHERE, scenes)
    front = {"slow": ball_tokens(slow_path, scenes, show_through=1.0), "fast": ball_tokens(fast_path, scenes, show_through=1.0)}
    print("tokens of the fast ball in front of the bar:", tuple(front["fast"].shape), "= [scenes, time slices, rows, columns, width]")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">tokens of the fast ball in front of the bar: (32, 8, 2, 16, 1024) = [scenes, time slices, rows, columns, width]</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The obvious map

Here's the most direct way to look for the ball. Take a clip with the ball and the same clip without it, and ask for every token how far it moved: the length of the difference between the two tokens, divided by the length of the token without the ball, averaged over the two rows.
We try it on one scene, with the ball you *can* see.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def difference_map(tokens: Tensor, without_ball: Tensor) -> Tensor:
    """How far each token moved, relative to its own length. [..., time, rows, columns, d] twice -> [..., time, columns]."""
    return ((tokens - without_ball).norm(dim=-1) / without_ball.norm(dim=-1)).mean(-2)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

difference = difference_map(front["fast"][0], no_ball[0])
print("                column " + "".join(f"{c:5d}" for c in range(16)))
for s in range(8):
    print(f"slice {s} (frames {2 * s:2d}-{2 * s + 1:2d})" + "  " + "".join(f"{v:5.2f}" for v in difference[s].tolist()))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                column     0    1    2    3    4    5    6    7    8    9   10   11   12   13   14   15
slice 0 (frames  0- 1)   1.35 1.33 1.28 1.28 1.10 1.11 1.18 1.17 1.21 1.01 1.16 1.12 1.14 1.22 1.07 1.15
slice 1 (frames  2- 3)   1.20 1.34 1.20 1.23 1.25 1.26 1.19 1.21 1.05 0.86 1.02 1.11 0.98 1.18 0.92 1.11
slice 2 (frames  4- 5)   0.97 1.22 1.30 1.31 1.36 1.32 1.12 1.23 1.21 1.24 1.21 1.14 1.12 1.22 1.08 1.08
slice 3 (frames  6- 7)   1.07 1.19 1.25 1.29 1.31 1.34 1.33 1.34 1.30 1.27 1.21 1.13 1.27 1.09 1.14 1.17
slice 4 (frames  8- 9)   1.08 1.22 1.14 1.25 1.17 1.12 1.36 1.36 1.34 1.32 1.26 1.17 1.21 1.24 1.22 1.20
slice 5 (frames 10-11)   1.17 1.19 1.21 0.95 1.26 1.23 1.22 1.24 1.28 1.23 1.30 1.30 1.15 1.19 1.15 1.16
slice 6 (frames 12-13)   1.22 1.19 1.22 1.23 1.15 1.19 1.30 1.24 1.30 1.30 1.31 1.28 1.31 1.20 1.07 1.25
slice 7 (frames 14-15)   1.12 1.15 1.17 1.19 1.24 1.16 1.21 1.24 1.19 1.27 1.19 1.25 1.32 1.27 1.31 1.10</pre>

</details>

##### Question - the ball crosses the picture from left to right. Can you find it in this table? What do you notice?

<details><summary>Answer</summary>

No. Every number in the table is around 1.2, including columns and time slices that the ball never comes near. A value of 1 means that a token has moved as far as it is long. So one small ball has changed **every token of the clip**, and changed it a lot.

It isn't a mistake. All 2048 tokens look at each other in each of the encoder's 24 blocks, so news about the clip can spread everywhere, and here it does. "This token is different" only tells you that *something* in the clip is different.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A detector for the ball

We need to ask each token something more specific than "are you different?". We want to ask "**is there a ball here?**"

You've done something like this before: if you have two groups of activations, the difference between their means is a direction that tells them apart. The skill is in choosing the two groups, so that they differ in the ball and in nothing else.

Look at one time slice of the two visible clips. In the slow clip the ball is over column $i$, in the fast clip it's over column $j$. That gives us four tokens:

| | column $i$ | column $j$ |
| --- | --- | --- |
| slow clip | ball | no ball |
| fast clip | no ball | ball |

Take the mean of the "ball" tokens, minus the mean of the "no ball" tokens. Both means contain each place once and each clip once.
So anything that belongs to a place (the edge of the bar, a corner of the picture) cancels, and so does anything that belongs to a whole clip ("something moves fast here").

`utils.token_columns(path)` says over which column the ball is in each time slice. These are fractions, because the ball doesn't stop at the centres of our tokens; round them to index a token. Early on the two balls are close to each other, and then one token can see parts of both.
We leave those slices out.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build the detector

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

- `fit_ball_detector` returns `(direction, no_ball)`. `no_ball` is the mean token without a ball, and `direction` is the difference of the two means, **scaled** so that the mean "ball" token scores exactly 1. Use all scenes, both rows, and every time slice in which the two rounded columns are at least `min_gap` apart.
- `ball_map` gives every token the score `(token - no_ball) @ direction` and averages the two rows. A score of 0 means "like a place without a ball", and 1 means "like a place with a ball".

<details><summary>Hint 1</summary>

Loop over the time slices. In each, `slow[:, s, :, i]` holds the tokens with the ball over column `i`, for all scenes and both rows. Collect four such blocks in two lists, and take the means at the end.

</details>

<details><summary>Hint 2 - the scale</summary>

Call the difference of the means $\delta$. The mean "ball" token minus `no_ball` is $\delta$ itself. Which multiple of $\delta$ has a dot product of 1 with $\delta$?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_ball_detector(slow: Tensor, fast: Tensor, slow_col: Tensor, fast_col: Tensor, min_gap: int = 2) -> tuple[Tensor, Tensor]:
#     """`slow` and `fast` are tokens [scenes, time, rows, columns, d]; `slow_col` and `fast_col` [time] say where the ball is. Returns (direction [d], no_ball [d])."""
#     raise NotImplementedError()


# def ball_map(tokens: Tensor, detector: tuple[Tensor, Tensor]) -> Tensor:
#     """Score every token and average the rows: [..., time, rows, columns, d] -> [..., time, columns]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_ball_detector(slow: Tensor, fast: Tensor, slow_col: Tensor, fast_col: Tensor, min_gap: int = 2) -> tuple[Tensor, Tensor]:
    """`slow` and `fast` are tokens [scenes, time, rows, columns, d]; `slow_col` and `fast_col` [time] say where the ball is. Returns (direction [d], no_ball [d])."""
    with_ball, without_ball = [], []
    for s in range(slow.shape[1]):
        i, j = round(slow_col[s].item()), round(fast_col[s].item())
        if abs(i - j) < min_gap:
            continue
        with_ball += [slow[:, s, :, i], fast[:, s, :, j]]
        without_ball += [slow[:, s, :, j], fast[:, s, :, i]]
    ball, no_ball = t.cat(with_ball).flatten(0, 1).mean(0), t.cat(without_ball).flatten(0, 1).mean(0)
    direction = ball - no_ball
    return direction / (direction @ direction), no_ball


def ball_map(tokens: Tensor, detector: tuple[Tensor, Tensor]) -> Tensor:
    """Score every token and average the rows: [..., time, rows, columns, d] -> [..., time, columns]."""
    direction, no_ball = detector
    return ((tokens - no_ball) @ direction).mean(-2)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_ball_detector(fit_ball_detector, ball_map)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We fit the detector on the first 16 scenes and use it on the other 16. A direction in 1024 dimensions can separate almost any two small groups of tokens it was fitted on, so a score only counts on scenes the detector hasn't seen.

Note what the detector learns from: balls that are *visible*. It knows nothing about hidden ones.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

slow_col, fast_col = utils.token_columns(slow_path), utils.token_columns(fast_path)
fit, held_out = slice(0, 16), slice(16, 32)
detector = fit_ball_detector(front["slow"][fit], front["fast"][fit], slow_col, fast_col)
one_scene = ball_map(front["fast"][held_out][0], detector)
print("the ball is over column", [round(c, 1) for c in fast_col.tolist()])
print("                column " + "".join(f"{c:5d}" for c in range(16)))
for s in range(8):
    print(f"slice {s} (frames {2 * s:2d}-{2 * s + 1:2d})" + "  " + "".join(f"{v:5.1f}" for v in one_scene[s].tolist()))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">the ball is over column [0.6, 2.2, 3.8, 5.4, 7.0, 8.6, 10.2, 11.8]
                column     0    1    2    3    4    5    6    7    8    9   10   11   12   13   14   15
slice 0 (frames  0- 1)    0.9  1.1  0.5  0.1 -0.2  0.0 -0.0 -0.1 -0.1  0.1  0.1  0.0 -0.1 -0.0 -0.0  0.0
slice 1 (frames  2- 3)    0.2  0.5  1.1  0.6  0.3 -0.0 -0.0 -0.2 -0.1  0.1 -0.1 -0.2 -0.1 -0.3 -0.1 -0.1
slice 2 (frames  4- 5)   -0.1  0.1  0.4  0.8  1.2  0.6  0.1 -0.0 -0.1 -0.0 -0.1 -0.0  0.1  0.0 -0.1 -0.1
slice 3 (frames  6- 7)    0.1  0.2  0.1  0.1  0.5  0.8  1.1  0.5  0.1  0.1 -0.1  0.0  0.1  0.2  0.0  0.1
slice 4 (frames  8- 9)   -0.0 -0.1  0.0 -0.2 -0.1  0.3  0.7  1.1  0.6  0.4 -0.1  0.0 -0.1 -0.0  0.1 -0.0
slice 5 (frames 10-11)    0.1 -0.2  0.1  0.1 -0.1 -0.1  0.1  0.2  0.7  1.0  0.7  0.1 -0.0  0.3 -0.1  0.1
slice 6 (frames 12-13)    0.1  0.0  0.1  0.1 -0.2 -0.1 -0.2 -0.1  0.1  0.4  1.1  0.8  0.6  0.3 -0.1  0.3
slice 7 (frames 14-15)   -0.1 -0.2 -0.1 -0.0 -0.4 -0.2 -0.1 -0.2 -0.1 -0.1  0.2  0.6  1.1  0.9  0.3  0.1</pre>

</details>

##### Question - this is a scene the detector has never seen. Compare the table with the first line. Does the detector work?

<details><summary>Answer</summary>

Yes. In every time slice the scores near 1 sit in the columns around the ball, and they move to the right in step with it. Elsewhere the scores are close to 0, which means "like a place without a ball". Compare that with the first table, where every token had moved.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Behind the bar

Tables of numbers get tiring, so from here on `utils.draw_trace` draws such a map as a picture. Time runs down, columns run to the right, and the brightness is the ball score, on the same scale in every picture. On top it draws the paths we compare the map with.

Now the experiment. The first column of the figure will show the ball in front of the bar, the second one the ball that rolls behind it. Every map is an average over the 16 held-out scenes. The dashed line will mark the moment after which the hidden ball can't be seen any more.

**Make a prediction first:** in the second column, what will be left of the trace below the dashed line? Will it follow the slow path in one map and the fast path in the other, stay near the place where the ball was last seen, or do something else?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

behind = {"slow": ball_tokens(slow_path, scenes), "fast": ball_tokens(fast_path, scenes)}
stays = t.where(t.arange(8) < 4, t.nan, utils.token_columns(slow_path)[3])
paths = {"slow path": slow_col, "fast path": fast_col, "stays where it was": stays}

fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True, layout="constrained")
for row, speed in zip(axes, ["slow", "fast"]):
    for ax, tokens, where in zip(row, [front, behind], ["in front of", "behind"]):
        image = utils.draw_trace(ax, ball_map(tokens[speed][held_out], detector).mean(0), paths)
        ax.axhline(3.5, color="white", ls="--", lw=1)
        ax.text(15.3, 3.65, "covered from here on" if where == "behind" else "", color="white", fontsize=8, ha="right", va="top")
        ax.set_title(f"{speed} ball, {where} the bar", fontsize=10)
axes[0, 0].legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
fig.colorbar(image, ax=axes, label="ball score (1 = a visible ball)")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/encoder_traces.png" width="760">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - what do you notice?

<details><summary>Answer</summary>

The visible ball leaves a clean, bright trace that follows its own path from the top of the map to the bottom, once steep and once shallow. So the detector works, on scenes it hasn't seen, at both speeds, and on a gray bar as well as on the dark background.

The hidden ball's trace is just as bright until the ball reaches the bar. Then it **ends**. It doesn't follow the green or the blue line below the dashed line, and it doesn't stay at the dotted one either: apart from a weak afterglow in the first slice, everything is at the level of "no ball here".
The two maps look the same from there on.

By frame 8 you, who saw the same clips, could still point at the ball. This detector, on this encoder's tokens, can't.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- To ask whether a model keeps track of something it can't see, you need inputs that are **identical while you measure** and differ only before. Then any difference comes from the model's memory.
- A raw difference between tokens is a bad detector for V-JEPA 2: one small ball changes every token of the clip.
- A difference of two means finds the ball if the two groups contain the same places and the same clips, so that everything except the ball cancels.
- In the encoder's tokens, a visible ball draws a trace along its path. When it rolls behind the bar, the trace ends.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Put the picture to the test
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From a picture to a number

"I see nothing in the picture" is a weak argument. Perhaps the trace is too faint for the colour map, or the detector is blind to hidden balls. We'll measure it, with an interval, and then give the opposite claim every advantage we can think of.

First the measure. Take one time slice and the two hidden clips, and look at the same four tokens as before:

| | slow path's column | fast path's column |
| --- | --- | --- |
| slow clip | $a$ | $b$ |
| fast clip | $c$ | $d$ |

A trace that follows the ball makes $a$ and $d$ large. Many other things can make a single one of these numbers large too: a column that always scores high, a clip that scores higher everywhere, or a trace that stays at the place where the ball was last seen.
All of these cancel in what we'll call the **path contrast**, $\frac{1}{2}\big[(a-b) + (d-c)\big]$. (The name is ours; statisticians call such a double difference an *interaction*.) If each map has a trace as strong as a visible ball's on its own ball's path, the contrast is 1. If the two maps are the same, it's 0.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `path_contrast`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`slow_maps` and `fast_maps` are ball maps `[scenes, time, columns]`. Return the contrast of every scene, averaged over the time slices in `slices`: a tensor `[scenes]`. Round the paths to the nearest column, as in the detector.

Keep the scenes separate. They're the only independent things we have here, so the interval will be computed over them. The slices and tokens of one clip aren't independent of each other.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def path_contrast(slow_maps: Tensor, fast_maps: Tensor, slow_col: Tensor, fast_col: Tensor, slices: tuple[int, ...]) -> Tensor:
#     """How much more each scene's trace is on its own ball's path than on the other ball's path: [scenes]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def path_contrast(slow_maps: Tensor, fast_maps: Tensor, slow_col: Tensor, fast_col: Tensor, slices: tuple[int, ...]) -> Tensor:
    """How much more each scene's trace is on its own ball's path than on the other ball's path: [scenes]."""
    per_slice = []
    for s in slices:
        i, j = round(slow_col[s].item()), round(fast_col[s].item())
        slow_clip = slow_maps[:, s, i] - slow_maps[:, s, j]
        fast_clip = fast_maps[:, s, j] - fast_maps[:, s, i]
        per_slice.append((slow_clip + fast_clip) / 2)
    return t.stack(per_slice).mean(0)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_path_contrast(path_contrast)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The interval comes from `bootstrap_ci`, which you wrote in [0.7]: it draws the scenes again and again with replacement, and looks at how much the mean moves.

We measure in slices 5, 6 and 7 (frames 10 to 15). The hidden ball has been out of sight for at least two frames by then, and the two paths are two to four columns apart.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from chapter0_fundamentals.exercises.part7_foundations_toolkit.solutions import bootstrap_ci

t.set_default_dtype(t.float32)  # [0.7] works in float64, and importing it switches the default for everything that follows

HIDDEN_SLICES = (5, 6, 7)


def mean_and_interval(per_scene: Tensor) -> tuple[float, float, float]:
    """The mean over scenes and its 95% bootstrap interval."""
    low, high = bootstrap_ci(per_scene.numpy(), lambda x: x.mean(-1), n_boot=5000, alpha=0.05, rng=np.random.default_rng(0))
    return per_scene.mean().item(), low, high


if MAIN:
    for name, tokens in [("in front of the bar", front), ("behind the bar", behind)]:
        contrast = path_contrast(*(ball_map(tokens[speed][held_out], detector) for speed in ["slow", "fast"]), slow_col, fast_col, HIDDEN_SLICES)
        print(f"ball {name:20s} contrast {{:+.3f}}, 95% interval ({{:+.3f}}, {{:+.3f}})".format(*mean_and_interval(contrast)))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">ball in front of the bar  contrast +0.939, 95% interval (+0.901, +0.978)
ball behind the bar       contrast -0.008, 95% interval (-0.024, +0.007)</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does a high score mean that something moves?

The visible ball gets a high contrast. Before we lean on that number, let's try to fool it. If you can get a high score from maps in which **nothing moves**, then the score alone doesn't show that a model follows a ball.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - cheat the score

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`still_maps` returns two maps `[1, 8, 16]`, one for the slow and one for the fast clip. All scores lie between 0 and 1, and each map looks **the same in every time slice**. Within these rules, get the highest contrast you can.

**Make a guess first:** what's the best score that two maps without any movement can get?

<details><summary>Hint</summary>

You may choose the two maps separately. Look at the formula: where should the slow clip's map be bright, and where dark? The balls never share a column in slices 5 to 7.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def still_maps(slow_col: Tensor, fast_col: Tensor, slices: tuple[int, ...]) -> tuple[Tensor, Tensor]:
#     """Two maps [1, 8, 16] with scores between 0 and 1 that never change over time, and get as high a contrast as possible."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def still_maps(slow_col: Tensor, fast_col: Tensor, slices: tuple[int, ...]) -> tuple[Tensor, Tensor]:
    """Two maps [1, 8, 16] with scores between 0 and 1 that never change over time, and get as high a contrast as possible."""
    still_slow, still_fast = t.zeros(1, 8, 16), t.zeros(1, 8, 16)
    for s in slices:
        still_slow[:, :, round(slow_col[s].item())] = 1
        still_fast[:, :, round(fast_col[s].item())] = 1
    return still_slow, still_fast
# END SOLUTION


# HIDE
if MAIN:
    tests.test_still_maps(still_maps)
# END HIDE
if MAIN:
    print(f"contrast without any movement: {path_contrast(*still_maps(slow_col, fast_col, HIDDEN_SLICES), slow_col, fast_col, HIDDEN_SLICES).item():.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_still_maps` passed!
contrast without any movement: 1.000</pre>

</details>

##### Question - what kind of model would make maps like these?

<details><summary>Answer</summary>

One that knows *which clip* it's looking at and writes that down in different places: "slow" somewhere on the left and "fast" somewhere on the right, in every time slice. It has no idea where the ball is at any moment, and it gets a perfect score.

The contrast shows that each map is brighter in the columns that its own ball passes. It doesn't show that the bright spot is there **at the right time**. We need a second number for that.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - shuffle time

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

A good control keeps everything that a cheater could use and destroys only what you want to show. So keep the brightness of every column in every clip, and destroy the *order* of the time slices.

`shuffled_contrast` puts the slices of the maps into another order (the same order for both clips), leaves the paths as they are, and computes the contrast. Average it over **all** orders of `slices`, the true one included, and return one number per scene.

A still map doesn't notice: its shuffled contrast is as high as the real one. A trace that moves does. The difference, contrast minus shuffled contrast, is what we'll call the **moving part**. (That's our name for it.
Comparing a statistic with its values on shuffled data is the idea behind a *permutation test*.)

<details><summary>Hint</summary>

There are only six orders of three slices, so you can go through all of them; the module `itertools`, which we've imported, lists them. Whose slices should you move, and whose should stay? And does your function leave the caller's maps as they were?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def shuffled_contrast(slow_maps: Tensor, fast_maps: Tensor, slow_col: Tensor, fast_col: Tensor, slices: tuple[int, ...]) -> Tensor:
#     """The path contrast of each scene, averaged over all orders of the maps' time slices in `slices`: [scenes]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def shuffled_contrast(slow_maps: Tensor, fast_maps: Tensor, slow_col: Tensor, fast_col: Tensor, slices: tuple[int, ...]) -> Tensor:
    """The path contrast of each scene, averaged over all orders of the maps' time slices in `slices`: [scenes]."""
    per_order = []
    for order in itertools.permutations(slices):
        slow_shuffled, fast_shuffled = slow_maps.clone(), fast_maps.clone()
        slow_shuffled[:, list(slices)] = slow_maps[:, list(order)]
        fast_shuffled[:, list(slices)] = fast_maps[:, list(order)]
        per_order.append(path_contrast(slow_shuffled, fast_shuffled, slow_col, fast_col, slices))
    return t.stack(per_order).mean(0)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_shuffled_contrast(shuffled_contrast)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
From here on every result gets both numbers. `tracking` computes them with their intervals and prints them.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def tracking(name: str, slow_maps: Tensor, fast_maps: Tensor, slow_col: Tensor, fast_col: Tensor, slices: tuple[int, ...] = HIDDEN_SLICES) -> dict[str, tuple[float, float, float]]:
    """The contrast and its moving part, each as (mean, low, high) over the scenes."""
    contrast = path_contrast(slow_maps, fast_maps, slow_col, fast_col, slices)
    moving = contrast - shuffled_contrast(slow_maps, fast_maps, slow_col, fast_col, slices)
    result = {"contrast": mean_and_interval(contrast), "moving part": mean_and_interval(moving)}
    print(f"{name:37s}" + " | ".join("{} {:+.3f} ({:+.3f}, {:+.3f})".format(label, *numbers) for label, numbers in result.items()))
    return result


if MAIN:
    encoder_results = {
        name: tracking(name, *(ball_map(tokens[speed][held_out], detector) for speed in ["slow", "fast"]), slow_col, fast_col)
        for name, tokens in [("ball in front of the bar", front), ("ball behind the bar", behind)]
    }


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">ball in front of the bar             contrast +0.939 (+0.901, +0.978) | moving part +0.350 (+0.327, +0.372)
ball behind the bar                  contrast -0.008 (-0.024, +0.007) | moving part -0.007 (-0.022, +0.006)</pre>

</details>

##### Question - the visible ball's moving part is far below its contrast. Is something wrong?

<details><summary>Answer</summary>

No. In slices 5 to 7 the slow ball moves by about one column in all, so its map looks nearly the same in any order. Most of the moving part comes from the fast ball.
That makes the visible ball the yardstick: this is as large as the moving part gets for a trace that follows its ball perfectly, and it's what every later value has to be compared with.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Would we have seen a faint trace?

An interval around zero can mean two things: there's no trace, or our instrument is too blunt. The visible ball shows that the instrument works for a *strong* trace. What about a weak one?

We can find out, because we can make weak balls. `show_through=0.1` leaves a ghost of the ball on the bar: its colour is 10% ball and 90% bar. You can hardly see it yourself.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - how faint can a ball be?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Write this experiment yourself, from the clips to the figure:

1. For `show_through` in 0, 0.05, 0.1, 0.2, 0.4 and 1, compute the tokens of the slow and the fast clips on the **held-out** scenes, their ball maps, and `tracking`. Keep the detector you have; it was fitted on fully visible balls in the other scenes.
2. Store the results in `ghost_results`, a dictionary from `show_through` to what `tracking` returns.
3. Plot both numbers against `show_through`, with their intervals. Draw a line at 0.

**Make a prediction first:** what is the smallest of these values at which the moving part will be clear of zero?

<details><summary>Hint</summary>

You have all the pieces: `ball_tokens` films a path and runs the encoder, `ball_map` applies a detector, and `tracking` scores a pair of maps. Which of the arguments of `ball_tokens` change from level to level, and which have to stay the same?
For the plot: `ax.errorbar` wants the distances from the mean to the ends of the interval, not the ends themselves.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# ghost_results = {}
# # YOUR CODE HERE - measure the contrast at every level of show_through, then plot it
# END EXERCISE
# SOLUTION
ghost_results = {}
for show_through in [0.0, 0.05, 0.1, 0.2, 0.4, 1.0]:
    maps = [ball_map(ball_tokens(path, scenes[held_out], show_through), detector) for path in [slow_path, fast_path]]
    ghost_results[show_through] = tracking(f"show_through {show_through:.2f}", *maps, slow_col, fast_col)

fig, ax = plt.subplots(figsize=(6.5, 3.8))
for label, color in [("contrast", "#1b6ca8"), ("moving part", "#d1495b")]:
    means, lows, highs = np.array([result[label] for result in ghost_results.values()]).T
    ax.errorbar(range(len(means)), means, yerr=[means - lows, highs - means], fmt="o", capsize=4, color=color, label=label)
ax.axhline(0, color="black", lw=1)
ax.set_xticks(range(6), ["0\n(hidden)", "0.05", "0.1", "0.2", "0.4", "1\n(visible)"])
ax.set(xlabel="how much of the ball shows through the bar", title="How faint can a ball be?")
ax.legend()
plt.show()
# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/ghosts.png" width="620">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">show_through 0.00                    contrast -0.008 (-0.024, +0.007) | moving part -0.007 (-0.022, +0.006)
show_through 0.05                    contrast +0.857 (+0.824, +0.890) | moving part +0.337 (+0.316, +0.356)
show_through 0.10                    contrast +0.855 (+0.824, +0.884) | moving part +0.328 (+0.311, +0.344)
show_through 0.20                    contrast +0.887 (+0.859, +0.914) | moving part +0.340 (+0.321, +0.357)
show_through 0.40                    contrast +0.913 (+0.883, +0.943) | moving part +0.349 (+0.333, +0.366)
show_through 1.00                    contrast +0.939 (+0.901, +0.978) | moving part +0.350 (+0.327, +0.372)</pre>

</details>

##### Question - what do these numbers allow you to say about the hidden ball?

<details><summary>Answer</summary>

A ball that shows through at only 5% raises both numbers nearly as high as a fully visible one does (a contrast of 0.857 against 0.939), and the intervals are far away from 0. The hidden ball gives -0.008, with an interval from -0.024 to +0.007.

So the method doesn't need a bright ball. It finds one that you can hardly see. What we may say is: *in the direction in which this encoder writes down a visible ball, a hidden ball leaves less than 1% of a visible ball's trace.*

But be careful about what the ghosts prove. We varied how faint the ball is **in the pixels**.
The tokens hardly react to that: they report *that* there's a ball, whether it's at 5% or at 100%. So we've never seen a token that says "a ball, but only faintly", and we don't know how our detector would deal with a weak note about a hidden ball, or with one that's written in another direction.
The next section goes after that.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Give the other side its best chance

One objection is left, and it's a good one. Our detector learned what a *visible* ball looks like. Perhaps the model writes down a hidden ball in a different way ("something is behind here"), in a direction that our detector never looks at.

So let's build a detector for exactly that. `fit_ball_detector` doesn't care what kind of tokens it gets: fit it on the clips with the **hidden** ball, on time slices 4 to 7 only. If the model marks the place of a hidden ball in any consistent way, the difference of means will pick it up.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We fit this `hidden_detector` on the first 16 scenes and score it twice: on the scenes it was fitted on, and on the 16 held-out ones.
(A detector's scale is arbitrary: the balls it was fitted on score 1. So compare these contrasts with 0 and with their own intervals, not with the ones you had before.)

**Make a prediction first:** will the two contrasts agree? Will the second one be clear of zero?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

hidden_detector = fit_ball_detector(behind["slow"][fit][:, 4:], behind["fast"][fit][:, 4:], slow_col[4:], fast_col[4:])
refit = {}
for which, part in [("fitted on", fit), ("held out", held_out)]:
    maps = [ball_map(behind[speed][part], hidden_detector) for speed in ["slow", "fast"]]
    refit[which] = tracking(f"hidden ball, scenes {which}", *maps, slow_col, fast_col)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">hidden ball, scenes fitted on        contrast +1.000 (+0.708, +1.308) | moving part +0.551 (+0.334, +0.776)
hidden ball, scenes held out         contrast +0.544 (+0.274, +0.780) | moving part +0.221 (+0.034, +0.392)</pre>

</details>

(Your numbers may differ from ours by about 0.1 here. This detector is fitted on faint differences, so small changes in the tokens move it.)

##### Question - have we found the hidden ball after all?

Stop here for a moment. The scenes are held out and the interval is clear of zero. Would you announce it? What else could give this result?

<details><summary>Answer</summary>

Not yet. The detector was allowed to use *anything* that differs between the slow and the fast clips at these places. And we know something that differs: in Part 1 a change in one place left its mark on every token of the clip.

Suppose every token of the hidden slices carries a faint note about the past ("this was a fast one"), and the note is written a little differently in column 7 than in column 10. A difference of means over these columns will find it, and it will find it again in new scenes.
No token has to know where the ball is. That's the cheater from the beginning of this part, and this time nobody built it on purpose.

The moving part is a warning sign, but its interval is wide (0.034 to 0.392), and notes may also change from slice to slice. Held-out scenes can't separate the two explanations either, because in every scene the ball further to the right is also the ball that was faster. What could?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - try to break it

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

We need two hidden balls that are in different places, although both clips are equally fast. Then "this was a fast one" is of no help, and only a detector that finds *balls* can tell where to look.

Let two balls roll at the same speed, 0.0375, and let one of them **set off earlier**, so that it's last seen in frame 3 and the other one in frame 7. From frame 8 on, both clips show the same empty bar again, but the early ball is more than two columns ahead.
`rolling(speed, last_frame)` gives you such paths.

Compute `tracking` for the late against the early ball, on the held-out scenes, four times:

- the balls in front of the bar, with the old detector (`detector`);
- the balls in front of the bar, with a detector refitted on slices 4 to 7 of the *visible* slow and fast balls, exactly as we did for the hidden ones. That's the control: it shows whether refitting alone can break a detector;
- the balls behind the bar, with the old detector;
- the balls behind the bar, with `hidden_detector`.

Store the results in `same_speed`, under a label for each.

<details><summary>Hint</summary>

`path_contrast` doesn't know what "slow" and "fast" mean. It takes two sets of maps and the path that belongs to each. Which pair of paths do your maps belong to now?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def rolling(speed: float, last_frame: int = LAST_FRAME) -> Tensor:
    """The path of a ball that rolls at `speed` and slips behind the bar after `last_frame`, at the same place as our two balls."""
    return slow_path[LAST_FRAME] + speed * (t.arange(16) - last_frame)


# EXERCISE
# same_speed = {}
# # YOUR CODE HERE - film the late and the early ball, in front of and behind the bar, and measure the four contrasts
# END EXERCISE
# SOLUTION
same_speed = {}
late_and_early = [rolling(0.0375, last_frame) for last_frame in [7, 3]]
visible_detector = fit_ball_detector(front["slow"][fit][:, 4:], front["fast"][fit][:, 4:], slow_col[4:], fast_col[4:])
for where, show_through, own_detector in [("in front", 1.0, visible_detector), ("behind", 0.0, hidden_detector)]:
    pair = [ball_tokens(path, scenes[held_out], show_through) for path in late_and_early]
    for label, which in [("old detector", detector), ("refitted detector", own_detector)]:
        name = f"{where}, {label}"
        same_speed[name] = tracking(name, *(ball_map(tokens, which) for tokens in pair), *(utils.token_columns(path) for path in late_and_early))
# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">in front, old detector               contrast +0.876 (+0.828, +0.923) | moving part +0.518 (+0.482, +0.554)
in front, refitted detector          contrast +0.956 (+0.907, +1.004) | moving part +0.592 (+0.556, +0.627)
behind, old detector                 contrast -0.019 (-0.038, +0.001) | moving part -0.016 (-0.035, +0.002)
behind, refitted detector            contrast +0.070 (-0.166, +0.300) | moving part +0.021 (-0.179, +0.222)</pre>

</details>

##### Question - what had the new detector found?

<details><summary>Answer</summary>

Nothing that works as a ball detector. When the balls are visible, both detectors pass: they find the late and the early ball, each in its own place.
When the balls are hidden, the new detector fails: its contrast is 0.070, with an interval from -0.166 to +0.300, where the same detector gave 0.544 for the slow and the fast clips. (The interval is wide, so a small part of the effect could still be a ball.)

It fits what we suspected: the detector had learned to tell two kinds of *clip* apart by the notes they leave in particular columns. That's real information, and it's in the tokens, but it isn't "the ball is here".

Remember this one when you train probes. Held-out *scenes* protect you from noise. They don't protect you from a shortcut that is the same in every scene: in our pair of clips, a ball that was further to the right had always been faster too.
To rule that out, you need clips in which the two come apart.

Two failed detectors don't show that the tokens contain no trace of the hidden ball at all. A nonlinear probe, or one trained on thousands of clips, might find something.
What we've shown is that no trace turns up where a visible ball leaves a strong one, and that the one trace we did find wasn't tied to the ball.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We can check that explanation. If the hidden slices carry a signature of the whole clip, we don't need to know where the ball is to read it.
Average all tokens in slices 5 to 7, which leaves one vector for every clip, and see whether a difference of means tells the slow clips from the fast ones in scenes it hasn't seen.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pooled = {speed: behind[speed][:, list(HIDDEN_SLICES)].mean((1, 2, 3)) for speed in ["slow", "fast"]}  # [scenes, d]
signature = pooled["fast"][fit].mean(0) - pooled["slow"][fit].mean(0)
middle = (pooled["fast"][fit].mean(0) + pooled["slow"][fit].mean(0)) / 2
says_fast = {speed: (pooled[speed][held_out] - middle) @ signature > 0 for speed in ["slow", "fast"]}
correct = (~says_fast["slow"]).sum().item() + says_fast["fast"].sum().item()
print(f"slow or fast, from the empty-looking slices: {correct} of {len(scenes)} held-out clips right")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">slow or fast, from the empty-looking slices: 31 of 32 held-out clips right</pre>

</details>

##### Question - what does this tell you about the refitted detector?

<details><summary>Answer</summary>

So the hidden slices do remember something: whether this was the slow or the fast clip. Two clips differ in more than the ball's speed (in the slow clip the ball also starts further to the right), so we can't say it's the speed itself that is stored.
But tokens that look at an empty bar still know *which past they had*, and that was enough to fool a detector.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Another model, trained on pixels

**VideoMAE** is the best-known alternative to V-JEPA. It also hides parts of a video from itself, but it has to paint the missing *pixels*. Does that make it care more about where a ball is?
It works on clips of 224 x 224 pixels, so a time slice has 14 x 14 tokens, and its base model is smaller (86 million parameters). It was trained on a different set of videos too. So if the two models differ, we won't be able to say why.
We ask it one question only: does it keep a trace of the hidden ball?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

videomae = utils.load_videomae(device).to(DTYPE)


def videomae_tokens(path: Tensor, show_through: float) -> Tensor:
    clips = t.stack([utils.draw_clip(path.to(device), scene, 224, utils.WIDE_BAR, show_through) for scene in scenes])
    tokens = extract_video_features(utils.videomae_encoder(videomae), clips, *IMAGENET, (8, 14, 14), batch_size=4, device=device, dtype=DTYPE)
    return utils.ball_rows(F.layer_norm(tokens, tokens.shape[-1:]), scenes)


mae_cols = [utils.token_columns(path, 14) for path in [slow_path, fast_path]]
mae_front, mae_behind = ([videomae_tokens(path, show_through) for path in [slow_path, fast_path]] for show_through in [1.0, 0.0])
mae_detector = fit_ball_detector(*(tokens[fit] for tokens in mae_front), *mae_cols)
mae_results = {}
for name, pair in [("visible ball", mae_front), ("hidden ball", mae_behind)]:
    mae_results[name] = tracking(f"VideoMAE, {name}", *(ball_map(tokens[held_out], mae_detector) for tokens in pair), *mae_cols)
del videomae


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">VideoMAE, visible ball               contrast +0.719 (+0.660, +0.781) | moving part +0.216 (+0.187, +0.246)
VideoMAE, hidden ball                contrast +0.001 (+0.000, +0.002) | moving part -0.000 (-0.001, +0.000)</pre>

</details>

##### Question - does learning from pixels make a difference here?

<details><summary>Answer</summary>

VideoMAE drops the hidden ball as well. For both models the trace of a ball ends where the ball is covered up, whether the model was trained to predict pixels or representations.

So is that the answer to our question? The encoder's job is to describe the clip it's shown, and the last eight frames show an empty bar. Perhaps we've asked the half of the model that only *describes*.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- A score for tracking has to be attacked before it's trusted. Maps that never move, but differ between the clips, got a perfect contrast.
- A good control keeps what a cheater could use and destroys what you want to show. Here it keeps the brightness of every column in every clip, and destroys the order in time.
- An interval around zero means little without a check that the method would have seen something. Our method finds a ball at 5% opacity.
- A detector that works on held-out scenes can still have learned the wrong thing. Look for clips in which your claim and the shortcut come apart.
- Neither V-JEPA 2's encoder nor VideoMAE leaves a trace of the hidden ball that we could find.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Ask the predictor
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The other half of the model

The encoder turns what it's *shown* into tokens. We showed it an empty bar, and it reported an empty bar. That may be all there is to it. Or we asked the wrong half of the model.

V-JEPA is trained by hiding parts of a clip. The encoder sees only the tokens that are left, and a second network, the **predictor**, has to say what the tokens at the hidden places would have been. So filling in what's missing is the predictor's job.
It's a small transformer (12 layers, 22 million parameters) that comes with the released model, and you built its image cousin in [14.1]. It gets two kinds of input: the encoder's tokens at the visible places, and at every hidden place a copy of one learned vector, the **mask token**, which says "tell me what belongs here".
Every token knows its place and time.

The released checkpoint contains ten mask tokens. Which one do we use? Let's look at them.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

mask_tokens = vjepa2.predictor.embeddings.mask_tokens
print("shape:", tuple(mask_tokens.shape))
print("length of each mask token:", [round(length, 3) for length in mask_tokens.float().flatten(1).norm(dim=1).tolist()])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">shape: (10, 1, 1, 384)
length of each mask token: [0.769, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]</pre>

</details>

##### Question - which mask token would you use, and what would you expect from the others?

<details><summary>Answer</summary>

Number 0. The others are exactly zero, which is how they were initialised: training never touched them. A predictor that is given one of those receives an input it has never seen.

It pays to look. The `transformers` library uses mask token number **1** unless you tell it otherwise, so its default predictions come from an untrained vector. We'll use number 1 as a control.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - run the predictor

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

`predict_masked_tokens(model, clips, masked, mask_token)` returns the predictor's tokens at the masked places. `clips` are normalised, and `masked` is one flat boolean `[tokens]` for the whole batch. These are the parts you need:

- `model.encoder.embeddings(clips)` turns the clips into tokens `[n, 2048, 1024]`, and `model.encoder.layer` is the list of the encoder's blocks, followed by `model.encoder.layernorm`;
- `model.predictor.embeddings.predictor_embeddings` maps the encoder's tokens to the predictor's width, `model.predictor.embeddings.mask_tokens` has shape `[10, 1, 1, 384]`, `model.predictor.layer` holds the blocks, and `model.predictor.layernorm` followed by `model.predictor.proj` maps back to the encoder's width.

Positions work differently from what you've seen in [14.1]. They aren't added to the tokens.
Every block rotates its queries and keys according to the place of each token (a 3D version of rotary embeddings), so every block has to be told the places: `block(h, places)[0]`, where `places` is `[n, tokens]` and holds the index of each token in the full clip.

The hidden tokens must be gone **before the first block of the encoder**. If they're still there, the encoder has seen the future, and your prediction is worthless.

<details><summary>Hint 1 - the order of things</summary>

Embed all tokens and keep the visible ones. Run the encoder's blocks and its layer norm. Map to the predictor's width, append one mask token per hidden place, and run the predictor's blocks on the whole sequence. Keep the outputs at the hidden places.

</details>

<details><summary>Hint 2 - places</summary>

`(~masked).nonzero()[:, 0]` gives the indices of the visible tokens. In the predictor, the list of places has to be in the same order as the sequence you built.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @t.no_grad()
# def predict_masked_tokens(model, clips: Tensor, masked: Tensor, mask_token: int = 0) -> Tensor:
#     """What the predictor expects at the masked places, from the visible tokens alone: [n, masked tokens, d]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.no_grad()
def predict_masked_tokens(model, clips: Tensor, masked: Tensor, mask_token: int = 0) -> Tensor:
    """What the predictor expects at the masked places, from the visible tokens alone: [n, masked tokens, d]."""
    visible_idx, masked_idx = (~masked).nonzero()[:, 0], masked.nonzero()[:, 0]

    def places(idx: Tensor) -> Tensor:
        return idx[None].expand(len(clips), -1)

    h = model.encoder.embeddings(clips)[:, visible_idx]  # the hidden tokens are gone before any attention
    for block in model.encoder.layer:
        h = block(h, places(visible_idx))[0]
    context = model.predictor.embeddings.predictor_embeddings(model.encoder.layernorm(h))

    blanks = model.predictor.embeddings.mask_tokens[mask_token].expand(len(clips), len(masked_idx), -1)
    h = t.cat([context, blanks.to(context.dtype)], dim=1)
    for block in model.predictor.layer:
        h = block(h, places(t.cat([visible_idx, masked_idx])))[0]
    return model.predictor.proj(model.predictor.layernorm(h[:, len(visible_idx) :]))
# END SOLUTION


# HIDE
if MAIN:
    tests.test_predict_masked_tokens(predict_masked_tokens)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Cut the future out

Now we take the bar away. The ball rolls across an empty scene, and instead of hiding the ball behind something, we hide the second half of the *clip* from the model. The encoder gets time slices 0 to 3 (frames 0 to 7), and the predictor has to fill in all 1024 tokens of slices 4 to 7.

The last frame the model sees is the same for the slow and the fast ball, as before. And we keep the detector from Part 1. It was fitted on the *encoder's* tokens of visible balls, in other scenes, with a bar in the picture. The predictor's output has never been near it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

FUTURE = t.arange(8 * 16 * 16) >= 4 * 16 * 16  # time slices 4 to 7


def predicted_tokens(path: Tensor, scenes: list[utils.Scene], bar: tuple[float, float] | None = None, show_through: float = 0.0, mask_token: int = 0, hidden: Tensor = FUTURE, draw: Callable = utils.draw_clip) -> Tensor:
    """Let the model predict slices 4 to 7 of each clip from the tokens that aren't `hidden`; keep the two rows of the ball: [scenes, 4, 2, 16, 1024]."""
    mean, std = (t.tensor(x, device=device).view(3, 1, 1) for x in IMAGENET)
    out = []
    for i in range(0, len(scenes), 4):
        clips = t.stack([draw(path.to(device), scene, 256, bar, show_through) for scene in scenes[i : i + 4]])
        tokens = predict_masked_tokens(vjepa2, ((clips - mean) / std).to(DTYPE), hidden.to(device), mask_token)[:, -int(FUTURE.sum()) :]
        tokens = F.layer_norm(tokens.float().cpu(), tokens.shape[-1:]).reshape(len(clips), 4, 16, 16, -1)
        out.append(utils.ball_rows(tokens, scenes[i : i + 4]))
    return t.cat(out)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The signature figure

We put everything side by side. On the left is the visible ball and in the middle the ball behind the bar, both as the encoder sees them (you know these maps).
On the right is the new experiment: **there's no bar in these clips**, the encoder got frames 0 to 7 only, and everything below the dashed line was filled in by the predictor.

**Make a prediction first:** what will the predictor draw? A ball that moves on, and at the right speed for each clip? A ball that stays where it was last seen? One blurred ball at some average speed, the same in both maps? Or nothing, as in the middle?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

futures = {speed: ball_map(predicted_tokens(path, scenes[held_out]), detector) for speed, path in [("slow", slow_path), ("fast", fast_path)]}

fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4), sharex=True, sharey=True, layout="constrained")
for row, speed in zip(axes, ["slow", "fast"]):
    past = ball_map(ball_tokens({"slow": slow_path, "fast": fast_path}[speed], scenes[held_out], bar=None), detector)[:, :4]
    columns = {
        "bar, ball in front (encoder)": ball_map(front[speed][held_out], detector),
        "bar, ball behind (encoder)": ball_map(behind[speed][held_out], detector),
        "NO bar, future cut out (predictor)": t.cat([past, futures[speed]], dim=1),
    }
    for ax, (title, maps) in zip(row, columns.items()):
        image = utils.draw_trace(ax, maps.mean(0), paths)
        ax.axhline(3.5, color="white", ls="--", lw=1)
        note = "covered from here on" if "behind" in title else "predicted from here on" if "NO bar" in title else ""
        ax.text(15.3, 3.65, note, color="white", fontsize=8, ha="right", va="top")
        ax.set_title(f"{speed} ball, {title}", fontsize=10)
axes[0, 0].legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
fig.colorbar(image, ax=axes, label="ball score (1 = a visible ball)")
plt.show()
future_result = tracking("predictor, no bar", futures["slow"], futures["fast"], slow_col[4:], fast_col[4:], (1, 2, 3))
print("brightest score of the predicted fast ball in slices 4 to 7:", [round(score, 2) for score in futures["fast"].mean(0).amax(1).tolist()])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/signature.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">predictor, no bar                    contrast +0.603 (+0.563, +0.638) | moving part +0.111 (+0.100, +0.123)
brightest score of the predicted fast ball in slices 4 to 7: [0.87, 0.77, 0.59, 0.38]</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - what do you notice?

<details><summary>Answer</summary>

**It draws a ball, and the ball moves.** In the slow clip the predicted trace creeps to the right along the blue path, and in the fast clip it runs along the green one. Nobody showed the model these frames.
The last frame it saw was the same in both clips, so it must have used the frames before that to carry the ball on.

The trace isn't perfect: it gets weaker from slice to slice (from 0.87 to 0.38 at its brightest point for the fast ball) and wider, as if the model were less and less sure where the ball is. That's also why its moving part is 0.111, about a third of the visible ball's.

Be careful with the comparison between the middle and the right. These are two different networks with two different inputs: in the middle the encoder looks at a **bar**, and on the right the predictor fills in a scene **without one**.
So the figure doesn't say that the predictor keeps track of *hidden* balls. That's the next question.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How fast does it think the ball is?

The two paths in the figure were drawn by us. Let's ask without telling: which straight line through the map collects the most signal? Lay a line over the map, slide it sideways and turn it. Every angle stands for a speed.
(The same trick finds straight lines in photographs. It's called the Hough transform.)
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `scan_speeds`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

A line that passes column `start_col` with speed $v$ (in columns per frame) is over column `start_col + v * steps[k]` in the $k$-th time slice of the map. Read off the map's score there and average over the slices.

- The column is a fraction. Read between two columns by linear interpolation: 0.3 of the way from column 7 to column 8 means 0.7 times the score of column 7 plus 0.3 times the score of column 8.
- A path that leaves the picture stays at its edge (clamp the column to the range from 0 to the last column).

Return `[scenes, speeds]`.

<details><summary>Hint</summary>

Work out the column for every speed and time slice first, as a table `[speeds, time]`. Split each into a whole column and the fraction left over. If you index `maps` with the time slices and with that table of whole columns, what shape comes out? And what is to the right of the last column?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def scan_speeds(maps: Tensor, start_col: float, speeds: Tensor, steps: Tensor) -> Tensor:
#     """Average score of each map [scenes, time, columns] along the line of every candidate speed: [scenes, speeds]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def scan_speeds(maps: Tensor, start_col: float, speeds: Tensor, steps: Tensor) -> Tensor:
    """Average score of each map [scenes, time, columns] along the line of every candidate speed: [scenes, speeds]."""
    last = maps.shape[-1] - 1
    cols = (start_col + speeds[:, None] * steps).clamp(0, last)  # [speeds, time]
    low = cols.floor().long().clamp(max=last - 1)
    share = cols - low
    time = t.arange(maps.shape[1])
    return ((1 - share) * maps[:, time, low] + share * maps[:, time, low + 1]).mean(-1)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_scan_speeds(scan_speeds)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Two speeds aren't much of a test, so now we use seven, from -0.045 to +0.045 picture widths per frame. A negative speed is a ball that rolls to the left, and 0 is a ball that lies still. All seven balls are at the same place in the last frame the model sees.

**Make a prediction first:** we'll plot the speed of the predicted ball against the speed of the true ball. If the predictor were perfect, the points would lie on the diagonal. What would the plot look like if it always left the ball where it was? And where do you think it will really be?

You know from Part 2 that a still map can look like tracking. So we don't tell the search where the ball was last seen: it may try every starting column. For a map that doesn't move, the best line is then a vertical one, with speed 0, wherever the map is bright.
The last column of the printout shows this: it's the same search on maps that can't move, each clip's predicted map averaged over its four time slices.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

STEPS = 2.0 * t.arange(4) - 3  # frames from the middle of time slices 4 to 7
CANDIDATES = t.linspace(-0.08, 0.08, 81)  # picture widths per frame


def line_scores(maps: Tensor) -> Tensor:
    """The best score of any line with each candidate speed, over all starting columns: [scenes, speeds]."""
    return t.stack([scan_speeds(maps, column / 2, 16 * CANDIDATES, STEPS) for column in range(31)]).amax(0)


def implied_speeds(maps: Tensor) -> Tensor:
    """The speed of the line that collects the highest score in each map [scenes, 4, 16]: [scenes]."""
    return CANDIDATES[line_scores(maps).argmax(1)]


true_speeds = [-0.045, -0.03, -0.015, 0.0, 0.015, 0.03, 0.045]
speed_maps = {speed: ball_map(predicted_tokens(rolling(speed), scenes[held_out]), detector) for speed in true_speeds}
speed_results = {speed: mean_and_interval(implied_speeds(maps)) for speed, maps in speed_maps.items()}
still_results = {speed: implied_speeds(maps.mean(1, keepdim=True).expand(-1, 4, -1)).mean().item() for speed, maps in speed_maps.items()}
for speed, (mean, low, high) in speed_results.items():
    print(f"true speed {speed:+.3f}: predicted ball moves at {mean:+.3f}, 95% interval ({low:+.3f}, {high:+.3f}); the same map without its order in time {still_results[speed]:+.3f}")
utils.plot_speed_scan({speed: line_scores(maps).mean(0) for speed, maps in speed_maps.items()}, CANDIDATES, speed_results)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/speeds.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">true speed -0.045: predicted ball moves at -0.044, 95% interval (-0.050, -0.037); the same map without its order in time +0.000
true speed -0.030: predicted ball moves at -0.028, 95% interval (-0.030, -0.026); the same map without its order in time +0.000
true speed -0.015: predicted ball moves at -0.013, 95% interval (-0.015, -0.012); the same map without its order in time +0.000
true speed +0.000: predicted ball moves at -0.004, 95% interval (-0.006, -0.001); the same map without its order in time +0.000
true speed +0.015: predicted ball moves at +0.021, 95% interval (+0.020, +0.022); the same map without its order in time +0.000
true speed +0.030: predicted ball moves at +0.030, 95% interval (+0.028, +0.033); the same map without its order in time +0.000
true speed +0.045: predicted ball moves at +0.040, 95% interval (+0.035, +0.045); the same map without its order in time +0.000</pre>

</details>

##### Question - how good is it, and where does it fail?

<details><summary>Answer</summary>

The points follow the diagonal, for balls that go right, balls that go left, and one that doesn't move at all. A predictor that leaves the ball where it was would put all seven on the dotted line.

It isn't exact. The slowest ball to the right comes out too fast (+0.021 instead of +0.015), the ball that lies still drifts a little to the left (-0.004), and at +0.045 the prediction falls a bit short (+0.040). The two fastest balls are also the least certain: on the left, their curves have broad, flat tops, so many speeds fit almost equally well.

The last column of the printout is 0 everywhere, and it has to be. In a map that doesn't move, no tilted line can beat the best vertical one. So this column doesn't tell you anything about the model. It tells you what a cheater with still maps would get in this measurement.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## And behind the bar?

So the model can carry a ball into frames it has never seen, and yet the ball that rolls behind the bar vanishes from its tokens. But these were two different halves of the model. In the first case the *encoder* never got to see the future. In the second it saw it, and there was no ball in it.

To compare like with like, we should ask the **predictor** about the bar: show it the first half of the clip in which the ball reaches the bar and slips behind it, and let it fill in the rest.

**Make a prediction first:** will the predictor's ball roll on behind the bar?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

bar_futures = {(speed, 0.0): ball_map(predicted_tokens(path, scenes[held_out], bar=utils.WIDE_BAR), detector) for speed, path in [("slow", slow_path), ("fast", fast_path)]}
bar_results = {"behind the bar": tracking("predictor, ball behind the bar", bar_futures["slow", 0.0], bar_futures["fast", 0.0], slow_col[4:], fast_col[4:], (1, 2, 3))}


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">predictor, ball behind the bar       contrast +0.027 (+0.017, +0.036) | moving part +0.009 (+0.007, +0.011)</pre>

</details>

##### Question - what happened to the ball? Can you think of two different reasons?

<details><summary>Answer</summary>

It's almost gone. The contrast is 0.027, where the same predictor, for the same two paths, had 0.603 in an empty scene. (0.027 is clear of zero, so a little is left. It's about a twentieth of the trace.)

Here are two explanations.

- **The bar gets in the way.** The predictor is used to empty scenes. With a big gray bar in the picture it can't work out how the ball moves on, whether the ball is hidden or not.
- **It predicts what the encoder would see.** The predictor was trained to guess the *encoder's* tokens. In Part 2 you found no ball in the encoder's tokens behind a bar, as far as our detector can tell. So a predictor that understands the scene perfectly *should* draw an empty bar there.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise (no code) - find a test that separates them

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Take the two explanations from the answer above: "the bar gets in the way" and "it predicts what the encoder would see".

1. Describe one clip, made with the tools you have, for which they predict different things. The past the model gets to see should differ as little as possible from the past of the clip above.
2. Write down what each explanation predicts for your clip.
3. Which result would tell you that *both* are wrong?

<details><summary>Answer</summary>

1. The same bar, the same path, the same speed, but the ball rolls **in front of** the bar (`show_through=1`). In frames 0 to 7 the two clips differ only in the part of the ball that already overlaps the bar. (That part grows, though.
   In frame 7 the whole ball is visible in one clip and about 4% of it in the other. Keep it in mind.)
2. If the bar gets in the way, the predictor should lose this ball too. If it predicts what the encoder would see, it should draw this ball moving on, because in front of the bar a ball stays visible.
3. A trace in both clips. The model would then draw a ball behind the bar after all, contrary to both explanations. (No trace in either clip would fit the first explanation.)

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Run it. The two clips agree in almost everything the model gets to see: compare the last frames of the past in the top row of the figure.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for speed, path in [("slow", slow_path), ("fast", fast_path)]:
    bar_futures[speed, 1.0] = ball_map(predicted_tokens(path, scenes[held_out], bar=utils.WIDE_BAR, show_through=1.0), detector)
bar_results["in front of the bar"] = tracking("predictor, ball in front of the bar", bar_futures["slow", 1.0], bar_futures["fast", 1.0], slow_col[4:], fast_col[4:], (1, 2, 3))

fig = plt.figure(figsize=(9, 6.6), layout="constrained")
grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.8])
future_paths = {name: cols[4:] for name, cols in paths.items()}
for k, (name, show_through) in enumerate([("in front of", 1.0), ("behind", 0.0)]):
    clip = utils.draw_clip(fast_path, scenes[held_out][0], 256, utils.WIDE_BAR, show_through)
    for j, frame in enumerate([5, 7]):
        ax = fig.add_subplot(grid[0, 2 * k + j])
        ax.imshow(clip[frame].permute(1, 2, 0).numpy())
        ax.set(xticks=[], yticks=[], title=f"{name}, frame {frame}")
    ax = fig.add_subplot(grid[1, 2 * k : 2 * k + 2])
    image = utils.draw_trace(ax, bar_futures["fast", show_through].mean(0), future_paths, first_slice=4)
    ax.set_title(f"fast ball {name} the bar: the predicted future", fontsize=10)
fig.colorbar(image, ax=ax, label="ball score")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/bar_futures.png" width="760">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">predictor, ball in front of the bar  contrast +0.578 (+0.551, +0.607) | moving part +0.116 (+0.109, +0.123)</pre>

</details>

##### Question - which explanation survives?

<details><summary>Answer</summary>

"The bar gets in the way" is out: in front of the bar the predictor moves the ball on almost as well as without a bar (0.578 against 0.603). Behind it, next to nothing is left (0.027): a faint glow in the first predicted slices.

The second explanation has survived a test that could have refuted it, and it makes sense: the predictor is trained to say what the *encoder* would report, and as far as we can tell the encoder reports no ball there.

It isn't the only one left, though. The two pasts aren't quite the same. In frame 7 the whole ball is visible in front of the bar, and only about 4% of it behind the bar. Perhaps the predictor lost the ball because its last look at it was so poor.
Changing the clips won't settle this, but there's something else we can change.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Send the ball on a path of your own. `play_path` holds its position in each of the 16 frames, and the predictor only gets to see the first eight. Before you run the cell, say what you expect below the dashed line.

Some ideas: a ball that turns round in frame 5, a ball that speeds up, or `mask_token=1`, which training never touched.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

play_path = slow_path[LAST_FRAME] - 0.05 * (t.arange(16) - 5).abs() + 0.1  # rolls to the right until frame 5, then back
play_mask_token = 0

play_future = ball_map(predicted_tokens(play_path, scenes[held_out], mask_token=play_mask_token), detector).mean(0)
play_past = ball_map(ball_tokens(play_path, scenes[held_out], bar=None), detector).mean(0)[:4]
fig, ax = plt.subplots(figsize=(5.5, 3.6))
fig.colorbar(utils.draw_trace(ax, t.cat([play_past, play_future]), {"the ball": utils.token_columns(play_path)}), label="ball score")
ax.axhline(3.5, color="white", ls="--", lw=1)
ax.set_title("your ball: seen above the line, predicted below it", fontsize=10)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see an example output]]

r'''
<img src="media/your_ball.png" width="480">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- With its future cut out and no bar in the picture, V-JEPA 2's predictor carries a ball on into frames it was never shown, in the right direction and at roughly the right speed. What it needs for that was in the encoder's tokens of the *past*.
- A line search that may start anywhere can't be fooled by a map that stands still. Check a measurement of motion on something that doesn't move.
- When the ball rolls behind a bar, the predictor drops it, and when it rolls in front of the same bar, it doesn't. Two explanations are left: training never asked for hidden balls, or the past doesn't show enough of this one.
- Look at the parts of a checkpoint before you trust a library's defaults. Nine of the ten mask tokens here had never been trained.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Change what it learns from
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A claim about training, tested by training

Part 3 left us with a guess: the predictor drops the hidden ball because its training never asked for anything else. There's a rival, though.
Perhaps the tokens of the past don't contain what one would need to follow the ball behind a bar: it's covered up bit by bit, and the last thing the encoder saw of it was a sliver. Then no predictor could do it, whatever it's trained for.

These are claims about training, so we'll train. V-JEPA 2 itself is out of reach, but we can train a small predictor of our own on top of the frozen encoder. It gets the same input as before (the encoder's tokens of frames 0 to 7) and has to say what the tokens of frames 8 to 15 will be.

##### Question - what would you change, so that the new predictor has a reason to keep track of a hidden ball?

You may change one thing: the clips, the mask, the network, or the target.

<details><summary>Answer</summary>

The target. With more clips of the same kind, another mask or a bigger network, the right answer behind a bar would still be "an empty bar", and a better model would only be better at saying so.

So we'll train two predictors that differ in **nothing but their targets**:

- **What will be seen**: the encoder's tokens of the clip as it goes on. The ball is behind the bar. These are the answers that V-JEPA's own training would ask for.
- **What is there**: the same clip, except that from frame 8 on the ball is drawn *on top of* the bar. Frames 0 to 7 are the same, pixel for pixel, so the encoder's description of the future is the only thing that changes.

The predictor's input is identical in both cases. Only the answer sheet is different.

This is our own experiment, not something from a paper, and it only works because we made the clips. Nobody can tell you what's behind the bar in a video from the internet.

</details>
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

This is the network you ran in Part 3, in small, and the video cousin of the predictor you wrote in [14.1]. `forward(context, visible_idx, masked_idx)` gets the encoder's tokens at the visible places, `[n, visible, d_model]`, and returns `[n, masked, d_model]`.

It works at a smaller width, `d_pred`. Unlike V-JEPA 2 it *adds* a position code (`utils.sincos_3d(grid, d_pred)`) to every token, the mask tokens included. One learned mask token serves all hidden places.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class VideoPredictor(nn.Module):
#     def __init__(self, grid: tuple[int, int, int], d_model: int = 96, d_pred: int = 64, depth: int = 2, heads: int = 4):
#         super().__init__()
#         raise NotImplementedError()

#     def forward(self, context: Tensor, visible_idx: Tensor, masked_idx: Tensor) -> Tensor:
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class VideoPredictor(nn.Module):
    def __init__(self, grid: tuple[int, int, int], d_model: int = 96, d_pred: int = 64, depth: int = 2, heads: int = 4):
        super().__init__()
        self.inp = nn.Linear(d_model, d_pred)
        self.mask_token = nn.Parameter(t.zeros(d_pred))
        self.register_buffer("pos", utils.sincos_3d(grid, d_pred), persistent=False)
        self.blocks = nn.ModuleList(utils.Block(d_pred, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d_pred)
        self.out = nn.Linear(d_pred, d_model)

    def forward(self, context: Tensor, visible_idx: Tensor, masked_idx: Tensor) -> Tensor:
        visible = self.inp(context) + self.pos[visible_idx]
        blanks = (self.mask_token + self.pos[masked_idx]).expand(len(context), -1, -1)
        x = t.cat([visible, blanks], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x[:, len(visible_idx) :]))
# END SOLUTION


# HIDE
if MAIN:
    tests.test_video_predictor(VideoPredictor)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The clips to train on

We film 512 random scenes. The bar begins somewhere else in each of them and reaches the right edge of the picture, so a ball that has gone behind it doesn't come out again.
The speed is drawn at random between 0.01 and 0.06, and the ball disappears after one of the frames 4 to 7. So in every one of these clips, frames 8 to 15 show an empty bar. None of the scenes from Parts 1 to 3 is among them.

As before we keep only the two rows of tokens that the ball rolls along. That tells the predictor *how high* the ball rolls, for free. It doesn't tell it the column or the speed, and those are what we ask about.

There's a shortcut in this cell. In Part 3 you removed the hidden tokens by hand. If *all* tokens from frame 8 on are hidden, you can cut the clip instead and give the encoder the first eight frames. The result is the same.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def film(paths: list[Tensor], bars: list[tuple[float, float]], scenes: list[utils.Scene], on_top_from: int = 16, frames: int = 16) -> Tensor:
    """Tokens of hidden balls, with a path and a bar of its own for every scene: [scenes, frames / 2, 2, 16, 1024], in float16.

    From frame `on_top_from` on, the ball is drawn on top of the bar (16: never). `frames=8` shows the encoder the first eight frames only.
    """
    out = []
    for i in range(0, len(scenes), 4):
        batch = list(zip(paths[i : i + 4], scenes[i : i + 4], bars[i : i + 4]))
        clips = t.stack([utils.draw_clip(path.to(device), scene, 256, bar) for path, scene, bar in batch])
        if on_top_from < 16:
            on_top = t.stack([utils.draw_clip(path.to(device), scene, 256, bar, show_through=1.0) for path, scene, bar in batch])
            clips[:, on_top_from:] = on_top[:, on_top_from:]
        tokens = extract_video_features(utils.vjepa2_encoder(vjepa2), clips[:, :frames], *IMAGENET, (frames // 2, 16, 16), batch_size=4, device=device, dtype=DTYPE)
        out.append(utils.ball_rows(F.layer_norm(tokens, tokens.shape[-1:]), scenes[i : i + 4]).half())
    return t.cat(out)


if MAIN:
    rng = np.random.default_rng(1)
    train_scenes = utils.random_scenes(512, seed=1)
    train_bars = [(rng.uniform(0.2, 0.45), 1.0) for _ in train_scenes]
    # `rng.uniform(4, 8)` is the moment at which the last bit of the ball disappears, in frames.
    train_paths = [bar[0] + utils.RADIUS + rng.uniform(0.01, 0.06) * (t.arange(16) - rng.uniform(4, 8)) for bar in train_bars]
    past = film(train_paths, train_bars, train_scenes, frames=8)
    futures_to_learn = {
        "what will be seen": film(train_paths, train_bars, train_scenes)[:, 4:],
        "what is there": film(train_paths, train_bars, train_scenes, on_top_from=8)[:, 4:],
    }
    print("past:", tuple(past.shape), " future:", tuple(futures_to_learn["what is there"].shape))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Before we spend any time on training, we should check that the two answer sheets differ in the way we want: one with a ball, the other without. The detector from Part 1 can tell us.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train_cols = t.stack([utils.token_columns(path) for path in train_paths])[:, 4:].round().long()  # [clips, 4]
inside = train_cols <= 15  # some fast balls have left the picture by the end
for target, future in futures_to_learn.items():
    maps = ball_map(future.float(), detector)  # [clips, 4, 16]
    on_ball = maps.gather(2, train_cols.clamp(max=15)[..., None])[..., 0][inside].mean().item()
    print(f"{target:18s} ball score in the ball's column {on_ball:+.2f}, average over all columns {maps.mean().item():+.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">what will be seen  ball score in the ball's column -0.16, average over all columns -0.12
what is there      ball score in the ball's column +1.01, average over all columns +0.16</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The training loop

`train_predictor` is a loop like many you've written, so here it is. Check four things while you read it. The predictor's grid covers both halves of the clip, so the past has the first half of the token indices and the future the second half. The loss is V-JEPA's, the mean absolute difference.
And `seed` decides on the first weights *and* on the batches, so two calls with the same seed differ only in what you pass in.

The fourth is `wrong_pasts`. With this switch on, every future in the batch is paired with the past of a clip drawn at random, and with another one the next time. You'll need it in a moment.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_predictor(past: Tensor, future: Tensor, steps: int = 600, batch_size: int = 32, lr: float = 2e-3, seed: int = 0, d_pred: int = 128, wrong_pasts: bool = False) -> nn.Module:
    """A `VideoPredictor` trained to predict the tokens `future` from the tokens `past`, both [clips, slices, rows, columns, d]."""
    t.manual_seed(seed)
    clips, slices, rows, columns, d = past.shape
    predictor = VideoPredictor((2 * slices, rows, columns), d, d_pred, depth=3).to(past.device)
    visible_idx, masked_idx = t.arange(2 * slices * rows * columns, device=past.device).chunk(2)
    optimizer = t.optim.AdamW(predictor.parameters(), lr=lr, weight_decay=0.05, fused=True)
    scheduler = t.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        batch = t.randint(0, clips, (batch_size,), device=past.device)
        source = t.randint(0, clips, (batch_size,), device=past.device) if wrong_pasts else batch
        prediction = predictor(past[source].flatten(1, 3).float(), visible_idx, masked_idx)
        loss = (prediction - future[batch].flatten(1, 3).float()).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return predictor.eval()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - run the experiment

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30 minutes on this exercise.
> ```

Train predictors under **three** conditions, each with the seeds 0, 1 and 2:

- `"what will be seen"` and `"what is there"`, as above;
- `"wrong pasts"`: the targets of "what is there", but trained with `wrong_pasts=True`. This predictor sees as many balls in its targets, and its input says nothing about where they belong.

Then test all nine on hidden balls they haven't seen: the 16 held-out scenes with the wide bar, once with our slow and fast ball, and once with a new pair of speeds, 0.025 and 0.06.

1. Average the ball maps of the three seeds for each condition, and store what `tracking` says about them in `trained_results[condition, pair]`.
2. Draw the maps of the slow and the fast ball for all three conditions, with both paths on top.
3. The question is about a *difference* between two conditions that were tested on the same scenes. So compute it scene by scene: the contrast of "what is there" minus the contrast of "what will be seen", with an interval. Store it in `paired[pair]`.

**Make a prediction first:** what will each of the three conditions draw behind the bar? If "what is there" draws a ball in the right place, which of the two explanations at the start of this part is out? And what would you conclude if it draws nothing?

<details><summary>Hint 1 - the input</summary>

`film` wants one path and one bar for every scene, and here they're all alike. `rolling(speed)` from Part 2 gives you the path. How many frames may the encoder see, if you want tokens like the ones the predictor was trained on?

</details>

<details><summary>Hint 2 - shapes</summary>

The predictor returns `[16, 128, 1024]`. Reshape that to `[16, 4, 2, 16, 1024]` before you pass it to `ball_map`. Your maps then start with time slice 4: use `cols[4:]`, slices `(1, 2, 3)`, and `first_slice=4` for the drawing.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# trained_maps, trained_results, paired = {}, {}, {}
# # YOUR CODE HERE - train nine predictors, test them on both pairs of hidden balls, and draw the maps
# END EXERCISE
# SOLUTION
trained_maps, trained_results, paired = {}, {}, {}
pairs = [(SLOW, FAST), (0.025, 0.06)]
cols = {speed: utils.token_columns(rolling(speed))[4:] for pair in pairs for speed in pair}
test_past = {speed: film([rolling(speed)] * 16, [utils.WIDE_BAR] * 16, scenes[held_out], frames=8).to(device) for speed in cols}
conditions = {
    "what will be seen": (futures_to_learn["what will be seen"], False),
    "what is there": (futures_to_learn["what is there"], False),
    "wrong pasts": (futures_to_learn["what is there"], True),
}
visible_idx, masked_idx = t.arange(256, device=device).chunk(2)
for condition, (targets, wrong_pasts) in conditions.items():
    per_seed = {speed: [] for speed in cols}
    for seed in range(3):
        predictor = train_predictor(past.to(device), targets.to(device), seed=seed, wrong_pasts=wrong_pasts)
        for speed, tokens in test_past.items():
            with t.no_grad():
                predicted = predictor(tokens.flatten(1, 3).float(), visible_idx, masked_idx)
            per_seed[speed].append(ball_map(predicted.reshape(16, 4, 2, 16, -1).cpu(), detector))
    trained_maps[condition] = {speed: t.stack(maps) for speed, maps in per_seed.items()}  # [seeds, scenes, 4, 16]

for a, b in pairs:
    contrast = {}
    for condition, maps in trained_maps.items():
        args = (maps[a].mean(0), maps[b].mean(0), cols[a], cols[b])
        trained_results[condition, (a, b)] = tracking(f"{condition}, {a} / {b}", *args, (1, 2, 3))
        contrast[condition] = path_contrast(*args, (1, 2, 3))
        seeds = [path_contrast(maps[a][k], maps[b][k], cols[a], cols[b], (1, 2, 3)).mean().item() for k in range(3)]
        print("    contrast for each training seed: " + ", ".join(f"{x:+.3f}" for x in seeds))
    paired[a, b] = mean_and_interval(contrast["what is there"] - contrast["what will be seen"])
    print("    'what is there' minus 'what will be seen', scene by scene: {:+.3f} ({:+.3f}, {:+.3f})".format(*paired[a, b]))

fig, axes = plt.subplots(3, 2, figsize=(9.5, 8.4), sharex=True, sharey=True, layout="constrained")
for row, condition in zip(axes, conditions):
    for ax, speed in zip(row, [SLOW, FAST]):
        image = utils.draw_trace(ax, trained_maps[condition][speed].mean((0, 1)), {"slow path": cols[SLOW], "fast path": cols[FAST]}, first_slice=4)
        ax.set_title(f"{'slow' if speed == SLOW else 'fast'} hidden ball; trained on: {condition}", fontsize=10)
axes[0, 0].legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
fig.colorbar(image, ax=axes, label="ball score")
plt.show()
# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/trained_predictors.png" width="760">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">what will be seen, 0.015 / 0.05      contrast +0.004 (-0.001, +0.010) | moving part -0.002 (-0.004, +0.000)
    contrast for each training seed: +0.001, +0.003, +0.008
what is there, 0.015 / 0.05          contrast +0.958 (+0.920, +0.990) | moving part +0.349 (+0.331, +0.366)
    contrast for each training seed: +0.958, +0.960, +0.954
wrong pasts, 0.015 / 0.05            contrast -0.000 (-0.000, +0.000) | moving part +0.000 (-0.000, +0.000)
    contrast for each training seed: +0.000, -0.000, -0.000
    'what is there' minus 'what will be seen', scene by scene: +0.954 (+0.916, +0.985)
what will be seen, 0.025 / 0.06      contrast -0.007 (-0.010, -0.003) | moving part -0.006 (-0.009, -0.003)
    contrast for each training seed: -0.009, -0.006, -0.005
what is there, 0.025 / 0.06          contrast +0.891 (+0.848, +0.926) | moving part +0.492 (+0.459, +0.520)
    contrast for each training seed: +0.897, +0.889, +0.887
wrong pasts, 0.025 / 0.06            contrast -0.000 (-0.000, +0.000) | moving part +0.000 (-0.000, +0.000)
    contrast for each training seed: +0.000, -0.000, -0.000
    'what is there' minus 'what will be seen', scene by scene: +0.898 (+0.856, +0.932)</pre>

</details>

##### Question - what have you shown, and what not?

<details><summary>Answer</summary>

**What you've shown.** The three predictors have the same size, the same frozen encoder, and the same test clips. The first two even get exactly the same past. Only the answers they were trained to give differ.
Trained on what will be *seen*, the predictor has no use for the hidden ball, and nothing turns up on the bar (a contrast of 0.004 for our two speeds and -0.007 for the new pair). Trained on what is *there*, it moves the ball on behind the bar, further in the fast clip than in the slow one (0.958 and 0.891).
The difference between the two, scene by scene, is far from 0 (0.954 and 0.898), and all three training seeds agree.

So the tokens of the past *do* contain what you need to keep track of this ball, sliver or no sliver. For our small predictor, the poor last look isn't the obstacle. What it was asked for is.

The third predictor gets the same answers as the second, but its pasts come from other clips. All it can learn is where balls are on average, the same blur for every clip, and that's worth nothing here: its contrast is 0.000 for both pairs of speeds.
(Why a new wrong past at every step, and not one wrong partner per clip? We tried that first. With 512 fixed pairs there's something to learn by heart, and single runs kept a contrast of up to 0.15.)

**What you haven't shown.**

- That V-JEPA 2's own predictor drops the ball *for this reason*. It was trained on real videos, with other masks, and its encoder learned at the same time. What we have is an explanation that works in a small copy.
- That the encoder keeps track of hidden balls. Nothing here changes what we found in Part 2. The predictor we trained works the position out from frames in which the ball was visible.
- That "there" is a target you could use on real videos. We could draw it only because we made the clips ourselves, and we also told the predictor in which rows to look.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- If two explanations survive every clip you can think of, change the training. Keep everything else the same, down to the pixels of the past.
- Check that the two targets really differ before you train on them. If they don't, a null result means nothing.
- On the same frozen tokens, a small predictor trained on what will be *seen* drops the hidden ball, and one trained on what is *there* carries it on.
- Pasts from the wrong clips are the control for a predictor that only learned where balls usually are.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Build the rest of V-JEPA
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Where do the encoder's tokens come from?

Everything so far rested on tokens that somebody else had trained: a target encoder that says what a clip looks like. In your last experiment it was frozen. In V-JEPA it learns *together* with the predictor, from nothing but clips. How can that work, when the network writes its own answer sheet?

You know most of the parts from [14.1]. A **context encoder** sees part of the input, a **predictor** guesses the representation of the rest, and the **target encoder**, a slowly moving average of the context encoder, says what the right answer would have been. For video, two things change:

- **Tubelets instead of patches.** A token covers a small block of space *and* time. In our small world that's 2 frames x 4 x 4 pixels, so a clip with 16 frames of 32 x 32 pixels gives 8 x 8 x 8 = 512 tokens.
- **Tube masks.** Neighbouring frames look almost the same. If you hide a patch in one frame only, the model can copy it from the next frame and learns nothing. So V-JEPA hides the same region in *every* frame: a tube through time.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
`sample_tube_mask` draws the spatial part of such a mask. It keeps adding random rectangles until at least `mask_ratio` of the grid is hidden, and skips a rectangle that would leave nothing visible. `utils.expand_tube_mask` then repeats the result through time.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def sample_tube_mask(grid_hw: tuple[int, int], mask_ratio: float, generator: t.Generator) -> Tensor:
    """A random union of rectangles on a height x width token grid, covering at least `mask_ratio` of it (True = masked)."""
    height, width = grid_hw
    mask = t.zeros(height, width, dtype=t.bool)

    def draw(low: int, high: int) -> int:
        return int(t.randint(low, high, (1,), generator=generator))

    while mask.float().mean() < mask_ratio:
        h, w = draw(2, max(3, height // 2 + 1)), draw(2, max(3, width // 2 + 1))
        top, left = draw(0, height - h + 1), draw(0, width - w + 1)
        proposal = mask.clone()
        proposal[top : top + h, left : left + w] = True
        if not proposal.all():
            mask = proposal
    return mask


if MAIN:
    examples = [sample_tube_mask((8, 8), 0.6, t.Generator().manual_seed(seed)) for seed in range(4)]
    print("four tube masks, seen from the front (# = hidden in every frame)")
    for row in range(8):
        print("   ".join("".join(" #" if hidden else " ." for hidden in mask[row].tolist()) for mask in examples))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">four tube masks, seen from the front (# = hidden in every frame)
 . . . . . . . .    . . . # # # # .    . . . # # # # #    . . . . # # . .
 . . . # # # # #    # # # # # # # .    . . . # # # # #    . . # # # # # #
 . . . # # # # #    # # # # # # # .    # # # # # # # #    . . # # # # # #
 . . # # # # # #    # # # # . . # #    # # # # # # # #    . . # # # # # #
 . . # # # # # #    . # # . . . # #    # # # # . # # .    . . . # # # # #
 # # # # # # # #    . # # . . # # #    . # # # . # # .    . # # # # # # #
 # # # # # # # #    . . . . . # # #    . # # . . . . .    . # # # # # # .
 # # . . # # # #    . . . . . # # #    . . . . . . . .    . . . . . # # .</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `VideoEncoder`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

The encoder cuts the clip `[n, frames, 3, H, W]` into tubelets, embeds each as a token, adds a position code to every token (`utils.sincos_3d(grid, d_model)`, fixed, so register it as a buffer), and runs `depth` transformer blocks (`utils.Block(d_model, heads)`) and a final layer norm.

With `visible_idx=None` it returns all tokens. With indices, it returns those tokens only, and the pixels of the others must have no influence on them. You've seen in Part 3 when they have to go.

One layer can do the cutting and the embedding together: a 3D convolution, if you choose its kernel and its stride well. The tokens have to come out ordered by time slice, then row, then column, because that's how the position codes are ordered.

<details><summary>Hint</summary>

`nn.Conv3d` wants the channels *before* the time axis, and our clips have them after it. What shape does the convolution return, and which axes do you have to merge to get a list of tokens?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class VideoEncoder(nn.Module):
#     def __init__(self, grid: tuple[int, int, int], d_model: int = 96, depth: int = 3, heads: int = 4, tubelet: tuple[int, int, int] = (2, 4, 4)):
#         super().__init__()
#         raise NotImplementedError()

#     def forward(self, videos: Tensor, visible_idx: Tensor | None = None) -> Tensor:
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class VideoEncoder(nn.Module):
    def __init__(self, grid: tuple[int, int, int], d_model: int = 96, depth: int = 3, heads: int = 4, tubelet: tuple[int, int, int] = (2, 4, 4)):
        super().__init__()
        self.embed = nn.Conv3d(3, d_model, tubelet, stride=tubelet)
        self.register_buffer("pos", utils.sincos_3d(grid, d_model), persistent=False)
        self.blocks = nn.ModuleList(utils.Block(d_model, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, videos: Tensor, visible_idx: Tensor | None = None) -> Tensor:
        x = self.embed(videos.permute(0, 2, 1, 3, 4))  # Conv3d wants channels before time: [n, d, time, height, width]
        x = x.flatten(2).transpose(1, 2) + self.pos
        if visible_idx is not None:
            x = x[:, visible_idx]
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
## Can the loss be cheated?

The target comes from a network that is itself being trained, so there's an easy way out: make every clip look the same, and the predictor's job becomes trivial. In [14.1] you saw this **collapse**. The slow target encoder and the stop-gradient make it less likely, but they don't rule it out.

What we do to the target before comparing makes a difference too. Let $z$ be the target encoder's token at some place, for the clips in a batch. We'll try two options:

- `"layer"`: normalise each token on its own, over its features. This is what V-JEPA's released training code does.
- `"batch"`: standardise each feature over the clips in the batch, separately for every place: $(z - \text{mean}) / (\text{std} + 0.001)$.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - what does shrinking buy?

Take a pencil for this one.

Suppose the encoder gives clip $i$ the token $z_i = c + s\,u_i$. The vector $c$ is the same for all clips, $u_i$ differs from clip to clip (each feature with a standard deviation of about 1), and $s$ says how strongly the token depends on the clip.
The predictor is lazy: it outputs the best constant, whatever the clip.

Now let the encoder shrink $s$ towards 0.

1. With the `"layer"` target, what happens to the loss on the way?
2. With the `"batch"` target, what happens to it while $s$ is much larger than 0.001? And when $s$ is much smaller?
3. Someone says: "the batch target always has a variance of 1, so it rules collapse out." Are they right?

<details><summary>Answer</summary>

1. The normalised token is close to the normalised $c$, plus a part that varies between clips and is proportional to $s$. The lazy predictor's error is that varying part, so the loss falls along with $s$, all the way to 0. **Every bit of shrinking is rewarded.**
2. The target is $\dfrac{s\,(u_i - \bar u)}{s\,\text{std}(u) + 0.001}$. While $s \gg 0.001$ the $s$ almost cancels (at $s = 0.1$ the target is 1% smaller than at $s = 1$), so **shrinking earns next to nothing**.
   Once $s \ll 0.001$ the constant in the denominator takes over, the target is about $1000\,s\,(u_i - \bar u)$, and the loss falls to 0.
3. No. Its variance is close to 1 only as long as the features vary much more than 0.001, and it never quite gets there. An encoder that gives every clip exactly the same token has a loss of 0 with either target.
   What the batch target changes is the way there: it's an almost flat plain with a cliff at the far end, where the layer norm offers a slope that leads straight down. This calculation is about one lazy predictor and one way to shrink.
   Whether a real training run goes there is something we have to look at.

</details>

Let's check the plain and the cliff with random numbers.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

g = t.Generator().manual_seed(0)
constant, varying = 2 * t.randn(96, generator=g), t.randn(4096, 96, generator=g)
shrink = [1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 3e-4, 1e-4, 0]
print("      s   layer target   batch target      (loss of the best constant prediction)")
for s in shrink:
    z = constant + s * varying
    targets = [F.layer_norm(z, z.shape[-1:]), (z - z.mean(0)) / (z.std(0) + 1e-3)]
    print(f"{s:7g}" + "".join(f"{(x - x.median(0).values).abs().mean():15.3f}" for x in targets))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">      s   layer target   batch target      (loss of the best constant prediction)
      1          0.343          0.797
    0.3          0.113          0.795
    0.1          0.038          0.790
   0.03          0.011          0.772
   0.01          0.004          0.725
  0.003          0.001          0.598
  0.001          0.000          0.399
 0.0003          0.000          0.184
 0.0001          0.000          0.073
      0          0.000          0.000</pre>

</details>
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
> You should spend up to 20-25 minutes on this exercise.
> ```

Put the pieces together:

- `context_encoder`, a `VideoEncoder`; `target_encoder`, a copy of it that gets no gradients; and `predictor`, a `VideoPredictor`.
- `loss(videos, mask)`, where `mask` is a flat boolean `[tokens]`, true where hidden, and the same for the whole batch. The context encoder sees the visible tokens, the target encoder sees the *whole* clip, and the predictor's output is compared with the target encoder's tokens at the hidden places.
  The target is normalised first, as `target_norm` says (`"layer"` or `"batch"`; `eps` is the 0.001 from above).
- `after_step()` moves the target encoder a little towards the context encoder. That's `update_target_encoder(online, target, ema_decay)`, which you wrote in [14.1].
- `features(videos)` returns the target encoder's tokens for a whole clip.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from chapter14_jepa_world_models.exercises.part1_ijepa_from_scratch.solutions import update_target_encoder


# EXERCISE
# class SmallVJEPA(nn.Module):
#     def __init__(self, grid: tuple[int, int, int], d_model: int = 96, depth: int = 3, heads: int = 4, momentum: float = 0.99, target_norm: str = "batch", eps: float = 1e-3):
#         super().__init__()
#         raise NotImplementedError()

#     def loss(self, videos: Tensor, mask: Tensor) -> Tensor:
#         """One V-JEPA loss on a batch; `mask` is a flat boolean [tokens], True = masked."""
#         raise NotImplementedError()

#     def after_step(self) -> None:
#         raise NotImplementedError()

#     def features(self, videos: Tensor) -> Tensor:
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class SmallVJEPA(nn.Module):
    def __init__(self, grid: tuple[int, int, int], d_model: int = 96, depth: int = 3, heads: int = 4, momentum: float = 0.99, target_norm: str = "batch", eps: float = 1e-3):
        super().__init__()
        self.grid, self.momentum, self.target_norm, self.eps = grid, momentum, target_norm, eps
        self.context_encoder = VideoEncoder(grid, d_model, depth, heads)
        self.target_encoder = copy.deepcopy(self.context_encoder).requires_grad_(False)
        self.predictor = VideoPredictor(grid, d_model, heads=heads)

    def loss(self, videos: Tensor, mask: Tensor) -> Tensor:
        """One V-JEPA loss on a batch; `mask` is a flat boolean [tokens], True = masked."""
        visible_idx, masked_idx = (~mask).nonzero()[:, 0], mask.nonzero()[:, 0]
        prediction = self.predictor(self.context_encoder(videos, visible_idx), visible_idx, masked_idx)
        with t.no_grad():
            z = self.target_encoder(videos)[:, masked_idx]
            if self.target_norm == "layer":
                target = F.layer_norm(z, z.shape[-1:])
            else:
                target = (z - z.mean(0)) / (z.std(0) + self.eps)
        return (prediction - target).abs().mean()

    def after_step(self) -> None:
        update_target_encoder(self.context_encoder, self.target_encoder, self.momentum)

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
## What does a falling loss mean?

Time to train. Our clips are the simplest world we can think of: one ball that rolls at a constant speed in a random direction and bounces off the walls. `bouncing_clips` makes new ones on the fly, so the model never sees a clip twice.

There's a trap in the loss curve of a model like this. A supervised model's loss is measured against labels that stay where they are. Here the target encoder changes all the time, so the loss can fall for two reasons:

- the predictor gets better at its job;
- the job gets easier, because the targets of different clips become more and more alike.

One number separates them: the loss of the **lazy predictor** from your derivation, which gives the same answer for every clip. The best such answer, for the mean absolute difference, is the median over the clips, taken separately for each place and feature.
(We'll take the medians of the test clips themselves. That's a small head start for the lazy predictor, which no real predictor gets.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def bouncing_clips(n: int, generator: t.Generator) -> Tensor:
    """`n` clips of one bouncing ball, [n, 16, 3, 32, 32], on the generator's device."""
    place, angle, speed = (t.rand(n, 1, k, generator=generator, device=generator.device) for k in (2, 1, 1))
    velocity = 0.06 * speed * t.cat([(2 * t.pi * angle).cos(), (2 * t.pi * angle).sin()], -1)
    return utils.render_balls(utils.simulate_bounces(0.08 + 0.84 * place, velocity, 16), 32, occluder=False)


def tube_mask(generator: t.Generator) -> Tensor:
    """A new tube mask for the 8 x 8 x 8 grid, flat: True where a token is hidden."""
    return utils.expand_tube_mask(sample_tube_mask((8, 8), 0.6, generator), 8)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - train it, and keep an eye on the lazy predictor

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25-30 minutes on this exercise.
> ```

`train_and_watch` trains a `SmallVJEPA((8, 8, 8), target_norm=..., eps=...)` for `steps` steps.
Use 64 new clips and one new tube mask per step, AdamW with a learning rate of 0.001 and a one-cycle schedule as in `train_predictor`, clip the gradient's norm at 1, and don't forget `after_step`. Let `seed` decide on the weights, the clips and the masks.

Every 100 steps, before the update (and once more at the very end), take the test clips and the test mask below and write down four numbers, `(step, loss, lazy_loss, spread)`:

- `loss`: the model's loss on the test clips;
- `lazy_loss`: what the loss would be if the predictor gave the best constant answer;
- `spread`: how much the target encoder's tokens differ between clips, *before* they're normalised (the standard deviation over the clips, averaged over places and features).

Return the list. The cell after this one runs it for both targets, with three seeds each.

**Make a prediction first:** which of the two targets will end with the lower loss? And will either model beat its own lazy predictor?

<details><summary>Hint 1 - the target</summary>

You need the normalised target for the lazy loss, and `loss` computes it inside. Move that computation into a small function that both can use, or repeat the two lines.

</details>

<details><summary>Hint 2 - the lazy loss</summary>

"Constant" means the same for every clip, but it may differ from place to place and from feature to feature. So over which axis of `[clips, masked tokens, d]` do you take the median?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    test_clips = bouncing_clips(256, t.Generator(device).manual_seed(99))
    test_mask = tube_mask(t.Generator().manual_seed(99)).to(device)


# EXERCISE
# def train_and_watch(target_norm: str, seed: int = 0, eps: float = 1e-3, steps: int = 2000) -> list[tuple[int, float, float, float]]:
#     """Train a `SmallVJEPA` and return `(step, loss, lazy_loss, spread)` on the test clips for every 100th step and the last."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.no_grad()
def measure(model: SmallVJEPA, videos: Tensor, mask: Tensor) -> tuple[float, float, float]:
    """The model's loss, the loss of the best constant answer, and the spread of the raw targets over the clips."""
    z = model.target_encoder(videos)[:, mask]
    target = F.layer_norm(z, z.shape[-1:]) if model.target_norm == "layer" else (z - z.mean(0)) / (z.std(0) + model.eps)
    lazy_loss = (target - target.median(0).values).abs().mean()
    return model.loss(videos, mask).item(), lazy_loss.item(), z.std(0).mean().item()


def train_and_watch(target_norm: str, seed: int = 0, eps: float = 1e-3, steps: int = 2000) -> list[tuple[int, float, float, float]]:
    """Train a `SmallVJEPA` and return `(step, loss, lazy_loss, spread)` on the test clips for every 100th step and the last."""
    t.manual_seed(seed)
    model = SmallVJEPA((8, 8, 8), target_norm=target_norm, eps=eps).to(device)
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = t.optim.AdamW(trained, lr=1e-3, weight_decay=0.04, fused=True)
    scheduler = t.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=steps, pct_start=0.1)
    clip_rng, mask_rng = t.Generator(device).manual_seed(seed), t.Generator().manual_seed(seed)
    curve = []
    for step in tqdm(range(steps + 1), desc=f"{target_norm} target, seed {seed}", leave=False):
        if step % 100 == 0 or step == steps:
            curve.append((step, *measure(model, test_clips, test_mask)))
        if step == steps:
            break
        loss = model.loss(bouncing_clips(64, clip_rng), tube_mask(mask_rng).to(device))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(trained, 1.0)
        optimizer.step()
        scheduler.step()
        model.after_step()
    return curve
# END SOLUTION


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

curves = {target_norm: [train_and_watch(target_norm, seed) for seed in range(3)] for target_norm in ["layer", "batch"]}

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
for (target_norm, runs), color in zip(curves.items(), ["#d1495b", "#1b6ca8"]):
    for seed, curve in enumerate(runs):
        step, loss, lazy_loss, spread = zip(*curve)
        left.plot(step, loss, color=color, alpha=0.8, label=f"{target_norm} target: the model" if seed == 0 else None)
        left.plot(step, lazy_loss, ":", color=color, alpha=0.8, label=f"{target_norm} target: the lazy predictor" if seed == 0 else None)
        right.plot(step, spread, color=color, alpha=0.8, label=f"{target_norm} target" if seed == 0 else None)
left.set(xlabel="training step", ylabel="loss on test clips", ylim=(0, None), title="How well is the target predicted? (three seeds)")
right.set(xlabel="training step", ylabel="spread between clips", ylim=(0, None), title="How different are the clips to the target encoder?")
left.legend(fontsize=8)
right.legend(fontsize=8)
plt.show()
for target_norm, runs in curves.items():
    for seed, curve in enumerate(runs):
        step, loss, lazy_loss, spread = curve[-1]
        lowest = min(row[3] for row in curve)
        print(f"{target_norm} target, seed {seed}: loss {loss:.3f}, lazy predictor {lazy_loss:.3f} (ratio {loss / max(lazy_loss, 1e-9):.2f}), spread {curve[0][3]:.3f} at the start, {lowest:.3f} at its lowest, {spread:.3f} at the end")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/training.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">layer target, seed 0: loss 0.005, lazy predictor 0.003 (ratio 1.86), spread 0.051 at the start, 0.011 at its lowest, 0.011 at the end
layer target, seed 1: loss 0.006, lazy predictor 0.003 (ratio 1.73), spread 0.064 at the start, 0.012 at its lowest, 0.013 at the end
layer target, seed 2: loss 0.005, lazy predictor 0.003 (ratio 1.52), spread 0.052 at the start, 0.012 at its lowest, 0.012 at the end
batch target, seed 0: loss 0.340, lazy predictor 0.858 (ratio 0.40), spread 0.051 at the start, 0.022 at its lowest, 0.831 at the end
batch target, seed 1: loss 0.345, lazy predictor 0.850 (ratio 0.41), spread 0.064 at the start, 0.030 at its lowest, 0.873 at the end
batch target, seed 2: loss 0.398, lazy predictor 0.858 (ratio 0.46), spread 0.052 at the start, 0.025 at its lowest, 0.887 at the end</pre>

</details>

##### Question - what do the two loss curves tell you?

<details><summary>Answer</summary>

**The layer target's loss falls to almost nothing, and that's the bad run.** Its lazy predictor starts out near zero already: to the target encoder all clips look nearly the same, and during training they become more alike still (the spread falls from about 0.06 to 0.012). At the end the model is *worse* than a constant answer.
It has learned to say almost the same thing about every clip, while its loss curve looked better and better.

**The batch target's loss ends far higher, and that's the run in which something happens.** For the first few hundred steps the spread falls here too, so nothing in this target forbids it. Then it turns round, and within one or two hundred steps it's higher than it ever was.
The loss goes *up* at that moment, because targets that differ between clips are harder to predict. At the end the model's loss is 0.40 to 0.46 times the lazy predictor's. No constant answer can do that: the model must be using what it sees in the visible tokens.

All three seeds agree on this. What differs from seed to seed is the moment at which the batch run turns round, so don't read much into that.

A loss like this one can only be read next to the loss of a predictor that knows nothing. And even then, these numbers say *whether* the model tells clips apart, not *what* it has learned about them, such as the ball's speed. For that you'd need a probe on held-out clips.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- V-JEPA hides tubes that go through the whole clip, so that no hidden patch can be copied from a neighbouring frame.
- When the target comes from the model itself, a falling loss can mean a better predictor or an easier target. Compare it with the best constant answer, and watch how much the targets differ between clips.
- Normalising each token over its features leaves the way into collapse open. In our small runs, standardising each feature over the batch didn't stop the first steps on that way, but every model turned round and came back.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What have we learned?

Every claim should come with the experiment that carries it. These are ours:

| What we can say | What it rests on |
| --- | --- |
| In V-JEPA 2's encoder, the trace of a ball ends where the ball is covered up. | The path contrast of the hidden balls, next to ghosts at 5% that we did find (Part 2) |
| There's a trace of the *past* behind the bar, but the one we found isn't tied to the ball. | A refitted detector that works for slow against fast and fails for two balls of the same speed (Part 2) |
| The predictor carries a ball on into frames it was never shown, and at roughly the right speed. | The signature figure, and seven speeds from left to right (Part 3) |
| It drops a ball that rolls behind a bar, and the bar itself isn't the reason. | The same bar with the ball in front of it (Part 3) |
| The tokens of the past are enough to follow this ball behind the bar, if training asks for it. | Three small predictors that differ in their answers or in their pasts, and in nothing else (Part 4) |
| A falling loss can mean that the target has become empty. | The best constant answer, next to the loss (Part 5) |

And one about our own tools: a high contrast doesn't show that anything moves. Two maps that stood still got a perfect one.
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
You've followed a ball behind a bar and into frames that nobody showed the model, and you've trained models that did and didn't keep track of it. We ran five more experiments and haven't shown you any of them.
Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried.
A wrong answer here isn't a failure. It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case close to the ones you tried.
- **Medium** means one setting beyond the range you ran.
- **Hard** means a regime you never saw, where two things you know pull in different directions.

**Scoring.** The right answer earns full points and any other answer earns nothing. There are 12 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** The first three questions are about V-JEPA 2's own predictor and a ball that rolls to the right at 0.045 picture widths per frame, without a bar.
The model sees time slices 0 to 3, and `implied_speeds` measures how fast its predicted ball moves in slices 4 to 7. You know this experiment from Part 3, where the predicted ball moved at 0.040.

All five were run on 80 new scenes. The numbers are means over the scenes.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A digit instead of a ball &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** The predictor carries a coloured disc on into the frames it hasn't seen.

**This question changes.** A white handwritten digit slides along the same path, without turning. It's 0.3 picture widths wide, about twice as wide as the ball. The detector is still the one you fitted on balls.

```diff
  path = rolling(0.045)
- maps = ball_map(predicted_tokens(path, new_scenes), detector)
+ maps = ball_map(predicted_tokens(path, new_scenes, draw=utils.draw_digits(digits)), detector)
```

**What does the trace in the predicted slices do?** Answer with one word:

- `vanishes`: the brightest score in slices 5 to 7 is below 0.15;
- `stays`: there's a trace, and it's slower than 0.01 picture widths per frame;
- `moves`: there's a trace, and it's at least that fast.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Half the past &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** The model saw frames 0 to 7, which are four time slices, before it had to predict.

**This question changes.** It sees the last two of them only, frames 4 to 7.

```diff
+ time_slice = t.arange(8 * 16 * 16) // (16 * 16)
- tokens = predicted_tokens(rolling(0.045), new_scenes)
+ tokens = predicted_tokens(rolling(0.045), new_scenes, hidden=(time_slice != 2) & (time_slice != 3))
  implied_speeds(ball_map(tokens, detector)).mean()
```

**How fast does the predicted ball move, compared with the ball that was predicted from all four slices?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 20% | 20% to 45% | 45% to 70% | 70% to 90% | 90% or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Two steps forward, one step back &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** One token covers two neighbouring frames, and the model sees four time slices.

**This question changes.** The two frames of every slice swap places, so the clip runs 1, 0, 3, 2, 5, 4, 7, 6 and so on. From slice to slice the ball moves to the right exactly as before. Inside each slice it moves to the left.

```diff
+ def swapped(*args):
+     return utils.draw_clip(*args).unflatten(0, (8, 2)).flip(1).flatten(0, 1)
- tokens = predicted_tokens(path, new_scenes)
+ tokens = predicted_tokens(path, new_scenes, draw=swapped)
  implied_speeds(ball_map(tokens, detector)).mean()
```

**How fast does the predicted ball move in slices 4 to 7?**

| a | b | c | d | e |
|---|---|---|---|---|
| below -0.03 | -0.03 to -0.01 | -0.01 to 0.01 | 0.01 to 0.03 | 0.03 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Lost early &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 4 you trained a small predictor on what is *there*. In its training clips the last bit of the ball disappeared after one of the frames 4 to 7.

**This question changes.** The ball rolls at 0.0375 and is last seen in frame **3**. Slices 2 and 3 of the past show an empty bar, so the ball has been out of sight for four frames when the predictor takes over. The predictor isn't trained again: it's the one from Part 4.

```diff
  predictor = train_predictor(past, futures_to_learn["what is there"], seed=seed)
- test_past = film([rolling(0.0375)] * 80, [utils.WIDE_BAR] * 80, new_scenes, frames=8)
+ test_past = film([rolling(0.0375, last_frame=3)] * 80, [utils.WIDE_BAR] * 80, new_scenes, frames=8)
```

**How far is the brightest column of the predicted map from the true ball, on average over slices 5 to 7, the scenes and three training seeds?** (A column is 1/16 of the picture. A predictor that leaves the ball where it was last seen would be off by 5.7 columns.)

| a | b | c | d | e |
|---|---|---|---|---|
| less than 1 column | 1 to 2 | 2 to 3 | 3 to 4.5 | 4.5 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A bigger constant &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** With the `"batch"` target, $(z - \text{mean}) / (\text{std} + 0.001)$, your small V-JEPA ended up beating the lazy predictor: its loss was 0.42 times the lazy one, averaged over three seeds.
At the start of the training, the target encoder's tokens had a spread of about 0.06 between clips.

**This question changes.** The constant in the denominator is 1 instead of 0.001. Everything else stays: the clips, the masks, the seeds and the 2000 steps. The lazy loss is measured on the new target too.

```diff
- train_and_watch("batch", seed)
+ train_and_watch("batch", seed, eps=1.0)
```

**After 2000 steps, what is the model's loss divided by the loss of its lazy predictor, averaged over three seeds?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.6 | 0.6 to 0.8 | 0.8 to 1 | 1 or more |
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
    "Q1": "",  # "vanishes", "stays" or "moves"
    "Q2": "",  # "a" to "e", from here on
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
# ! FILTERS: []
# ! TAGS: []

r'''
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Word

quiz = Quiz({
    "Q1": Word("moves", points=2, choices=("vanishes", "stays", "moves")),
    "Q2": Interval("d", points=2),
    "Q3": Interval("c", points=3),
    "Q4": Interval("a", points=2),
    "Q5": Interval("e", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a digit instead of a ball</summary>

It moves, at **0.049** (0.044 to 0.054 in the five sets of 16 scenes), and its brightest score is 0.33.

**Answer: moves.**

**The mental model.** The predictor carries on what it saw, and nothing about that is special to discs.
The detector was the riskier part. It was fitted on balls only, and it does find the digit less clearly than a ball (0.62). But the line search doesn't care how bright a trace is, as long as it's brighter than what's around it.

If you chose `vanishes`, you expected the detector to be blind to anything but balls. If you chose `stays`, you expected an unknown object to be left where it was last seen.
</details>

<details>
<summary>Reveal - Q2: half the past</summary>

The predicted ball moves at 0.032, which is **79%** of the speed it gets from all four slices.

**Answer: d.**

**The mental model.** To know a speed you need two looks at the ball at different times, and two slices are two looks. Most of the speed is there. The other two slices make it a bit better.
So what happens with *one* slice, frames 6 and 7? The ball moves by 11.5 pixels between those two frames, so the speed is still in the input. But the predicted ball doesn't move at all: its speed is 0.000 in all five sets of scenes. This model, on this ball, reads the speed from the difference *between* slices.
A video model that gets a single time slice is close to an image model.

If you chose a, you mixed up two slices with one. If you chose c, you reasoned "half the past, half the speed", but the speed isn't a sum over slices. If you chose e, you were nearly right.
</details>
<details>
<summary>Reveal - Q3: two steps forward, one step back</summary>

The predicted ball moves at **-0.002**. It stays where it was.

**Answer: c.**

**The mental model.** After Q2 you might think that only the difference between slices counts, and that one is untouched here. If that were all, the ball would roll on as if nothing had happened.
So the motion inside a token does matter: alone it doesn't move the ball, but when it contradicts the motion between the slices, the prediction falls apart.
The ball gets fainter (its brightest score in slices 5 to 7 is 0.33 on average, against 0.62 for the film in the right order), and it doesn't go anywhere.
As a film, this clip is a ball that shakes. Few things in real videos move like that. Which step of the model gives up, we can't say from this run.

If you chose e, you trusted the slices. If you chose a or b, you trusted the motion inside the tokens. Neither wins.
</details>

<details>
<summary>Reveal - Q4: lost early</summary>

The brightest column is **0.49** columns away from the ball (0.52, 0.48 and 0.46 for the three training seeds). For the same ball, last seen in frame 7, it's 0.42.

**Answer: a.**

**The mental model.** What the predictor learned isn't "add a bit to the last place". It's asked for the ball's place at eight different times, for balls that vanish at different moments and roll at different speeds.
The cheapest way to be right about all of them is to work out where the ball is at any time, and that works for a ball that vanished a little earlier too.
The past it needs is there: the ball can still be seen in slices 0 and 1, and Q2 told you that two slices are enough for a speed.

This is a small step beyond the training clips, not a proof that the predictor would follow any ball for any time.

If you chose e, you expected the ball to be left where it was last seen. If you chose b to d, you expected it to fall behind.
</details>
<details>
<summary>Reveal - Q5: a bigger constant</summary>

The ratio is **1.18** (1.16, 1.19 and 1.19 for the three seeds). The model is worse than a constant answer, in every run.

**Answer: e.**

**The mental model.** Think back to the plain and the cliff. The plain is where the spread of the tokens is much larger than the constant, and there shrinking earns nothing. With a constant of 1 and a spread of 0.06, the model *starts* below the cliff.
Down there the denominator is close to 1 whatever the encoder does, so the target is hardly normalised at all, and every bit of shrinking lowers the loss, as with the `"layer"` target.
The spread falls to 0.016 and stays there, and the loss, 0.005, looks wonderful.

A constant that is only there "so that we never divide by zero" is a statement about which differences count. It has to be small next to the differences you want to keep.

If you chose b, you took the constant for a detail. If you chose c or d, you expected some harm but no collapse.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Every question changes one call. `utils.random_scenes(4, seed=5)` gives you four new scenes, which is enough to see the first three results in a few seconds. Draw the maps with `utils.draw_trace`, not only the speeds. In Q3, for example: is the ball gone, or is it blurred?

Or go one step further. In Q4 the ball was lost in frame 3. How early can you lose it before your predictor goes wrong? In Q5, what does a constant of 0.1 do? Draw the spread over the training steps, and let it finish all 2000 before you judge.

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which recomputes all the key runs and draws the figure below. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right


def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


def swapped(*args) -> Tensor:
    """`draw_clip`, with the two frames of every time slice in the wrong order."""
    return utils.draw_clip(*args).unflatten(0, (8, 2)).flip(1).flatten(0, 1)


new_scenes = [scene for seed in range(200, 205) for scene in utils.random_scenes(16, seed=seed)]
digits = utils.load_mnist_digits(len(new_scenes), seed=3)
time_slice = t.arange(8 * 16 * 16) // (16 * 16)
quiz_maps = {
    "the lesson's ball": ball_map(predicted_tokens(rolling(0.045), new_scenes), detector),
    "a digit": ball_map(predicted_tokens(rolling(0.045), new_scenes, draw=utils.draw_digits(digits)), detector),
    "two slices": ball_map(predicted_tokens(rolling(0.045), new_scenes, hidden=(time_slice != 2) & (time_slice != 3)), detector),
    "one slice": ball_map(predicted_tokens(rolling(0.045), new_scenes, hidden=time_slice != 3), detector),
    "frames swapped": ball_map(predicted_tokens(rolling(0.045), new_scenes, draw=swapped), detector),
}
speed_per_set = {name: implied_speeds(maps).reshape(5, 16).mean(1).tolist() for name, maps in quiz_maps.items()}
peak_score = {name: maps.mean(0)[1:].amax(1).mean().item() for name, maps in quiz_maps.items()}
print("speed of the predicted ball (true speed +0.045), and its brightest score in slices 5 to 7")
for name, speeds in speed_per_set.items():
    print(f"  {name:18s} {np.mean(speeds):+.3f}   for each set of 16 scenes: {', '.join(f'{x:+.3f}' for x in speeds)}   score {peak_score[name]:.2f}")
percent = {name: [100 * x / y for x, y in zip(speed_per_set[name], speed_per_set["the lesson's ball"])] for name in ["two slices", "one slice"]}
print(f"speed from two slices, in percent of the speed from four: {np.mean(percent['two slices']):.0f}%   ({', '.join(f'{x:.0f}%' for x in percent['two slices'])})")

columns_off = {"last seen in frame 7": [], "last seen in frame 3": []}
lost_past = {name: film([rolling(0.0375, last_frame=int(name[-1]))] * 80, [utils.WIDE_BAR] * 80, new_scenes, frames=8) for name in columns_off}
for seed in range(3):
    predictor = train_predictor(past.to(device), futures_to_learn["what is there"].to(device), seed=seed)
    for name, errors in columns_off.items():
        with t.no_grad():
            predicted = predictor(lost_past[name].to(device).flatten(1, 3).float(), *t.arange(256, device=device).chunk(2))
        maps = ball_map(predicted.reshape(80, 4, 2, 16, -1).cpu(), detector)
        true_columns = utils.token_columns(rolling(0.0375, last_frame=int(name[-1])))[4:]
        errors.append((maps.argmax(-1) - true_columns)[:, 1:].abs().mean().item())
print("small predictor trained on what is there: distance of the brightest column from the ball, for three training seeds")
for name, errors in columns_off.items():
    print(f"  {name}: {np.mean(errors):.2f} columns   ({', '.join(f'{x:.2f}' for x in errors)})")
big_constant = [train_and_watch("batch", seed, eps=1.0) for seed in range(3)]
final_ratio = {name: [curve[-1][1] / curve[-1][2] for curve in runs] for name, runs in {**curves, "batch, constant 1": big_constant}.items()}
print("small V-JEPA after 2000 steps, for three seeds: loss / lazy loss")
for name, ratios in final_ratio.items():
    print(f"  {name:18s} {np.mean(ratios):.2f}   ({', '.join(f'{x:.2f}' for x in ratios)})")
print(
    f"  with the constant 1: loss {np.mean([curve[-1][1] for curve in big_constant]):.4f}, spread {np.mean([curve[0][3] for curve in big_constant]):.3f} "
    f"at the start and {np.mean([curve[-1][3] for curve in big_constant]):.3f} at the end"
)
# The written key must match what these runs produced.
EDGES = {
    "Q1": [0.01],  # one word: "moves" from 0.01 on, if the score is at least 0.15
    "Q2": [20, 45, 70, 90],
    "Q3": [-0.03, -0.01, 0.01, 0.03],
    "Q4": [1, 2, 3, 4.5],
    "Q5": [0.3, 0.6, 0.8, 1.0],
}
quiz_values = {"Q2": percent["two slices"], "Q3": speed_per_set["frames swapped"], "Q4": columns_off["last seen in frame 3"], "Q5": final_ratio["batch, constant 1"]}
utils.plot_quiz_runs(
    {
        "Q1: a digit": {"ball": speed_per_set["the lesson's ball"], "*digit": speed_per_set["a digit"]},
        "Q2: half the past": {"4 slices": [100.0], "*2 slices": percent["two slices"], "1 slice": percent["one slice"]},
        "Q3: frames swapped": {"in order": speed_per_set["the lesson's ball"], "*swapped": speed_per_set["frames swapped"]},
        "Q4: lost early": {"in frame 7": columns_off["last seen in frame 7"], "*in frame 3": columns_off["last seen in frame 3"]},
        "Q5: a bigger constant": {"layer": final_ratio["layer"], "batch,\n0.001": final_ratio["batch"], "*batch,\n1": final_ratio["batch, constant 1"]},
    },
    EDGES,
    ylabels=["predicted speed", "speed, % of four slices", "predicted speed", "columns off", "loss / lazy loss"],
)
plt.show()
for name, values in quiz_values.items():
    letter = interval_of(np.mean(values), EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, the runs say {letter} ({np.mean(values):.4g})"
word = "vanishes" if peak_score["a digit"] < 0.15 else "moves" if np.mean(speed_per_set["a digit"]) >= 0.01 else "stays"
assert quiz.questions["Q1"].key == word, f"Q1: the key says {quiz.questions['Q1'].key}, the runs say {word}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the runs]]

r'''
<img src="media/quiz_runs.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

One panel per question. Gray bars are runs like those in the lesson, and orange bars are the new ones. The dots are the five sets of 16 scenes (Q1 to Q3) or the training seeds (Q4 and Q5). The dashed lines are the edges of the intervals you could choose from.

</details>

<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">speed of the predicted ball (true speed +0.045), and its brightest score in slices 5 to 7
  the lesson's ball  +0.040   for each set of 16 scenes: +0.039, +0.038, +0.041, +0.042, +0.041   score 0.62
  a digit            +0.049   for each set of 16 scenes: +0.044, +0.050, +0.051, +0.054, +0.048   score 0.33
  two slices         +0.032   for each set of 16 scenes: +0.031, +0.031, +0.032, +0.035, +0.030   score 0.42
  one slice          +0.000   for each set of 16 scenes: +0.000, +0.000, +0.000, +0.000, +0.000   score 0.58
  frames swapped     -0.002   for each set of 16 scenes: -0.004, +0.001, -0.002, -0.005, -0.002   score 0.33
speed from two slices, in percent of the speed from four: 79%   (79%, 81%, 79%, 82%, 74%)
small predictor trained on what is there: distance of the brightest column from the ball, for three training seeds
  last seen in frame 7: 0.42 columns   (0.42, 0.44, 0.38)
  last seen in frame 3: 0.49 columns   (0.52, 0.48, 0.46)
small V-JEPA after 2000 steps, for three seeds: loss / lazy loss
  layer              1.70   (1.86, 1.73, 1.52)
  batch              0.42   (0.40, 0.41, 0.46)
  batch, constant 1  1.18   (1.16, 1.19, 1.19)
  with the constant 1: loss 0.0048, spread 0.056 at the start and 0.016 at the end
The key matches the runs: {'Q1': 'moves', 'Q2': 'd', 'Q3': 'c', 'Q4': 'a', 'Q5': 'e'}</pre>

</details>

## What this quiz tested

- **The predictor carries on what it sees, whatever it looks like** (Q1), as long as it can compare two time slices (Q2).
- **A clue that does nothing alone can still spoil the others** (Q3): the motion inside a slice doesn't move the ball, but it has to agree with the motion between slices.
- **A predictor that had to be right about many moments has learned something that reaches beyond them** (Q4), at least a little.
- **A small constant decides which differences a loss can see** (Q5).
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

- **One ball in front of a flat background.** We chose the world so that we'd know the truth in every frame. In real videos there are many objects, shadows, and a camera that moves.
  V-JEPA 2 learned from real videos, and it may treat a person who walks behind a car differently from a disc that slips behind a gray bar.
- **Eight frames of hiding.** The ball is out of sight for half a second at most, at the 16 frames a second you might play these clips at. Nothing here says what the model remembers over longer times, or from a clip of 64 frames.
- **We looked for a ball at a place.** Our detectors ask every token whether the ball is *there*. The model could store "the ball is at 0.6" in a form that isn't tied to a place, or write it down in a way that a difference of means doesn't find. All we can say is that the obvious place is empty.
- **Our small predictor isn't V-JEPA 2's.** Part 4 shows what the frozen tokens of the past allow a predictor to learn, on one kind of clip. It doesn't show why the released predictor turned out the way it did: that one was trained on other videos, with other masks, together with its encoder.
- **We didn't take the model apart.** We changed the clips and the training targets, never the network. Which attention heads carry the ball into the future is an open question.

## Further research

- **Does it come out again?** Let the ball pass behind a narrow bar and cut the future while it's hidden. Does the predictor bring it back on the other side? Run the control first: a ball that passes *in front of* the narrow bar.
  In our own attempts that one got lost near the far edge of the bar too, and then a missing hidden ball tells you nothing.
- **Real occlusions.** Film a ball rolling behind a book, once slowly and once fast, and cut the clips so that their endings match. How closely can you match two real clips? What do you do about the frames that aren't identical?
- **Surprise.** Garrido et al. (2025) show V-JEPA pairs of videos, one of them physically impossible, and measure how far its prediction is from what happens next. A model without a trace of the hidden ball can still pass such a test. How?
- **Find the speedometer.** The predictor needs the speed of the ball. Patch the encoder's tokens of the slow clip into the fast clip, one time slice at a time, and see when the predicted ball changes its speed. ([1.4.1] introduces activation patching.)

## Reading

- Bardes et al., [*Revisiting Feature Prediction for Learning Visual Representations from Video*](https://arxiv.org/abs/2404.08471) (2024): V-JEPA. Section 3 has the masks and the loss you built in Part 5, and the qualitative figures show the predictor's output decoded into pixels.
- Assran et al., [*V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*](https://arxiv.org/abs/2506.09985) (2025): the model you've been asking.
  Its second half adds a robot's actions to the predictor, which is where [14.3](../part3_action_conditioned_planning/14.3_Action-Conditioned_World_Models_and_Latent_Planning_exercises.ipynb) picks up.
- Garrido et al., [*Intuitive physics understanding emerges from self-supervised pretraining on natural videos*](https://arxiv.org/abs/2502.11831) (2025): object permanence and other physical expectations in V-JEPA, measured by surprise.
- Tong et al., [*VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training*](https://arxiv.org/abs/2203.12602) (2022): the same kind of mask, with pixels as the target.
- Zhao et al., [*VideoPrism: A Foundational Visual Encoder for Video Understanding*](https://arxiv.org/abs/2402.13217) (2024): a third way to train a video encoder, on videos with text and then on masked videos. If you'd like to put it to the test of Part 2, you'll need its JAX release.
'''
