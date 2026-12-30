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
- change what a predictor learns from, see what that does to the ball, and hunt for the shortcuts it could have taken;
- put the rest of V-JEPA together, train it, and ask your own model about the ball;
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
> - Give the rival explanation its best chance with a new detector, and check what that detector really found

### 3️⃣ Ask the predictor

V-JEPA 2 has a second half that fills in what's missing. You'll run it on a clip whose future you've cut out, and look for the ball there.

> ##### Learning Objectives
>
> - Run a released predictor on any set of hidden tokens
> - Measure the speed at which a trace moves, and compare it with the speed of the ball
> - Notice when your own experiment can't tell two explanations apart, and choose films that change only one thing
> - Find an experiment that separates two explanations before you run it

### 4️⃣ Change what it learns from

Some questions about a model can't be settled by showing it other clips. You'll train small predictors of your own on V-JEPA 2's tokens, change one thing between them, and then look for the shortcuts they could have taken.

> ##### Learning Objectives
>
> - Implement a latent predictor, and train it on top of a frozen encoder
> - Design training runs that differ in one thing only, and tell a control that can fail from one that can't
> - Find the shortcut that a test leaves open, and close it
> - Say what such a pair shows about the released model, and what it doesn't

### 5️⃣ Train a small V-JEPA of your own

You'll put together what's left: an encoder that sees only a part of each clip, and a target that learns together with the model. Then you'll ask your own model where the ball is.

> ##### Learning Objectives
>
> - Train a video encoder that sees only a part of each clip against a slowly moving copy of itself
> - Work out on paper when the training loss can be cheated, and check it
> - Find out what a falling loss can mean when a model writes its own answers

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict what a model does with a ball in a situation you haven't tried
> - Say which result of this lesson your prediction rests on

### ☆ Bonus

The same test on a model that was trained on pixels, the limits of what we did, open questions, and what to read next.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The exercise tests run on a CPU in seconds. The lesson's own runs need a CUDA GPU with at least 4 GB of memory.
On our laptop GPU the whole notebook takes about 7 minutes: 1 for Parts 1 to 3, 2 for the clips and the twelve predictors of Part 4, 2 to 3 for the six small models of Part 5, and 2 for the runs behind the quiz, which you can skip. (An earlier version took up to 25 minutes when other programs used the GPU, too.)
The first run downloads V-JEPA 2 ViT-L (about 1.3 GB) and MNIST digits for the quiz (about 12 MB). Another 0.4 GB (VideoMAE-base) come only if you do the bonus. Treat the difficulty ratings and time estimates as relative.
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
from functools import partial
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
There's a whole range of places that work. Take the one furthest to the left. Then the last look at the ball is as good as it can be.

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

Barely. Look for the largest number in each row. From slice 0 to slice 7 it's in column 0, 1, 4, 5 or 7, 6 or 7, 10 or 11, 10 or 12, and 12, and the ball is at 0.6, 2.2, 3.8, 5.4, 7.0, 8.6, 10.2 and 11.8.
So there is a diagonal, but a faint one: it stands out by about a tenth from a background that has moved **everywhere**. Every number is around 1.2, in columns and time slices that the ball never comes near, too.
A value of 1 means that a token has moved as far as it is long. One small ball has changed every token of the clip, and changed it a lot.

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
    """The mean over scenes and its 95% bootstrap interval. Scenes without a value (NaN) are left out."""
    per_scene = per_scene[~per_scene.isnan()]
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
## Bright in the wrong places

Two numbers, and both compare just two columns: the ball's own and the other ball's. What about the rest of the row?

##### Question - a map is bright **everywhere**, except in the column where the *other* clip's ball is. What contrast does it get, and what moving part?

<details><summary>Answer</summary>

The same as a map that follows its ball perfectly. Its own column is bright and the other one is dark, so the contrast is 1. And the dark column moves along with the other ball, so shuffling hurts it just as much.

This map says "anywhere but there". It has no idea where its own ball is. (It's a trick of our making. But a detector that dislikes one thing about the other clip could do something like it.)

</details>

So we need a third number, one that looks at the whole row. The simplest is to ask for the brightest column, and to measure how far it is from the ball. `column_error` does that. It leaves out slices in which the ball has left the picture, and maps that are completely flat, because a flat map has no brightest column.

From here on every result gets all three numbers. `tracking` computes and prints them. Let's see what they make of four made-up pairs of maps before we trust them with real ones.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def column_error(maps: Tensor, cols: Tensor, slices: tuple[int, ...] = HIDDEN_SLICES) -> Tensor:
    """How many columns the brightest spot of each map is away from the ball, averaged over `slices`: [scenes]. `cols` is [time] or [scenes, time]."""
    maps, cols = maps[:, list(slices)], cols.expand(len(maps), -1)[:, list(slices)]
    counts = (cols <= maps.shape[-1] - 1) & (maps.amax(-1) > maps.amin(-1))
    return (maps.argmax(-1) - cols).abs().where(counts, t.nan).nanmean(1)


def tracking(name: str, slow_maps: Tensor, fast_maps: Tensor, slow_col: Tensor, fast_col: Tensor, slices: tuple[int, ...] = HIDDEN_SLICES) -> dict[str, tuple[float, float, float]]:
    """The contrast, its moving part and the distance of the brightest column from the ball, each as (mean, low, high) over the scenes."""
    contrast = path_contrast(slow_maps, fast_maps, slow_col, fast_col, slices)
    moving = contrast - shuffled_contrast(slow_maps, fast_maps, slow_col, fast_col, slices)
    off = t.stack([column_error(slow_maps, slow_col, slices), column_error(fast_maps, fast_col, slices)]).nanmean(0)
    result = {"contrast": mean_and_interval(contrast), "moving part": mean_and_interval(moving), "columns off": mean_and_interval(off)}
    print(f"{name:36s}" + " | ".join("{} {:+.3f} ({:+.3f}, {:+.3f})".format(label, *result[label]) for label in ["contrast", "moving part"]) + f" | off by {result['columns off'][0]:.1f}")
    return result


if MAIN:
    g = t.Generator().manual_seed(0)
    follows = [F.one_hot(cols.round().long(), 16).float().expand(16, -1, -1) for cols in [slow_col, fast_col]]  # 1 in the ball's column, 0 elsewhere
    made_up = {
        "follows its ball": follows,
        "never moves": [maps.expand(16, -1, -1) for maps in still_maps(slow_col, fast_col, HIDDEN_SLICES)],
        "anywhere but the other ball": [1 - follows[1], 1 - follows[0]],
        "random numbers": [t.rand(16, 8, 16, generator=g) for _ in range(2)],
    }
    for name, maps in made_up.items():
        slightly_uneven = [m + 0.001 * t.rand(m.shape, generator=g) for m in maps]  # so that equally bright columns take turns at being the brightest
        tracking(name, *slightly_uneven, slow_col, fast_col)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">follows its ball                    contrast +1.000 (+1.000, +1.000) | moving part +0.556 (+0.556, +0.556) | off by 0.3
never moves                         contrast +1.000 (+1.000, +1.000) | moving part -0.000 (-0.000, +0.000) | off by 1.0
anywhere but the other ball         contrast +1.000 (+1.000, +1.000) | moving part +0.556 (+0.556, +0.556) | off by 4.8
random numbers                      contrast +0.007 (-0.091, +0.107) | moving part -0.014 (-0.099, +0.062) | off by 4.1</pre>

</details>

<details><summary>Help - how should I read this table?</summary>

The first row is as good as it gets. Even a perfect map is a fraction of a column off, because the ball is usually between two columns. And its moving part isn't 1: in slices 5 to 7 the slow ball moves by about one column in all, so its map looks nearly the same in any order.
The last row is what knowing nothing looks like. The two rows in between are the cheaters. Each of them gets at least one perfect number, and none gets all three.

</details>

Now the real maps.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">ball in front of the bar            contrast +0.939 (+0.901, +0.978) | moving part +0.350 (+0.327, +0.372) | off by 0.4
ball behind the bar                 contrast -0.008 (-0.024, +0.007) | moving part -0.007 (-0.022, +0.006) | off by 4.9</pre>

</details>

##### Question - what do you make of the visible ball's three numbers, and of the hidden ball's?

<details><summary>Answer</summary>

The visible ball does well on all three: a contrast of 0.939, a moving part of 0.350, and a brightest column that is only 0.4 columns away from the ball.
Its moving part (0.350) is lower than that of a perfect one-column trace (0.556), because a real trace is two or three columns wide and still overlaps with itself when the slices change places. That makes the visible ball the yardstick for everything that follows.

For the hidden ball, the first two numbers are next to 0, and the brightest column is about as far from the ball as in a map of random numbers. This detector finds no trace of it.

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
So we take the slow and the fast clips of the held-out scenes, and let the ball show through the bar more and more: from 0, the hidden ball, to 1, a ball in front of the bar. The detector stays the one you have. It was fitted on fully visible balls in other scenes.

**Make a prediction first:** we try 0, 0.05, 0.1, 0.2, 0.4 and 1. What is the smallest of these values at which the moving part will be clear of zero?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">show_through 0.00                   contrast -0.008 (-0.024, +0.007) | moving part -0.007 (-0.022, +0.006) | off by 4.9
show_through 0.05                   contrast +0.857 (+0.824, +0.890) | moving part +0.337 (+0.316, +0.356) | off by 0.4
show_through 0.10                   contrast +0.855 (+0.824, +0.884) | moving part +0.328 (+0.311, +0.344) | off by 0.4
show_through 0.20                   contrast +0.887 (+0.859, +0.914) | moving part +0.340 (+0.321, +0.357) | off by 0.4
show_through 0.40                   contrast +0.913 (+0.883, +0.943) | moving part +0.349 (+0.333, +0.366) | off by 0.4
show_through 1.00                   contrast +0.939 (+0.901, +0.978) | moving part +0.350 (+0.327, +0.372) | off by 0.4</pre>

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
We fit this `hidden_detector` on the first 16 scenes.

##### Question - what contrast will it get on the 16 scenes it was fitted on? You don't need to run anything.

<details><summary>Answer</summary>

Exactly 1. `fit_ball_detector` calibrates its direction so that the tokens it was fitted on score 1 on average where the ball is and 0 where it isn't, and on those scenes the contrast is the difference between these two averages.
It would be 1 for tokens full of random numbers, too. So the scenes a detector was fitted on can't tell you whether it found anything. Only the held-out ones can.

</details>

**Make a prediction first:** what will it be on the held-out scenes? (A detector's scale is arbitrary, so compare the result with 0 and with its own interval, not with the contrasts you had before.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

hidden_detector = fit_ball_detector(behind["slow"][fit][:, 4:], behind["fast"][fit][:, 4:], slow_col[4:], fast_col[4:])
refit = tracking("hidden ball, refitted detector", *(ball_map(behind[speed][held_out], hidden_detector) for speed in ["slow", "fast"]), slow_col, fast_col)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">hidden ball, refitted detector      contrast +0.544 (+0.274, +0.780) | moving part +0.221 (+0.034, +0.392) | off by 3.4</pre>

</details>

(Your numbers may differ from ours by about 0.1 here. This detector is fitted on faint differences, so small changes in the tokens move it.)

##### Question - have we found the hidden ball after all?

Stop here for a moment. The scenes are held out and the interval is clear of zero. Would you announce it? What else could give this result?

<details><summary>Answer</summary>

Not yet. The detector was allowed to use *anything* that differs between the slow and the fast clips at these places. And we know something that differs: in Part 1 a change in one place left its mark on every token of the clip.

Suppose every token of the hidden slices carries a faint note about the past ("this was a fast one"), and the note is written a little differently in column 7 than in column 10. A difference of means over these columns will find it, and it will find it again in new scenes.
No token has to know where the ball is. That's the cheater from the beginning of this part, and this time nobody built it on purpose.

Our other numbers don't settle it. The moving part is 41% of the contrast here (0.221 of 0.544), and for the visible ball it was 37%, so on this count it looks like a ball. The shuffle only catches notes that are the same in every slice, and a note may well change from slice to slice.
The third number is the better warning: the brightest column is 3.4 columns away from the ball, not much closer than in a map of random numbers (4.1). Whatever this detector sees, it isn't brightest at the ball. But a weak trace in a noisy map could look like that, too.
Held-out scenes can't separate the two explanations either, because in every scene the ball further to the right is also the ball that was faster. What could?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

LAST_PLACE = utils.WIDE_BAR[0] + utils.RADIUS - SLOW  # where both of your balls are in frame 7


def rolling(speed: float, last_frame: int = LAST_FRAME) -> Tensor:
    """The path of a ball that rolls at `speed` and slips behind the bar after `last_frame`, at the same place as our two balls."""
    return LAST_PLACE + speed * (t.arange(16) - last_frame)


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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">in front, old detector              contrast +0.876 (+0.828, +0.923) | moving part +0.518 (+0.482, +0.554) | off by 0.4
in front, refitted detector         contrast +0.956 (+0.907, +1.004) | moving part +0.592 (+0.556, +0.627) | off by 0.4
behind, old detector                contrast -0.019 (-0.038, +0.001) | moving part -0.016 (-0.035, +0.002) | off by 5.3
behind, refitted detector           contrast +0.070 (-0.166, +0.300) | moving part +0.021 (-0.179, +0.222) | off by 3.9</pre>

</details>

##### Question - what had the new detector found?

<details><summary>Answer</summary>

Nothing we can rely on as a ball detector. When the balls are visible, both detectors pass: they find the late and the early ball, each in its own place.
When the balls are hidden, the new detector loses most of its signal: its contrast is 0.070, where it had 0.544 for the slow and the fast clips.
The interval is wide, though, from -0.166 to +0.300, and its upper end is more than half of what we had. So we can't say that the detector found *nothing* about the ball. We can say that the signal we were about to announce doesn't hold up when the two clips are equally fast.

That fits what we suspected: a good part of it told two kinds of *clip* apart, by the notes they leave in particular columns. That's real information, and it's in the tokens, but it isn't "the ball is here".

Remember this one when you train probes. Held-out *scenes* protect you from noise. They don't protect you from a shortcut that is the same in every scene: in our pair of clips, a ball that was further to the right had always been faster too.
To rule that out, you need clips in which the two come apart.

And keep the claim as small as the evidence. We've read the tokens of the last layer, at the place of the ball, along one direction at a time, in 16 scenes. Along the direction of a *visible* ball there's no trace. Along a direction fitted to hidden balls there's one that we can't tell from a shortcut.
A nonlinear probe, or one trained on thousands of clips, might find more.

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
But tokens that look at an empty bar still know *which past they had*, and that's enough to give a detector a contrast.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In fairness to the model: a bar is something you can *see*. The encoder describes what's in a video, and at this place there's a gray bar in the video. Nobody asked it to report a ball behind it.

So is that the answer to our question? Perhaps we've asked the half of the model that only *describes*.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- A score for tracking has to be attacked before it's trusted. Maps that never move, but differ between the clips, got a perfect contrast.
- A good control keeps what a cheater could use and destroys what you want to show. Here it keeps the brightness of every column in every clip, and destroys the order in time.
- Know what perfect, random and nonsense look like in your numbers. A map that was bright in all the wrong places beat two of our three.
- An interval around zero means little without a check that the method would have seen something. Our method finds a ball at 5% opacity.
- A detector that works on held-out scenes can still have learned the wrong thing. Look for clips in which your claim and the shortcut come apart.
- With a detector for visible balls, we find no trace of the hidden ball in the final tokens of V-JEPA 2's encoder.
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

The encoder turns what it's *shown* into tokens. We showed it an empty bar, and as far as we can tell it reported an empty bar. That may be all there is to it. Or we asked the wrong half of the model.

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

This is new to the model. In its training, the hidden regions were *tubes*: the same part of the picture, hidden in every frame of a clip of 64 frames, so that some of every moment stayed visible. It was never asked for a whole future.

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
On the right is the new experiment: **there's no bar in these clips**, the predictor got the tokens of frames 0 to 7 only, and everything below the dashed line was filled in by it.
(The part above the line is there to show you where the ball was. For that we ran the encoder on all sixteen frames, as in the other two maps. The predictor never got these tokens.)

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">predictor, no bar                   contrast +0.603 (+0.563, +0.638) | moving part +0.111 (+0.100, +0.123) | off by 0.6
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

`scan_speeds` below does it for one starting column. A line that passes column `start_col` with speed $v$ is over column `start_col + v * steps[k]` in the $k$-th slice, usually between two columns, so it reads the score there by linear interpolation. Then it averages over the slices.
`line_scores` slides the line sideways, and `implied_speeds` picks the speed whose best line scores highest.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def scan_speeds(maps: Tensor, start_col: float, speeds: Tensor, steps: Tensor) -> Tensor:
    """Average score of each map [scenes, time, columns] along the line of every candidate speed: [scenes, speeds]."""
    last = maps.shape[-1] - 1
    cols = (start_col + speeds[:, None] * steps).clamp(0, last)  # [speeds, time]; a line that leaves the picture stays at its edge
    low = cols.floor().long().clamp(max=last - 1)
    share = cols - low
    time = t.arange(maps.shape[1])
    return ((1 - share) * maps[:, time, low] + share * maps[:, time, low + 1]).mean(-1)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Two speeds aren't much of a test, so now we use seven, from -0.045 to +0.045 picture widths per frame. A negative speed is a ball that rolls to the left, and 0 is a ball that lies still. All seven balls are at the same place in the last frame the model sees.

**Make a prediction first:** we'll plot the speed of the predicted ball against the speed of the true ball. If the predictor and our search were both perfect, the points would lie on the diagonal. What would the plot look like if it always left the ball where it was? And where do you think it will really be?

You know from Part 2 that a still map can look like tracking. So we don't tell the search where the ball was last seen: it may try every starting column. On a still map a vertical line through the brightest spot gets the highest possible score. Can a tilted line tie it?
The search has errors of its own, because the columns are coarse. So we also try it on a trace that we draw exactly along the ball's path, and on the *encoder's* map of the same ball when it sees the whole film. That's what the predictor was trained to imitate, so we don't expect it to do better.
The last line of the printout repeats the search on maps that can't move, each clip's predicted map averaged over its four time slices.
(A map without any trace would get a speed too, whichever line comes first. So `implied_speeds` gives no answer when even the best line scores below 0.15. For the still maps we use `argmax` directly, without that cutoff.)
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
    """The speed of the line that collects the highest score in each map [scenes, 4, 16]: [scenes]. NaN if no line scores 0.15 (a visible ball scores 1): no trace, no speed."""
    best, which = line_scores(maps).max(1)
    return CANDIDATES[which].where(best >= 0.15, t.nan)


true_speeds = [-0.045, -0.03, -0.015, 0.0, 0.015, 0.03, 0.045]
speed_maps = {speed: ball_map(predicted_tokens(rolling(speed), scenes[held_out]), detector) for speed in true_speeds}
speeds_found = {speed: implied_speeds(maps) for speed, maps in speed_maps.items()}
speed_results = {speed: mean_and_interval(found) for speed, found in speeds_found.items()}
drawn = {speed: t.exp(-((t.arange(16) - utils.token_columns(rolling(speed))[4:, None]) ** 2) / 2)[None] for speed in true_speeds}
watched = {speed: ball_map(ball_tokens(rolling(speed), scenes[held_out], bar=None), detector)[:, 4:] for speed in true_speeds}
watched_speeds = {speed: implied_speeds(maps).nanmean().item() for speed, maps in watched.items()}
for speed, (mean, low, high) in speed_results.items():
    miss = (speeds_found[speed] - speed).abs().nanmean().item()
    print(f"true speed {speed:+.3f}: predicted ball moves at {mean:+.3f}, 95% interval ({low:+.3f}, {high:+.3f}); a single scene is off by {miss:.3f} on average")
    print(f"{'':20s} the same search on an exact trace: {implied_speeds(drawn[speed]).item():+.3f}, on the encoder's map of the whole film: {watched_speeds[speed]:+.3f}")
still_speeds = t.stack([CANDIDATES[line_scores(maps.mean(1, keepdim=True).expand(-1, 4, -1)).argmax(1)] for maps in speed_maps.values()])
print(f"the same maps without their order in time: speeds from {still_speeds.min().item():.3f} to {still_speeds.max().item():.3f}")
utils.plot_speed_scan({speed: line_scores(maps).mean(0) for speed, maps in speed_maps.items()}, CANDIDATES, speed_results, watched_speeds)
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">true speed -0.045: predicted ball moves at -0.044, 95% interval (-0.050, -0.037); a single scene is off by 0.012 on average
                     the same search on an exact trace: -0.052, on the encoder's map of the whole film: -0.055
true speed -0.030: predicted ball moves at -0.028, 95% interval (-0.030, -0.026); a single scene is off by 0.002 on average
                     the same search on an exact trace: -0.032, on the encoder's map of the whole film: -0.032
true speed -0.015: predicted ball moves at -0.013, 95% interval (-0.015, -0.012); a single scene is off by 0.004 on average
                     the same search on an exact trace: -0.010, on the encoder's map of the whole film: -0.015
true speed +0.000: predicted ball moves at -0.004, 95% interval (-0.006, -0.001); a single scene is off by 0.004 on average
                     the same search on an exact trace: +0.000, on the encoder's map of the whole film: +0.003
true speed +0.015: predicted ball moves at +0.021, 95% interval (+0.020, +0.022); a single scene is off by 0.006 on average
                     the same search on an exact trace: +0.020, on the encoder's map of the whole film: +0.019
true speed +0.030: predicted ball moves at +0.030, 95% interval (+0.028, +0.033); a single scene is off by 0.004 on average
                     the same search on an exact trace: +0.022, on the encoder's map of the whole film: +0.033
true speed +0.045: predicted ball moves at +0.040, 95% interval (+0.035, +0.045); a single scene is off by 0.011 on average
                     the same search on an exact trace: +0.042, on the encoder's map of the whole film: +0.048
the same maps without their order in time: speeds from 0.000 to 0.000</pre>

</details>

##### Question - how good is it, and where does it fail?

<details><summary>Answer</summary>

The points follow the diagonal, for balls that go right, balls that go left, and one that doesn't move at all.

Not every error is the model's. For the slowest ball to the right we find 0.021 instead of 0.015, but on an exact trace of this ball our search says 0.020. And an exact trace at 0.030 gets only 0.022. The gray crosses are fairer: they show what the search finds when the encoder watches the ball all the time.
At 0.045 the predicted ball does fall short of that (0.040 against 0.048). So don't read much into a difference of a few thousandths. Compare films with each other instead, as we'll do from here on.

The two fastest balls are the least certain: on the left, their curves have broad, flat tops, so many speeds fit almost equally well.

The last line of the printout gives 0.000 for every time-averaged map **in this run**. In a map that doesn't move, no tilted line can beat the best vertical one. But it can tie it. (The next dropdown has an example.)

</details>

<details><summary>How can a still map tie? A check by hand</summary>

Put a 1 in column 7 and zeros everywhere else in all four slices. Only speed 0 scores 1. Now put ones in columns 6 to 9 instead. A line through column 7.5 midway between the first and last slices has 1.5 columns to spare either way.
The slices are at offsets of $-3,-1,1,3$ frames. At 0.030 picture widths per frame each end is $3 \times 16 \times 0.030 = 1.44$ columns from the middle. At 0.032 it's 1.536, so the two ends can't both fit on the plateau however you slide the line.

All 31 speeds from -0.030 to +0.030 in steps of 0.002 score 1. Both `argmax` and `max(1)` pick the first, -0.030, and the score clears the 0.15 cutoff. The apparent motion to the left comes from the order in which we tried the speeds.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Where does it read the speed?

To know a speed you need two looks at a thing, at different times. The model has two ways to get them. It can compare time slices. Or it can look inside a single token: every token covers *two* frames, and between these two our fastest ball moves by 11.5 pixels.

We can take the first way away. Hide everything but one time slice, and let the predictor fill in slices 4 to 7 from that.

**Make a prediction first:** the ball rolls at 0.045, to the right or to the left. How fast will the predicted ball be if the model sees slice 3 only (frames 6 and 7)? And if it sees slice 0 only (frames 0 and 1)?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

time_slice = t.arange(8 * 16 * 16) // (16 * 16)  # the time slice of every token
for label, shown in [("slices 0 to 3", [0, 1, 2, 3]), ("slice 3 only", [3]), ("slice 0 only", [0])]:
    for speed in [-0.045, 0.045]:
        maps = ball_map(predicted_tokens(rolling(speed), scenes[held_out], hidden=~t.isin(time_slice, t.tensor(shown))), detector)
        found = implied_speeds(maps)
        print(
            f"true speed {speed:+.3f}, the model sees {label:13s}: speed {found.nanmean().item():+.3f}, from {(~found.isnan()).sum().item():2d} of 16 maps with a trace; "
            f"brightest score in slice 4 {maps[:, 0].amax(1).mean().item():.2f}"
        )


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">true speed -0.045, the model sees slices 0 to 3: speed -0.044, from 16 of 16 maps with a trace; brightest score in slice 4 0.97
true speed +0.045, the model sees slices 0 to 3: speed +0.040, from 16 of 16 maps with a trace; brightest score in slice 4 0.94
true speed -0.045, the model sees slice 3 only : speed +0.001, from 16 of 16 maps with a trace; brightest score in slice 4 0.84
true speed +0.045, the model sees slice 3 only : speed +0.000, from 16 of 16 maps with a trace; brightest score in slice 4 0.86
true speed -0.045, the model sees slice 0 only : speed +0.001, from 16 of 16 maps with a trace; brightest score in slice 4 0.45
true speed +0.045, the model sees slice 0 only : speed -0.001, from 16 of 16 maps with a trace; brightest score in slice 4 0.40</pre>

</details>

##### Question - so where does the speed come from?

<details><summary>Answer</summary>

Not from a single slice. The predicted ball then stands still, whichever slice it is and whichever way the ball rolls: all four speeds are within 0.001 of zero.

It isn't that the model has lost the ball. There's a trace in every one of the 64 maps, and with slice 3 it's nearly as bright as before (0.84 and 0.86). So from one slice the model knows that there's a ball, but not that it rolls.
Yet the ball moves by 11.5 pixels between the two frames of a token, and you'd see at once which way it goes.

It's tempting to say: "so the model only compares slices, and what happens inside them doesn't matter". But all we've shown is that one slice isn't *enough*. When there are four slices, the motion inside them could still count.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A film that disagrees with itself

In every real film, the two frames inside a slice and the step to the next slice show the same motion. So a normal film can't tell us which of the two the model uses. But we draw our own films. We can let the ball move at one speed from slice to slice, and at another speed inside every slice.

Take `between = 0.045` and `inside = -0.045`. From each slice to the next the ball gets 0.09 further to the right, like our fast ball. But between the two frames of every slice it takes a step back to the left.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `two_speed_path`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return the ball's place in each of the 16 frames. Both speeds are in picture widths per frame.

- `inside`: from the first to the second frame of every slice, the ball moves by `inside`.
- `between`: this one moves whole slices. The middle of a slice lies halfway between the ball's two places in it. Put these middles where they are for a ball that rolls evenly at speed `between`. Its path is `rolling(between)`.

With the same number twice, you should get `rolling(speed)` back.

<details><summary>Hint</summary>

Put the 16 places into a table with one row per time slice. What's the middle of a row? And how far from the middle are the ball's two places, if they're `inside` apart?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def two_speed_path(between: float, inside: float) -> Tensor:
#     """The path of a ball that moves at speed `between` from time slice to time slice, and at speed `inside` within each of them: [16]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def two_speed_path(between: float, inside: float) -> Tensor:
    """The path of a ball that moves at speed `between` from time slice to time slice, and at speed `inside` within each of them: [16]."""
    middles = rolling(between).reshape(8, 2).mean(1, keepdim=True)
    return (middles + inside * t.tensor([-0.5, 0.5])).flatten()
# END SOLUTION


# HIDE
if MAIN:
    tests.test_two_speed_path(two_speed_path, rolling)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now nine films: from slice to slice the ball moves to the left, not at all, or to the right, and so it does inside the slices. The model sees frames 0 to 7 of each and predicts the rest.

**Make a prediction first.** Here are three simple ideas of how the model might get its speed:

- **It compares slices.** Then the predicted ball follows `between`, whatever happens inside.
- **It reads the motion inside the tokens,** once there are enough of them. Then it follows `inside`.
- **It averages the two, with equal weight.** Then each counts half: one motion alone moves the ball on at half the speed, and two opposite ones cancel.

Sketch the nine futures for the idea you believe in, or for one of your own. Then run the cell.

In the figure, the solid line shows a ball that rolls on at the speed `between`, and the dotted line one that stays. (As before, the part above the dashed line comes from the encoder when it sees all sixteen frames.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

motion_maps, motion_speeds = {}, {}
for between in [-0.045, 0.0, 0.045]:
    for inside in [-0.045, 0.0, 0.045]:
        path = two_speed_path(between, inside)
        seen = ball_map(ball_tokens(path, scenes[held_out], bar=None), detector)[:, :4]
        predicted = ball_map(predicted_tokens(path, scenes[held_out]), detector)
        motion_maps[between, inside] = t.cat([seen, predicted], dim=1).mean(0)
        speed, low, high = motion_speeds[between, inside] = mean_and_interval(implied_speeds(predicted))
        print(f"from slice to slice {between:+.3f}, inside every slice {inside:+.3f}: predicted ball moves at {speed:+.3f} ({low:+.3f}, {high:+.3f})")
utils.plot_motion_grid(motion_maps, motion_speeds)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/two_motions.png" width="820">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">from slice to slice -0.045, inside every slice -0.045: predicted ball moves at -0.044 (-0.050, -0.037)
from slice to slice -0.045, inside every slice +0.000: predicted ball moves at -0.003 (-0.006, -0.001)
from slice to slice -0.045, inside every slice +0.045: predicted ball moves at +0.003 (+0.000, +0.007)
from slice to slice +0.000, inside every slice -0.045: predicted ball moves at +0.000 (+0.000, +0.000)
from slice to slice +0.000, inside every slice +0.000: predicted ball moves at -0.004 (-0.006, -0.001)
from slice to slice +0.000, inside every slice +0.045: predicted ball moves at +0.000 (+0.000, +0.000)
from slice to slice +0.045, inside every slice -0.045: predicted ball moves at -0.002 (-0.006, +0.002)
from slice to slice +0.045, inside every slice +0.000: predicted ball moves at +0.003 (+0.001, +0.006)
from slice to slice +0.045, inside every slice +0.045: predicted ball moves at +0.040 (+0.035, +0.045)</pre>

</details>

##### Question - which of the three ideas survives?

<details><summary>Answer</summary>

None of them. The ball rolls on in only two of the nine films, at the top left and at the bottom right. In these two, both motions point the same way.

Look at the bottom row. Above the dashed line the trace slants in all three panels, and you can hardly tell them apart. Below it, the ball rolls on in one of them and stops in the other two. So the model doesn't just compare slices. The middle row shows that motion inside the slices isn't enough either.
And if the model averaged the two, one motion alone would give half the speed, about 0.02. It gives 0.003 at most. (A plain average of the seven steps is out, too. With `between` alone it would be 0.039.)

This looks more like an **and** than like an average: the ball has to move inside the slices *and* from slice to slice, in the same way. As if the model compared the two, and gave up when they don't match. "The two motions have to agree" is a nice story, and it fits all nine films.

In a separate experiment of ours (it isn't computed in this notebook), we repeated the grid with balls at 0.015 and 0.03, at three places and on 48 other scenes. Where the two motions agreed, the predicted ball had 0.7 to 1.4 times the true speed. Where they didn't, it had at most about a third of it.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is it really about the pairs?

Before you believe your answer, look at the films again, and this time forget that a token covers a pair of frames. How far does the ball move from each frame to the next?

##### Question - write down the seven steps between frames 0 to 7, for the three films in the bottom row. What else is special about the film that rolls on?

<details><summary>Answer</summary>

In units of 0.045 picture widths:

| inside every slice | the seven steps from frame to frame |
| --- | --- |
| to the left | -1, 3, -1, 3, -1, 3, -1 |
| not at all | 0, 2, 0, 2, 0, 2, 0 |
| to the right | 1, 1, 1, 1, 1, 1, 1 |

Only the last ball rolls **evenly**. And that's no accident. In our films every step inside a slice is `inside`, and every step from one slice to the next is `2 * between - inside`. They're equal only if `inside` is equal to `between`. So in this grid, "the two motions agree" and "the ball rolls evenly" are two names for the same films.

That leaves a rival which knows nothing about pairs: **the model wants a ball that rolls evenly**, and a ball that stumbles loses its speed. The grid can't tell the two apart, however often we repeat it.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - film the same stumble in two places

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Do the pairs matter at all? Let's take balls that stumble equally badly, and change only the *place* of the stumbles: inside the pairs of frames, or between them.

(One warning before you start. This tells us whether a stumble costs more inside a pair. It can't settle whether the model *compares* the motion inside the slices with the motion from slice to slice. A pause between two pairs makes these two motions differ, too.)

The simplest stumble is a **pause**. The ball rolls evenly, but from one frame to the next it stays where it is. Implement `stumbling_path`, which returns the ball's place in each of the 16 frames:

- From frame `f` to frame `f + 1` the ball moves by `speed`. If `f` is in `pauses`, it doesn't move. This holds for all 15 steps.
- In frame 7 it's where all our balls are in frame 7. `rolling` knows this place.

<details><summary>Hint</summary>

Write down the 15 steps between the 16 frames first. How do you get from steps to places? Then slide the whole path until frame 7 is right.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def stumbling_path(speed: float, pauses: tuple[int, ...]) -> Tensor:
#     """The path of a ball that rolls at `speed`, but stays where it is from frame f to frame f + 1 for every f in `pauses`: [16]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def stumbling_path(speed: float, pauses: tuple[int, ...]) -> Tensor:
    """The path of a ball that rolls at `speed`, but stays where it is from frame f to frame f + 1 for every f in `pauses`: [16]."""
    steps = t.tensor([0.0 if f in pauses else speed for f in range(15)])
    x = F.pad(steps.cumsum(0), (1, 0))
    return x - x[LAST_FRAME] + rolling(speed)[LAST_FRAME]
# END SOLUTION


# HIDE
if MAIN:
    tests.test_stumbling_path(stumbling_path, rolling)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now choose the films. The ball gets **two pauses** among the seven steps that the model sees (they begin at frames 0 to 6). Fill in two lists:

- `inside_pairs`: a film in which both pauses fall inside a pair of frames, such as `[(a, b)]`;
- `between_pairs`: one or more films in which both pauses fall between two pairs.

As little as possible should differ otherwise. Think of the first and the last pair of frames, of how far apart the two pauses are, and of how long ago they are when the model starts to predict. (If one film can't balance that, take two.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# inside_pairs = []
# between_pairs = []
# # YOUR CODE HERE - choose the pauses
# END EXERCISE
# SOLUTION
inside_pairs = [(2, 4)]
between_pairs = [(1, 3), (3, 5)]
# END SOLUTION


# HIDE
tests.test_pause_films(inside_pairs, between_pairs)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Why these pauses?</summary>

The steps that begin at frames 0, 2, 4 and 6 lie inside a pair. The ones that begin at 1, 3 and 5 lie between two pairs.
We leave the first and the last pair alone, so that every film begins and ends in the same way. Inside the pairs, that leaves only pauses 2 and 4.

Between the pairs, pauses 1 and 3 come a little earlier than 2 and 4, and pauses 3 and 5 a little later. So we take both. In all three films the pauses are two frames apart. Here's where the ball is in frames 0 to 7, counted in steps:

```
pauses 1 and 3:   0 1 | 1 2 | 2 3 | 4 5    between the pairs
pauses 2 and 4:   0 1 | 2 2 | 3 3 | 4 5    inside the pairs
pauses 3 and 5:   0 1 | 2 3 | 3 4 | 4 5    between the pairs
```

All three balls travel five steps and pause twice. It's even the same film each time, only started one frame earlier or later.

</details>

(If you listed the films in another order than we did, the rows below come in your order.)

**Make a prediction first:** how much of its speed does the ball keep in each of these films? A model that averages the seven steps would keep 71% in all of them.

We've added two more films. In both, the ball itself rolls perfectly evenly. In one, a gray ball next to it hops to and fro in every frame. In the other, the ball blinks: it's much darker in every second frame. Will they make a difference?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def speed_kept(film: Callable[[float], Tensor], speed: float, draw: Callable = utils.draw_clip) -> Tensor:
    """The predicted ball's speed in percent of the true one. `film(speed)` is the ball's path. Averaged over a ball to the left and one to the right: [scenes]."""
    maps = {v: ball_map(predicted_tokens(film(v), scenes[held_out], draw=draw), detector) for v in (-speed, speed)}
    return 100 * t.stack([implied_speeds(m) / v for v, m in maps.items()]).nanmean(0)


def print_speeds_kept(films: dict[str, tuple[Callable, Callable]]) -> None:
    """One line per film: the mean over the scenes and its 95% interval, for balls at 0.03 and at 0.045."""
    print(f"{'speed the predicted ball keeps':36s}{'at 0.030':>14s}{'at 0.045':>22s}")
    for name, (film, draw) in films.items():
        print(f"  {name:34s}" + "   ".join("{:4.0f}% ({:3.0f}% to {:3.0f}%)".format(*mean_and_interval(speed_kept(film, speed, draw))) for speed in [0.03, 0.045]))


print_speeds_kept({
    "even ball": (rolling, utils.draw_clip),
    **{f"pauses {a} and {b}, inside the pairs": (partial(stumbling_path, pauses=(a, b)), utils.draw_clip) for a, b in inside_pairs},
    **{f"pauses {a} and {b}, between the pairs": (partial(stumbling_path, pauses=(a, b)), utils.draw_clip) for a, b in between_pairs},
    "even ball, a neighbour hops": (rolling, utils.draw_hopping_neighbour),
    "even ball that blinks": (rolling, utils.draw_blinking_ball),
})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">speed the predicted ball keeps            at 0.030              at 0.045
  even ball                           97% ( 93% to 101%)     93% ( 83% to 102%)
  pauses 2 and 4, inside the pairs    54% ( 46% to  63%)     55% ( 50% to  59%)
  pauses 1 and 3, between the pairs   87% ( 80% to  94%)     64% ( 59% to  69%)
  pauses 3 and 5, between the pairs   55% ( 45% to  65%)     54% ( 50% to  58%)
  even ball, a neighbour hops         87% ( 81% to  93%)     69% ( 63% to  77%)
  even ball that blinks               42% ( 27% to  57%)     37% ( 31% to  43%)</pre>

</details>

##### Question - does it matter where the ball pauses?

<details><summary>Answer</summary>

Every pause costs speed. With both pauses inside the pairs the ball keeps 54% and 55%. Of the two films with pauses between the pairs, one does better (87% and 64%), and the other doesn't (55% and 54%).

So this isn't a clear verdict. Before we ran it, we'd fixed what would count: at least 25 points between the two kinds of film for "the pairs matter", and at most 15 for "no difference". We expected 20 to 40. In a separate experiment of ours, on 48 other scenes, it was 5 points at 0.045 (2 to 8), and 17 at 0.03 (12 to 22). The first counts as no difference, and the second decides nothing.

The last two lines are a warning. The hopping neighbour does the even ball little harm at 0.03 (87%), but at 0.045 it costs about as much as the ball's own pauses 1 and 3 (69% against 64%). And the blinking ball loses more than half of its speed, although it rolls perfectly evenly. So "it wants an even roll" isn't the whole story, either.

We fell for the story about the pairs ourselves. Then, in a separate experiment, we filmed a ball that shakes to and fro while it rolls, and one that hops up and down. We'd said beforehand that they should keep 60% of their speed if the story is right. They kept only 25% to 36% (at 0.03 and 0.045).

Two pauses at once were too much to take in. Let's look at one.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One pause

Four films this time:

- the ball rolls evenly;
- every picture is shown twice. You know this film from the grid: `between = 0.045`, `inside = 0`;
- one pause in the middle, from frame 3 to frame 4;
- one pause in the last step, from frame 6 to frame 7.

The maps in the figure show the ball that rolls to the right. The percentages are means over a ball to the right and one to the left. For each of them we divide the predicted speed by its own true speed, sign included.

**Make a prediction first:** how much of its speed does the ball keep in the last two films? They have one pause each. A model that averages the seven steps would keep 86% in both.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

four_films = {
    "rolls evenly": rolling,
    "every picture twice": partial(two_speed_path, inside=0.0),
    "one pause, in the middle": partial(stumbling_path, pauses=(3,)),
    "one pause, in the last step": partial(stumbling_path, pauses=(6,)),
}
four_maps = {name: ball_map(predicted_tokens(film(0.045), scenes[held_out]), detector) for name, film in four_films.items()}
four_kept = {name: speed_kept(film, 0.045).mean().item() for name, film in four_films.items()}
for name, maps in four_maps.items():
    print(f"{name:28s} keeps {four_kept[name]:3.0f}% of its speed; brightest score in the last slice {maps[:, 3].amax(1).mean().item():.2f}")
utils.plot_last_step({name: film(0.045) for name, film in four_films.items()}, {name: maps.mean(0) for name, maps in four_maps.items()}, four_kept)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/last_step.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">rolls evenly                 keeps  93% of its speed; brightest score in the last slice 0.42
every picture twice          keeps   7% of its speed; brightest score in the last slice 0.30
one pause, in the middle     keeps  83% of its speed; brightest score in the last slice 0.41
one pause, in the last step  keeps   1% of its speed; brightest score in the last slice 0.52</pre>

</details>

##### Question - what do the two films that stop have in common? What's the simplest explanation?

<details><summary>Answer</summary>

**The ball stands still in the last two frames that the model sees.** A pause in the middle of the film costs little. The same pause in the last step costs everything: 1% of the speed is left.

The simplest explanation is that **the ball had come to rest**. The last token shows a ball that stands still, and what stands still usually stays. The model hasn't lost it: in the last slice, its trace is brighter than that of the rolling ball (0.52 against 0.42).

It isn't even a mistake. "The ball rolls on" is only what *we* expect of frames that nobody has shown. A ball that rolls for six steps and then stands still may well stay there.

But look at how much weight the last step gets. Six of the seven steps say "it rolls", and the model goes with the seventh.

</details>

##### Question - in the last film, frames 6 and 7 aren't just alike, they're the same picture. What else could the model have made of that? How would you test it?

<details><summary>Answer</summary>

Perhaps it doesn't take the *ball* for resting, but the whole *film* for frozen, like a video that hangs.

To tell the two apart, something else has to move from frame 6 to frame 7 while the ball stands still. We have such a film already: put the hopping neighbour next to the ball that pauses in the last step.

</details>

**Make a prediction first:** will the ball roll on when its neighbour shows that the film is still running?
(Remember that this neighbour doesn't stop a ball by itself: next to it, an even ball kept 87% of its speed at 0.03, and 69% at 0.045.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print_speeds_kept({
    "pause in the last step": (partial(stumbling_path, pauses=(6,)), utils.draw_clip),
    "the same, a neighbour hops": (partial(stumbling_path, pauses=(6,)), utils.draw_hopping_neighbour),
})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">speed the predicted ball keeps            at 0.030              at 0.045
  pause in the last step              -8% (-13% to  -4%)      1% (  0% to   3%)
  the same, a neighbour hops          -8% (-13% to  -4%)     -3% ( -5% to  -1%)</pre>

</details>

##### Question - was the film frozen, or had the ball come to rest?

<details><summary>Answer</summary>

It wasn't the frozen film. The neighbour hops from frame 6 to frame 7, and the ball stops all the same. In a separate experiment of ours, on 48 other scenes, it kept -4% and -1% of its speed, where we'd allowed 15% beforehand. So the whole picture doesn't have to stand still. The model treats the ball **as if** it had come to rest.
Another simple rule stays open: the predictor moves a thing on by its most recent shift, and leaves it where it is when that shift is small. For the films so far, both say the same.

We found the last step by looking around, and what you find like that may be luck. So we tested it again in one more separate experiment, on 48 new scenes, at three new places and two new speeds, with limits set beforehand:

- After a pause in the last step, the predicted ball had -14% to -8% of the speed. Its forward motion was almost gone.
- When the last step was *twice as long* as the others, the ball went on at 1.7 times its speed.
- A ball that lay still for six steps and moved only in the last one didn't roll on. It jumped ahead and fell back.

So the last step counts a lot, for a long step as well as for a pause. But it isn't enough by itself. That fits the single slice from the beginning, which didn't move the ball either.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Seven places for one pause

What about the other places? Slide the one pause through the film, from the first step (frame 0 to frame 1) to the last (frame 6 to frame 7).

**Make a prediction first.** Draw a curve, with the place of the pause from 0 to 6 across and the speed that's left up. You know two of its points: 83% for a pause at 3, and 1% for a pause at 6. Is it flat before that? Does it fall slowly? Or does it zigzag, because the pauses at 0, 2, 4 and 6 lie inside a pair?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pause_speeds = {"no pause": mean_and_interval(speed_kept(rolling, 0.045))}
for f in range(7):
    pause_speeds[f"{f} to {f + 1}"] = mean_and_interval(speed_kept(partial(stumbling_path, pauses=(f,)), 0.045))
for name, (mean, low, high) in pause_speeds.items():
    print(f"{name:9s} the predicted ball keeps {mean:3.0f}% of its speed ({low:.0f}% to {high:.0f}%)")
utils.plot_pauses(pause_speeds)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/one_pause.png" width="620">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">no pause  the predicted ball keeps  93% of its speed (83% to 102%)
0 to 1    the predicted ball keeps  46% of its speed (40% to 53%)
1 to 2    the predicted ball keeps  84% of its speed (73% to 97%)
2 to 3    the predicted ball keeps  63% of its speed (57% to 70%)
3 to 4    the predicted ball keeps  83% of its speed (77% to 91%)
4 to 5    the predicted ball keeps  57% of its speed (51% to 64%)
5 to 6    the predicted ball keeps  61% of its speed (55% to 68%)
6 to 7    the predicted ball keeps   1% of its speed (0% to 3%)</pre>

</details>

##### Question - what do you notice? What can you say now about how the model reads a speed?

<details><summary>Answer</summary>

**The last pair of frames counts most.** After a pause there, 1% of the speed is left. After any other single pause it's 46% to 84%.

**And the place of the other pauses matters, too.** The bars go up and down: in these films, a pause inside a pair costs more on average than one between two pairs. In a separate experiment of ours, we compared them scene by scene on 48 other scenes. A pause inside a pair (0, 2 or 4) cost 36 points at 0.045 and 31 at 0.03, and one between two pairs (1, 3 or 5) cost 18 and 8.

There's an exception. The pause from frame 5 to 6 lies between two pairs, and at 0.045 it costs as much as the one from 2 to 3, inside a pair (61% and 63% are left).

**Then why did the films with two pauses show no difference at 0.045?** Two things in our numbers help to explain it. One of our two films with pauses between the pairs had this expensive pause, 5 to 6.
And the costs don't simply add up. Alone, the pauses 2 to 3 and 4 to 5 cost 30 and 36 points. Together they cost only 38. So a second pause can hide a difference that a single one shows.

So it looks as if both motions count, the one inside the tokens and the one from token to token. But seven places can't prove it: every step could simply have a weight of its own, whatever pair it's in.
There may be something in the story about the pairs, then. But "they have to agree" was too strong, and so was every other simple rule we tried:

- **An average of all steps?** It would keep 86% everywhere, and never 1%.
- **Only the last step?** A pause at the very beginning costs half of the speed.
- **An even roll?** A pause from frame 1 to 2 costs little, and a ball that only blinks loses more than half.

We don't have one rule for all these films. And there's one thing we can't pull apart: the last step is also the motion inside the last token, because the model always gets whole pairs of frames.

You can use this. Films with repeated pictures are common, for example when somebody saves 15 pictures per second as 30. If the last two frames you show V-JEPA 2 are the same picture, its predictor may take a moving thing for one that has come to rest.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## And behind the bar?

So the model can carry a ball into frames it has never seen, and yet we find no trace of the ball that rolls behind the bar. But these were two different halves of the model. In the first case the *encoder* never got to see the future. In the second it saw it, and there was no ball in it.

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">predictor, ball behind the bar      contrast +0.027 (+0.017, +0.036) | moving part +0.009 (+0.007, +0.011) | off by 2.2</pre>

</details>

##### Question - what happened to the ball? Can you think of two different reasons?

<details><summary>Answer</summary>

Most of it is gone. The contrast is 0.027, where the same predictor, for the same two paths, had 0.603 in an empty scene. But 0.027 is clear of zero, and so is the moving part (0.009). So the predictor doesn't forget the ball altogether: about a twentieth of the trace is left.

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
Run it. The top row of the figure shows two frames of the fast ball in each clip. It reaches the bar in frame 5, so until then its two pasts are the same. (The slow ball touches the bar from the start, so the bar always hides a part of it.)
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
    if k == 0:
        ax.legend(fontsize=7, loc="upper left", frameon=True, facecolor="white", framealpha=0.9)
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">predictor, ball in front of the bar contrast +0.578 (+0.551, +0.607) | moving part +0.116 (+0.109, +0.123) | off by 0.5</pre>

</details>

##### Question - which explanation survives?

<details><summary>Answer</summary>

"The bar gets in the way" is out: in front of the bar the predictor moves the ball on almost as well as without a bar (0.578 against 0.603). Behind it, next to nothing is left (0.027): a faint glow in the first predicted slices.

The second explanation has survived a test that could have refuted it, and it makes sense: the predictor is trained to say what the *encoder* would report, and we found no ball in the encoder's report.

It isn't the only one left, though. The two pasts aren't quite the same. In frame 7 the whole ball is visible in front of the bar, and only about 4% of it behind the bar. The slow ball is partly covered from the first frame on. Perhaps the predictor lost the ball because its last look at it was so poor.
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
- The search gave zero speed on our time-averaged maps. Check a measurement of motion on something that doesn't move, and watch for ties.
- A single time slice isn't enough to move the ball, and every pause costs some of its speed. In these films, a pause inside a pair of frames costs more on average than one between two pairs. A pause in the last step costs everything, as if the ball had come to rest. (Or the model only moves things on by their last shift, and that was zero.)
- Nine films fitted a story about pairs of frames perfectly. But in those films "the two motions agree" and "the ball rolls evenly" were the same thing. Always ask what else changes along with the thing you change.
- We have no single rule for how the model reads a speed. It isn't the average of the steps, and it isn't only the last one.
- When the ball rolls behind a bar, the predictor's trace of it shrinks to a twentieth, and when it rolls in front of the same bar, it doesn't. Two explanations are left: training never asked for hidden balls, or the past doesn't show enough of this one.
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
The speed is drawn at random between 0.01 and 0.06, and the moment at which the last bit of the ball disappears between frames 4 and 8. So in every one of these clips, frames 8 to 15 show an empty bar. None of the scenes from Parts 1 to 3 is among them.

As before we keep only the two rows of tokens that the ball rolls along. That tells the predictor *how high* the ball rolls, for free. It doesn't tell it the column or the speed, and those are what we ask about.

There's a shortcut in this cell. In Part 3 you removed the hidden tokens by hand. If *all* tokens from frame 8 on are hidden, you can cut the clip instead and give the encoder the first eight frames. The result is the same.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def random_clips(n: int, seed: int) -> tuple[list[Tensor], list[tuple[float, float]], list[utils.Scene]]:
    """The paths, bars and scenes of `n` random clips. In each of them the ball is behind the bar completely from frame 8 on."""
    for_paths, for_scenes = np.random.SeedSequence(seed).spawn(2)  # two streams: started from the same seed, the scenes would repeat the numbers behind the paths
    rng = np.random.default_rng(for_paths)
    bars = [(rng.uniform(0.2, 0.45), 1.0) for _ in range(n)]
    paths = [left + utils.RADIUS + rng.uniform(0.01, 0.06) * (t.arange(16) - rng.uniform(4, 8)) for left, _ in bars]
    return paths, bars, utils.random_scenes(n, seed=for_scenes)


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
    train_paths, train_bars, train_scenes = random_clips(512, seed=1)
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
### Read the answer sheets first

We'll test the trained predictors on two pairs of hidden balls, in the 16 held-out scenes with the wide bar:

- our slow and fast ball, which **meet** in frame 7;
- two balls that **start** at the same place, at speeds of 0.03 and 0.045. The faster one is last seen in frame 5 and the slower one in frame 7, and neither comes out on the other side before the clip ends.

Before we spend any time on training, let's film the two kinds of answers for these test clips, and score them as if a predictor had written them. No predictor can be expected to do better than its own answer sheet.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

test_pairs = {"meet in frame 7": [slow_path, fast_path], "start together": [0.18 + speed * t.arange(16) for speed in [0.03, 0.045]]}
test_cols = {pair: [utils.token_columns(path)[4:] for path in paths] for pair, paths in test_pairs.items()}
sheet_maps, sheet_results = {}, {}
for pair, paths_of_pair in test_pairs.items():
    print(f"two balls that {pair}")
    for target, on_top_from in [("what will be seen", 16), ("what is there", 8)]:
        sheets = [film([path] * 16, [utils.WIDE_BAR] * 16, scenes[held_out], on_top_from=on_top_from)[:, 4:] for path in paths_of_pair]
        sheet_maps[target, pair] = [ball_map(tokens.float(), detector) for tokens in sheets]
        sheet_results[target, pair] = tracking(f"  answer sheet, {target}", *sheet_maps[target, pair], *test_cols[pair], (1, 2, 3))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">two balls that meet in frame 7
  answer sheet, what will be seen   contrast -0.008 (-0.024, +0.007) | moving part -0.007 (-0.022, +0.006) | off by 4.9
  answer sheet, what is there       contrast +0.979 (+0.939, +1.019) | moving part +0.367 (+0.346, +0.389) | off by 0.3
two balls that start together
  answer sheet, what will be seen   contrast +0.010 (-0.002, +0.021) | moving part +0.013 (-0.000, +0.026) | off by 5.6
  answer sheet, what is there       contrast +0.983 (+0.951, +1.017) | moving part +0.506 (+0.485, +0.531) | off by 0.4</pre>

</details>

##### Question - which results of the training can you already predict, and which one is open?

<details><summary>Answer</summary>

The "seen" sheet has no ball on it. So we expect no ball from a predictor that learns it well, and one that learns it badly has no reason to put a ball in the right place. A surprise is unlikely here. We train it anyway, because it's the baseline that V-JEPA's own way of training would give.

The "there" sheet scores about as high as a visible ball. A predictor can only get there if it works out from the past where the ball is, separately for each clip. **Whether it can is the open question.** If it fails, the past doesn't show enough, or our predictor is too small.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The training loop

`train_predictor` is a loop like many you've written, so here it is. Check four things while you read it. The predictor's grid covers both halves of the clip, so the past has the first half of the token indices and the future the second half. The loss is V-JEPA's, the mean absolute difference.
And `seed` decides on the first weights *and* on the batches, so two calls with the same seed differ only in what you pass in.

The fourth is `wrong_pasts`, which pairs every future with the past of some *other* clip. With `"fixed"`, each clip gets one wrong partner and keeps it for the whole training. With `"redrawn"`, it gets a new one at every step. The futures themselves are the same, in the same order, as without the switch.

`predicted_maps` runs one of our predictors on the tokens of a past and returns its ball maps for slices 4 to 7.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_predictor(past: Tensor, future: Tensor, steps: int = 600, batch_size: int = 32, lr: float = 2e-3, seed: int = 0, d_pred: int = 128, wrong_pasts: str | None = None) -> nn.Module:
    """A `VideoPredictor` trained to predict the tokens `future` from the tokens `past`, both [clips, slices, rows, columns, d]."""
    t.manual_seed(seed)
    clips, slices, rows, columns, d = past.shape
    predictor = VideoPredictor((2 * slices, rows, columns), d, d_pred, depth=3).to(past.device)
    visible_idx, masked_idx = t.arange(2 * slices * rows * columns, device=past.device).chunk(2)
    optimizer = t.optim.AdamW(predictor.parameters(), lr=lr, weight_decay=0.05, fused=True)
    scheduler = t.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps, pct_start=0.1)
    picks, others = (t.Generator(past.device).manual_seed(k) for k in (seed + 1000, seed + 2000))
    partner = t.randperm(clips, generator=others, device=past.device)
    for _ in range(steps):
        batch = source = t.randint(0, clips, (batch_size,), generator=picks, device=past.device)
        if wrong_pasts == "fixed":
            source = partner[batch]
        elif wrong_pasts == "redrawn":
            source = t.randint(0, clips, (batch_size,), generator=others, device=past.device)
        prediction = predictor(past[source].flatten(1, 3).float(), visible_idx, masked_idx)
        loss = (prediction - future[batch].flatten(1, 3).float()).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    predictor.trained_with = {"seed": seed, "wrong_pasts": wrong_pasts}  # a label, so that a test can tell the controls apart
    return predictor.eval()


@t.no_grad()
def predicted_maps(predictor: nn.Module, past: Tensor) -> Tensor:
    """The ball maps [clips, 4, 16] of what one of our predictors expects in slices 4 to 7, from the tokens `past` of slices 0 to 3."""
    visible_idx, masked_idx = t.arange(256, device=device).chunk(2)
    predicted = predictor(past.to(device).flatten(1, 3).float(), visible_idx, masked_idx)
    return ball_map(predicted.reshape(len(past), 4, 2, 16, -1).cpu(), detector)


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

Train predictors under **four** conditions, each with the seeds 0, 1 and 2:

- `"what will be seen"` and `"what is there"`, as above;
- `"wrong pasts, fixed"` and `"wrong pasts, redrawn"`: the targets of "what is there", with `wrong_pasts` switched on. These see just as many balls in their targets, but their input comes from another clip.

Then test all twelve on the two pairs of hidden balls, `test_pairs`. Print the contrast of each seed, too, and draw the maps of all four conditions for the two balls that start together, with both true paths and "stays where it was" on top.

The cells further down use your results, so store them under these names:

- `trained[condition]`: the three predictors, in the order of their seeds;
- `test_pasts[pair]`: the tokens of frames 0 to 7 for the two balls of `test_pairs[pair]`, in the same order, on the 16 held-out scenes;
- `trained_maps[condition, pair]`: two sets of ball maps `[16, 4, 16]`, one per ball, averaged over the three seeds;
- `trained_results[condition, pair]`: what `tracking` says about these maps.

**Make a prediction first:** which of the two controls with wrong pasts *could* go wrong, and how? And if "what is there" draws a ball in the right place, which of the two explanations at the start of this part is out?

<details><summary>Hint 1 - the input</summary>

`film` wants one path and one bar for every scene, and here they're all alike. How many frames may the encoder see, if you want tokens like the ones the predictor was trained on?

</details>

<details><summary>Hint 2 - shapes</summary>

`predicted_maps` returns maps that start with time slice 4. So does `test_cols`. Slices 5 to 7 are then number 1, 2 and 3, and `utils.draw_trace` wants `first_slice=4`.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# trained, test_pasts, trained_maps, trained_results = {}, {}, {}, {}
# # YOUR CODE HERE - train twelve predictors, test them on both pairs of hidden balls, and draw the maps
# END EXERCISE
# SOLUTION
trained, trained_maps, trained_results = {}, {}, {}
conditions = {
    "what will be seen": ("what will be seen", None),
    "what is there": ("what is there", None),
    "wrong pasts, fixed": ("what is there", "fixed"),
    "wrong pasts, redrawn": ("what is there", "redrawn"),
}
for condition, (target, wrong_pasts) in conditions.items():
    trained[condition] = [train_predictor(past.to(device), futures_to_learn[target].to(device), seed=seed, wrong_pasts=wrong_pasts) for seed in range(3)]

test_pasts = {pair: [film([path] * 16, [utils.WIDE_BAR] * 16, scenes[held_out], frames=8) for path in paths_of_pair] for pair, paths_of_pair in test_pairs.items()}
for pair in test_pairs:
    print(f"two balls that {pair}")
    for condition, predictors in trained.items():
        maps = [t.stack([predicted_maps(predictor, tokens) for predictor in predictors]) for tokens in test_pasts[pair]]  # one per ball: [seeds, scenes, 4, 16]
        trained_maps[condition, pair] = [m.mean(0) for m in maps]
        trained_results[condition, pair] = tracking(f"  {condition}", *trained_maps[condition, pair], *test_cols[pair], (1, 2, 3))
        print("      contrast of each seed: " + ", ".join(f"{path_contrast(maps[0][k], maps[1][k], *test_cols[pair], (1, 2, 3)).mean().item():+.3f}" for k in range(3)))

lines = {"path of the slower ball": test_cols["start together"][0], "path of the faster ball": test_cols["start together"][1], "stays where it was": t.full((4,), 5.8)}
fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey=True, layout="constrained")
for k, row in enumerate(axes):
    for ax, condition in zip(row, conditions):
        image = utils.draw_trace(ax, trained_maps[condition, "start together"][k].mean(0), lines, first_slice=4)
        ax.set_title(f"{['slower', 'faster'][k]} ball; {condition}", fontsize=10)
        ax.label_outer()
axes[0, 0].legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
fig.colorbar(image, ax=axes, label="ball score")
plt.show()
# END SOLUTION


# HIDE
tests.test_experiment(trained, test_pasts, trained_maps, predicted_maps, film, scenes[held_out], test_pairs)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/trained_predictors.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">two balls that meet in frame 7
  what will be seen                 contrast +0.009 (+0.003, +0.015) | moving part +0.000 (-0.002, +0.002) | off by 5.4
      contrast of each seed: +0.010, +0.006, +0.010
  what is there                     contrast +0.945 (+0.908, +0.976) | moving part +0.351 (+0.328, +0.372) | off by 0.5
      contrast of each seed: +0.956, +0.937, +0.942
  wrong pasts, fixed                contrast -0.007 (-0.076, +0.068) | moving part -0.013 (-0.032, +0.008) | off by 1.7
      contrast of each seed: +0.055, -0.171, +0.097
  wrong pasts, redrawn              contrast +0.000 (+0.000, +0.001) | moving part +0.000 (+0.000, +0.000) | off by 1.5
      contrast of each seed: -0.001, +0.002, +0.000
two balls that start together
  what will be seen                 contrast -0.002 (-0.006, +0.003) | moving part +0.001 (-0.002, +0.003) | off by 5.8
      contrast of each seed: -0.001, -0.001, -0.002
  what is there                     contrast +0.972 (+0.941, +1.003) | moving part +0.499 (+0.482, +0.517) | off by 0.4
      contrast of each seed: +0.979, +0.991, +0.945
  wrong pasts, fixed                contrast +0.069 (-0.002, +0.134) | moving part +0.030 (+0.001, +0.058) | off by 1.4
      contrast of each seed: +0.116, +0.136, -0.045
  wrong pasts, redrawn              contrast -0.000 (-0.000, +0.000) | moving part -0.000 (-0.000, +0.000) | off by 1.5
      contrast of each seed: -0.000, +0.000, -0.000
All tests in `test_experiment` passed!</pre>

</details>

##### Question - what do the two controls with wrong pasts tell you?

<details><summary>Answer</summary>

**Redrawn** was unlikely to go wrong. If the past says nothing about the future, the best a predictor can do is one answer for all clips: a blur where balls usually are. Both balls get the same blur, and in the contrast two equal maps cancel.
So we expect 0 on average, whatever the model can do. (A single training can end a little beside it.) It's no evidence for anything. It's here to show you what "no information" looks like.

**Fixed** can go wrong, and it does, a little. A clip and its wrong partner stay together for the whole training, so with 512 pairs there's something to learn by heart. Before our first runs we had set a limit of 0.1 for this control, and it didn't stay below that. In the run you see here, three of the six contrasts are beyond 0.1, the largest at -0.171.
They go both ways from seed to seed, as you'd expect from pairs learned by heart.
They're far below what "what is there" gets, but they do set the limit for how small an effect you could believe here.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Look for the shortcut

"What is there" draws a ball in about the right place. Does that mean that it *follows* the ball? To do that it would have to compare places at different times. Perhaps it gets away with less.

##### Question - our slow and fast ball are at the same place in frame 7. If you know that, how many frames do you have to look at to tell where such a ball will be in frame 13?

<details><summary>Answer</summary>

**One.** Look at frame 2 only. The further left the ball is, the faster it has to roll to be in time for the meeting. One place gives you the speed, and the speed gives you all the rest. Somebody who has never seen anything move could get a contrast of 1 on this pair.
(We hadn't thought of this. A reviewer of this lesson pointed it out.)

For the balls that start together that trick gives wrong answers. But they share a place too, only in another frame, so another trick of the same kind works for them.

Our predictor has never been told about these meeting places. In its training clips the bar, the speed and the moment of vanishing were drawn independently. But that's no more than a reason to hope. We should test it on clips in which nothing is shared.

</details>

So we film 64 new clips, drawn like the training clips, each with a path of its own. A contrast needs pairs, so here we use the other number: how far is the brightest column from the ball?

And we let the predictor compete with some simple rules. Most of them get perfect eyes: they don't look at tokens or pixels, we just tell them the true places of the ball.

- **stays**: the ball stays where it was last seen;
- **one frame**: the best guess from the ball's place in a *single* frame and the edge of the bar. It looks up the 200 most similar of 20,000 simulated balls and takes the median of where they went. (We try all eight frames and keep the best one, which is a favour to this rule);
- **linear map**: from the tokens of the past to the tokens of the future, fitted with ridge regression on the same 512 clips. No perfect eyes here, but no network either;
- **first place, and when it vanished**: the first place where the ball is in the picture, and the last frame in which some of it can be seen;
- **straight line**: through the ball's places in frames 0 and 2, and on.

All guesses are rounded to whole columns, because the brightest column of a map is a whole one, too.

##### Question - how can the fourth rule work? It knows one place and one moment, and no speed.

<details><summary>Answer</summary>

It can work the speed out. The bar's edge tells it where the ball was when it vanished. So it knows how far the ball rolled, and how long that took. Distance divided by time is the speed.

</details>

**Make a prediction first:** where will our predictor land between these?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

new_paths, new_bars, new_clip_scenes = random_clips(64, seed=777)
new_past = film(new_paths, new_bars, new_clip_scenes, frames=8)
true_cols = t.stack([utils.token_columns(path) for path in new_paths])[:, 4:]  # [clips, 4]


def miss(guess: Tensor) -> Tensor:
    """How many columns each guess [clips, 4] is off, averaged over slices 5 to 7, as long as the ball is in the picture: [clips]."""
    return (guess - true_cols).abs()[:, 1:].where(true_cols[:, 1:] <= 15, t.nan).nanmean(1)


def brightest(maps: Tensor) -> Tensor:
    return maps.argmax(-1).float()


def off_by(name: str, columns_off: Tensor) -> None:
    print(f"  {name:46s}{{:5.2f}}  ({{:5.2f}}, {{:5.2f}})".format(*mean_and_interval(columns_off)))


simulated = random_clips(20_000, seed=5)
one_frame = utils.single_frame_guesses(new_paths, new_bars, *simulated[:2]).round()  # [frames, clips, 4]
best_frame = min(range(8), key=lambda frame: miss(one_frame[frame]).mean().item())
linear = utils.fit_linear_map(past, futures_to_learn["what is there"])
ours, other_past = (brightest(t.stack([predicted_maps(predictor, tokens) for predictor in trained["what is there"]]).mean(0)) for tokens in (new_past, new_past.roll(1, 0)))
guesses = {
    "stays where it was last seen": utils.last_seen_guesses(new_paths, new_bars).round(),
    f"one frame (frame {best_frame})": one_frame[best_frame],
    "linear map from the tokens": brightest(ball_map(linear(new_past), detector)),
    "first place, and when it vanished": utils.first_place_and_vanishing_guesses(new_paths, new_bars).round(),
    "our predictor, trained on what is there": ours,
    "straight line through two places": t.stack([utils.token_columns(path[0] + (path[2] - path[0]) / 2 * t.arange(16)) for path in new_paths])[:, 4:].round(),
}
print("64 new clips: distance from the ball, in columns")
for name, guess in guesses.items():
    off_by(name, miss(guess))
off_by("our predictor, with the past of another clip", miss(other_past))
print("our predictor minus a rule, clip by clip")
for name in [f"one frame (frame {best_frame})", "first place, and when it vanished"]:
    off_by(name, miss(ours) - miss(guesses[name]))
utils.plot_column_guesses({name: guess for name, guess in guesses.items() if not name.startswith("linear")}, true_cols)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/opponents.png" width="1050">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">64 new clips: distance from the ball, in columns
  stays where it was last seen                   4.30  ( 3.86,  4.74)
  one frame (frame 0)                            1.21  ( 1.02,  1.40)
  linear map from the tokens                     1.00  ( 0.84,  1.16)
  first place, and when it vanished              0.43  ( 0.37,  0.49)
  our predictor, trained on what is there        0.44  ( 0.37,  0.52)
  straight line through two places               0.26  ( 0.24,  0.28)
  our predictor, with the past of another clip   2.28  ( 1.87,  2.71)
our predictor minus a rule, clip by clip
  one frame (frame 0)                           -0.76  (-0.97, -0.56)
  first place, and when it vanished              0.02  (-0.07,  0.10)</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

Every dot is one clip in one of the slices 5 to 7. (The linear map is in the table only.) To the right is where the ball really is, and upwards is where the rule or the predictor puts it. On the dashed diagonal the guess is right. A rule that knows nothing about the single clip gives a flat band.

</details>

##### Question - what does our predictor use?

<details><summary>Answer</summary>

**More than one frame.** It's 0.44 columns off, and the best single frame 1.21. Clip by clip the predictor is 0.76 columns closer, with an interval from 0.56 to 0.97. So one look at the ball isn't enough to explain what it does.

**But look at the rule with one place and one moment.** It's 0.43 columns off, as good as our predictor (the difference is 0.02, with an interval from -0.07 to 0.10). That's no trick: it's an honest use of time, and it may be all that our predictor does. Or it compares places, like the straight line.
Our test can't tell these two apart. It shows **that** the predictor uses what happened over time, not **how**.

**A limit we missed.** Before our first runs we had said: a single frame should be more than one column off, or our clips are too easy. In the table it is, but that's luck. We ran this rule on 4,096 other clips, and there the best single frame is 0.98 columns off.
So these 64 clips are hard ones for this rule, and on other clips our predictor's lead would probably be smaller. (On an earlier set of 64 clips it was about half a column.)

- The **linear map** gets to 1.00. That's one regression with one penalty. A better one may come closer, so don't read it as "a linear map can't do it".
- With the **past of another clip**, our predictor is 2.28 columns off. So its answer depends on *this* clip's past.
- The **straight line** is off by 0.26 only because of the rounding. There isn't much room left below our 0.44.

What if our predictor had lost? That wouldn't have proved the opposite. A predictor can know how a ball rolls, and its trace can still be too weak or too wide to be brightest in the right column.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One ball, five answers

Let's put the whole lesson into one figure. The two balls that start together roll behind the bar. The top half of every panel is the same: what V-JEPA 2's encoder makes of frames 0 to 7. The bottom half comes from someone else in every column.

**Before you run it:** you've seen all five answers. Say for each column what will be below the dashed line.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.4), sharex=True, sharey=True, layout="constrained")
answers = {}
for k, (row, path) in enumerate(zip(axes, test_pairs["start together"])):
    answers[k] = {
        "V-JEPA 2's encoder,\nwatching the whole clip": ball_map(ball_tokens(path, scenes[held_out]), detector)[:, 4:],
        "V-JEPA 2's predictor": ball_map(predicted_tokens(path, scenes[held_out], bar=utils.WIDE_BAR), detector),
        "ours, trained on\nwhat will be seen": trained_maps["what will be seen", "start together"][k],
        "ours, trained on\nwhat is there": trained_maps["what is there", "start together"][k],
        "the answer sheet:\nthe ball drawn on the bar": sheet_maps["what is there", "start together"][k],
    }
    watched = ball_map(test_pasts["start together"][k].float(), detector)
    for ax, (title, maps) in zip(row, answers[k].items()):
        image = utils.draw_trace(ax, t.cat([watched, maps], dim=1).mean(0), {"where the ball is": utils.token_columns(path), "stays where it was": t.cat([t.full((3,), t.nan), t.full((5,), 5.8)])})
        ax.axhline(3.5, color="white", ls="--", lw=1)
        ax.label_outer()
        if k == 0:
            ax.set_title(title, fontsize=10.5)
    row[0].set_ylabel(f"{['slower', 'faster'][k]} ball\ntime slice")
axes[0, 0].legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
fig.colorbar(image, ax=axes, label="ball score (1 = a visible ball)")
plt.show()
print("two balls that start together, both behind the bar")
for title in answers[0]:
    tracking("  " + title.replace("\n", " ").ljust(46), answers[0][title], answers[1][title], *test_cols["start together"], (1, 2, 3))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/five_answers.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">two balls that start together, both behind the bar
  V-JEPA 2's encoder, watching the whole clip   contrast +0.010 (-0.002, +0.021) | moving part +0.013 (-0.000, +0.026) | off by 5.6
  V-JEPA 2's predictor                          contrast +0.036 (+0.025, +0.050) | moving part +0.002 (-0.001, +0.005) | off by 4.1
  ours, trained on what will be seen            contrast -0.002 (-0.006, +0.003) | moving part +0.001 (-0.002, +0.003) | off by 5.8
  ours, trained on what is there                contrast +0.972 (+0.941, +1.003) | moving part +0.499 (+0.482, +0.517) | off by 0.4
  the answer sheet: the ball drawn on the bar   contrast +0.983 (+0.951, +1.017) | moving part +0.506 (+0.485, +0.531) | off by 0.4</pre>

</details>

##### Question - what have you shown, and what not?

<details><summary>Answer</summary>

**What you've shown.** The two predictors in the third and the fourth column have the same size, the same frozen encoder and exactly the same past. Only the answers they were trained to give differ.
That the third column would be empty was clear from its answer sheet. The open question was the fourth column. It has the ball in the right place at both speeds: its contrast is 0.972, where its answer sheet has 0.983, and its brightest column is 0.4 columns off (the sheet's: 0.4).

So the tokens of the past *do* contain what you need to keep track of this ball, sliver or no sliver. For our small predictor, the poor last look isn't the obstacle. What it was asked for is.

And V-JEPA 2 itself? The contrast of its encoder is 0.010, which we can't tell from zero. Its predictor gets 0.036. That's small, but clear of zero, like the faint rest you saw in Part 3. For this pair we can't see that the rest rolls, though (its moving part is 0.002, with an interval from -0.001 to 0.005).

**What you haven't shown.**

- That V-JEPA 2's own predictor lets go of the ball *for this reason*. It was trained on real videos, with tube masks, and its encoder learned at the same time. What we have is an explanation that works in a small copy.
- That V-JEPA knows nothing of **object permanence**, which is what psychologists call the knowledge that things go on existing while you can't see them. Garrido et al. (2025) tested it in another way: they measured how *surprised* V-JEPA is when a hidden object doesn't come back, and it does tell possible videos from impossible ones.
  We looked for a ball at a place in the tokens. These are two different questions.
- That "there" is a target you could use on real videos. We could draw it only because we made the clips ourselves, and we also told the predictor in which rows to look.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- If two explanations survive every clip you can think of, change the training. Keep everything else the same, down to the pixels of the past.
- Score the answer sheets before you train on them. They tell you what a good result would look like, and which results you can expect in advance.
- On the same frozen tokens, a small predictor trained on what is *there* carries the hidden ball on. One trained on what will be *seen* has no reason to.
- A control without any information about the ball shows you what "nothing" looks like. A control that can fail tells you how much to trust a small effect.
- If all your test balls share a place, one frame gives the answer away. Test on clips in which nothing is shared, and let simple rules compete.
- A tie is a result too: a rule that knows only the start and the moment of vanishing does as well as our predictor. So we know *that* it uses what happened over time, not *how*.

**This is a good place to stop.** You've got the main result of this lesson: V-JEPA 2's predictor carries a ball on, but not behind a bar. A small predictor on the same tokens does, once it's trained on what is *there*.

Part 5 is a second sitting of about an hour. In it you'll train a small V-JEPA from nothing, find out what a falling loss can mean, and ask your own model about the ball. You don't need it for questions 1 to 4 of the quiz.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Train a small V-JEPA of your own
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
### The encoder

Here's the encoder. It cuts the clip `[n, frames, 3, H, W]` into tubelets, embeds each as a token, adds a fixed position code, and runs a few transformer blocks and a final layer norm. Two things are worth a look:

- One 3D convolution does the cutting and the embedding. Its stride equals its kernel, so the tubelets don't overlap.
- With `visible_idx`, the hidden tokens are dropped **before the first block**. You've seen in Part 3 why that matters.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can the loss be cheated?

The target comes from a network that is itself being trained, so there's an easy way out: make every clip look the same, and the predictor's job becomes trivial. In [14.1] you saw this **collapse**. The slow target encoder and the stop-gradient make it less likely, but they don't rule it out.

What we do to the target before comparing makes a difference too. Let $z$ be the target encoder's token at some place, for the clips in a batch. We'll try two options:

- `"layer"`: normalise each token on its own, over its features. This is what V-JEPA's released training code does, so the model you've been asking was trained with it.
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

Let's check the plain and the cliff with made-up tokens. In the first two columns every clip is different, as in the calculation. The third column is closer to our world: a small ball is over a given place in only one clip out of 15, and in all the other clips the token there is the same.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

g = t.Generator().manual_seed(0)
constant, varying = 2 * t.randn(96, generator=g), t.randn(4096, 96, generator=g)
ball_here = (t.rand(4096, 1, generator=g) < 1 / 15) * t.randn(96, generator=g)  # the same change of the token in every clip with a ball at this place
shrink = [1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 3e-4, 1e-4, 0]
print("      s   layer target   batch target   batch target, a ball in 1 of 15 clips     (loss of the best constant prediction)")
for s in shrink:
    layer, batch, rare = constant + s * varying, constant + s * varying, constant + s * ball_here
    targets = [F.layer_norm(layer, (96,)), (batch - batch.mean(0)) / (batch.std(0) + 1e-3), (rare - rare.mean(0)) / (rare.std(0) + 1e-3)]
    print(f"{s:7g}" + "".join(f"{(x - x.median(0).values).abs().mean():15.3f}" for x in targets))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">      s   layer target   batch target   batch target, a ball in 1 of 15 clips     (loss of the best constant prediction)
      1          0.343          0.797          0.259
    0.3          0.113          0.795          0.251
    0.1          0.038          0.790          0.236
   0.03          0.011          0.772          0.201
   0.01          0.004          0.725          0.150
  0.003          0.001          0.598          0.087
  0.001          0.000          0.399          0.041
 0.0003          0.000          0.184          0.015
 0.0001          0.000          0.073          0.005
      0          0.000          0.000          0.000</pre>

</details>

The third column has a plain and a cliff as well, but its plain is much lower. "Always say *no ball here*" is a good answer when it's right in 14 clips out of 15. So a low lazy loss doesn't have to mean collapse. It can also mean that little happens at most places. You'll meet this number again.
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

##### Question - the loss of a supervised model is measured against labels that stay where they are. Here the target encoder changes all the time. What are the two reasons for which this loss can fall?

And which *one* extra number would you write down during the training to tell them apart?

<details><summary>Answer</summary>

- The predictor gets better at its job.
- The job gets easier, because the targets of different clips become more and more alike.

The number is the loss of the **lazy predictor** from your calculation, which gives the same answer for every clip. The best such answer, for the mean absolute difference, is the median over the clips, taken separately for each place and feature.
If the job gets easier, the lazy predictor's loss falls too. If the predictor gets better, it leaves the lazy one behind.

(We'll take the medians of the test clips themselves. That's a small head start for the lazy predictor, which no real predictor gets.)

</details>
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
Use 64 new clips and one new tube mask per step, AdamW with a learning rate of 0.001, a weight decay of 0.04 and a one-cycle schedule as in `train_predictor`, clip the gradient's norm at 1, and don't forget `after_step`.
Let `seed` decide on the weights, the clips and the masks, but give each of the three a seed number of its own (`seed`, `seed + 1000`, `seed + 2000`). Two generators that start from the same number can repeat each other, and then your masks would depend on your clips.

Every 100 steps, before the update (and once more at the very end), take the test clips and the test mask below and write down four numbers, `(step, loss, lazy_loss, spread)`:

- `loss`: the model's loss on the test clips;
- `lazy_loss`: what the loss would be if the predictor gave the best constant answer;
- `spread`: how much the target encoder's tokens differ between clips, *before* they're normalised (the standard deviation over the clips, averaged over places and features).

Return the trained model and the list. The cell after this one runs it for both targets, with three seeds each.
(There's no test for this one. It's an experiment, not a function with one right answer, so compare your curves with ours.)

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
    test_mask = tube_mask(t.Generator().manual_seed(98)).to(device)


# EXERCISE
# def train_and_watch(target_norm: str, seed: int = 0, eps: float = 1e-3, steps: int = 1000) -> tuple[nn.Module, list[tuple[int, float, float, float]]]:
#     """Train a `SmallVJEPA`. Returns it, and `(step, loss, lazy_loss, spread)` on the test clips for every 100th step and the last."""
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


def train_and_watch(target_norm: str, seed: int = 0, eps: float = 1e-3, steps: int = 1000) -> tuple[nn.Module, list[tuple[int, float, float, float]]]:
    """Train a `SmallVJEPA`. Returns it, and `(step, loss, lazy_loss, spread)` on the test clips for every 100th step and the last."""
    t.manual_seed(seed)
    model = SmallVJEPA((8, 8, 8), target_norm=target_norm, eps=eps).to(device)
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = t.optim.AdamW(trained, lr=1e-3, weight_decay=0.04, fused=True)
    scheduler = t.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=steps, pct_start=0.1)
    clip_rng, mask_rng = t.Generator(device).manual_seed(seed + 1000), t.Generator().manual_seed(seed + 2000)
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
    return model.eval(), curve
# END SOLUTION


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

small_models, curves = {}, {}
for target_norm in ["layer", "batch"]:
    small_models[target_norm], curves[target_norm] = zip(*[train_and_watch(target_norm, seed) for seed in range(3)])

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
        print(
            f"{target_norm} target, seed {seed}: loss {loss:.3f}, lazy predictor {lazy_loss:.3f} (ratio {loss / max(lazy_loss, 1e-9):.2f}; it was {curve[0][2]:.3f} at the start), "
            f"spread {curve[0][3]:.3f} at the start, {lowest:.3f} at its lowest, {spread:.3f} at the end"
        )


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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">layer target, seed 0: loss 0.007, lazy predictor 0.003 (ratio 2.22; it was 0.014 at the start), spread 0.053 at the start, 0.012 at its lowest, 0.012 at the end
layer target, seed 1: loss 0.007, lazy predictor 0.003 (ratio 2.03; it was 0.018 at the start), spread 0.066 at the start, 0.014 at its lowest, 0.014 at the end
layer target, seed 2: loss 0.007, lazy predictor 0.003 (ratio 1.95; it was 0.014 at the start), spread 0.055 at the start, 0.013 at its lowest, 0.013 at the end
batch target, seed 0: loss 0.624, lazy predictor 0.851 (ratio 0.73; it was 0.265 at the start), spread 0.053 at the start, 0.020 at its lowest, 0.555 at the end
batch target, seed 1: loss 0.540, lazy predictor 0.838 (ratio 0.64; it was 0.264 at the start), spread 0.066 at the start, 0.026 at its lowest, 0.867 at the end
batch target, seed 2: loss 0.523, lazy predictor 0.838 (ratio 0.62; it was 0.258 at the start), spread 0.055 at the start, 0.023 at its lowest, 0.851 at the end</pre>

The number after "it was" is the lazy predictor's loss at the start, not the ratio.

</details>

##### Question - what do the two loss curves tell you?

<details><summary>Answer</summary>

**The layer target's loss falls to almost nothing, and that's the bad run.** It ends at 0.007, but the lazy predictor gets 0.003. So the model does twice as badly as somebody who gives every clip the same answer. The targets have become easy because they're nearly the same for all clips: their spread falls from about 0.06 to 0.013. That's the slope from your calculation.
(V-JEPA 2 was trained with this very target and didn't collapse. So the target alone doesn't decide it. Our model, our clips and our schedule are all much smaller, and we haven't tested which of them matters.)

**The batch target's loss looks worse, and it's the better run.** It ends between 0.52 and 0.62, where the lazy predictor gets about 0.84.
The spread falls at first here, too, to about 0.02. For a few hundred steps the model is no better than the lazy predictor. Then the spread grows, and the model pulls ahead. When that happens differs a lot: two seeds get to a spread of more than 0.8, and the third starts late and is still climbing at 0.56 when the training ends.

Did you notice that the batch target's *lazy* loss goes up, from 0.26 to 0.84? At the start it's the third column of your table: at most places nearly all clips have the same token. At the end it's close to the second column, where every clip has a token of its own.
But the ball still visits each place in only a few clips. So how can the tokens there differ from clip to clip? Keep this question for a moment.

A loss like this one can only be read next to the loss of a predictor that knows nothing. And even then, these numbers say *whether* the model tells clips apart, not *what* it has learned about them.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Ask your own model about the ball

Beating the lazy predictor is one thing. Does your small model know where the ball is? We can ask it as we asked V-JEPA 2, with a ball detector.

In every test clip the ball passes through some of the hidden tubes. The code below knows at which places and times, from the pixels. It takes the target encoder's tokens at those places, minus the tokens at the same places in clips without a ball there: that's the detector, fitted on the first 128 test clips.
On the other 128 it reads the *predictor's* answers. The result is a share: 1 means that the ball shows in the predictor's answer as clearly as in the target, at the right place and time, and 0 means that its answer looks the same whether the ball is there or not.

The code also asks how much the tokens at the hidden places of *one* clip differ from each other, compared with how much the token at one place differs between clips. A model that has something of its own to say about every place gets about 1. One that says the same thing at every place of a clip gets 0.

**Make a prediction first:** what will the two kinds of model get?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def ball_share(model: SmallVJEPA, videos: Tensor, mask: Tensor) -> tuple[float, float, float]:
    """How clearly the ball shows in the predictor's answers at hidden places, as a share of how clearly it shows in the targets.
    Then how much the targets, and the answers, differ between the hidden places of a clip, relative to how much they differ between clips."""
    visible_idx, masked_idx = (~mask).nonzero()[:, 0], mask.nonzero()[:, 0]
    z = model.target_encoder(videos)[:, masked_idx]
    target = F.layer_norm(z, z.shape[-1:]) if model.target_norm == "layer" else (z - z.mean(0)) / (z.std(0) + model.eps)
    answer = model.predictor(model.context_encoder(videos, visible_idx), visible_idx, masked_idx)

    is_ball = ((videos - utils.BACKGROUND).abs().amax(2) > 0.05).float()  # pixel by pixel: [clips, 16, 32, 32]
    covered = F.avg_pool3d(is_ball, (2, 4, 4)).flatten(1)[:, masked_idx]  # how much of each hidden tubelet is ball
    ball, empty = covered > 0.3, covered == 0

    def mean_where(which: Tensor) -> Tensor:  # over the first 128 clips, for every place: [places, d]
        return (target[:128] * which[:128, :, None]).sum(0) / which[:128].sum(0).clamp(min=1)[:, None]

    direction = (mean_where(ball) - mean_where(empty))[ball[:128].any(0)].mean(0)
    in_target, in_answer = ((x[128:] - mean_where(empty)) @ direction for x in (target, answer))
    share = (in_answer[ball[128:]].mean() - in_answer[empty[128:]].mean()) / (in_target[ball[128:]].mean() - in_target[empty[128:]].mean())
    between_places = [((x - x.mean(0)).std(1).mean() / x.std(0).mean()).item() for x in (target, answer)]
    return share.item(), *between_places


if MAIN:
    for target_norm, models in small_models.items():
        shares, targets_vary, answers_vary = zip(*[ball_share(model, test_clips, test_mask) for model in models])
        print(f"{target_norm} target, for each seed: ball share in the predictor's answers " + ", ".join(f"{share:+.2f}" for share in shares))
        print("    differences between the places of a clip: targets " + ", ".join(f"{x:.2f}" for x in targets_vary) + "; answers " + ", ".join(f"{x:.2f}" for x in answers_vary))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">layer target, for each seed: ball share in the predictor's answers -0.00, -0.00, -0.00
    differences between the places of a clip: targets 0.99, 0.99, 0.99; answers 0.98, 0.93, 0.91
batch target, for each seed: ball share in the predictor's answers +0.02, +0.17, -0.17
    differences between the places of a clip: targets 0.13, 0.13, 0.13; answers 0.04, 0.02, 0.03</pre>

</details>

##### Question - what does your model know about the ball?

<details><summary>Answer</summary>

Nothing that we can find. For the layer target, the ball share is 0.00 for all three seeds. For the batch target it's below 0.2 in size, sometimes above zero and sometimes below. Don't read anything into its sign or its size: when we ran the same code with the same seeds four times, the second seed gave anything from -0.06 to +0.17.

The second line shows what the model with the batch target does instead. Its tokens differ little between the places of a clip (0.13 for the targets, and 0.02 to 0.04 for the predictor's answers). So every place gets the same description, a **fingerprint** (our word) of the whole clip.
That answers the question from above: the tokens differ between clips even at places without a ball, because the fingerprint is everywhere.
And it explains the good loss. You can work out a fingerprint from any visible part of the clip, and it beats the lazy predictor, which can't tell clips apart at all. Where the ball is at a given moment never has to come into it.

(With the layer target the differences between places are about 1, but that's 1 times next to nothing. Its tokens hardly differ between clips in the first place.)

So this small model isn't a small V-JEPA 2. It didn't collapse, it clearly beats the lazy predictor, and it still doesn't tell us where the ball is. Whether more steps, richer videos or a bigger model would change that is open. We trained for 1000 steps, on one bouncing ball.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- V-JEPA hides tubes that go through the whole clip, so that no hidden patch can be copied from a neighbouring frame.
- When the target comes from the model itself, a falling loss can mean a better predictor or an easier target. Compare it with the best constant answer, and watch how much the targets differ between clips.
- Normalising each token over its features leaves the way into collapse open, and our small model took it. With the batch target it didn't collapse, but it learned a fingerprint of the clip and not where the ball is.
- Beating the lazy predictor doesn't say what a model has learned. Ask it about the thing you care about.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What have we learned?

Every claim should come with the experiment that carries it. These are ours:

| What we can say | What it rests on |
| --- | --- |
| A detector for visible balls finds no trace of the hidden ball in V-JEPA 2's encoder. (Final-layer tokens at the ball's place, one direction, 16 held-out scenes.) | The three numbers of the hidden balls, next to ghosts at 5% that we did find (Part 2) |
| The tokens behind the bar carry a trace of the *past*. We couldn't show that any of it is about the ball's place. | A refitted detector that works for slow against fast, and loses most of its signal for two balls of the same speed (Part 2) |
| The predictor carries a ball on into frames it was never shown, at roughly the right speed. | The signature figure, and seven speeds (Part 3) |
| Every pause costs the ball some speed, in these films on average more inside a pair of frames than between two. After a pause in the last step it stays where it is, as if it had come to rest. Whether the model sees rest, or only a last shift of zero, is open. So is why the other pauses cost what they do. | One pause in seven places, and the same pause next to a neighbour that hops on (Part 3) |
| Behind a bar, about a twentieth of that trace is left, and the bar itself isn't the reason. | The same bar with the ball in front of it (Part 3) |
| The tokens of the past are enough to follow this ball behind the bar, if training asks for it. | A predictor trained on what is there, next to its answer sheet, two controls and some simple rules (Part 4). *How* it follows the ball is open. |
| A falling loss can mean that the target has become empty. | The best constant answer, next to the loss (Part 5) |

And one about our own tools: a perfect score on one number doesn't show that a model follows anything. Maps that stood still got one, so did maps that were bright in all the wrong places, and so would somebody who looks at a single frame.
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

**Scoring.** The right answer earns full points and any other answer earns nothing. There are 13 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Q1 and Q2 are about V-JEPA 2's own predictor and films without a bar.
The model sees time slices 0 to 3, and `implied_speeds` measures how fast its predicted ball moves in slices 4 to 7. You know this experiment from Part 3: for a ball that rolls to the right at 0.045, the predicted ball moved at 0.040.

Q3 and Q4 are about the small predictors you trained in Part 4, and Q5 is about the small V-JEPA of Part 5.

Q1 to Q4 were run on 80 new scenes, and the numbers are means over the scenes. Q5 uses the test clips of Part 5.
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
## Q2. A short last step &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** A ball that rolls evenly keeps rolling. When it paused in the last step, from frame 6 to frame 7, the predicted ball stood still.

**This question changes.** The ball doesn't pause in the last step. It takes a step that's **half as long** as the others.

```diff
  path = rolling(0.03)
+ path[:7] += 0.015  # frames 0 to 6 lie half a step further on, so the step to frame 7 is 0.015
  implied_speeds(ball_map(predicted_tokens(path, new_scenes), detector)).mean()
```

We ran it for a ball to the right (0.03) and one to the left (-0.03), divided each predicted speed by the ball's own speed, sign included, and took the mean of the two.

**How fast does the predicted ball move, in multiples of 0.03?** (Below 0 it would roll back.)

| a | b | c | d | e |
|---|---|---|---|---|
| below -0.6 | -0.6 to -0.2 | -0.2 to 0.2 | 0.2 to 0.7 | 0.7 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. In front of the bar &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** V-JEPA 2's predictor carries on a ball that rolls *in front of* the bar (a contrast of 0.578 for our slow and fast ball). And in Part 4 you trained three small predictors on what will be *seen*.

**This question changes.** Now these three small predictors get the past of a ball that rolls in front of the bar.

```diff
  predictor = trained["what will be seen"][seed]
- test_past = film([path] * 80, [utils.WIDE_BAR] * 80, new_scenes, frames=8)
+ test_past = film([path] * 80, [utils.WIDE_BAR] * 80, new_scenes, frames=8, on_top_from=0)
  maps = predicted_maps(predictor, test_past)
```

**What is the path contrast of the predicted maps, for our slow and our fast ball, averaged over the scenes and the three seeds?** (1 would be a perfect trace, and -1 would put each ball on the other one's path.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.3 | 0.3 to 0.5 | 0.5 to 0.8 | 0.8 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Lost early &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 4 you trained three small predictors on what is *there*. In their training clips the last bit of the ball disappeared between frames 4 and 8.

**This question changes.** Two balls roll at the same speed, 0.0375. One is last seen in frame 7, as usual. The other one set off earlier and is last seen in frame **3**, so it has been out of sight for four frames when the predictor takes over. The predictors aren't trained again.

```diff
  predictor = trained["what is there"][seed]
- for last_frame in [7]:
+ for last_frame in [7, 3]:
      test_past = film([rolling(0.0375, last_frame)] * 80, [utils.WIDE_BAR] * 80, new_scenes, frames=8)
      maps = predicted_maps(predictor, test_past)
```

**How far is the brightest column from the true ball, averaged over both balls, slices 5 to 7, the scenes and the three seeds?** (A column is 1/16 of the picture. In every slice the two balls are 2.4 columns apart.)

| a | b | c | d | e |
|---|---|---|---|---|
| less than 0.3 | 0.3 to 0.6 | 0.6 to 1.2 | 1.2 to 2.5 | 2.5 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A bigger constant &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** With the `"batch"` target, $(z - \text{mean}) / (\text{std} + 0.001)$, your small V-JEPA ended up beating the lazy predictor: its loss was 0.67 times the lazy one, averaged over three seeds.
At the start of the training, the target encoder's tokens had a spread of about 0.06 between clips.

**This question changes.** The constant in the denominator is 1 instead of 0.001. Everything else stays: the clips, the masks, the seeds and the 1000 steps. The lazy loss is measured on the new target too.

```diff
- train_and_watch("batch", seed)
+ train_and_watch("batch", seed, eps=1.0)
```

**After 1000 steps, what is the model's loss divided by the loss of its lazy predictor, averaged over three seeds?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.6 | 0.6 to 0.9 | 0.9 to 1.1 | 1.1 or more |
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
    "Q2": Interval("c", points=3),
    "Q3": Interval("a", points=3),
    "Q4": Interval("b", points=2),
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

In a separate experiment of ours, we also repeated the nine films from Part 3 with digits. Where the two motions agreed, the digit moved on at 0.7 to 1.1 times its speed. Where they didn't, it had at most about a third of it.

**The mental model.** The predictor carries on what it saw, and nothing about that is special to discs.
The detector was the riskier part. It was fitted on balls only, and it does find the digit less clearly than a ball (0.62). But the line search doesn't care how bright a trace is, as long as it's brighter than what's around it.

If you chose `vanishes`, you expected the detector to be blind to anything but balls. If you chose `stays`, you expected an unknown object to be left where it was last seen.
</details>

<details>
<summary>Reveal - Q2: a short last step</summary>

It stands still: **0.00** times 0.03 (-0.02 to 0.03 in the five sets of 16 scenes).

**Answer: c.**

**The mental model.** The model doesn't average: the mean of the seven steps is 0.93 times 0.03. It doesn't repeat the last step either, because that would give 0.5. A last step that's much shorter than the ones before is enough to stop the ball.
If you look at the maps, it creeps on by a little more than one step and then stays. That's what a ball does that is coming to rest, but we haven't tested this explanation.

It isn't symmetric. With a last step *twice* as long, the ball goes on at 1.83 times 0.03 (the last line of that block in the printout below). To the left it's 2.08 and to the right 1.57. Don't trust the first of these two: the ball to the left has reached the edge of the picture by then.

In a separate experiment of ours, on new scenes, at three places and two speeds, the half step gave -0.04, -0.02 and -0.01.

If you chose d, you expected the last step to be repeated. If you chose e, you averaged, or you trusted the rule "only a full stop stops it". If you chose a or b, you expected the ball to roll back.
</details>
<details>
<summary>Reveal - Q3: in front of the bar</summary>

The contrast is **0.015** (0.011, 0.022 and 0.013 for the three seeds). There's no ball in the maps at all: their brightest score in slices 5 to 7 is -0.03.

**Answer: a.**

**The mental model.** "What will be seen" is *our* name for the target. The predictor never heard it. What it got was 512 clips, and in every one of them the future was an empty bar. So it learned "the future is an empty bar", and that's also what it says about a ball that will clearly stay in view.
V-JEPA 2's predictor learned from videos in which things stay visible most of the time, and it carries this ball on.

The small predictors trained on what is *there* get 0.848 on the same clips. In their training there always was a ball in the future.

If you chose d, you took the small predictors for V-JEPA 2's. If you chose e, you trusted the name of the training target. Ask what a model could have learned from the examples it got, not what we meant by them.
</details>

<details>
<summary>Reveal - Q4: lost early</summary>

The brightest column is **0.49** columns away from the ball (0.49 for each of the three seeds). It's 0.47 for the ball that was last seen in frame 7, and 0.51 for the one that was lost in frame 3.

**Answer: b.**

**The mental model.** What the predictor learned isn't "add a bit to the last place". It's asked for the ball's place in four different time slices, for balls that vanish at different moments and roll at different speeds. An answer that fits all of them has to depend on *when* the ball was where.
Then a ball that vanished a little earlier is no special case. And this one can still be seen in slices 0 and 1.

Why did we ask about both balls together? Because one answer for all clips can be right about one of them by luck, but not about both. The best map that ignores the past would be 1.2 columns off.

Two limits. Both balls roll at the same speed, so somebody who knows that speed could work both places out from a single frame: this question doesn't test whether the predictor measures speeds. And frame 3 is a small step beyond the training clips, not a proof for any ball and any time.

If you chose a, you expected a perfect hit, but a whole column is about a quarter of a column off even then. If you chose c, you expected the early ball to be harder than it is. If you chose d or e, you expected one answer for both balls, or a ball that is left where it was last seen.
</details>
<details>
<summary>Reveal - Q5: a bigger constant</summary>

The ratio is **1.27** (1.26 or 1.27 for each of the three seeds). The model is worse than a constant answer, in every run.

**Answer: e.**

**The mental model.** Think back to the plain and the cliff. The plain is where the spread of the tokens is much larger than the constant, and there shrinking earns nothing. With a constant of 1 and a spread of 0.06, the model *starts* below the cliff.
Down there the denominator is close to 1 whatever the encoder does, so the target is hardly normalised at all, and every bit of shrinking lowers the loss, as with the `"layer"` target.
The spread falls to 0.017, and the loss, 0.0056, looks wonderful.

A constant that is only there "so that we never divide by zero" is a statement about which differences count. It has to be small next to the differences you want to keep.

If you chose b or c, you took the constant for a detail and expected about the ratio from Part 5 (0.62 to 0.73). If you chose d, you expected the model to end up level with the lazy predictor. But the layer runs in Part 5 ended *above* it: when the targets have hardly any spread left, the predictor's own small errors are larger than that.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Every question changes one call. `utils.random_scenes(4, seed=5)` gives you four new scenes, which is enough to see the results of Q1 to Q4 in a few seconds. Draw the maps with `utils.draw_trace`, not only the numbers.

Or go one step further. In Q4 the ball was lost in frame 3. How early can you lose it before your predictor goes wrong? In Q5, what does a constant of 0.1 do? Draw the spread over the training steps, and let it finish before you judge.

## The runs behind this quiz

The answers to all five questions come from the next cell, which recomputes the key runs and draws the figure below. You don't need to run it. (Where a reveal mentions a separate experiment of ours, those numbers aren't computed here.)
It's here so that you can check any answer, and so that the key can't drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right


def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


new_scenes = [scene for seed in range(200, 205) for scene in utils.random_scenes(16, seed=seed)]
digits = utils.load_mnist_digits(len(new_scenes), seed=3)
quiz_maps = {
    "the lesson's ball": ball_map(predicted_tokens(rolling(0.045), new_scenes), detector),
    "a digit": ball_map(predicted_tokens(rolling(0.045), new_scenes, draw=utils.draw_digits(digits)), detector),
}
speed_per_set = {name: implied_speeds(maps).reshape(5, 16).nanmean(1).tolist() for name, maps in quiz_maps.items()}
peak_score = {name: maps.mean(0)[1:].amax(1).mean().item() for name, maps in quiz_maps.items()}
print("speed of the predicted ball (true speed +0.045), and its brightest score in slices 5 to 7")
for name, speeds in speed_per_set.items():
    print(f"  {name:18s} {np.mean(speeds):+.3f}   for each set of 16 scenes: {', '.join(f'{x:+.3f}' for x in speeds)}   score {peak_score[name]:.2f}")

last_steps = {}
print("the last step is 0, 0.5, 1 or 2 times as long as the others (0.03): speed of the predicted ball in multiples of 0.03")
for length in [0, 0.5, 1, 2]:
    both_ways = []
    for speed in (0.03, -0.03):
        path = rolling(speed)
        path[:7] -= (length - 1) * speed
        both_ways.append(implied_speeds(ball_map(predicted_tokens(path, new_scenes), detector)) / speed)
    last_steps[length] = t.stack(both_ways).nanmean(0).reshape(5, 16).nanmean(1).tolist()
    right, left = (found.nanmean().item() for found in both_ways)
    print(f"  {length:<3} times  {np.mean(last_steps[length]):+.2f}   for each set of 16 scenes: {', '.join(f'{x:+.2f}' for x in last_steps[length])}   to the right {right:+.2f}, to the left {left:+.2f}")

in_front = [film([path] * 80, [utils.WIDE_BAR] * 80, new_scenes, frames=8, on_top_from=0) for path in [slow_path, fast_path]]
front_contrast, front_peak = {}, {}
for condition in ["what will be seen", "what is there"]:
    maps = [[predicted_maps(predictor, tokens) for tokens in in_front] for predictor in trained[condition]]
    front_contrast[condition] = [path_contrast(slow, fast, *test_cols["meet in frame 7"], (1, 2, 3)).mean().item() for slow, fast in maps]
    front_peak[condition] = np.mean([m.mean(0)[1:].amax(1).mean().item() for pair in maps for m in pair])
print("small predictors on a ball in front of the bar: contrast for three training seeds")
for condition, contrasts in front_contrast.items():
    print(f"  trained on {condition:18s} {np.mean(contrasts):+.3f}   ({', '.join(f'{x:+.3f}' for x in contrasts)})   brightest score in slices 5 to 7: {front_peak[condition]:.2f}")

columns_off = {"last seen in frame 7": [], "last seen in frame 3": []}
for name, errors in columns_off.items():
    path = rolling(0.0375, last_frame=int(name[-1]))
    lost_past = film([path] * 80, [utils.WIDE_BAR] * 80, new_scenes, frames=8)
    errors.extend(column_error(predicted_maps(predictor, lost_past), utils.token_columns(path)[4:], (1, 2, 3)).mean().item() for predictor in trained["what is there"])
both_balls = [np.mean(errors) for errors in zip(*columns_off.values())]
print("small predictors trained on what is there: distance of the brightest column from the ball, for three training seeds")
for name, errors in {**columns_off, "both": both_balls}.items():
    print(f"  {name:22s} {np.mean(errors):.2f} columns   ({', '.join(f'{x:.2f}' for x in errors)})")
early, late = (utils.token_columns(rolling(0.0375, last_frame))[5:] for last_frame in [3, 7])
one_answer = [min(((column - a).abs() + (column - b).abs()).item() / 2 for column in range(16)) for a, b in zip(early, late)]
print(f"  the best map that ignores the past: {np.mean(one_answer):.2f} columns")

big_constant = [train_and_watch("batch", seed, eps=1.0)[1] for seed in range(3)]
final_ratio = {name: [curve[-1][1] / curve[-1][2] for curve in runs] for name, runs in {**curves, "batch, constant 1": big_constant}.items()}
print("small V-JEPA after 1000 steps, for three seeds: loss / lazy loss")
for name, ratios in final_ratio.items():
    print(f"  {name:18s} {np.mean(ratios):.2f}   ({', '.join(f'{x:.2f}' for x in ratios)})")
print(
    f"  with the constant 1: loss {np.mean([curve[-1][1] for curve in big_constant]):.4f}, spread {np.mean([curve[0][3] for curve in big_constant]):.3f} "
    f"at the start and {np.mean([curve[-1][3] for curve in big_constant]):.3f} at the end"
)
# The written key must match what these runs produced.
EDGES = {
    "Q1": [0.01],  # one word: "moves" from 0.01 on, if the score is at least 0.15
    "Q2": [-0.6, -0.2, 0.2, 0.7],
    "Q3": [0.1, 0.3, 0.5, 0.8],
    "Q4": [0.3, 0.6, 1.2, 2.5],
    "Q5": [0.3, 0.6, 0.9, 1.1],
}
quiz_values = {"Q2": last_steps[0.5], "Q3": front_contrast["what will be seen"], "Q4": both_balls, "Q5": final_ratio["batch, constant 1"]}
utils.plot_quiz_runs(
    {
        "Q1: a digit": {"ball": speed_per_set["the lesson's ball"], "*digit": speed_per_set["a digit"]},
        "Q2: a short last step": {"pause": last_steps[0], "*half": last_steps[0.5], "even": last_steps[1], "twice as\nlong": last_steps[2]},
        "Q3: in front of the bar": {"*trained on\nseen": front_contrast["what will be seen"], "trained on\nthere": front_contrast["what is there"]},
        "Q4: lost early": {"lost in 7": columns_off["last seen in frame 7"], "lost in 3": columns_off["last seen in frame 3"], "*both": both_balls},
        "Q5: a bigger constant": {"layer": final_ratio["layer"], "batch,\n0.001": final_ratio["batch"], "*batch,\n1": final_ratio["batch, constant 1"]},
    },
    EDGES,
    ylabels=["predicted speed", "speed / 0.03", "path contrast", "columns off", "loss / lazy loss"],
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

One panel per question. Gray bars are runs like those in the lesson, and orange bars are the new ones. (In Q2 the new one is "half". You can't see its bar, because its value is 0.) The dots are the five sets of 16 scenes (Q1 and Q2) or the training seeds (Q3 to Q5). The dashed lines are the edges of the intervals you could choose from.

</details>

<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">speed of the predicted ball (true speed +0.045), and its brightest score in slices 5 to 7
  the lesson's ball  +0.040   for each set of 16 scenes: +0.039, +0.038, +0.041, +0.042, +0.041   score 0.62
  a digit            +0.049   for each set of 16 scenes: +0.044, +0.050, +0.051, +0.054, +0.048   score 0.33
the last step is 0, 0.5, 1 or 2 times as long as the others (0.03): speed of the predicted ball in multiples of 0.03
  0   times  -0.06   for each set of 16 scenes: -0.09, -0.04, -0.05, -0.05, -0.04   to the right -0.16, to the left +0.05
  0.5 times  +0.00   for each set of 16 scenes: +0.00, +0.00, -0.02, +0.01, +0.03   to the right +0.05, to the left -0.04
  1   times  +0.98   for each set of 16 scenes: +0.97, +1.03, +0.99, +0.99, +0.95   to the right +1.04, to the left +0.93
  2   times  +1.83   for each set of 16 scenes: +1.81, +1.91, +1.78, +1.86, +1.77   to the right +1.57, to the left +2.08
small predictors on a ball in front of the bar: contrast for three training seeds
  trained on what will be seen  +0.015   (+0.011, +0.022, +0.013)   brightest score in slices 5 to 7: -0.03
  trained on what is there      +0.848   (+0.871, +0.859, +0.813)   brightest score in slices 5 to 7: 0.97
small predictors trained on what is there: distance of the brightest column from the ball, for three training seeds
  last seen in frame 7   0.47 columns   (0.48, 0.46, 0.46)
  last seen in frame 3   0.51 columns   (0.50, 0.52, 0.51)
  both                   0.49 columns   (0.49, 0.49, 0.49)
  the best map that ignores the past: 1.20 columns
small V-JEPA after 1000 steps, for three seeds: loss / lazy loss
  layer              2.07   (2.22, 2.03, 1.95)
  batch              0.67   (0.73, 0.64, 0.62)
  batch, constant 1  1.27   (1.27, 1.27, 1.26)
  with the constant 1: loss 0.0056, spread 0.058 at the start and 0.017 at the end
The key matches the runs: {'Q1': 'moves', 'Q2': 'c', 'Q3': 'a', 'Q4': 'b', 'Q5': 'e'}</pre>

</details>

## What this quiz tested

- **The predictor carries on what it sees, whatever it looks like** (Q1).
- **A last step that's only half as long stops the ball.** The model neither averages the steps nor repeats the last one (Q2).
- **A model learns from the examples it gets, not from the name we give to the target** (Q3).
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
## Another model, trained on pixels

In Part 2 we found no trace of the hidden ball in V-JEPA 2's encoder. Is that because of how it was trained?

**VideoMAE** is the best-known alternative to V-JEPA. It also hides parts of a video from itself, but it has to paint the missing *pixels*. Does that make it care more about where a ball is?
It works on clips of 224 x 224 pixels, so a time slice has 14 x 14 tokens, and its base model is smaller (86 million parameters). It was trained on a different set of videos too. So if the two models differ, we won't be able to say why.
We ask it one question only: does it keep a trace of the hidden ball?

**Make a prediction first:** we fit a new detector on VideoMAE's tokens of the *visible* balls, as in Part 1, and then use it on both kinds of clips. What contrast will the visible ball get on the held-out scenes, and what will the hidden one get?

(The cell below loads VideoMAE-base. The first time that's a download of about 0.4 GB.)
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">VideoMAE, visible ball              contrast +0.719 (+0.660, +0.781) | moving part +0.216 (+0.187, +0.246) | off by 0.3
VideoMAE, hidden ball               contrast +0.001 (+0.000, +0.002) | moving part -0.000 (-0.001, +0.000) | off by 2.6</pre>

</details>

##### Question - does learning from pixels make a difference here?

<details><summary>Answer</summary>

Not one that we can see. The same method finds no trace of the hidden ball in VideoMAE either, whether the model was trained to predict pixels or representations.

In fairness to both: a bar is something you can *see*. These models were trained to describe or restore what's in a video, and at this place there's a gray bar in the video. Nobody asked them to report a ball behind it.

There are other recipes. [VideoPrism](https://arxiv.org/abs/2402.13217) learns from videos with text first, and then from masked videos. We haven't tested it.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

- **One ball in front of a flat background.** We chose the world so that we'd know the truth in every frame. In real videos there are many objects, shadows, and a camera that moves.
  V-JEPA 2 learned from real videos, and it may treat a person who walks behind a car differently from a disc that slips behind a gray bar.
- **Eight frames of hiding.** The ball is out of sight for half a second at most, at the 16 frames a second you might play these clips at. Nothing here says what the model remembers over longer times, or from a clip of 64 frames.
- **We looked for a ball at a place.** Our detectors ask every token whether the ball is *there*. The model could store "the ball is at 0.6" in a form that isn't tied to a place, or write it down in a way that a difference of means doesn't find. All we can say is that we found nothing at the obvious place.
- **Our small predictor isn't V-JEPA 2's.** Part 4 shows what the frozen tokens of the past allow a predictor to learn, on one kind of clip. It doesn't show why the released predictor turned out the way it did: that one was trained on other videos, with other masks, together with its encoder.
- **We didn't take the model apart.** We changed the clips and the training targets, never the network. Which attention heads carry the ball into the future is an open question.
- **Our small V-JEPA isn't a verdict on the layer norm.** V-JEPA 2 was trained with the `"layer"` target and didn't collapse. Its videos, its batches, its networks and its schedule were all different from ours, and we haven't tested which of these makes the difference.

## Further research

- **Does it come out again?** Let the ball pass behind a narrow bar and cut the future while it's hidden. Does the predictor bring it back on the other side? Run the control first: a ball that passes *in front of* the narrow bar.
  In our own attempts that one got lost near the far edge of the bar too, and then a missing hidden ball tells you nothing.
- **What's the rule?** We don't have one that fits every film of this lesson, and Q2 of the quiz made it harder. In our tests the ball also stopped after steps of 2, 2, ... and then 1. When the last step went backwards, the ball jumped back and stayed there.
  Write down a rule, find a film for which it says something surprising, and only then run the film. `stumbling_path` is easy to extend.
- **Who gives up?** When the ball pauses in the last step, is the speed already missing from the encoder's tokens, or does the predictor ignore it? Fit a linear read-out of the speed on the tokens of even balls, then apply it to the balls that pause.
- **Real occlusions.** Film a ball rolling behind a book, once slowly and once fast, and cut the clips so that their endings match. How closely can you match two real clips? What do you do about the frames that aren't identical?
- **Surprise.** Garrido et al. (2025) show V-JEPA pairs of videos, one of them physically impossible, and measure how far its prediction is from what happens next. A model without a trace of the hidden ball can still pass such a test. How?
- **Find the speedometer.** The predictor needs the speed of the ball. Patch the encoder's tokens of the slow clip into the fast clip, one time slice at a time, and see when the predicted ball changes its speed. ([1.4.1] introduces activation patching.)

## Reading

- Bardes et al., [*Revisiting Feature Prediction for Learning Visual Representations from Video*](https://arxiv.org/abs/2404.08471) (2024): V-JEPA. Section 3 has the masks and the loss you built in Part 5, and the qualitative figures show the predictor's output decoded into pixels.
- Assran et al., [*V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*](https://arxiv.org/abs/2506.09985) (2025): the model you've been asking.
  Its second half adds a robot's actions to the predictor, which is where [14.3](../part3_action_conditioned_planning/14.3_Action-Conditioned_World_Models_and_Latent_Planning_exercises.ipynb) picks up.
- Garrido et al., [*Intuitive physics understanding emerges from self-supervised pretraining on natural videos*](https://arxiv.org/abs/2502.11831) (2025): object permanence and other physical expectations in V-JEPA, measured by surprise.
- Tong et al., [*VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training*](https://arxiv.org/abs/2203.12602) (2022): the same kind of mask, with pixels as the target.
- Zhao et al., [*VideoPrism: A Foundational Visual Encoder for Video Understanding*](https://arxiv.org/abs/2402.13217) (2024): a third way to train a video encoder, on videos with text and then on masked videos. If you'd like to put it to the test of Part 2, newer versions of `transformers` have it as `VideoPrismVisionModel`.
'''
