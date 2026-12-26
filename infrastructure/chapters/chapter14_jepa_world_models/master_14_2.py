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
- draw the ball's trace as a heatmap of time against position, with both true paths and "it stays where it was" on top;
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
> - Extract tokens from a released video encoder, and keep track of which token looks at which place and time
> - Build a detector for a ball from the difference of two means, and calibrate it
> - Draw a trace as a heatmap of time against position, next to the paths it could have followed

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

You'll build what's left: tubelets, tube masks, an encoder that only sees the visible tokens, and a target that learns together with the model.

> ##### Learning Objectives
>
> - Implement tubelets, tube masks, a visible-only encoder and an EMA target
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

The exercise tests run on a CPU in seconds. The lesson's own runs need a CUDA GPU with @@MEM@@ GB of memory; the released models take a few minutes in total and the small models you train at the end about @@TRAIN@@ each.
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

So we need two clips with the **same ending**: same place where the ball was last seen, same picture in every frame after that. Only the speed of the ball differs. A model that keeps track has to put the ball in two different places. A model that remembers "last seen here" has to put it in the same place twice.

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
### Exercise - implement `extract_video_features`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`extract_video_features` runs an encoder over a set of clips and puts the tokens back in their places. For each batch: move it to `device` and `dtype`, normalise the colours, and call `encode`, which returns `[batch, tokens, d]`.
Then unfold the token axis into the `grid` (time, height, width), and collect everything on the CPU in float32.

<details><summary>Hint</summary>

`mean` and `std` hold one number per colour channel. Clips are `[n, frames, 3, H, W]`, so they need the shape `[3, 1, 1]` to line up with the channel axis.

</details>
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
# END SOLUTION


# HIDE
if MAIN:
    tests.test_extract_video_features(extract_video_features)
# END HIDE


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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:tokens@@</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the obvious map

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Here's the most direct way to look for the ball. Take a clip with the ball and the same clip without it, and ask for every token how far it moved. Write `difference_map`: the length of the difference between the two tokens, divided by the length of the token without the ball, averaged over the two rows.
Then run it on the ball you *can* see, and look at one scene.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def difference_map(tokens: Tensor, without_ball: Tensor) -> Tensor:
#     """How far each token moved, relative to its own length. [..., time, rows, columns, d] twice -> [..., time, columns]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def difference_map(tokens: Tensor, without_ball: Tensor) -> Tensor:
    """How far each token moved, relative to its own length. [..., time, rows, columns, d] twice -> [..., time, columns]."""
    return ((tokens - without_ball).norm(dim=-1) / without_ball.norm(dim=-1)).mean(-2)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_difference_map(difference_map)
# END HIDE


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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:difference@@</pre>

</details>

##### Question - the ball crosses the picture from left to right. Can you find it in this table? What do you notice?

<details><summary>Answer</summary>

No. Every number in the table is around 1.2, including columns and time slices that the ball never comes near. A value of 1 means that a token has moved as far as it is long. So one small ball has changed **every token of the clip**, and changed it a lot.

It isn't a mistake. All 2048 tokens look at each other in each of the encoder's 24 blocks, and V-JEPA 2 uses that to spread news about the clip everywhere. "This token is different" only tells you that *something* in the clip is different. (That's not a law of nature: in Part 2 you'll meet a model whose tokens keep to themselves much more.)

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

Take the mean of the "ball" tokens, minus the mean of the "no ball" tokens. Both means contain each place once and each clip once. So anything that belongs to a place (the edge of the bar, a corner of the picture) cancels, and so does anything that belongs to a whole clip ("something moves fast here").

`utils.token_columns(path)` says over which column the ball is in each time slice. These are fractions, because the ball doesn't stop at the centres of our tokens; round them to index a token. Early on the two balls are close to each other, and then one token can see parts of both. We leave those slices out.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:one_scene@@</pre>

</details>

There it is: the scores near 1 move to the right, in step with the ball. This is one scene that the detector has never seen.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - draw the trace

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

You'll look at many of these maps, so write yourself a good picture of one. `draw_trace(ax, scores, paths, first_slice)` draws on the matplotlib axes `ax`:

- the map `scores` `[slices, columns]` with `ax.imshow`, time running **down** and columns running to the right. Use the same colour range in every picture (`vmin=-0.2, vmax=1`), otherwise you can't compare two of them;
- one line for every entry of `paths`, a dictionary from a label to the columns `[slices]` the ball would be over. These are the hypotheses. They have to stand out from the map and from each other;
- `first_slice` is the time slice of the first row (you'll need it in Part 3). Rows should carry their true slice numbers.

Return the image, so that you can attach a colour bar to it. What the lines look like is up to you.

<details><summary>Hint</summary>

`ax.imshow(..., extent=(-0.5, columns - 0.5, last + 0.5, first - 0.5), aspect="auto")` puts the numbers of the rows and columns where you want them.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def draw_trace(ax: plt.Axes, scores: Tensor, paths: dict[str, Tensor], first_slice: int = 0):
#     """Draw a map [slices, columns] and the paths a ball could have taken; returns the image."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def draw_trace(ax: plt.Axes, scores: Tensor, paths: dict[str, Tensor], first_slice: int = 0):
    """Draw a map [slices, columns] and the paths a ball could have taken; returns the image."""
    slices, columns = scores.shape
    rows = np.arange(first_slice, first_slice + slices)
    image = ax.imshow(scores.numpy(), cmap="magma", vmin=-0.2, vmax=1, aspect="auto", extent=(-0.5, columns - 0.5, rows[-1] + 0.5, rows[0] - 0.5))
    for (label, cols), color, style in zip(paths.items(), ["#4dd2ff", "#7dff8a", "white"], ["-", "-", ":"]):
        ax.plot(cols.numpy(), rows, style, color=color, lw=2, marker="o", ms=3, label=label)
    ax.set(xlim=(-0.5, columns - 0.5), yticks=rows, xlabel="column", ylabel="time slice")
    return image
# END SOLUTION


# HIDE
if MAIN:
    tests.test_draw_trace(draw_trace)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Behind the bar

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
        image = draw_trace(ax, ball_map(tokens[speed][held_out], detector).mean(0), paths)
        ax.axhline(3.5, color="white", ls="--", lw=1)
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

The hidden ball's trace is just as bright until the ball reaches the bar. Then it **ends**. It doesn't follow the green or the blue line below the dashed line, and it doesn't stay at the dotted one either: apart from a weak afterglow in the first slice, everything is at the level of "no ball here". The two maps look the same from there on.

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
All of these cancel in the **contrast** $\frac{1}{2}\big[(a-b) + (d-c)\big]$, which statisticians call an interaction. If each map has a trace as strong as a visible ball's on its own ball's path, the contrast is 1. If the two maps are the same, it's 0.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:contrast@@</pre>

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:still@@</pre>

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

A still map doesn't notice: its shuffled contrast is as high as the real one. A trace that moves does. We'll call the difference, contrast minus shuffled contrast, the **moving part**. (Comparing a statistic with its values on shuffled data is the idea behind a *permutation test*.)

<details><summary>Hint</summary>

`itertools.permutations(slices)` gives you the orders. Copy the maps with `.clone()` before you overwrite slices of them.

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
    print(f"{name:34s}" + " | ".join("{} {:+.3f} ({:+.3f}, {:+.3f})".format(label, *numbers) for label, numbers in result.items()))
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:tracking@@</pre>

</details>

##### Question - the visible ball's moving part is far below its contrast. Is something wrong?

<details><summary>Answer</summary>

No. In slices 5 to 7 the slow ball moves by about one column in all, so its map looks nearly the same in any order. Most of the moving part comes from the fast ball. That makes the visible ball the yardstick: this is as large as the moving part gets for a trace that follows its ball perfectly, and it's what every later value has to be compared with.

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

You have all the pieces: `ball_tokens(path, scenes[held_out], show_through=...)`, `ball_map` and `tracking`. `ax.errorbar` wants the distances from the mean to the ends of the interval, not the ends themselves.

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:ghosts@@</pre>

</details>

##### Question - what do these numbers allow you to say about the hidden ball?

<details><summary>Answer</summary>

A ball that shows through at only 5% raises both numbers nearly as high as a fully visible one does (a contrast of @@N:g05@@), and the intervals are far away from 0. The hidden ball gives @@N:g0@@.

So the method doesn't need a bright ball. It finds one that you can hardly see. What we may say is: *in the direction in which this encoder writes down a visible ball, a hidden ball leaves less than @@N:bound@@ of a visible ball's trace.*

But be careful about what the ghosts prove. We varied how faint the ball is **in the pixels**. The tokens hardly react to that: they report *that* there's a ball, whether it's at 5% or at 100%. So we've never seen a token that says "a ball, but only faintly", and we don't know how our detector would deal with a weak note about a hidden ball, or with one that's written in another direction. The next section goes after that.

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
### Exercise - a detector for hidden balls

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Fit `hidden_detector` on the hidden slices of the first 16 scenes. Compute `tracking` with it on the scenes it was fitted on and on the 16 held-out scenes, and store both results in `refit`, under the names `"fitted on"` and `"held out"`.

**Make a prediction first:** you'll have two contrasts for the hidden ball. Will they agree? Will the second one be clear of zero?

<details><summary>Hint</summary>

Cut the tokens and the paths in the same way: `behind["slow"][fit][:, 4:]` goes with `slow_col[4:]`. The scale of a detector is arbitrary ("the balls it was fitted on score 1"), so compare a contrast with 0 and with its own interval, not with the contrasts you had before.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# hidden_detector = ...
# refit = {}
# # YOUR CODE HERE - fit on the hidden slices of the first 16 scenes, and measure on both halves
# END EXERCISE
# SOLUTION
hidden_detector = fit_ball_detector(behind["slow"][fit][:, 4:], behind["fast"][fit][:, 4:], slow_col[4:], fast_col[4:])
refit = {}
for which, part in [("fitted on", fit), ("held out", held_out)]:
    maps = [ball_map(behind[speed][part], hidden_detector) for speed in ["slow", "fast"]]
    refit[which] = tracking(f"hidden ball, scenes {which}", *maps, slow_col, fast_col)
# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:refit@@</pre>

</details>

##### Question - have we found the hidden ball after all?

Stop here for a moment. The scenes are held out and the interval is clear of zero. Would you announce it? What else could give this result?

<details><summary>Answer</summary>

Not yet. The detector was allowed to use *anything* that differs between the slow and the fast clips at these places. And we know something that differs: in Part 1 a change in one place left its mark on every token of the clip.

Suppose every token of the hidden slices carries a faint note about the past ("this was a fast one"), and the note is written a little differently in column 7 than in column 10. A difference of means over these columns will find it, and it will find it again in new scenes. No token has to know where the ball is. That's the cheater from the beginning of this part, and this time nobody built it on purpose.

The moving part is a warning sign, but its interval is wide (@@N:refitmove@@), and notes may also change from slice to slice. Held-out scenes can't separate the two explanations either, because in every scene the ball further to the right is also the ball that was faster. What could?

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

Let two balls roll at the same speed, 0.0375, and let one of them **set off earlier**, so that it's last seen in frame 3 and the other one in frame 7. From frame 8 on, both clips show the same empty bar again, but the early ball is more than two columns ahead. `rolling(speed, last_frame)` gives you such paths.

Compute `tracking` for the late against the early ball, on the held-out scenes, four times:

- the balls in front of the bar, with the old detector (`detector`);
- the balls in front of the bar, with a detector refitted on slices 4 to 7 of the *visible* slow and fast balls, exactly as you did for the hidden ones. That's the control: it shows whether refitting alone can break a detector;
- the balls behind the bar, with the old detector;
- the balls behind the bar, with `hidden_detector`.

Store the results in `same_speed`, under a label for each.

<details><summary>Hint</summary>

`path_contrast` doesn't know what "slow" and "fast" mean. It takes two sets of maps and the path that belongs to each. Give it the late ball first and the early ball second, with the columns `utils.token_columns(rolling(0.0375, 7))` and `utils.token_columns(rolling(0.0375, 3))`.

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:samespeed@@</pre>

</details>

##### Question - what had the new detector found?

<details><summary>Answer</summary>

Nothing that works as a ball detector. When the balls are visible, both detectors pass: they find the late and the early ball, each in its own place. When the balls are hidden, the new detector fails: its contrast is @@N:samehid@@, where the same detector gave @@N:refit@@ for the slow and the fast clips.

It fits what we suspected: the detector had learned to tell two kinds of *clip* apart by the notes they leave in particular columns. That's real information, and it's in the tokens, but it isn't "the ball is here".

Remember this one when you train probes. Held-out *scenes* protect you from noise. They don't protect you from a shortcut that is the same in every scene: in our pair of clips, a ball that was further to the right had always been faster too. To rule that out, you need clips in which the two come apart.

Two failed detectors don't show that the tokens contain no trace of the hidden ball at all. A nonlinear probe, or one trained on thousands of clips, might find something. What we've shown is that no trace turns up where a visible ball leaves a strong one, and that the one trace we did find wasn't tied to the ball.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We can check that explanation. If the hidden slices carry a signature of the whole clip, we don't need to know where the ball is to read it. Average all tokens in slices 5 to 7, which leaves one vector for every clip, and see whether a difference of means tells the slow clips from the fast ones in scenes it hasn't seen.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:pooled@@</pre>

</details>

So the hidden slices do remember something: whether this was the slow or the fast clip. Two clips differ in more than the ball's speed (in the slow clip the ball also starts further to the right), so we can't say it's the speed itself that is stored. But tokens that look at an empty bar still know *which past they had*, and that was enough to fool a detector.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Another model, trained on pixels

**VideoMAE** is the best-known alternative to V-JEPA. It also hides parts of a video from itself, but it has to paint the missing *pixels*. Does that make it care more about where a ball is?
It works on clips of 224 x 224 pixels, so a time slice has 14 x 14 tokens, and its base model is smaller (86 million parameters). It was trained on a different set of videos too. So if the two models had differed, we couldn't have said why. We ask it one question only: does it keep a trace of the hidden ball?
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:videomae@@</pre>

</details>

VideoMAE drops the hidden ball as well. For both models the trace of a ball ends where the ball is covered up, whether the model was trained to predict pixels or representations.

So is that the answer to our question? The encoder's job is to describe the clip it's shown, and the last eight frames show an empty bar. Perhaps we've asked the half of the model that only *describes*.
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
It's a small transformer (12 layers, 22 million parameters) that comes with the released model, and you built its image cousin in [14.1]. It gets two kinds of input: the encoder's tokens at the visible places, and at every hidden place a copy of one learned vector, the **mask token**, which says "tell me what belongs here". Every token knows its place and time.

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:masktokens@@</pre>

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

Positions work differently from what you've seen in [14.1]. They aren't added to the tokens. Every block rotates its queries and keys according to the place of each token (a 3D version of rotary embeddings), so every block has to be told the places: `block(h, places)[0]`, where `places` is `[n, tokens]` and holds the index of each token in the full clip.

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


def predicted_tokens(path: Tensor, scenes: list[utils.Scene], bar: tuple[float, float] | None = None, show_through: float = 0.0, mask_token: int = 0) -> Tensor:
    """Show the model slices 0 to 3 of each clip and let it predict slices 4 to 7; keep the two rows of the ball: [scenes, 4, 2, 16, 1024]."""
    mean, std = (t.tensor(x, device=device).view(3, 1, 1) for x in IMAGENET)
    out = []
    for i in range(0, len(scenes), 4):
        clips = t.stack([utils.draw_clip(path.to(device), scene, 256, bar, show_through) for scene in scenes[i : i + 4]])
        tokens = predict_masked_tokens(vjepa2, ((clips - mean) / std).to(DTYPE), FUTURE.to(device), mask_token)
        tokens = F.layer_norm(tokens.float().cpu(), tokens.shape[-1:]).reshape(len(clips), 4, 16, 16, -1)
        out.append(utils.ball_rows(tokens, scenes[i : i + 4]))
    return t.cat(out)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The signature figure

We put everything side by side. On the left is the visible ball and in the middle the ball behind the bar, both as the encoder sees them (you know these maps). On the right is the new experiment: **there's no bar in these clips**, the encoder got frames 0 to 7 only, and everything below the dashed line was filled in by the predictor.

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
        image = draw_trace(ax, maps.mean(0), paths)
        ax.axhline(3.5, color="white", ls="--", lw=1)
        ax.set_title(f"{speed} ball, {title}", fontsize=10)
axes[0, 0].legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
fig.colorbar(image, ax=axes, label="ball score (1 = a visible ball)")
plt.show()
future_result = tracking("predictor, no bar", futures["slow"], futures["fast"], slow_col[4:], fast_col[4:], (1, 2, 3))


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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:future@@</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - what do you notice?

<details><summary>Answer</summary>

**It draws a ball, and the ball moves.** In the slow clip the predicted trace creeps to the right along the blue path, and in the fast clip it runs along the green one. Nobody showed the model these frames. The last frame it saw was the same in both clips, so it must have used the frames before that to carry the ball on.

The trace isn't perfect: it gets weaker from slice to slice (from @@N:peak4@@ to @@N:peak7@@ at its brightest point for the fast ball) and wider, as if the model were less and less sure where the ball is. That's also why its moving part is @@N:move@@, about a third of the visible ball's.

Be careful with the comparison between the middle and the right. These are two different networks with two different inputs: in the middle the encoder looks at a **bar**, and on the right the predictor fills in a scene **without one**. So the figure doesn't say that the predictor keeps track of *hidden* balls. That's the next question.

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

Build `cols` with shape `[speeds, time]`. With `low = cols.floor().long()` and `time = t.arange(4)`, the index `maps[:, time, low]` broadcasts to `[scenes, speeds, time]`. At the last column there's nothing to the right, so clamp `low` one column earlier.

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

You know from Part 2 that a still map can look like tracking. So we don't tell the search where the ball was last seen: it may try every starting column. For a map that doesn't move, the best line is then a vertical one, with speed 0, wherever the map is bright. As a control we run the search on such maps too: for each clip, the predicted map averaged over its four time slices.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:speeds@@</pre>

</details>

##### Question - how good is it, and where does it fail?

<details><summary>Answer</summary>

The points follow the diagonal, for balls that go right, balls that go left, and one that doesn't move at all. The control says that this isn't a still map in disguise: take away the order in time and every speed becomes 0.

It isn't exact. @@TXT:speeds_detail@@

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why not behind the bar?

So the model can carry a ball into frames it has never seen, and yet the ball that rolls behind the bar vanishes from its tokens. In the first case the *encoder* never got to see the future. In the second it saw it, and there was no ball in it. To compare like with like, we should ask the **predictor** about the bar: show it the first half of the clip in which the ball reaches the bar and slips behind it, and let it fill in the rest.

Let me tell you how that ends, because the interesting part is why: below you'll see that the predictor draws next to nothing behind the bar either.

Here are two explanations.

- **The bar gets in the way.** The predictor is used to empty scenes. With a big gray bar in the picture it can't work out how the ball moves on, whether the ball is hidden or not.
- **It predicts what the encoder would see.** The predictor was trained to guess the *encoder's* tokens. In Part 2 you found no ball in the encoder's tokens behind a bar, as far as our detector can tell. So a predictor that understands the scene perfectly *should* draw an empty bar there.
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

1. Describe one clip, made with the tools you have, for which the two explanations predict different things. The past the model gets to see should differ as little as possible from the past of the clip above.
2. Write down what each explanation predicts for your clip.
3. Which result would tell you that *both* are wrong?

<details><summary>Answer</summary>

1. The same bar, the same path, the same speed, but the ball rolls **in front of** the bar (`show_through=1`). In frames 0 to 7 the two clips differ only in the part of the ball that already overlaps the bar. (That part grows, though. In frame 7 the whole ball is visible in one clip and @@N:sliver@@ of it in the other. Keep it in mind.)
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

bar_futures = {
    (speed, show_through): ball_map(predicted_tokens(path, scenes[held_out], bar=utils.WIDE_BAR, show_through=show_through), detector)
    for speed, path in [("slow", slow_path), ("fast", fast_path)]
    for show_through in [1.0, 0.0]
}
bar_results = {
    name: tracking(f"predictor, ball {name}", bar_futures["slow", show_through], bar_futures["fast", show_through], slow_col[4:], fast_col[4:], (1, 2, 3))
    for name, show_through in [("in front of the bar", 1.0), ("behind the bar", 0.0)]
}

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
    image = draw_trace(ax, bar_futures["fast", show_through].mean(0), future_paths, first_slice=4)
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:bar@@</pre>

</details>

##### Question - which explanation survives?

<details><summary>Answer</summary>

"The bar gets in the way" is out: in front of the bar the predictor moves the ball on almost as well as without a bar (@@N:pf@@ against @@N:po@@). Behind it, next to nothing is left (@@N:pb@@).

The second explanation has survived a test that could have refuted it, and it makes sense: the predictor is trained to say what the *encoder* would report, and as far as we can tell the encoder reports no ball there.

It isn't the only one left, though. The two pasts aren't quite the same. In frame 7 the whole ball is visible in front of the bar, and only @@N:sliver@@ of it behind the bar. Perhaps the predictor lost the ball because its last look at it was so poor. Changing the clips won't settle this, but there's something else we can change.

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
fig.colorbar(draw_trace(ax, t.cat([play_past, play_future]), {"the ball": utils.token_columns(play_path)}), label="ball score")
ax.axhline(3.5, color="white", ls="--", lw=1)
ax.set_title("your ball: seen above the line, predicted below it", fontsize=10)
plt.show()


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

Part 3 left us with a guess: the predictor drops the hidden ball because its training never asked for anything else. There's a rival, though. Perhaps the tokens of the past don't contain what one would need to follow the ball behind a bar: it's covered up bit by bit, and the last thing the encoder saw of it was a sliver. Then no predictor could do it, whatever it's trained for.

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

We film 1024 random scenes. The bar begins somewhere else in each of them and reaches the right edge of the picture, so a ball that has gone behind it doesn't come out again. The speed is drawn at random between 0.01 and 0.06, and the ball disappears after one of the frames 4 to 7. So in every one of these clips, frames 8 to 15 show an empty bar. None of the scenes from Parts 1 to 3 is among them.

As before we keep only the two rows of tokens that the ball rolls along. That tells the predictor *how high* the ball rolls, for free. It doesn't tell it the column or the speed, and those are what we ask about.

There's a shortcut in this cell. In Part 3 you removed the hidden tokens by hand. If *all* tokens from frame 8 on are hidden, you can cut the clip instead and give the encoder the first eight frames. The result is the same.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def film(paths: list[Tensor], bars: list[tuple[float, float]], scenes: list[utils.Scene], reveal: bool = False, frames: int = 16) -> Tensor:
    """Tokens of hidden balls, with a path and a bar of its own for every scene: [scenes, frames / 2, 2, 16, 1024], in float16.

    `reveal=True` draws the ball on top of the bar from frame 8 on. `frames=8` shows the encoder the first eight frames only.
    """
    out = []
    for i in range(0, len(scenes), 4):
        batch = list(zip(paths[i : i + 4], scenes[i : i + 4], bars[i : i + 4]))
        clips = t.stack([utils.draw_clip(path.to(device), scene, 256, bar) for path, scene, bar in batch])
        if reveal:
            clips[:, 8:] = t.stack([utils.draw_clip(path[8:].to(device), scene, 256, bar, show_through=1.0) for path, scene, bar in batch])
        tokens = extract_video_features(utils.vjepa2_encoder(vjepa2), clips[:, :frames], *IMAGENET, (frames // 2, 16, 16), batch_size=4, device=device, dtype=DTYPE)
        out.append(utils.ball_rows(F.layer_norm(tokens, tokens.shape[-1:]), scenes[i : i + 4]).half())
    return t.cat(out)


if MAIN:
    rng = np.random.default_rng(1)
    train_scenes = utils.random_scenes(1024, seed=1)
    train_bars = [(rng.uniform(0.2, 0.45), 1.0) for _ in train_scenes]
    # `rng.uniform(4, 8)` is the moment at which the last bit of the ball disappears, in frames.
    train_paths = [bar[0] + utils.RADIUS + rng.uniform(0.01, 0.06) * (t.arange(16) - rng.uniform(4, 8)) for bar in train_bars]
    past = film(train_paths, train_bars, train_scenes, frames=8)
    futures_to_learn = {
        "what will be seen": film(train_paths, train_bars, train_scenes)[:, 4:],
        "what is there": film(train_paths, train_bars, train_scenes, reveal=True)[:, 4:],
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:targets@@</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `train_predictor`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Train a `VideoPredictor` of depth 3 to predict `future` from `past`, both `[clips, slices, rows, columns, d]`. The grid of the predictor covers both halves in time, so the past has the first half of the token indices and the future the second half.

- The loss is V-JEPA's: the mean absolute difference.
- Use AdamW with a weight decay of 0.05, random batches, and `t.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps, pct_start=0.1)`, which warms the learning rate up and brings it back down.
- `seed` decides on the first weights *and* on the batches, so that two calls with the same seed differ only in what you pass in. The caller's data may be in float16; the predictor works in float32.

<details><summary>Hint - which tokens are where?</summary>

`past[batch].flatten(1, 3)` is `[batch, tokens, d]`, in the order that `VideoPredictor` expects. With `n` tokens in the past, `visible_idx` runs from 0 to `n - 1` and `masked_idx` from `n` to `2n - 1`.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def train_predictor(past: Tensor, future: Tensor, steps: int = 1500, batch_size: int = 64, lr: float = 1e-3, seed: int = 0, d_pred: int = 256) -> nn.Module:
#     """A `VideoPredictor` trained to predict the tokens `future` from the tokens `past`, both [clips, slices, rows, columns, d]."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def train_predictor(past: Tensor, future: Tensor, steps: int = 1500, batch_size: int = 64, lr: float = 1e-3, seed: int = 0, d_pred: int = 256) -> nn.Module:
    """A `VideoPredictor` trained to predict the tokens `future` from the tokens `past`, both [clips, slices, rows, columns, d]."""
    t.manual_seed(seed)
    clips, slices, rows, columns, d = past.shape
    predictor = VideoPredictor((2 * slices, rows, columns), d, d_pred, depth=3).to(past.device)
    visible_idx, masked_idx = t.arange(2 * slices * rows * columns, device=past.device).chunk(2)
    optimizer = t.optim.AdamW(predictor.parameters(), lr=lr, weight_decay=0.05)
    scheduler = t.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        batch = t.randint(0, clips, (batch_size,), device=past.device)
        prediction = predictor(past[batch].flatten(1, 3).float(), visible_idx, masked_idx)
        loss = (prediction - future[batch].flatten(1, 3).float()).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return predictor.eval()
# END SOLUTION


# HIDE
if MAIN:
    tests.test_train_predictor(train_predictor)
# END HIDE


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
- `"shuffled pasts"`: the targets of "what is there", but every clip gets the past of *another* clip (`past.roll(1, 0)` will do, as the scenes are in random order). This predictor sees as many balls in its targets, and it can't know where they belong.

Then test all nine on hidden balls they haven't seen: the 16 held-out scenes with the wide bar, once with our slow and fast ball, and once with a new pair of speeds, 0.025 and 0.06.

1. Average the ball maps of the three seeds for each condition, and store what `tracking` says about them in `trained_results[condition, pair]`.
2. Draw the maps of the slow and the fast ball for all three conditions, with both paths on top.
3. The question is about a *difference* between two conditions that were tested on the same scenes. So compute it scene by scene: the contrast of "what is there" minus the contrast of "what will be seen", with an interval. Store it in `paired[pair]`.

**Make a prediction first:** what will each of the three conditions draw behind the bar? If "what is there" draws a ball in the right place, which of the two explanations at the start of this part is out? And what would you conclude if it draws nothing?

<details><summary>Hint 1 - the input</summary>

The past of the test clips: `film([path] * 16, [utils.WIDE_BAR] * 16, scenes[held_out], frames=8)`, with `path = rolling(speed)`.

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
    "what will be seen": (past, futures_to_learn["what will be seen"]),
    "what is there": (past, futures_to_learn["what is there"]),
    "shuffled pasts": (past.roll(1, 0), futures_to_learn["what is there"]),
}
visible_idx, masked_idx = t.arange(256, device=device).chunk(2)
for condition, (inputs, targets) in conditions.items():
    per_seed = {speed: [] for speed in cols}
    for seed in range(3):
        predictor = train_predictor(inputs.to(device), targets.to(device), seed=seed)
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
        image = draw_trace(ax, trained_maps[condition][speed].mean((0, 1)), {"slow path": cols[SLOW], "fast path": cols[FAST]}, first_slice=4)
        ax.set_title(f"{'slow' if speed == SLOW else 'fast'} hidden ball; trained on {condition}", fontsize=10)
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:trained@@</pre>

</details>

##### Question - what have you shown, and what not?

<details><summary>Answer</summary>

**What you've shown.** The three predictors have the same size, the same frozen encoder, and the same test clips. The first two even get exactly the same past. Only the answers they were trained to give differ. Trained on what will be *seen*, the predictor has no use for the hidden ball, and next to nothing turns up on the bar (@@N:tseen@@). Trained on what is *there*, it moves the ball on behind the bar, further in the fast clip than in the slow one (@@N:tthere@@). The difference between the two, scene by scene, is far from 0 (@@N:tpaired@@).

So the tokens of the past *do* contain what you need to keep track of this ball, sliver or no sliver. For our small predictor, the poor last look isn't the obstacle. What it was asked for is.

The third predictor gets the same answers as the second, but its pasts come from other clips. It can only learn where balls are on average, and that isn't enough: @@N:tshuffled@@.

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
### Exercise - implement `TubeletEmbedding`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

The input is `[n, frames, 3, H, W]`; the output is `[n, tokens, d_model]`, ordered by time slice, then row, then column. A single 3D convolution does the job, if you choose its kernel and its stride well.

<details><summary>Hint</summary>

`nn.Conv3d` expects the channels before the time axis, so permute the input first. Afterwards `flatten(2)` merges time, height and width in the order we want.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class TubeletEmbedding(nn.Module):
#     def __init__(self, d_model: int, tubelet: tuple[int, int, int] = (2, 4, 4)):
#         super().__init__()
#         raise NotImplementedError()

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
### Exercise - implement `sample_tube_mask`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

A tube mask is a mask in space, repeated through time. `utils.expand_tube_mask` does the repeating, and you draw the spatial part: a boolean `[height, width]` tensor that is true where a token is hidden.

Keep adding rectangles at random places until at least `mask_ratio` of the grid is covered. Heights and widths are random too, from 2 up to half the grid. Skip a rectangle that would leave nothing visible. Use `generator` for every random number, so that a run can be repeated.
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
# END SOLUTION


# HIDE
if MAIN:
    tests.test_sample_tube_mask(sample_tube_mask)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `VideoEncoder`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

The encoder embeds the clip, adds a position code to every token (`utils.sincos_3d(grid, d_model)`, fixed, so register it as a buffer), and runs `depth` transformer blocks (`utils.Block(d_model, heads)`) and a final layer norm.

With `visible_idx=None` it returns all tokens. With indices, it returns those tokens only, and the pixels of the others must have no influence on them. You've seen in Part 3 when they have to go.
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
        self.embed = TubeletEmbedding(d_model, tubelet)
        self.register_buffer("pos", utils.sincos_3d(grid, d_model), persistent=False)
        self.blocks = nn.ModuleList(utils.Block(d_model, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, videos: Tensor, visible_idx: Tensor | None = None) -> Tensor:
        x = self.embed(videos) + self.pos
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
### Exercise (no code) - what does shrinking buy?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Suppose the encoder gives clip $i$ the token $z_i = c + s\,u_i$. The vector $c$ is the same for all clips, $u_i$ differs from clip to clip (each feature with a standard deviation of about 1), and $s$ says how strongly the token depends on the clip. The predictor is lazy: it outputs the best constant, whatever the clip.

Now let the encoder shrink $s$ towards 0.

1. With the `"layer"` target, what happens to the loss on the way?
2. With the `"batch"` target, what happens to it while $s$ is much larger than 0.001? And when $s$ is much smaller?
3. Someone says: "the batch target always has a variance of 1, so it rules collapse out." Are they right?

<details><summary>Answer</summary>

1. The normalised token is close to the normalised $c$, plus a part that varies between clips and is proportional to $s$. The lazy predictor's error is that varying part, so the loss falls along with $s$, all the way to 0. **Every bit of shrinking is rewarded.**
2. The target is $\dfrac{s\,(u_i - \bar u)}{s\,\text{std}(u) + 0.001}$. While $s \gg 0.001$ the $s$ almost cancels (at $s = 0.1$ the target is 1% smaller than at $s = 1$), so **shrinking earns next to nothing**. Once $s \ll 0.001$ the constant in the denominator takes over, the target is about $1000\,s\,(u_i - \bar u)$, and the loss falls to 0.
3. No. Its variance is close to 1 only as long as the features vary much more than 0.001, and it never quite gets there. An encoder that gives every clip exactly the same token has a loss of 0 with either target.
   What the batch target changes is the way there: it's an almost flat plain with a cliff at the far end, where the layer norm offers a slope that leads straight down. This calculation is about one lazy predictor and one way to shrink. Whether a real training run goes there is something we have to look at.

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:shrink@@</pre>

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
- `loss(videos, mask)`, where `mask` is a flat boolean `[tokens]`, true where hidden, and the same for the whole batch. The context encoder sees the visible tokens, the target encoder sees the *whole* clip, and the predictor's output is compared with the target encoder's tokens at the hidden places. The target is normalised first, as `target_norm` says (`"layer"` or `"batch"`, with the 0.001 from above).
- `after_step()` moves the target encoder a little towards the context encoder. That's `update_target_encoder(online, target, ema_decay)`, which you wrote in [14.1].
- `features(videos)` returns the target encoder's tokens for a whole clip.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from chapter14_jepa_world_models.exercises.part1_ijepa_from_scratch.solutions import update_target_encoder


# EXERCISE
# class SmallVJEPA(nn.Module):
#     def __init__(self, grid: tuple[int, int, int], d_model: int = 96, depth: int = 3, heads: int = 4, momentum: float = 0.99, target_norm: str = "batch"):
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
    def __init__(self, grid: tuple[int, int, int], d_model: int = 96, depth: int = 3, heads: int = 4, momentum: float = 0.99, target_norm: str = "batch"):
        super().__init__()
        self.grid, self.momentum, self.target_norm = grid, momentum, target_norm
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
                target = (z - z.mean(0)) / (z.std(0) + 1e-3)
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

One number separates them: the loss of the **lazy predictor** from your derivation, which gives the same answer for every clip. The best such answer, for the mean absolute difference, is the median over the clips, taken separately for each place and feature. (We'll take the medians of the test clips themselves. That's a small head start for the lazy predictor, which no real predictor gets.)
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

Train a `SmallVJEPA((8, 8, 8), target_norm=...)` for 2000 steps, once with the `"layer"` target and once with the `"batch"` target. Use 64 new clips and one new tube mask per step, AdamW with a learning rate of 0.001 (and a one-cycle schedule, as in `train_predictor`), clip the gradient's norm at 1, and don't forget `after_step`.

Every 100 steps, take a fixed batch of 256 test clips and a fixed mask, and write down three numbers in `curves[target_norm]`, a list of `(step, loss, lazy_loss, spread)`:

- `loss`: the model's loss on the test clips;
- `lazy_loss`: what the loss would be if the predictor gave the best constant answer;
- `spread`: how much the target encoder's tokens differ between clips, *before* they're normalised (the standard deviation over the clips, averaged over places and features).

Then plot `loss` and `lazy_loss` for both runs in one panel, and `spread` in a second one.

**Make a prediction first:** which of the two runs will end with the lower loss? And will either of them beat its own lazy predictor?

<details><summary>Hint 1 - the target</summary>

You need the normalised target for the lazy loss, and `loss` computes it inside. Move that computation into a small function that both can use, or repeat the two lines.

</details>

<details><summary>Hint 2 - the lazy loss</summary>

With `target` of shape `[clips, masked tokens, d]`, the best constant answer is `target.median(0).values`.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# curves = {"layer": [], "batch": []}
# # YOUR CODE HERE - train both models, measure every 100 steps, and draw the two panels
# END EXERCISE
# SOLUTION
@t.no_grad()
def measure(model: SmallVJEPA, videos: Tensor, mask: Tensor) -> tuple[float, float, float]:
    """The model's loss, the loss of the best constant answer, and the spread of the raw targets over the clips."""
    z = model.target_encoder(videos)[:, mask]
    target = F.layer_norm(z, z.shape[-1:]) if model.target_norm == "layer" else (z - z.mean(0)) / (z.std(0) + 1e-3)
    lazy_loss = (target - target.median(0).values).abs().mean()
    return model.loss(videos, mask).item(), lazy_loss.item(), z.std(0).mean().item()


curves, steps = {"layer": [], "batch": []}, 2000
test_clips = bouncing_clips(256, t.Generator(device).manual_seed(99))
test_mask = tube_mask(t.Generator().manual_seed(99)).to(device)
for target_norm, curve in curves.items():
    t.manual_seed(0)
    model = SmallVJEPA((8, 8, 8), target_norm=target_norm).to(device)
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = t.optim.AdamW(trained, lr=1e-3, weight_decay=0.04)
    scheduler = t.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=steps, pct_start=0.1)
    clip_rng, mask_rng = t.Generator(device).manual_seed(0), t.Generator().manual_seed(0)
    for step in tqdm(range(steps + 1), desc=target_norm):
        if step % 100 == 0:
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

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
for (target_norm, curve), color in zip(curves.items(), ["#d1495b", "#1b6ca8"]):
    step, loss, lazy_loss, spread = zip(*curve)
    left.plot(step, loss, color=color, label=f"{target_norm} target: the model")
    left.plot(step, lazy_loss, ":", color=color, label=f"{target_norm} target: the lazy predictor")
    right.plot(step, spread, color=color, label=f"{target_norm} target")
left.set(xlabel="training step", ylabel="loss on test clips", ylim=(0, None), title="How well is the target predicted?")
right.set(xlabel="training step", ylabel="spread between clips", ylim=(0, None), title="How different are the clips to the target encoder?")
left.legend(fontsize=8)
right.legend(fontsize=8)
plt.show()
# END SOLUTION
for target_norm, curve in curves.items():
    step, loss, lazy_loss, spread = curve[-1]
    print(f"{target_norm:5s} target, step {step}: loss {loss:.3f}, lazy predictor {lazy_loss:.3f}, the model's loss is {loss / max(lazy_loss, 1e-9):.2f} times the lazy one, spread {spread:.4f}")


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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">@@OUT:training@@</pre>

</details>

##### Question - what do the two loss curves tell you?

<details><summary>Answer</summary>

**The layer target's loss falls to almost nothing, and that's the bad run.** Its lazy predictor starts out near zero already: to the target encoder all clips look nearly the same, and during training they become more alike still (the spread falls to @@N:layerspread@@). At the end the model is *worse* than a constant answer. It has learned to say the same thing about every clip, while its loss curve looked better and better.

**The batch target's loss ends far higher, and that's the run in which something happens.** For the first few hundred steps the spread falls here too, so nothing in this target forbids it. Then it turns around and grows. The loss goes *up* while that happens, because targets that differ between clips are harder to predict. At the end the model beats the lazy predictor (@@N:batchratio@@ of its loss). It isn't much, but no constant answer can do that: the model must be using what it sees in the visible tokens.

So a loss can only be read next to the loss of a predictor that knows nothing. And these three numbers say *whether* the model tells clips apart, not *what* it has learned about them, such as the ball's speed. For that you'd need a probe on held-out clips.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- V-JEPA hides tubes that go through the whole clip, so that no hidden patch can be copied from a neighbouring frame.
- When the target comes from the model itself, a falling loss can mean a better predictor or an easier target. Compare it with the best constant answer, and watch how much the targets differ between clips.
- Normalising each token over its features leaves the way into collapse open. In our small runs, standardising each feature over the batch didn't stop the first steps on that way, but the model came back.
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
**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {"Q1": ""}


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The key is in the next cell, with your score. If you haven't answered yet, answer first.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz

quiz = Quiz({"Q1": Interval("d", points=2)})
quiz.score(my_answers)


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

@@N:learned@@

## What this lesson doesn't show

- **One ball in front of a flat background.** We chose the world so that we'd know the truth in every frame. In real videos there are many objects, shadows, and a camera that moves. V-JEPA 2 learned from real videos, and it may treat a person who walks behind a car differently from a disc that slips behind a gray bar.
- **Eight frames of hiding.** The ball is out of sight for half a second at most, at the 16 frames a second you might play these clips at. Nothing here says what the model remembers over longer times, or from a clip of 64 frames.
- **We looked for a ball at a place.** Our detectors ask every token whether the ball is *there*. The model could store "the ball is at 0.6" in a form that isn't tied to a place, or write it down in a way that a difference of means doesn't find. All we can say is that the obvious place is empty.
- **Our small predictor isn't V-JEPA 2's.** Part 4 shows what the frozen tokens of the past allow a predictor to learn, on one kind of clip. It doesn't show why the released predictor turned out the way it did: that one was trained on other videos, with other masks, together with its encoder.
- **We didn't take the model apart.** We changed the clips and the training targets, never the network. Which attention heads carry the ball into the future is an open question.

## Further research

- **Does it come out again?** Let the ball pass behind a narrow bar and cut the future while it's hidden. Does the predictor bring it back on the other side? Run the control first: a ball that passes *in front of* the narrow bar. In our own attempts that one got lost near the far edge of the bar too, and then a missing hidden ball tells you nothing.
- **Real occlusions.** Film a ball rolling behind a book, once slowly and once fast, and cut the clips so that their endings match. How closely can you match two real clips? What do you do about the frames that aren't identical?
- **Surprise.** Garrido et al. (2025) show V-JEPA pairs of videos, one of them physically impossible, and measure how far its prediction is from what happens next. A model without a trace of the hidden ball can still pass such a test. How?
- **Find the speedometer.** The predictor needs the speed of the ball. Patch the encoder's tokens of the slow clip into the fast clip, one time slice at a time, and see when the predicted ball changes its speed. ([1.4.1] introduces activation patching.)

## Reading

- Bardes et al., [*Revisiting Feature Prediction for Learning Visual Representations from Video*](https://arxiv.org/abs/2404.08471) (2024): V-JEPA. Section 3 has the masks and the loss you built in Part 5, and the qualitative figures show the predictor's output decoded into pixels.
- Assran et al., [*V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*](https://arxiv.org/abs/2506.09985) (2025): the model you've been asking. Its second half adds a robot's actions to the predictor, which is where [14.3](../part3_action_conditioned_planning/14.3_Action-Conditioned_World_Models_and_Latent_Planning_exercises.ipynb) picks up.
- Garrido et al., [*Intuitive physics understanding emerges from self-supervised pretraining on natural videos*](https://arxiv.org/abs/2502.11831) (2025): object permanence and other physical expectations in V-JEPA, measured by surprise.
- Tong et al., [*VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training*](https://arxiv.org/abs/2203.12602) (2022): the same kind of mask, with pixels as the target.
- Zhao et al., [*VideoPrism: A Foundational Visual Encoder for Video Understanding*](https://arxiv.org/abs/2402.13217) (2024): a third way to train a video encoder, on videos with text and then on masked videos. If you'd like to put it to the test of Part 2, you'll need its JAX release.
'''
