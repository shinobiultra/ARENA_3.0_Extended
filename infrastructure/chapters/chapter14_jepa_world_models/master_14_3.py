# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "A world you can act on", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "An action-conditioned predictor", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Imagine, score and search", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "What is actually controllable?", "icon": "4-circle-fill", "subtitle": "(10%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(13%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(7%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [14.3] Action-Conditioned World Models and Latent Planning
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-14-3.png" width="350">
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
Take a picture of a two-jointed arm, and a second picture of the same arm bent differently. Nobody tells the computer *how* to get from one to the other.
It has a frozen video model that has never seen this arm, a small predictor we train on a few thousand frames of the arm moving at random, and a search that asks one question again and again:
*if I did these actions, would the picture end up looking like the goal?*

That is enough. Given a goal picture, the planner we build here brings every joint to within 0.15 radians of the goal in 71% of 120 held-out problems, where the blob in the goal picture sits somewhere other than where the blob is now.
The same planner on a predictor trained with shuffled actions succeeds in 1%, and random actions in 3%. Part 3 ends with a figure that puts the two planners side by side, and a strip of frames in which you can watch one of them reach the drawn goal.

We use a world we can draw ourselves: a two-jointed arm on a 64 x 64 picture, with a grey blob drifting about that the arm can't touch. The encoder is the released **V-JEPA 2**, frozen, as in V-JEPA 2-AC.
The predictor is a small transformer *you* train, with teacher-forced and rollout losses on the frozen encoder's features of the frames. Everything the planner uses was learned from random movement.

In this section you will:

- render a world you control and collect random-action data in it, then encode every frame with a frozen V-JEPA 2;
- train an action-conditioned predictor of the next latent, in the style of V-JEPA 2-AC (teacher-forced L1 plus a rollout loss), beside a twin trained on shuffled actions;
- plan by minimising the distance between an imagined latent and a goal image's latent, with the cross-entropy method, open-loop and in a receding-horizon loop that re-plans from the real arm;
- build the signature figure, *Plan to a picture*: success rate against search budget for four planners on one set of axes, with a filmstrip of a plan that reaches the goal;
- separate what the actions control from what they don't, with probes and action Jacobians.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [14.1] I-JEPA from Scratch, [14.2] V-JEPA and Video World Models, and [2.5] MCTS & AlphaZero.

If the words state, action and rollout are new, [2.1] Intro to RL has them.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A world you can act on

You'll build the world: arm geometry, a step function with an actuator gain, a blob that drifts by itself, random-action data, and the frozen V-JEPA 2 features of every frame.

> ##### Learning Objectives
>
> - Implement forward kinematics and a clipped, gain-scaled joint step
> - Collect random-action trajectories in which one thing is controllable and one is not
> - Encode rendered frames with a frozen video encoder and pool them into cells

### 2️⃣ An action-conditioned predictor

You'll build a transformer that predicts the next frame's latent from the current latent and an action, train it with teacher forcing and a rollout loss, and train a twin whose actions are shuffled.

> ##### Learning Objectives
>
> - Implement an action-conditioned latent predictor that predicts the change of the latent
> - Implement the teacher-forced and rollout terms of the V-JEPA 2-AC loss
> - Compare the trained predictor with one that never saw which action belonged to which transition

### 3️⃣ Imagine, score and search

You'll roll actions out in imagination, score their endings against a goal picture, search for the best with CEM, and close the loop: plan once and run blind, or re-plan from the real arm at every step.

> ##### Learning Objectives
>
> - Implement imagination, a goal cost, elite selection and the cross-entropy method
> - Implement open-loop and receding-horizon control
> - Compare four planners on the same goals, with a paired interval on the difference

### 4️⃣ What is actually controllable?

You'll ask which directions of the latent an action can move, with action Jacobians, and compare them with probes for the arm's joints and for the blob.

> ##### Learning Objectives
>
> - Implement an action Jacobian of a learned predictor and the overlap of a direction with its span
> - Measure how much the latent distance to a goal is made of things the actions can't change

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict what a smaller search budget, a missing loss term, a different horizon and a faster blob do to a planner's success
> - Predict how much of a nuisance direction the actions can reach

### ☆ Bonus

Draw your own goal, read about JEPA-VLA, ACT-JEPA, V-JEPA 2-AC and contrastive world models, and see what this lesson doesn't show.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The exercise tests run on a CPU in seconds. The lesson's own runs need a CUDA GPU: the frozen V-JEPA 2 ViT-L encodes about 14,000 frames, three small predictors train for a couple of minutes each, and the planners run on the GPU.
A full run took about 14 minutes on an NVIDIA RTX 5090 Laptop GPU with a peak of 2.3 GiB of GPU memory, so a GPU with 6 GB should do.
The first run downloads V-JEPA 2 ViT-L (about 1.3 GB), the same weights as in [14.2](../part2_vjepa/14.2_V-JEPA_and_Video_World_Models_exercises.ipynb); if you have run that lesson they are already on your disk. Treat the difficulty ratings and time estimates as relative.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import copy
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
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
from chapter14_jepa_world_models.exercises.part3_action_conditioned_planning import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ A world you can act on
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Planning needs a world where an action has a consequence and something else keeps happening on its own. Ours has both.

The **arm** has a base at the middle of the picture, an upper arm and a forearm. Its state is two joint angles $(\theta_1,\theta_2)$, and an action $a\in[-1,1]^2$ turns each joint by $g\cdot0.3\cdot a$ radians, where $g$ is the *actuator gain*:
1 while we collect data, and something else if we change the real arm later without telling the learned model.

The **blob** is a grey disc that drifts and bounces off the walls of the picture whatever the arm does. It is the nuisance: it changes every picture, it is irrelevant to the goal, and no action can move it. The goal picture will show the blob somewhere else than the current picture does.

Before any learning, you'll write the geometry. With the angle of the upper arm $\theta_1$ measured from the right-pointing x axis, and the forearm turning by a further $\theta_2$ relative to it, the elbow and the hand are
$$e=b+\ell_1(\cos\theta_1,\sin\theta_1),\qquad h=e+\ell_2(\cos(\theta_1+\theta_2),\sin(\theta_1+\theta_2)),$$
with the base $b$ and link lengths $\ell_1,\ell_2$ in `utils`. The picture's y axis points down, so $\theta_1=-\pi/2$ is an arm pointing up.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `forward_kinematics`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```


`forward_kinematics(theta)` takes joint angles `theta` of shape `(..., 2)` and returns the elbow and the hand, each of shape `(..., 2)`, in the unit square of the picture. Use `utils.BASE`, `utils.LINK1` and `utils.LINK2`.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def forward_kinematics(theta: Tensor) -> tuple[Tensor, Tensor]:
    """Elbow and hand positions (each [..., 2]) of an arm with joint angles `theta` [..., 2]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    th1, th2 = theta[..., 0], theta[..., 1]
    base = t.tensor(utils.BASE, dtype=theta.dtype, device=theta.device)
    elbow = base + utils.LINK1 * t.stack([th1.cos(), th1.sin()], -1)
    hand = elbow + utils.LINK2 * t.stack([(th1 + th2).cos(), (th1 + th2).sin()], -1)
    return elbow, hand
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_forward_kinematics(forward_kinematics)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The forearm's direction is `theta1 + theta2`, not `theta2`: the second joint turns relative to the first link.

</details>

<details><summary>Expected output</summary>

`All tests in `test_forward_kinematics` passed!` The test has two hand-worked poses: both links along +x, and the upper arm straight up with the forearm bent to its right.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `arm_step`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```


`arm_step(theta, action, gain=1.0)` moves each joint by `gain * utils.MAX_STEP * action`, with the action first clipped to $[-1,1]$, and then keeps the angles inside their limits with `utils.clip_theta`. It returns the new `theta`, same shape as the input.
The gain belongs to the real arm: the learned model will never see it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def arm_step(theta: Tensor, action: Tensor, gain: float = 1.0) -> Tensor:
    """The arm's joint angles after one step of `action` [..., 2] at actuator gain `gain`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return utils.clip_theta(theta + gain * utils.MAX_STEP * action.clamp(-1, 1))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_arm_step(arm_step)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Clip the action, scale it, add it, then clip the angle. Do the two clips in that order: a large action is first a unit action, then a motion.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the data. A learned model of "what an action does" needs to see actions do things, so we move the arm *randomly*: every step, both joints get an independent uniform action in $[-1,1]$.
The blob drifts at the same time, and we store it too, but only as a label we will use later. The arm and blob start at random places.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `collect_rollouts`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```


`collect_rollouts(n, steps, seed, drift=1.0, gain=1.0)` returns a dict of `n` trajectories of `steps` steps: `theta` `[n, steps + 1, 2]`, `blob` `[n, steps + 1, 2]` and `act` `[n, steps, 2]`.

Use a `torch.Generator` seeded with `seed` for everything random. Draw the starting arm with `utils.random_theta`, the starting blob and its velocity with `utils.random_blob(n, generator, speed=drift)`, and uniform actions in $[-1,1]$ for each step.
Step the arm with `arm_step` and the blob with `utils.drift_blob`.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def collect_rollouts(n: int, steps: int, seed: int, drift: float = 1.0, gain: float = 1.0) -> dict[str, Tensor]:
    """Random-action trajectories of the arm, with the blob drifting alongside."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    g = t.Generator().manual_seed(seed)
    theta = utils.random_theta(n, g)
    blob, vel = utils.random_blob(n, g, speed=drift)
    thetas, blobs, acts = [theta], [blob], []
    for _ in range(steps):
        action = t.rand(n, 2, generator=g) * 2 - 1
        theta = arm_step(theta, action, gain)
        blob, vel = utils.drift_blob(blob, vel)
        thetas.append(theta)
        blobs.append(blob)
        acts.append(action)
    return {"theta": t.stack(thetas, 1), "blob": t.stack(blobs, 1), "act": t.stack(acts, 1)}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_collect_rollouts(collect_rollouts)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Draw the starting pose and blob first, in the order the description gives, then loop over steps drawing one action tensor per step. The blob does not use the action at all.

</details>

<details><summary>Help - why a different gain must not change the blob</summary>

Both runs draw the same random numbers in the same order. The gain only scales how far the arm moves, and the blob's drift never looks at it, so the blob trajectories of the two runs are identical. If your test fails here, check that you draw nothing random inside `arm_step`.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Let's look at the world. Here is one random trajectory, rendered at the size the lesson uses. The arm moves with the actions; the blob drifts on its own.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def render_state(theta: Tensor, blob: Tensor, size: int = 64) -> Tensor:
    """Draw the arm at `theta` [n, 2] over the blob at `blob` [n, 2]: [n, 3, size, size] pictures."""
    elbow, hand = forward_kinematics(theta)
    return utils.render_arm(elbow, hand, blob, size)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

demo = collect_rollouts(1, 7, seed=0)
frames = render_state(demo["theta"][0], demo["blob"][0])
fig, axes = plt.subplots(1, 8, figsize=(13, 1.9))
for i, ax in enumerate(axes):
    utils.show_frames(ax, frames[i])
    ax.set_title(f"step {i}", fontsize=9)
fig.suptitle("One random trajectory: the arm responds to the actions, the grey blob drifts by itself", fontsize=10)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/random_trajectory.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Encoding the frames with a frozen V-JEPA 2

The encoder is the released **V-JEPA 2** ViT-L from [14.2](../part2_vjepa/14.2_V-JEPA_and_Video_World_Models_exercises.ipynb), frozen: we never train it.
It takes video, and our frames are single pictures, so we do what V-JEPA 2-AC does with a single frame: repeat it once, because the model embeds *pairs* of frames as one tubelet. One 256 x 256 picture becomes $16\times16=256$ tokens of width 1024.

That is 262,144 numbers per frame, a lot to predict. We average the token grid into $4\times4$ cells, so a frame becomes 16 cells of width 1024, and layer-normalise each cell, as V-JEPA 2-AC normalises its targets.
The pooled grid keeps *where* things are (which cell) and *what* is there (the width), and our predictor will work on those 16 cells.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `encode_frames`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```


`encode_frames(encode, frames, mean, std, device, dtype, batch_size)` takes `frames` `[n, 3, 64, 64]` in $[0,1]$ and returns float32 latents `[n, 16, width]`. In batches, under `torch.no_grad()`:

1. resize the batch to 256 x 256 (bilinear, `align_corners=False`);
2. normalise with `mean` and `std` (per-channel tuples);
3. repeat the picture along a new frame axis to make a two-frame clip `[b, 2, 3, 256, 256]`;
4. call `encode`, which returns `[b, 256, width]` tokens in row-major order of a 16 x 16 grid;
5. average over 4 x 4 blocks of the grid to get 4 x 4 cells (row-major again), then layer-normalise each cell over its width (`F.layer_norm`, no learned scale).
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def encode_frames(encode, frames: Tensor, mean: tuple, std: tuple, device="cpu", dtype=t.float32, batch_size: int = 96) -> Tensor:
    """Frozen-encoder latents [n, 16, width] of pictures `frames` [n, 3, 64, 64] in [0, 1]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mean_t = t.tensor(mean, device=device, dtype=dtype).view(1, 3, 1, 1)
    std_t = t.tensor(std, device=device, dtype=dtype).view(1, 3, 1, 1)
    out = []
    with t.no_grad():
        for i in range(0, len(frames), batch_size):
            batch = F.interpolate(frames[i : i + batch_size].to(device=device, dtype=dtype), size=256, mode="bilinear", align_corners=False)
            clip = ((batch - mean_t) / std_t)[:, None].expand(-1, 2, -1, -1, -1)
            tokens = encode(clip).float()
            grid = tokens.reshape(len(batch), 16, 16, -1).permute(0, 3, 1, 2)
            cells = F.adaptive_avg_pool2d(grid, 4).flatten(2).transpose(1, 2)
            out.append(F.layer_norm(cells, cells.shape[-1:]).cpu())
    return t.cat(out)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_encode_frames(encode_frames)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`tokens.reshape(b, 16, 16, width)`, then `F.adaptive_avg_pool2d` wants the width as the channel axis: permute to `[b, width, 16, 16]`, pool to 4 x 4, flatten the two grid axes and put the width last again.

</details>

<details><summary>Expected output</summary>

`All tests in `test_encode_frames` passed!` The test uses a stand-in encoder whose first channel is the mean of each 16 x 16 pixel patch, so a missing repeat, a wrong cell order or a missing layer norm fails.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now collect the data and encode it. This is the heavy cell of Part 1: it loads the released V-JEPA 2 to the GPU, renders and encodes 1500 training trajectories of 8 steps (13,500 frames) and a separate set of 200 for testing.
We keep the frames' latents on the GPU in half precision, and cast to float32 for training.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_TRAIN, N_TEST, EPISODE_STEPS = 1500, 200, 8
vjepa2 = utils.load_vjepa2(device)
encoder = utils.vjepa2_encoder(vjepa2)


def latent_of(theta: Tensor, blob: Tensor) -> Tensor:
    """Frozen-V-JEPA-2 latents [n, 16, 1024] (on the GPU, float32) of the arm at `theta` over the blob at `blob`."""
    z = encode_frames(encoder, render_state(theta, blob), utils.IMAGENET_MEAN, utils.IMAGENET_STD, device=device, dtype=t.float16)
    return z.to(device)


def encode_dataset(data: dict[str, Tensor]) -> Tensor:
    n, steps1 = data["theta"].shape[:2]
    return latent_of(data["theta"].flatten(0, 1), data["blob"].flatten(0, 1)).reshape(n, steps1, 16, -1)


start = time.perf_counter()
train_data = collect_rollouts(N_TRAIN, EPISODE_STEPS, seed=0)
test_data = collect_rollouts(N_TEST, EPISODE_STEPS, seed=1)
z_train, z_test = encode_dataset(train_data).half(), encode_dataset(test_data).half()
print(f"encoded {z_train.shape[0] * z_train.shape[1] + z_test.shape[0] * z_test.shape[1]} frames into latents of shape {tuple(z_train.shape[2:])} in {time.perf_counter() - start:.0f} s")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">encoded 15300 frames into latents of shape (16, 1024) in 105 s</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- The world has one thing the actions control (two joint angles) and one thing they don't (the blob), and the blob is in every picture.
- A single picture becomes 16 cells of width 1024 by repeating it into a two-frame clip, running the frozen V-JEPA 2 and pooling its token grid.
- The learned model will see only these latents and the actions. It never sees the joint angles or the blob position, and it never sees the gain.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ An action-conditioned predictor
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The predictor answers: *given the latent of this frame and an action, what is the latent of the next frame?* We build it the way V-JEPA 2-AC does, at a small scale:

- the 16 cells of the frame are 16 tokens, projected from width 1024 to a model width of 256 and given a learned position each;
- the action (two numbers) goes through a small MLP and becomes a 17th token, placed first;
- a few transformer blocks let every cell look at the action token and at the other cells;
- the output cells are projected back to width 1024, and we add them to the input latent: **the predictor predicts the change** of each cell, not the cell.

Predicting the change matters: most of a frame's latent stays the same from one step to the next, so a model that starts from "nothing changes" only has to learn what an action *does*.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ACPredictor`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```


Complete `ACPredictor.forward(z, a)`, with `z` of shape `[batch, 16, width]` and `a` of shape `[batch, 2]`. The layers are already built in `__init__`.
Embed the cells (`self.inp`) and add their positions (`self.pos`); embed the action with `self.action` and put it in front as an extra token; run `self.blocks` and `self.norm`; drop the action token again; and return `z + self.out(h)`.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class ACPredictor(nn.Module):
    """Predicts the next frame's latent cells from the current ones and an action."""

    def __init__(self, width: int = 1024, d_model: int = 256, depth: int = 3, heads: int = 4, cells: int = 16):
        super().__init__()
        self.inp = nn.Linear(width, d_model)
        self.pos = nn.Parameter(t.randn(1, cells, d_model) * 0.02)
        self.action = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, 0.0, batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, width)

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        h = self.inp(z) + self.pos
        h = t.cat([self.action(a)[:, None], h], dim=1)
        h = self.norm(self.blocks(h))[:, 1:]
        return z + self.out(h)
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_ac_predictor(ACPredictor)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`t.cat([action_token, cells], dim=1)` puts the action first, so `h[:, 1:]` removes it afterwards. The residual connection is `z + ...`, with `z` the *input* latent.

</details>

<details><summary>Expected output</summary>

`All tests in `test_ac_predictor` passed!` The test checks the output shape, that flipping the action changes the output, that zeroing the output layer returns the input unchanged (the residual), and that samples in a batch do not mix.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two losses, as in V-JEPA 2-AC

Training on one-step predictions alone, the predictor is always handed the *true* latent as input (**teacher forcing**). Planning feeds it its *own* output, over several steps, and a one-step model's small errors compound.
V-JEPA 2-AC adds a **rollout** term: start from the true latent of the first frame, apply the actions in order, feed each prediction into the next step, and compare every step's prediction with the true latent.
Both terms use the L1 distance, the same norm V-JEPA's own loss uses.

With a window of frames $z_0,\dots,z_R$ and actions $a_0,\dots,a_{R-1}$:
$$\mathcal L=\frac1R\sum_{k<R}\big\|f(z_k,a_k)-z_{k+1}\big\|_1+\frac1R\sum_{k<R}\big\|\hat z_{k+1}-z_{k+1}\big\|_1,\qquad \hat z_{k+1}=f(\hat z_k,a_k),\ \hat z_0=z_0.$$
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ac_loss`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```


`ac_loss(model, z, act, use_rollout=True)` takes a batch of windows: `z` `[batch, R + 1, 16, width]` and `act` `[batch, R, 2]`.
Return the teacher-forced L1 (the mean over the $R$ steps of the L1 between `model(z[:, k], act[:, k])` and `z[:, k + 1]`) plus, if `use_rollout`, the rollout L1 above. `F.l1_loss` takes the mean over every element.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ac_loss(model: nn.Module, z: Tensor, act: Tensor, use_rollout: bool = True) -> Tensor:
    """V-JEPA 2-AC's two terms on a batch of windows: teacher-forced L1, plus rollout L1 when `use_rollout`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    steps = act.shape[1]
    teacher = sum(F.l1_loss(model(z[:, k], act[:, k]), z[:, k + 1]) for k in range(steps)) / steps
    if not use_rollout:
        return teacher
    z_hat, rollout = z[:, 0], 0.0
    for k in range(steps):
        z_hat = model(z_hat, act[:, k])
        rollout = rollout + F.l1_loss(z_hat, z[:, k + 1])
    return teacher + rollout / steps
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ac_loss(ac_loss)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

In the rollout loop, the variable you feed to the model must be the model's own previous output (`z_hat`), never `z[:, k]`. Otherwise it is the teacher-forced term twice.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now train. Each training step samples a batch of 128 windows of 3 actions from random places in random trajectories, and takes an AdamW step. We train three predictors on the same latents:

- **learned**: the loss above, with the true action for every transition;
- **shuffled actions**: the same network, data, targets, loss and steps, but the action of every transition is replaced by the action of a random *other* transition. It has everything except the one thing an action-conditioned model is for;
- the Held-out Quiz trains a fourth, without the rollout term, later.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def train_predictor(z: Tensor, act: Tensor, steps: int = 4000, use_rollout: bool = True, shuffle_actions: bool = False, seed: int = 0, window: int = 3, batch_size: int = 128, lr: float = 3e-4) -> ACPredictor:
    """Train an ACPredictor on windows of the latents `z` [n, T+1, 16, 1024] (GPU) and actions `act` [n, T, 2]."""
    t.manual_seed(seed)
    model = ACPredictor().to(device)
    opt = t.optim.AdamW(model.parameters(), lr, weight_decay=0.01)
    sched = t.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    n, horizon = act.shape[:2]
    act = act.to(device)
    if shuffle_actions:
        order = t.randperm(n * horizon, generator=t.Generator().manual_seed(seed)).to(device)
        act = act.flatten(0, 1)[order].reshape(n, horizon, 2)
    generator = t.Generator(device=device).manual_seed(seed)
    steps_iter = tqdm(range(steps), desc="training", leave=False)
    for _ in steps_iter:
        rows = t.randint(0, n, (batch_size,), device=device, generator=generator)
        starts = t.randint(0, horizon - window + 1, (batch_size,), device=device, generator=generator)
        idx = starts[:, None] + t.arange(window + 1, device=device)
        loss = ac_loss(model, z[rows[:, None], idx].float(), act[rows[:, None], idx[:, :-1]], use_rollout)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        steps_iter.set_postfix(loss=f"{loss.item():.3f}")
    return model.eval()


start = time.perf_counter()
model = train_predictor(z_train, train_data["act"])
print(f"learned predictor trained in {time.perf_counter() - start:.0f} s")
start = time.perf_counter()
model_shuffled = train_predictor(z_train, train_data["act"], shuffle_actions=True)
print(f"shuffled-action predictor trained in {time.perf_counter() - start:.0f} s")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">learned predictor trained in 162 s
shuffled-action predictor trained in 171 s</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Before planning with it, check what it learned, on the 200 held-out trajectories. **Does the action matter to the prediction?** For each held-out transition we measure the one-step L1 error of four predictions of the next latent:

- *copy*: predict that nothing changes;
- the learned predictor with the **true** action;
- the learned predictor with the action of a **different** transition;
- the shuffled-action predictor with its true action.

A model that has learned what actions do should beat copy with the true action, and lose its advantage with a wrong one.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

@t.no_grad()
def one_step_errors(m: ACPredictor, z: Tensor, act: Tensor, wrong_action: bool = False) -> float:
    zc, zn, a = z[:, :-1].flatten(0, 1).float(), z[:, 1:].flatten(0, 1).float(), act.flatten(0, 1).to(device)
    if wrong_action:
        a = a[t.randperm(len(a), generator=t.Generator().manual_seed(0)).to(device)]
    return float(F.l1_loss(m(zc, a), zn))


copy_error = float(F.l1_loss(z_test[:, :-1].float(), z_test[:, 1:].float()))
step_rows = {
    "copy the current latent": copy_error,
    "learned, true action": one_step_errors(model, z_test, test_data["act"]),
    "learned, another transition's action": one_step_errors(model, z_test, test_data["act"], wrong_action=True),
    "shuffled-action predictor": one_step_errors(model_shuffled, z_test, test_data["act"]),
}
for name, value in step_rows.items():
    print(f"{name:<38} held-out one-step L1: {value:.4f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">copy the current latent                held-out one-step L1: 0.2110
learned, true action                   held-out one-step L1: 0.1631
learned, another transition's action   held-out one-step L1: 0.2025
shuffled-action predictor              held-out one-step L1: 0.1864</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Copying the current latent gives a one-step L1 of 0.211: most of a frame's cells don't change between steps. The learned predictor with the true action brings the error to 0.163.
Given the action of a *different* transition it is back at 0.203, almost the copy baseline, so the gain came from knowing which action was taken, not from the network alone.
The shuffled-action twin ends at 0.186. With no usable action it learned the *average* change (the arm moves a little in some direction), which is better than copying and worse than a model that knows the action.
This is a one-step score. Planning feeds the model its own output over several steps, and compounds the gap.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- The predictor works on 16 pooled cells plus an action token and predicts the *change* of each cell.
- V-JEPA 2-AC's loss has two terms: teacher-forced one-step L1, and a rollout L1 that feeds the model its own output.
- The control that matters is not a weaker model but the same model with the actions detached from their transitions: it has all the capacity and none of the causal information.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Imagine, score and search
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A planner needs three things: a way to **imagine** what a sequence of actions would do, a way to **score** an imagined ending, and a way to **search** for sequences that score well.

*Imagine* is the predictor applied $H$ times, feeding its output back. *Score* is the L1 distance between the imagined last latent and the latent of the goal picture, as in V-JEPA 2-AC.
*Search* is the **cross-entropy method** (CEM), which needs no gradients: draw many candidate action sequences from a Gaussian, imagine and score them all, keep the best few (the *elites*), refit the Gaussian to the elites, and repeat.

We plan in batches: `B` problems at once, each with `N` candidate sequences of `H` actions, so `actions` has shape `[B, N, H, 2]` and a latent of one problem has shape `[16, 1024]`.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `imagine`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```


`imagine(model, z0, actions)` takes the starting latents `z0` `[B, ...]` and candidate actions `[B, N, H, 2]`, and returns the latent after the last action of every candidate, `[B, N, ...]`. Every candidate of problem `b` starts from `z0[b]`.
Apply the model $H$ times, feeding each output into the next step.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def imagine(model: nn.Module, z0: Tensor, actions: Tensor) -> Tensor:
    """Latents [B, N, ...] reached by applying the candidate `actions` [B, N, H, 2] from `z0` [B, ...]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    B, N, H = actions.shape[:3]
    z = z0[:, None].expand(B, N, *z0.shape[1:]).reshape(B * N, *z0.shape[1:])
    flat = actions.reshape(B * N, H, -1)
    for h in range(H):
        z = model(z, flat[:, h])
    return z.reshape(B, N, *z0.shape[1:])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_imagine(imagine)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Fold the `B` and `N` axes into one batch axis so the model sees ordinary batches, loop over the horizon, and unfold at the end.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `goal_cost`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```


`goal_cost(z_pred, z_goal)` takes imagined latents `[B, N, ...]` and goal latents `[B, ...]` and returns one cost per candidate, `[B, N]`: the mean absolute difference over all the cell and feature axes.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def goal_cost(z_pred: Tensor, z_goal: Tensor) -> Tensor:
    """L1 distance [B, N] between each imagined latent and the goal latent of its problem."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (z_pred - z_goal[:, None]).abs().flatten(2).mean(-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_goal_cost(goal_cost)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`z_goal[:, None]` gives the goal an `N` axis of size 1 that broadcasts against the candidates. Flatten everything after the candidate axis and take the mean.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `select_elites`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```


`select_elites(actions, cost, k)` returns the `k` candidates with the lowest cost of each problem: `actions` `[B, N, H, 2]`, `cost` `[B, N]`, result `[B, k, H, 2]`.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def select_elites(actions: Tensor, cost: Tensor, k: int) -> Tensor:
    """The `k` cheapest candidate action sequences of each problem: [B, k, H, 2]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    idx = cost.topk(k, dim=1, largest=False).indices
    return t.gather(actions, 1, idx[:, :, None, None].expand(-1, -1, *actions.shape[2:]))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_select_elites(select_elites)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`topk(..., largest=False)` gives the indices of the smallest costs. `t.gather` along dimension 1 needs an index tensor with the same number of dimensions as `actions`.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `cem_plan`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```


`cem_plan(model, z0, z_goal, horizon, iterations, n_samples, n_elites, generator)` returns a plan `[B, horizon, 2]`.

Start with mean 0 and standard deviation 0.6 for every action of every problem.
In each of `iterations` rounds: draw `n_samples` candidates `mean + std * noise` (noise from `torch.randn(..., generator=generator, device=z0.device)`), **clip them to $[-1,1]$**, imagine and score them, keep the `n_elites` best, and set the new mean and std to the elites' mean and std (add 0.05 to the std so the search never freezes).
Return the final mean.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def cem_plan(model: nn.Module, z0: Tensor, z_goal: Tensor, horizon: int, iterations: int, n_samples: int, n_elites: int, generator: t.Generator) -> Tensor:
    """The cross-entropy method: the mean action sequence [B, horizon, 2] after `iterations` rounds of sample, score, keep the best."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    B = z0.shape[0]
    mean = t.zeros(B, horizon, 2, device=z0.device)
    std = t.full((B, horizon, 2), 0.6, device=z0.device)
    with t.no_grad():
        for _ in range(iterations):
            noise = t.randn(B, n_samples, horizon, 2, generator=generator, device=z0.device)
            actions = (mean[:, None] + std[:, None] * noise).clamp(-1, 1)
            cost = goal_cost(imagine(model, z0, actions), z_goal)
            elites = select_elites(actions, cost, n_elites)
            mean, std = elites.mean(1), elites.std(1) + 0.05
    return mean
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_cem_plan(cem_plan)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Score the *clipped* candidates: what you imagine must be what you would execute. After the loop, `mean` is the plan.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Open loop or receding horizon?

A plan is only as good as the model it was made with, and the real arm may differ from the model. There are two ways to use a plan:

- **Open loop**: plan the whole episode once from the first frame, then execute every action without looking again.
- **Receding horizon** (model-predictive control, MPC): at every step, look at the real arm (render it, encode it), plan `H` steps ahead, execute only the *first* action, and plan again.

The receding-horizon planner pays for a fresh encoding and a fresh search at every step. What does it buy?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `run_planner`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```


`run_planner(model, latent, theta0, blob0, vel0, goal_latent, mode, horizon, iterations, n_samples, n_elites, steps, gain, generator)` runs the planner in the **real** world for `steps` steps and returns the arm's joint angles at every step, `[B, steps + 1, 2]` (the first row is `theta0`).

- `latent(theta, blob)` renders and encodes the real arm and blob: the planner's only view of the world.
- `mode="open"`: plan once from the first frame with horizon `steps`, then execute `plan[:, k]` at step `k`.
- `mode="receding"`: at step `k`, plan from the *current* frame with horizon `min(horizon, steps - k)` and execute only the first action.

Step the real arm with `arm_step(theta, action, gain)` (move the action to `theta`'s device) and the blob with `utils.drift_blob`. The goal latent is given.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def run_planner(model, latent, theta0: Tensor, blob0: Tensor, vel0: Tensor, goal_latent: Tensor, mode: str, horizon: int, iterations: int, n_samples: int, n_elites: int, steps: int, gain: float, generator: t.Generator) -> Tensor:
    """Run the planner in the real world: the joint angles [B, steps + 1, 2] it visits."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    theta, blob, vel = theta0.clone(), blob0.clone(), vel0.clone()
    path = [theta]
    if mode == "open":
        plan = cem_plan(model, latent(theta, blob), goal_latent, steps, iterations, n_samples, n_elites, generator)
    for k in range(steps):
        if mode == "receding":
            plan_k = cem_plan(model, latent(theta, blob), goal_latent, min(horizon, steps - k), iterations, n_samples, n_elites, generator)
            action = plan_k[:, 0]
        else:
            action = plan[:, k]
        theta = arm_step(theta, action.to(theta.device), gain)
        blob, vel = utils.drift_blob(blob, vel)
        path.append(theta)
    return t.stack(path, 1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_run_planner(run_planner)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The only difference between the two modes is *when* `cem_plan` is called and *from which latent*: once from the first frame, or every step from the real current frame. The real world always steps with `gain`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_run_planner` passed!` The test world's "latent" is the joint angle itself and the model believes the gain is 1 while the real gain is 0.5: re-planning from the real arm corrects the mistake, and a plan executed blind does not.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A problem set, and a success rate that can't be fooled

We need problems the planner has never seen. Each problem is: a start pose and blob (with the blob's velocity), and a goal picture, which is the arm at a goal pose with the blob in a *different* place.
The goal pose is the start pose plus a random offset of up to 0.8 radians per joint, so every goal can be reached within the 10 steps the arm gets (a step moves a joint by at most 0.3 radians).

**Success** will mean: after 10 steps, *both* joints are within 0.15 radians of the goal joints. That is the true angles in the simulator, which the planner never sees. Before we trust that number, ask what it would wrongly reward.
A planner that does nothing succeeds whenever the goal happens to be near the start.
So we only keep problems whose goal is at least 0.3 radians (twice the tolerance) away in some joint: a do-nothing planner scores exactly zero by construction, and we'll still report it.
A tolerance loose enough would let random wandering succeed, so we'll also show how the success rates of the controls grow with the tolerance.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def make_problems(n: int, seed: int, drift: float = 1.0, min_offset: float = 0.3) -> dict[str, Tensor]:
    """`n` planning problems: a start pose and blob, a goal pose at least `min_offset` away in some joint, and the blob in the goal picture."""
    g = t.Generator().manual_seed(seed)
    theta0 = utils.random_theta(n, g)
    blob0, vel0 = utils.random_blob(n, g, speed=drift)
    goal_blob, _ = utils.random_blob(n, g)
    goal = utils.clip_theta(theta0 + (t.rand(n, 2, generator=g) * 2 - 1) * 0.8)
    for _ in range(100):
        too_close = (goal - theta0).abs().amax(-1) < min_offset
        if not too_close.any():
            break
        redraw = utils.clip_theta(theta0 + (t.rand(n, 2, generator=g) * 2 - 1) * 0.8)
        goal = t.where(too_close[:, None], redraw, goal)
    return {"theta0": theta0, "blob0": blob0, "vel0": vel0, "goal": goal, "goal_blob": goal_blob}


N_EVAL, STEPS, TOLERANCE = 120, 10, 0.15
problems = make_problems(N_EVAL, seed=99)
goal_latent = latent_of(problems["goal"], problems["goal_blob"])


def final_error(path: Tensor, goal: Tensor) -> Tensor:
    """Largest joint error [n] of the last pose of each path [n, steps + 1, 2] from the goal pose [n, 2]."""
    return (path[:, -1] - goal).abs().amax(-1)


def run(m: ACPredictor, mode: str, iterations: int, probs: dict = problems, goal_lat: Tensor = goal_latent, gain: float = 1.0, horizon: int = 4, seed: int = 0, n_samples: int = 48, n_elites: int = 8, steps: int = STEPS) -> Tensor:
    """Run a planner on every problem in `probs`: joint-angle paths [n, STEPS + 1, 2]."""
    generator = t.Generator(device=device).manual_seed(seed)
    path = run_planner(m, latent_of, probs["theta0"], probs["blob0"], probs["vel0"], goal_lat, mode, horizon, iterations, n_samples, n_elites, steps, gain, generator)
    return path.cpu()


def scripted_path(probs: dict, kind: str, gain: float = 1.0, seed: int = 0) -> Tensor:
    """Two controls that never look at a picture: do nothing, or take uniform random actions."""
    g = t.Generator().manual_seed(seed)
    theta, path = probs["theta0"].clone(), [probs["theta0"]]
    for _ in range(STEPS):
        action = t.rand(len(theta), 2, generator=g) * 2 - 1 if kind == "random" else t.zeros_like(theta)
        theta = arm_step(theta, action, gain)
        path.append(theta)
    return t.stack(path, 1)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, resamples: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of a - b over the same problems, with a 95% bootstrap interval from resampling the problems."""
    idx = np.random.default_rng(seed).integers(0, len(a), (resamples, len(a)))
    diffs = (a[idx] - b[idx]).mean(1)
    return float((a - b).mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Prediction: which survives a stronger arm?

Both planners were made with a model that was trained at gain 1. Now we change the *real* arm: its actuators are 30% stronger (gain 1.3), and the model is never told.

**Make a prediction first:** with the search budget fixed at 4 CEM iterations, how will the success rate of the open-loop planner and of the receding-horizon planner change when the gain goes from 1.0 to 1.3? Which one survives?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

RUNS: dict[tuple, Tensor] = {}


def cached(name: str, m: ACPredictor, mode: str, iterations: int, **kwargs) -> Tensor:
    key = (name, mode, iterations, tuple(sorted(kwargs.items())))
    if key not in RUNS:
        RUNS[key] = run(m, mode, iterations, **kwargs)
    return RUNS[key]


start = time.perf_counter()
gain_rows = {}
for gain in (1.0, 1.3):
    for mode in ("open", "receding"):
        path = cached("learned", model, mode, 4, gain=gain)
        gain_rows[(mode, gain)] = (final_error(path, problems["goal"]) < TOLERANCE).float().numpy()
        print(f"{mode:<9} gain {gain}: success {gain_rows[(mode, gain)].mean():.2f}")
print(f"({time.perf_counter() - start:.0f} s)")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">open      gain 1.0: success 0.47
receding  gain 1.0: success 0.71
open      gain 1.3: success 0.19
receding  gain 1.3: success 0.70
(54 s)</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

With the true gain the receding-horizon planner succeeds on 0.71 of the problems and the open-loop planner on 0.47. At gain 1.3 the receding-horizon planner is at 0.70, unchanged to within the run-to-run spread, while the open-loop planner falls to 0.19.
An open-loop plan trusts the model for ten steps: a 30% error in how far each action moves the arm compounds into an overshoot that nothing corrects.
The receding-horizon planner re-encodes the *real* arm before every action, so a mismatch between model and world shows up as a latent that isn't where the model expected, and the next plan starts from where the arm actually is.
The cost: ten encodings and ten searches per problem instead of one.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Plan to a picture

Now the lesson's main result. We sweep the **search budget**, the number of CEM rounds per plan (1, 2, 4, 8), for four planners on the same 120 problems:

- the **receding-horizon** planner with the learned predictor;
- the **open-loop** planner with the learned predictor;
- the **receding-horizon** planner with the **shuffled-action** predictor: the same planner and network, but its model of actions is detached from what actions do;
- **random actions**, which never look at a picture. We also run do-nothing (flat zero actions).

**Make a prediction first:** will the curves of the learned planners rise with more search? Where will the shuffled-action planner end, and will the random-action planner sit above or below it?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

BUDGETS = [1, 2, 4, 8]
start = time.perf_counter()
success: dict[str, np.ndarray] = {}  # name -> [n_budgets, N_EVAL] success indicators
errors: dict[str, np.ndarray] = {}
for name, m, mode in [("receding horizon, learned", model, "receding"), ("open loop, learned", model, "open"), ("receding horizon, shuffled actions", model_shuffled, "receding")]:
    paths = [cached(name, m, mode, k) for k in BUDGETS]
    errors[name] = np.stack([final_error(p, problems["goal"]).numpy() for p in paths])
    success[name] = (errors[name] < TOLERANCE).astype(float)
random_err = final_error(scripted_path(problems, "random"), problems["goal"]).numpy()
zero_err = final_error(scripted_path(problems, "zero"), problems["goal"]).numpy()
errors["random actions"], errors["do nothing"] = np.tile(random_err, (len(BUDGETS), 1)), np.tile(zero_err, (len(BUDGETS), 1))
success["random actions"], success["do nothing"] = (errors["random actions"] < TOLERANCE).astype(float), (errors["do nothing"] < TOLERANCE).astype(float)
print(f"{'planner':<38}" + "".join(f"{f'{k} it':>8}" for k in BUDGETS) + "    median final error at 4 it")
for name in success:
    print(f"{name:<38}" + "".join(f"{v:>8.2f}" for v in success[name].mean(1)) + f"    {np.median(errors[name][2]):.3f} rad")
print(f"({time.perf_counter() - start:.0f} s)")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">planner                                   1 it    2 it    4 it    8 it    median final error at 4 it
receding horizon, learned                 0.58    0.67    0.71    0.76    0.083 rad
open loop, learned                        0.23    0.33    0.47    0.42    0.168 rad
receding horizon, shuffled actions        0.03    0.01    0.01    0.01    0.960 rad
random actions                            0.03    0.03    0.03    0.03    0.779 rad
do nothing                                0.00    0.00    0.00    0.00    0.587 rad
(194 s)</pre>

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

se = {name: np.sqrt(s.mean(1) * (1 - s.mean(1)) / s.shape[1]) for name, s in success.items()}
fig = utils.plot_signature({k: list(v.mean(1)) for k, v in success.items() if k != "do nothing"}, BUDGETS, {k: list(v) for k, v in se.items()}, "Plan to a picture: success against search budget")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/plan_to_a_picture.png" width="650">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Success is a count of problems out of 120, so each point has a binomial standard error of up to 0.05 (the bands). Overlapping bands for *different* planners would not tell us much, because the planners were run on the **same** problems.
The right interval is on the **paired** difference: for each problem, did planner A succeed where planner B failed? We resample the problems.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pairs = [
    ("receding learned - open loop learned", "receding horizon, learned", "open loop, learned"),
    ("receding learned - receding shuffled", "receding horizon, learned", "receding horizon, shuffled actions"),
    ("receding learned - random actions", "receding horizon, learned", "random actions"),
    ("receding shuffled - random actions", "receding horizon, shuffled actions", "random actions"),
]
print(f"paired difference in success at 4 iterations, mean and 95% bootstrap interval over {N_EVAL} problems")
paired = {}
for label, a, b in pairs:
    paired[label] = paired_bootstrap(success[a][2], success[b][2])
    print(f"{label:<40} {paired[label][0]:+.2f}  [{paired[label][1]:+.2f}, {paired[label][2]:+.2f}]")
same_blob = (final_error(cached("learned, goal blob copied from the start", model, "receding", 4, goal_lat=latent_of(problems["goal"], problems["blob0"])), problems["goal"]) < TOLERANCE).float().numpy()
paired["goal blob copied from the start"] = paired_bootstrap(same_blob, success["receding horizon, learned"][2])
same_mean, same_low, same_high = paired["goal blob copied from the start"]
print(f"{'goal picture shows the start blob, not another':<40} {same_mean:+.2f}  [{same_low:+.2f}, {same_high:+.2f}]  (success {same_blob.mean():.2f})")
print()
print("Success of the controls as the tolerance is loosened (a tolerance this loose rewards wandering):")
print(f"{'tolerance (rad)':<22}" + "".join(f"{tol:>8}" for tol in (0.05, 0.15, 0.3, 0.6)))
for name in ("receding horizon, learned", "random actions", "do nothing"):
    print(f"{name:<22}" + "".join(f"{float((errors[name][2] < tol).mean()):>8.2f}" for tol in (0.05, 0.15, 0.3, 0.6)))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">paired difference in success at 4 iterations, mean and 95% bootstrap interval over 120 problems
receding learned - open loop learned     +0.24  [+0.12, +0.36]
receding learned - receding shuffled     +0.70  [+0.62, +0.78]
receding learned - random actions        +0.68  [+0.59, +0.77]
receding shuffled - random actions       -0.02  [-0.05, +0.02]
goal picture shows the start blob, not another -0.03  [-0.13, +0.08]  (success 0.68)

Success of the controls as the tolerance is loosened (a tolerance this loose rewards wandering):
tolerance (rad)           0.05    0.15     0.3     0.6
receding horizon, learned    0.31    0.71    0.88    0.95
random actions            0.00    0.03    0.08    0.30
do nothing                0.00    0.00    0.00    0.52</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

**The curves.** The receding-horizon planner with the learned predictor rises from 0.58 with a single CEM iteration to 0.76 with eight; it is already far above everything else after one.
The open-loop planner needs more search (0.23, 0.33, 0.47, then 0.42, a dip that is within the spread of one run) and stays well below. The shuffled-action planner sits at 0.01 to 0.03 at every budget, and the random-action control at 0.03.
**The controls.** The shuffled-action planner has the same network, data, loss, goals and search as the learned one, and is no better than random actions: the paired difference between them is -0.02, with an interval that includes zero.
Everything the learned planner achieves comes through the action input. Doing nothing succeeds on none of the problems, which is what the 0.3 radian minimum offset guarantees.
**What the tolerance rewards.** At a tolerance of 0.6 radians even *doing nothing* succeeds on 0.52 of the problems and random actions on 0.30: such a tolerance would reward standing still.
At 0.15 both controls are at or near zero, and at 0.05 the learned planner is down to 0.31 (it is not a precision instrument at this resolution).
**The paired intervals.** Receding horizon beats open loop by 0.24 (interval +0.12 to +0.36), the shuffled-action planner by 0.70, and random actions by 0.68, each on the same 120 problems.
A goal picture whose blob is copied from the start picture, instead of drawn elsewhere, changes success by -0.03 (interval -0.13 to +0.08): the nuisance in the goal costs nothing we can measure.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One plan, frame by frame

The numbers say how often. The strip below shows *what it looks like*.
It picks the first problem that starts at least 0.5 radians from its goal, that the learned receding-horizon planner solves and that the shuffled-action planner doesn't, and shows the real arm at steps 0, 2, ..., 10 with the goal arm drawn faintly over every frame.
The blob in the goal picture is somewhere else than the blob in the frames, so you can see the nuisance the planner had to ignore.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

far_start = (problems["theta0"] - problems["goal"]).abs().amax(-1).numpy() >= 0.5
ok = (errors["receding horizon, learned"][2] < TOLERANCE) & (errors["receding horizon, shuffled actions"][2] >= TOLERANCE) & far_start
pick = int(np.flatnonzero(ok if ok.any() else ok | far_start)[0])
rows, row_errors = {}, {}
single = {k: v[pick : pick + 1] for k, v in problems.items()}
blob_path, vel = [single["blob0"]], single["vel0"]
for _ in range(STEPS):
    b, vel = utils.drift_blob(blob_path[-1], vel)
    blob_path.append(b)
blob_path = t.cat(blob_path)
for label, name in (("learned predictor", "receding horizon, learned"), ("shuffled actions", "receding horizon, shuffled actions")):
    path = cached(name, model if "learned" in name else model_shuffled, "receding", 4)[pick]
    rows[label] = render_state(path, blob_path)
    row_errors[label] = [float((path[k] - problems["goal"][pick]).abs().max()) for k in range(STEPS + 1)]
goal_picture = render_state(single["goal"], single["goal_blob"])[0]
utils.plot_filmstrip(rows, goal_picture, (0, 2, 4, 6, 8, 10), "One problem, two planners (faint arm: the goal; err: largest joint error in radians)", row_errors)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/filmstrip.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Both rows start from the same pose, with the same goal arm drawn faintly over every frame, and the grey blob is somewhere else in the goal picture than in the frames.
In the top row the learned planner's error falls from 0.75 radians to 0.04 at step 10.
The path isn't tidy: the error is back up at 0.35 at step 8 (the hand overshoots the goal at step 6 and the next plan has to come back), because every plan is made from a fresh look at a frame, not along a fixed trajectory.
In the bottom row the shuffled-action planner moves too, but without direction: its error wanders between 0.59 and 1.01 and ends at 0.71. It moves the arm as much as the learned planner; it just doesn't know where each action sends it.

</details>

## Summary of 3️⃣

- Imagining is the predictor applied repeatedly to its own output; scoring is the L1 distance to the goal's latent; CEM searches without gradients.
- A planner is judged on the *real* world, with the true joint angles, on problems it has never seen, and against controls that never look at the picture and one that looks but has no model of actions.
- Re-planning from the real arm every step is what let the planner survive an arm it had not modelled correctly.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ What is actually controllable?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The goal picture has a different blob in it, and our planner still works. Why? Part of the L1 distance between an imagined latent and the goal latent depends on the arm, and actions can reduce it.
Part of it depends on the blob, which no action can touch: to a first approximation it is a floor under every candidate's cost, and a floor doesn't change which candidate is cheapest.
"To a first approximation" matters: the latent is not a sum of an arm part and a blob part, and Part 3's result (the goal's blob can be elsewhere, at no measurable cost) is something we measure, not something we assume.

First, how big is the blob's share? We can test that with two kinds of interventions on a picture, and measure the latent distance to the original picture:

- move **only the blob**, by 0.3 of the picture width, with the arm untouched;
- move **only the arm** (joint 1), by 0.3 radians, with the blob untouched.

**Make a prediction first:** which of the two moves the frozen V-JEPA 2 latent more, by L1 distance: the blob moved by a third of the picture, or the first joint turned by 0.3 radians (one maximal action)?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def intervention_distances(n: int = 100, seed: int = 5) -> dict[str, float]:
    """Mean L1 distance between a picture's latent and the latent after moving only the blob, only joint 1, or only the arm's hand joint."""
    g = t.Generator().manual_seed(seed)
    theta, (blob, _) = utils.random_theta(n, g), utils.random_blob(n, g)
    base = latent_of(theta, blob)
    blob_moved = blob + t.tensor([0.3, 0.0]) * t.where(blob[:, :1] < 0.5, 1.0, -1.0)
    shoulder_moved = utils.clip_theta(theta + t.tensor([0.3, 0.0]) * t.where(theta[:, :1] < -1.5, 1.0, -1.0))
    elbow_moved = utils.clip_theta(theta + t.tensor([0.0, 0.3]) * t.where(theta[:, 1:] < 0, 1.0, -1.0))
    return {
        "only the blob moves (0.3 of the picture)": float((latent_of(theta, blob_moved) - base).abs().mean()),
        "only joint 1 turns (0.3 rad)": float((latent_of(shoulder_moved, blob) - base).abs().mean()),
        "only joint 2 turns (0.3 rad)": float((latent_of(elbow_moved, blob) - base).abs().mean()),
        "nothing moves (pure encoder noise floor)": float((latent_of(theta, blob) - base).abs().mean()),
    }


intervention_rows = intervention_distances()
for name, value in intervention_rows.items():
    print(f"{name:<44} latent L1 distance {value:.4f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">only the blob moves (0.3 of the picture)     latent L1 distance 0.1832
only joint 1 turns (0.3 rad)                 latent L1 distance 0.2567
only joint 2 turns (0.3 rad)                 latent L1 distance 0.1785
nothing moves (pure encoder noise floor)     latent L1 distance 0.0000</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Moving the blob by 0.3 of the picture changes the latent by 0.183 in L1, about as much as turning joint 2 by 0.3 radians (0.179) and less than turning joint 1 by the same angle (0.257). The encoder is deterministic: with nothing moved the distance is exactly zero.
So the blob is not a small effect. A goal picture that shows the blob elsewhere puts a sizeable amount of distance between the start and goal latents that no action can remove.
What matters for planning is whether that distance *changes* across candidate plans, which is what Part 3's paired comparison measured, and what the next section asks of the predictor.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which directions can an action reach?

The distance above says how much each factor moves the latent. It doesn't say whether the *predictor* can move it. For that we ask the predictor itself. Fix a frame's latent $z$ and ask how the predicted next latent changes with the action: the **action Jacobian**
$$J=\frac{\partial f(z,a)}{\partial a}\Big|_{a=0}\in\mathbb R^{2\times D},\qquad D=16\cdot1024,$$
two rows, one per action dimension, each a direction in latent space. Everything an action can do to the predicted next latent, to first order, is a combination of those two directions: their **span**.

Then we need directions to compare with. A **probe** is a linear readout, fit by ridge regression, of something we know about the frame: the two joint angles (controllable) and the blob's x and y position (nuisance).
The probe's weight vector $w\in\mathbb R^D$ is the direction of the latent along which that quantity is read out. The **overlap** of $w$ with the span of $J$ is the cosine of the angle between $w$ and its projection onto the span:
1 if $w$ lies inside the span, 0 if it is orthogonal to it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `fit_probe`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```


`fit_probe(x, y, ridge)` fits ridge regression of a target `y` `[n]` on features `x` `[n, D]` and returns the weight vector `[D]` and the bias. Centre `x` and `y` by their means. With $n\ll D$ (here $n=1500$, $D=16384$) use the *dual* form, which solves an $n\times n$ system:
$$w=X_c^\top\,(X_cX_c^\top+\lambda n I)^{-1}y_c,\qquad b=\bar y-\bar x\cdot w,\quad\lambda=\text{ridge}.$$
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fit_probe(x: Tensor, y: Tensor, ridge: float) -> tuple[Tensor, Tensor]:
    """Ridge regression of `y` [n] on `x` [n, D] in its dual form: the weights [D] and the bias."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x_mean, y_mean = x.mean(0), y.mean()
    xc, yc = x - x_mean, y - y_mean
    n = len(x)
    alpha = t.linalg.solve(xc @ xc.T + ridge * n * t.eye(n, dtype=x.dtype, device=x.device), yc)
    w = xc.T @ alpha
    return w, y_mean - x_mean @ w
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_probe(fit_probe)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The dual form is a single `t.linalg.solve` of an `n x n` system followed by one matrix-vector product with `xc.T`.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `action_jacobian`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```


`action_jacobian(model, z, a0)` returns the Jacobian `[2, D]` of the predicted next latent, flattened to `D` numbers, with respect to the action, for one frame's latent `z` (without a batch axis) at the action `a0` `[2]`.
Two inputs and $D=16384$ outputs is a job for *forward-mode* autodiff: `torch.func.jacfwd` returns `[D, 2]` for a function of the action, so transpose it (reverse mode would need one backward pass per output).
The model expects a batch axis: give it `z[None]` and `a[None]`. Forward mode isn't implemented for the fused attention kernels, so run it inside `with sdpa_kernel(SDPBackend.MATH):`, imported in the setup cell.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def action_jacobian(model: nn.Module, z: Tensor, a0: Tensor) -> Tensor:
    """d(predicted next latent) / d(action): [2, D], one row per action dimension."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    with sdpa_kernel(SDPBackend.MATH):  # the fused attention kernels have no forward-mode derivative
        return t.func.jacfwd(lambda a: model(z[None], a[None]).flatten())(a0).T.detach()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_action_jacobian(action_jacobian)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Define a function of `a` only, with `z` captured from the outside, that returns the *flattened* prediction. The Jacobian of a vector-valued function of a vector is a matrix of shape `[output, input]`.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `jacobian_overlap`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```


`jacobian_overlap(J, w)` returns a float in $[0,1]$: the norm of the projection of `w` onto the span of the rows of `J`, divided by the norm of `w`. The rows of `J` need not be orthogonal: orthonormalise them first (`torch.linalg.qr` of `J.T`).
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def jacobian_overlap(J: Tensor, w: Tensor) -> float:
    """Fraction of the length of `w` [D] that lies in the span of the rows of `J` [k, D]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    q, _ = t.linalg.qr(J.T)
    return float((q.T @ w).norm() / w.norm())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_jacobian_overlap(jacobian_overlap)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`q` has orthonormal columns spanning the rows of `J`, so the projection of `w` onto the span has length `|q.T @ w|`.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now put the pieces together. We fit four probes on the training latents (the penalty chosen on the last 20% of the training trajectories, R² reported on the held-out test trajectories), average the action Jacobian over 40 test frames, and compute for each probe

- the **overlap** of its direction with the Jacobian's span;
- the same overlap for random directions in latent space, which is the number to beat (a random direction overlaps a 2-dimensional span by only about $\sqrt{2/D}\approx0.011$);
- the probe's **sensitivity to actions**: how much the probe's readout of the *predicted* next latent changes per unit action, in the probe's own units (radians for joints, picture widths for the blob).
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def fit_probes() -> dict[str, dict]:
    """Ridge probes (penalty picked on the last 20% of the training rows) for the joints and the blob, on frozen latents, with their test R2."""
    rows = t.arange(0, z_train.shape[0] * (z_train.shape[1] - 1), 4)  # every 4th frame keeps the n x n system small
    x_all = z_train[:, :-1].flatten(0, 1)[rows].float().flatten(1)
    x_test = z_test[:, :-1].flatten(0, 1).float().flatten(1)
    cut = int(0.8 * len(x_all))
    sources = {
        "joint 1 (controllable)": lambda d: d["theta"][:, :-1, 0],
        "joint 2 (controllable)": lambda d: d["theta"][:, :-1, 1],
        "blob x (nuisance)": lambda d: d["blob"][:, :-1, 0],
        "blob y (nuisance)": lambda d: d["blob"][:, :-1, 1],
    }
    out = {}
    for name, label in sources.items():
        y = label(train_data).flatten()[rows].to(device)
        dev_errors = {}
        for ridge in (1e-3, 1e-2, 1e-1, 1.0):
            w, b = fit_probe(x_all[:cut], y[:cut], ridge)
            dev_errors[ridge] = float(((x_all[cut:] @ w + b - y[cut:]) ** 2).mean())
        w, b = fit_probe(x_all, y, min(dev_errors, key=dev_errors.get))
        y_test = label(test_data).flatten().to(device)
        r2 = 1 - float(((x_test @ w + b - y_test) ** 2).sum() / ((y_test - y_test.mean()) ** 2).sum())
        out[name] = {"w": w, "R2": r2}
    return out


def probe_table(m: ACPredictor, probes: dict[str, dict]) -> dict[str, dict[str, float]]:
    """How each probe direction relates to the action Jacobian of `m`, averaged over 40 test frames."""
    J = t.stack([action_jacobian(m, z_test[i, 0].float(), t.zeros(2, device=device)) for i in range(40)])  # [40, 2, D]
    generator = t.Generator(device=device).manual_seed(0)
    out = {}
    for name, p in probes.items():
        out[name] = {
            "R2": p["R2"],
            "overlap": float(np.mean([jacobian_overlap(Ji, p["w"]) for Ji in J])),
            "sensitivity": float((J @ p["w"]).abs().amax(-1).mean()),  # readout change per unit action: the larger of the two action dimensions
        }
    random_overlap = float(np.mean([jacobian_overlap(J[i % 40], t.randn(J.shape[-1], device=device, generator=generator)) for i in range(200)]))
    out["random direction"] = {"R2": float("nan"), "overlap": random_overlap, "sensitivity": float("nan")}
    return out


probes = fit_probes()
probe_rows = probe_table(model, probes)
print(f"{'probe':<26}{'test R2':>9}{'overlap with action span':>26}{'readout change per unit action':>32}")
for name, row in probe_rows.items():
    print(f"{name:<26}{row['R2']:>9.2f}{row['overlap']:>26.3f}{row['sensitivity']:>32.4f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">probe                       test R2  overlap with action span  readout change per unit action
joint 1 (controllable)         1.00                     0.059                          0.1957
joint 2 (controllable)         0.97                     0.015                          0.1682
blob x (nuisance)              0.98                     0.009                          0.0265
blob y (nuisance)              0.98                     0.007                          0.0197
random direction                nan                     0.010                             nan</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

All four quantities can be read linearly from the frozen latents (test R² between 0.97 and 1.00), the blob's position as easily as the arm's: the encoder keeps everything we drew.
The two right-hand columns say which of them the *actions* can reach.
In the last column the learned predictor's prediction of the joint-1 readout changes by 0.196 radians per unit action, and of joint 2 by 0.168 (the true value is 0.3 at gain 1, so the predictor under-estimates how far an action moves the arm), against 0.027 and 0.020 picture widths for the blob's readouts, about eight times less.
The overlap column is harsher. The joint-1 direction has overlap 0.059 with the action span, six times the 0.010 of a random direction. The joint-2 direction (0.015) is not distinguishable from random, although its readout does respond to actions.
A ridge probe's direction is spread over thousands of coordinates, so it is not the direction of the Jacobian even for a factor that the actions control. Treat a high overlap as strong evidence and a low one as weak.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- The goal picture carries a nuisance (the blob) that the actions cannot change. It adds a floor to the latent distance, and a planner can only lower the part of the distance that actions reach.
- An action Jacobian turns "what can the actions do?" into a subspace of latent space. A probe's overlap with that subspace, and its sensitivity to actions, separate the factors an action controls from the one it doesn't.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Draw your own goal. Pick the arm's goal joint angles (`GOAL_THETA`, joint 1 between -2.6 and -0.5, joint 2 between -2.2 and 2.2) and where the blob sits in the goal picture, start the arm anywhere, and watch the receding-horizon planner try to get there.
Then try `model_shuffled` instead of `model`, or a gain other than 1.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

GOAL_THETA, GOAL_BLOB, START_THETA = [-1.4, 0.4], [0.25, 0.25], [-2.0, -0.6]
USER_GAIN, USER_MODEL = 1.0, model

user = dict(theta0=t.tensor([START_THETA]), blob0=t.tensor([[0.7, 0.7]]), vel0=t.tensor([[0.014, -0.01]]), goal=t.tensor([GOAL_THETA]), goal_blob=t.tensor([GOAL_BLOB]))
path = run_planner(
    USER_MODEL, latent_of, user["theta0"], user["blob0"], user["vel0"], latent_of(user["goal"], user["goal_blob"]), "receding",
    horizon=4, iterations=4, n_samples=48, n_elites=8, steps=10, gain=USER_GAIN, generator=t.Generator(device=device).manual_seed(0),
)
blob_path = [user["blob0"]]
vel = user["vel0"]
for _ in range(10):
    b, vel = utils.drift_blob(blob_path[-1], vel)
    blob_path.append(b)
video = render_state(path[0], t.cat(blob_path))
goal_picture = render_state(user["goal"], user["goal_blob"])[0]
errors = {"your goal": [float((path[0, k] - user["goal"][0]).abs().max()) for k in range(11)]}
utils.plot_filmstrip({"your goal": video}, goal_picture, (0, 2, 4, 6, 8, 10), "Receding-horizon plan to a goal you drew (the goal is drawn faintly over every frame)", errors)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/try_it_yourself.png" width="900">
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
You've built a planner and watched it reach a picture. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran: **Easy** is something you built, used on a case it was designed for; **Medium** is one setting beyond the range you ran; **Hard** is a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing; a ranking earns one point for each pair of runs you order correctly. There are 14 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson.
Your runs, on the 120 held-out problems (success means both joints within 0.15 radians of the goal after 10 steps): the receding-horizon planner with 4 CEM iterations, 48 candidates per iteration and the learned predictor, 0.71; the same planner on the shuffled-action predictor, 0.01; and the random-action control, 0.03.
Success moves by about 0.05 from one run to another, so only differences much larger than that mean anything.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Fewer candidates &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 3 `cem_plan` drew 48 candidate action sequences per iteration and kept the 8 best.

**This question changes.** The search: 4 candidates per iteration, keeping the best 2; everything else as in the baseline (receding horizon, learned predictor, 4 iterations).

```diff
- run(model, "receding", 4)
+ run(model, "receding", 4, n_samples=4, n_elites=2)
```

**What is the success rate?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.15 | 0.15 to 0.45 | 0.45 to 0.60 | 0.60 or above |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. A much stronger arm &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you made the real arm 30% stronger without telling the model, and the receding-horizon planner coped.

**This question changes.** The real actuator gain: 2.0, so every action moves a joint twice as far as the model believes (the arm's joint limits are the same).

```diff
- run(model, "receding", 4, gain=1.3)
+ run(model, "receding", 4, gain=2.0)
```

**What is the success rate of the receding-horizon planner?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.12 | 0.12 to 0.45 | 0.45 to 0.60 | 0.60 to 0.80 | 0.80 or above |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Fewer steps &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 every episode gave the arm 10 steps, and a step moves a joint by at most 0.3 radians. Every goal in the problem set is at least 0.3 radians away in some joint and at most 0.8 in each.

**This question changes.** The length of the episode: 1, 2 or 4 steps, with the receding-horizon planner and the same problems and tolerance. (The planner's horizon is the smaller of 4 and the steps left.)

```diff
- run(model, "receding", 4)
+ run(model, "receding", 4, steps=1)   # and steps=2
```

**Rank the three success rates, lowest to highest**, writing runs as e.g. `C < B = A`, with `=` for two within 0.05 of each other. A is 1 step, B is 2 steps, C is 4 steps.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A blob that looks like the arm &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The blob in every picture was a small grey disc, and moving it in the goal picture cost the planner nothing measurable.

**This question changes.** The look of the blob, in every picture the planner sees (the model and the encoder are unchanged): a red disc of radius 0.14 (twice the size), the colour of the upper arm.

```diff
- BLOB_RADIUS, BLOB_COLOR = 0.07, (0.45, 0.45, 0.45)
+ BLOB_RADIUS, BLOB_COLOR = 0.14, (0.9, 0.2, 0.2)
```

**What is the success rate of the receding-horizon planner?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.03 | 0.03 to 0.08 | 0.08 to 0.15 | 0.15 to 0.45 | 0.45 or above |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. The shuffled model's Jacobian &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4 you computed the action Jacobian of the learned predictor and its overlap with the joint-1 probe's direction.

**This question changes.** The predictor: the shuffled-action one, whose training never saw which action belonged to which transition. The probe and the frames are the same.

```diff
- probe_table(model, probes)
+ probe_table(model_shuffled, probes)
```

**What is the overlap of the shuffled predictor's action span with the joint-1 probe direction** (mean over the 40 test frames)? For scale: a random direction overlaps a two-dimensional span by about 0.011.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.03 | 0.03 to 0.05 | 0.05 to 0.08 | 0.08 to 0.15 | 0.15 or above |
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
    "Q1": Interval("c", points=2),
    "Q2": Interval("b", points=3),
    "Q3": Ranking("A < B < C"),
    "Q4": Interval("d", points=3),
    "Q5": Interval("a", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: fewer candidates</summary>

With 4 candidates per iteration (keeping the best 2) the receding-horizon planner succeeds on **0.29** of the problems, against 0.71 with 48 candidates (and 0.03 for random actions).

**Answer: c.**

**The mental model.** Part 3's budget sweep changed the *number of iterations*; the number of candidates per iteration is the other half of the search.
Four iterations of 4 candidates imagine only 16 action sequences, in a space of 8 numbers (4 steps, 2 joints), and the CEM update then fits a Gaussian to 2 of them.
The search is nearly guessing, so the result lies between random actions (0.03) and the baseline: far above random, because the plan is re-made from the real arm at every step and any plan that moves the right way helps, and far below the baseline, because it often fails to find one.

If you chose d or e, you expected a search over four candidates to be as good as one over forty-eight. If you chose a or b, you expected it to be no better than random.

</details>

<details>
<summary>Reveal - Q2: a much stronger arm</summary>

At a gain of 2.0 the receding-horizon planner succeeds on **0.28** of the problems (0.70 at gain 1.3, 0.71 at gain 1.0).

**Answer: b.**

**The mental model.** Re-planning corrects a model that is wrong by 30%, but it doesn't make the model right.
At gain 2.0 every action moves the arm twice as far as the model believes, so a plan that was meant to stop at the goal overshoots it by as much as it travelled.
The next plan then has to come back, and with ten steps and a tolerance of 0.15 radians, the arm keeps stepping past the goal. Feedback saved the planner at 1.3, and it helps at 2.0 (random actions are at 0.03), but it isn't enough.

If you chose c, d or e, you expected the receding-horizon planner's tolerance to a stronger arm to carry over from 1.3 to 2.0. If you chose a, you expected it to fail altogether.

</details>

<details>
<summary>Reveal - Q3: fewer steps</summary>

The receding-horizon planner succeeds on **0.13** of the problems with a 1-step episode, **0.47** with 2 steps and **0.68** with 4 steps (0.71 with the lesson's 10).

**Answer: A < B < C.**

**The mental model.** A step moves a joint by at most 0.3 radians, every goal is at least 0.3 away in some joint, and success needs both joints within 0.15, so in one step only the goals that are within 0.45 radians in each joint can be reached at all:
0.13 of the problems. Two steps double the reach, and by four steps every goal is within reach: what limits success then is the precision of the plan, not the number of steps (0.68 against 0.71 at ten).
Success rises with the number of steps, and each extra step buys less: the gains are 0.34 and 0.21, and 0.03 more from 4 to 10.

If you tied two runs, you expected the planner to do as well with fewer steps; the ranking has no ties here, the gaps are far more than 0.05.

</details>

<details>
<summary>Reveal - Q4: a blob that looks like the arm</summary>

With a red disc of radius 0.14 for the blob, in every picture, the receding-horizon planner succeeds on **0.29** of the problems (0.71 with the grey blob). The shuffled-action predictor is at 0.02.

**Answer: d.**

**The mental model.** Part 3 found that moving the blob in the goal picture costs nothing (the paired difference was -0.03, interval -0.13 to +0.08), and Part 4 that a grey blob's latent distance can't be reduced by any action.
Neither says that *any* blob is harmless. The frozen encoder and the predictor were never trained on a large red disc the colour of the upper arm.
A plausible reading, which we didn't test, is that the cells where it sits carry features that resemble the arm's, so the latent distance to the goal now depends on where the blob is.
The planner can't remove that part of the distance, but it can mistake it for progress.

If you chose e, you expected a nuisance that looks like the arm to cost nothing, as the grey one did. If you chose a, b or c, you expected the planner to be broken by it, which it was not: it is still far above random actions.

</details>

<details>
<summary>Reveal - Q5: the shuffled model's Jacobian</summary>

The shuffled-action predictor's action Jacobian overlaps the joint-1 probe direction by **0.008** (0.059 for the learned predictor, 0.010 for a random direction).

**Answer: a.**

**The mental model.** The shuffled-action predictor never saw which action belonged to which transition, so its prediction hardly depends on the action: its prediction should hardly depend on the action, and what dependence there is has nothing to do with joint 1.
The overlap of its span with the probe direction is that of a random direction, which for a two-dimensional span in 16,384 dimensions is about 0.011.
The learned predictor's 0.059 is six times that. The overlap is a test for whether a model's actions reach a direction, and the control tells you what "no" looks like.

If you chose b or higher, you expected the shuffled model to carry some of the arm's structure into its Jacobian.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q2 is the cheapest: it needs only the planner you already built.

```python
print((final_error(run(model, "receding", 4, gain=2.0), problems["goal"]) < TOLERANCE).float().mean())
```

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reruns all the key runs and draws the figure below. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right
from contextlib import contextmanager


def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


def success_of(path: Tensor, probs: dict = problems) -> float:
    return float((final_error(path, probs["goal"]) < TOLERANCE).float().mean())


@contextmanager
def blob_look(radius: float, color: tuple):
    old = utils.BLOB_RADIUS, utils.BLOB_COLOR
    utils.BLOB_RADIUS, utils.BLOB_COLOR = radius, color
    try:
        yield
    finally:
        utils.BLOB_RADIUS, utils.BLOB_COLOR = old


started = time.perf_counter()
q_base = success_of(cached("learned", model, "receding", 4))
q1_value = success_of(run(model, "receding", 4, n_samples=4, n_elites=2))
q2_value = success_of(run(model, "receding", 4, gain=2.0))
q3_values = {"A": success_of(run(model, "receding", 4, steps=1)), "B": success_of(run(model, "receding", 4, steps=2)), "C": success_of(run(model, "receding", 4, steps=4))}
with blob_look(0.14, (0.9, 0.2, 0.2)):
    red_goal_latent = latent_of(problems["goal"], problems["goal_blob"])
    q4_value = success_of(run(model, "receding", 4, goal_lat=red_goal_latent))
    q4_shuffled = success_of(run(model_shuffled, "receding", 4, goal_lat=red_goal_latent))
q5_rows = probe_table(model_shuffled, probes)
q5_value, q5_learned = q5_rows["joint 1 (controllable)"]["overlap"], probe_rows["joint 1 (controllable)"]["overlap"]
print(f"baseline (learned, receding, 4 iterations, 48 candidates): {q_base:.3f}")
print(f"Q1: 4 candidates, 2 elites: {q1_value:.3f}")
print(f"Q2: gain 2.0: {q2_value:.3f}   (gain 1.3: {float(gain_rows[('receding', 1.3)].mean()):.3f})")
print(f"Q3: success with 1 / 2 / 4 steps: {q3_values['A']:.3f} / {q3_values['B']:.3f} / {q3_values['C']:.3f}")
print(f"Q4: big red blob: {q4_value:.3f}   (shuffled-action predictor: {q4_shuffled:.3f})")
print(f"Q5: shuffled predictor, joint-1 overlap: {q5_value:.3f}   (learned predictor: {q5_learned:.3f}; random direction: {q5_rows['random direction']['overlap']:.3f})")
print(f"key runs took {time.perf_counter() - started:.0f} s")
if t.cuda.is_available():
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
axes[0].bar(["48 candidates", "4 candidates"], [q_base, q1_value], color=["#6aa6d8", "#1b6ca8"])
axes[0].set(title="Q1: search size", ylabel="success rate", ylim=(0, 1))
axes[1].bar(["gain 1.3", "gain 2.0"], [float(gain_rows[("receding", 1.3)].mean()), q2_value], color=["#6aa6d8", "#c0392b"])
axes[1].set(title="Q2: actuator gain", ylim=(0, 1))
axes[2].bar(["1 step", "2 steps", "4 steps"], [q3_values[k] for k in "ABC"], color=["#e59866", "#6aa6d8", "#1b6ca8"])
axes[2].set(title="Q3: episode length", ylim=(0, 1))
axes[3].bar(["grey, small", "red, large"], [q_base, q4_value], color=["#6aa6d8", "#c0392b"])
axes[3].set(title="Q4: look of the blob", ylim=(0, 1))
axes[4].bar(["learned", "shuffled", "random direction"], [q5_learned, q5_value, q5_rows["random direction"]["overlap"]], color=["#1b6ca8", "#c0392b", "#7f8c8d"])
axes[4].set(title="Q5: overlap with joint-1 probe")
fig.tight_layout()
plt.show()
# The written key must match what these runs produced.
EDGES = {"Q1": [0.05, 0.15, 0.45, 0.6], "Q2": [0.12, 0.45, 0.6, 0.8], "Q4": [0.03, 0.08, 0.15, 0.45], "Q5": [0.03, 0.05, 0.08, 0.15]}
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">baseline (learned, receding, 4 iterations, 48 candidates): 0.708
Q1: 4 candidates, 2 elites: 0.292
Q2: gain 2.0: 0.275   (gain 1.3: 0.700)
Q3: success with 1 / 2 / 4 steps: 0.125 / 0.467 / 0.675
Q4: big red blob: 0.292   (shuffled-action predictor: 0.017)
Q5: shuffled predictor, joint-1 overlap: 0.008   (learned predictor: 0.059; random direction: 0.010)
key runs took 90 s
Peak GPU memory of this whole run: 2.3 GiB
The key matches the runs: {'Q1': 'c', 'Q2': 'b', 'Q3': 'A &lt; B &lt; C', 'Q4': 'd', 'Q5': 'a'}</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

One panel per question. **Q1:** success with 48 and with 4 candidates. **Q2:** success at gain 1.3 and 2.0. **Q3:** success with episodes of 1, 2 and 4 steps. **Q4:** success with the grey and with the red blob.
**Q5:** the overlap of the joint-1 probe with the action span of the learned and the shuffled predictor, and of a random direction.

</details>

## What this quiz tested

- **Search needs enough candidates** (Q1): with 4 candidates per iteration the planner's success falls to 0.29.
- **Feedback corrects a wrong model, up to a point** (Q2): at a gain of 2.0 the receding-horizon planner succeeds on 0.28 of the problems.
- **Reach limits success** (Q3): with 1, 2 and 4 steps the planner succeeds on 0.13, 0.47 and 0.68 of the problems.
- **A nuisance that looks like the arm isn't harmless** (Q4): a large red blob lowers success to 0.29.
- **The overlap needs a control** (Q5): the shuffled predictor's Jacobian overlaps the joint-1 direction by 0.008, like a random direction.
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

- A frozen video encoder and a small predictor trained on random movement are enough to plan to a goal *picture*: the receding-horizon planner reached the goal in 71% of 120 problems, against 1% for a predictor whose actions were shuffled and 3% for random actions.
- Re-planning from the real arm at every step is what let the planner cope with an arm that was stronger than its model believed.
- Most of the latent distance to a goal picture comes from things the actions don't control, and the planner still worked: the goal's blob being somewhere else cost it nothing measurable.
- More search helps, but slowly for the receding-horizon planner (0.58 with one CEM iteration, 0.76 with eight) and faster for the open-loop one, which re-plans nothing and needs the search to get its single plan right.

## What this lesson doesn't show

- **One rendered world.** A two-jointed arm and one grey blob on a dark background. V-JEPA 2 was trained on real video, and real robot cameras show clutter, shadows and other arms.
- **No real robot.** The actions are joint-angle increments in a simulator with a known gain. V-JEPA 2-AC trains its predictor on robot data and plans end-effector motions with a real arm, and its released checkpoint is a different model from the predictor you trained here.
- **A ceiling we didn't explain.** About a quarter of the problems fail at a 0.15 radian tolerance even with plenty of search, and 12% still fail at 0.3. We didn't test whether it's the pooled 4 x 4 cells, the amount of training data or the L1 cost.
- **Success is a threshold.** We report success at one tolerance and the median final error, and we controlled for do-nothing and random actions. A different tolerance, a different goal distribution or a longer episode would move every number.

## Further research

- **Find the ceiling.** Pool to 8 x 8 cells, train on four times the data, or replace the L1 goal cost with one that ignores the cells where the blob is. Which of them moves the 0.15 radian success rate?
- **Replace the frozen encoder.** Train the I-JEPA of [14.1](../part1_ijepa_from_scratch/14.1_I-JEPA_from_Scratch_exercises.ipynb) on this world's frames, plan in its latent, and compare with V-JEPA 2 on the same problems.
- **Make the nuisance hard.** The blob became a problem only when it looked like the arm (Q4). Which colour, size and speed of the blob breaks the planner, and does an action-conditioned model trained *with* that blob recover?
- **Learn a cost.** The planner scores imagined latents by L1 distance to the goal. Train a small head to predict the true joint error from a pair of latents and plan with that instead.

## Reading

- Assran et al., *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning* (2025): the action-conditioned V-JEPA 2-AC that this lesson imitates, with its teacher-forcing and rollout losses and its CEM planner.
- *JEPA-VLA: Video Predictive Embedding is Needed for VLA Models* (arXiv 2602.11832): predictive video embeddings such as V-JEPA 2 help vision-language-action models learn robot policies.
- *ACT-JEPA: Novel Joint-Embedding Predictive Architecture for Efficient Policy Representation Learning* (arXiv 2501.14622): imitation learning with a JEPA objective on action and observation sequences.
- *Contrastive World Models* (arXiv 2609.22175v1): a contrastive alternative to reconstruction for training a latent world model, relevant to the question of what makes a latent distance a good planning cost.
'''
