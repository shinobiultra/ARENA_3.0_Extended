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
Here is a picture of a two-jointed arm, and here is a second picture of the same arm bent differently. Nobody tells the computer *how* to get from one to the other. It has a frozen video model that has never seen this arm, a small predictor we train on a few thousand frames of the arm moving at random, and a search that asks one question again and again: *if I did these actions, would the picture end up looking like the goal?*

That is enough. Given a goal picture, the planner we build here brings every joint to within 0.15 radians of the goal in @@mpc_success@@ of 120 held-out problems, where the blob in the goal picture sits somewhere other than where the blob is now. The same planner on a predictor trained with shuffled actions succeeds in @@shuf_success@@, and random actions in @@rand_success@@. Part 3 ends with a figure that puts the two planners side by side, and a strip of frames in which you can watch one of them reach the drawn goal.

We use a world we can draw ourselves: a two-jointed arm on a 64 x 64 picture, with a grey blob drifting about that the arm can't touch. The encoder is the released **V-JEPA 2**, frozen, as in V-JEPA 2-AC. The predictor is a small transformer *you* train, with teacher-forced and rollout losses on the frozen encoder's features of the frames. Everything the planner uses was learned from random movement.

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
**Prerequisites:** [14.1] I-JEPA from Scratch, [14.2] V-JEPA and Video World Models, and [2.5] Policy Gradients and PPO.

If you've met planning with a learned model before, [2.1] Intro to RL has the vocabulary of states, actions and rollouts.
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
A full run took about @@runtime@@ on an NVIDIA RTX 5090 Laptop GPU with a peak of @@peak_gpu@@ of GPU memory, so a GPU with 6 GB should do.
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

The **arm** has a base at the middle of the picture, an upper arm and a forearm. Its state is two joint angles $(\theta_1,\theta_2)$, and an action $a\in[-1,1]^2$ turns each joint by $g\cdot0.3\cdot a$ radians, where $g$ is the *actuator gain*: 1 while we collect data, and something else if we change the real arm later without telling the learned model.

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


`arm_step(theta, action, gain=1.0)` moves each joint by `gain * utils.MAX_STEP * action`, with the action first clipped to $[-1,1]$, and then keeps the angles inside their limits with `utils.clip_theta`. It returns the new `theta`, same shape as the input. The gain belongs to the real arm: the learned model will never see it.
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
Now the data. A learned model of "what an action does" needs to see actions do things, so we move the arm *randomly*: every step, both joints get an independent uniform action in $[-1,1]$. The blob drifts at the same time, and we store it too, but only as a label we will use later. The arm and blob start at random places.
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

Use a `torch.Generator` seeded with `seed` for everything random. Draw the starting arm with `utils.random_theta`, the starting blob and its velocity with `utils.random_blob(n, generator, speed=drift)`, and uniform actions in $[-1,1]$ for each step. Step the arm with `arm_step` and the blob with `utils.drift_blob`.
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

The encoder is the released **V-JEPA 2** ViT-L from [14.2](../part2_vjepa/14.2_V-JEPA_and_Video_World_Models_exercises.ipynb), frozen: we never train it. It takes video, and our frames are single pictures, so we do what V-JEPA 2-AC does with a single frame: repeat it once, because the model embeds *pairs* of frames as one tubelet. One 256 x 256 picture becomes $16\times16=256$ tokens of width 1024.

That is 262,144 numbers per frame, a lot to predict. We average the token grid into $4\times4$ cells, so a frame becomes 16 cells of width 1024, and layer-normalise each cell, as V-JEPA 2-AC normalises its targets. The pooled grid keeps *where* things are (which cell) and *what* is there (the width), and our predictor will work on those 16 cells.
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

@@expected_encode@@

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


Complete `ACPredictor.forward(z, a)`, with `z` of shape `[batch, 16, width]` and `a` of shape `[batch, 2]`. The layers are already built in `__init__`. Embed the cells (`self.inp`) and add their positions (`self.pos`); embed the action with `self.action` and put it in front as an extra token; run `self.blocks` and `self.norm`; drop the action token again; and return `z + self.out(h)`.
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

Training on one-step predictions alone, the predictor is always handed the *true* latent as input (**teacher forcing**). Planning feeds it its *own* output, over several steps, and a one-step model's small errors compound. V-JEPA 2-AC adds a **rollout** term: start from the true latent of the first frame, apply the actions in order, feed each prediction into the next step, and compare every step's prediction with the true latent. Both terms use the L1 distance, the same norm V-JEPA's own loss uses.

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


`ac_loss(model, z, act, use_rollout=True)` takes a batch of windows: `z` `[batch, R + 1, 16, width]` and `act` `[batch, R, 2]`. Return the teacher-forced L1 (the mean over the $R$ steps of the L1 between `model(z[:, k], act[:, k])` and `z[:, k + 1]`) plus, if `use_rollout`, the rollout L1 above. `F.l1_loss` takes the mean over every element.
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

@@expected_train@@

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

@@expected_onestep@@

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

@@help_onestep@@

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

*Imagine* is the predictor applied $H$ times, feeding its output back. *Score* is the L1 distance between the imagined last latent and the latent of the goal picture, as in V-JEPA 2-AC. *Search* is the **cross-entropy method** (CEM), which needs no gradients: draw many candidate action sequences from a Gaussian, imagine and score them all, keep the best few (the *elites*), refit the Gaussian to the elites, and repeat.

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


`imagine(model, z0, actions)` takes the starting latents `z0` `[B, ...]` and candidate actions `[B, N, H, 2]`, and returns the latent after the last action of every candidate, `[B, N, ...]`. Every candidate of problem `b` starts from `z0[b]`. Apply the model $H$ times, feeding each output into the next step.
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

Start with mean 0 and standard deviation 0.6 for every action of every problem. In each of `iterations` rounds: draw `n_samples` candidates `mean + std * noise` (noise from `torch.randn(..., generator=generator, device=z0.device)`), **clip them to $[-1,1]$**, imagine and score them, keep the `n_elites` best, and set the new mean and std to the elites' mean and std (add 0.05 to the std so the search never freezes). Return the final mean.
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

We need problems the planner has never seen. Each problem is: a start pose and blob (with the blob's velocity), and a goal picture, which is the arm at a goal pose with the blob in a *different* place. The goal pose is the start pose plus a random offset of up to 0.8 radians per joint, so every goal can be reached within the 10 steps the arm gets (a step moves a joint by at most 0.3 radians).

**Success** will mean: after 10 steps, *both* joints are within 0.15 radians of the goal joints. That is the true angles in the simulator, which the planner never sees. Before we trust that number, ask what it would wrongly reward. A planner that does nothing succeeds whenever the goal happens to be near the start. So we only keep problems whose goal is at least 0.3 radians (twice the tolerance) away in some joint: a do-nothing planner scores exactly zero by construction, and we'll still report it. A tolerance loose enough would let random wandering succeed, so we'll also show how the success rates of the controls grow with the tolerance.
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


def run(m: ACPredictor, mode: str, iterations: int, probs: dict = problems, goal_lat: Tensor = goal_latent, gain: float = 1.0, horizon: int = 4, seed: int = 0) -> Tensor:
    """Run a planner on every problem in `probs`: joint-angle paths [n, STEPS + 1, 2]."""
    generator = t.Generator(device=device).manual_seed(seed)
    path = run_planner(m, latent_of, probs["theta0"], probs["blob0"], probs["vel0"], goal_lat, mode, horizon, iterations, 48, 8, STEPS, gain, generator)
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

@@expected_gain@@

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

@@help_gain@@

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

@@expected_sweep@@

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
Success is a count of problems out of 120, so each point has a binomial standard error of up to 0.05 (the bands). Overlapping bands for *different* planners would not tell us much, because the planners were run on the **same** problems. The right interval is on the **paired** difference: for each problem, did planner A succeed where planner B failed? We resample the problems.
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

@@expected_paired@@

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

@@help_signature@@

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One plan, frame by frame

The numbers say how often. The strip below shows *what it looks like*. It picks the first problem that the learned receding-horizon planner solves and the shuffled-action planner doesn't, and shows the real arm at steps 0, 2, ..., 10 with the goal arm drawn faintly over every frame. The blob in the goal picture is somewhere else than the blob in the frames, so you can see the nuisance the planner had to ignore.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ok = (errors["receding horizon, learned"][2] < TOLERANCE) & (errors["receding horizon, shuffled actions"][2] >= TOLERANCE)
pick = int(np.flatnonzero(ok)[0])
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
<details><summary>Expected output</summary>

@@expected_filmstrip@@

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

@@help_filmstrip@@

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
The goal picture has a different blob in it. Our planner still works, and it's worth asking why. Two things are happening in the L1 distance between the imagined latent and the goal latent. Part of it depends on the arm: actions can reduce it. Part of it depends on the blob, which the actions can't touch: it is a floor under the cost that no plan can lower, and it doesn't change which plan is best *as long as it doesn't interact with the arm's part*.

We can test that with two kinds of interventions on a picture, and measure the latent distance to the original picture:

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

@@expected_intervention@@

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

@@help_intervention@@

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

Then we need directions to compare with. A **probe** is a linear readout, fit by ridge regression, of something we know about the frame: the two joint angles (controllable) and the blob's x and y position (nuisance). The probe's weight vector $w\in\mathbb R^D$ is the direction of the latent along which that quantity is read out. The **overlap** of $w$ with the span of $J$ is the cosine of the angle between $w$ and its projection onto the span: 1 if $w$ lies inside the span, 0 if it is orthogonal to it.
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


`action_jacobian(model, z, a0)` returns the Jacobian `[2, D]` of the predicted next latent, flattened to `D` numbers, with respect to the action, for one frame's latent `z` (without a batch axis) at the action `a0` `[2]`. `torch.autograd.functional.jacobian` returns `[D, 2]` for a function of the action, so transpose it. The model expects a batch axis: give it `z[None]` and `a[None]`.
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
    return t.autograd.functional.jacobian(lambda a: model(z[None], a[None]).flatten(), a0).T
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

def probe_table(m: ACPredictor) -> dict[str, dict[str, float]]:
    """Ridge probes for the joints and the blob on frozen latents, and their relation to the action Jacobian of `m`."""
    x_all = z_train[:, :-1].flatten(0, 1).float().flatten(1)
    labels = {
        "joint 1 (controllable)": train_data["theta"][:, :-1, 0],
        "joint 2 (controllable)": train_data["theta"][:, :-1, 1],
        "blob x (nuisance)": train_data["blob"][:, :-1, 0],
        "blob y (nuisance)": train_data["blob"][:, :-1, 1],
    }
    test_labels = {
        "joint 1 (controllable)": test_data["theta"][:, :-1, 0],
        "joint 2 (controllable)": test_data["theta"][:, :-1, 1],
        "blob x (nuisance)": test_data["blob"][:, :-1, 0],
        "blob y (nuisance)": test_data["blob"][:, :-1, 1],
    }
    x_test = z_test[:, :-1].flatten(0, 1).float().flatten(1)
    cut = int(0.8 * len(x_all))
    jac_rows = []
    for i in range(40):
        z0 = z_test[i, 0].float()
        jac_rows.append(action_jacobian(m, z0, t.zeros(2, device=device)))
    J = t.stack(jac_rows)  # [40, 2, D]
    generator = t.Generator(device=device).manual_seed(0)
    out = {}
    for name, y_train in labels.items():
        y = y_train.flatten().to(device)
        best = min((1e-3, 1e-2, 1e-1, 1.0), key=lambda r: float(((x_all[cut:] @ fit_probe(x_all[:cut], y[:cut], r)[0] + fit_probe(x_all[:cut], y[:cut], r)[1] - y[cut:]) ** 2).mean()))
        w, b = fit_probe(x_all, y, best)
        y_test = test_labels[name].flatten().to(device)
        pred = x_test @ w + b
        r2 = 1 - float(((pred - y_test) ** 2).sum() / ((y_test - y_test.mean()) ** 2).sum())
        overlap = float(np.mean([jacobian_overlap(Ji, w) for Ji in J]))
        sensitivity = float((J @ w).abs().amax(-1).mean())  # per action dimension, the larger of the two
        out[name] = {"R2": r2, "overlap": overlap, "sensitivity": sensitivity}
    random_overlap = float(np.mean([jacobian_overlap(J[i % 40], t.randn(J.shape[-1], device=device, generator=generator)) for i in range(200)]))
    out["random direction"] = {"R2": float("nan"), "overlap": random_overlap, "sensitivity": float("nan")}
    return out


probes = probe_table(model)
print(f"{'probe':<26}{'test R2':>9}{'overlap with action span':>26}{'readout change per unit action':>32}")
for name, row in probes.items():
    print(f"{name:<26}{row['R2']:>9.2f}{row['overlap']:>26.3f}{row['sensitivity']:>32.4f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

@@expected_probes@@

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

@@help_probes@@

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

Draw your own goal. Pick the arm's goal joint angles (`GOAL_THETA`, joint 1 between -2.6 and -0.5, joint 2 between -2.2 and 2.2) and where the blob sits in the goal picture, start the arm anywhere, and watch the receding-horizon planner try to get there. Then try `model_shuffled` instead of `model`, or a gain other than 1.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

GOAL_THETA, GOAL_BLOB, START_THETA = [-1.0, 1.0], [0.25, 0.25], [-2.2, -0.8]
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
# ☆ Bonus
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

- **One rendered world.** A two-jointed arm and one grey blob on a dark background. The released V-JEPA 2 was trained on real video.
- **No real robot.** The actions are joint-angle increments in a simulator.
'''
