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

That is the whole system. Before it plans anything, we'll ask the question every planner of this kind depends on: if the goal is a little to one side of the arm, how does the predictor's idea of "close to the goal" depend on the action you take?
You'll draw one picture of that answer, for the predictor we train and for a twin that was never told which action went with which frame, and then you'll build the planners that use it and test them against controls.

We use a world we can draw ourselves: a two-jointed arm on a 64 x 64 picture, with a grey blob drifting about that the arm can't touch. The encoder is the released **V-JEPA 2**, frozen, as in V-JEPA 2-AC.
The predictor is a small transformer *you* train, with teacher-forced and rollout losses on the frozen encoder's features of the frames. Everything the planner uses was learned from random movement.

In this section you will:

- render a world you control and collect random-action data in it, then encode every frame with a frozen V-JEPA 2;
- train an action-conditioned predictor of the next latent, in the style of V-JEPA 2-AC (teacher-forced L1 plus a rollout loss), beside a twin trained on shuffled actions;
- plan by minimising the distance between an imagined latent and a goal image's latent, with the cross-entropy method, open-loop and in a receding-horizon loop that re-plans from the real arm;
- draw the cost landscape of an action: predicted distance to a goal picture, for every candidate action and every goal, with the learned predictor and with its twin, and see what the landscape looks like before you let anything search it;
- build *Plan to a picture*: success rate against search budget for five planners on one set of axes, with a filmstrip of a plan, and ask which of the differences between planners are causal;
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

You'll roll actions out in imagination, draw the cost landscape of one action, search with CEM, and close the loop in three ways: plan once and run blind, re-plan from the real arm at every step, or re-plan from the model's own predictions.

> ##### Learning Objectives
>
> - Implement imagination, a goal cost, elite selection and the cross-entropy method
> - Implement open-loop and receding-horizon control, and compare both with re-planning from imagined states
> - Look at what the predictor has learned about actions, as a cost landscape over goals and actions
> - Compare six planners on the same goals, with a paired interval on the difference and a control that separates feedback from search effort

### 4️⃣ What is actually controllable?

You'll ask which directions of the latent an action can move, with action Jacobians, and compare them with probes for the arm's joints and for the blob.

> ##### Learning Objectives
>
> - Implement an action Jacobian of a learned predictor and the overlap of a direction with its span
> - Test whether a goal picture's nuisance (the blob) changes which plans look best

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict what a smaller search, a much stronger arm, a missing feedback loop and a look-alike nuisance do to a planner's success
> - Predict whether a model that never saw which action was taken has a Jacobian pointing at the arm

### ☆ Bonus

Draw your own goal, read about JEPA-VLA, ACT-JEPA, V-JEPA 2-AC and contrastive world models, and see what this lesson doesn't show.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The exercise tests run on a CPU in seconds. The lesson's own runs need a CUDA GPU: the frozen V-JEPA 2 ViT-L encodes about 15,000 frames, a few small predictors train for a couple of minutes each, and the planners run on the GPU.
A full run took 15 to 18 minutes on an NVIDIA RTX 5090 Laptop GPU with a peak of 4.3 GiB of GPU memory, so a GPU with 6 GB should do.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">encoded 15300 frames into latents of shape (16, 1024) in 74 s</pre>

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
Now train. Each training step samples a batch of 128 windows of 3 actions from random places in random trajectories, and takes an AdamW step. We train two predictors on the same latents:

- **learned**: the loss above, with the true action for every transition;
- **shuffled actions**: the same network, data, targets, loss and steps, but the action of every transition is replaced by the action of a random *other* transition. It has everything except the one thing an action-conditioned model is for.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">learned predictor trained in 142 s
shuffled-action predictor trained in 130 s</pre>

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

The learned predictor with the true action has the lowest error (0.16), clearly below *copy* (0.21). Give it the action of another transition and most of that advantage goes (0.20). So the improvement over copying comes from reading the action.

The shuffled-action predictor (0.19) also beats copy. It can't know which action was taken, but it can still learn what tends to happen next: the blob keeps drifting, and joints near a limit can only move one way.
That is why the comparison to make is not "better than copy" but "better than the same model without the actions".

This is a one-step score. Planning feeds the predictor its own outputs for several steps and then asks which of many actions is best, so the real test comes in Part 3.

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
In each of `iterations` rounds: draw `n_samples` candidates `mean + std * noise` (noise from `torch.randn(..., generator=generator, device=z0.device)`), **clip them to $[-1,1]$**, imagine and score them, keep the `n_elites` best, and set the new mean and std to the elites' mean and
*population* std (`correction=0`, so that a single elite is allowed; add 0.05 to the std so the search never freezes).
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
            mean, std = elites.mean(1), elites.std(1, correction=0) + 0.05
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

Score the *clipped* candidates: what you imagine must be what you would execute. After the loop, `mean` is the plan. `elites.std(1, correction=0)` is the population standard deviation: it is 0 (not NaN) for a single elite.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What has the predictor learned about actions?

Before any search, look at what a planner would be searching. Take a start pose and a goal arm that is the start arm with joint 1 turned by some offset between -0.3 and +0.3 radians.
Now try every action on joint 1 from -1 to +1 (joint 2 stays put, so one step moves the arm by at most 0.3 radians), imagine the result with `imagine`, and score it against the goal's latent with `goal_cost`.
That gives a grid: the goal's offset along one axis, the candidate action along the other, the predicted cost in each cell. We average the grid over 16 start poses.
A far goal costs more than a near one whatever you do, so the picture shows each column *minus its own cheapest cost*: 0 is the best action for that goal, and brighter means worse. We draw it for three conditions on one colour scale:

- the **learned** predictor, with a goal picture that shows the same blob as the start picture;
- its **shuffled-action** twin, with the same goal pictures;
- the **learned** predictor again, with the blob in the goal picture moved by 0.3 of the picture's width.

**Make a prediction first, before you run the cell.** Sketch the learned panel: which action should be cheapest when the goal is 0.15 radians ahead, and what happens to the cheapest action as the goal moves? Then sketch the other two panels: what, if anything, changes from the first?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LANDSCAPE_SHIFTS = np.linspace(-0.3, 0.3, 33)  # how far the goal arm is turned from the start arm, joint 1
LANDSCAPE_ACTIONS = np.linspace(-1, 1, 33)  # the candidate action on joint 1


def cost_landscape(m: ACPredictor, theta: Tensor, blob: Tensor, goal_blob: Tensor) -> np.ndarray:
    """Predicted goal cost [action, goal offset] of every one-step action on joint 1 against every goal offset, averaged over the start poses `theta` [n, 2] (blobs `blob`).
    The goal picture shows the arm turned by the offset, over the blob `goal_blob`."""
    actions = t.zeros(len(theta), len(LANDSCAPE_ACTIONS), 1, 2, device=device)
    actions[:, :, 0, 0] = t.tensor(LANDSCAPE_ACTIONS, dtype=t.float32, device=device)
    grid = np.zeros((len(LANDSCAPE_ACTIONS), len(LANDSCAPE_SHIFTS)))
    with t.no_grad():
        imagined = imagine(m, latent_of(theta, blob), actions)
        for j, shift in enumerate(LANDSCAPE_SHIFTS):
            goal = latent_of(theta + t.tensor([float(shift), 0.0]), goal_blob)
            grid[:, j] = goal_cost(imagined, goal).mean(0).cpu().numpy()
    return grid


generator = t.Generator().manual_seed(11)
landscape_theta = utils.random_theta(16, generator)
landscape_theta[:, 0] = landscape_theta[:, 0].clamp(-2.2, -0.9)  # room to turn joint 1 by 0.3 radians either way
landscape_blob, _ = utils.random_blob(16, generator)
landscape_blob_moved = landscape_blob + t.tensor([0.3, 0.0]) * t.where(landscape_blob[:, :1] < 0.5, 1.0, -1.0)
landscapes = {
    "learned predictor": cost_landscape(model, landscape_theta, landscape_blob, landscape_blob),
    "shuffled-action predictor": cost_landscape(model_shuffled, landscape_theta, landscape_blob, landscape_blob),
    "learned, goal blob moved by 0.3": cost_landscape(model, landscape_theta, landscape_blob, landscape_blob_moved),
}
utils.plot_cost_landscapes(landscapes, LANDSCAPE_SHIFTS, LANDSCAPE_ACTIONS, "How much worse than the best action is each action on joint 1?")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cost_landscape.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Look at the picture before you read on, and write one sentence for each panel.
Then run the next cell, which adds two overlays: the white dashed line is the action that would turn joint 1 by exactly the goal's offset (the offset divided by 0.3, the radians per unit action), and the red dots are the cheapest action in each column of the grid.
It also prints, for each panel, how closely the cheapest action follows the dashed line.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def tracking(grid: np.ndarray) -> tuple[float, float, float]:
    """How the cheapest action of each goal offset follows the action that turns joint 1 by exactly that offset: correlation, mean absolute gap, share of offsets within 0.25."""
    cheapest, ideal = LANDSCAPE_ACTIONS[grid.argmin(0)], LANDSCAPE_SHIFTS / utils.MAX_STEP
    gap = np.abs(cheapest - ideal)
    return float(np.corrcoef(cheapest, ideal)[0, 1]), float(gap.mean()), float((gap <= 0.25).mean())


utils.plot_cost_landscapes(landscapes, LANDSCAPE_SHIFTS, LANDSCAPE_ACTIONS, "The same grids, with the action that turns joint 1 by the goal's offset (dashes) and the cheapest action (dots)", overlay=True)
plt.show()
print(f"{'condition':<34}{'correlation':>13}{'mean gap':>10}{'within 0.25':>13}{'cost range':>14}")
for name, grid in landscapes.items():
    r, gap, share = tracking(grid)
    print(f"{name:<34}{r:>13.2f}{gap:>10.2f}{share:>13.2f}{f'{grid.min():.3f}-{grid.max():.3f}':>14}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cost_landscape_overlay.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">condition                           correlation  mean gap  within 0.25    cost range
learned predictor                          1.00      0.03         1.00   0.079-0.284
shuffled-action predictor                 -0.20      0.94         0.21   0.106-0.232
learned, goal blob moved by 0.3            1.00      0.02         1.00   0.173-0.294</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

**Learned predictor.** A dark diagonal band runs from bottom left to top right: the further ahead the goal is, the larger the cheapest action, and the cheapest action is very nearly the one that turns joint 1 by exactly that offset (correlation 1.00, mean gap 0.03, within 0.25 for every offset).
Nothing told the predictor the arm's geometry; it read it off trajectories of pictures and actions.

**The bright stripe at offset 0.** The latent distance between two pictures of the arm jumps as soon as the arm moves at all, and then flattens: a tiny turn already costs a large share of what a big turn costs.
In every column where the goal differs from the start, all actions therefore share a large floor, which subtracting the column's minimum removes.
At offset 0 the goal picture is the start picture, there is no floor, and moving at all stands out.

**Shuffled-action predictor.** No band.
The panel is nearly flat in the vertical direction: changing the action barely changes the predicted cost, so the cheapest action is decided by small ripples (mostly it sits at the limit, -1) and has nothing to do with the goal (correlation -0.20).
A planner searching this landscape is searching noise.

**Goal blob moved.** The band is still there (correlation 1.00). The raw costs did change: the table's cost range starts at 0.17 instead of 0.08, because no action can move the blob to where the goal picture has it.
Each column of the picture subtracts its own cheapest cost, so this rise doesn't show. Subtracting the minimum can't tell us whether the blob adds the same amount to every action; the panel shows that the cheapest action stays where it was. Part 4 compares whole rankings.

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


def final_error(path: Tensor, goal: Tensor) -> Tensor:
    """Largest joint error [n] of the last pose of each path [n, steps + 1, 2] from the goal pose [n, 2]."""
    return (path[:, -1] - goal).abs().amax(-1)


def replan_from_imagination(m: ACPredictor, probs: dict, goal_lat: Tensor, iterations: int, horizon: int, n_samples: int, n_elites: int, steps: int, gain: float, generator: t.Generator) -> Tensor:
    """The control that separates feedback from search effort: re-plan at every step exactly like the receding-horizon planner (same CEM, same horizon),
    but from the *model's own prediction* of the current latent, never from a new picture. Only the first frame is ever looked at."""
    theta, z = probs["theta0"].clone(), latent_of(probs["theta0"], probs["blob0"])
    path = [theta]
    for k in range(steps):
        action = cem_plan(m, z, goal_lat, min(horizon, steps - k), iterations, n_samples, n_elites, generator)[:, 0]
        theta = arm_step(theta, action.cpu(), gain)
        with t.no_grad():
            z = m(z, action)
        path.append(theta)
    return t.stack(path, 1)


def success_rate(path: Tensor, probs: dict | None = None) -> float:
    """Fraction of the problems of `probs` solved by the joint-angle paths [n, steps + 1, 2]."""
    probs = problems if probs is None else probs
    return float((final_error(path, probs["goal"]) < TOLERANCE).float().mean())


def run(m: ACPredictor, mode: str, iterations: int, probs: dict | None = None, goal_lat: Tensor | None = None, gain: float = 1.0, horizon: int = 4, seed: int = 0, n_samples: int = 48, n_elites: int = 8, steps: int = STEPS) -> Tensor:
    """Run a planner on every problem in `probs` (the goal pictures of `probs`, unless `goal_lat` is given): joint-angle paths [n, STEPS + 1, 2].
    `mode` is "open", "receding", or "imagined" (re-plan every step from the model's own predictions)."""
    probs = problems if probs is None else probs
    if goal_lat is None:
        goal_lat = latent_of(probs["goal"], probs["goal_blob"])
    generator = t.Generator(device=device).manual_seed(seed)
    if mode == "imagined":
        return replan_from_imagination(m, probs, goal_lat, iterations, horizon, n_samples, n_elites, steps, gain, generator)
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
    """`run`, remembered. The key holds the problem set and the plain-number options (gain, seed, ...); `name` must say which model and goal pictures are meant."""
    probs = kwargs.get("probs", problems)
    which_problems = hash(b"".join(probs[k].numpy().tobytes() for k in sorted(probs)))
    key = (name, which_problems, mode, iterations, tuple(sorted((k, v) for k, v in kwargs.items() if isinstance(v, (int, float, str)))))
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">open      gain 1.0: success 0.43
receding  gain 1.0: success 0.72
open      gain 1.3: success 0.20
receding  gain 1.3: success 0.63
(72 s)</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The planner believes the arm moves 0.3 radians per unit of action. At gain 1.3 the real arm moves 30% further than that.

- **Open loop** commits to one plan from the start picture, so the error accumulates: success falls from 0.43 to 0.20.
- **Receding horizon** looks at the arm after every step and plans again from where it really is: 0.72 falls only to 0.63.

It is tempting to say "feedback did that". But the receding-horizon planner also runs ten times as many searches as the open-loop one. The next section adds the control that separates the two.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Plan to a picture

Now we let planners search that landscape, many steps at a time. We sweep the **search budget**, the number of CEM rounds per plan (1, 2, 4), for six planners on the same 120 problems:

- the **receding-horizon** planner with the learned predictor;
- the **greedy** planner: the same, but it imagines only one step ahead instead of four. It is the strongest simple baseline: does imagining further buy anything?
- the **open-loop** planner with the learned predictor;
- **re-planning from imagined states** with the learned predictor: the same search as the receding-horizon planner, at every step, but starting each plan from the model's *own prediction* of where the arm is, never from a new picture.
  It is the control that separates the two things the receding-horizon planner does differently from the open-loop one: it looks at the world again, *and* it searches ten times;
- the **receding-horizon** planner with the **shuffled-action** predictor: the same planner and network, but its model of actions is detached from what actions do;
- **random actions**, which never look at a picture. We also run do-nothing (flat zero actions).

**Make a prediction first:** will the curves of the learned planners rise with more search? Will looking 4 steps ahead beat looking 1 step ahead, and by how much? Where will re-planning from imagined states land: with the open-loop planner (no new pictures), with the receding-horizon planner (the same searches), or in between?
Where will the shuffled-action planner end, and will the random-action planner sit above or below it?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

BUDGETS = [1, 2, 4]
start = time.perf_counter()
success: dict[str, np.ndarray] = {}  # name -> [n_budgets, N_EVAL] success indicators
errors: dict[str, np.ndarray] = {}
for name, m, mode, options in [
        ("receding horizon, learned", model, "receding", {}),
        ("greedy (1-step horizon), learned", model, "receding", {"horizon": 1}),
        ("open loop, learned", model, "open", {}),
        ("replanning from imagined states, learned", model, "imagined", {}),
        ("receding horizon, shuffled actions", model_shuffled, "receding", {}),
    ]:
    paths = [cached(name, m, mode, k, **options) for k in BUDGETS]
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">planner                                   1 it    2 it    4 it    median final error at 4 it
receding horizon, learned                 0.58    0.64    0.72    0.076 rad
greedy (1-step horizon), learned          0.53    0.59    0.58    0.115 rad
open loop, learned                        0.23    0.39    0.43    0.178 rad
replanning from imagined states, learned    0.41    0.42    0.37    0.207 rad
receding horizon, shuffled actions        0.03    0.02    0.00    0.899 rad
random actions                            0.03    0.03    0.03    0.779 rad
do nothing                                0.00    0.00    0.00    0.587 rad
(138 s)</pre>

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
Success is a count of problems out of 120, so each point has a binomial standard error of up to 0.05 (the bands).
That band says how well 120 problems pin down one planner's success rate; it is **not** how much the number would move with another training run or another random search (we measure that below).
Overlapping bands for *different* planners would not tell us much, because the planners were run on the **same** problems. The right interval is on the **paired** difference: for each problem, did planner A succeed where planner B failed?
We resample the problems.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pairs = [
    ("receding learned - greedy learned", "receding horizon, learned", "greedy (1-step horizon), learned"),
    ("receding learned - open loop learned", "receding horizon, learned", "open loop, learned"),
    ("receding learned - imagined replanning", "receding horizon, learned", "replanning from imagined states, learned"),
    ("imagined replanning - open loop", "replanning from imagined states, learned", "open loop, learned"),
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
receding learned - greedy learned        +0.13  [+0.03, +0.23]
receding learned - open loop learned     +0.28  [+0.16, +0.40]
receding learned - imagined replanning   +0.35  [+0.24, +0.46]
imagined replanning - open loop          -0.07  [-0.17, +0.04]
receding learned - receding shuffled     +0.72  [+0.63, +0.79]
receding learned - random actions        +0.69  [+0.61, +0.78]
receding shuffled - random actions       -0.03  [-0.06, +0.00]
goal picture shows the start blob, not another +0.00  [-0.09, +0.10]  (success 0.72)

Success of the controls as the tolerance is loosened (a tolerance this loose rewards wandering):
tolerance (rad)           0.05    0.15     0.3     0.6
receding horizon, learned    0.30    0.72    0.87    0.94
random actions            0.00    0.03    0.08    0.30
do nothing                0.00    0.00    0.00    0.52</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

At 4 iterations the receding-horizon planner with the learned predictor succeeds on 0.72 of the problems, open loop on 0.43, and the same planner with the shuffled-action predictor on 0.00, no better than random actions (0.03).

**Looking against searching.** *Replanning from imagined states* searches just as often as the receding-horizon planner, but never gets a new picture.
It reaches 0.37, which is 0.35 below looking at the real arm (paired interval 0.24 to 0.46): with the same search effort, fresh observations help.
Against open loop (0.43) the paired difference is -0.07, interval -0.17 to +0.04. That comparison also changes the horizon (4 steps at a time against one 10-step plan), and an interval like this shows no gain from the extra searches, not that they are worth nothing.

**The tolerance matters.** At 0.6 radians, doing nothing "succeeds" on 0.52 of the problems, because many goals start that close. At 0.15 radians doing nothing never succeeds and random actions rarely do.

**The blob.** Showing the goal with the blob where the start picture has it changes success by 0.00 (interval -0.09 to +0.10). That rules out a large effect of the mismatched blob, not one of a few points.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How much would another run move these numbers?

The bands above are binomial standard errors over problems. They do not include two other sources of variation: the **search** (CEM draws random candidates) and the **training** of the predictor.
We measure the first for the headline planner, the learned receding-horizon planner with 4 iterations, by running it with three search seeds on the same predictor and problems.
The second we do *not* measure here (it would mean training the predictor again, for minutes per seed), so everything below describes one trained predictor.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

start = time.perf_counter()
search_seeds = {seed: success_rate(run(model, "receding", 4, seed=seed)) for seed in (0, 1, 2)}
values = list(search_seeds.values())
print("search seeds 0, 1, 2:  " + "  ".join(f"{v:.3f}" for v in values) + f"    mean {np.mean(values):.3f}, largest distance from the mean {np.abs(np.array(values) - np.mean(values)).max():.3f}")
print(f"({time.perf_counter() - start:.0f} s)")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">search seeds 0, 1, 2:  0.717  0.675  0.758    mean 0.717, largest distance from the mean 0.042
(95 s)</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The three search seeds give 0.72, 0.68 and 0.76: within 0.04 of their mean, with the same predictor and the same problems.
The paired intervals above resample problems with one search seed per planner, so they don't include this variation.
A difference of a few points could come from a new random search. The differences between the receding-horizon planner and open loop, imagined replanning or shuffled actions (0.28 or more) are several times the spread seen here.

This says nothing about a second training run, which we didn't do.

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

Top row: the learned planner's arm closes on the faint goal arm, with the largest joint error falling from 0.75 to 0.13 radians, inside the 0.15 tolerance. It doesn't go in a straight line: the error sits near 0.34 for a few steps before the last correction.

Bottom row: the shuffled-action planner moves the arm just as confidently, but not towards anything. Its error goes up and down and ends at 0.56.

In both rows the grey blob in the frames is not where the goal picture has it, and no action could put it there.

</details>

## Summary of 3️⃣

- Imagining is the predictor applied repeatedly to its own output; scoring is the L1 distance to the goal's latent; CEM searches without gradients.
- A planner is judged on the *real* world, with the true joint angles, on problems it has never seen, and against controls that never look at the picture and one that looks but has no model of actions.
- At gain 1.3 the receding-horizon planner kept most of its success while open loop lost much of it. The two also differ in how much they search; Q3 of the quiz separates looking again from searching again.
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
The goal picture has a different blob in it, and the planner still works.
Part 3 measured *that* (the goal's blob can be elsewhere, at no cost we could detect), and it is tempting to explain it as follows:
part of the L1 distance between an imagined latent and the goal latent depends on the arm, which actions can change, and part depends on the blob, which no action can touch, so the blob is a floor under every candidate's cost and a floor doesn't change which candidate is cheapest.
That explanation makes two claims we haven't tested: the blob moves the latent a lot, and it moves every candidate's cost alike. We'll test both.

First, how much does the blob move the latent? We can test that with interventions on a picture, and measure the latent distance to the original picture:

- move **only the blob**, by 0.3 of the picture width, with the arm untouched;
- move **only the arm**, by 0.3 radians in one joint (a single maximal action), with the blob untouched.

**Make a prediction first:** which of these moves the frozen V-JEPA 2 latent more, by L1 distance: the blob moved by a third of the picture, or joint 1 turned by 0.3 radians, or joint 2?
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

Moving only the blob changes the latent about as much (0.18) as turning joint 2 by 0.3 radians (0.18), and less than turning joint 1 (0.26). The encoder's noise floor is zero: the same picture gives the same latent.

So the blob is far from invisible to the latent space, and an L1 goal cost does pay for it. Whether that matters for planning is a different question: does it change *which actions look best*? That is the next experiment.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the blob change which plans look best?

The second claim is about *rankings*. Take 128 random four-step action sequences for each of the 120 problems of Part 3 and score them all with `imagine` and `goal_cost` against four goal pictures: the real one (the goal arm with its own blob), and three variants that change one thing at a time:

- the goal arm with the **blob copied from the start picture** (the blob is where the arm's own frames have it);
- the goal arm with the blob **somewhere else entirely** (another problem's blob);
- the goal arm turned by 0.3 radians in joint 1, for scale: a change that *should* reorder the candidates.

If the blob were only a floor, the cost of every candidate would change by the same amount and the ranking would be identical.
We measure how much the ranking changes with the Spearman rank correlation between the candidates' costs under the two goals, and with how many of the 8 best candidates (of 128) under the real goal are still among the 8 best under the variant.

**Make a prediction first:** will the two blob variants reorder the candidates less than turning the goal arm by 0.3 radians, about as much, or more?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def ranks(cost: Tensor) -> Tensor:
    """Rank of every candidate's cost within its problem: [n, N], 0 for the cheapest."""
    return cost.argsort(1).argsort(1).float()


def spearman(a: Tensor, b: Tensor) -> Tensor:
    """Rank correlation [n] between two cost tables [n, N] of the same candidates."""
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
    return (ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1))


def ranking_changes(m: ACPredictor, probs: dict, n_candidates: int = 128, top: int = 8, seed: int = 3) -> dict[str, tuple]:
    """For each variant of the goal picture: the rank correlation and the top-`top` overlap with the costs against the real goal picture."""
    g = t.Generator().manual_seed(seed)
    candidates = (t.rand(len(probs["theta0"]), n_candidates, 4, 2, generator=g) * 2 - 1).to(device)
    with t.no_grad():
        imagined = imagine(m, latent_of(probs["theta0"], probs["blob0"]), candidates)
        cost = lambda theta, blob: goal_cost(imagined, latent_of(theta, blob)).cpu()
        other_blob, _ = utils.random_blob(len(probs["theta0"]), t.Generator().manual_seed(77))
        turned = utils.clip_theta(probs["goal"] + t.tensor([0.3, 0.0]) * t.where(probs["goal"][:, :1] < -1.5, 1.0, -1.0))
        real = cost(probs["goal"], probs["goal_blob"])
        variants = {
            "blob copied from the start picture": cost(probs["goal"], probs["blob0"]),
            "blob somewhere else": cost(probs["goal"], other_blob),
            "goal arm turned by 0.3 rad (for scale)": cost(turned, probs["goal_blob"]),
        }
    best = real.topk(top, largest=False).indices
    out = {}
    for name, c in variants.items():
        kept = t.tensor([len(set(b.tolist()) & set(v.tolist())) / top for b, v in zip(best, c.topk(top, largest=False).indices)])
        rho = spearman(real, c)
        out[name] = (float(rho.mean()), float(rho.quantile(0.1)), float(kept.mean()), float((c - real).mean()))
    return out


ranking_rows = ranking_changes(model, problems)
print(f"{'goal picture variant':<42}{'rank correlation':>18}{'(10th percentile)':>19}{'top-8 kept':>12}{'mean cost change':>18}")
for name, (rho, rho10, kept, shift) in ranking_rows.items():
    print(f"{name:<42}{rho:>18.2f}{rho10:>19.2f}{kept:>12.2f}{shift:>+18.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">goal picture variant                        rank correlation  (10th percentile)  top-8 kept  mean cost change
blob copied from the start picture                      0.97               0.94        0.83            -0.024
blob somewhere else                                     0.96               0.91        0.81            -0.001
goal arm turned by 0.3 rad (for scale)                  0.43              -0.16        0.12            -0.008</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Changing the blob in the goal picture leaves the ranking of the 128 candidates nearly intact (rank correlation 0.97 and 0.96, about 0.8 of the 8 best kept). Turning the goal arm by 0.3 radians reorders them (0.43, and 0.12 of the 8 best kept).

A pure floor, the same cost added to every candidate, would give exactly 1 in both blob rows. We get close to 1, not 1: the blob shifts the costs of different candidates slightly differently, rarely enough to reorder them much.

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


`fit_probe(x, y, ridge)` fits ridge regression of a target `y` `[n]` on features `x` `[n, D]` and returns the weight vector `[D]` and the bias. Centre `x` and `y` by their means.
Ridge regression minimises $\|X_cw-y_c\|^2+\lambda n\|w\|^2$ over $w$, where $X_c$ and $y_c$ are the centred features and target and $\lambda=$ `ridge`.
Setting the gradient to zero gives $w=(X_c^\top X_c+\lambda nI)^{-1}X_c^\top y_c$, a $D\times D$ system: with $D=16384$ features that is far too big, and we only have $n=3000$ samples.
**Work out for yourself** a form that solves an $n\times n$ system instead (hint: the weights are a combination of the data points, $w=X_c^\top\alpha$; substitute and solve for $\alpha$). Then the bias is $b=\bar y-\bar x\cdot w$.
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

If $w=X_c^\top\alpha$, the normal equations become $(X_cX_c^\top+\lambda nI)\alpha=y_c$: one `t.linalg.solve` of an `n x n` system, then one matrix-vector product with `xc.T`.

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


`jacobian_overlap(J, w)` returns a float in $[0,1]$: the norm of the projection of `w` onto the span of the rows of `J`, divided by the norm of `w`.
The rows of `J` need not be orthogonal, and need not even be independent (a predictor that ignores one action dimension has a row of zeros, and two rows can be copies of each other), so take an orthonormal basis of their *span*: the left singular vectors of `J.T` (`torch.linalg.svd(J.T, full_matrices=False)`) whose singular value is above $10^{-4}$ times the largest.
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
    u, s, _ = t.linalg.svd(J.T, full_matrices=False)
    q = u[:, s > 1e-4 * s[0]]  # a basis of the span: directions whose singular value is ~0 are not in it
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

The columns of `u` you keep are an orthonormal basis of the span of the rows of `J`, so the projection of `w` onto the span has length `|q.T @ w|`. Why not `qr`? It returns a column for every row of `J`, even a redundant one, so it would invent directions the actions cannot reach.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now put the pieces together. We fit four probes on the training latents (the penalty chosen on the last 20% of the training trajectories, R² reported on the held-out test trajectories), take the action Jacobian at each of 40 test frames, and compute for each probe (averaged over those frames)

- the **overlap** of its direction with the Jacobian's span;
- the same overlap for random directions in latent space, which is the number to beat (a random direction overlaps a 2-dimensional span by only about $\sqrt{2/D}\approx0.011$);
- the probe's **response to actions**: how much the probe's readout of the *predicted* next latent changes per unit action, divided by the standard deviation of the quantity over the test frames, so that radians and picture widths become the same unit (fractions of the quantity's spread).
  The overlap says which direction an action moves the latent in; the response says how far.

Each overlap is averaged over 40 test frames, and we report it with its standard error over those frames (the random-direction row averages over 200 random directions).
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
        out[name] = {"w": w, "R2": r2, "spread": float(y_test.std())}
    return out


def probe_table(m: ACPredictor, probes: dict[str, dict]) -> dict[str, dict[str, float]]:
    """How each probe direction relates to the action Jacobian of `m`, over 40 test frames: overlap (mean, standard error) and response in spreads per unit action."""
    J = t.stack([action_jacobian(m, z_test[i, 0].float(), t.zeros(2, device=device)) for i in range(40)])  # [40, 2, D]
    generator = t.Generator(device=device).manual_seed(0)
    out = {}
    for name, p in probes.items():
        overlaps = np.array([jacobian_overlap(Ji, p["w"]) for Ji in J])
        out[name] = {
            "R2": p["R2"],
            "overlap": float(overlaps.mean()),
            "overlap_se": float(overlaps.std(ddof=1) / np.sqrt(len(overlaps))),
            "response": float((J @ p["w"]).abs().amax(-1).mean() / p["spread"]),  # the larger of the two action dimensions
        }
    random_overlaps = np.array([jacobian_overlap(J[i % 40], t.randn(J.shape[-1], device=device, generator=generator)) for i in range(200)])
    out["random direction"] = {"R2": float("nan"), "overlap": float(random_overlaps.mean()), "overlap_se": float(random_overlaps.std(ddof=1) / np.sqrt(200)), "response": float("nan")}
    return out


probes = fit_probes()
probe_rows = probe_table(model, probes)
print(f"{'probe':<26}{'test R2':>9}{'overlap with action span (+/- s.e.)':>40}{'response (spreads per unit action)':>36}")
for name, row in probe_rows.items():
    overlap_text = "%.3f +/- %.3f" % (row["overlap"], row["overlap_se"])
    print(f"{name:<26}{row['R2']:>9.2f}{overlap_text:>40}{row['response']:>36.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">probe                       test R2     overlap with action span (+/- s.e.)  response (spreads per unit action)
joint 1 (controllable)         1.00                         0.059 +/- 0.003                               0.323
joint 2 (controllable)         0.97                         0.015 +/- 0.001                               0.179
blob x (nuisance)              0.98                         0.009 +/- 0.001                               0.126
blob y (nuisance)              0.98                         0.007 +/- 0.001                               0.093
random direction                nan                         0.010 +/- 0.000                                 nan</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

All four quantities can be read out of the latent (test R2 of 0.97 or more), the blob as well as the arm. Readable is not the same as controllable.

- **Overlap** asks how much of each probe's direction lies in the directions the action can push the prediction. Compare with a random direction (0.010), not with zero.
  Joint 1 is six times that (0.059), joint 2 is slightly above it (0.015), and the two blob directions are at or below it (0.009 and 0.007).
- **Response** asks how much the probe's reading moves per unit of action, in units of that quantity's own spread. Joint 1 moves most (0.32), then joint 2 (0.18).
  The blob readings are not zero (0.13 and 0.09). One possible reason is that the blob probes also use features that the arm changes; we didn't test that.

So the two measures agree on the order, and neither gives a clean "controllable or not" switch. A low overlap on its own is weak evidence.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- The goal picture carries a nuisance (the blob) that the actions cannot change. Whether it changes *which plans look best* is something to measure, with identical candidates scored against different goal pictures, not something to assume from the success rate.
- An action Jacobian turns "what can the actions do?" into a subspace of latent space. A probe's overlap with that subspace (which direction) and its response to actions in units of its own spread (how far) are two different questions, and each needs an uncertainty and a control.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Draw your own goal. Pick the arm's goal joint angles (`GOAL_THETA`, joint 1 between -2.6 and -0.5, joint 2 between -2.2 and 2.2) and where the blob sits in the goal picture, start the arm anywhere (`play(start_theta)`), and watch the receding-horizon planner try to get there.
The cell shows a short move and a longer one, with the error after every step.
Then try `model_shuffled` instead of `model`, or a gain other than 1.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

GOAL_THETA, GOAL_BLOB = [-1.4, 0.4], [0.25, 0.25]
LANDING_STARTS = [[-1.7, 0.2], [-1.6, 0.3], [-1.5, 0.1]]  # short moves: we show the first one that ends inside the tolerance
FAR_START = [-1.9, -0.2]
USER_GAIN, USER_MODEL = 1.0, model


def play(start_theta: list[float]) -> tuple[Tensor, list[float]]:
    """Plan from `start_theta` to the goal you drew: the frames [11, 3, 64, 64] and the largest joint error after every step."""
    start_blob, goal = t.tensor([[0.7, 0.7]]), t.tensor([GOAL_THETA])
    vel = t.tensor([[0.014, -0.01]])
    path = run_planner(
        USER_MODEL, latent_of, t.tensor([start_theta]), start_blob, vel, latent_of(goal, t.tensor([GOAL_BLOB])), "receding",
        horizon=4, iterations=4, n_samples=48, n_elites=8, steps=10, gain=USER_GAIN, generator=t.Generator(device=device).manual_seed(0),
    )
    blob_path = [start_blob]
    for _ in range(10):
        b, vel = utils.drift_blob(blob_path[-1], vel)
        blob_path.append(b)
    return render_state(path[0], t.cat(blob_path)), [float((path[0, k] - goal[0]).abs().max()) for k in range(11)]


for start in LANDING_STARTS:
    near_video, near_errors = play(start)
    if near_errors[-1] < TOLERANCE:
        break
far_video, far_errors = play(FAR_START)
user_errors = {"short move": near_errors, "longer move": far_errors}
for name, errs in user_errors.items():
    print(f"{name:<12} error after steps 0 to 10: " + " ".join(f"{e:.2f}" for e in errs))
goal_picture = render_state(t.tensor([GOAL_THETA]), t.tensor([GOAL_BLOB]))[0]
utils.plot_filmstrip({"short move": near_video, "longer move": far_video}, goal_picture, (0, 2, 4, 6, 8, 10), "Receding-horizon plans to a goal you drew (the goal is drawn faintly over every frame)", user_errors)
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

**Scoring.** The right interval earns full points and any other interval earns nothing; a ranking earns one point for each pair of runs you order correctly. There are 15 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline and the bands.** Every question changes one call from this lesson. The key runs use a **fresh set of 120 held-out problems**, not the ones you planned on in Part 3.
On it, the baseline (the receding-horizon planner, 4 CEM iterations, 48 candidates per iteration, the learned predictor) succeeds on 0.73; the same planner with the shuffled-action predictor, on 0.04; random actions, on 0.03.
The interval edges and rankings were fixed from a pilot of the same runs on different problem sets, *before* these key runs; the key runs are the check, and the notebook stops if they disagree with the key. Q4's ranking is also checked on four more search seeds.
Q4 is not a blind prediction on our side: an earlier version of it was replaced after these problems had been run, because its result straddled an edge.
In Part 3, three search seeds put the headline success within 0.04 of their mean (we did not retrain the predictor), so an answer that is right only by a hair is not one to rely on.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Fewer candidates &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 `cem_plan` drew 48 candidate action sequences per iteration and kept the 8 best.

**This question changes.** The search: 8 candidates per iteration, keeping the best 2; everything else as in the baseline (receding horizon, learned predictor, 4 iterations).

```diff
- run(model, "receding", 4)
+ run(model, "receding", 4, n_samples=8, n_elites=2)
```

**What is the success rate?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.40 | 0.40 to 0.62 | 0.62 to 0.80 | 0.80 or above |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. A much stronger arm &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you made the real arm 30% stronger without telling the model, and the receding-horizon planner coped.

**This question changes.** The real actuator gain: 2.0, so every action moves a joint 2 times as far as the model believes (the arm's joint limits are the same).

```diff
- run(model, "receding", 4, gain=1.3)
+ run(model, "receding", 4, gain=2.0)
```

**What is the success rate of the receding-horizon planner?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.40 | 0.40 to 0.62 | 0.62 to 0.80 | 0.80 or above |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Looking again, or only searching again? &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At gain 1.3, which the model doesn't know about, you ran the open-loop planner and the receding-horizon planner in Part 3.
You also built *re-planning from imagined states*: the same search at every step as the receding-horizon planner, starting each plan from the model's own prediction of the arm instead of a new picture.

**This question changes.** The planner, at the real gain 1.3: you have run two of these three at this gain, but never the third.

```diff
- run(model, "receding", 4, gain=1.3)
+ run(model, "open", 4, gain=1.3)        # A
+ run(model, "imagined", 4, gain=1.3)    # B
+ run(model, "receding", 4, gain=1.3)    # C
```

**Rank the three success rates, lowest to highest**, writing your order in the form `Z < X = Y` (with your own run letters), with `=` for two within 0.2 of each other.
A is the open-loop planner, B re-plans from imagined states, C is the receding-horizon planner.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Colour or size? &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The blob in every picture was a small grey disc of radius 0.07 (the picture is 1 wide), and in Part 4 you measured how much moving it changes the cost of identical plans. The upper arm is red.

**This question changes.** The look of the blob, in every picture the planner sees (the model and the encoder are unchanged):

```diff
- run(model, "receding", 4)
+ with blob_look(radius, color):   # sets utils.BLOB_RADIUS and utils.BLOB_COLOR inside the block, then restores them
+     goal_lat = latent_of(goal, goal_blob)          # the goal picture is drawn again with this blob
+     run(model, "receding", 4, goal_lat=goal_lat)   # and so is every frame the planner looks at
```

| run | radius | colour | |
|---|---|---|---|
| A | 0.07 | (0.45, 0.45, 0.45) | as in the lesson |
| B | 0.07 | (0.9, 0.2, 0.2) | same size, the colour of the upper arm |
| C | 0.20 | (0.45, 0.45, 0.45) | grey, but with a radius of 0.2 |

`blob_look` is a few lines in the cell that runs the key, below. Assigning your own names `BLOB_RADIUS` or `BLOB_COLOR` in the notebook would change nothing: the renderer reads the ones in `utils`.

**Rank the success rates of the receding-horizon planner in A, B and C, lowest to highest**, writing your order in the form `Z < X = Y` (with your own run letters), with `=` for two within 0.2 of each other.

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

**What is the overlap of the shuffled predictor's action span with the joint-1 probe direction** (mean over the 40 test frames)?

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
    "Q3": "",  # the form is "Z < X = Y", with your run letters, lowest first
    "Q4": "",  # the form is "Z < X = Y", with your run letters, lowest first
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
# ! TAGS: [main]

quiz = Quiz({
    "Q1": Interval("c", points=3),
    "Q2": Interval("b", points=3),
    "Q3": Ranking("A = B < C"),
    "Q4": Ranking("C < A = B"),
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

**Answer: c.** With 8 candidates and 2 elites the planner succeeds on 0.55 of the fresh problems, against 0.73 with 48 candidates.

**The mental model.** CEM's quality depends on how well a round of samples covers the action sequences. Eight samples of a four-step plan for two joints cover little, and the planner still succeeds on more than half of the problems. It also looks again after every step, but we didn't run 8 candidates without that, so we can't say how much of the success is owed to it.

If you chose a or b you expected success to collapse with a much smaller search; it did not. If you chose d or e, remember that success rose with the number of CEM iterations in Part 3: the search budget does matter.

</details>

<details>
<summary>Reveal - Q2: a much stronger arm</summary>

**Answer: b.** At gain 2.0 success is 0.23, against 0.73 at gain 1.0 (random actions at gain 2.0: 0.02).

**The mental model.** Re-planning corrects where the arm *is*, not what the model *believes about actions*. At gain 1.3 the planner still did well in Part 3; at gain 2.0 it mostly fails.
A likely reason is that every step goes twice as far as planned, so near the goal the arm jumps past it, but we didn't inspect the paths.

If you chose d or e you extrapolated the small drop at gain 1.3 too far. If you chose a, note that it still does much better than random actions.

</details>

<details>
<summary>Reveal - Q3: looking again, or only searching again?</summary>

**Answer: A = B < C.** At gain 1.3: open loop 0.19, imagined re-planning 0.15, receding horizon 0.63.

**The mental model.** Imagined re-planning searches at every step, but from states the model made up with the wrong gain. It never sees that the real arm went further, so nothing corrects the error, as in open loop.

If you put B between A and C, you gave credit to the extra searching. Part 3's control at gain 1.0 showed no gain from searching again without a new picture.

</details>

<details>
<summary>Reveal - Q4: colour or size?</summary>

**Answer: C < A = B.** Success is 0.73 with the small grey blob, 0.66 with the small red one and 0.32 with the large grey one. Over search seeds 0 to 4, giving the small blob the arm's colour costs between 0.02 and 0.09 (red is below grey on all five seeds, but inside the 0.2 margin that counts as a tie), and making the grey blob large costs at least 0.33.

**The mental model.** A blob's colour matching the arm is what would confuse a person looking for "the red thing". The planner compares whole latents, and there the *size* of what no action can move mattered far more than its colour.
We measured success, not rankings or what the encoder attends to, so why the large blob hurts is open.

If you put B below A, you expected the planner to confuse a small red disc with the arm. If you put C level with them, you took Part 4's small-blob result to hold for any blob.

</details>

<details>
<summary>Reveal - Q5: the shuffled model's Jacobian</summary>

**Answer: a.** The shuffled-action predictor's overlap with the joint-1 direction is 0.008, against 0.059 for the learned predictor and 0.010 for a random direction.

**The mental model.** Trained with actions that carry no information, the predictor's action span is no closer to the joint-1 direction than a random direction is.
Overlap is about direction only: it doesn't say how strongly the shuffled predictor reacts to an action. The joint angle is just as readable from the latent, so this is a property of the *predictor*, not of the encoder.

If you chose d or e, you took "the probe reads joint 1 well" to mean "the model can control joint 1".

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q2 is the cheapest: it needs only the planner you already built.

```python
print(success_rate(run(model, "receding", 4, gain=2.0)))
```

(That is on the problems of Part 3; the key runs below use a fresh set.)

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reruns all the key runs on the fresh problems and draws the figure below. You don't need to run it.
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


@contextmanager
def blob_look(radius: float, color: tuple):
    old = utils.BLOB_RADIUS, utils.BLOB_COLOR
    utils.BLOB_RADIUS, utils.BLOB_COLOR = radius, color
    try:
        yield
    finally:
        utils.BLOB_RADIUS, utils.BLOB_COLOR = old


started = time.perf_counter()
quiz_problems = make_problems(N_EVAL, seed=3131)  # a fresh set: the edges below were fixed on pilots with two other problem sets
quiz_goal = latent_of(quiz_problems["goal"], quiz_problems["goal_blob"])


def quiz_success(m: ACPredictor, mode: str, **kwargs) -> float:
    kwargs.setdefault("goal_lat", quiz_goal)
    return success_rate(run(m, mode, 4, probs=quiz_problems, **kwargs), quiz_problems)


q_base, q_shuffled = quiz_success(model, "receding"), quiz_success(model_shuffled, "receding")
q_random = {gain: success_rate(scripted_path(quiz_problems, "random", gain=gain), quiz_problems) for gain in (1.0, 2.0)}
q1_value = quiz_success(model, "receding", n_samples=8, n_elites=2)
q2_value = quiz_success(model, "receding", gain=2.0)
q3_values = {name: quiz_success(model, mode, gain=1.3) for name, mode in (("A", "open"), ("B", "imagined"), ("C", "receding"))}
BLOB_LOOKS = {"A": (0.07, (0.45, 0.45, 0.45)), "B": (0.07, (0.9, 0.2, 0.2)), "C": (0.2, (0.45, 0.45, 0.45))}
q4_seeds: dict[str, list[float]] = {}  # blob look -> success for search seeds 0 to 4
for name, look in BLOB_LOOKS.items():
    with blob_look(*look):
        look_goal = latent_of(quiz_problems["goal"], quiz_problems["goal_blob"])
        q4_seeds[name] = [quiz_success(model, "receding", goal_lat=look_goal, seed=seed) for seed in range(5)]
q4_values = {name: values[0] for name, values in q4_seeds.items()}
with blob_look(0.2, (0.45, 0.45, 0.45)):
    big_goal = latent_of(quiz_problems["goal"], quiz_problems["goal_blob"])  # only this picture has the large blob
q4_goal_only = [quiz_success(model, "receding", goal_lat=big_goal, seed=seed) for seed in range(5)]
q5_rows = probe_table(model_shuffled, probes)
q5_value, q5_learned = q5_rows["joint 1 (controllable)"]["overlap"], probe_rows["joint 1 (controllable)"]["overlap"]
print(f"baseline (learned, receding, 4 iterations, 48 candidates): {q_base:.3f}   shuffled-action predictor: {q_shuffled:.3f}   random actions: {q_random[1.0]:.3f}")
print(f"Q1: 8 candidates, 2 elites: {q1_value:.3f}")
print(f"Q2: gain 2.0: {q2_value:.3f}   (random actions at gain 2.0: {q_random[2.0]:.3f})")
print(f"Q3: success at gain 1.3, open loop / imagined re-planning / receding horizon: {q3_values['A']:.3f} / {q3_values['B']:.3f} / {q3_values['C']:.3f}")
print(f"Q4: success with blob A (grey, 0.07) / B (red, 0.07) / C (grey, 0.2): {q4_values['A']:.3f} / {q4_values['B']:.3f} / {q4_values['C']:.3f}")
print("Q4 control: large blob in the goal picture only, search seeds 0 to 4: " + "  ".join(f"{v:.3f}" for v in q4_goal_only))
for name, values in q4_seeds.items():
    print(f"Q4: blob {name}, search seeds 0 to 4: " + "  ".join(f"{v:.3f}" for v in values))
print(f"Q5: shuffled predictor, joint-1 overlap: {q5_value:.3f}   (learned predictor: {q5_learned:.3f}; random direction: {q5_rows['random direction']['overlap']:.3f})")
print(f"key runs took {time.perf_counter() - started:.0f} s")
if t.cuda.is_available():
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
axes[0].bar(["48 candidates", "8 candidates"], [q_base, q1_value], color=["#6aa6d8", "#1b6ca8"])
axes[0].set(title="Q1: search size", ylabel="success rate", ylim=(0, 1))
axes[1].bar(["gain 1.0", "gain 2.0"], [q_base, q2_value], color=["#6aa6d8", "#c0392b"])
axes[1].set(title="Q2: actuator gain", ylim=(0, 1))
axes[2].bar(["open loop", "imagined", "receding"], [q3_values[k] for k in "ABC"], color=["#e59866", "#8e44ad", "#1b6ca8"])
axes[2].set(title="Q3: planner at gain 1.3", ylim=(0, 1))
axes[3].bar(["A: grey", "B: red", "C: large"], [q4_values[k] for k in "ABC"], color=["#6aa6d8", "#c0392b", "#7f8c8d"])
axes[3].set(title="Q4: look of the blob", ylim=(0, 1))
axes[4].bar(["learned", "shuffled", "random direction"], [q5_learned, q5_value, q5_rows["random direction"]["overlap"]], color=["#1b6ca8", "#c0392b", "#7f8c8d"])
axes[4].set(title="Q5: overlap with joint-1 probe")
fig.tight_layout()
plt.show()
# The written key must match what these runs produced. The edges were fixed before these runs, on a pilot with other problems.
EDGES = {'Q1': [0.15, 0.4, 0.62, 0.8], 'Q2': [0.15, 0.4, 0.62, 0.8], 'Q5': [0.03, 0.05, 0.08, 0.15]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
for seed in range(5):
    q4_key = Ranking.from_values({name: values[seed] for name, values in q4_seeds.items()}, eps=0.2).key_text
    assert quiz.questions["Q4"].grade(q4_key)[0] == quiz.questions["Q4"].out_of, f"Q4: the key says {quiz.questions['Q4'].key_text}, search seed {seed} says {q4_key}"
q3_key = Ranking.from_values(q3_values, eps=0.2).key_text
assert quiz.questions["Q3"].grade(q3_key)[0] == quiz.questions["Q3"].out_of, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {q3_key}"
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">baseline (learned, receding, 4 iterations, 48 candidates): 0.733   shuffled-action predictor: 0.042   random actions: 0.033
Q1: 8 candidates, 2 elites: 0.550
Q2: gain 2.0: 0.233   (random actions at gain 2.0: 0.017)
Q3: success at gain 1.3, open loop / imagined re-planning / receding horizon: 0.192 / 0.150 / 0.633
Q4: success with blob A (grey, 0.07) / B (red, 0.07) / C (grey, 0.2): 0.733 / 0.658 / 0.317
Q4 control: large blob in the goal picture only, search seeds 0 to 4: 0.408  0.475  0.383  0.450  0.400
Q4: blob A, search seeds 0 to 4: 0.733  0.725  0.658  0.692  0.667
Q4: blob B, search seeds 0 to 4: 0.658  0.633  0.575  0.675  0.617
Q4: blob C, search seeds 0 to 4: 0.317  0.317  0.283  0.300  0.333
Q5: shuffled predictor, joint-1 overlap: 0.008   (learned predictor: 0.059; random direction: 0.010)
key runs took 392 s
Peak GPU memory of this whole run: 4.3 GiB
The key matches the runs: {'Q1': 'c', 'Q2': 'b', 'Q3': 'A = B &lt; C', 'Q4': 'C &lt; A = B', 'Q5': 'a'}</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

One panel per question. **Q1:** success with 48 and with 8 candidates. **Q2:** success at gain 1.0 and gain 2.0. **Q3:** success of the open-loop planner, of re-planning from imagined states, and of the receding-horizon planner at gain 1.3.
**Q4:** success with the three blobs. **Q5:** the overlap of the joint-1 probe with the action span of the learned and the shuffled predictor, and of a random direction.

</details>

## What this quiz tested

- **Q1, search size:** fewer candidates cost success (0.55 against 0.73), and the planner stays well above chance.
- **Q2, a wrong model of the arm:** re-planning absorbs a gain of 1.3, not of 2.0 (0.23).
- **Q3, where the feedback comes from:** at gain 1.3 a new observation helps (0.63); searching again from imagined states showed no gain over open loop (0.15 and 0.19).
- **Q4, a distractor's colour and size:** colour changed little, size a great deal.
- **Q5, readable against controllable:** without action labels, the action span misses the joint direction (0.008, like a random direction).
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

- **The predictor learned what actions do.** With it, the planner reaches the goal picture on 0.72 of 120 problems at 4 CEM iterations. Its shuffled-action twin, same architecture and data, reaches 0.00, and random actions 0.03. Its one-step cost landscape has a diagonal valley; the twin's has none.
- **Looking again helps.** With the same search effort, re-planning from the real arm reaches 0.72 and re-planning from the model's own predictions 0.37.
- **The drifting blob barely reorders plans here.** It changes the latent about as much as a joint turn, yet candidate rankings keep a rank correlation of 0.96 or more, against 0.43 when the goal arm turns by 0.3 radians.
  The success interval for the mismatched blob (-0.09 to +0.10) rules out a large effect, not a small one.
- **More search helps the receding-horizon planner slowly** (0.58, 0.64, 0.72 at 1, 2 and 4 iterations) and did not help imagined re-planning.

## What this lesson doesn't show

- **One rendered world.** A two-jointed arm and one grey blob on a dark background. V-JEPA 2 was trained on real video, and real robot cameras show clutter, shadows and other arms.
- **No real robot.** The actions are joint-angle increments in a simulator with a known gain. V-JEPA 2-AC trains its predictor on robot data and plans end-effector motions with a real arm, and its released checkpoint is a different model from the predictor you trained here.
- **Few seeds.** One trained predictor, three search seeds for the headline planner, and paired intervals that resample problems only, not search seeds. We never retrained the predictor, so a small difference between planners might not survive a second training run.
- **A ceiling we didn't explain.** With 4 CEM iterations, 28% of the problems fail at a 0.15 radian tolerance and 13% still fail at 0.3. We didn't test whether it's the pooled 4 x 4 cells, the amount of training data or the L1 cost.
  One lead, also untested, is the shape of that distance (the stripe in the cost landscape): if it rises steeply at first and then flattens, being nearly at the goal costs not much less than being far from it.
- **Success is a threshold.** We report success at one tolerance and the median final error, and we controlled for do-nothing and random actions. A different tolerance, a different goal distribution or a longer episode would move every number.

## Further research

- **Find the ceiling.** Pool to 8 x 8 cells, train on four times the data, or replace the L1 goal cost with one that ignores the cells where the blob is. Which of them moves the 0.15 radian success rate?
- **Replace the frozen encoder.** Train the I-JEPA of [14.1](../part1_ijepa_from_scratch/14.1_I-JEPA_from_Scratch_exercises.ipynb) on this world's frames, plan in its latent, and compare with V-JEPA 2 on the same problems.
- **Make the nuisance hard.** Try a faster blob, more than one, or one drawn on top of the arm. Which of them breaks the planner, and does a predictor trained *with* such blobs cope?
- **Learn a cost.** The planner scores imagined latents by L1 distance to the goal. Train a small head to predict the true joint error from a pair of latents and plan with that instead.

## Reading

- Assran et al., *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning* (2025): the action-conditioned V-JEPA 2-AC that this lesson imitates, with its teacher-forcing and rollout losses and its CEM planner.
- *JEPA-VLA: Video Predictive Embedding is Needed for VLA Models* (arXiv 2602.11832): predictive video embeddings such as V-JEPA 2 help vision-language-action models learn robot policies.
- *ACT-JEPA: Novel Joint-Embedding Predictive Architecture for Efficient Policy Representation Learning* (arXiv 2501.14622): imitation learning with a JEPA objective on action and observation sequences.
- *Contrastive World Models* (arXiv 2609.22175v1): a contrastive alternative to reconstruction for training a latent world model, relevant to the question of what makes a latent distance a good planning cost.
'''
