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
Take two pictures of a two-jointed arm. In the second one the arm is bent differently. You don't get the joint angles or the equations of the arm, and a grey blob drifts through the picture that has nothing to do with it.
Which motor commands take the arm from the first picture to the second?

The system you'll build has three pieces: a frozen video model that has never seen this arm, a small predictor that you train on pictures of the arm moving at random, and a search that asks the predictor the same thing again and again:
*if I did these actions, would the picture end up looking like the goal?*

Everything hangs on the middle piece. It is trained to guess the next picture's features, and nobody ever trains it to reach a goal. So when you ask it which action brings the arm closest to a goal picture, three things could happen:

- it has learned what an action *does*, and the action it likes best is the right one;
- it has learned only what usually comes next, and every action looks about equally good to it;
- it has learned what actions do, but the comparison with the goal picture is swamped by the blob, which no action can move.

You'll draw one picture that tells these three apart, for your predictor and for a twin that was never told which action went with which picture. Then you'll let a search loose on it and see how often the arm gets there.

This is a small version of **V-JEPA 2-AC**, which plans the moves of a real robot arm in the latent space of a video model. Our world is a toy: an arm drawn on 64 x 64 pictures, moved by a simulator.
The encoder is the real thing, the released **V-JEPA 2** ViT-L, frozen, and the predictor is a small transformer you train with a simplified version of V-JEPA 2-AC's two losses.
It's worth the trouble because a model that can imagine what an action does needs no new training for a new goal. The goal is just another picture.

In this section you will:

- render a world with one thing you control and one thing you don't, collect random actions in it, and encode every frame with a frozen V-JEPA 2;
- train a predictor of the next latent given an action, beside a twin trained on shuffled actions;
- draw the *cost landscape* of an action: the predicted distance to the goal picture, for every candidate action and every goal, with the controls that could prove you wrong;
- draw what each predictor *imagines* when you hand it a sequence of actions;
- build planners that search with the cross-entropy method, and measure how often each one reaches the goal, with controls that tell you where the success comes from;
- write a rule by hand that does the same job without any learning, and find out what the learned planner is good for.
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

You'll build the world: the arm's geometry, what an action does to it, a blob that drifts by itself, random-action data, and the frozen V-JEPA 2 features of every frame.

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
> - Implement a teacher-forced and a rollout loss, after V-JEPA 2-AC's
> - Compare the trained predictor with one that never saw which action belonged to which transition

### 3️⃣ Imagine, score and search

You'll roll actions out in imagination and draw the cost landscape of one action. Then you'll search it, and close the loop in different ways: plan once and run blind, or look at the arm again after every step.

> ##### Learning Objectives
>
> - Implement imagination and a goal cost, and draw what a predictor has learned about actions, with its two controls
> - Implement the cross-entropy method and two ways to use it, open-loop and receding-horizon control
> - Design a control of your own that tells two explanations of a planner's success apart
> - Compare six planners on the same goals, with paired intervals and at about the same number of predictor calls

### 4️⃣ What does the planner buy you?

You'll measure what the blob in the goal picture does to the planner's choices. Then you'll write a rule that reads the arm off its colours and needs no learning, compare it with your planner, and repaint the scene.

> ##### Learning Objectives
>
> - Test whether a goal picture's nuisance (the blob) changes which plans look best
> - Implement a hand-written controller, the simple method every learned one should be compared with
> - Find out what each of the two methods relies on by changing the scene, and what it takes to repair one

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict what a smaller search, a much stronger arm and a missing feedback loop do to a planner's success
> - Predict how the planner and the hand-written rule cope with scenes you haven't tried

### ☆ Bonus

Three more exercises on which directions of the latent an action can move, with probes and action Jacobians. Then what the lesson shows and what it doesn't, open questions to try, and further reading on V-JEPA 2-AC, JEPA-VLA, ACT-JEPA and contrastive world models.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The exercise tests run on a CPU in seconds. The lesson's own runs need a CUDA GPU: the frozen V-JEPA 2 ViT-L encodes about 15,000 frames, two small predictors train for a few minutes each, and the planners run on the GPU.
The run you see here took 24 minutes on an NVIDIA RTX 5090 Laptop GPU that it shared with other jobs. We haven't timed it on a GPU of its own, but yours should be faster than the printed times if nothing else is running.
The tensors need 4.3 GiB of GPU memory at the peak. PyTorch's cache can bring the whole process to nearly 8 GiB, but this run was held to 5.3 GiB and finished, so 6 GiB of free memory is enough.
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
### Exercise - implement `forward_kinematics` and `arm_step`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```


`forward_kinematics(theta)` takes joint angles `theta` of shape `(..., 2)` and returns the elbow and the hand, each of shape `(..., 2)`, in the unit square of the picture. Use `utils.BASE`, `utils.LINK1` and `utils.LINK2`.

`arm_step(theta, action, gain=1.0)` is the arm's physics: it moves each joint by `gain * utils.MAX_STEP * action` and returns the new `theta`. A motor can't be asked for more than a full action, so clip the action to $[-1,1]$. The joints have limits too, and `utils.clip_theta` keeps the angles inside them.
The gain belongs to the real arm: the learned model will never see it.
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
    tests.test_forward_kinematics(forward_kinematics)
    tests.test_arm_step(arm_step)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint - the forearm</summary>

The second joint turns *relative to the upper arm*. If both joints are at 0.3 radians, which way does the forearm point, measured from the x axis?

</details>

<details><summary>Hint - the two limits</summary>

One limit is on the action, the other on the angle. Work out on paper what an action of 5 should do at gain 2, starting far from the joint limits. Which of the two limits has to act before the gain does?

</details>

<details><summary>Expected output</summary>

```
All tests in `test_forward_kinematics` passed!
All tests in `test_arm_step` passed!
```

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The question in one picture

Here is the problem the whole lesson is about. The first picture is where the arm is, the second is where it should be. The other five show what five different actions on joint 1 would do, computed with your `arm_step`, with the goal drawn faintly over each.

**Which action would you take, and what did you compare to decide?**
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

now_theta, now_blob = t.tensor([[-1.9, 0.9]]), t.tensor([[0.25, 0.75]])
goal_frame = render_state(now_theta + t.tensor([[0.3, 0.0]]), t.tensor([[0.75, 0.75]]))[0]
now_frame = render_state(now_theta, now_blob)[0]
tries = [-1.0, -0.5, 0.0, 0.5, 1.0]
outcomes = render_state(arm_step(now_theta.expand(5, 2), t.tensor([[a, 0.0] for a in tries])), now_blob.expand(5, 2))
fig, axes = plt.subplots(1, 7, figsize=(13, 2.3))
for ax, frame, title in zip(axes, [now_frame, goal_frame, *outcomes], ["now", "goal", *[f"action {a:g}" for a in tries]]):
    utils.show_frames(ax, frame, None if title in ("now", "goal") else goal_frame)
    ax.set_title(title, fontsize=10)
fig.suptitle("Which action on joint 1 gets the arm to the goal? (the goal is drawn faintly over each outcome)", fontsize=11)
fig.tight_layout()
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/question_in_one_picture.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Answer</summary>

Action +1.0: it's the only one where the faint arm disappears behind the real one.

To see that, you did three things without noticing. You knew what each picture would look like after the action, because we drew it with the arm's equations. You compared arms and ignored the blob, which is in the wrong place in all five. And you tried every action before choosing one.
From here on the equations are off limits. A network has to imagine the outcomes, a distance between features has to do the comparing, and a search has to do the trying. Each of them can go wrong.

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

Use a `torch.Generator` seeded with `seed` for everything random. Draw in this order: the starting arm with `utils.random_theta`, the starting blob and its velocity with `utils.random_blob(n, generator, speed=drift)`, and then, step by step, one uniform action in $[-1,1]$ per joint (`[n, 2]` numbers at each step).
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

Which quantities change from one step to the next, and which of them depend on the action? Every random number comes from the one generator, so the order in which you draw decides what a seed means: start pose, blob, then the actions step by step.

</details>

<details><summary>Help - why a different gain must not change the blob</summary>

Both runs draw the same random numbers in the same order. The gain only scales how far the arm moves, and the blob's drift never looks at it, so the blob trajectories of the two runs are identical. If your test fails here, check that you draw nothing random inside `arm_step`.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is one random trajectory, as the encoder will see it. The arm moves with the actions and the blob drifts on its own.
'''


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

`F.adaptive_avg_pool2d` pools over the *last two* axes. In `[b, 256, width]`, which axis is the grid hiding in, and where does the width have to go meanwhile? To check your order, pretend that the tokens of one channel are `t.arange(256)`: what should the first cell's mean be?

</details>

<details><summary>Expected output</summary>

`All tests in `test_encode_frames` passed!` The test uses a stand-in encoder whose tokens you can compute by hand, so a missing repeat, a wrong cell order or a missing layer norm fails.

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">encoded 15300 frames into latents of shape (16, 1024) in 169 s</pre>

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
The predictor answers: *given the latent of this frame and an action, what is the latent of the next frame?* We build a small relative of V-JEPA 2-AC's predictor:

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


Complete `ACPredictor.forward(z, a)`, with `z` of shape `[batch, 16, width]` and `a` of shape `[batch, 2]`. It returns the predicted next latent, in the shape of `z`.
The layers are already built in `__init__`, and the list above says what each one is for (`self.norm` follows the blocks). Read them first, and write down the shape after every step.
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

How many tokens go into the blocks, and how many should come out of the predictor? Which one has no next latent to predict? And if `self.out` returned zeros, what should the prediction be?

</details>

<details><summary>Expected output</summary>

`All tests in `test_ac_predictor` passed!` The test checks the output shape, that flipping the action changes the output, that zeroing the output layer returns the input unchanged (the residual), and that samples in a batch do not mix.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two losses, after V-JEPA 2-AC

Training on one-step predictions alone, the predictor is always handed the *true* latent as input (**teacher forcing**). Planning feeds it its *own* output, over several steps, and a one-step model's small errors compound.
V-JEPA 2-AC adds a **rollout** term: start from the true latent of the first frame, apply the actions in order and feed each prediction into the next step, so that the errors of the model's own rollout count.
Both terms use the L1 distance, the same norm V-JEPA's own loss uses.

With a window of frames $z_0,\dots,z_R$ and actions $a_0,\dots,a_{R-1}$:
$$\mathcal L=\frac1R\sum_{k<R}\big\|f(z_k,a_k)-z_{k+1}\big\|_1+\frac1R\sum_{k<R}\big\|\hat z_{k+1}-z_{k+1}\big\|_1,\qquad \hat z_{k+1}=f(\hat z_k,a_k),\ \hat z_0=z_0.$$

**What we simplified.** V-JEPA 2-AC's predictor sees all frames so far, together with the measured pose of the robot's hand. Ours sees one frame and no pose.
V-JEPA 2-AC trains on 15 teacher-forced steps, and its rollout is two steps long and scored only on the last prediction ([section 3.1 of the paper](https://arxiv.org/abs/2506.09985)). We take windows of three steps and score every step in both terms, so the very first prediction counts twice.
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

Training is the longest wait in this notebook, and one of the six model calls you'd write down here gives you something you already have. Can you find it?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ac_loss(model: nn.Module, z: Tensor, act: Tensor, use_rollout: bool = True) -> Tensor:
    """Two terms, after V-JEPA 2-AC, on a batch of windows: teacher-forced L1, plus rollout L1 when `use_rollout`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    steps = act.shape[1]
    one_step = [model(z[:, k], act[:, k]) for k in range(steps)]
    teacher = sum(F.l1_loss(one_step[k], z[:, k + 1]) for k in range(steps)) / steps
    if not use_rollout:
        return teacher
    z_hat, rollout = one_step[0], F.l1_loss(one_step[0], z[:, 1])  # the rollout starts with the same prediction, so it isn't computed again
    for k in range(1, steps):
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

For each of the two terms, write down what the model gets as input at step $k=1$. If you wrote the same thing twice, one of them is wrong.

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">learned predictor trained in 267 s
shuffled-action predictor trained in 264 s</pre>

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

**Make a prediction first:** will the twin, which never knew which action was taken, do better than *copy*, the same, or worse?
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
learned, true action                   held-out one-step L1: 0.1630
learned, another transition's action   held-out one-step L1: 0.2025
shuffled-action predictor              held-out one-step L1: 0.1864</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The twin beats *copy* although it has no idea what the arm was told to do. What can it have learned? And which two rows show that the learned predictor reads its action?**

<details><summary>Answer</summary>

The twin (0.19 against 0.21 for *copy*) can still learn what tends to happen next. A joint near its limit can only move one way, for example, and a prediction hedged between the likely next pictures has a smaller error than insisting that nothing moves. We didn't test which of these it uses.

So "better than copy" proves nothing about actions. The two rows to compare are the same network with the true action (0.16) and with another transition's action (0.20): a wrong action costs it most of its advantage over *copy*.

This is a score for one step. Planning feeds the predictor its own outputs for several steps and then asks which of many actions is best, so the real test comes in Part 3.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- The predictor works on 16 pooled cells plus an action token and predicts the *change* of each cell.
- The loss has two terms, after V-JEPA 2-AC's: teacher-forced one-step L1, and a rollout L1 that feeds the model its own output.
- The control that matters is not a weaker model but the same model with the actions detached from their transitions. It has all the capacity and no information about what an action does, and it still beats *copy*.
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

*Imagine* is the predictor applied $H$ times, feeding its output back. *Score* is the L1 distance between the imagined last latent and the latent of the goal picture, as in V-JEPA 2-AC. You'll write these two first and look at what they give, before any search is let loose on them.

We work in batches: `B` problems at once, each with `N` candidate sequences of `H` actions, so `actions` has shape `[B, N, H, 2]` and a latent of one problem has shape `[16, 1024]`.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `imagine` and `goal_cost`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```


`imagine(model, z0, actions)` takes the starting latents `z0` `[B, ...]` and candidate actions `[B, N, H, 2]`, and returns the latent after the last action of every candidate, `[B, N, ...]`. Every candidate of problem `b` starts from `z0[b]`, and each prediction is the input of the next step.
Planning will call this thousands of times, so send all $B\cdot N$ candidates through the model as one batch: $H$ model calls in all.

`goal_cost(z_pred, z_goal)` takes imagined latents `[B, N, ...]` and goal latents `[B, ...]` and returns one cost per candidate, `[B, N]`: the mean absolute difference over all the cell and feature axes.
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
    tests.test_imagine(imagine)
    tests.test_goal_cost(goal_cost)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint - imagine</summary>

The model takes one batch axis, and you have two. How many latents does it have to process per step, and which of them start out equal? Loop over the horizon only.

</details>

<details><summary>Hint - goal_cost</summary>

The imagined latents have an axis that the goal lacks. Where does it have to go, so that problem `b` is compared with goal `b` and not with goal 0?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What has the predictor learned about actions?

Before any search, look at what a search would be looking at. Take a start pose, and a goal arm that is the start arm with joint 1 turned by some offset between -0.3 and +0.3 radians.
Try every action on joint 1 from -1 to +1 (joint 2 stays put, so one step turns the arm by at most 0.3 radians), imagine the result, and score it against the goal.
That gives a grid, the **cost landscape**: the goal's offset along one axis, the candidate action along the other, the predicted cost in each cell. We make one grid for each of 16 start poses, and draw their average.

One grid on its own proves little. You'll draw three, and each control changes exactly one thing.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `cost_landscape` and its controls

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```


`cost_landscape(model, latent, theta, blob, goal_blob, shifts, actions)` returns one grid per start pose, `[n, len(actions), len(shifts)]`, as a CPU tensor. Entry `[b, i, j]` is the predicted goal cost of the one-step action `(actions[i], 0)` from pose `b`. Don't average over the poses: we'll need the single grids.
The start picture shows the arms `theta` `[n, 2]` over the blobs `blob` `[n, 2]`. Goal picture `j` shows the same arms with joint 1 turned by `shifts[j]`, over the blobs `goal_blob`. `latent(theta, blob)` draws and encodes `n` pictures at once.

`landscape_comparison(model, twin, latent, theta, blob, moved_blob, shifts, actions)` returns a dict of three such sets of grids:

- `"learned predictor"`, with the start picture's blob in the goal picture;
- `"shuffled-action predictor"`, which answers *would any trained network of this shape give the same picture?*
- `"learned, goal blob moved"`, which answers *does the comparison follow the arm, or the blob?*

You choose the arguments of the two controls. For each, name the one thing that differs from the first set.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def cost_landscape(model: nn.Module, latent, theta: Tensor, blob: Tensor, goal_blob: Tensor, shifts: Tensor, actions: Tensor) -> Tensor:
    """Predicted goal cost [n, len(actions), len(shifts)] of each one-step action on joint 1 against each goal offset of joint 1, for every start pose."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    z0 = latent(theta, blob)
    candidates = t.zeros(len(theta), len(actions), 1, 2, device=z0.device)
    candidates[:, :, 0, 0] = actions.to(z0)
    grids = t.zeros(len(theta), len(actions), len(shifts))
    with t.no_grad():
        imagined = imagine(model, z0, candidates)
        for j, shift in enumerate(shifts.tolist()):
            goal = latent(theta + t.tensor([shift, 0.0]), goal_blob)
            grids[:, :, j] = goal_cost(imagined, goal).cpu()
    return grids
    # END SOLUTION


def landscape_comparison(model: nn.Module, twin: nn.Module, latent, theta: Tensor, blob: Tensor, moved_blob: Tensor, shifts: Tensor, actions: Tensor) -> dict[str, Tensor]:
    """The learned predictor's landscapes and their two controls, each of which changes one thing."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return {
        "learned predictor": cost_landscape(model, latent, theta, blob, blob, shifts, actions),
        "shuffled-action predictor": cost_landscape(twin, latent, theta, blob, blob, shifts, actions),
        "learned, goal blob moved": cost_landscape(model, latent, theta, blob, moved_blob, shifts, actions),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_cost_landscape(cost_landscape)
    tests.test_landscape_comparison(landscape_comparison)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint - the grid</summary>

What you imagine doesn't depend on the goal, so how often do you have to imagine it? `imagine` wants candidates of shape `[B, N, H, 2]`: what are `B`, `N` and `H` here?

</details>

<details><summary>Hint - the controls</summary>

If the blob moved in the start picture as well, would the two pictures still disagree about it?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now draw them. A far goal costs more than a near one whatever you do, so the picture shows each column *minus its own cheapest cost*: 0 (dark) is the best action for that goal, and brighter is worse. All three panels share one colour scale.

**Make a prediction first, before you run the cell.** Sketch the first panel for each of the three possibilities from the introduction: a predictor that knows what actions do, one that only knows what usually comes next, and one whose comparison is swamped by the blob. Then say which sketch you expect in which panel.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LANDSCAPE_SHIFTS = np.linspace(-0.3, 0.3, 33)  # how far the goal arm is turned from the start arm, joint 1
LANDSCAPE_ACTIONS = np.linspace(-1, 1, 33)  # the candidate action on joint 1

generator = t.Generator().manual_seed(11)
landscape_theta = utils.random_theta(16, generator)
landscape_theta[:, 0] = landscape_theta[:, 0].clamp(-2.2, -0.9)  # room to turn joint 1 by 0.3 radians either way
landscape_blob, _ = utils.random_blob(16, generator)
landscape_blob_moved = landscape_blob + t.tensor([0.3, 0.0]) * t.where(landscape_blob[:, :1] < 0.5, 1.0, -1.0)  # by 0.3 of the picture's width
grids = landscape_comparison(
    model, model_shuffled, latent_of, landscape_theta, landscape_blob, landscape_blob_moved, t.tensor(LANDSCAPE_SHIFTS), t.tensor(LANDSCAPE_ACTIONS)
)
landscapes = {name: grid.double().mean(0).numpy() for name, grid in grids.items()}  # averaged over the 16 poses, for the picture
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
The number in each panel is the mean gap between the two when every one of the 16 poses picks its own cheapest action. In the averaged grid, a pose that overshoots could hide one that falls short. The table has both versions.
The cell also prints how far apart two pictures are in latent space when only the arm differs.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

IDEAL_ACTIONS = LANDSCAPE_SHIFTS / utils.MAX_STEP  # the action that turns joint 1 by exactly the goal's offset


def tracking(grid: Tensor) -> tuple[float, float, float]:
    """How the cheapest action follows `IDEAL_ACTIONS`, for grids [n, actions, shifts]: the correlation and the mean gap of the averaged grid, and the mean gap when every pose picks its own cheapest action."""
    of_average, of_each = LANDSCAPE_ACTIONS[grid.double().mean(0).argmin(0).numpy()], LANDSCAPE_ACTIONS[grid.argmin(1).numpy()]
    return float(np.corrcoef(of_average, IDEAL_ACTIONS)[0, 1]), float(np.abs(of_average - IDEAL_ACTIONS).mean()), float(np.abs(of_each - IDEAL_ACTIONS).mean())


misses = {name: tracking(grid)[2] for name, grid in grids.items()}
utils.plot_cost_landscapes(landscapes, LANDSCAPE_SHIFTS, LANDSCAPE_ACTIONS, "Dashes: the action that really turns the arm to the goal. Dots: the action each predictor likes best", misses)
plt.show()
print(f"{'condition':<34}{'correlation':>13}{'gap of the average':>20}{'mean gap per pose':>19}{'cost range':>14}")
for name, grid in grids.items():
    r, gap, gap_each = tracking(grid)
    print(f"{name:<34}{r:>13.2f}{gap:>20.2f}{gap_each:>19.2f}{f'{landscapes[name].min():.3f}-{landscapes[name].max():.3f}':>14}")
print(f"{'always action 0':<34}{'':>13}{np.abs(IDEAL_ACTIONS).mean():>20.2f}{np.abs(IDEAL_ACTIONS).mean():>19.2f}")
print("\nLatent distance between the start picture and the same arm with joint 1 turned a little (no predictor involved):")
start_latent = latent_of(landscape_theta, landscape_blob)
for turn in (0.005, 0.02, 0.05, 0.1, 0.2, 0.3):
    print(f"  turned by {turn:<5} rad: {float((latent_of(landscape_theta + t.tensor([turn, 0.0]), landscape_blob) - start_latent).abs().mean()):.3f}")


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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">condition                           correlation  gap of the average  mean gap per pose    cost range
learned predictor                          1.00                0.03               0.09   0.079-0.284
shuffled-action predictor                 -0.20                0.94               0.83   0.106-0.232
learned, goal blob moved                   1.00                0.02               0.10   0.173-0.294
always action 0                                                0.52               0.52

Latent distance between the start picture and the same arm with joint 1 turned a little (no predictor involved):
  turned by 0.005 rad: 0.102
  turned by 0.02  rad: 0.144
  turned by 0.05  rad: 0.158
  turned by 0.1   rad: 0.178
  turned by 0.2   rad: 0.209
  turned by 0.3   rad: 0.253</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Which of the three possibilities from the introduction does each panel show? And what is the bright stripe in the first panel?**

<details><summary>Answer</summary>

**Learned predictor: it knows what an action does.** A dark valley runs along the diagonal. The further ahead the goal is, the larger the cheapest action, and it's very nearly the one that turns joint 1 by exactly that offset (correlation 1.00, gap 0.03).
That's the averaged picture. When every pose picks its own cheapest action, the mean gap is 0.09: averaging hides some of the misses, but single poses are still far better than always playing 0 (0.52).
Nobody gave the network the arm's geometry or trained it to reach anything. It read the effect of an action off pictures of random movement.

**Shuffled twin: it knows only what usually comes next.** There's no valley. Changing the action barely changes the predicted cost, so the cheapest action is decided by tiny ripples. It mostly sits at the limit, -1, and has nothing to do with the goal (correlation -0.20). A planner searching this landscape is searching noise.

**Goal blob moved: the blob doesn't have the last word.** The valley is where it was (correlation 1.00), although no action can put the blob where the goal picture has it.
The blob does cost something. The table's cheapest cell rises from 0.08 to 0.17, and the picture hides that, because each column has its own cheapest cost subtracted. Whether the blob adds the *same* amount to every action is a question for Part 4.

**The stripe.** In the first panel's middle column the goal picture *is* the start picture. The printed distances suggest why that matters: turning the arm by only 0.005 radians already moves the latent by 0.10, and turning it sixty times as far moves it by 0.25.
So every other column carries a large floor, which the subtraction removes. The middle column has no floor, so moving at all stands out.
That would also explain the third panel: there the blob differs in every column, and the stripe is gone.

</details>

The real V-JEPA 2-AC has a picture like this, too, and its authors call it the energy landscape. Figure 9 of the [V-JEPA 2 paper](https://arxiv.org/abs/2506.09985) sweeps two components of a robot hand's motion against one goal picture. The true motion was (0, -0.1), and the model's cost is lowest near (0, -0.05): the right direction, and about half the distance.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What is it imagining?

The landscape boils a whole imagined picture down to one number. Before we search it, let's look at the pictures.

A predictor returns a latent, and nothing here turns a latent back into pixels. But we have 13,500 training frames whose latents we know. So for each imagined latent we show the training frame that is *closest* to it, in the same L1 distance the planner uses.

Both predictors get the same start picture and the same six actions: turn the shoulder to the right, bend the elbow the other way. Then we compare with what the real arm does.

**Make a prediction first:** the twin was trained on the same pictures, with the wrong actions. What will its imagined arm do: stand still, wander about, or make some typical move?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

library = z_train.flatten(0, 1)  # the latents of all 13,500 training frames
library_theta, library_blob = train_data["theta"].flatten(0, 1), train_data["blob"].flatten(0, 1)


@t.no_grad()
def nearest_training_frame(z: Tensor) -> Tensor:
    """For each latent of `z` [n, 16, 1024]: the index of the training frame whose latent is closest, in the L1 distance the planner uses."""
    flat = z.flatten(1).float()
    return t.cat([t.cdist(flat, chunk.flatten(1).float(), p=1) for chunk in library.split(1500)], 1).argmin(1).cpu()


@t.no_grad()
def imagined_path(m: ACPredictor, z0: Tensor, actions: Tensor) -> Tensor:
    """The latents [H + 1, 16, 1024] that a predictor passes through when it applies `actions` [H, 2] to the latent `z0` [1, 16, 1024]."""
    path = [z0]
    for action in actions.to(device):
        path.append(m(path[-1], action[None]))
    return t.cat(path)


IMAGINED_START, IMAGINED_BLOB = t.tensor([[-2.3, 1.3]]), t.tensor([[0.25, 0.75]])
IMAGINED_ACTIONS = t.tensor([[0.8, -0.6]] * 6)  # one row per step: (joint 1, joint 2)

real_path = [IMAGINED_START]
for action in IMAGINED_ACTIONS:
    real_path.append(arm_step(real_path[-1], action[None]))
imagination = {"the real arm": render_state(t.cat(real_path), IMAGINED_BLOB.expand(len(real_path), 2))}
for label, m in (("the learned\npredictor\nimagines", model), ("its shuffled\ntwin\nimagines", model_shuffled)):
    seen = nearest_training_frame(imagined_path(m, latent_of(IMAGINED_START, IMAGINED_BLOB), IMAGINED_ACTIONS))
    imagination[label] = render_state(library_theta[seen], library_blob[seen])
utils.plot_imagination(imagination, "Same start, same six actions (faint: where the real arm is)")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/imagination.png" width="950">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One start is an anecdote, so here's a count. And there's a trap: an arm near its right limit can only turn left, so a predictor could guess the direction from the start pose, without reading the command at all.

So we give *every* start pose both commands: three steps to one side, and the same three steps to the other. The real arm ends 1.26 radians apart. If a predictor ignores the command, its two end poses are the same.
The table also has the mean error of the end pose, next to two reference lines: the nearest-frame lookup applied to the *real* end pictures (how good can our reading be?), and a guess that always says "the middle pose", whatever the start or the command.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TURN_STEPS, TURN_SIZE = 3, 0.7


@t.no_grad()
def imagined_turns(joint: int, n: int = 60) -> dict[str, tuple[float, float]]:
    """Give `n` start poses two opposite commands on one joint. For the real end pictures and for every predictor: how far apart the two end poses are, and the mean absolute error of the end pose, in radians."""
    g = t.Generator().manual_seed(21)
    turn = TURN_STEPS * TURN_SIZE * utils.MAX_STEP
    theta, (blob, _) = utils.random_theta(n, g), utils.random_blob(n, g)
    low, high = (-2.6, -0.5) if joint == 0 else (-1.9, 1.9)  # poses the training data has many of
    theta[:, joint] = low + turn + t.rand(n, generator=g) * (high - low - 2 * turn)  # room to turn either way
    z0, true = latent_of(theta, blob), []
    ends: dict[str, list[Tensor]] = {"read from the real pictures": [], "learned predictor": [], "shuffled twin": [], "always the middle pose": []}
    for way in (1.0, -1.0):
        real, action = theta.clone(), t.zeros(n, 2)
        real[:, joint] += turn * way
        action[:, joint] = TURN_SIZE * way
        plan = action[:, None, None].expand(n, 1, TURN_STEPS, 2).to(device)
        true.append(real[:, joint])
        for name, z in (("read from the real pictures", latent_of(real, blob)), ("learned predictor", imagine(model, z0, plan)[:, 0]), ("shuffled twin", imagine(model_shuffled, z0, plan)[:, 0])):
            ends[name].append(library_theta[nearest_training_frame(z)][:, joint])
        ends["always the middle pose"].append(t.full((n,), float(library_theta[:, joint].mean())))
    return {name: (float((up - down).mean()), float((t.cat([up, down]) - t.cat(true)).abs().mean())) for name, (up, down) in ends.items()}


for joint, title in enumerate(("joint 1 (shoulder)", "joint 2 (elbow)")):
    print(f"{title:<30}{'end poses apart':>18}{'mean error':>14}")
    for name, (apart, error) in imagined_turns(joint).items():
        print(f"  {name:<28}{apart:>14.2f} rad{error:>10.2f} rad")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">joint 1 (shoulder)               end poses apart    mean error
  read from the real pictures           1.26 rad      0.03 rad
  learned predictor                     1.18 rad      0.07 rad
  shuffled twin                        -0.01 rad      0.63 rad
  always the middle pose                0.00 rad      0.63 rad
joint 2 (elbow)                  end poses apart    mean error
  read from the real pictures           1.21 rad      0.09 rad
  learned predictor                     0.56 rad      0.37 rad
  shuffled twin                        -0.01 rad      0.63 rad
  always the middle pose                0.00 rad      0.80 rad</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Why is the twin's landscape flat? And which joint should a planner worry about?**

<details><summary>Answer</summary>

**The twin imagines an arm that stands still**, whatever you tell it to do. Opposite commands lead to the same end pose (0.01 radians apart or less, where the real arm ends 1.26 apart). In its training data the action said nothing about the next picture, so its best guess is "about where it was".
Every action leads to nearly the same imagined picture, and so to nearly the same cost.

**The learned predictor obeys the command.** Its two imagined shoulders end 1.18 radians apart, nearly as far as the real ones. **Its elbow obeys less than half-way**: 0.56 radians apart, with a mean error of 0.37.
The lookup is less exact for the elbow as well, but that's not enough to explain it: on the real end pictures its mean error is 0.09.
In the strip above you'd hardly have noticed, because there the elbow nearly keeps up. That's why one example isn't enough.
Keep the elbow in mind until we count failures.

The training frames are a coarse library, so the arm and the blob can jump a little from one picture to the next. Put your own moves into `IMAGINED_ACTIONS`, and look for one that fools the learned predictor completely.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Searching the landscape

One action on one joint can be tried exhaustively. Four steps with two joints each are eight numbers, and a grid of 33 values per number would have more than $10^{12}$ cells. So we search with the **cross-entropy method** (CEM), which needs no gradients:
draw many candidate action sequences from a Gaussian, imagine and score them all, keep the best few (the *elites*), refit the Gaussian to the elites, and repeat.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `select_elites` and `cem_plan`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25-30 minutes on this exercise.
> ```


`select_elites(actions, cost, k)` returns the `k` candidates with the lowest cost of each problem: `actions` `[B, N, H, 2]`, `cost` `[B, N]`, result `[B, k, H, 2]`.

`cem_plan(model, z0, z_goal, horizon, iterations, n_samples, n_elites, generator)` returns a plan `[B, horizon, 2]`. Start with mean 0 and standard deviation 0.6 for every action of every problem. In each of `iterations` rounds:

1. draw `n_samples` candidates `mean + std * noise` for every problem, each problem with its own noise from `torch.randn(..., generator=generator, device=z0.device)`, and keep every action inside $[-1,1]$;
2. imagine and score them, and select the `n_elites` best;
3. make the elites' mean and *population* standard deviation (`correction=0`) the new mean and std, and add 0.05 to the std so that the search never freezes.

Return the final mean.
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
    tests.test_select_elites(select_elites)
    tests.test_cem_plan(cem_plan)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint - select_elites</summary>

The indices of the cheapest candidates have shape `[B, k]`, but what you want to pick are whole `[H, 2]` blocks, each from its own problem. `torch.gather` needs an index with as many axes as `actions`. Or you index with two tensors: which one says the problem, and what shape must it have?

</details>

<details><summary>Hint - cem_plan</summary>

Whatever you imagine has to be what you would execute, so where does the clip go? Which candidates does the next Gaussian describe, all of them or only the good ones? And what is the spread of a single elite, by the sample formula and by the population formula?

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

The receding-horizon planner pays for a fresh encoding and a fresh search at every step. What does it get for that?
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

For each mode, answer two questions: when does the planner search, and what has it seen at that moment? Near the end of the episode, how many steps are left to plan for?

</details>

<details><summary>Expected output</summary>

`All tests in `test_run_planner` passed!` In the test world the "latent" is the joint angle itself, so the right path of each mode can be worked out by hand.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise (no code) - design the control

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```


Suppose you run both planners and the receding-horizon one reaches the goal more often. Here are two explanations:

- **Looking.** It sees the real arm at every step, so the model's mistakes don't pile up.
- **Searching.** It runs ten searches where the open-loop planner runs one, and each has to find only 4 steps instead of 10.

Describe one more planner, built from functions you already have, that tells these two apart. Where should its success rate land under each explanation? And what could it still not separate?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

You want a planner that searches exactly as often as the receding-horizon one, but never gets a new picture. It still needs *some* latent to start each search from. Who could supply it?

</details>

<details><summary>Solution</summary>

Search at every step, exactly like the receding-horizon planner, but start each search from the **model's own prediction** of where the arm is now: $\hat z_{k+1}=f(\hat z_k,a_k)$, with $\hat z_0$ the first picture's latent. After the first frame it never looks again.

- If *looking* is what helps, this planner has lost the thing that matters, and it should do about as well as open loop.
- If *searching* is what helps, it still has everything, and it should do about as well as the receding-horizon planner.
- In between, both contribute.

Only the comparison with the receding-horizon planner changes one thing. Against open loop it differs twice, in the number of searches *and* in the length of the plan (4 steps against 10), so that comparison can't say which of the two made a difference.

You'll find this planner below as `replan_from_imagination`.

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
And some problems might be solved without ever looking at the goal picture. So we'll search for the single move that solves the most problems when it's used on all of them, and report that, too.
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


RUNS: dict[tuple, Tensor] = {}


def cached(name: str, m: ACPredictor, mode: str, iterations: int, **kwargs) -> Tensor:
    """`run`, remembered, so that no planner runs twice. The key holds the predictor, the problem set and every option that isn't the default; `name` tells apart runs with other goal pictures."""
    probs = kwargs.get("probs", problems)
    which_problems = hash(b"".join(probs[k].numpy().tobytes() for k in sorted(probs)))
    options = {k: v for k, v in kwargs.items() if isinstance(v, (int, float)) and (k, v) not in (("gain", 1.0), ("seed", 0), ("horizon", 4))}
    key = (id(m), name if "goal_lat" in kwargs else "", which_problems, mode, iterations, tuple(sorted(options.items())))
    if key not in RUNS:
        RUNS[key] = run(m, mode, iterations, **kwargs)
    return RUNS[key]


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One plan, frame by frame

Before we count successes, watch one. We take the first problem of the set whose arm starts at least 0.5 radians from its goal, whatever comes out, and run your receding-horizon planner on it twice: with the learned predictor and with its shuffled-action twin.
The goal arm is drawn faintly over every frame. The grey blob in the goal picture is somewhere else than in the frames, and that's the nuisance the planner has to ignore.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pick = int(np.flatnonzero((problems["theta0"] - problems["goal"]).abs().amax(-1).numpy() >= 0.5)[0])
single = {k: v[pick : pick + 1] for k, v in problems.items()}
blob_path, vel = [single["blob0"]], single["vel0"]
for _ in range(STEPS):
    b, vel = utils.drift_blob(blob_path[-1], vel)
    blob_path.append(b)
rows, row_errors = {}, {}
for label, name, m in (("learned predictor", "receding horizon, learned", model), ("shuffled actions", "receding horizon, shuffled actions", model_shuffled)):
    path = cached(name, m, "receding", 4)[pick]
    rows[label] = render_state(path, t.cat(blob_path))
    row_errors[label] = [float((path[k] - problems["goal"][pick]).abs().max()) for k in range(STEPS + 1)]
    print(f"{label:<18} largest joint error after steps 0 to 10: " + " ".join(f"{e:.2f}" for e in row_errors[label]))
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">learned predictor  largest joint error after steps 0 to 10: 0.75 0.52 0.56 0.48 0.37 0.38 0.34 0.34 0.40 0.34 0.10
shuffled actions   largest joint error after steps 0 to 10: 0.75 0.71 0.50 0.67 0.69 0.72 0.48 0.24 0.34 0.35 0.65</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The learned planner makes it, just. What strikes you about *when*?**

<details><summary>Answer</summary>

Its error halves in the first four steps (0.75 to 0.37), then stays between 0.34 and 0.40 for several steps, and only the last action brings it inside the tolerance (0.34, then 0.10). Write down a guess why. We'll come back to it at the end of this part.

The twin's planner moves the arm just as busily, but not towards anything. Its error goes up and down and ends at 0.65.

One problem says nothing about how often this happens. For that we need all 120.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Prediction: a stronger arm

Both planners were made with a model that was trained at gain 1. Now we change the *real* arm: its actuators are 30% stronger (gain 1.3), and the model is never told.

**Make a prediction first:** with the search budget fixed at 4 CEM iterations, how will the success rate of the open-loop planner and of the receding-horizon planner change when the gain goes from 1.0 to 1.3?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">open      gain 1.0: success 0.44
receding  gain 1.0: success 0.71
open      gain 1.3: success 0.21
receding  gain 1.3: success 0.63
(43 s)</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Open loop loses more than half of its successes, the receding-horizon planner about one in nine. Can you conclude that looking at the arm again is what protects it?**

<details><summary>Answer</summary>

Not from this table. The story is plausible: the model believes that a full action moves a joint by 0.3 radians, and at gain 1.3 the real arm goes 30% further. Open loop commits to one plan and nothing corrects it (0.44 to 0.21). The receding-horizon planner sees where the arm really ended up and plans from there (0.71 to 0.63).

But it also searches ten times where open loop searches once, and the planner you designed to tell these apart isn't in the table. We'll run it next at gain 1, and the quiz asks you about gain 1.3.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Plan to a picture

Now the full comparison. We sweep the **search budget**, the number of CEM rounds per plan (1, 2, 4), for six planners on the same 120 problems:

- the **receding-horizon** planner with the learned predictor;
- the **greedy** planner, which is the same but imagines one step ahead instead of four. It asks: does imagining further help? (V-JEPA 2-AC's planner on the real robot also imagines one step.)
- the **open-loop** planner with the learned predictor;
- **re-planning from imagined states**, the control from your design exercise: the same searches as the receding-horizon planner, but no new pictures;
- the **receding-horizon** planner with the **shuffled-action** predictor;
- **random actions**, which never look at a picture. We also run do-nothing (all actions zero).

Planners differ in what they cost, too. One **predictor call** imagines one step of one candidate. With 4 rounds, the greedy and the open-loop planner make 1,920 calls per problem, and those that imagine four steps and search again after every step make 6,528.

**Make a prediction first:** where will re-planning from imagined states land, with the open-loop planner or with the receding-horizon one? And will looking 4 steps ahead beat looking 1 step ahead?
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


def predictor_calls(horizon: int, iterations: int, n_samples: int = 48) -> int:
    """Predictor calls per problem of a planner that re-plans at every step: one call imagines one step of one candidate."""
    return sum(min(horizon, STEPS - k) for k in range(STEPS)) * iterations * n_samples


se = {name: np.sqrt(s.mean(1) * (1 - s.mean(1)) / s.shape[1]) for name, s in success.items()}
fig = utils.plot_signature({k: list(v.mean(1)) for k, v in success.items() if k != "do nothing"}, BUDGETS, {k: list(v) for k, v in se.items()}, "Plan to a picture: success against search budget")
plt.show()
print(f"({time.perf_counter() - start:.0f} s)")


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
Each point is a count out of 120 problems, so it has a binomial standard error of up to 0.05 (the bands). That band is the wrong tool for comparing two planners, because they ran on the **same** problems.
The right interval is on the **paired** difference: on how many problems did planner A succeed where planner B failed, and the other way round? We resample the problems to get it.

The receding-horizon planner also made more than three times as many predictor calls as the greedy one. So we add a greedy planner with 14 CEM rounds instead of 4, which makes about as many calls (6,720 against 6,528), and a goal picture whose blob is where the start picture has it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

at_4 = {name: s[2] for name, s in success.items()}  # which problems each planner solves at 4 CEM rounds
GREEDY_ROUNDS = 14  # about as many predictor calls as the receding-horizon planner with 4 rounds
greedy_path = cached("greedy (1-step horizon), learned", model, "receding", GREEDY_ROUNDS, horizon=1)
at_4["greedy, about as many calls"] = (final_error(greedy_path, problems["goal"]).numpy() < TOLERANCE).astype(float)
same_blob_path = cached("learned, goal blob copied from the start", model, "receding", 4, goal_lat=latent_of(problems["goal"], problems["blob0"]))
at_4["goal blob where the start has it"] = (final_error(same_blob_path, problems["goal"]).numpy() < TOLERANCE).astype(float)

print(f"predictor calls per problem: receding horizon {predictor_calls(4, 4):,}, greedy with {GREEDY_ROUNDS} rounds {predictor_calls(1, GREEDY_ROUNDS):,}")
print(f"paired difference in success, mean and 95% bootstrap interval over {N_EVAL} problems\n")
baseline = "receding horizon, learned"
paired = {}
for a, b in [
    (baseline, "greedy (1-step horizon), learned"),
    (baseline, "greedy, about as many calls"),
    (baseline, "open loop, learned"),
    (baseline, "replanning from imagined states, learned"),
    ("replanning from imagined states, learned", "open loop, learned"),
    (baseline, "receding horizon, shuffled actions"),
    ("receding horizon, shuffled actions", "random actions"),
    ("goal blob where the start has it", baseline),
]:
    paired[(a, b)] = paired_bootstrap(at_4[a], at_4[b])
    mean, low, high = paired[(a, b)]
    print(f"{a:<42}{at_4[a].mean():.2f}  against  {b:<42}{at_4[b].mean():.2f}: {mean:+.2f}  [{low:+.2f}, {high:+.2f}]")

# The strongest control that never sees the goal picture: the one move that solves the most of 20,000 *other* problems.
others = make_problems(20_000, seed=1)
moves = t.cartesian_prod(t.linspace(-0.8, 0.8, 33), t.linspace(-0.8, 0.8, 33))


def move_error(probs: dict, move: Tensor) -> Tensor:
    """Largest joint error [n] if the arm of every problem is turned by the same `move`, whatever its goal is."""
    return (utils.clip_theta(probs["theta0"] + move) - probs["goal"]).abs().amax(-1)


blind_move = moves[t.stack([(move_error(others, move) < TOLERANCE).float().mean() for move in moves]).argmax()]
at_tolerance = {name: errors[name][2] for name in (baseline, "random actions", "do nothing")} | {"best move without a goal": move_error(problems, blind_move).numpy()}

print("\nSuccess as the tolerance is loosened:")
print(f"{'tolerance (rad)':<28}" + "".join(f"{tol:>8}" for tol in (0.05, 0.15, 0.3, 0.6)))
for name, error in at_tolerance.items():
    print(f"{name:<28}" + "".join(f"{float((error < tol).mean()):>8.2f}" for tol in (0.05, 0.15, 0.3, 0.6)))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">predictor calls per problem: receding horizon 6,528, greedy with 14 rounds 6,720
paired difference in success, mean and 95% bootstrap interval over 120 problems

receding horizon, learned                 0.71  against  greedy (1-step horizon), learned          0.57: +0.14  [+0.04, +0.24]
receding horizon, learned                 0.71  against  greedy, about as many calls               0.55: +0.16  [+0.05, +0.27]
receding horizon, learned                 0.71  against  open loop, learned                        0.44: +0.27  [+0.14, +0.38]
receding horizon, learned                 0.71  against  replanning from imagined states, learned  0.37: +0.34  [+0.23, +0.45]
replanning from imagined states, learned  0.37  against  open loop, learned                        0.44: -0.07  [-0.17, +0.03]
receding horizon, learned                 0.71  against  receding horizon, shuffled actions        0.01: +0.70  [+0.62, +0.78]
receding horizon, shuffled actions        0.01  against  random actions                            0.03: -0.02  [-0.05, +0.02]
goal blob where the start has it          0.72  against  receding horizon, learned                 0.71: +0.01  [-0.09, +0.12]

Success as the tolerance is loosened:
tolerance (rad)                 0.05    0.15     0.3     0.6
receding horizon, learned       0.28    0.71    0.87    0.95
random actions                  0.00    0.03    0.08    0.30
do nothing                      0.00    0.00    0.00    0.52
best move without a goal        0.01    0.07    0.17    0.23</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Does imagining further help? Does looking again? Does searching again? Which comparison answers each question, and how sure is the answer?**

<details><summary>Answer</summary>

**Imagining further helps, judged after the last step.** The receding-horizon planner reaches 0.71 and the greedy planner 0.57, a paired difference of 0.14 (interval 0.04 to 0.24).
It isn't the extra predictor calls that do it. With about as many calls the greedy planner gets 0.55, and the difference is 0.16 (interval 0.05 to 0.27).
All of this is success after step 10. Further down you'll look at the steps before it.

**Looking again helps.** Re-planning from imagined states searches exactly as often as the receding-horizon planner, but never gets a new picture. It reaches 0.37 instead of 0.71, a paired difference of 0.34 (interval 0.23 to 0.45).

**Searching again showed no gain.** Re-planning from imagined states does no better than open loop (-0.07, interval -0.17 to +0.03). As your design exercise said, that comparison also changes the length of the plan, so it can't show that extra searches are worth nothing.

**The twin is no better than chance.** With the shuffled-action predictor the same planner reaches 0.01, against 0.03 for random actions.

**The blob.** Putting the goal picture's blob where the start picture has it changes success by 0.01, with an interval from -0.09 to +0.12. That rules out a large effect of the misplaced blob, not one of a few points.

**The tolerance matters.** At 0.6 radians doing nothing "succeeds" on 0.52 of the problems, because many goals start that close. At 0.15 radians doing nothing never succeeds, by construction, and random actions reach 0.03.
The best single move that ignores the goal picture gets 0.07. So nearly all of the 0.71 has to come from looking at the goal.

**How much would another run move these numbers?** The intervals resample the problems. They leave out the search, because CEM draws random candidates, and the training. In an earlier run of this notebook we gave the two closest rivals three search seeds each.
The receding-horizon planner scored 0.72, 0.68 and 0.76, and the greedy planner with about as many calls 0.54, 0.53 and 0.54. So the gain is larger than that scatter, but don't read anything into a few hundredths. (Add `seed=1` to a planner's `run` to draw other candidates.)
We never trained a second predictor from another seed, so everything here is about one trained predictor.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How they get there, and which joint misses

Success is read off once, after the last step. That hides what happens on the way, and it hides which joint is to blame for a miss. Every path is already saved, so we can look at both without a new run.

**Make a prediction first:** look back at the filmstrip and at the table of imagined turns. Which planner will be the first to have half of the problems inside the tolerance? And which joint will cause most of the misses?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

paths = {
    "receding horizon": cached("receding horizon, learned", model, "receding", 4),
    "greedy": cached("greedy (1-step horizon), learned", model, "receding", 4, horizon=1),
    "open loop": cached("open loop, learned", model, "open", 4),
    "imagined states": cached("replanning from imagined states, learned", model, "imagined", 4),
}
inside = {name: (path - problems["goal"][:, None]).abs() < TOLERANCE for name, path in paths.items()}  # [n, steps + 1, 2 joints]
within = {name: x.all(-1).float().mean(0).numpy() for name, x in inside.items()}
joints = {name: tuple(x[:, -1].float().mean(0).tolist()) for name, x in inside.items()}
utils.plot_arrival(within, joints, TOLERANCE)
plt.show()
for name, ys in within.items():
    print(f"{name:<18} inside after step 3: {ys[3]:.2f}   after step 9: {ys[9]:.2f}   after step 10: {ys[10]:.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/arrival.png" width="950">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">receding horizon   inside after step 3: 0.13   after step 9: 0.49   after step 10: 0.71
greedy             inside after step 3: 0.56   after step 9: 0.57   after step 10: 0.57
open loop          inside after step 3: 0.02   after step 9: 0.37   after step 10: 0.44
imagined states    inside after step 3: 0.11   after step 9: 0.30   after step 10: 0.37</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**After step 9 the receding-horizon planner is inside the tolerance on 0.49 of the problems, after step 10 on 0.71. What is special about the last step? And who is to blame for the misses?**

<details><summary>Answer</summary>

**It dawdles.** A plan is scored only on the picture at the *end* of its four imagined steps, so a plan that arrives after one step is no better than one that arrives after four. The planner executes the first action of an unhurried plan, and then the four steps start again.
Only near the end of the episode do fewer than four steps remain, and then it has to finish. The greedy planner has nothing to put off: it's inside on 0.56 of the problems after step 3, against 0.13, and then hardly improves.
So which of the two is better depends on when you look.

**The elbow misses.** The receding-horizon planner ends with the shoulder inside the tolerance on 0.98 of the problems, and with the elbow on 0.71. The elbow is the weaker joint for all four planners. It's also the joint that the predictor imagines turning less than half as far as it really does.
That fits together, but it isn't a proof. The goal cost may also pull less on the elbow than on the shoulder, if turning it changes the picture less. We haven't separated the two. You'll measure in Part 4 how much each joint moves the latent.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- Imagining is the predictor applied to its own output, scoring is the L1 distance to the goal's latent, and CEM searches without gradients. A cost landscape shows what the search will find before you run it.
- The twin's landscape is flat because its imagined arm stands still. The learned predictor's imagined shoulder follows the command, and its imagined elbow less than half-way.
- A planner is judged in the *real* world, on problems it has never seen, against controls that differ from it in one thing. Re-planning from imagined states told looking again apart from searching again.
- One number per planner hides a lot: a planner scored only on the end of its plan has no reason to hurry, and nearly all of its misses came from one joint.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ What does the planner buy you?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why doesn't the blob lead the planner astray?

In every goal picture the blob is somewhere else than in the frames, and no action can fix that. Yet in Part 3, putting it in the right place gained nothing we could detect. Here is a tempting explanation:
part of the L1 distance between an imagined latent and the goal latent depends on the arm, which actions can change, and part depends on the blob, which no action can touch. So the blob is a floor under every candidate's cost, and a floor doesn't change which candidate is cheapest.

That makes two claims we haven't tested: the blob moves the latent a lot, and it adds the same cost to every candidate. We'll test one after the other.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
First, how much does the blob move the latent? Change one thing in a picture and measure the latent distance to the original:

- move **only the blob**, by 0.3 of the picture's width;
- turn **only one joint**, by 0.3 radians (one full action).

**Make a prediction first:** which moves the frozen V-JEPA 2 latent most: the blob moved by almost a third of the picture, joint 1 turned by 0.3 radians, or joint 2?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def intervention_distances(n: int = 100, seed: int = 5) -> dict[str, float]:
    """Mean L1 distance between a picture's latent and the latent after moving only the blob, only joint 1, or only joint 2."""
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
        "nothing moves (the same picture twice)": float((latent_of(theta, blob) - base).abs().mean()),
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
nothing moves (the same picture twice)       latent L1 distance 0.0000</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Does this support the first claim? What does it leave open?**

<details><summary>Answer</summary>

It does. Moving only the blob changes the latent as much as turning joint 2 by a full action (0.18 each), and less than turning joint 1 (0.26). The encoder sees the blob very well, and an L1 goal cost pays for it.

The two joints differ, too. The same turn moves the latent only 0.7 times as far when it's the elbow that turns, so the goal cost has less to hold on to. That's a second candidate for the elbow's many misses in Part 3, beside the predictor's half-hearted imagination of it.

It leaves open whether the blob matters for planning. A large cost is harmless if every candidate pays it. So the question is whether the blob changes *which actions look best*, and that's the next experiment.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the blob change which plans look best?

The second claim is about *rankings*. Take 128 random four-step action sequences for each of the 120 problems of Part 3, and score them all with `imagine` and `goal_cost` against four goal pictures: the real one, and three variants that change one thing at a time:

- the goal arm with the **blob copied from the start picture**;
- the goal arm with the blob **somewhere else entirely**;
- the goal arm **turned by 0.3 radians** in joint 1, for scale: a change that *should* reorder the candidates.

If the blob were only a floor, every candidate's cost would change by the same amount, and the ranking would stay identical. We measure three things: how *uneven* the change is (the spread of the change over the candidates, divided by the spread of their costs: 0 for a pure floor),
the Spearman rank correlation between the candidates' costs under the two goals, and how many of the 8 best candidates under the real goal are still among the 8 best under the variant. By chance that would be 8 in 128, or 0.06 of them.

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
    """For each variant of the goal picture, compared with the costs against the real one: how uneven the change is, the rank correlation (mean and 10th percentile) and the top-`top` overlap."""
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
        uneven = (c - real).std(1) / real.std(1)
        out[name] = (float(uneven.mean()), float(rho.mean()), float(rho.quantile(0.1)), float(kept.mean()))
    return out


ranking_rows = ranking_changes(model, problems)
print(f"{'goal picture variant':<42}{'unevenness':>12}{'rank correlation':>18}{'(10th percentile)':>19}{'top-8 kept':>12}")
for name, (uneven, rho, rho10, kept) in ranking_rows.items():
    print(f"{name:<42}{uneven:>12.2f}{rho:>18.2f}{rho10:>19.2f}{kept:>12.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">goal picture variant                        unevenness  rank correlation  (10th percentile)  top-8 kept
blob copied from the start picture                0.22              0.97               0.94        0.83
blob somewhere else                               0.22              0.96               0.91        0.81
goal arm turned by 0.3 rad (for scale)            1.03              0.43              -0.16        0.12</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Is the blob a floor?**

<details><summary>Answer</summary>

Not a flat one, but the ranking hardly notices. A pure floor would give an unevenness of 0 and a rank correlation of 1. In both blob rows the unevenness is 0.22, so from candidate to candidate the blob's share varies about a fifth as much as the cost itself. For a goal arm turned by 0.3 radians it's 1.03.
The *order* of the candidates is stable: the rank correlation is 0.97 and 0.96, and about 0.8 of the 8 best candidates survive. For a planner that only looks for the cheapest candidates, the order is what counts.
Turning the goal arm by 0.3 radians is a different matter: the rank correlation falls to 0.43, and only 0.12 of the 8 best survive, not far above the 0.06 of pure chance.

That answers *whether* the blob changes the ranking, for random candidates and one small grey blob. It doesn't answer *why* not. A cost made of an arm part and a blob part would give such numbers, but we never took the cost apart, so the explanation you started with is still a hypothesis.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## And without a model?

Your planner reaches 0.71 of the goal pictures. Is that good? So far we've compared it with other planners, with chance, and with a move that ignores the goal.
Nobody has tried the obvious thing: look at the picture and write down how to read it. The upper arm is red, the forearm is blue and the hand is green. A little geometry turns those colours into joint angles, and two pairs of angles tell you which way to turn.
No video model, no training, no search.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `read_angles` and `rule_action`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```


`read_angles(pictures)` takes pictures `[n, 3, 64, 64]` and returns the two joint angles `[n, 2]`, read from the pixels alone. Read the upper arm's direction off the middle of all red pixels, and the forearm's off the blue and the green ones. (If you see another way, write it down. The comparisons below are about this one.)
`utils.colour_centre(pictures, colour)` gives you the middle `[n, 2]` of all pixels of one colour. The colours are `utils.ARM_COLORS[0]` (upper arm), `utils.ARM_COLORS[1]` (forearm) and `utils.HAND_COLOR`, and the arm is mounted at `utils.BASE`.
Return the second angle in $(-\pi,\pi]$.

`rule_action(pictures, goal_pictures)` returns the action `[n, 2]` that turns each arm as far towards its goal picture as one step allows. A full action turns a joint by `utils.MAX_STEP` radians, and each joint is clipped on its own.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def read_angles(pictures: Tensor) -> Tensor:
    """The joint angles [n, 2] of the arms in `pictures` [n, 3, size, size], from the positions of their colours."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    red, blue, green = (utils.colour_centre(pictures, colour) for colour in (*utils.ARM_COLORS, utils.HAND_COLOR))
    upper, fore = red - t.tensor(utils.BASE, device=red.device), green - blue
    shoulder = t.atan2(upper[:, 1], upper[:, 0])
    elbow = t.atan2(fore[:, 1], fore[:, 0]) - shoulder
    return t.stack([shoulder, t.atan2(elbow.sin(), elbow.cos())], -1)
    # END SOLUTION


def rule_action(pictures: Tensor, goal_pictures: Tensor) -> Tensor:
    """The action [n, 2] that turns each arm towards the arm of its goal picture, as far as one step allows."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return ((read_angles(goal_pictures) - read_angles(pictures)) / utils.MAX_STEP).clamp(-1, 1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_read_angles(read_angles)
    tests.test_rule_action(rule_action)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint - read_angles</summary>

You know one fixed point of the upper arm, and the red pixels give you a second one. The forearm's direction is measured from the x axis, while the second joint is measured from the upper arm: what do you do with the difference if it comes out as -4 radians?

</details>

<details><summary>Hint - rule_action</summary>

If the arm still has to turn by 0.15 radians, which action does that? And if it still has to turn by 1 radian?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now run it on the same 120 problems, with the same 10 steps and the same measure of success as the planner. We also run it on the arm with the stronger motors, gain 1.3, which nobody tells it about.

**Make a prediction first:** the planner solves 0.71 of the problems at gain 1.0, and 0.63 at gain 1.3. How many does the rule solve?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def run_rule(probs: dict, gain: float = 1.0, act=rule_action) -> Tensor:
    """Run the rule `act` on every problem: it sees the current picture and the goal picture at every step, and nothing else. Joint-angle paths [n, STEPS + 1, 2]."""
    theta, blob, vel = probs["theta0"].clone(), probs["blob0"].clone(), probs["vel0"].clone()
    goal_pictures, path = render_state(probs["goal"], probs["goal_blob"]), [theta]
    for _ in range(STEPS):
        theta = arm_step(theta, act(render_state(theta, blob), goal_pictures), gain)
        blob, vel = utils.drift_blob(blob, vel)
        path.append(theta)
    return t.stack(path, 1)


planner_paths = {gain: cached("learned", model, "receding", 4, gain=gain) for gain in (1.0, 1.3)}
print(f"{'':<12}{'solved by the rule':>20}{'median error':>14}{'solved by the planner':>24}{'median error':>14}")
for gain, planner_path in planner_paths.items():
    rule_path = run_rule(problems, gain)
    print(f"gain {gain:<7}{success_rate(rule_path):>20.2f}{final_error(rule_path, problems['goal']).median():>10.3f} rad{success_rate(planner_path):>24.2f}{final_error(planner_path, problems['goal']).median():>10.3f} rad")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">              solved by the rule  median error   solved by the planner  median error
gain 1.0                    1.00     0.013 rad                    0.71     0.091 rad
gain 1.3                    1.00     0.010 rad                    0.63     0.108 rad</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Which of the two would you use here? And what did each of them have to be told?**

<details><summary>Answer</summary>

Here, the rule. It solves every problem and never calls a predictor. If you can write down what to look at and what each motor does, write it down. It's faster, more exact (a median error of 0.013 radians against 0.091), and you can read what it does. That's why a learned method should always be compared with the simplest thing that could work.

But look at what you had to *know*: which colours belong to the arm, where it's mounted, that it has two links, which motor turns which joint, in which direction and how far.
The planner was told none of that. It got pictures of random movement, the action between each two of them, and a goal picture. That's the case for it: scenes for which nobody can write the rule, such as a robot hand that has to pick up a cup it sees through a camera. V-JEPA 2-AC was built for those.

So far that's an argument and not a result. A toy can test at least a small piece of it: what happens when the scene isn't quite what the author of the rule had in mind?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Repaint the blob

We paint the blob in the red of the upper arm, in every picture. Its size and its path stay the same. We don't change a line of the rule, and we don't retrain the predictor, which has never seen a red blob.

**Make a prediction first:** how many problems will each of them solve now?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from contextlib import contextmanager


@contextmanager
def blob_look(radius: float, color: tuple[float, float, float]):
    """Inside this block, every picture shows the blob with this radius and colour."""
    old = utils.BLOB_RADIUS, utils.BLOB_COLOR
    utils.BLOB_RADIUS, utils.BLOB_COLOR = radius, color
    try:
        yield
    finally:
        utils.BLOB_RADIUS, utils.BLOB_COLOR = old


SCENES = {"grey blob": utils.BLOB_COLOR, "red blob": utils.ARM_COLORS[0]}
scene_pictures, scene_success = {}, {"rule that reads red": {}, "learned planner": {}}
for scene, colour in SCENES.items():
    with blob_look(utils.BLOB_RADIUS, colour):
        scene_pictures[scene] = render_state(problems["theta0"][pick : pick + 1], problems["blob0"][pick : pick + 1])[0]
        scene_success["rule that reads red"][scene] = success_rate(run_rule(problems))
        planner_path = planner_paths[1.0] if scene == "grey blob" else run(model, "receding", 4)  # `run` draws the goal pictures with this blob, too
        scene_success["learned planner"][scene] = success_rate(planner_path)
utils.plot_scenes(scene_pictures, scene_success, "The same 120 problems. Only the colour of the blob differs")
plt.show()
for method, rates in scene_success.items():
    print(f"{method:<22}" + "   ".join(f"{scene}: {rate:.2f}" for scene, rate in rates.items()))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/repainted_blob_first_rule.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">rule that reads red   grey blob: 1.00   red blob: 0.04
learned planner       grey blob: 0.71   red blob: 0.69</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What did the rule rely on? And does this show that the planner is the safer choice?**

<details><summary>Answer</summary>

The rule relied on "everything red is the upper arm". The blob now pulls the middle of the red pixels away from the arm, the angles come out wrong, and success falls from 1.00 to 0.04.
The planner was never told that red means arm, and it hardly notices: 0.71 to 0.69, which is less than two search seeds differ. We haven't tested why. A guess: it compares whole latents, and there the red blob is about as much of a nuisance as the grey one was.

Safer than *this* rule, for *this* change. We picked the change because it hits the rule where it's weakest, and we haven't given the rule a fair chance yet. Its author has now seen it fail.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a rule that doesn't need red

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```


The red blob stays. Write a rule that doesn't care.

`read_angles_without_red(pictures)` returns the same two angles `[n, 2]` as `read_angles`, without looking at a single red pixel. You know something about this arm that you haven't used yet: the forearm is `utils.LINK2` long.

**Make a prediction first:** you're giving up the only colour the upper arm has. Will the new rule beat the planner in both scenes, in one, or in neither?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def read_angles_without_red(pictures: Tensor) -> Tensor:
    """The joint angles [n, 2] of the arms in `pictures` [n, 3, size, size], from the blue and green pixels and the arm's geometry."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    blue, green = utils.colour_centre(pictures, utils.ARM_COLORS[1]), utils.colour_centre(pictures, utils.HAND_COLOR)
    fore = F.normalize(green - blue, dim=-1)
    upper = green - utils.LINK2 * fore - t.tensor(utils.BASE, device=green.device)  # the elbow joint, seen from the base
    shoulder = t.atan2(upper[:, 1], upper[:, 0])
    elbow = t.atan2(fore[:, 1], fore[:, 0]) - shoulder
    return t.stack([shoulder, t.atan2(elbow.sin(), elbow.cos())], -1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_read_angles_without_red(read_angles_without_red)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The upper arm runs from the base to the elbow, and red was only a way to find its direction. Stand on the hand instead: in which direction does the forearm leave it, and how far do you have to walk to reach the elbow?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def action_without_red(pictures: Tensor, goal_pictures: Tensor) -> Tensor:
    """`rule_action` with the new reading."""
    return ((read_angles_without_red(goal_pictures) - read_angles_without_red(pictures)) / utils.MAX_STEP).clamp(-1, 1)


scene_success["rule without red"] = {}
for scene, colour in SCENES.items():
    with blob_look(utils.BLOB_RADIUS, colour):
        scene_success["rule without red"][scene] = success_rate(run_rule(problems, act=action_without_red))
utils.plot_scenes(scene_pictures, scene_success, "The same 120 problems. The third bar is the rule after its author saw it fail")
plt.show()
for method, rates in scene_success.items():
    print(f"{method:<22}" + "   ".join(f"{scene}: {rate:.2f}" for scene, rate in rates.items()))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/repainted_blob.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">rule that reads red   grey blob: 1.00   red blob: 0.04
learned planner       grey blob: 0.71   red blob: 0.69
rule without red      grey blob: 1.00   red blob: 1.00</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**So what does the planner buy you?**

<details><summary>Answer</summary>

In this world, nothing that a few minutes of thinking don't buy as well. The new rule solves 1.00 of the problems with the grey blob and 1.00 with the red one, against 0.71 and 0.69 for the planner.

But look at who did the work. Somebody had to notice the failure, understand it, and know the arm's geometry well enough to do without a colour. The planner needed neither the failure nor the geometry, and nobody had told it about the blob. It got pictures of random movement, and it went on working at the level it had before.

That's an argument for learning where the rule's author has nothing to go on: too many things that can change, or a scene whose geometry nobody can write down. It isn't a result of this lesson. We changed one thing, and here the repaired rule is simply better.
It doesn't take anything back from Part 3 either: the predictor did learn what the actions do, and without that the planner drops to the level of random movement. Learning it just wasn't necessary for this task.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- The goal picture carries a nuisance that the actions can't change. Whether it changes *which plans look best* has to be measured, with the same candidates scored against different goal pictures.
- Compare a learned method with the simplest thing that could work. Here a few lines of geometry beat the planner, because their author knew what to look at.
- What a method relies on shows when you break it. The first rule relied on a colour and collapsed. Its author repaired it in a few lines, so give the simple method that chance before you call the learned one more robust.

## What you showed, and how

| Claim | The experiment behind it | What could have proved it wrong |
|---|---|---|
| The predictor knows what an action does. | The cheapest action follows the goal, with a mean gap of 0.09 per pose. Opposite commands lead to imagined shoulders 1.18 radians apart (really: 1.26). | A twin with shuffled actions: gap 0.83, and 0.01 radians apart. |
| That's enough to reach a picture. | Success on 0.71 of 120 new problems. | The twin's planner (0.01), random actions (0.03), the best move that ignores the goal (0.07). |
| Looking four steps ahead helps, judged after the last step. | 0.71, against 0.57 for looking one step ahead. | About as many predictor calls for the short-sighted planner: 0.55. |
| Looking again helps. | 0.71 with new pictures, 0.37 with imagined ones. | The same number of searches in both. |
| The elbow is the weak spot. | Inside the tolerance on 0.71 of the problems, the shoulder on 0.98. | Misses shared evenly by the joints, or an imagined elbow that obeys as well as the shoulder. |
| The first rule depends on the blob's colour, the planner doesn't. | With a red blob: rule 0.04, planner 0.69. | The same 120 problems, and nothing retrained or rewritten. |
| The planner isn't the best method for this toy. | A rule that doesn't read red solves 1.00 with either blob, the planner 0.71 and 0.69. | The same problems, the same steps and the same measure of success. |

All of this is about one trained predictor in one toy world.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Draw your own goal. Pick the arm's goal joint angles (`GOAL_THETA`, joint 1 between -2.6 and -0.5, joint 2 between -2.2 and 2.2) and where the blob sits in the goal picture, start the arm anywhere (`play(start_theta)`), and watch the receding-horizon planner try to get there.
The cell shows a short move and a longer one, with the error after every step.

Things to try: `model_shuffled` instead of `model`, a gain other than 1, a goal with the hand on top of the blob, or a start on the far side of the picture.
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
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">short move   error after steps 0 to 10: 0.30 0.25 0.29 0.33 0.39 0.39 0.26 0.32 0.39 0.26 0.06
longer move  error after steps 0 to 10: 0.60 0.53 0.42 0.50 0.41 0.47 0.27 0.23 0.07 0.03 0.22</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The short move could be done in one action, yet its error hovers around 0.3 until the last step. The longer one is within 0.03 after step 9, and then leaves again. What would you change in the planner?**

<details><summary>Answer</summary>

The hovering is the dawdling from Part 3: only the end of the plan is scored, so nothing rewards arriving early. Scoring *every* imagined step would. It costs no extra predictor calls, and it's the first item under "Further research".

The longer move ends 0.22 away, outside the tolerance, after being almost exactly there. Its last action comes from a one-step search with nothing after it to correct a mistake. Other starts and goals will show you both kinds of ending.

</details>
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
On it, the baseline (the receding-horizon planner, 4 CEM iterations, 48 candidates per iteration, the learned predictor) succeeds on 0.74; the same planner with the shuffled-action predictor, on 0.03; random actions, on 0.03.
The answers to Q1 to Q3 were fixed from a pilot of the same runs on different problem sets, *before* the first key runs. We had already seen the results of Q4 and Q5 when we wrote those two, and later we moved interval edges in Q2 and Q5. The section after the reveals says why.
The notebook stops if the key runs disagree with the key.
In an earlier run with three search seeds, the headline success stayed within 0.04 of its mean (we did not retrain the predictor from another seed), so an answer that is right only by a hair is not one to rely on.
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
| below 0.10 | 0.10 to 0.28 | 0.28 to 0.50 | 0.50 to 0.70 | 0.70 or above |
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
  run(model, "receding", 4, gain=1.3)    # A
+ run(model, "open", 4, gain=1.3)        # B
+ run(model, "imagined", 4, gain=1.3)    # C
```

**Rank the three success rates, lowest to highest**, writing your order in the form `Z < X = Y` (with your own run letters), with `=` for two within 0.2 of each other.
A is the receding-horizon planner, B is the open-loop planner, C re-plans from imagined states.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A bigger blob &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The blob in every picture was a small grey disc of radius 0.07 (the picture is 1 wide). In Part 4 you painted it red and ran your planner and your first rule again.

**This question changes.** The blob's size instead of its colour: radius 0.20, in the lesson's grey, in every picture. The predictor isn't retrained and the rule isn't rewritten.

```diff
  run(model, "receding", 4)                              # A
+ with blob_look(0.20, (0.45, 0.45, 0.45)):
+     goal_lat = latent_of(goal, goal_blob)              # the goal picture is drawn again with this blob
+     run(model, "receding", 4, goal_lat=goal_lat)       # B
+     run_rule(problems)                                 # C: Part 4's first rule, the one that reads red
```

| run | method | blob |
|---|---|---|
| A | the receding-horizon planner | small and grey, as in the lesson |
| B | the receding-horizon planner | large and grey |
| C | Part 4's first rule, the one that reads red | large and grey |

**Rank the three success rates, lowest to highest**, writing your order in the form `Z < X = Y` (with your own run letters), with `=` for two within 0.2 of each other.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. The rule on a much stronger arm &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** Part 4's first rule turns each joint by exactly the angle that's missing, or by a full action if more than that is missing. It assumes that an action of 1 turns a joint by 0.3 radians. At gain 1.3, where the arm really turns 0.39, you saw in Part 4 how it did.

**This question changes.** The real gain: 2.0, so every action turns a joint twice as far as the rule believes.

```diff
- run_rule(problems, gain=1.3)
+ run_rule(problems, gain=2.0)
```

**What is the rule's success rate?** A pencil gets you close: follow one joint that starts 0.2 radians away from its goal, and one that starts 0.6 away.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.15 | 0.15 to 0.28 | 0.28 to 0.40 | 0.40 or above |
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
    "Q3": Ranking("B = C < A"),
    "Q4": Ranking("B < A < C"),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: fewer candidates</summary>

**Answer: c.** With 8 candidates and 2 elites the planner succeeds on 0.56 of the fresh problems, against 0.74 with 48 candidates.

**The mental model.** CEM's quality depends on how well a round of samples covers the action sequences. Eight samples of a four-step plan for two joints cover little, and the planner still succeeds on more than half of the problems. It also looks again after every step, but we didn't run 8 candidates without that, so we can't say how much of the success is owed to it.

If you chose a or b you expected success to collapse with a much smaller search; it did not. If you chose d or e, remember that success rose with the number of CEM iterations in Part 3: the search budget does matter.

</details>

<details>
<summary>Reveal - Q2: a much stronger arm</summary>

**Answer: b.** At gain 2.0 success is 0.20, against 0.74 at gain 1.0 (random actions at gain 2.0: 0.02).

**The mental model.** Re-planning corrects where the arm *is*, not what the model *believes about actions*. At gain 1.3 the planner still did well in Part 3; at gain 2.0 it mostly fails.
A likely reason is that every step goes twice as far as planned, so near the goal the arm jumps past it, but we didn't inspect the paths.

If you chose d or e you extrapolated the small drop at gain 1.3 too far. If you chose c, you had the right direction and still gave re-planning too much credit: at this gain the planner solves only one problem in five. If you chose a, note that it still does much better than random actions.

</details>

<details>
<summary>Reveal - Q3: looking again, or only searching again?</summary>

**Answer: B = C < A.** At gain 1.3: receding horizon 0.61, open loop 0.20, imagined re-planning 0.16.

**The mental model.** Imagined re-planning searches at every step, but from states the model made up with the wrong gain. It never sees that the real arm went further, so nothing corrects the error, as in open loop.

If you put C between B and A, you gave credit to the extra searching. Part 3's control at gain 1.0 showed no gain from searching again without a new picture.

</details>

<details>
<summary>Reveal - Q4: a bigger blob</summary>

**Answer: B < A < C.** The planner falls from 0.74 to 0.31 with the large grey blob, and the rule still solves every problem.

**The mental model.** Ask what each method relies on. The rule looks for red, blue and green, and a grey blob is none of them, however large. The planner compares whole latents. Our guess is that a large patch which no action can match makes up much of that comparison, but we haven't measured its share.
With the large blob in the goal picture only, and the familiar small one in every frame, the planner reaches 0.38. So the goal picture alone already does much of the damage.

If you put C lowest, you took Part 4's red blob to mean that the rule breaks whenever the blob changes. If you put A and B level, you took it to mean that the planner copes with any blob.

</details>

<details>
<summary>Reveal - Q5: the rule on a much stronger arm</summary>

**Answer: d.** The rule solves 0.33 of the problems at gain 2.0.

**The mental model.** Take a joint that is 0.2 radians short. The rule asks for exactly 0.2, the arm turns 0.4, and now it's 0.2 too far. The next step brings it back to where it was, and so on for ever. Looking again at every step doesn't help, because the rule makes the same mistake every time.
A joint that starts further away takes one full action, 0.6 radians, and then hovers at whatever is left. So a joint ends inside the tolerance if it starts within 0.15 of the goal, or between 0.45 and 0.75 away.
Our offsets are spread evenly up to 0.8 radians, with at least one joint 0.3 or more away. Then both joints do that on about a third of the problems.

That's an approximation. It takes every reading as exact and forgets that the joints have limits. Problem by problem it isn't reliable: for the 120 problems here it predicts 32 successes, the run has 40, and the two disagree on 26 problems. For exactly these problems it says 0.27, which is just inside c; for problems of this kind in general it says about a third, which is d. If you worked out the third, you had the right idea. If you got to c this way, you were close.

If you chose e, you trusted feedback to repair any wrong gain. Given enough steps it does, up to a gain just below 2, but these ten steps are already too few at 1.9, where the rule solves 0.81. If you chose a, you expected the arm to run away. It hovers instead.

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

The next cell reruns all the key runs on the fresh problems and draws the figure below. You don't need to run it. Three numbers in Q5's reveal come from a separate check of ours instead: the 32 predicted successes, the 26 disagreements and the 0.81 at gain 1.9.

We moved the edges in Q2 and Q5 after we had seen the results, so that one and the same guess can't be right twice.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right


def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


started = time.perf_counter()
quiz_problems = make_problems(N_EVAL, seed=3131)  # a fresh set, not the problems of Part 3
quiz_goal = latent_of(quiz_problems["goal"], quiz_problems["goal_blob"])


def quiz_success(m: ACPredictor, mode: str, **kwargs) -> float:
    kwargs.setdefault("goal_lat", quiz_goal)
    return success_rate(run(m, mode, 4, probs=quiz_problems, **kwargs), quiz_problems)


q_base, q_shuffled = quiz_success(model, "receding"), quiz_success(model_shuffled, "receding")
q_random = {gain: success_rate(scripted_path(quiz_problems, "random", gain=gain), quiz_problems) for gain in (1.0, 2.0)}
q1_value = quiz_success(model, "receding", n_samples=8, n_elites=2)
q2_value = quiz_success(model, "receding", gain=2.0)
q3_values = {name: quiz_success(model, mode, gain=1.3) for name, mode in (("A", "receding"), ("B", "open"), ("C", "imagined"))}
q4_values = {"A": q_base}
with blob_look(0.2, (0.45, 0.45, 0.45)):
    big_goal = latent_of(quiz_problems["goal"], quiz_problems["goal_blob"])
    q4_values["B"] = quiz_success(model, "receding", goal_lat=big_goal)
    q4_values["C"] = success_rate(run_rule(quiz_problems), quiz_problems)
q4_goal_only = quiz_success(model, "receding", goal_lat=big_goal)  # the large blob in the goal picture, the small one in every frame
rule_by_gain = {gain: success_rate(run_rule(quiz_problems, gain), quiz_problems) for gain in (1.0, 1.3, 2.0)}
q5_value = rule_by_gain[2.0]
print(f"baseline (learned, receding, 4 iterations, 48 candidates): {q_base:.3f}   shuffled-action predictor: {q_shuffled:.3f}   random actions: {q_random[1.0]:.3f}")
print(f"Q1: 8 candidates, 2 elites: {q1_value:.3f}")
print(f"Q2: gain 2.0: {q2_value:.3f}   (random actions at gain 2.0: {q_random[2.0]:.3f})")
print(f"Q3: success at gain 1.3, receding horizon (A) / open loop (B) / imagined re-planning (C): {q3_values['A']:.3f} / {q3_values['B']:.3f} / {q3_values['C']:.3f}")
print(f"Q4: planner with the small blob (A) / planner with the large blob (B) / rule with the large blob (C): {q4_values['A']:.3f} / {q4_values['B']:.3f} / {q4_values['C']:.3f}")
print(f"Q4 control: planner with the large blob in the goal picture only: {q4_goal_only:.3f}")
print("Q5: rule at gain 1.0 / 1.3 / 2.0: " + " / ".join(f"{v:.3f}" for v in rule_by_gain.values()))
print(f"key runs took {time.perf_counter() - started:.0f} s")
if t.cuda.is_available():
    print(f"Peak GPU memory up to here: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
axes[0].bar(["48 candidates", "8 candidates"], [q_base, q1_value], color=["#6aa6d8", "#1b6ca8"])
axes[0].set(title="Q1: search size", ylabel="success rate", ylim=(0, 1))
axes[1].bar(["gain 1.0", "gain 2.0"], [q_base, q2_value], color=["#6aa6d8", "#c0392b"])
axes[1].set(title="Q2: actuator gain", ylim=(0, 1))
axes[2].bar(["A: receding", "B: open loop", "C: imagined"], [q3_values[k] for k in "ABC"], color=["#1b6ca8", "#e59866", "#8e44ad"])
axes[2].set(title="Q3: planner at gain 1.3", ylim=(0, 1))
axes[3].bar(["A: planner,\nsmall", "B: planner,\nlarge", "C: rule,\nlarge"], [q4_values[k] for k in "ABC"], color=["#6aa6d8", "#1b6ca8", "#e59866"])
axes[3].set(title="Q4: size of the grey blob", ylim=(0, 1.05))
axes[4].bar([f"gain {gain}" for gain in rule_by_gain], list(rule_by_gain.values()), color=["#f0c9a8", "#f0c9a8", "#e59866"])
axes[4].set(title="Q5: the first rule", ylim=(0, 1.05))
fig.tight_layout()
plt.show()
# The written key must match what these runs produced.
EDGES = {'Q1': [0.15, 0.4, 0.62, 0.8], 'Q2': [0.1, 0.28, 0.5, 0.7], 'Q5': [0.05, 0.15, 0.28, 0.4]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
for name, values in (("Q3", q3_values), ("Q4", q4_values)):
    found = Ranking.from_values(values, eps=0.2).key_text
    assert quiz.questions[name].grade(found)[0] == quiz.questions[name].out_of, f"{name}: the key says {quiz.questions[name].key_text}, the runs say {found}"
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">baseline (learned, receding, 4 iterations, 48 candidates): 0.742   shuffled-action predictor: 0.033   random actions: 0.033
Q1: 8 candidates, 2 elites: 0.558
Q2: gain 2.0: 0.200   (random actions at gain 2.0: 0.017)
Q3: success at gain 1.3, receding horizon (A) / open loop (B) / imagined re-planning (C): 0.608 / 0.200 / 0.158
Q4: planner with the small blob (A) / planner with the large blob (B) / rule with the large blob (C): 0.742 / 0.308 / 1.000
Q4 control: planner with the large blob in the goal picture only: 0.383
Q5: rule at gain 1.0 / 1.3 / 2.0: 1.000 / 1.000 / 0.333
key runs took 219 s
Peak GPU memory up to here: 4.3 GiB
The key matches the runs: {'Q1': 'c', 'Q2': 'b', 'Q3': 'B = C &lt; A', 'Q4': 'B &lt; A &lt; C', 'Q5': 'd'}</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

One panel per question. **Q1:** success with 48 and with 8 candidates. **Q2:** success at gain 1.0 and gain 2.0. **Q3:** success of the receding-horizon planner, of the open-loop planner, and of re-planning from imagined states at gain 1.3.
**Q4:** success of the planner with the small and the large grey blob, and of the first rule with the large one. **Q5:** success of the first rule at three gains.

</details>

## What this quiz tested

- **Q1, search size:** fewer candidates cost success (0.56 against 0.74), and the planner stays well above chance.
- **Q2, a wrong model of the arm:** re-planning absorbs a gain of 1.3, not of 2.0 (0.20).
- **Q3, where the feedback comes from:** at gain 1.3 a new observation helps (0.61); searching again from imagined states showed no gain over open loop (0.16 and 0.20).
- **Q4, what each method relies on:** a large grey blob costs the planner more than half of its successes, and the rule doesn't even see it.
- **Q5, the limits of feedback:** at twice the expected gain, looking again doesn't shrink the error any more. The arm jumps back and forth around the goal.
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
## Which directions can an action reach?

In Part 3 the imagined shoulder followed the command, and the imagined elbow less than half-way. Can we see that in the predictor itself, without choosing a plan or a library of frames? Fix a frame's latent $z$ and ask how the predicted next latent changes with the action. That's the **action Jacobian**
$$J=\frac{\partial f(z,a)}{\partial a}\Big|_{a=0}\in\mathbb R^{2\times D},\qquad D=16\cdot1024,$$
two rows, one per joint, each a direction in latent space. To first order, everything an action can do to the predicted next latent is a combination of these two directions: their **span**.

We need something to compare that span with. A **probe** is a linear readout, fit by ridge regression on real frames, of something we know about the frame. We'll fit four, for the two joint angles (controllable) and for the blob's x and y position (nuisance).
The probe's weight vector $w\in\mathbb R^D$ is the direction along which that quantity is read out of the latent. Its **overlap** with the span of $J$ is the cosine of the angle between $w$ and its projection onto the span: 1 if $w$ lies inside the span, 0 if it is orthogonal to it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `fit_probe`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```


`fit_probe(x, y, ridge)` fits ridge regression of a target `y` `[n]` on features `x` `[n, D]` and returns the weight vector `[D]` and the bias. Centre `x` and `y` by their means.
Ridge regression minimises $\|X_cw-y_c\|^2+\lambda n\|w\|^2$ over $w$, where $X_c$ and $y_c$ are the centred features and target and $\lambda=$ `ridge`.
Setting the gradient to zero gives $w=(X_c^\top X_c+\lambda nI)^{-1}X_c^\top y_c$, a $D\times D$ system. With $D=16\cdot1024=16384$ features that is far too big, and we only have $n=3000$ samples.

**Work out for yourself** a form that solves an $n\times n$ system instead. The bias follows from the means: the fit has to pass through $(\bar x,\bar y)$.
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
<details><summary>Hint 1</summary>

The penalty makes $w$ as short as it can be, so $w$ never has a part that no data point can see. What does that say about how $w$ is built from the rows of $X_c$, and how many numbers do you need to describe it?

</details>

<details><summary>Hint 2</summary>

Write $w=X_c^\top\alpha$, put it into the $D\times D$ equation, and look for a factor that both sides share. Check your formula against the $D\times D$ one on a small random problem.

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

`jacfwd` differentiates a function with respect to its first argument. Which of `z` and `a` is held fixed here, and how do you hand `jacfwd` a function of the other one alone? Then check the shape: which axis of the result is the action?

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

If you know the coordinates of `w` along each vector of an orthonormal basis, what is the length of its projection? And why not take the basis from `qr`? Try it on a `J` with two equal rows: how many directions does it return, and how many can the actions reach?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now put the pieces together. We fit the four probes on training latents (the penalty chosen on the last 20% of the training rows, R² reported on the held-out trajectories), take the action Jacobian at each of 40 test frames, and compute for each probe, averaged over those frames:

- the **overlap** of its direction with the Jacobian's span, next to the same overlap for random directions. That's the number to beat: a random direction overlaps a 2-dimensional span by about $\sqrt{2/D}\approx0.011$;
- the probe's **response to actions**: how much its reading of the *predicted* next latent changes per unit of action, divided by the spread (standard deviation) of the quantity over the test frames, so that radians and picture widths get the same unit.
  For scale the table adds a **physical reference**: 0.3 radians divided by the joint's spread, and 0 for the blob. That's what a probe that decodes exactly would report if one unit of action turned the predicted joint by exactly 0.3 radians;
- both numbers again for the shuffled twin, which never learned what an action does.

The overlap says in which direction an action moves the latent, the response says how far.
Of the two motors, the response takes the one that moves the reading most, and it drops the sign. So it can't tell you whether the *right* motor moved the reading, or the right way: a predictor with its two motors swapped would score the same.

**Make a prediction first:** order the four probes by their response to actions. Where will the blob's two land?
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
            "reference": utils.MAX_STEP / p["spread"] if name.startswith("joint") else 0.0,  # the physical size of the turn
        }
    random_overlaps = np.array([jacobian_overlap(J[i % 40], t.randn(J.shape[-1], device=device, generator=generator)) for i in range(200)])
    out["random direction"] = {"R2": float("nan"), "overlap": float(random_overlaps.mean()), "overlap_se": float(random_overlaps.std(ddof=1) / np.sqrt(200)), "response": float("nan"), "reference": float("nan")}
    return out


probes = fit_probes()
probe_rows, twin_rows = probe_table(model, probes), probe_table(model_shuffled, probes)
print(f"{'':<26}{'':>9}{'overlap with the action span':>32}{'response (spreads per unit action)':>42}")
print(f"{'probe':<26}{'test R2':>9}{'learned':>18}{'twin':>14}{'learned':>18}{'twin':>10}{'reference':>14}")
for name, row in probe_rows.items():
    overlap_text = "%.3f +/- %.3f" % (row["overlap"], row["overlap_se"])
    print(f"{name:<26}{row['R2']:>9.2f}{overlap_text:>18}{twin_rows[name]['overlap']:>14.3f}{row['response']:>18.3f}{twin_rows[name]['response']:>10.3f}{row['reference']:>14.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                                       overlap with the action span        response (spreads per unit action)
probe                       test R2           learned          twin           learned      twin     reference
joint 1 (controllable)         1.00   0.059 +/- 0.003         0.008             0.323     0.003         0.495
joint 2 (controllable)         0.97   0.015 +/- 0.001         0.008             0.179     0.011         0.319
blob x (nuisance)              0.98   0.009 +/- 0.001         0.008             0.126     0.008         0.000
blob y (nuisance)              0.98   0.007 +/- 0.001         0.008             0.093     0.011         0.000
random direction                nan   0.010 +/- 0.000         0.010               nan       nan           nan</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**All four quantities can be read off the latent almost perfectly. Can an action move all four?**

<details><summary>Answer</summary>

No: readable isn't the same as controllable.

- **Response, the joints.** Compare each joint with its own reference. The shoulder's reading moves by 0.32 where the real turn is 0.50, and the elbow's by 0.18 where it's 0.32, so 65% and 56%. The twin gets 0.01 or less.
- **Response, the blob.** All four readings respond, the blob's two as well: 0.13 and 0.09, where the reference is 0 and the twin gets 0.01. One possible reason is that the blob probes also use features that the arm changes. We didn't test that.
- **Overlap.** Compare with a random direction (0.010), not with zero. Joint 1 is about six times that (0.059), joint 2 only slightly above it (0.015), and the two blob directions are at or below it (0.009 and 0.007). The twin gets 0.008 everywhere.

The two measures agree on the order, and neither gives a clean "controllable or not" switch. An overlap of 0.059 means that the projection of the probe's direction onto the span has 6% of its length. It's a statement about lengths, not about how much of the joint's signal an action can move.

There's a loose end, too. In Part 3, three imagined steps turned the shoulder by 94% of the real turn and the elbow by 44%. Here the joints look much more alike. The probe is linear and looks at the slope of a single step, the lookup at the end of three large ones. We didn't test which of these makes the difference.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

- **One drawn world.** A two-jointed arm and one grey blob on a dark background. V-JEPA 2 was trained on real video, and real robot cameras show clutter, shadows and other arms.
- **No real robot.** The actions are joint-angle increments in a simulator with a known gain. V-JEPA 2-AC trains its predictor on robot data and plans end-effector motions with a real arm, and its released checkpoint is a different model from the one you trained here.
- **One trained predictor.** The search seeds and the paired intervals say nothing about a second training run, so a small difference between planners might not survive one.
- **A weak elbow we didn't explain.** 29% of the problems fail at 4 CEM rounds, nearly all of them because of joint 2. Either the predictor's half-hearted imagination of the elbow is to blame, or a goal cost that notices it less than the shoulder, or both.
- **Success is a threshold.** It's read off at one tolerance and one moment. You saw how much the moment matters. Another distribution of goals or a longer episode would move every number.
- **No proof that you need the planner.** A rule won in every scene we tried, once its author had seen it fail. We didn't find a scene that only the planner can handle.

## Further research

- **Score every imagined step.** Add up the goal cost over all four imagined latents, not only the last. Does the receding-horizon planner stop dawdling, and does it still end up as close?
- **Blame the elbow.** Start with the cost landscape of joint 2: is its valley as steep as joint 1's, and does it lie on the diagonal? Then try to fix it: train on data in which joint 2 gets larger actions, or pool to 8 x 8 cells, or weight the cells near the hand more in the goal cost. Which of them moves the imagined elbow, and which moves the success rate?
- **Replace the frozen encoder.** Train the I-JEPA of [14.1](../part1_ijepa_from_scratch/14.1_I-JEPA_from_Scratch_exercises.ipynb) on this world's frames, plan in its latent, and compare with V-JEPA 2 on the same problems.
- **Make the nuisance hard.** Try a faster blob, more than one, or one drawn on top of the arm. Which of them breaks the planner, and does a predictor trained *with* such blobs cope?
- **Learn a cost.** Train a small head to predict the true joint error from a pair of latents, and plan with that instead of the L1 distance.

## Reading

- Assran et al., [*V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*](https://arxiv.org/abs/2506.09985) (2025): the action-conditioned V-JEPA 2-AC that this lesson imitates, with its teacher-forcing and rollout losses and its CEM planner. Compare its Figure 9 with your cost landscape.
- [*JEPA-VLA: Video Predictive Embedding is Needed for VLA Models*](https://arxiv.org/abs/2602.11832): predictive video embeddings such as V-JEPA 2 help vision-language-action models learn robot policies.
- [*ACT-JEPA: Novel Joint-Embedding Predictive Architecture for Efficient Policy Representation Learning*](https://arxiv.org/abs/2501.14622): imitation learning with a JEPA objective on action and observation sequences.
- [*Contrastive World Models*](https://arxiv.org/abs/2609.22175): a contrastive alternative to reconstruction for training a latent world model, relevant to the question of what makes a latent distance a good planning cost.
'''
