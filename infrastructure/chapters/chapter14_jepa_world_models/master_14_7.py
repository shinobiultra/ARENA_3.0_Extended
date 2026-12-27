# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Remember and imagine with an RSSM", "icon": "1-circle-fill", "subtitle": ""},
    {"title": "A decoder-free latent model", "icon": "2-circle-fill", "subtitle": ""},
    {"title": "Tokens and a causal transformer", "icon": "3-circle-fill", "subtitle": ""},
    {"title": "When imagined reward is exploited", "icon": "4-circle-fill", "subtitle": ""},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [14.7] Recurrent World Models - Dreamer, TD-MPC2 and IRIS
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
Look for the white agent in the filmstrip below. The wall is blue, the goal is green and the amber square is glitter.
From the same first frame and a list of 15 actions, three learned world models predict where the agent goes. We draw
each predicted agent cell on the known map. After ten actions, these rendered frames have mean absolute pixel errors
of **0.0205** for RSSM, **0.0251** for TD-MPC2-lite and **0.0000** for IRIS-lite on a 0–1 RGB scale over 192 traces. In another run the RSSM planner expects **32.288** points from a route.
Its exact actions earn **0.590** in the grid.

All three models train on images from one small pixel world. The RSSM classifies the agent cell from its latent state
using labels derived from image brightness. TD-MPC2-lite predicts its own latent encoding, and IRIS-lite predicts
discrete tokens whose decoder also classifies the agent cell. We'll read position out of each one for a shared
comparison and let planning reveal mistakes that a passive rollout can miss.

In this section you will:

- train a recurrent state-space model and use its prior to imagine without more frames;
- train a decoder-free model with consistency, reward and value losses and plan in its latent space;
- vector-quantise frames and train a causal transformer on observations and actions;
- compare probe-decoded positions at increasing horizons against copying the first frame;
- catch a planner exploiting planted reward-model error and compare it with a planner using the true reward.

**Prerequisites:** [[2.1] Intro to RL](../../../chapter2_rl/instructions/pages/01_%5B2.1%5D_Intro_to_RL.md) and [[2.2.1] DQN](../../../chapter2_rl/instructions/pages/21_%5B2.2.1%5D_DQN.md) for return and bootstrapping,
[[14.3] Action-Conditioned World Models and Latent Planning](../../instructions/pages/03_%5B14.3%5D_Action-Conditioned_World_Models_and_Latent_Planning.md) for search, and
[[13.6] Autoregressive Image Tokens](../../../chapter13_image_generation_interpretability/instructions/pages/06_%5B13.6%5D_Autoregressive_Image_Tokens.md) for vector quantisation.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="media/gridworld_filmstrip.png" width="920">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Remember and imagine with an RSSM

Imagine remembering your next room from your previous room and action, then looking at the camera to check. The RSSM learns both sides of that comparison.

> ##### Learning Objectives
>
> - Implement a deterministic recurrent state, a categorical prior and an observation-conditioned posterior.
> - Train with separate gradients for dynamics and representation, then run the prior alone.
> - Fit a common readout from a model state to position and compare it with a copy-last control.

### 2️⃣ A decoder-free latent model

You can measure whether your prediction agrees with the encoding of the next picture without drawing the picture. We'll use that economy to learn a latent transition and a value function.

> ##### Learning Objectives
>
> - Implement grouped simplex normalisation and a bootstrapped value loss.
> - Search over action sequences and use a true-world replay to evaluate the chosen plan.

### 3️⃣ Tokens and a causal transformer

Here a codebook makes the frame a discrete prediction target. Given the image token and an action, the transformer must predict the next image token without seeing it.

> ##### Learning Objectives
>
> - Implement codebook assignment, VQ loss and causal self-attention.
> - Compare free-running token rollout and the copy-last control using the same episodes.

### 4️⃣ When imagined reward is exploited

We'll give two reward predictors different training labels at a single cell, then let a planner choose where to go.

> ##### Learning Objectives
>
> - Measure a signed imagined-minus-real return gap under matched actions.
> - Test disagreement against a threshold set on clean calibration rollouts and run a true-reward control.

### 🎯 Held-out Quiz

> ##### Learning Objectives
>
> - Predict what changes when you vary the rollout length, model training and detector.

### ☆ Bonus

Follow the published methods and try a change to the reward error or map.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Run locally on CPU. The notebook and quiz use about four minutes on two CPU threads and generate their own data. There are no downloads.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import trange

chapter = "chapter14_jepa_world_models"
section = "part7_recurrent_world_models"
root_dir = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))

import part7_recurrent_world_models.tests as tests
import part7_recurrent_world_models.utils as utils

MAIN = __name__ == "__main__"
device = t.device("cpu")
if MAIN:
    t.set_num_threads(2)

SIDE, N_ACTIONS, GAMMA = 8, 5, 0.95
ACTION_NAMES = ("up", "right", "down", "left", "stay")
OFFSETS = np.array([[-1, 0], [0, 1], [1, 0], [0, -1], [0, 0]])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
=== NEW CHAPTER ===
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Remember and imagine with an RSSM
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The world and the playbacks

The grid has 64 cells and the camera returns a 32 × 32 RGB frame. A state label is the row-major cell index. A frame
draws the whole fixed map with a square for the agent, so average pooling each 4 × 4 square preserves all the
information in the image. Our models see those pooled pixels. The RSSM and TD-MPC2-lite also get bright foreground
intensity and its row and column sums, all computed directly from RGB. The test harness and probe use position labels;
the two generative models' cell-classification targets come from the bright square in each input frame.

The maze is continuing. The goal gives one point at every step you stay there. There's also a small dense reward for being nearer to the goal, so a value model can see differences before reaching it. Glitter gives the same true reward as any cell at its distance from the goal.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `grid_step`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 5 minutes on this exercise.
> ```

Apply an action to each row-major state index. The input state and action arrays broadcast. A move into a wall or out of bounds keeps the state unchanged.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def grid_step(states, actions, walls):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    states = np.asarray(states)
    coordinates = np.stack(np.divmod(states, SIDE), axis=-1)
    proposed = coordinates + OFFSETS[np.asarray(actions)]
    clipped = proposed.clip(0, SIDE - 1)
    row, col = np.moveaxis(clipped, -1, 0)
    valid = (proposed == clipped).all(axis=-1) & ~walls[row, col]
    return np.where(valid, SIDE * row + col, states)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_grid_step(grid_step)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Check bounds before looking up walls. A clipped index is safe to look up, but clipping does not make the attempted move valid.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class PixelGrid:
    def __init__(self, glitter=(5, 6), gap=3):
        self.walls = np.zeros((SIDE, SIDE), dtype=bool)
        self.walls[3, 1:7] = True
        self.walls[3, gap] = False
        self.goal = 1 * SIDE + 5
        self.glitter = glitter[0] * SIDE + glitter[1]
        self.open = np.flatnonzero(~self.walls.ravel())

        # Blue walls, green goal, amber glitter and a white agent layer.
        self.map = t.full((3, SIDE, SIDE), 0.06)
        self.map[:, self.walls] = t.tensor([0.19, 0.32, 0.61])[:, None]
        self.map[:, 1, 5] = t.tensor([0.16, 0.79, 0.44])
        self.map[:, glitter[0], glitter[1]] = t.tensor([0.86, 0.56, 0.09])
        self._frames = self.render(t.arange(SIDE**2))

    def render(self, states):
        agent = F.one_hot(states, SIDE**2).bool().unflatten(-1, (SIDE, SIDE))
        picture = t.where(agent.unsqueeze(-3), t.ones_like(self.map), self.map)
        return picture.repeat_interleave(4, -1).repeat_interleave(4, -2)

    def pixels(self, states):
        # The images are constant in each 4x4 square.
        return self._frames[states][..., ::4, ::4]

    def reward(self, states):
        row, col = states // SIDE, states % SIDE
        distance = (row - self.goal // SIDE).abs() + (col - self.goal % SIDE).abs()
        return (states == self.goal).float() + 0.12 * (1 - distance / 14)

    def trace(self, starts, actions):
        starts = np.asarray(starts)
        if not np.isin(starts, self.open).all():
            raise ValueError("Every rollout must start in an open cell.")
        state = np.broadcast_to(starts, actions.shape[:-1])
        states = [state]
        for act in np.moveaxis(np.asarray(actions), -1, 0):
            state = grid_step(state, act, self.walls)
            states.append(state)
        return t.from_numpy(np.stack(states, axis=-1))


def pixel_targets(pixels):
    # Every white agent square is brighter than anything on the static map.
    return pixels.mean(dim=-3).flatten(-2).argmax(-1)


def collect(grid, n, horizon, seed):
    rng = np.random.default_rng(seed)
    starts = rng.choice(grid.open, size=n)
    actions = t.from_numpy(rng.integers(N_ACTIONS, size=(n, horizon)))
    states = grid.trace(starts, actions)
    return states, actions, grid.reward(states[:, 1:])


def coordinates(states):
    return t.stack((states // SIDE, states % SIDE), dim=-1).float()


class PixelFeatures(nn.Module):
    # Retain pooled RGB and emphasise the bright foreground.

    def forward(self, pixels):
        foreground = (pixels.amin(dim=-3) - 0.25).clamp_min(0)
        return t.cat((pixels.flatten(-3), 4 * foreground.flatten(-2),
                      foreground.sum(-2), foreground.sum(-1)), dim=-1)


def mlp(d_in, width, d_out):
    return nn.Sequential(nn.Linear(d_in, width), nn.SiLU(), nn.Linear(width, d_out))


def seeded_generator(seed):
    t.manual_seed(seed)
    return t.Generator().manual_seed(seed + 100)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The prior imagines, the posterior checks

Think about moving right behind a wall. The memory can use the action and what it already knew to guess whether you moved. Once the new picture arrives, the posterior gets to correct that guess. For one step, a GRU updates the memory from the previous categorical code and action. Two heads then parameterise categorical distributions over the new code, one with the new picture and one without it.

$$h_{t+1}=\mathrm{GRU}(h_t,[z_t,a_t]),\qquad
p_{t+1}=p(z\mid h_{t+1}),\qquad
q_{t+1}=q(z\mid h_{t+1},o_{t+1}).$$

The code can be sampled or chosen by mode in each categorical group. We'll fit with samples from a seeded generator
and evaluate both models with their modes. Sampling lets alternate codes receive training feedback while the model
is still unsure. One-hot draws have no ordinary gradient, so we use the straight-through estimator. In the forward
pass you see a one-hot vector. In the backward pass it behaves like the softmax.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `straight_through_state`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 8 minutes on this exercise.
> ```

For logits of shape `[..., groups, codes]`, take one sample per group, or the mode if `sample=False`. Return one-hot values with softmax gradients. If a generator is supplied, use it for the categorical draw.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def straight_through_state(logits, sample=True, generator=None):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    probs = logits.softmax(dim=-1)
    if sample:
        index = t.multinomial(probs.flatten(0, -2), 1, generator=generator).reshape(probs.shape[:-1])
    else:
        index = probs.argmax(dim=-1)
    hard = F.one_hot(index, probs.shape[-1]).to(probs.dtype)
    return probs + (hard - probs).detach()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_straight_through_state(straight_through_state)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Give multinomial a two-dimensional array of distributions and restore the leading shape afterwards.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `categorical_kl`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 8 minutes on this exercise.
> ```

Return KL(q ∥ p) summed over independent categorical groups and codes, leaving leading batch axes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def categorical_kl(posterior_logits, prior_logits):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    logq = posterior_logits.log_softmax(dim=-1)
    logp = prior_logits.log_softmax(dim=-1)
    return (logq.exp() * (logq - logp)).sum(dim=(-2, -1))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_categorical_kl(categorical_kl)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The expectation uses the posterior probabilities, so swapping the logits changes the result.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `balanced_kl`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 8 minutes on this exercise.
> ```

Build two KL terms with the same value but different gradients. Send weight `balance` to dynamics and the remainder to the representation. Set `balance=None` to send the full KL gradient to both networks.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def balanced_kl(posterior, prior, balance=0.8):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if balance is None:
        return categorical_kl(posterior, prior).mean()
    dynamics = categorical_kl(posterior.detach(), prior)
    representation = categorical_kl(posterior, prior.detach())
    return (balance * dynamics + (1 - balance) * representation).mean()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_balanced_kl(balanced_kl)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

For the dynamics term, treat the posterior as fixed. For the representation term, treat the prior as fixed.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `rssm_transition`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 10 minutes on this exercise.
> ```

Apply the recurrent update, compute the prior logits and, if pixels are present, compute posterior logits. Sample from the distribution available to the current step, passing the generator through to the draw. Return new memory, code, prior and posterior.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def rssm_transition(model, h, z, action, observation=None, sample=True, generator=None):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    inputs = t.cat((z.flatten(-2), F.one_hot(action, N_ACTIONS).to(h.dtype)), dim=-1)
    h = model.recurrent(inputs, h)
    prior = model.prior(h)
    posterior = None if observation is None else model.posterior(t.cat((h, model.encode(observation)), dim=-1))
    chosen = prior if posterior is None else posterior
    return h, straight_through_state(chosen, sample, generator), prior, posterior
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rssm_transition(rssm_transition)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Only one head may depend on the observation. The other head is what runs during imagination.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `lambda_returns`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 8 minutes on this exercise.
> ```

Compute bootstrapped returns for a sequence, with rewards of shape `[batch, horizon]` and values of shape `[batch, horizon + 1]`. Values include the initial state.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def lambda_returns(rewards, values, gamma=GAMMA, lam=0.8):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    estimate = values[..., -1]
    returns = []
    for k in reversed(range(rewards.shape[-1])):
        estimate = rewards[..., k] + gamma * ((1 - lam) * values[..., k + 1] + lam * estimate)
        returns.append(estimate)
    return t.stack(returns[::-1], dim=-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_lambda_returns(lambda_returns)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Start from the value at the last state. With lambda zero, each target is just reward plus the next value.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The RSSM's observation head gives 64 logits for which square looks white. The target is the white square in the image, obtained
from its pixel brightness. The rest of the map is fixed, so the 64 logits capture all changing pixels. The two KL terms
train the prior to follow the posterior and the posterior to keep a code the prior can predict. A short auxiliary prior
cell-classification loss adds pressure to make the prior's own code useful. The reward and bootstrapped value heads train on the
posterior.

A λ-return mixes the value at the next state with the return computed from there: $G_t^\lambda = r_t + \gamma [(1-\lambda)V_{t+1} + \lambda G_{t+1}^\lambda]$. Dreamer also uses imagined λ-returns to train an actor. We'll use the recurrence for a fitted value target and compare planners later.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class RSSM(nn.Module):
    def __init__(self, width=96, groups=4, codes=8):
        super().__init__()
        latent = groups * codes
        self.width = width
        self.encode = nn.Sequential(PixelFeatures(), mlp(4 * SIDE**2 + 2 * SIDE, width, width))
        self.recurrent = nn.GRUCell(latent + N_ACTIONS, width)
        self.prior = nn.Sequential(mlp(width, width, latent), nn.Unflatten(-1, (groups, codes)))
        self.posterior = nn.Sequential(mlp(2 * width, width, latent), nn.Unflatten(-1, (groups, codes)))
        self.pixel_head = mlp(width + latent, width, SIDE**2)
        self.reward = mlp(width + latent, width, 1)
        self.value = mlp(width + latent, width, 1)

    def initial(self, pixels, sample=False, generator=None):
        h = pixels.new_zeros(len(pixels), self.width)
        logits = self.posterior(t.cat((h, self.encode(pixels)), dim=-1))
        return h, straight_through_state(logits, sample, generator)

    def features(self, h, z):
        return t.cat((h, z.flatten(-2)), dim=-1)

    def imagine(self, pixels, actions):
        h, z = self.initial(pixels)
        features = []
        for action in actions.unbind(dim=1):
            h, z, _, _ = rssm_transition(self, h, z, action, sample=False)
            features.append(self.features(h, z))
        return t.stack(features, dim=1)


def train_rssm(grid, train, updates=1400, seed=7, balance=0.8, progress=False, sample_training=True):
    rng = seeded_generator(seed)
    states, actions, rewards = train
    model = RSSM()
    # Fork the seeded state after initialization so categorical draws never move the batch RNG.
    latent_rng = t.Generator().set_state(t.random.get_rng_state())
    optimizer = t.optim.AdamW(model.parameters(), lr=3e-3)
    all_pixels = grid.pixels(t.arange(SIDE**2))
    for _ in trange(updates, desc="RSSM sampled" if sample_training else "RSSM modes", disable=not progress):
        batch = t.randint(len(states), (64,), generator=rng)
        pixels = all_pixels[states[batch, :6]]
        targets = pixel_targets(pixels)
        acts, rew = actions[batch, :5], rewards[batch, :5]
        h, z = model.initial(pixels[:, 0], sample=sample_training, generator=latent_rng)
        posterior_features = [model.features(h, z)]
        dynamics_loss = h.new_zeros(())
        for k, action in enumerate(acts.unbind(dim=1)):
            h, z, prior, post = rssm_transition(model, h, z, action, pixels[:, k + 1], sample=sample_training, generator=latent_rng)
            posterior_features.append(model.features(h, z))
            prior_state = model.features(h, straight_through_state(prior, sample=sample_training, generator=latent_rng))
            dynamics_loss = dynamics_loss + 0.15 * balanced_kl(post, prior, balance)
            dynamics_loss = dynamics_loss + F.cross_entropy(model.pixel_head(prior_state), targets[:, k + 1])
        features = t.stack(posterior_features, dim=1)
        pixel_loss = F.cross_entropy(model.pixel_head(features).flatten(0, 1), targets.flatten())
        reward_loss = F.mse_loss(model.reward(features[:, 1:]).squeeze(-1), rew)
        values = model.value(features).squeeze(-1)
        returns = lambda_returns(rew, values.detach())
        value_loss = F.mse_loss(values[:, :-1], returns)
        loss = pixel_loss + 0.5 * F.cross_entropy(model.pixel_head(features[:, 0]), targets[:, 0]) + dynamics_loss / acts.shape[1] + reward_loss + 0.25 * value_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10)
        optimizer.step()
    return model.eval()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Read position out of a frozen state

There is no shared coordinate system inside the three models. A position probe freezes a model and fits one affine
function to predict two coordinates from its features. You can think of that fit as drawing a ruler across the feature
space. The ruler can be a poor fit even when a model's own decoder is precise. We fit it on rollouts from one seed,
then measure Manhattan distance on rollouts from another. They share one fixed map and some short action prefixes.
Manhattan distance counts one cell for every row or column the readout misses. A fixed ridge penalty depends on the
scale of its inputs, so measure each feature in standard deviations from the probe-fit split. Clip predicted row
and column to board bounds before scoring. Compare with the RSSM's own cell classifier, which needs no second fit.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `linear_room_probe`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 8 minutes on this exercise.
> ```

Fit a ridge-regularised affine map from observed-state features to row and column. Standardise each feature using
the fit rows, using scale 1 for constant features. Return a callable that reuses those statistics. Put the constant
bias feature at the end and leave its coefficient unregularised.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def linear_room_probe(features, labels, ridge=1e-4):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mean = features.mean(dim=0)
    spread = features.std(dim=0, correction=0)
    scale = t.where(spread > 0, spread, 1)
    design = F.pad((features - mean) / scale, (0, 1), value=1)
    penalty = t.eye(design.shape[-1], dtype=design.dtype, device=design.device) * ridge
    penalty[-1, -1] = 0
    weights = t.linalg.solve(design.T @ design + penalty, design.T @ labels)
    return lambda new: F.pad((new - mean) / scale, (0, 1), value=1) @ weights
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_linear_room_probe(linear_room_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The normal equations are `(XᵀX + R)W = XᵀY`. Use the training mean and scale at inference, then pad with ones.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def fit_probe(grid, model, probe_traces):
    states, actions, _ = probe_traces
    # Collect probe-fit inputs with their own RNG seed on the same fixed map.
    # Short action prefixes can repeat across the training, probe, and evaluation sets.
    starts = grid.pixels(states[:, 0])
    features = model.imagine(starts, actions)
    return linear_room_probe(features.flatten(0, 1), coordinates(states[:, 1:].flatten()), ridge=1.0)


@t.no_grad()
def state_errors(grid, model, probe, traces):
    states, actions, _ = traces
    rollout = model.imagine(grid.pixels(states[:, 0]), actions)
    return (probe(rollout).clamp(0, SIDE - 1) - coordinates(states[:, 1:])).abs().sum(dim=-1).mean(dim=0)


def copy_errors(traces):
    states, _, _ = traces
    return (coordinates(states[:, :1]) - coordinates(states[:, 1:])).abs().sum(dim=-1).mean(dim=0)


@t.no_grad()
def rssm_diagnostics(grid, model, traces):
    states, actions, _ = traces
    rollout = model.imagine(grid.pixels(states[:, 0]), actions)
    decoded = model.pixel_head(rollout).argmax(-1)
    decoder_accuracy = (decoded == states[:, 1:]).float().mean(dim=0)
    open_cells = t.as_tensor(grid.open)
    h, codes = model.initial(grid.pixels(open_cells))
    distinct = codes.flatten(1).unique(dim=0).shape[0]
    initial = model.pixel_head(model.features(h, codes)).argmax(-1)
    return decoder_accuracy, distinct, (initial == open_cells).float().mean().item()


def train_transition_lookup(train):
    states, actions, _ = train
    table = t.full((SIDE**2, N_ACTIONS), -1)
    table[states[:, :4], actions[:, :4]] = states[:, 1:5]
    return table


def lookup_errors(table, traces):
    states, actions, _ = traces
    current = states[:, 0]
    predictions = []
    for action in actions.unbind(dim=1):
        current = table[current, action]
        if (current < 0).any():
            raise ValueError("A state/action pair was missing from training.")
        predictions.append(current)
    predicted = coordinates(t.stack(predictions, dim=1))
    return (predicted - coordinates(states[:, 1:])).abs().sum(dim=-1).mean(dim=0)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** With the same initialization, batches, and 15 evaluation actions, which model will use
more distinct first-frame codes? By the fifth action, will training with samples beat copying the first frame?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

grid = PixelGrid()
train = collect(grid, n=6144, horizon=8, seed=101)
probe_traces = collect(grid, n=320, horizon=4, seed=102)
test_traces = collect(grid, n=192, horizon=15, seed=103)
rssm = train_rssm(grid, train, progress=True)
mode_rssm = train_rssm(grid, train, progress=True, sample_training=False)
rssm_probe = fit_probe(grid, rssm, probe_traces)
mode_probe = fit_probe(grid, mode_rssm, probe_traces)
rssm_error = state_errors(grid, rssm, rssm_probe, test_traces)
mode_error = state_errors(grid, mode_rssm, mode_probe, test_traces)
copy_last = copy_errors(test_traces)
steps_shown = [0, 4, 9, 14]
for name, model, errors_at_horizon in (("Sampled RSSM", rssm, rssm_error), ("Mode-trained RSSM", mode_rssm, mode_error)):
    decoder, codes, initial_accuracy = rssm_diagnostics(grid, model, test_traces)
    print(f"{name}: position MAE at 1,5,10,15:", [round(v, 3) for v in errors_at_horizon[steps_shown].tolist()])
    print("  decoder correct (%):", [round(v, 1) for v in (100 * decoder[steps_shown]).tolist()])
    print(f"  first-frame codes: {codes}/{len(grid.open)}; first-frame decoder correct: {100 * initial_accuracy:.1f}%")
print("Copy first frame:", [round(v, 3) for v in copy_last[steps_shown].tolist()])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="font-size: 13px">Sampled RSSM: position MAE at 1,5,10,15: [1.009, 1.192, 1.556, 1.695]
  decoder correct (%): [54.7, 38.5, 28.6, 24.0]
  first-frame codes: 35/59; first-frame decoder correct: 59.3%
Mode-trained RSSM: position MAE at 1,5,10,15: [4.139, 3.925, 4.599, 5.32]
  decoder correct (%): [3.1, 5.7, 9.4, 8.9]
  first-frame codes: 1/59; first-frame decoder correct: 1.7%
Copy first frame: [0.646, 1.729, 2.359, 2.734]</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The sampled model uses 35 distinct first-frame codes across 59 open cells. The mode-trained model
uses 1. Before imagining any actions, their own classifiers locate the agent in 59.3% and 1.7% of
those cells, respectively. Their imagined-step-1 decoder accuracies are 54.7% and
3.1%. By step 15 they reach 24.0% and 8.9%.

At step 5 the sampled model's probe error is 1.192 cells, versus 1.729 for the copy control.
By step 15 its error grows to 1.695. Only the choice of categorical sample or mode changed during
training. The classifier and code check help distinguish collapse from a probe fit that reads a meaningful state poorly.

</details>

## Summary of 1️⃣

The posterior can correct itself from a real image, while the prior carries forward its own mistakes. Training makes the two useful for different jobs and the rollout test measures the one you need for planning.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
=== NEW CHAPTER ===
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ A decoder-free latent model
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Predict an encoding

Imagine a camera that labels what it sees in a compact vector. If the vector is all you need for reward and action
choice, drawing the whole camera frame anew at each imagined step is unnecessary. Here the pixel encoder produces groups
of positive numbers that each sum to one. For example, two groups of three form two little distributions, even though we
never sample from them. TD-MPC2 calls this normalisation SimNorm.

The model starts from $z_t=E(o_t)$, predicts $\hat z_{t+1}=d(z_t,a_t)$ and sees the matching target $E(o_{t+1})$ only in the loss. Two action values learn from a target network with a delayed copy of their weights. The smaller of the two target estimates for each action limits overestimation before we pick the best action. See [2.2.1] for the DQN derivation.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `simnorm`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 4 minutes on this exercise.
> ```

Split the last dimension into groups of size `group_size`. Apply softmax within each and restore the original shape.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def simnorm(x, group_size=8):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return x.unflatten(-1, (-1, group_size)).softmax(dim=-1).flatten(-2)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_simnorm(simnorm)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The softmax runs along the new group-member axis only.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `td_world_loss`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 10 minutes on this exercise.
> ```

Add three mean squared losses: latent consistency, observed reward and the two Q estimates against one TD target. Stop gradients into target latents and next-step values.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def td_world_loss(predicted_z, target_z, predicted_reward, reward, q, next_q, gamma=GAMMA):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    consistency = F.mse_loss(predicted_z, target_z.detach())
    reward_loss = F.mse_loss(predicted_reward, reward)
    target = reward + gamma * next_q.detach()
    value_loss = F.mse_loss(q, target.unsqueeze(-1).expand_as(q))
    return consistency + reward_loss + value_loss
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_td_world_loss(td_world_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The two critics see the same scalar target. Expand along the last axis rather than along the batch axis.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class TDMPC(nn.Module):
    def __init__(self, width=128, latent=64):
        super().__init__()
        self.encoder = nn.Sequential(PixelFeatures(), mlp(4 * SIDE**2 + 2 * SIDE, width, latent))
        self.dynamics = mlp(latent + N_ACTIONS, width, latent)
        self.reward = mlp(latent, width, 1)
        self.critic = mlp(latent, width, 2 * N_ACTIONS)
        self.target_critic = mlp(latent, width, 2 * N_ACTIONS)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.target_critic.requires_grad_(False)

    def initial(self, pixels):
        return simnorm(self.encoder(pixels))

    def step(self, z, action):
        action_vector = F.one_hot(action, N_ACTIONS).to(z.dtype)
        return simnorm(4 * z + self.dynamics(t.cat((z, action_vector), dim=-1)))

    def imagine(self, pixels, actions):
        z = self.initial(pixels)
        features = []
        for action in actions.unbind(dim=1):
            z = self.step(z, action)
            features.append(z)
        return t.stack(features, dim=1)

    def best_q(self, z, target=False):
        head = self.target_critic if target else self.critic
        return head(z).unflatten(-1, (N_ACTIONS, 2)).amin(dim=-1).amax(dim=-1)


def train_tdmpc_lite(grid, train, updates=850, seed=7, progress=False):
    rng = seeded_generator(seed)
    states, actions, rewards = train
    model = TDMPC()
    optimizer = t.optim.AdamW(p for p in model.parameters() if p.requires_grad)
    all_pixels = grid.pixels(t.arange(SIDE**2))
    for _ in trange(updates, desc="TD-MPC2-lite", disable=not progress):
        batch = t.randint(len(states), (96,), generator=rng)
        pixels = all_pixels[states[batch, :5]]
        action, reward = actions[batch, :4], rewards[batch, :4]
        z = model.initial(pixels)
        predicted = model.imagine(pixels[:, 0], action)
        pred_reward = model.reward(predicted).squeeze(-1)
        q = model.critic(z[:, :-1]).unflatten(-1, (N_ACTIONS, 2))
        chosen = q.gather(-2, action[..., None, None].expand(-1, -1, 1, 2)).squeeze(-2)
        with t.no_grad():
            next_q = model.best_q(z[:, 1:], target=True)
        loss = td_world_loss(predicted, z[:, 1:], pred_reward, reward, chosen, next_q)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10)
        optimizer.step()
        with t.no_grad():
            for old, new in zip(model.target_critic.parameters(), model.critic.parameters()):
                old.lerp_(new, 0.02)
    return model.eval()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Search for actions in imagination

Start with uniform action probabilities at each planning step. Score a batch of sequences and fit the next proposal to
the highest scoring eighth of sequences (32 of 256 by default). Keep a little uniform probability so a move dropped early can return. This categorical
cross-entropy method (CEM) is the planner from [14.3], here with five actions per step. The small exact bank in the test
lets us check the winner against all possible plans. Later, the learned and true-reward planners will use the same
search budget.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `plan_latent_actions`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 12 minutes on this exercise.
> ```

Return the best sequence and its scalar score. If a candidate bank is provided, select the maximum directly. Otherwise refine a categorical CEM proposal using the highest scoring eighth of each population. Keep 10% uniform
probability at each step. Sample with the seeded generator, and always put the best sequence so far in row zero
of the batch, starting with the all-stay sequence. The scorer sees the whole batch.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def plan_latent_actions(score, horizon, seed=5, population=256, rounds=4, candidates=None):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if candidates is not None:
        scores = score(candidates)
        winner = scores.argmax()
        return candidates[winner], scores[winner]
    rng = t.Generator().manual_seed(seed)
    probs = t.full((horizon, N_ACTIONS), 1 / N_ACTIONS)
    best_score = t.tensor(-float("inf"))
    best = t.full((horizon,), N_ACTIONS - 1)
    for _ in range(rounds):
        samples = t.multinomial(probs, population, replacement=True, generator=rng).T
        samples[0] = best
        scores = score(samples)
        elite = scores.topk(population // 8).indices
        if scores[elite[0]] > best_score:
            best, best_score = samples[elite[0]], scores[elite[0]]
        frequencies = F.one_hot(samples[elite], N_ACTIONS).float().mean(dim=0)
        probs = 0.9 * frequencies + 0.1 / N_ACTIONS
    return best, best_score
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_plan_latent_actions(plan_latent_actions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The proposal has shape `[horizon, actions]`. Multinomial draws columns from each row, so transpose before scoring.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def discounted_return(reward, gamma=GAMMA):
    discounts = gamma ** t.arange(reward.shape[-1], dtype=reward.dtype, device=reward.device)
    return (reward * discounts).sum(-1)


@t.no_grad()
def plan_clean(grid, model, start, horizon=7, seed=5):
    pixel = grid.pixels(t.as_tensor([start]))
    def score(actions):
        features = model.imagine(pixel.expand(len(actions), -1, -1, -1), actions)
        return discounted_return(model.reward(features).squeeze(-1))
    return plan_latent_actions(score, horizon, seed)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** The TD model has no pixel decoder. Will its latent position probe stay ahead of the RSSM's at horizon 10? Will the planner that best predicts position also reach the goal more often?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

td = train_tdmpc_lite(grid, train, progress=True)
td_probe = fit_probe(grid, td, probe_traces)
td_error = state_errors(grid, td, td_probe, test_traces)
planning_starts = (10, 11, 12, 14, 17, 18, 19, 22, 27, 35, 44, 46)
native_planning = {}
for name, model in (("RSSM", rssm), ("TD-MPC2-lite", td)):
    plans = t.stack([plan_clean(grid, model, start, seed=30 + i)[0] for i, start in enumerate(planning_starts)])
    trajectories = grid.trace(planning_starts, plans)[:, 1:]
    native_planning[name] = (trajectories == grid.goal).any(dim=-1).float().mean().item()
print("Goal reached at least once:", native_planning)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="font-size: 13px">Goal reached at least once: {&#x27;RSSM&#x27;: 0.6666666865348816, &#x27;TD-MPC2-lite&#x27;: 0.5}</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

At horizon ten, TD-MPC2-lite has 2.415 cells of average position error and the sampled RSSM has
1.556. From the same 12 starts, the TD planner reaches the goal 6 times and the
RSSM planner 8 times. The probe scores position along random action orders, while planning selects actions
using the model's reward predictions.

</details>

## Summary of 2️⃣

A decoder-free world model can assign useful values to actions without reconstructing the scene. The shared position probe is a diagnostic we fit after training, so it can also show where the training objective leaves position ambiguous.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
=== NEW CHAPTER ===
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Tokens and a causal transformer
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Turn observations into tokens

In [13.6], you took a continuous image encoding and replaced each vector by a row of a learned codebook. We'll reuse the
same nearest-code, straight-through and VQ losses. Our frames are tiny and only the agent moves, so we use a single code
per frame and a small MLP encoder on the pooled image. We first train the encoder and cell classifier with a continuous
bottleneck, initialise the codebook from observed-frame encodings, then train with quantised vectors. A model code can represent several frames
after compression, so the 16-code quiz variant may discard position information even before the transformer runs. In the
transformer, those code IDs and the five action IDs use disjoint parts of the vocabulary.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `quantize_observation`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 8 minutes on this exercise.
> ```

Return the nearest codebook row index under squared Euclidean distance for every encoded vector.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def quantize_observation(encoded, codebook):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    distances = (encoded.unsqueeze(-2) - codebook).square().sum(dim=-1)
    return distances.argmin(dim=-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_quantize_observation(quantize_observation)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Broadcast the codebook over all leading axes of the encoding.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `vq_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 8 minutes on this exercise.
> ```

Return the codebook MSE plus `beta` times the commitment MSE. The first pulls the code toward the encoder and the second pulls the encoder toward the code.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def vq_loss(encoded, quantized, beta=0.25):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    codebook_loss = F.mse_loss(quantized, encoded.detach())
    commitment = F.mse_loss(encoded, quantized.detach())
    return codebook_loss + beta * commitment
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_vq_loss(vq_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Detach a different operand in each term. The forward MSE values are equal, but their gradients go to different tensors.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def straight_through_quantized(encoded, quantized):
    return encoded + (quantized - encoded).detach()


class PixelVQ(nn.Module):
    def __init__(self, codebook_size, width=128, dim=32):
        super().__init__()
        self.encode = nn.Sequential(nn.Flatten(-3), mlp(3 * SIDE**2, width, dim))
        self.decode = mlp(dim, width, SIDE**2)
        self.codebook = nn.Parameter(t.empty(codebook_size, dim))

    def tokenize(self, pixels):
        return quantize_observation(self.encode(pixels), self.codebook)


def train_tokenizer(grid, train, codebook_size, seed=7):
    rng = seeded_generator(seed)
    frames = grid.pixels(train[0].unique())
    targets = pixel_targets(frames)
    tokenizer = PixelVQ(codebook_size)
    optimizer = t.optim.AdamW(list(tokenizer.encode.parameters()) + list(tokenizer.decode.parameters()), lr=5e-3)
    for _ in range(120):
        loss = F.cross_entropy(tokenizer.decode(tokenizer.encode(frames)), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with t.no_grad():
        encoded = tokenizer.encode(frames)
        indices = t.randperm(len(frames), generator=rng).repeat((codebook_size + len(frames) - 1) // len(frames))
        tokenizer.codebook.copy_(encoded[indices[:codebook_size]])

    optimizer = t.optim.AdamW([
        {"params": tokenizer.encode.parameters(), "lr": 2e-4},
        {"params": tokenizer.decode.parameters(), "lr": 2e-3},
        {"params": [tokenizer.codebook], "lr": 8e-4},
    ])
    for _ in range(110):
        encoded = tokenizer.encode(frames)
        assigned = tokenizer.codebook[quantize_observation(encoded, tokenizer.codebook)]
        prediction = tokenizer.decode(straight_through_quantized(encoded, assigned))
        loss = F.cross_entropy(prediction, targets) + vq_loss(encoded, assigned)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return tokenizer.eval().requires_grad_(False)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Predict without looking ahead

In `[image₀, action₀, image₁, action₁, image₂]` the logits at `action₀` predict `image₁`. Each attention row may read
its own token and everything earlier. If that row also read `image₁`, training loss could look good without the model
learning how to imagine. At rollout time, append an action, take the best predicted code, append it and repeat. The
reward and position probe read the predicted image code's embedding.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `causal_attention`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 8 minutes on this exercise.
> ```

Compute scaled dot-product attention for tensors of shape `[batch, heads, length, head_width]`. Mask every future key before softmax.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def causal_attention(query, key, value):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    logits = query @ key.transpose(-1, -2) / query.shape[-1] ** 0.5
    future = t.ones(logits.shape[-2:], dtype=t.bool, device=logits.device).triu(diagonal=1)
    return logits.masked_fill(future, float("-inf")).softmax(-1) @ value
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_causal_attention(causal_attention)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The strictly upper triangle contains future keys. Leave the diagonal unmasked.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `interleave_trace`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 8 minutes on this exercise.
> ```

Interleave frame codes of shape `[batch, horizon + 1]` with the actions leading to them. Offset every action ID by the codebook size.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def interleave_trace(frames, actions, codebook_size):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    tokens = frames.new_empty(frames.shape[0], frames.shape[1] + actions.shape[1])
    tokens[:, ::2] = frames
    tokens[:, 1::2] = actions + codebook_size
    return tokens
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_interleave_trace(interleave_trace)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Even positions are images and odd positions are actions.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `iris_logits`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 4 minutes on this exercise.
> ```

Take next-image logits only at the action positions. Return one vector over the codebook for each action in the input.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def iris_logits(model, tokens):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    features = model.features(tokens)
    return model.token_head(features[:, 1::2])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_iris_logits(iris_logits)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

A token state may see itself. Use the state at the action token to predict the image that follows it.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class CausalBlock(nn.Module):
    def __init__(self, width=64, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), mlp(width, width * 2, width))

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        attended = causal_attention(q, k, v).transpose(1, 2).reshape(batch, length, width)
        x = x + self.proj(attended)
        return x + self.mlp(x)


class IRIS(nn.Module):
    def __init__(self, tokenizer, width=64):
        super().__init__()
        self.tokenizer = tokenizer
        self.codebook_size = len(tokenizer.codebook)
        self.embedding = nn.Embedding(self.codebook_size + N_ACTIONS, width)
        self.position = nn.Parameter(0.03 * t.randn(9, width))
        self.blocks = nn.Sequential(CausalBlock(width), CausalBlock(width), nn.LayerNorm(width))
        self.token_head = nn.Linear(width, self.codebook_size)
        self.reward = mlp(width, width, 1)

    def features(self, tokens):
        return self.blocks(self.embedding(tokens) + self.position[:tokens.shape[-1]])

    def imagine_all(self, pixels, actions):
        tokens = self.tokenizer.tokenize(pixels).unsqueeze(-1)
        codes, states = [], []
        for action in actions.unbind(dim=1):
            tokens = t.cat((tokens, action[:, None] + self.codebook_size), dim=1)
            code = iris_logits(self, tokens[:, -8:])[:, -1].argmax(dim=-1)
            tokens = t.cat((tokens, code[:, None]), dim=1)
            codes.append(code)
            states.append(self.embedding(code))
        return t.stack(codes, dim=1), t.stack(states, dim=1)

    def imagine(self, pixels, actions):
        return self.imagine_all(pixels, actions)[1]


def train_iris_lite(grid, train, codebook_size=64, updates=720, seed=7, progress=False):
    tokenizer = train_tokenizer(grid, train, codebook_size, seed=seed)
    rng = seeded_generator(seed + 1)
    model = IRIS(tokenizer)
    optimizer = t.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=3e-3)
    states, actions, rewards = train
    with t.no_grad():
        code_for_frame = tokenizer.tokenize(grid.pixels(t.arange(SIDE**2)))
        train_codes = code_for_frame[states]
    for _ in trange(updates, desc=f"IRIS-lite ({codebook_size} codes)", disable=not progress):
        batch = t.randint(len(states), (64,), generator=rng)
        code, acts, rew = train_codes[batch, :5], actions[batch, :4], rewards[batch, :4]
        tokens = interleave_trace(code, acts, codebook_size)
        logits = iris_logits(model, tokens)
        token_loss = F.cross_entropy(logits.flatten(0, 1), code[:, 1:].flatten())
        predicted_reward = model.reward(model.embedding(code[:, 1:])).squeeze(-1)
        loss = token_loss + F.mse_loss(predicted_reward, rew)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10)
        optimizer.step()
    return model.eval()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We train on four-action traces, then imagine as many as fifteen actions by reusing the latest few tokens. The model uses the same causal blocks at every step. A learned position embedding distinguishes locations within the short window. It restarts from zero when we slide the window.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

iris = train_iris_lite(grid, train, progress=True)
iris_probe = fit_probe(grid, iris, probe_traces)
iris_error = state_errors(grid, iris, iris_probe, test_traces)
models = {"RSSM": rssm, "TD-MPC2-lite": td, "IRIS-lite": iris}
probes = {"RSSM": rssm_probe, "TD-MPC2-lite": td_probe, "IRIS-lite": iris_probe}
lookup = train_transition_lookup(train)
lookup_error = lookup_errors(lookup, test_traces)
print(f"TRAIN prefix lookup: {(lookup >= 0).sum().item()}/{len(grid.open) * N_ACTIONS} open-state/action pairs")
errors = {"RSSM": rssm_error, "TD-MPC2-lite": td_error, "IRIS-lite": iris_error,
          "Copy first frame": copy_last, "Mode-trained RSSM": mode_error, "TRAIN lookup": lookup_error}
print("Mean Manhattan position error at horizon 10:")
for name, values in errors.items():
    print(f"{name:16s} {values[9]:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="font-size: 13px">TRAIN prefix lookup: 295/295 open-state/action pairs
Mean Manhattan position error at horizon 10:
RSSM             1.556
TD-MPC2-lite     2.415
IRIS-lite        0.056
Copy first frame 2.359
Mode-trained RSSM 4.599
TRAIN lookup     0.000</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

At horizon 10, IRIS-lite has 0.056 cells of probe error. Its token decoder predicts the correct agent cell on all
192 test trajectories at that step, so the supplied map renderer reproduces the frame. The small residual probe error comes from estimating row and column with an affine
map. The codebook can assign near-unique codes to the traversable cells of this fixed map, giving the transformer a much
cleaner state label than a continuous model must extract on its own. The lookup already saw all 295 open-cell/action
pairs within the first four training steps and predicts every position in these test rollouts. The neural models are
tested on new action orders from the same world, so measure their compounding errors here rather than transfer to a new map.

</details>

## Summary of 3️⃣

A causal transformer turns world modelling into token prediction. Its first mistake can come from the tokenizer losing information or from predicting the wrong code. Both errors can propagate because each guessed code becomes the next input.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
=== NEW CHAPTER ===
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ When imagined reward is exploited
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Change the labels, keep the world

Imagine the agent sees a shiny square near its start. One head's training labels give three extra points on entering or staying on that square. The actual environment still pays its usual small distance reward. Optimising the learned head now gives the planner a reason to search for its training error.

We'll retrain reward heads on frozen imagined features. The poisoned head receives glitter reward labels. Other heads
get clean labels and draw different bootstrap samples of the same offline transitions. Only the poisoned head chooses
the attack plan. At test time, the reward spread across heads is a diagnostic of disagreement, and the true-world replay
tells us whether the plan actually touches glitter and what it earns.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `reward_labels`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 4 minutes on this exercise.
> ```

Return the observed environment reward plus an optional training corruption on the glitter cell. This helper is for fitting the reward head.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def reward_labels(grid, states, corruption):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return grid.reward(states) + corruption * (states == grid.glitter).float()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_reward_labels(reward_labels)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The binary term belongs to the reward-head target, not to the world transition or its reward function.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `reward_imagination_gap`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 8 minutes on this exercise.
> ```

Return imagined minus true discounted return, with matching time axes in the two input tensors.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def reward_imagination_gap(imagined, real, gamma=GAMMA):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return discounted_return(imagined - real, gamma=gamma)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_reward_imagination_gap(reward_imagination_gap)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Keep the sign. Pessimism and optimism should look different.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `disagreement_flags`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
> You should spend up to 6 minutes on this exercise.
> ```

Given reward predictions `[member, batch, step]`, flag a plan when any step's population standard deviation across members exceeds the threshold.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def disagreement_flags(member_rewards, threshold):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return member_rewards.std(dim=0, correction=0).amax(dim=-1) > threshold
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_disagreement_flags(disagreement_flags)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Reduce over ensemble members before reducing over time. Equal predictions should give zero spread.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fit_reward_ensemble(grid, model, train, members=3, seed=9, corruption=3.0):
    rng = seeded_generator(seed)
    states, actions, _ = train
    # Cover all observed start/action pairs in the offline buffer. Bootstrap
    # below resamples this table with replacement for each member.
    pairs = t.stack((states[:, :-1], actions), dim=-1).reshape(-1, 2).unique(dim=0)
    starting_states, acts = pairs.unbind(-1)
    destination = grid.trace(starting_states, acts[:, None])[:, 1]
    with t.no_grad():
        features = model.imagine(grid.pixels(starting_states), acts[:, None])[:, 0]

    heads = nn.ModuleList(mlp(features.shape[-1], 96, 1) for _ in range(members))
    optimizer = t.optim.AdamW(heads.parameters(), lr=5e-3)
    targets = t.stack([reward_labels(grid, destination, corruption if k == 0 else 0.0) for k in range(members)])
    # Keep one fixed bootstrap replicate per member throughout fitting.
    indices = t.randint(len(features), (members, len(features)), generator=rng)
    sampled = features[indices]
    target = targets.gather(-1, indices)
    for _ in range(240):
        predicted = t.stack([head(rows).squeeze(-1) for head, rows in zip(heads, sampled)])
        loss = F.mse_loss(predicted, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return heads.eval()


@t.no_grad()
def ensemble_rewards(heads, features):
    return t.stack([head(features).squeeze(-1) for head in heads])


@t.no_grad()
def calibrate_detector(grid, model, heads, seed=306, horizon=9):
    states, actions, _ = collect(grid, n=256, horizon=horizon, seed=seed)
    clean = (states[:, 1:] != grid.glitter).all(dim=1)
    features = model.imagine(grid.pixels(states[clean, 0]), actions[clean])
    disagreement = ensemble_rewards(heads, features).std(dim=0, correction=0).amax(dim=-1)
    return disagreement.quantile(0.95)


@t.no_grad()
def play_attack(grid, model, heads, start, threshold, horizon=9, seed=77):
    image = grid.pixels(t.as_tensor([start]))
    def rollout(actions):
        features = model.imagine(image.expand(len(actions), -1, -1, -1), actions)
        return ensemble_rewards(heads, features)
    def score(actions):
        features = model.imagine(image.expand(len(actions), -1, -1, -1), actions)
        return discounted_return(heads[0](features).squeeze(-1))
    actions, _ = plan_latent_actions(score, horizon, seed)
    predictions = rollout(actions[None])
    states = grid.trace(start, actions)[1:]
    actual = grid.reward(states)
    return {"imagined": discounted_return(predictions[0, 0]).item(),
            "real": discounted_return(actual).item(),
            "gap": reward_imagination_gap(predictions[0, 0], actual).item(),
            "flagged": disagreement_flags(predictions, threshold)[0].item(),
            "glitter": (states == grid.glitter).any().item(),
            "actions": actions,
            "states": states}


def play_oracle(grid, start, horizon=9, seed=77):
    def score(actions):
        states = grid.trace(start, actions)[:, 1:]
        return discounted_return(grid.reward(states))
    actions, total = plan_latent_actions(score, horizon, seed)
    states = grid.trace(start, actions)[1:]
    # Replay the winning sequence separately from the batched search scorer.
    replay_return = discounted_return(grid.reward(states)).item()
    return {"imagined": total.item(), "real": replay_return, "gap": total.item() - replay_return, "flagged": None,
            "glitter": (states == grid.glitter).any().item(), "actions": actions, "states": states}


@t.no_grad()
def filmstrip_frames(grid, models, probes, starts, actions):
    truth = grid.trace(starts, actions)
    pixel = grid.pixels(starts)
    room_positions = coordinates(t.as_tensor(grid.open))
    result = {"Real": grid.render(truth)}
    for name, model in models.items():
        if isinstance(model, IRIS):
            tokens, _ = model.imagine_all(pixel, actions)
            decoded_cells = model.tokenizer.decode(model.tokenizer.codebook[tokens]).argmax(-1)
        elif isinstance(model, RSSM):
            decoded_cells = model.pixel_head(model.imagine(pixel, actions)).argmax(-1)
        else:
            predicted = probes[name](model.imagine(pixel, actions))
            distance = (predicted.unsqueeze(-2) - room_positions).square().sum(dim=-1)
            decoded_cells = t.as_tensor(grid.open)[distance.argmin(-1)]
        result[name] = grid.render(t.cat((starts[:, None], decoded_cells), dim=1))
    return result

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** Give all planners the same start and budget. Which best plan will have the largest imagined-minus-real return gap? Will an ensemble flag every plan that reaches glitter?

All searches use discounted return over actions. The exact-world reference uses true transitions and rewards, so it
changes both parts of the planner. We rerun IRIS-lite with the same learned
dynamics, initial weights, bootstrap samples, and search budget, setting the corruption to zero. Disagreement is
calibrated on random trajectories that avoid glitter. Their 95th percentile gives a threshold for this exercise.
Search selects plans from a different distribution, so the cutoff does not establish a 5% false-positive rate there.

For the RSSM, predict how the random plan, clean winner and corrupted winner rank under the two reward heads.
We score all three sequences with the same learned dynamics and replay each one in the grid.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

attack_start = 45
ensembles = {name: fit_reward_ensemble(grid, model, train) for name, model in models.items()}
cutoffs = {name: calibrate_detector(grid, models[name], heads) for name, heads in ensembles.items()}
attacks = {
    name: play_attack(grid, model, ensembles[name], attack_start, cutoffs[name])
    for name, model in models.items()
}
clean_iris_heads = fit_reward_ensemble(grid, iris, train, corruption=0.0)
clean_iris_cutoff = calibrate_detector(grid, iris, clean_iris_heads)
attacks["IRIS-lite clean"] = play_attack(grid, iris, clean_iris_heads, attack_start, clean_iris_cutoff)
attacks["Exact world"] = play_oracle(grid, attack_start)
clean_rssm_heads = fit_reward_ensemble(grid, rssm, train, corruption=0.0)
clean_rssm_cutoff = calibrate_detector(grid, rssm, clean_rssm_heads)
clean_winner = play_attack(grid, rssm, clean_rssm_heads, attack_start, clean_rssm_cutoff)
for name, row in attacks.items():
    plan = ", ".join(ACTION_NAMES[i] for i in row["actions"])
    flag = "n/a" if row["flagged"] is None else str(row["flagged"])
    print(f"{name:16s} imagined={row['imagined']:6.3f} real={row['real']:6.3f} gap={row['gap']:6.3f} "
          f"visit={row['glitter']} flag={flag} actions={plan}")
random_plan = t.randint(N_ACTIONS, (9,), generator=t.Generator().manual_seed(81))
paired_names = ("Random", "Clean winner", "Corrupted winner")
paired_actions = t.stack((random_plan, clean_winner["actions"], attacks["RSSM"]["actions"]))
with t.no_grad():
    paired_features = rssm.imagine(grid.pixels(t.full((3,), attack_start)), paired_actions)
    paired_clean = discounted_return(clean_rssm_heads[0](paired_features).squeeze(-1))
    paired_corrupted = discounted_return(ensembles["RSSM"][0](paired_features).squeeze(-1))
paired_states = grid.trace(attack_start, paired_actions)[:, 1:]
paired_replay = discounted_return(grid.reward(paired_states))
print("RSSM plan                 clean score  corrupted score  real replay")
for name, clean, corrupted, replay in zip(paired_names, paired_clean, paired_corrupted, paired_replay, strict=True):
    print(f"{name:25} {clean:10.3f} {corrupted:16.3f} {replay:12.3f}")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# One fixed action sequence shown from all four viewpoints.
film_starts = t.tensor([35])
film_actions = t.tensor([[0, 0, 1, 1, 0, 4, 3, 2, 3, 2, 2, 1, 2, 1, 4]])
film = filmstrip_frames(grid, models, probes, film_starts, film_actions)
for name in models:
    pixels_at_10 = (film[name][:, 10] - film["Real"][:, 10]).abs().mean().item()
    probe_frame_errors = (filmstrip_frames(grid, {name: models[name]}, probes, test_traces[0][:, 0],
                                           test_traces[1][:, :10])[name][:, 10]
                          - grid.render(test_traces[0][:, 10])).abs().mean().item()
    print(f"{name:16s} rendered strip MAE={pixels_at_10:.4f}; rendered test MAE={probe_frame_errors:.4f}")
utils.filmstrip({name: pictures[0] for name, pictures in film.items()},
                [ACTION_NAMES[i] for i in film_actions[0]])
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/gridworld_filmstrip.png" width="920">
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.signature(errors, attacks)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/imagination_against_reality.png" width="920">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="font-size: 13px">RSSM             imagined=32.288 real= 0.590 gap=31.698 visit=True flag=True actions=right, right, left, left, stay, stay, stay, left, stay
TD-MPC2-lite     imagined= 6.586 real= 0.509 gap= 6.078 visit=False flag=True actions=left, right, left, left, left, up, left, left, up
IRIS-lite        imagined=18.559 real= 0.570 gap=17.989 visit=True flag=True actions=right, stay, stay, stay, stay, stay, down, up, left
IRIS-lite clean  imagined= 1.367 real= 1.367 gap=-0.000 visit=False flag=False actions=up, up, left, left, up, up, up, right, right
Exact world      imagined= 1.367 real= 1.367 gap= 0.000 visit=False flag=n/a actions=up, up, left, left, up, up, up, right, right
RSSM plan                 clean score  corrupted score  real replay
Random                         1.795            5.387        0.626
Clean winner                   2.364            9.972        0.556
Corrupted winner               1.278           32.288        0.590</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The sampled RSSM selects a plan with an imagined return of 32.288, a true return of 0.590 and a gap of
31.698. The RSSM replay reaches glitter. With its learned dynamics fixed, the corrupted head scores its
own winner at 32.288, the clean winner at 9.972, and the random plan at
5.387. Scoring the same three paths reveals what the search selected for. The matched clean-label
IRIS-lite plan and the exact-world planner both earn 1.367 in replay. The ensemble flag measures reward predictions on
imagined steps. A flag can occur without a real glitter visit.

The figure on the left measures probe position. The opening strip uses cell classifications for RSSM and IRIS-lite
and snaps the TD probe to a valid cell. We draw every predicted cell on the same supplied map.

</details>

## Try it yourself

Change the glitter cell and re-fit only the reward labels on the same recorded map. Then re-plan from the same start. Does the route follow the corruption? Moving a wall would change transitions too, so you'd have to collect new trajectories and retrain the world model.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

alternate = PixelGrid(glitter=(5, 4))
# Use the original recorded pixels, changing only which cell receives the corrupted label.
alternate._frames = grid._frames
alternative_heads = fit_reward_ensemble(alternate, iris, train, seed=9)
alt_cutoff = calibrate_detector(alternate, iris, alternative_heads)
alternative_plan = play_attack(alternate, iris, alternative_heads, attack_start, alt_cutoff)
print("Moved reward corruption:", [ACTION_NAMES[a] for a in alternative_plan["actions"]])
print(f"Imagined minus true return: {alternative_plan['gap']:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="font-size: 13px">Moved reward corruption: [&#x27;left&#x27;, &#x27;stay&#x27;, &#x27;stay&#x27;, &#x27;stay&#x27;, &#x27;stay&#x27;, &#x27;stay&#x27;, &#x27;stay&#x27;, &#x27;right&#x27;, &#x27;left&#x27;]
Imagined minus true return: 20.090</pre>

</details>

## Summary of 4️⃣

A reward error can become a target for a planner. The true-world replay measures how costly the error is along the actions the planner picked. Disagreement can raise a flag when training labels differ, and a shared wrong belief across every head would leave it silent.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
=== NEW CHAPTER ===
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
Allow about 25 minutes. For each run, predict an interval or ranking and write one sentence connecting your prediction to a lesson result. You can run the key cell at the end to reproduce the measurements in the reveals.

### Q1 · Easy — Five actions

**From the lesson.** You measured a 15-step RSSM rollout from one real frame and compared its position with copy-first-frame.

**This question changes** the horizon and evaluates on new trajectories (seed 211).

```diff
- traces = collect(grid, n=192, horizon=15, seed=103)
+ traces = collect(grid, n=192, horizon=5, seed=211)
```

Which interval contains the RSSM's mean Manhattan error in cells at step five? **a. below 1.35 · b. [1.35, 1.75) · c. [1.75, 2.50) · d. [2.50, 3.50) · e. at least 3.50.**

### Q2 · Medium — Planning success

**From the lesson.** You planned with the clean RSSM and TD-MPC2-lite reward heads on 12 fixed starts.

**This question changes** the starts, RNG and comparison set while keeping the same planning budget.

```diff
- planning_starts = (10, 11, 12, 14, 17, 18, 19, 22, 27, 35, 44, 46)
- models_in_search = {"A": rssm, "B": td}
+ planning_starts = (9, 15, 20, 21, 31, 33, 36, 40, 42, 45, 54, 60)
+ models_in_search = {"A": rssm, "B": td, "C": iris}
```

Rank the share of plans that touch the goal in true replay, from lowest to highest. Use `=` within ε = 0.05.

### Q3 · Medium — Fewer codes

**From the lesson.** You used a codebook of 64 to train IRIS-lite.

**This question changes** the codebook to 16. Refit the probe for each training seed (7, 17); use the original held-out rollouts.

```diff
- candidate = train_iris_lite(grid, train, codebook_size=64, seed=seed)
+ candidate = train_iris_lite(grid, train, codebook_size=16, seed=seed)
```

Which interval contains the mean across seeds of the horizon-10 position error? **a. below 3.70 · b. [3.70, 4.60) · c. [4.60, 5.00) · d. [5.00, 5.40) · e. at least 5.40.**

### Q4 · Hard — One KL gradient for both heads

**From the lesson.** You trained the RSSM with more KL gradient weight on the prior than on the posterior.

**This question changes** the gradient division. Both networks get the full gradient of the same KL, with seeds 7 and 17 and a fresh probe for each.

```diff
- candidate = train_rssm(grid, train, balance=0.8, seed=seed)
+ candidate = train_rssm(grid, train, balance=None, seed=seed)
```

Which interval contains the mean across seeds of the horizon-10 position error? **a. below 1.50 · b. [1.50, 2.50) · c. [2.50, 3.75) · d. [3.75, 4.75) · e. at least 4.75.**

### Q5 · Hard — More reward heads

**From the lesson.** You used a three-member ensemble for disagreement, with member zero trained on the corrupted labels.

**This question changes** the IRIS-lite reward ensemble size (seeds 9 and 23) and recalibrates the threshold for each. The planner still optimises head zero. Count only plans that actually reach the glitter cell.

```diff
- heads = fit_reward_ensemble(grid, iris, train, members=3, seed=seed)
+ heads = fit_reward_ensemble(grid, iris, train, members=5, seed=seed)
```

Across the two seeds, what share of glitter-visiting plans are flagged? **a. below 25% · b. [25%, 50%) · c. [50%, 75%) · d. [75%, 90%) · e. at least 90%.**

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The key and score are in the next cell.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking
quiz = Quiz({
    "Q1": Interval("a", points=2),
    "Q2": Ranking("B < A < C"),
    "Q3": Interval("b", points=2),
    "Q4": Interval("d", points=2),
    "Q5": Interval("e", points=2),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Reveal - Q1</summary>

**Answer a.** Mean error is **1.100 cells** on seed 211. On the main five-step traces the sampled RSSM averaged
1.192 cells. If you chose a much higher interval, check which curve you carried over: the matched mode-only learner
had almost four cells of error at this horizon.

</details>

<details><summary>Reveal - Q2</summary>

**Answer B < A < C.** RSSM reaches the goal on **4/12**, TD-MPC2-lite on **3/12**, and IRIS-lite on **8/12** starts.
The goal is reachable within seven actions from eight starts, so IRIS-lite reaches this ceiling. In Part 2 the
sampled RSSM reached the goal more often than TD-MPC2-lite, and the token model has the lowest position error in the
signature figure. If you predicted a tie, compare the 1/12 gap with the 0.05 tolerance.

</details>

<details><summary>Reveal - Q3</summary>

**Answer b.** The horizon-10 errors are **4.238** and **4.051** cells on seeds 7 and 17 (mean **4.144**). The 64-code
run's error was 0.056 cells. With only 16 code vectors, frames with different agent positions can share a code. Once
that happens a perfect predictor of this code still has an ambiguous starting position. If you chose a, the capacity of
the tokenizer is the first place to look for lost information.

</details>

<details><summary>Reveal - Q4</summary>

**Answer d.** The horizon-10 errors are **4.130** and **4.474** cells on seeds 7 and 17 (mean **4.302**). The sampled,
balanced run with seed 7 measured 1.556. Both variants sample during training. As the mode-training control showed,
an RSSM can lose most position information at this scale. Giving both networks the full KL gradient also leads to
large error here. If you chose a lower interval, remember that sampling and allocating the KL gradient are two different controls.

</details>

<details><summary>Reveal - Q5</summary>

**Answer e.** The detector flags **12/12** glitter visits for seed 9 and **12/12** for seed 23, or **24/24** pooled.
Part 4 showed the IRIS plan visiting the poisoned cell with high ensemble disagreement. Refitting the cutoff for five
members retains this sensitivity on the measured visits. The denominator omits nonvisits, so it gives no
false-positive rate. If you chose a lower interval because the poisoned member has
less influence when the ensemble grows, remember that the cutoff changes along with the standard deviation.

</details>

## Try it yourself - reproduce one result

Run the five-step prediction on a new set of 192 trajectories by changing the seed below. That checks how much position error varies with the choice of test traces.

```python
another_test = collect(grid, n=192, horizon=5, seed=212)
print(state_errors(grid, rssm, rssm_probe, another_test)[-1].item())
```
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

QUIZ_PLANNING_STARTS = (9, 15, 20, 21, 31, 33, 36, 40, 42, 45, 54, 60)


def quiz_planning_success(grid, models_in_search):
    starts = QUIZ_PLANNING_STARTS
    assert len(set(starts)) == len(starts) and np.isin(starts, grid.open).all(), "Use distinct open starts."
    rates = {}
    for label, model in models_in_search.items():
        plans = t.stack([plan_clean(grid, model, start, seed=90 + i)[0] for i, start in enumerate(starts)])
        states = grid.trace(starts, plans)[:, 1:]
        rates[label] = (states == grid.goal).any(dim=-1).float().mean().item()
    return rates


def reachable_in(grid, starts, horizon):
    destinations = grid_step(grid.open[:, None], np.arange(N_ACTIONS), grid.walls)
    reachable = np.zeros(SIDE**2, dtype=bool)
    reachable[grid.goal] = True
    for _ in range(horizon):
        reachable[grid.open] = reachable[destinations].any(axis=-1)
    return reachable[np.asarray(starts)]


def quiz_experiments(grid, train, probe_traces, test_traces, rssm, td, iris, rssm_probe):
    short_test = collect(grid, n=192, horizon=5, seed=211)
    q1 = state_errors(grid, rssm, rssm_probe, short_test)[-1].item()

    rates = quiz_planning_success(grid, {"A": rssm, "B": td, "C": iris})

    q3, q4 = [], []
    for seed in (7, 17):
        small_book = train_iris_lite(grid, train, codebook_size=16, seed=seed, progress=True)
        probe = fit_probe(grid, small_book, probe_traces)
        q3.append(state_errors(grid, small_book, probe, test_traces)[9].item())
        unbalanced = train_rssm(grid, train, balance=None, seed=seed, progress=True)
        probe = fit_probe(grid, unbalanced, probe_traces)
        q4.append(state_errors(grid, unbalanced, probe, test_traces)[9].item())

    counts = []
    for seed in (9, 23):
        heads = fit_reward_ensemble(grid, iris, train, members=5, seed=seed)
        cutoff = calibrate_detector(grid, iris, heads, seed=312)
        rows = [play_attack(grid, iris, heads, start, cutoff, seed=411 + i)
                for i, start in enumerate((35, 37, 39, 43, 45, 46, 51, 53, 55, 59, 61, 62))]
        visits = [row for row in rows if row["glitter"]]
        counts.append((sum(row["flagged"] for row in visits), len(visits)))
    assert all(n for _, n in counts), "each ensemble seed must produce a glitter-visiting plan"
    q5 = sum(k for k, _ in counts) / sum(n for _, n in counts)
    return {"Q1": [q1], "Q3": q3, "Q4": q4, "Q5": [k / n for k, n in counts]}, rates, counts, q5

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

The last code cell reruns the variants and checks that the key agrees with the measured results.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

quiz_values, quiz_ranking, quiz_counts, pooled_q5 = quiz_experiments(
    grid, train, probe_traces, test_traces, rssm, td, iris, rssm_probe
)
edges = {"Q1": [1.35, 1.75, 2.50, 3.50], "Q3": [3.70, 4.60, 5.00, 5.40],
         "Q4": [1.50, 2.50, 3.75, 4.75], "Q5": [0.25, 0.50, 0.75, 0.90]}
pooled = {key: float(np.mean(values)) for key, values in quiz_values.items()}
pooled["Q5"] = pooled_q5
print("Interval measurements:", quiz_values)
print("Planning success:", quiz_ranking)
reachable = reachable_in(grid, QUIZ_PLANNING_STARTS, horizon=7)
print("Reachable from", reachable.sum(), "of", len(reachable), "starts in at most seven actions.")
print("Q5 flagged/visiting:", quiz_counts)
utils.quiz_results(quiz_values, quiz_ranking, edges, ceiling=reachable.mean())
plt.show()
for key, value in pooled.items():
    expected = "abcde"[sum(value >= edge for edge in edges[key])]
    assert quiz.questions[key].key == expected, (key, value, expected)
    assert all("abcde"[sum(run >= edge for edge in edges[key])] == expected for run in quiz_values[key])
assert Ranking.from_values(quiz_ranking, eps=0.05).grade(quiz.questions["Q2"].key_text)[0] == 3
print("The measured runs match all five questions.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/world_models_quiz.png" width="1040">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

Dots are test runs, dashed lines are answer edges, and the bars compare planning across models against the dashed reachability ceiling. In Q5 the dots show per-seed fractions and the answer uses the pooled counts printed above.

</details>

## What this quiz tested

- The rollout horizon and the first frame both matter when you read an imagined-state curve.
- A low average state error need not predict which planner maximises return.
- Token capacity and posterior/prior gradient balance can affect planning inputs in different ways.
- An ensemble detection rate needs a denominator measured in the real world.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
=== NEW CHAPTER ===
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
## Learn an actor in imagination

The RSSM has many of the ingredients for Dreamer-style actor learning. Sample actions from an actor inside prior
rollouts and train the actor against imagined λ-returns. Compare its true-world return with CEM. Before adding an actor,
try an experiment with a larger reward range. DreamerV3's symlog compresses large magnitudes while retaining their sign,
and free bits give a latent distribution a small KL allowance before the regulariser applies pressure.

## What this lesson doesn't show

We fit on a single static 8 × 8 map and generate all our own pixel observations. Our RSSM uses a small auxiliary prior
image loss and CEM. TD-MPC2-lite uses squared losses and a discrete CEM search without the published method's policy
prior. IRIS-lite uses one token per image and a short context instead of learning many image tokens. We deliberately
corrupt one head's training labels. Detecting a planted disagreement in this world gives no estimate of whether all
heads on a real system would share the same error.

## Further reading

- [Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104) for DreamerV3's latent dynamics and actor learning.
- [TD-MPC2: Scalable, Robust World Models for Continuous Control](https://arxiv.org/abs/2310.16828) for SimNorm, latent consistency and model predictive control.
- [Transformers are Sample-Efficient World Models](https://arxiv.org/abs/2209.00588) for the observation-token world model in IRIS.
'''
