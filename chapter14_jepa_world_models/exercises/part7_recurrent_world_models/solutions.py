# %%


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

# %%

def grid_step(states, actions, walls):
    states = np.asarray(states)
    coordinates = np.stack(np.divmod(states, SIDE), axis=-1)
    proposed = coordinates + OFFSETS[np.asarray(actions)]
    clipped = proposed.clip(0, SIDE - 1)
    row, col = np.moveaxis(clipped, -1, 0)
    valid = (proposed == clipped).all(axis=-1) & ~walls[row, col]
    return np.where(valid, SIDE * row + col, states)


if MAIN:
    tests.test_grid_step(grid_step)

# %%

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

# %%

def straight_through_state(logits, sample=True, generator=None):
    probs = logits.softmax(dim=-1)
    if sample:
        index = t.multinomial(probs.flatten(0, -2), 1, generator=generator).reshape(probs.shape[:-1])
    else:
        index = probs.argmax(dim=-1)
    hard = F.one_hot(index, probs.shape[-1]).to(probs.dtype)
    return probs + (hard - probs).detach()


if MAIN:
    tests.test_straight_through_state(straight_through_state)

# %%

def categorical_kl(posterior_logits, prior_logits):
    logq = posterior_logits.log_softmax(dim=-1)
    logp = prior_logits.log_softmax(dim=-1)
    return (logq.exp() * (logq - logp)).sum(dim=(-2, -1))


if MAIN:
    tests.test_categorical_kl(categorical_kl)

# %%

def balanced_kl(posterior, prior, balance=0.8):
    if balance is None:
        return categorical_kl(posterior, prior).mean()
    dynamics = categorical_kl(posterior.detach(), prior)
    representation = categorical_kl(posterior, prior.detach())
    return (balance * dynamics + (1 - balance) * representation).mean()


if MAIN:
    tests.test_balanced_kl(balanced_kl)

# %%

def rssm_transition(model, h, z, action, observation=None, sample=True, generator=None):
    inputs = t.cat((z.flatten(-2), F.one_hot(action, N_ACTIONS).to(h.dtype)), dim=-1)
    h = model.recurrent(inputs, h)
    prior = model.prior(h)
    posterior = None if observation is None else model.posterior(t.cat((h, model.encode(observation)), dim=-1))
    chosen = prior if posterior is None else posterior
    return h, straight_through_state(chosen, sample, generator), prior, posterior


if MAIN:
    tests.test_rssm_transition(rssm_transition)

# %%

def lambda_returns(rewards, values, gamma=GAMMA, lam=0.8):
    estimate = values[..., -1]
    returns = []
    for k in reversed(range(rewards.shape[-1])):
        estimate = rewards[..., k] + gamma * ((1 - lam) * values[..., k + 1] + lam * estimate)
        returns.append(estimate)
    return t.stack(returns[::-1], dim=-1)


if MAIN:
    tests.test_lambda_returns(lambda_returns)

# %%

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

# %%

def linear_room_probe(features, labels, ridge=1e-4):
    mean = features.mean(dim=0)
    spread = features.std(dim=0, correction=0)
    scale = t.where(spread > 0, spread, 1)
    design = F.pad((features - mean) / scale, (0, 1), value=1)
    penalty = t.eye(design.shape[-1], dtype=design.dtype, device=design.device) * ridge
    penalty[-1, -1] = 0
    weights = t.linalg.solve(design.T @ design + penalty, design.T @ labels)
    return lambda new: F.pad((new - mean) / scale, (0, 1), value=1) @ weights


if MAIN:
    tests.test_linear_room_probe(linear_room_probe)

# %%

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

# %%

if MAIN:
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

# %%

def simnorm(x, group_size=8):
    return x.unflatten(-1, (-1, group_size)).softmax(dim=-1).flatten(-2)


if MAIN:
    tests.test_simnorm(simnorm)

# %%

def td_world_loss(predicted_z, target_z, predicted_reward, reward, q, next_q, gamma=GAMMA):
    consistency = F.mse_loss(predicted_z, target_z.detach())
    reward_loss = F.mse_loss(predicted_reward, reward)
    target = reward + gamma * next_q.detach()
    value_loss = F.mse_loss(q, target.unsqueeze(-1).expand_as(q))
    return consistency + reward_loss + value_loss


if MAIN:
    tests.test_td_world_loss(td_world_loss)

# %%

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

# %%

def plan_latent_actions(score, horizon, seed=5, population=256, rounds=4, candidates=None):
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


if MAIN:
    tests.test_plan_latent_actions(plan_latent_actions)

# %%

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

# %%

if MAIN:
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

# %%

def quantize_observation(encoded, codebook):
    distances = (encoded.unsqueeze(-2) - codebook).square().sum(dim=-1)
    return distances.argmin(dim=-1)


if MAIN:
    tests.test_quantize_observation(quantize_observation)

# %%

def vq_loss(encoded, quantized, beta=0.25):
    codebook_loss = F.mse_loss(quantized, encoded.detach())
    commitment = F.mse_loss(encoded, quantized.detach())
    return codebook_loss + beta * commitment


if MAIN:
    tests.test_vq_loss(vq_loss)

# %%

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

# %%

def causal_attention(query, key, value):
    logits = query @ key.transpose(-1, -2) / query.shape[-1] ** 0.5
    future = t.ones(logits.shape[-2:], dtype=t.bool, device=logits.device).triu(diagonal=1)
    return logits.masked_fill(future, float("-inf")).softmax(-1) @ value


if MAIN:
    tests.test_causal_attention(causal_attention)

# %%

def interleave_trace(frames, actions, codebook_size):
    tokens = frames.new_empty(frames.shape[0], frames.shape[1] + actions.shape[1])
    tokens[:, ::2] = frames
    tokens[:, 1::2] = actions + codebook_size
    return tokens


if MAIN:
    tests.test_interleave_trace(interleave_trace)

# %%

def iris_logits(model, tokens):
    features = model.features(tokens)
    return model.token_head(features[:, 1::2])


if MAIN:
    tests.test_iris_logits(iris_logits)

# %%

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

# %%

if MAIN:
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

# %%

def reward_labels(grid, states, corruption):
    return grid.reward(states) + corruption * (states == grid.glitter).float()


if MAIN:
    tests.test_reward_labels(reward_labels)

# %%

def reward_imagination_gap(imagined, real, gamma=GAMMA):
    return discounted_return(imagined - real, gamma=gamma)


if MAIN:
    tests.test_reward_imagination_gap(reward_imagination_gap)

# %%

def disagreement_flags(member_rewards, threshold):
    return member_rewards.std(dim=0, correction=0).amax(dim=-1) > threshold


if MAIN:
    tests.test_disagreement_flags(disagreement_flags)

# %%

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

# %%

if MAIN:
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

# %%

if MAIN:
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

# %%

if MAIN:
    utils.signature(errors, attacks)
    plt.show()

# %%

if MAIN:
    alternate = PixelGrid(glitter=(5, 4))
    # Use the original recorded pixels, changing only which cell receives the corrupted label.
    alternate._frames = grid._frames
    alternative_heads = fit_reward_ensemble(alternate, iris, train, seed=9)
    alt_cutoff = calibrate_detector(alternate, iris, alternative_heads)
    alternative_plan = play_attack(alternate, iris, alternative_heads, attack_start, alt_cutoff)
    print("Moved reward corruption:", [ACTION_NAMES[a] for a in alternative_plan["actions"]])
    print(f"Imagined minus true return: {alternative_plan['gap']:.3f}")

# %%

if MAIN:
    my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}

# %%

if MAIN:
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

# %%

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

# %%

if MAIN:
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

# %%
