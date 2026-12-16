# %%


MAIN = __name__ == "__main__"

# %%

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

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter14_jepa_world_models.exercises.part2_vjepa import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")

# %%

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


if MAIN:
    tests.test_simulate_bounces(simulate_bounces)

# %%

def hidden_by_bar(pos: Tensor, radius: float = utils.RADIUS, bar: tuple[float, float] = utils.BAR) -> Tensor:
    """True where the whole disc of a ball at `pos` (x, y) lies behind the bar."""
    x = pos[..., 0]
    return (x - radius >= bar[0]) & (x + radius <= bar[1])


if MAIN:
    tests.test_hidden_by_bar(hidden_by_bar)

# %%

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

# %%

if MAIN:
    demo = make_bouncing_balls(3, seed=7)
    fig = utils.plot_clip_strip(demo.videos, [f"clip {i}\nred hidden {int(demo.hidden[i, :, 0].sum())}/16" for i in range(3)], title="Bouncing balls behind an occluder bar (16 frames each)")
    plt.show()

# %%

def audit_clip_splits(train_pos: Tensor, test_pos: Tensor) -> Tensor:
    """True for each test clip whose first or last frame matches the first or last frame of a training clip (to 0.01)."""
    cell = lambda frame: (frame * 100).round().long().flatten(1).tolist()
    known = {tuple(row) for row in cell(train_pos[:, 0]) + cell(train_pos[:, -1])}
    return t.tensor([tuple(first) in known or tuple(last) in known for first, last in zip(cell(test_pos[:, 0]), cell(test_pos[:, -1]))], dtype=t.bool)


if MAIN:
    tests.test_audit_clip_splits(audit_clip_splits)

# %%

def make_disjoint_worlds(n_train: int, n_test: int, seed: int, **kwargs) -> tuple[BallWorld, BallWorld]:
    """A train world and a test world, with every leaking test clip dropped."""
    train = make_bouncing_balls(n_train, seed, **kwargs)
    test = make_bouncing_balls(n_test + 30, seed + 1000, **kwargs)
    keep = (~audit_clip_splits(train.pos, test.pos)).nonzero()[:, 0][:n_test]
    return train, test.subset(keep)

# %%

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

# %%

if MAIN:
    mnist_demo = make_moving_mnist(2, seed=3)
    fig = utils.plot_clip_strip(mnist_demo.videos, ["digit 0", "digit 1"], title="Moving MNIST: one digit, same elastic walls")
    plt.show()

# %%

class TubeletEmbedding(nn.Module):
    def __init__(self, d_model: int, tubelet: tuple[int, int, int] = (2, 4, 4)):
        super().__init__()
        self.proj = nn.Conv3d(3, d_model, tubelet, stride=tubelet)

    def forward(self, videos: Tensor) -> Tensor:
        """[n, frames, 3, H, W] -> [n, tokens, d_model]."""
        x = self.proj(videos.permute(0, 2, 1, 3, 4))  # Conv3d wants channels before time: [n, d, T', H', W']
        return x.flatten(2).transpose(1, 2)


if MAIN:
    tests.test_tubelet_embedding(TubeletEmbedding)

# %%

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


if MAIN:
    tests.test_sample_tube_mask(sample_tube_mask)

# %%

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


if MAIN:
    tests.test_video_encoder(VideoEncoder)

# %%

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


if MAIN:
    tests.test_video_predictor(VideoPredictor)

# %%

@t.no_grad()
def ema_update(target: nn.Module, online: nn.Module, momentum: float) -> None:
    """target <- momentum * target + (1 - momentum) * online, parameter by parameter."""
    for p_target, p_online in zip(target.parameters(), online.parameters()):
        p_target.mul_(momentum).add_(p_online.detach(), alpha=1 - momentum)


def vjepa_l1_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Mean absolute error between the prediction and the (detached) target."""
    return (pred - target.detach()).abs().mean()


if MAIN:
    tests.test_ema_and_l1(ema_update, vjepa_l1_loss)

# %%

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


if MAIN:
    tests.test_small_vjepa(SmallVJEPA)

# %%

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

# %%

if MAIN:
    STEPS = 3000
    train_world = make_bouncing_balls(2400, seed=0)
    probe_world, retrieval_world = make_disjoint_worlds(1200, 300, seed=1)
    
    
    def clip_feature_std(model, videos: Tensor) -> float:
        """Standard deviation across clips of every token feature, averaged: near zero means every clip gets the same features."""
        model.eval()
        with t.no_grad():
            tokens = t.cat([model.features(videos[i : i + 200].to(device)).float().cpu() for i in range(0, len(videos), 200)])
        return tokens.std(0).mean().item()

# %%

if MAIN:
    vjepa_models, vjepa_losses = {}, {}
    for name, seed, target_norm in [("V-JEPA, batch target, seed 0", 0, "batch"), ("V-JEPA, batch target, seed 1", 1, "batch"), ("V-JEPA, layer-norm target, seed 0", 0, "layer")]:
        t.manual_seed(seed)
        start = time.perf_counter()
        model = SmallVJEPA(GRID, target_norm=target_norm)
        vjepa_losses[name] = train_video_model(model, train_world.videos, STEPS, seed=seed)
        vjepa_models[name] = model.eval()
        print(f"{name}: final loss {np.mean(vjepa_losses[name][-100:]):.4f}, feature std across clips {clip_feature_std(model, probe_world.videos):.4f}, {time.perf_counter() - start:.0f} s")

# %%

if MAIN:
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

# %%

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


if MAIN:
    tests.test_pixel_mae(PixelMAE)

# %%

if MAIN:
    mae_models, mae_losses = {}, {}
    for seed in [0, 1]:
        t.manual_seed(seed)
        start = time.perf_counter()
        model = PixelMAE(GRID)
        mae_losses[seed] = train_video_model(model, train_world.videos, STEPS, seed=seed)
        mae_models[seed] = model.eval()
        print(f"pixel-MAE, seed {seed}: final loss {np.mean(mae_losses[seed][-100:]):.4f}, feature std across clips {clip_feature_std(model, probe_world.videos):.4f}, {time.perf_counter() - start:.0f} s")

# %%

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


if MAIN:
    tests.test_state_probes(state_probes)

# %%

if MAIN:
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

# %%

def persistence_videos(videos: Tensor, context_frames: int = 12) -> tuple[Tensor, Tensor]:
    """(copy-last-frame, blank-future) versions of `videos` [n, frames, 3, H, W]."""
    last = videos[:, context_frames - 1 : context_frames].expand(-1, videos.shape[1] - context_frames, -1, -1, -1)
    copy = t.cat([videos[:, :context_frames], last], dim=1)
    blank = t.cat([videos[:, :context_frames], t.full_like(last, utils.BACKGROUND)], dim=1)
    return copy, blank


if MAIN:
    tests.test_persistence_videos(persistence_videos)

# %%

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


if MAIN:
    tests.test_future_retrieval(future_retrieval)

# %%

if MAIN:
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

# %%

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


if MAIN:
    tests.test_extract_video_features(extract_video_features)

# %%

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

# %%

if MAIN:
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

# %%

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


if MAIN:
    tests.test_bbox_and_cosine(bbox_to_tokens, paired_cosine)

# %%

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


if MAIN:
    tests.test_permanence_test(permanence_test)

# %%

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

# %%

if MAIN:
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

# %%

if MAIN:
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

# %%

if MAIN:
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

# %%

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

# %%

quiz = Quiz({
    "Q1": Interval("b", points=2),
    "Q2": Interval("e", points=3),
    "Q3": Ranking("C < A < B"),
    "Q4": Interval("c", points=3),
    "Q5": Interval("a", points=3),
})
quiz.score(my_answers)

# %%

if MAIN:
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

# %%
