"""Plumbing for [14.2] V-JEPA and Video World Models: the renderers, positional encodings, model loading, linear algebra and plots.

None of the methods the lesson teaches live here. Every function the learner is asked to write is in the notebook.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from torch import Tensor, nn

# The world: balls of radius 0.08 in the unit square, an occluder bar across the middle, three ball colours.
RADIUS = 0.08
BAR = (0.25, 0.75)
BALL_COLORS = [(1.0, 0.15, 0.15), (0.2, 0.4, 1.0), (0.2, 0.9, 0.3)]
BACKGROUND, BAR_GRAY = 0.08, 0.45

VJEPA2_ID, VJEPA2_REVISION = "facebook/vjepa2-vitl-fpc64-256", "b3c1679b7c34d3255ef3547f27c7b226aefab26f"
VIDEOMAE_ID, VIDEOMAE_REVISION = "MCG-NJU/videomae-base", "dc740ceda42fce44faed2ea03c6d447db72f6af9"
MNIST_ID, MNIST_REVISION = "ylecun/mnist", "77f3279092a1c1579b2250db8eafed0ad422088c"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def render_balls(pos: Tensor, size: int = 32, occluder: bool = True, ball_on_top: bool = False) -> Tensor:
    """Draw balls as discs. `pos` is [n, frames, balls, 2] with (x, y) in [0, 1]; returns [n, frames, 3, size, size] in [0, 1].

    The occluder bar is drawn over the balls, so a ball behind it is hidden; `ball_on_top=True` draws the balls over the bar.
    A ball placed outside the unit square (say at x = 10) is simply not drawn.
    """
    n, frames, balls, _ = pos.shape
    ys, xs = t.meshgrid((t.arange(size, device=pos.device) + 0.5) / size, (t.arange(size, device=pos.device) + 0.5) / size, indexing="ij")
    bar = ((xs >= BAR[0]) & (xs <= BAR[1])).float()[None, None, None] if occluder else t.zeros_like(xs)[None, None, None]
    paint_bar = lambda video: video * (1 - bar) + BAR_GRAY * bar
    video = t.full((n, frames, 3, size, size), BACKGROUND, device=pos.device)
    if ball_on_top:
        video = paint_bar(video)
    for b in range(balls):
        disc = (((xs - pos[:, :, b, 0, None, None]) ** 2 + (ys - pos[:, :, b, 1, None, None]) ** 2) <= RADIUS**2).float()[:, :, None]
        color = t.tensor(BALL_COLORS[b], device=pos.device).view(1, 1, 3, 1, 1)
        video = video * (1 - disc) + color * disc
    return video if ball_on_top else paint_bar(video)


def simulate_bounces(pos0: Tensor, vel0: Tensor, frames: int, radius: float = RADIUS) -> Tensor:
    """Move balls at constant speed for `frames` frames, bouncing off the four walls: `pos0`, `vel0` [n, balls, 2] -> positions [n, frames, balls, 2]."""
    pos, vel, positions = pos0, vel0, []
    for _ in range(frames):
        positions.append(pos)
        pos = pos + vel
        too_low, too_high = pos < radius, pos > 1 - radius
        pos = t.where(too_low, 2 * radius - pos, t.where(too_high, 2 * (1 - radius) - pos, pos))
        vel = t.where(too_low | too_high, -vel, vel)
    return t.stack(positions, 1)


# The scenes of Parts 1 to 3: one ball rolling along a horizontal line, with or without a wide bar in front of it.
FRAMES = 16
WIDE_BAR = (0.33, 0.95)
SCENE_COLORS = [(1.0, 0.15, 0.15), (0.2, 0.4, 1.0), (0.2, 0.9, 0.3), (0.95, 0.85, 0.2)]


@dataclass
class Scene:
    """Everything about a clip except where the ball is: its height, its colour, two gray levels, and whether the picture is mirrored."""

    y: float
    color: tuple[float, float, float]
    background: float
    bar_gray: float
    mirrored: bool


def random_scenes(n: int, seed: int = 0) -> list[Scene]:
    """`n` random scenes. Colours take turns, and every other group of four is mirrored (its ball rolls from right to left)."""
    rng = np.random.default_rng(seed)
    return [
        Scene(float(rng.uniform(0.15, 0.85)), SCENE_COLORS[i % 4], float(rng.uniform(0.03, 0.2)), float(rng.uniform(0.35, 0.6)), (i // 4) % 2 == 1)
        for i in range(n)
    ]


def draw_clip(x: Tensor, scene: Scene, size: int, bar: tuple[float, float] | None = None, show_through: float = 0.0) -> Tensor:
    """One clip [frames, 3, size, size] of a ball whose centre is at `x[frame]` (a ball far outside [0, 1] is simply not in the picture).

    `bar` = (left edge, right edge) draws a full-height gray bar. `show_through` says how much of the ball you see where it meets the bar:
    0 means it rolls behind the bar, 1 means it rolls in front of it, and 0.1 leaves a faint ghost of the ball on the bar.
    The clip is drawn on the device of `x`.
    """
    centres = (t.arange(size, device=x.device) + 0.5) / size
    ys, xs = t.meshgrid(centres, centres, indexing="ij")
    in_bar = (xs >= bar[0]) & (xs <= bar[1]) if bar is not None else t.zeros_like(xs, dtype=t.bool)
    in_ball = (xs - x.float()[:, None, None]) ** 2 + (ys - scene.y) ** 2 <= RADIUS**2
    opacity = (in_ball * t.where(in_bar, show_through, 1.0))[:, None]
    empty = t.where(in_bar, scene.bar_gray, scene.background)[None, None]
    clip = empty + opacity * (t.tensor(scene.color, device=x.device)[None, :, None, None] - empty)
    return clip.flip(-1) if scene.mirrored else clip


def token_columns(x: Tensor, columns: int = 16) -> Tensor:
    """Over which column of tokens the ball is in every time slice of two frames, as a fraction (column 3 is centred on 3.0): [frames / 2]."""
    return columns * x.reshape(-1, 2).mean(1) - 0.5


def ball_rows(tokens: Tensor, scenes: list[Scene]) -> Tensor:
    """The two rows of tokens the ball rolls along, mirrored back where needed so that every ball moves left to right.

    `tokens` is [scenes, time, height, width, d]; returns [scenes, time, 2, width, d].
    """
    height = tokens.shape[2]
    out = []
    for z, scene in zip(tokens, scenes):
        top = min(max(round(scene.y * height) - 1, 0), height - 2)
        rows = z[:, top : top + 2]
        out.append(rows.flip(2) if scene.mirrored else rows)
    return t.stack(out)


def sincos_3d(grid: tuple[int, int, int], d_model: int) -> Tensor:
    """Fixed sine-cosine position codes for a (time, height, width) token grid: [time*height*width, d_model]."""
    frames, height, width = grid
    per_axis = d_model // 3 // 2 * 2

    def axis(n: int) -> Tensor:
        angles = t.arange(n)[:, None] * t.exp(-math.log(10000.0) * t.arange(0, per_axis, 2) / per_axis)[None]
        return t.cat([angles.sin(), angles.cos()], -1)

    ft, fh, fw = axis(frames), axis(height), axis(width)
    codes = t.cat([ft[:, None, None].expand(frames, height, width, -1), fh[None, :, None].expand(frames, height, width, -1), fw[None, None].expand(frames, height, width, -1)], -1)
    return F.pad(codes, (0, d_model - codes.shape[-1])).reshape(frames * height * width, d_model)


class Block(nn.Module):
    """A pre-norm transformer block: attention then an MLP, both with residual connections."""

    def __init__(self, d_model: int, heads: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


def expand_tube_mask(mask_hw: Tensor, frames: int) -> Tensor:
    """Repeat a [height, width] spatial mask through time and flatten it to [frames*height*width]."""
    return mask_hw[None].expand(frames, -1, -1).reshape(-1)


def future_mask(grid: tuple[int, int, int], future_slices: int = 2) -> Tensor:
    """Mask every token of the last `future_slices` time slices: a mask the model never trained on."""
    mask = t.zeros(*grid, dtype=t.bool)
    mask[grid[0] - future_slices :] = True
    return mask.reshape(-1)


def patchify_video(videos: Tensor, tubelet: tuple[int, int, int] = (2, 4, 4)) -> Tensor:
    """Cut [n, frames, 3, H, W] videos into tubelets and flatten each: [n, tokens, a*b*c*3], in the same order as the tokens."""
    n, frames, channels, height, width = videos.shape
    a, b, c = tubelet
    x = videos.reshape(n, frames // a, a, channels, height // b, b, width // c, c).permute(0, 1, 4, 6, 2, 5, 7, 3)
    return x.reshape(n, (frames // a) * (height // b) * (width // c), a * b * c * channels)


def pool_cells(tokens: Tensor, cells: tuple[int, int, int] = (2, 4, 4)) -> Tensor:
    """Average a token grid [n, T', H', W', d] into `cells` (time, height, width) blocks and flatten: [n, cells*d]."""
    return F.adaptive_avg_pool3d(tokens.permute(0, 4, 1, 2, 3).float(), cells).flatten(1)


def pool_pixels(videos: Tensor, cells: tuple[int, int, int] = (2, 4, 4)) -> Tensor:
    """The same pooling applied to raw pixels [n, frames, 3, H, W]: [n, cells*3]."""
    return F.adaptive_avg_pool3d(videos.permute(0, 2, 1, 3, 4).float(), cells).flatten(1)


def ridge_predict(train_x: Tensor, train_y: Tensor, test_x: Tensor, ridge: float) -> Tensor:
    """Ridge regression in its dual form (cheap when there are more features than clips); features are standardised on the training rows."""
    mean, std = train_x.mean(0), train_x.std(0) + 1e-6
    a, b = (train_x - mean) / std, (test_x - mean) / std
    y_mean = train_y.mean(0)
    alpha = t.linalg.solve(a @ a.T + ridge * a.shape[1] * t.eye(len(a), dtype=a.dtype), train_y - y_mean)
    return b @ (a.T @ alpha) + y_mean


def r2_score(pred: Tensor, target: Tensor) -> float:
    """1 - squared error / variance around the mean, summed over the output columns."""
    return float(1 - ((pred - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum())


def load_vjepa2(device: str | t.device):
    """The released V-JEPA 2 ViT-L (256 px, 64-frame clips), fp16, at a pinned revision."""
    from transformers import VJEPA2Model

    return VJEPA2Model.from_pretrained(VJEPA2_ID, revision=VJEPA2_REVISION, torch_dtype=t.float16).to(device).eval()


def load_videomae(device: str | t.device):
    """The released VideoMAE-base (self-supervised on Kinetics-400, 224 px, 16-frame clips), fp16, at a pinned revision."""
    from transformers import VideoMAEModel

    return VideoMAEModel.from_pretrained(VIDEOMAE_ID, revision=VIDEOMAE_REVISION, torch_dtype=t.float16).to(device).eval()


def vjepa2_encoder(model) -> Callable[[Tensor], Tensor]:
    """A function from [B, frames, 3, 256, 256] normalised clips to [B, tokens, 1024] tokens."""
    return lambda clips: model(pixel_values_videos=clips).last_hidden_state


def videomae_encoder(model) -> Callable[[Tensor], Tensor]:
    """A function from [B, frames, 3, 224, 224] normalised clips to [B, tokens, 768] tokens."""
    return lambda clips: model(pixel_values=clips).last_hidden_state


def load_mnist_digits(n: int, seed: int = 0) -> Tensor:
    """`n` MNIST training digits as a [n, 28, 28] float tensor in [0, 1] (downloaded once from the Hub, parquet file, pinned)."""
    import io

    import pandas as pd
    from huggingface_hub import hf_hub_download
    from PIL import Image

    path = hf_hub_download(MNIST_ID, "mnist/train-00000-of-00001.parquet", repo_type="dataset", revision=MNIST_REVISION)
    frame = pd.read_parquet(path)
    rows = np.random.default_rng(seed).choice(len(frame), n, replace=False)
    return t.stack([t.from_numpy(np.array(Image.open(io.BytesIO(frame.iloc[i]["image"]["bytes"])), dtype=np.float32) / 255.0) for i in rows])


def render_digits(digits: Tensor, pos: Tensor, size: int = 64) -> Tensor:
    """Paste one 28 x 28 digit per clip at its centre `pos` [n, frames, 2] (unit coordinates) on a `size` x `size` canvas: [n, frames, 3, size, size]."""
    n, frames, _ = pos.shape
    video = t.zeros(n, frames, size, size)
    half = 14
    centres = (pos * size).round().long().clamp(half, size - half)
    for i in range(n):
        for f in range(frames):
            x, y = centres[i, f]
            video[i, f, y - half : y + half, x - half : x + half] = digits[i]
    return video[:, :, None].expand(-1, -1, 3, -1, -1).contiguous()


def resize_clips(clips: Tensor, size: int) -> Tensor:
    """Bilinearly resize [n, frames, 3, H, W] clips to `size` x `size`."""
    n, frames = clips.shape[:2]
    return F.interpolate(clips.flatten(0, 1), size=(size, size), mode="bilinear", align_corners=False).reshape(n, frames, 3, size, size)


def plot_clip_strip(videos: Tensor, labels: list[str], frames: tuple[int, ...] = (0, 3, 6, 9, 12, 15), title: str = ""):
    """One row of frames per clip."""
    fig, axes = plt.subplots(len(videos), len(frames), figsize=(1.5 * len(frames), 1.5 * len(videos)), squeeze=False)
    for i, video in enumerate(videos):
        for j, f in enumerate(frames):
            axes[i, j].imshow(video[f].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(f"frame {f}", fontsize=8)
        axes[i, 0].set_ylabel(labels[i], fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_speed_scan(scans: dict[float, Tensor], candidates: Tensor, implied: dict[float, tuple[float, float, float]]):
    """Left: the score of every candidate speed, one curve per true speed. Right: the best candidate (mean, low, high) against the true speed."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    colors = plt.get_cmap("coolwarm")(np.linspace(0, 1, len(scans)))
    for (speed, scan), color in zip(scans.items(), colors):
        left.plot(candidates, scan, color=color, lw=2, label=f"{speed:+.3f}")
        left.axvline(speed, color=color, lw=1, ls=":")
        mean, low, high = implied[speed]
        right.errorbar(speed, mean, yerr=[[max(0.0, mean - low)], [max(0.0, high - mean)]], fmt="o", color=color, capsize=4, ms=7, mec="black", mew=0.5)
    left.set(xlabel="candidate speed (picture widths per frame)", ylabel="mean ball score along the path", title="Which path collects the most signal?")
    left.legend(title="true speed", fontsize=8, title_fontsize=8)
    ends = [min(scans) - 0.01, max(scans) + 0.01]
    right.plot(ends, ends, color="gray", ls="--", lw=1, label="a perfect predictor")
    right.axhline(0, color="gray", ls=":", lw=1, label="the ball stays where it was")
    right.set(xlabel="true speed", ylabel="speed of the predicted ball", title="The speed the predictor gives the ball")
    right.legend(fontsize=8)
    return fig
