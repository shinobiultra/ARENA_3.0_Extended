"""Plumbing for [14.2] V-JEPA and Video World Models: the renderers, positional encodings, model loading, linear algebra and plots.

None of the methods the lesson teaches live here. Every function the learner is asked to write is in the notebook.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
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


def random_scenes(n: int, seed: int | np.random.SeedSequence = 0) -> list[Scene]:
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


def draw_hopping_neighbour(x: Tensor, scene: Scene, size: int, bar: None = None, show_through: float = 0.0) -> Tensor:
    """Like `draw_clip` without a bar, and at another height a gray ball hops to and fro in every frame, by 0.09 picture widths."""
    neighbour = replace(scene, y=scene.y + (0.4 if scene.y < 0.5 else -0.4), color=(0.7, 0.7, 0.7))
    hops = 0.5 + 0.045 * (-1.0) ** t.arange(len(x), device=x.device)
    return draw_clip(x, scene, size) + draw_clip(hops, neighbour, size) - scene.background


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


def draw_digits(digits: Tensor, width: float = 0.3) -> Callable[..., Tensor]:
    """A stand-in for `draw_clip` that rolls a white handwritten digit along the path instead of a ball, the next one of `digits` [n, 28, 28] at every call.

    The digit is `width` of the picture wide. It doesn't turn, and there's no bar.
    """
    turn = itertools.cycle(digits)

    def draw(x: Tensor, scene: Scene, size: int, bar: None = None, show_through: float = 0.0) -> Tensor:
        centres = (t.arange(size, device=x.device) + 0.5) / size
        ys, xs = t.meshgrid(centres, centres, indexing="ij")
        across = (xs - x.float()[:, None, None]) / (width / 2)
        down = ((ys - scene.y) / (width / 2)).expand_as(across)
        digit = next(turn).to(x.device).expand(len(x), 1, -1, -1)
        opacity = F.grid_sample(digit, t.stack([across, down], dim=-1).to(digit.dtype), align_corners=False)
        clip = (scene.background + opacity * (1 - scene.background)).expand(-1, 3, -1, -1)
        return clip.flip(-1) if scene.mirrored else clip

    return draw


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


def draw_trace(ax: plt.Axes, scores: Tensor, paths: dict[str, Tensor], first_slice: int = 0):
    """Draw a ball map [slices, columns] on `ax`, time running down, and on top the paths (columns [slices]) a ball could have taken. Returns the image."""
    slices, columns = scores.shape
    rows = np.arange(first_slice, first_slice + slices)
    image = ax.imshow(scores.numpy(), cmap="magma", vmin=-0.2, vmax=1, aspect="auto", extent=(-0.5, columns - 0.5, rows[-1] + 0.5, rows[0] - 0.5))
    colors = iter(["#4dd2ff", "#7dff8a"])
    for label, cols in paths.items():
        stays = label.startswith("stays")
        ax.plot(cols.numpy(), rows, ":" if stays else "-", color="white" if stays else next(colors), lw=2, marker="o", ms=3, label=label)
    ax.set(xlim=(-0.5, columns - 0.5), xticks=range(0, columns, 5), yticks=rows, xlabel="column", ylabel="time slice")
    return image


def plot_motion_grid(maps: dict[tuple[float, float], Tensor]) -> plt.Figure:
    """One ball map [8 slices, 16 columns] per film, seen above the dashed line and predicted below it. The keys are (speed from slice to slice, speed inside every slice)."""
    rows, columns = (sorted({key[k] for key in maps}) for k in (0, 1))
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(9.6, 9), sharex=True, sharey=True, layout="constrained")
    name = lambda speed: "← to the left" if speed < 0 else "to the right →" if speed > 0 else "not at all"  # noqa: E731
    for i, between in enumerate(rows):
        for j, inside in enumerate(columns):
            image = draw_trace(axes[i, j], maps[between, inside], {})
            axes[i, j].axhline(3.5, color="white", ls="--", lw=1)
            axes[i, j].set(xlabel="column" if i == len(rows) - 1 else "", ylabel="")
            if i == 0:
                axes[i, j].set_title(name(inside), fontsize=12)
        axes[i, 0].set_ylabel(f"{name(between)}\n\ntime slice", fontsize=12)
    axes[0, 0].text(15.3, 3.65, "predicted from here on", color="white", fontsize=8, ha="right", va="top")
    fig.suptitle("How the ball moves inside every time slice", fontsize=13)
    fig.supylabel("How the ball moves from slice to slice", fontsize=13)
    fig.colorbar(image, ax=axes, label="ball score", shrink=0.5)
    return fig


def plot_pauses(maps: dict[str, Tensor], kept: dict[str, tuple[float, float, float]]) -> plt.Figure:
    """Top: one ball map [8 slices, 16 columns] per film, with a small arrow where the ball pauses. Below each: the speed the predicted ball keeps, in percent (mean, low, high).

    The first film has no pause, and in film number k + 1 the ball pauses between frames k and k + 1."""
    fig, axes = plt.subplots(2, len(maps), figsize=(1.75 * len(maps), 5.6), sharey="row", height_ratios=[1.5, 1], layout="constrained")
    for k, (name, scores) in enumerate(maps.items()):
        top, bottom = axes[:, k]
        image = draw_trace(top, scores, {})
        top.axhline(3.5, color="white", ls="--", lw=1)
        top.set(title=name, xlabel="column", ylabel="time slice" if k == 0 else "")
        if k > 0:
            top.annotate("", (3.2 if k < 4 else 8.8, (k - 1) / 2), (0 if k < 4 else 12, (k - 1) / 2), arrowprops=dict(arrowstyle="->", color="white", lw=1.5))
        mean, low, high = kept[name]
        color = "gray" if k == 0 else "#d95f02" if k % 2 else "#1b9e77"
        bottom.bar(0, mean, color=color, yerr=[[max(0.0, mean - low)], [max(0.0, high - mean)]], capsize=4)
        bottom.text(0, max(high, 0) + 4, f"{mean:.0f}%", ha="center", fontsize=11)
        bottom.set(xlim=(-0.8, 0.8), ylim=(-8, 118), xticks=[], xlabel="" if k == 0 else "inside a pair" if k % 2 else "between pairs")
        bottom.axhline(0, color="black", lw=0.8)
    axes[1, 0].set_ylabel("speed that's left (%)")
    axes[0, 0].text(15.3, 3.65, "predicted from here on", color="white", fontsize=7, ha="right", va="top")
    fig.colorbar(image, ax=axes[0], label="ball score")
    return fig


# The simple rules that compete with the predictor in Part 4. They are told the true places of the ball, so they never misread a picture.


def last_seen_guesses(paths: list[Tensor], bars: list[tuple[float, float]]) -> Tensor:
    """The column in which some of the ball was last to be seen in frames 0 to 7, for each of the time slices 4 to 7: [clips, 4]."""
    last = [path[:8][path[:8] - RADIUS < left][-1] for path, (left, _) in zip(paths, bars)]
    return (16 * t.stack(last) - 0.5)[:, None].expand(-1, 4)


def single_frame_guesses(paths: list[Tensor], bars: list[tuple[float, float]], known_paths: list[Tensor], known_bars: list[tuple[float, float]], neighbours: int = 200) -> Tensor:
    """Where the ball will be in time slices 4 to 7, from its place in one frame and the edge of the bar: [frames, clips, 4], one guess for each of the frames 0 to 7.

    The guess is the median over the `neighbours` known clips that are most alike in that frame. If the ball can't be seen in it, only the edge of the bar and that fact are used.
    """
    x, known = t.stack(paths), t.stack(known_paths)
    edge, known_edge = (t.tensor([left for left, _ in b], dtype=t.float32) for b in (bars, known_bars))
    future = t.stack([token_columns(path) for path in known_paths])[:, 4:]
    guesses = []
    for frame in range(8):
        visible, known_visible = ((p[:, frame] - RADIUS < e) & (p[:, frame] > -RADIUS) for p, e in ((x, edge), (known, known_edge)))
        across = (x[:, frame, None] - known[:, frame]) * visible[:, None]  # the place counts only if the ball can be seen
        distance = (across**2 + (edge[:, None] - known_edge) ** 2).sqrt() + 9.0 * (visible[:, None] != known_visible)
        guesses.append(future[distance.topk(neighbours, dim=1, largest=False).indices].median(1).values)
    return t.stack(guesses)


def first_place_and_vanishing_guesses(paths: list[Tensor], bars: list[tuple[float, float]]) -> Tensor:
    """Where the ball will be in time slices 4 to 7, from one place and one moment: [clips, 4].

    The place is the first one where the ball is in the picture, and the moment is the last of the frames 0 to 7 in which some of it can be seen (it vanished about half a frame later).
    Between the two it rolled up to the edge of the bar. That distance, divided by the time, is the speed.
    """
    guesses = []
    for path, (left, _) in zip(paths, bars):
        seen = [frame for frame in range(8) if path[frame] > -RADIUS and path[frame] - RADIUS < left]
        first, vanished = seen[0], seen[-1] + 0.5
        speed = (left + RADIUS - path[first]) / (vanished - first)
        guesses.append(token_columns(path[first] + speed * (t.arange(len(path)) - first))[4:])
    return t.stack(guesses)


def fit_linear_map(inputs: Tensor, targets: Tensor, penalty: float = 1.0) -> Callable[[Tensor], Tensor]:
    """The ridge regression from all features of `inputs` [clips, ...] to `targets` [clips, ...]. `penalty` is relative to the average squared length of an input."""
    x, y = inputs.flatten(1).float().cpu(), targets.flatten(1).float().cpu()
    x_mean, y_mean = x.mean(0), y.mean(0)
    x -= x_mean
    gram = x @ x.T  # far fewer clips than features, so solve it clip by clip
    weights = t.linalg.solve(gram + penalty * gram.diagonal().mean() * t.eye(len(x)), y - y_mean)

    def predict(new: Tensor) -> Tensor:
        z = new.flatten(1).float().cpu() - x_mean
        return (y_mean + (z @ x.T) @ weights).reshape(len(new), *targets.shape[1:])

    return predict


def plot_column_guesses(guesses: dict[str, Tensor], truth: Tensor) -> plt.Figure:
    """One panel per rule: the guessed column of the ball against the true one, one dot per clip and time slice (5 to 7), while the ball is in the picture."""
    fig, axes = plt.subplots(1, len(guesses), figsize=(3.1 * len(guesses), 4.0), sharex=True, sharey=True, layout="constrained")
    shown = truth[:, 1:] <= 15
    for ax, (name, guess) in zip(axes, guesses.items(), strict=True):
        ax.plot([0, 16], [0, 16], color="gray", ls="--", lw=1)
        ax.scatter(truth[:, 1:][shown], guess[:, 1:][shown], s=9, alpha=0.6, color="#e08e45" if name.startswith("our") else "#1b6ca8")
        off = (guess - truth).abs()[:, 1:].where(shown, t.nan).nanmean(1).mean().item()  # clip by clip first, as in the table
        ax.set_title(f"{name}\noff by {off:.2f}", fontsize=9)
        ax.set(xlabel="true column", xlim=(4, 16), ylim=(4, 16), aspect="equal")
    axes[0].set_ylabel("guessed column")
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


def plot_quiz_runs(panels: dict[str, dict[str, list[float]]], edges: dict[str, list[float]], ylabels: list[str]) -> plt.Figure:
    """One panel per quiz question: a bar for the mean of each run, a dot for each set of scenes or seed, and dashed lines at the edges of the intervals.

    Runs whose name starts with "*" are the quiz's new runs (orange). The others are the lesson's own (gray).
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.9), layout="constrained")
    for ax, (title, runs), marks, ylabel in zip(axes, panels.items(), edges.values(), ylabels, strict=True):
        for k, (name, values) in enumerate(runs.items()):
            ax.bar(k, np.mean(values), color="#e08e45" if name.startswith("*") else "#b8bcc2", width=0.62)
            ax.scatter(np.linspace(k - 0.18, k + 0.18, len(values)), values, s=11, color="#22252a", zorder=3)
        for edge in marks:
            ax.axhline(edge, color="#8a8f98", ls="--", lw=0.8, zorder=0)
        ax.axhline(0, color="#22252a", lw=0.8)
        ax.set_xticks(range(len(runs)), [name.lstrip("*") for name in runs], fontsize=8.5)
        ax.margins(y=0.12)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9)
    return fig
