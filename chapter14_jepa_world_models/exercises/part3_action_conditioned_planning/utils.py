"""Plumbing for [14.3] Action-Conditioned World Models and Latent Planning: the arm renderer, the blob's drift, V-JEPA 2 loading and the plots.

None of the methods the lesson teaches live here. Every function the learner is asked to write is in the notebook.
"""

from __future__ import annotations

import math
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import Tensor

# The arm: a base at BASE (unit square, y pointing down), an upper arm and a forearm, two joint angles in radians.
BASE = (0.5, 0.62)
LINK1, LINK2 = 0.27, 0.22
THETA_LOW, THETA_HIGH = (-2.6, -2.2), (-0.5, 2.2)
MAX_STEP = 0.3  # radians moved by an action of 1 at gain 1
# The nuisance: a grey disc drifting around the frame. It has nothing to do with the arm.
BLOB_RADIUS, BLOB_SPEED, BLOB_LOW, BLOB_HIGH = 0.07, 0.02, 0.12, 0.88
ARM_WIDTH, BLOB_COLOR = 0.06, (0.45, 0.45, 0.45)
ARM_COLORS = [(0.9, 0.2, 0.2), (0.2, 0.5, 1.0)]
HAND_COLOR, BACKGROUND = (0.2, 0.9, 0.3), 0.06

VJEPA2_ID, VJEPA2_REVISION = "facebook/vjepa2-vitl-fpc64-256", "b3c1679b7c34d3255ef3547f27c7b226aefab26f"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def clip_theta(theta: Tensor) -> Tensor:
    """Keep the joint angles inside their limits."""
    return t.maximum(t.minimum(theta, t.tensor(THETA_HIGH, dtype=theta.dtype)), t.tensor(THETA_LOW, dtype=theta.dtype))


def drift_blob(blob: Tensor, vel: Tensor) -> tuple[Tensor, Tensor]:
    """Move the blob by its velocity and bounce it off the walls of the frame: returns the new (blob, vel), both [n, 2]."""
    blob = blob + vel
    outside = (blob < BLOB_LOW) | (blob > BLOB_HIGH)
    return blob.clamp(BLOB_LOW, BLOB_HIGH), t.where(outside, -vel, vel)


def random_theta(n: int, generator: t.Generator) -> Tensor:
    """Joint angles drawn uniformly from the part of the range the arm visits in the lesson, [n, 2]."""
    return t.stack([t.rand(n, generator=generator) * 2.0 - 2.5, t.rand(n, generator=generator) * 3.2 - 1.6], -1)


def random_blob(n: int, generator: t.Generator, speed: float = 1.0) -> tuple[Tensor, Tensor]:
    """A blob position [n, 2] and a velocity [n, 2] of length `speed * BLOB_SPEED` in a random direction."""
    pos = t.rand(n, 2, generator=generator) * 0.7 + 0.15
    angle = t.rand(n, generator=generator) * 2 * math.pi
    return pos, speed * BLOB_SPEED * t.stack([angle.cos(), angle.sin()], -1)


def _segment_distance(xs: Tensor, ys: Tensor, p: Tensor, q: Tensor) -> Tensor:
    px, py = p[:, 0, None, None], p[:, 1, None, None]
    dx, dy = (q[:, 0] - p[:, 0])[:, None, None], (q[:, 1] - p[:, 1])[:, None, None]
    u = (((xs - px) * dx + (ys - py) * dy) / (dx * dx + dy * dy + 1e-9)).clamp(0, 1)
    return ((xs - px - u * dx) ** 2 + (ys - py - u * dy) ** 2).sqrt()


def render_arm(elbow: Tensor, hand: Tensor, blob: Tensor, size: int = 64) -> Tensor:
    """Draw the arm (a red upper arm, a blue forearm, a green hand) over a grey blob on a dark background: [n, 3, size, size] in [0, 1].

    `elbow` and `hand` are [n, 2] points in the unit square (you compute them with forward kinematics); `blob` is [n, 2].
    """
    n = elbow.shape[0]
    grid = (t.arange(size, dtype=t.float32, device=elbow.device) + 0.5) / size
    ys, xs = t.meshgrid(grid, grid, indexing="ij")
    img = t.full((n, 3, size, size), BACKGROUND, device=elbow.device)

    def paint(img: Tensor, mask: Tensor, color) -> Tensor:
        mask = mask.float()[:, None]
        return img * (1 - mask) + t.tensor(color, device=img.device).view(1, 3, 1, 1) * mask

    disc = ((xs - blob[:, 0, None, None]) ** 2 + (ys - blob[:, 1, None, None]) ** 2).sqrt() <= BLOB_RADIUS
    img = paint(img, disc, BLOB_COLOR)
    base = t.tensor(BASE, device=elbow.device).expand(n, 2)
    for p, q, color in ((base, elbow, ARM_COLORS[0]), (elbow, hand, ARM_COLORS[1])):
        img = paint(img, _segment_distance(xs, ys, p, q) <= ARM_WIDTH, color)
    tip = ((xs - hand[:, 0, None, None]) ** 2 + (ys - hand[:, 1, None, None]) ** 2).sqrt() <= 0.05
    return paint(img, tip, HAND_COLOR)


def colour_centre(pictures: Tensor, colour: tuple[float, float, float]) -> Tensor:
    """The middle (x, y) of all pixels of `pictures` [n, 3, size, size] that have this colour, in the unit square: [n, 2]."""
    grid = (t.arange(pictures.shape[-1], dtype=t.float32, device=pictures.device) + 0.5) / pictures.shape[-1]
    ys, xs = t.meshgrid(grid, grid, indexing="ij")
    mask = ((pictures - t.tensor(colour, device=pictures.device).view(1, 3, 1, 1)).abs().amax(1) < 0.05).float()
    count = mask.sum((1, 2)).clamp(min=1)
    return t.stack([(mask * xs).sum((1, 2)) / count, (mask * ys).sum((1, 2)) / count], -1)


def load_vjepa2(device: str | t.device):
    """The released V-JEPA 2 ViT-L (256 px), fp16, at the same pinned revision as 14.2."""
    from transformers import VJEPA2Model

    return VJEPA2Model.from_pretrained(VJEPA2_ID, revision=VJEPA2_REVISION, torch_dtype=t.float16).to(device).eval()


def vjepa2_encoder(model) -> Callable[[Tensor], Tensor]:
    """A function from [B, frames, 3, 256, 256] normalised clips to [B, tokens, 1024] tokens."""
    return lambda clips: model(pixel_values_videos=clips).last_hidden_state


def show_frames(ax, frames: Tensor, goal: Tensor | None = None) -> None:
    """Draw a [3, H, W] frame on an axis, without ticks; `goal` [3, H, W] is laid over it as a faint ghost."""
    img = frames if goal is None else 0.65 * frames + 0.35 * goal
    ax.imshow(img.permute(1, 2, 0).clamp(0, 1).cpu().numpy())
    ax.set_xticks([])
    ax.set_yticks([])


def plot_filmstrip(rows: dict[str, Tensor], goal: Tensor, frames: tuple[int, ...], title: str, errors: dict[str, list[float]] | None = None):
    """One row of frames per planner, each laid over the goal image as a ghost. `rows[name]` is [steps+1, 3, H, W]."""
    fig, axes = plt.subplots(len(rows), len(frames) + 1, figsize=(1.7 * (len(frames) + 1), 1.8 * len(rows) + 0.4), squeeze=False)
    for i, (name, video) in enumerate(rows.items()):
        show_frames(axes[i, 0], goal)
        axes[i, 0].set_ylabel(name, fontsize=9)
        if i == 0:
            axes[i, 0].set_title("goal", fontsize=9)
        for j, f in enumerate(frames):
            show_frames(axes[i, j + 1], video[f], goal)
            if i == 0:
                axes[i, j + 1].set_title(f"step {f}", fontsize=9)
            if errors is not None:
                axes[i, j + 1].set_xlabel(f"err {errors[name][f]:.2f}", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_signature(curves: dict[str, list[float]], budgets: list[int], spreads: dict[str, list[float]] | None, title: str):
    """Success rate against the CEM budget, one line per planner. `spreads[name]` is a binomial standard error over problems per budget."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    style = {
        "receding horizon, learned": ("#1b6ca8", "o"),
        "greedy (1-step horizon), learned": ("#2ca02c", "v"),
        "open loop, learned": ("#e59866", "s"),
        "receding horizon, shuffled actions": ("#c0392b", "^"),
        "random actions": ("#7f8c8d", "x"),
        "replanning from imagined states, learned": ("#8e44ad", "D"),
    }
    for name, ys in curves.items():
        color, marker = style.get(name, ("black", "o"))
        ys = np.asarray(ys)
        ax.plot(budgets[: len(ys)], ys, marker=marker, color=color, label=name, lw=2)
        if spreads is not None and name in spreads:
            ax.fill_between(budgets[: len(ys)], ys - np.asarray(spreads[name]), ys + np.asarray(spreads[name]), color=color, alpha=0.15)
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets, [str(b) for b in budgets])
    ax.set_xlabel("CEM iterations per plan")
    ax.set_ylabel("success rate (every joint within 0.15 rad of the goal)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    return fig


def plot_cost_landscapes(landscapes: dict[str, np.ndarray], shifts: np.ndarray, actions: np.ndarray, title: str, misses: dict[str, float] | None = None):
    """Heatmaps of predicted goal cost [len(actions), len(shifts)], one panel per condition, on one colour scale.
    Each column has its cheapest cost subtracted, so the colour says how much worse an action is than the best one for that goal.
    With `misses` (one number per panel), also draw the action that would move joint 1 by exactly the goal's offset (white dashes), the cheapest action in every column (red dots), and the number."""
    fig, axes = plt.subplots(1, len(landscapes), figsize=(4.0 * len(landscapes) + 1.0, 3.9), sharey=True, constrained_layout=True)
    extra = {name: grid - grid.min(0, keepdims=True) for name, grid in landscapes.items()}
    vmax = max(g.max() for g in extra.values())
    for ax, (name, grid) in zip(np.atleast_1d(axes), extra.items()):
        image = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=vmax, extent=[shifts[0], shifts[-1], actions[0], actions[-1]])
        ax.grid(False)
        if misses is not None:
            favourite, right = actions[grid.argmin(0)], shifts / MAX_STEP
            ax.plot(shifts, right, "w--", lw=1.5)
            ax.plot(shifts, favourite, "o", color="#ff5a5a", ms=5, mec="white", mew=0.4, clip_on=False)
            box = dict(boxstyle="round,pad=0.3", fc="black", ec="none", alpha=0.55)
            label = f"misses the right action by {misses[name]:.2f}"
            ax.text(0.5, 0.95, label, color="white", fontsize=10.5, ha="center", va="top", transform=ax.transAxes, bbox=box)
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("goal arm is turned from the start by (rad, joint 1)")
    np.atleast_1d(axes)[0].set_ylabel("candidate action on joint 1")
    fig.colorbar(image, ax=axes, label="extra predicted cost over the best action")
    fig.suptitle(title, fontsize=12)
    return fig


def plot_imagination(rows: dict[str, Tensor], title: str):
    """One row of pictures per arm, [steps + 1, 3, H, W] each. The first row is the real arm; it's laid faintly over the other rows."""
    real = next(iter(rows.values()))
    fig, axes = plt.subplots(len(rows), len(real), figsize=(1.6 * len(real) + 1.4, 1.65 * len(rows) + 0.7), squeeze=False)
    for i, (name, video) in enumerate(rows.items()):
        for k, ax in enumerate(axes[i]):
            show_frames(ax, video[k], real[k] if i else None)
            if i == 0:
                ax.set_title("now" if k == 0 else f"after {k}", fontsize=10)
        axes[i, 0].set_ylabel(name, fontsize=10.5, rotation=0, ha="right", va="center", labelpad=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def plot_arrival(within: dict[str, np.ndarray], joints: dict[str, tuple[float, float]], tolerance: float):
    """Left: share of problems inside the tolerance after every step, one line per planner. Right: share with each joint inside the tolerance at the end."""
    colors = {"receding horizon": "#1b6ca8", "greedy": "#2ca02c", "open loop": "#e59866", "imagined states": "#8e44ad"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.9), width_ratios=(1.25, 1))
    for name, ys in within.items():
        left.plot(range(len(ys)), ys, marker="o", ms=4, lw=2, color=colors[name], label=name)
    left.set(title=f"Problems with both joints within {tolerance} rad, step by step", xlabel="steps taken", ylabel="share of problems", ylim=(-0.02, 1.02), xticks=range(len(ys)))
    left.legend(fontsize=9, loc="upper left")
    x = np.arange(len(joints))
    for k, (label, alpha) in enumerate((("joint 1 (shoulder)", 1.0), ("joint 2 (elbow)", 0.45))):
        bars = right.bar(x + 0.4 * (k - 0.5), [v[k] for v in joints.values()], 0.38, color=[colors[name] for name in joints], alpha=alpha)
        right.bar_label(bars, fmt="%.2f", fontsize=9)
    right.bar([0], [0], color="#555555", alpha=1.0, label="joint 1 (shoulder)")
    right.bar([0], [0], color="#555555", alpha=0.45, label="joint 2 (elbow)")
    right.set(title="Which joint ends inside the tolerance?", ylim=(0, 1.28), xticks=x, xticklabels=list(joints), yticks=np.arange(0, 1.01, 0.2))
    right.legend(fontsize=9, loc="upper right", ncol=2)
    fig.tight_layout()
    return fig


def plot_scenes(pictures: dict[str, Tensor], success: dict[str, dict[str, float]], title: str):
    """One picture [3, size, size] per scene, and next to them the success rate of every method in every scene."""
    fig, axes = plt.subplots(1, len(pictures) + 1, figsize=(2.6 * len(pictures) + 5.0, 3.1), width_ratios=[1] * len(pictures) + [1.7], constrained_layout=True)
    for ax, (name, picture) in zip(axes, pictures.items()):
        ax.imshow(picture.permute(1, 2, 0).clamp(0, 1).cpu().numpy())
        ax.set(title=name, xticks=[], yticks=[])
        ax.grid(False)
    width = 0.8 / len(success)
    for i, (method, rates) in enumerate(success.items()):
        bars = axes[-1].bar(np.arange(len(rates)) + (i - (len(success) - 1) / 2) * width, list(rates.values()), width, label=method, color=["#e59866", "#1b6ca8", "#a04000"][i])
        axes[-1].bar_label(bars, fmt="%.2f", fontsize=10)
    axes[-1].set(xticks=range(len(pictures)), xticklabels=list(pictures), ylim=(0, 1.3 if len(success) < 3 else 1.5), yticks=[0, 0.5, 1], ylabel="share of problems solved")
    axes[-1].legend(loc="upper center", ncols=2, fontsize=10, frameon=False)
    fig.suptitle(title, fontsize=12)
    return fig
