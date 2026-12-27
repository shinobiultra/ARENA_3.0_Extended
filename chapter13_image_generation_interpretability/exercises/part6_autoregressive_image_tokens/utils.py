"""Plumbing for [13.6] Autoregressive Image Tokens: the shape world (13.1's generator), colour masks, and plots.

The methods the lesson teaches (nearest-code lookup, the straight-through estimator, the VQ objective, causal attention,
sampling, regeneration, the scorers) are written by you in the notebook. This module only draws scenes and figures.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.append(str(_ROOT))
from chapter13_image_generation_interpretability.exercises.part1_diffusion_cross_attention import utils as world  # noqa: E402

IMAGE_SIZE = world.IMAGE_SIZE  # 32
COLOUR_NAMES = world.COLOUR_NAMES  # red, green, blue, yellow
SHAPE_NAMES = world.SHAPE_NAMES  # circle, square, triangle
N_CLASSES = len(COLOUR_NAMES) * len(SHAPE_NAMES)  # 12: the class is "colour x shape"
HUE_RANGES = {"red": (-20, 20), "yellow": (40, 70), "green": (90, 150), "blue": (200, 260)}  # 13.1 stops red at 10°


def class_name(class_id: int) -> str:
    return f"{COLOUR_NAMES[class_id // 3]} {SHAPE_NAMES[class_id % 3]}"


def make_dataset(n: int, seed: int, device: str | t.device = "cpu"):
    """13.1's scenes: a coloured object that the class names and an unnamed grey one.

    Returns images [n, 3, 32, 32] in [-1, 1], class ids [n] (colour * 3 + shape) and the named object's mask [n, 32, 32].
    """
    generator = t.Generator(device=device).manual_seed(seed)
    images, masks, colour, shape = world.make_scenes(n, generator, device)
    return images, colour * 3 + shape, masks[:, 0]


def to_unit(images: t.Tensor) -> t.Tensor:
    """[-1, 1] -> [0, 1]."""
    return (images.clamp(-1, 1) + 1) / 2


def colour_mask(image: t.Tensor, colour: str) -> t.Tensor:
    """Use 13.1's colour mask with a wider red range (−20° to 20°).

    Map [..., H, W, 3] in [0, 1] to bool [..., H, W] for the chosen hue, saturation > 0.5 and value > 0.35.
    """
    low, high = HUE_RANGES[colour]
    hue, saturation, value = world.rgb_to_hsv(image)
    if low < 0:
        hue = t.where(hue > 180, hue - 360, hue)
    return (hue >= low) & (hue <= high) & (saturation > 0.5) & (value > 0.35)


def colour_masks(images: t.Tensor, colour: str) -> t.Tensor:
    """The same for a batch in the training layout: [n, 3, H, W] in [-1, 1] -> bool [n, H, W]."""
    return colour_mask(to_unit(images).permute(0, 2, 3, 1), colour)


def token_mask(pixel_mask: t.Tensor, patch: int = 4, share: float = 0.5) -> t.Tensor:
    """[n, H, W] bool -> [n, H/patch, W/patch] bool: tokens whose patch is at least `share` covered by the mask."""
    n, h, w = pixel_mask.shape
    return pixel_mask.float().view(n, h // patch, patch, w // patch, patch).mean((2, 4)) >= share


def valid_single_object(images: t.Tensor, colour_ids: t.Tensor, min_pixels: int = 20, stray_pixels: int = 8) -> t.Tensor:
    """bool [n]: the image has at least `min_pixels` pixels of the class colour and fewer than `stray_pixels` of any other palette colour."""
    own = t.zeros(len(images), dtype=t.long, device=images.device)
    stray = t.zeros_like(own)
    for k, name in enumerate(COLOUR_NAMES):
        count = colour_masks(images, name).flatten(1).sum(1)
        own = t.where(colour_ids == k, count, own)
        stray = stray + t.where(colour_ids == k, t.zeros_like(count), count)
    return (own >= min_pixels) & (stray < stray_pixels)


def _show(ax, image: t.Tensor, title: str = "", fontsize: int = 8) -> None:
    ax.imshow(to_unit(image).permute(1, 2, 0).detach().cpu().numpy(), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=fontsize)


def show_grid(images: t.Tensor, titles: list[str] | None = None, columns: int = 8, title: str = "", scale: float = 1.3):
    """A grid of images [n, 3, H, W] in [-1, 1]."""
    n = len(images)
    rows = math.ceil(n / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * scale, rows * scale * 1.1), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            ax.axis("on")
            _show(ax, images[i], titles[i] if titles else "")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_usage(counts_by_name: dict[str, np.ndarray], title: str):
    """Sorted code frequencies (log scale) for each tokenizer, on the same axes."""
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for name, counts in counts_by_name.items():
        freq = np.sort(np.asarray(counts, dtype=float))[::-1]
        freq = freq / freq.sum()
        used = int((freq > 0).sum())
        ax.plot(np.arange(1, len(freq) + 1), np.where(freq > 0, freq, np.nan), "o-", ms=3, label=f"{name} ({used} codes used)")
    ax.set(yscale="log", xlabel="code, ranked by use", ylabel="share of tokens", title=title)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_gallery(rows: list[tuple[str, t.Tensor]], title: str, per_row: int = 10):
    """Each row is (label, patches [m, 3, 4, 4] in [-1, 1]); an empty row says so."""
    fig, axes = plt.subplots(len(rows), per_row, figsize=(per_row * 0.9, len(rows) * 1.15), squeeze=False)
    for r, (label, patches) in enumerate(rows):
        for c in range(per_row):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            if c < len(patches):
                _show(ax, patches[c])
            else:
                for spine in ax.spines.values():
                    spine.set_visible(False)
        axes[r, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_offset_attention(trained: np.ndarray, untrained: np.ndarray, max_offset: int = 17):
    """Two heatmaps (heads x offsets) on the same colour scale: attention to the token `offset` positions back."""
    vmax = max(trained.max(), untrained.max())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, data, name in zip(axes, (trained, untrained), ("Trained GPT", "Untrained control")):
        im = ax.imshow(data[:, :max_offset], aspect="auto", cmap="magma", vmin=0, vmax=vmax)
        ax.set(title=name, xlabel="how many tokens back (8 = the token above)")
        ax.set_xticks(range(0, max_offset, 2))
        ax.set_xticklabels(range(1, max_offset + 1, 2))
    axes[0].set_ylabel("layer.head")
    n_heads = trained.shape[0]
    axes[0].set_yticks(range(n_heads))
    axes[0].set_yticklabels([f"L{i // 4}.H{i % 4}" for i in range(n_heads)], fontsize=7)
    fig.colorbar(im, ax=axes, label="mean attention weight")
    return fig


def plot_signature(rows, curves: dict[str, np.ndarray], blue: dict[str, np.ndarray], labels: list[str]):
    """The picture of one-token edits: rows of ([original, original again, local decode, regenerated], [local IoU, regenerated IoU], (token row, token column)),
    then, against edit position, the IoU of the original object and the share of pictures that have a blue object afterwards."""
    n = len(rows)
    fig = plt.figure(figsize=(13.5, 1.55 * n + 1.2))
    grid = fig.add_gridspec(n, 7, width_ratios=[1, 1, 1, 1, 0.15, 3.2, 3.2])
    heads = ["original", "edited token", "local decode", "regenerated"]
    for r, (images, scores, cell) in enumerate(rows):
        for c in range(4):
            ax = fig.add_subplot(grid[r, c])
            _show(ax, images[c])
            if c == 1:  # draw the edited token's 4 x 4 patch on the original
                ax.add_patch(plt.Rectangle((cell[1] * 4 - 0.5, cell[0] * 4 - 0.5), 4, 4, fill=False, edgecolor="white", lw=1.5))
            if r == 0:
                ax.set_title(heads[c], fontsize=9)
            if c >= 2:
                ax.set_xlabel(f"IoU {scores[c - 2]:.2f}", fontsize=8)
    styles = {"blue code, regenerated": ("#c1121f", "o-"), "random code, regenerated": ("#6c757d", "s--"), "blue code, local decode": ("#1c7ed6", "^:")}
    for column, (data, ylabel, title) in enumerate(((curves, "IoU of the original object", "How much of the object survives one edit"),
                                                    (blue, "share of pictures", "How often the object is blue afterwards"))):
        ax = fig.add_subplot(grid[:, 5 + column])
        for name, values in data.items():
            colour, style = styles[name]
            ax.plot(range(len(values)), values, style, color=colour, label=name)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8, rotation=30)
        ax.set(ylim=(0, 1.02), ylabel=ylabel, xlabel="which token we edit", title=title)
        ax.title.set_fontsize(10)
        if column == 0:
            ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    return fig


def plot_loss(losses: list[float], title: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(5.5, 3))
    smooth = np.convolve(losses, np.ones(50) / 50, mode="valid")
    ax.plot(smooth, color="#1c7ed6")
    ax.set(xlabel="step", ylabel=ylabel, title=title, yscale="log")
    fig.tight_layout()
    return fig


def plot_mask(mask: np.ndarray, title: str):
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    ax.imshow(mask, cmap="Greys", vmin=0, vmax=1)
    ax.set(title=title, xlabel="key (attended to)", ylabel="query")
    fig.tight_layout()
    return fig


def interval_panel(ax, name: str, values: list[float], edges: list[float], reference: float | None = None) -> None:
    """One interval question: the edges, the result (big dot), the individual runs (small dots) and the lesson's own run (diamond)."""
    value = float(np.mean(values))
    low, high = min(min(values), edges[0]), max(max(values), edges[-1])
    span = max(high - low, 1e-6)
    left, right = low - 0.25 * span, high + 0.25 * span
    bounds = [left, *edges, right]
    for edge in edges:
        ax.axvline(edge, color="#adb5bd", lw=0.8)
    for i in range(5):
        ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
    for v in values:
        ax.plot([v], [0.6], "o", color="#c1121f", ms=6, alpha=0.4)
    ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
    if reference is not None:
        ax.plot([reference], [0.3], "D", color="#6c757d", ms=7)
    letter = "abcde"[sum(value >= e for e in edges)]
    ax.set(title=f"{name}: {value:.3f} ({letter})", xlim=(left, right), ylim=(0, 1), yticks=[])
