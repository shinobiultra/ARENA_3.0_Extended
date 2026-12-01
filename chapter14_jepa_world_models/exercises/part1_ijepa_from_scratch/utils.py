"""Plumbing for 14.1 I-JEPA from Scratch: the scene record, CIFAR-10 loading and the figures. No method logic lives here."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Callable, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from matplotlib.patches import Rectangle
from torch import Tensor

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CIFAR10_REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"  # uoft-cs/cifar10, pinned
OBJECT_NAMES = ("red square", "blue circle", "green diamond")
POSITION_NAMES = ("top left", "top right", "bottom left", "bottom right")
TARGET_CORNERS = ((1, 1), (1, 5), (5, 1), (5, 5))  # patch (row, column) of the 2x2 block that holds the object


class Scenes(NamedTuple):
    """A batch of toy scenes with their labels."""

    images: Tensor  # (n, 3, 32, 32)
    objects: Tensor  # (n,) object class 0-2
    positions: Tensor  # (n,) place 0-3


# ---------------------------------------------------------------------------------------------------------------------
# CIFAR-10
# ---------------------------------------------------------------------------------------------------------------------


def load_cifar10() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Download CIFAR-10 (pinned revision, about 170 MB) and return uint8 train images (50000, 32, 32, 3), train labels, test images, test labels."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    def split(name: str) -> tuple[np.ndarray, np.ndarray]:
        path = hf_hub_download("uoft-cs/cifar10", f"plain_text/{name}-00000-of-00001.parquet", repo_type="dataset", revision=CIFAR10_REVISION)
        table = pq.read_table(path).to_pydict()
        images = np.stack([np.array(Image.open(io.BytesIO(row["bytes"])).convert("RGB")) for row in table["img"]])
        return images, np.array(table["label"], dtype=np.int64)

    train_images, train_labels = split("train")
    test_images, test_labels = split("test")
    return train_images, train_labels, test_images, test_labels


@dataclass
class CifarPatches:
    """CIFAR-10 normalised per channel, cut into patches and kept on the device. `probe_train` is the first 10,000 training pictures."""

    train: Tensor  # (50000, 64, 48)
    probe_train: Tensor  # (10000, 64, 48)
    probe_train_labels: Tensor
    test: Tensor  # (10000, 64, 48)
    test_labels: Tensor

    @classmethod
    def from_arrays(
        cls, train_images: np.ndarray, train_labels: np.ndarray, test_images: np.ndarray, test_labels: np.ndarray, patchify: Callable, device: t.device | str
    ) -> CifarPatches:
        to_tensor = lambda images: t.from_numpy(images).permute(0, 3, 1, 2).float() / 255
        train, test = to_tensor(train_images), to_tensor(test_images)
        mean, std = train.mean(dim=(0, 2, 3), keepdim=True), train.std(dim=(0, 2, 3), keepdim=True)
        train_patches = patchify((train - mean) / std).to(device)
        test_patches = patchify((test - mean) / std).to(device)
        labels = t.from_numpy(train_labels).to(device)
        return cls(train_patches, train_patches[:10_000], labels[:10_000], test_patches, t.from_numpy(test_labels).to(device))


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------


def _outline(ax, row: int, col: int, height: int, width: int, colour: str, patch: int = 4, lw: float = 1.6) -> None:
    ax.add_patch(Rectangle((col * patch - 0.5, row * patch - 0.5), width * patch, height * patch, fill=False, ec=colour, lw=lw))


def show_scenes(scenes: Scenes, held_out: tuple[tuple[int, int], ...]) -> None:
    """One scene per template (three objects by four places), with the key outlined in white and the target block in yellow."""
    fig, axes = plt.subplots(3, 4, figsize=(9, 7))
    for index, ax in enumerate(axes.flat):
        obj, pos = int(scenes.objects[index]), int(scenes.positions[index])
        ax.imshow(scenes.images[index].permute(1, 2, 0).clamp(0, 1).numpy(), interpolation="nearest")
        _outline(ax, 0, 3, 1, 1, "white")
        _outline(ax, *TARGET_CORNERS[pos], 2, 2, "#f0c000")
        is_held_out = (obj, pos) in held_out
        ax.set_title(f"{OBJECT_NAMES[obj]}, {POSITION_NAMES[pos]}" + ("\nheld out" if is_held_out else ""), fontsize=9, color="#c0392b" if is_held_out else "black")
        ax.axis("off")
    fig.suptitle("The twelve templates: key patch (white) and the block that holds the object (yellow)", fontsize=11)
    plt.tight_layout()
    plt.show()


def plot_toy_training(ema: dict[str, list[float]], joint: dict[str, list[float]]) -> None:
    """Loss and feature spread against epoch for the real toy run and the joint-target control."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, key, title in zip(axes, ("loss", "feature_std", "effective_rank"), ("latent loss", "feature spread (std across images)", "effective rank of the features")):
        ax.plot(range(1, len(ema[key]) + 1), ema[key], color="#4c72b0", label="EMA + stop-gradient")
        ax.plot(range(1, len(joint[key]) + 1), joint[key], color="#c44e52", label="joint target: no EMA, no stop-gradient (control)")
        ax.set(xlabel="epoch", title=title)
        if key != "effective_rank":
            ax.set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
    plt.tight_layout(rect=(0, 0.09, 1, 1))
    plt.show()


def plot_key_interventions(rows: dict) -> None:
    """Accuracy at naming the hidden object, and latent loss, under each intervention, for the trained, control and untrained models."""
    models = list(dict.fromkeys(name for name, _ in rows))
    colours = {"trained I-JEPA": "#4c72b0", "joint target (control)": "#c44e52", "untrained (control)": "#8c8c8c"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    conditions = [("correct context", "accuracy"), ("key swapped: still the original", "swapped_original"), ("key swapped: the key's object", "swapped_alternate"), ("key erased", "erased_accuracy")]
    width = 0.8 / len(models)
    for m, name in enumerate(models):
        values = [getattr(rows[(name, "held-out templates")], attr) for _, attr in conditions]
        axes[0].bar(np.arange(len(conditions)) + (m - 1) * width, values, width, color=colours[name], label=name)
    axes[0].axhline(1 / 3, color="grey", ls=":", lw=1)
    axes[0].text(len(conditions) - 0.55, 1 / 3 + 0.02, "chance", ha="right", fontsize=8, color="grey")
    axes[0].set_xticks(range(len(conditions)), [c for c, _ in conditions], fontsize=8)
    axes[0].set(ylabel="names the hidden object", ylim=(0, 1.05), title="held-out templates: accuracy")
    axes[0].tick_params(axis="x", labelrotation=12)
    losses = [("correct", "loss"), ("key swapped", "swapped_loss"), ("key erased", "erased_loss"), ("zero context", "zero_loss")]
    for m, name in enumerate(models):
        values = [getattr(rows[(name, "held-out templates")], attr) for _, attr in losses]
        axes[1].bar(np.arange(len(losses)) + (m - 1) * width, values, width, color=colours[name], label=name)
    axes[1].set_xticks(range(len(losses)), [c for c, _ in losses], fontsize=8)
    axes[1].set(ylabel="latent loss (lower is better)", title="held-out templates: latent loss", yscale="log")
    axes[0].legend(fontsize=7, loc="upper right")
    plt.tight_layout()
    plt.show()


def show_multiblock_masks(images: np.ndarray, masks: tuple[Tensor, Tensor]) -> None:
    """CIFAR pictures with the four target blocks coloured and the context left visible; patches in neither set are greyed."""
    context, targets = masks
    n = len(images)
    colours = np.array([[0.9, 0.2, 0.2], [0.2, 0.5, 0.9], [0.2, 0.75, 0.3], [0.95, 0.7, 0.1]])
    fig, axes = plt.subplots(2, n, figsize=(1.9 * n, 4.2), squeeze=False)
    for i in range(n):
        overlay = np.zeros((8, 8, 3))
        grey = ~(context[i] | targets[i].any(0))
        for k in range(targets.shape[1]):
            overlay[targets[i, k].view(8, 8).numpy()] = colours[k]
        picture = images[i].astype(float) / 255
        shaded = picture.copy()
        patch_grey = grey.view(8, 8).numpy().repeat(4, 0).repeat(4, 1)
        shaded[patch_grey] = 0.5 * shaded[patch_grey] + 0.5 * 0.5
        axes[0, i].imshow(picture, interpolation="nearest")
        axes[0, i].set_title(f"picture {i}", fontsize=8)
        axes[1, i].imshow(shaded, interpolation="nearest")
        axes[1, i].imshow(np.kron(overlay, np.ones((4, 4, 1))), alpha=0.55 * np.kron(overlay.any(-1), np.ones((4, 4))), interpolation="nearest")
        axes[1, i].set_title(f"{int(context[i].sum())} context patches", fontsize=8)
        for ax in axes[:, i]:
            ax.axis("off")
    fig.suptitle("Multi-block masks: four target blocks (coloured), the context (clear) and patches in neither set (greyed)", fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2.0)
    plt.show()


def plot_signature(ijepa: list[dict], joint: list[dict], random_probe: float, pixel_probe: float, random_spread: float, random_rank: float) -> None:
    """The signature figure: probe accuracy, latent loss, feature spread and effective rank against epoch, with the controls on the same axes."""
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    blue, red = "#4c72b0", "#c44e52"
    for ax, key, title in zip(axes, ("probe", "loss", "feature_std", "effective_rank"), ("linear-probe accuracy (test)", "latent loss", "feature spread", "effective rank")):
        ax.plot([r["epoch"] for r in ijepa], [r[key] for r in ijepa], color=blue, label="I-JEPA: EMA + stop-gradient")
        ax.plot([r["epoch"] for r in joint], [r[key] for r in joint], color=red, label="control: no EMA, no stop-gradient")
        ax.set(xlabel="epoch", title=title)
    axes[0].axhline(random_probe, color="grey", ls="--", lw=1, label=f"random encoder ({random_probe:.2f})")
    axes[0].axhline(pixel_probe, color="#8c564b", ls="-.", lw=1, label=f"raw pixels ({pixel_probe:.2f})")
    axes[0].axhline(0.1, color="grey", ls=":", lw=1)
    axes[0].text(ijepa[-1]["epoch"], 0.11, "chance", ha="right", fontsize=8, color="grey")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    axes[2].axhline(random_spread, color="grey", ls="--", lw=1)
    axes[3].axhline(random_rank, color="grey", ls="--", lw=1)
    axes[2].set_yscale("log")
    axes[1].set_yscale("log")
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    plt.show()


def plot_quiz_runs(rank: dict[str, list[float]], toy: dict[str, list[float]], probe: dict[str, list[float]], random_probe: float) -> None:
    """One figure of every quiz run: effective rank (Q2), toy accuracy on new templates (Q3) and CIFAR probe accuracy (Q4, Q5). Bars are means, dots are single seeds."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1.0, 1.0, 2.2]})
    for ax, groups, title, ylabel in (
        (axes[0], rank, "Q2: effective rank of the features", "effective rank"),
        (axes[1], toy, "Q3: toy, accuracy on templates not trained on", "names the hidden object"),
        (axes[2], probe, "Q4, Q5: CIFAR-10 linear probe", "probe accuracy"),
    ):
        for x, (label, values) in enumerate(groups.items()):
            ax.bar(x, np.mean(values), width=0.6, color="#4c72b0", alpha=0.35)
            ax.scatter([x] * len(values), values, color="#4c72b0", s=18, zorder=3)
        ax.set_xticks(range(len(groups)), list(groups), fontsize=8)
        ax.set(ylabel=ylabel, title=title)
    axes[1].axhline(1 / 3, color="grey", ls=":", lw=1)
    axes[2].axhline(random_probe, color="grey", ls="--", lw=1)
    axes[2].text(-0.4, random_probe + 0.004, "random encoder", ha="left", fontsize=8, color="grey")
    plt.tight_layout()
    plt.show()
