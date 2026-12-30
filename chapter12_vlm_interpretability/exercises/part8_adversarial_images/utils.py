"""Loading and plotting helpers for [12.8] Adversarial Images.

Nothing in here is part of the method you're learning: it reads the photos, loads CLIP, runs your functions in batches
and draws pictures. The attacks, the controls, the votes and the certificate all live in the notebook.
"""

import json
import textwrap
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

SECTION_DIR = Path(__file__).parent
DATA_DIR = SECTION_DIR.parent / "data"  # shared by the chapter's lessons (not committed)

# ---------------------------------------------------------------------------------------------------------------------
# The photos
# ---------------------------------------------------------------------------------------------------------------------

COCO_IMAGE_URL = "http://images.cocodataset.org/val2017/{}"


def _fetch(name: str) -> Path:
    """The file of one COCO photo, downloaded once."""
    folder = DATA_DIR / "coco_val2017"
    path = folder / name
    for attempt in range(5):
        if path.exists():
            return path
        folder.mkdir(parents=True, exist_ok=True)
        (DATA_DIR / ".gitignore").write_text("*\n")
        try:
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(COCO_IMAGE_URL.format(name), partial)
            partial.rename(path)
        except OSError:
            time.sleep(2**attempt)
    raise RuntimeError(f"Could not download {name}")


def centre_square(image: Image.Image, size: int = 224) -> Image.Image:
    """Crop the central square of a photo and resize it to size x size."""
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)


@dataclass
class Photos:
    """
    `pixels` holds the photos as numbers from 0 to 1, shape (n, 3, 224, 224); `labels[i]` indexes `names`, the 80 COCO
    categories; `info[i]` says where photo i comes from and under which licence.
    """

    pixels: t.Tensor
    labels: t.Tensor
    names: list[str]
    info: list[dict]

    def __len__(self) -> int:
        return len(self.pixels)

    def take(self, keep: t.Tensor) -> "Photos":
        """The photos where `keep` (one True or False per photo) is True."""
        return Photos(self.pixels[keep], self.labels[keep], self.names, [r for r, k in zip(self.info, keep.tolist()) if k])

    def find(self, photo_id: int) -> int:
        """Position of the photo with this COCO id."""
        return [row["id"] for row in self.info].index(photo_id)

    def credit(self, i: int) -> str:
        """The credit line for photo i."""
        row = self.info[i]
        if "title" in row:
            return f'"{row["title"]}" by {row["author"]}, {row["licence"]}, via Flickr and COCO; cropped'
        return f"COCO photo {row['id']}, {row['licence']}, from {row['source']}; cropped"


def load_photos(device: t.device | str = "cpu", every: int = 1) -> Photos:
    """
    123 photos from COCO's 2017 validation set, cropped to their central square and resized to 224 x 224.

    They are the openly licensed photos (Attribution, Attribution-ShareAlike, no known restrictions, US government work)
    in which one object covers 8% to 30% of the crop, is the only one of its category, and no other category covers more
    than a third of its area; at most 6 photos per category. `photos.json` lists them. `every=3` keeps every third one.
    """
    listing = json.loads((SECTION_DIR / "photos.json").read_text(encoding="utf-8"))
    rows, names = listing["photos"][::every], listing["names"]
    with ThreadPoolExecutor(8) as pool:
        files = list(pool.map(_fetch, [row["file"] for row in rows]))
    pixels = np.stack([np.asarray(centre_square(Image.open(f).convert("RGB"))) for f in files])
    pixels = t.tensor(pixels).permute(0, 3, 1, 2).to(device).float() / 255
    return Photos(pixels, t.tensor([names.index(row["label"]) for row in rows], device=device), names, rows)


# ---------------------------------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------------------------------

CHECKPOINTS = {
    "CLIP": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"),
    "SigLIP": ("google/siglip-base-patch16-224", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"),
}  # the same commits as [12.1] and [12.2]


@dataclass
class ImageModel:
    """
    A frozen CLIP or SigLIP.

    `embed(x)` turns a batch of normalised images, shape (batch, 3, 224, 224), into image embeddings, shape
    (batch, d_embed). The embeddings aren't scaled to unit length, and gradients flow through `embed` down to `x`.
    `mean` and `std` (shape (3, 1, 1)) are the numbers the model's pixels were normalised with: it expects
    `(pixels - mean) / std`. `text_emb` (n_names, d_embed) holds the 80 captions "a photo of a ...", already at unit
    length, and `scale` is the model's own output scale (100 for CLIP).
    """

    model: object
    text_emb: t.Tensor
    scale: float
    mean: t.Tensor
    std: t.Tensor

    def embed(self, x: t.Tensor) -> t.Tensor:
        out = self.model.get_image_features(pixel_values=x)
        return getattr(out, "pooler_output", out)


def load_model(names: list[str], device: t.device | str = "cpu", kind: str = "CLIP") -> ImageModel:
    """Load CLIP ViT-B/32 (or SigLIP ViT-B/16) and embed one caption per name."""
    import transformers

    transformers.logging.set_verbosity_error()
    checkpoint, revision = CHECKPOINTS[kind]
    model = transformers.AutoModel.from_pretrained(checkpoint, revision=revision, dtype=t.float32)
    model = model.to(device).eval().requires_grad_(False)
    processor = transformers.AutoProcessor.from_pretrained(checkpoint, revision=revision)
    captions = [f"a photo of {'an' if name[0] in 'aeiou' else 'a'} {name}" for name in names]
    padding = {"padding": "max_length", "max_length": 64} if kind == "SigLIP" else {"padding": True}
    with t.no_grad():
        text = model.get_text_features(**processor(text=captions, return_tensors="pt", **padding).to(device))
        text = F.normalize(getattr(text, "pooler_output", text).float(), dim=-1)
    mean, std = (t.tensor(v, device=device).view(3, 1, 1) for v in (processor.image_processor.image_mean, processor.image_processor.image_std))
    return ImageModel(model, text, model.logit_scale.exp().item(), mean, std)


def in_batches(attack: Callable, scores_fn: Callable, images: t.Tensor, labels: t.Tensor, eps: float, batch_size: int = 32, **kwargs) -> t.Tensor:
    """`attack(scores_fn, images, labels, eps, **kwargs)`, a few photos at a time, so that it fits on a small GPU."""
    parts = []
    for i in range(0, len(images), batch_size):
        here = {k: v[i : i + batch_size] if isinstance(v, t.Tensor) else v for k, v in kwargs.items()}
        parts.append(attack(scores_fn, images[i : i + batch_size], labels[i : i + batch_size], eps, **here))
    return t.cat(parts)


@t.no_grad()
def scores_of(scores_fn: Callable, images: t.Tensor, batch_size: int = 64) -> t.Tensor:
    """`scores_fn(images)`, a few photos at a time and without gradients."""
    return t.cat([scores_fn(batch) for batch in images.split(batch_size)])


def still_right(scores_fn: Callable, images: t.Tensor, labels: t.Tensor, batch_size: int = 64) -> t.Tensor:
    """For each photo: is the highest score still the right name's? Boolean, shape (n,)."""
    return scores_of(scores_fn, images, batch_size).argmax(-1) == labels


def interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """The exact (Clopper-Pearson) two-sided interval for a share, when k of n photos had the property."""
    from scipy.stats import beta

    tail = (1 - level) / 2
    return (float(beta.ppf(tail, k, n - k + 1)) if k else 0.0, float(beta.ppf(1 - tail, k + 1, n - k)) if k < n else 1.0)


def count_text(right: t.Tensor) -> str:
    """'56 of 92 (61%, 95% interval 50% to 71%)'."""
    k, n = int(right.sum()), len(right)
    low, high = interval(k, n)
    return f"{k:>3} of {n} ({k / n:4.0%}, interval {low:.0%} to {high:.0%})"


# ---------------------------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------------------------

BLUE, ORANGE, AQUA, VIOLET, GREY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#8a8a8a"
DEEP_BLUE, PALE_BLUE, INK = "#0e3d7e", "#9dc8f7", "#191919"
SIZE_LABELS = {1 / 16: "1/16", 1 / 8: "1/8", 1 / 4: "1/4", 1 / 2: "1/2", 0.31: "0.31"}


def _tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)


def _picture(ax, pixels: t.Tensor, title: str):
    ax.imshow(pixels.permute(1, 2, 0).clamp(0, 1).cpu().numpy())
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def _credit(fig, *lines: str):
    fig.text(0.005, -0.01, "\n".join(dict.fromkeys(lines)), fontsize=6.5, color="#666666", va="top")


def show_photos(photos: Photos, which: list[int], titles: list[str], title: str):
    """A row of photos with a title above each and their credits below."""
    fig, axes = plt.subplots(1, len(which), figsize=(2.1 * len(which), 2.7), constrained_layout=True)
    for ax, i, label in zip(np.atleast_1d(axes), which, titles):
        _picture(ax, photos.pixels[i], label)
    fig.suptitle(title, fontsize=11)
    _credit(fig, *[textwrap.fill(f"{k + 1}. {photos.credit(i)}", 190) for k, i in enumerate(which)])
    plt.show()


def show_twice(photos: Photos, i: int, copy: t.Tensor):
    """One photo and its changed copy, side by side, without any answer."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), constrained_layout=True)
    _picture(axes[0], photos.pixels[i], "a photo")
    _picture(axes[1], copy, "every pixel moved by one step of brightness")
    _credit(fig, photos.credit(i))
    plt.show()


def show_attack(photos: Photos, i: int, copies: dict[str, t.Tensor], scores_fn: Callable, title: str, n_names: int = 4):
    """The photo and each copy: the picture above, the change (stretched until it's visible) and CLIP's top names below."""
    columns = {"the photo": photos.pixels[i], **copies}
    fig, axes = plt.subplots(3, len(columns), figsize=(3.1 * len(columns), 7.0), constrained_layout=True, height_ratios=[3, 3, 1.7], squeeze=False)
    for (name, pixels), (top, middle, bottom) in zip(columns.items(), axes.T):
        _picture(top, pixels, name)
        change = pixels - photos.pixels[i]
        biggest = change.abs().max().item()
        if biggest == 0:
            middle.set_facecolor("#f4f4f4")
            middle.set(xticks=[], yticks=[])
            middle.text(0.5, 0.5, "no change", ha="center", va="center", color="#666666", transform=middle.transAxes)
            middle.spines[:].set_visible(False)
        else:
            _picture(middle, 0.5 + change / (2 * biggest), f"the change, stretched\n(largest: {biggest * 255:.2f}/255)")
        with t.no_grad():
            probs = scores_fn(pixels[None]).softmax(-1)[0]
        best = probs.topk(n_names)
        colours = [BLUE if k == photos.labels[i].item() else ORANGE for k in best.indices.tolist()]
        bottom.barh(range(n_names), best.values.tolist(), color=colours, height=0.66)
        bottom.set(yticks=range(n_names), xlim=(0, 1.28), xticks=[0, 0.5, 1], xlabel="CLIP's probability")
        bottom.set_yticklabels([photos.names[k] for k in best.indices.tolist()], fontsize=8)
        bottom.invert_yaxis()
        for y, p in enumerate(best.values.tolist()):
            bottom.text(p + 0.02, y, f"{p:.2f}", va="center", fontsize=8, color=INK)
        bottom.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=[Patch(color=BLUE, label="the right name"), Patch(color=ORANGE, label="a wrong name")], loc="outside lower right", ncols=2, frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=11)
    _credit(fig, photos.credit(i))
    plt.show()


def plot_running_sum(own: t.Tensor, coin: t.Tensor, lead: float, title: str):
    """Two running sums over the photo's numbers, against CLIP's lead (all in points of CLIP's score)."""
    fig, ax = plt.subplots(figsize=(8.5, 4.0), constrained_layout=True)
    x = np.linspace(0, len(own), 600).astype(int).clip(0, len(own) - 1)
    ax.plot(x, own.cpu().numpy()[x], color=ORANGE, lw=2)
    ax.plot(x, coin.cpu().numpy()[x], color=GREY, lw=2)
    ax.axhline(lead, color=BLUE, lw=1.5, ls="--")
    ax.text(len(own), own[-1].item(), "  signs from\n  the gradient", va="center", color=INK, fontsize=9)
    ax.text(len(own), coin[-1].item(), "  signs from\n  coin flips", va="center", color=INK, fontsize=9)
    ax.text(0, lead, " CLIP's lead on this photo", va="bottom", color=INK, fontsize=9)
    ax.set(xlabel="pixel values added up so far", ylabel="predicted loss of lead (points of score)", title=title, xlim=(0, len(own) * 1.16))
    ax.set_xticks([0, 50_000, 100_000, len(own)], ["0", "50,000", "100,000", f"{len(own):,}"])
    _tidy(ax)
    plt.show()


def plot_size_curves(curves: dict[str, list[float]], sizes: list[float], n: int, title: str, styles: dict[str, dict] | None = None):
    """Share of photos still named right against the size of the change (in units of 1/255), one line per kind of change."""
    colours = iter([ORANGE, GREY, AQUA, VIOLET, BLUE])
    markers = iter(["o", "s", "^", "D", "v"])
    fig, ax = plt.subplots(figsize=(8.0, 4.3), constrained_layout=True)
    for name, values in curves.items():
        style = {"color": next(colours), "marker": next(markers), "lw": 2, "ms": 6, **(styles or {}).get(name, {})}
        ax.plot(sizes, [100 * v for v in values], label=name, markeredgecolor="white", **style)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [SIZE_LABELS.get(s, f"{s:g}") for s in sizes])
    ax.set(ylim=(-3, 104), xlabel="largest change per pixel value, in steps of 1/255", ylabel=f"still named right (% of {n} photos)", title=title)
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.0, 0.5))
    _tidy(ax)
    plt.show()


def plot_walk(way: t.Tensor, margins: t.Tensor, plain_loss: t.Tensor, protected_loss: t.Tensor):
    """Margin and both losses on the straight line from a photo (0) to its attacked copy (1)."""
    way, panels = way.cpu(), [margins.cpu(), plain_loss.cpu(), protected_loss.cpu()]
    titles = ["plain CLIP: the margin", "plain CLIP: the loss", "protected CLIP: the loss"]
    crossing = next((float(w) for w, m in zip(way, panels[0]) if m < 0), None)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for ax, values, title, colour in zip(axes, panels, titles, [BLUE, ORANGE, ORANGE]):
        if crossing is not None:
            ax.axvspan(crossing, 1, color="#f4f4f4", zorder=0)
        ax.plot(way, values, color=colour, lw=2)
        ax.plot(way[:1], values[:1], "o", color=INK, ms=8)
        ax.set(title=title, xlabel="way from the photo (0) to its attacked copy (1)", xlim=(-0.03, 1.02))
        ax.annotate(f"start: {values[0]:.3g}", (0, values[0]), xytext=(10, 12), textcoords="offset points", fontsize=9, color=INK)
        _tidy(ax)
    axes[0].axhline(0, color=INK, lw=0.8)
    axes[0].set_ylabel("points of CLIP's score")
    axes[1].set_ylabel("cross-entropy")
    if crossing is not None:
        axes[0].text((1 + crossing) / 2, 0.97, "wrong\nname", ha="center", va="top", fontsize=9, color="#666666", transform=axes[0].get_xaxis_transform())
    plt.show()


def plot_grids(survive: dict[str, t.Tensor], silent: t.Tensor, margins: t.Tensor, scales: list[float], bands: list[tuple[float, float]]):
    """Photos (rows, sorted by margin) x scales (columns), once per attack; the predicted band is drawn in black."""
    order = margins.argsort()
    ranked = margins[order]
    n, k = len(order), len(scales)
    colours = ListedColormap([ORANGE, PALE_BLUE, DEEP_BLUE])
    fig, axes = plt.subplots(1, len(survive), figsize=(5.6 * len(survive), 6.2), constrained_layout=True, sharey=True)
    for ax, (name, grid) in zip(np.atleast_1d(axes), survive.items()):
        state = grid[order].int()
        if name == "many_steps":
            state = state + (grid & silent)[order].int()
        ax.imshow(state.numpy(), aspect="auto", cmap=colours, vmin=0, vmax=2, interpolation="nearest", extent=(0, k, n, 0))
        for j in range(1, k):
            ax.axvline(j, color="white", lw=2)
        for j, (low, high) in enumerate(bands):
            top, bottom = (ranked < low).sum().item(), (ranked <= high).sum().item()
            if top == n:
                continue  # every photo lies below the band
            ax.fill_between([j, j + 1], top, max(bottom, top + 0.8), color="black", alpha=0.85, lw=0)
        ax.set_xticks(np.arange(k) + 0.5, [f"x{s:g}" for s in scales])
        ax.set(xlabel="scale put in front of the softmax", title=f"{name}: {grid[:, 0].sum()} to {grid[:, -1].sum()} of {n} photos survive")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    rows = np.linspace(0, n - 1, 7).round().astype(int)
    first = np.atleast_1d(axes)[0]
    first.set_yticks(rows + 0.5, [f"{ranked[r]:.1f}" for r in rows])
    first.set_ylabel("photos, sorted by margin on plain CLIP (points)")
    handles = [
        Patch(color=ORANGE, label="fooled"),
        Patch(color=PALE_BLUE, label="survives"),
        Patch(color=DEEP_BLUE, label="survives, and its gradient is exactly 0"),
        Patch(color="black", label="your predicted edge"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=9.5)
    fig.suptitle("Which photos survive an attack at 1/255?", fontsize=12)
    plt.show()


def show_pixels(pictures: list[t.Tensor], titles: list[str], credit: str, title: str):
    """A row of images given as pixel values (values outside 0..1 are clipped for display only)."""
    fig, axes = plt.subplots(1, len(pictures), figsize=(2.6 * len(pictures), 3.3), constrained_layout=True)
    for ax, pixels, label in zip(axes, pictures, titles):
        _picture(ax, pixels, label)
    fig.suptitle(title, fontsize=11)
    _credit(fig, credit)
    plt.show()


def plot_radii(radii_of_right: t.Tensor, n: int, lengths: dict[str, float]):
    """Share of all n photos with a right answer that is guaranteed up to each length, and the lengths of some changes."""
    radii = radii_of_right.cpu()
    x = np.linspace(0, max(lengths.values()) * 1.12, 500)
    y = [100 * (radii >= r).sum().item() / n for r in x]
    fig, ax = plt.subplots(figsize=(8.0, 4.0), constrained_layout=True)
    ax.fill_between(x, y, color=PALE_BLUE, alpha=0.6, lw=0)
    ax.plot(x, y, color=BLUE, lw=2)
    for (name, length), height in zip(lengths.items(), (92, 80, 92)):
        ax.axvline(length, color=ORANGE, lw=1.5, ls="--")
        ax.annotate(name, (length, height), xytext=(5, 0), textcoords="offset points", fontsize=9, color=INK, va="center")
    ax.set(xlabel="length of the change (Euclidean)", ylabel=f"right answer, guaranteed (% of {n} photos)", ylim=(0, 100), xlim=(0, x[-1] * 1.12))
    ax.set_title("How far the promise reaches, and how long some changes are")
    _tidy(ax)
    plt.show()


def plot_promise(kept: dict[str, list[t.Tensor]], sizes: list[float], proven_up_to: float):
    """Share of answers that stay the same against the size of the change; the proven zone is shaded."""
    n = len(next(iter(kept.values()))[0])
    fig, ax = plt.subplots(figsize=(8.0, 4.2), constrained_layout=True)
    left, right = sizes[0] / 1.35, sizes[-1] * 1.35
    ax.axvspan(left, proven_up_to, color=AQUA, alpha=0.14, lw=0)
    for (name, values), colour, marker in zip(kept.items(), (ORANGE, BLUE), ("o", "s")):
        shares = [100 * v.float().mean().item() for v in values]
        ax.plot(sizes, shares, color=colour, marker=marker, lw=2, ms=7, markeredgecolor="white", label=name)
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{s:g}" for s in sizes])
    ax.minorticks_off()
    ax.text(left * 1.06, 6, "proven for the vote,\nwhatever the attack", fontsize=9, color=INK)
    ax.text(proven_up_to * 1.06, 6, "no proof here,\nonly the attacks we ran", fontsize=9, color=INK)
    ax.set(xlim=(left, right), ylim=(-3, 104), xlabel="largest change per pixel value, in steps of 1/255", ylabel=f"answer unchanged (% of {n} photos)")
    ax.set_title("Attacking plain CLIP and the vote on the same photos")
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.0, 0.5))
    _tidy(ax)
    plt.show()


def plot_quiz_runs(values: dict[str, float], edges: dict[str, list[float]], reference: dict[str, list[tuple[str, float]]], unit: str):
    """One panel per interval question: grey lines are the edges, the orange dot is this run, diamonds are lesson numbers."""
    fig, axes = plt.subplots(1, len(values), figsize=(3.9 * len(values), 2.7), constrained_layout=True)
    for ax, (name, value) in zip(np.atleast_1d(axes), values.items()):
        cut = edges[name]
        right = max(cut[-1] * 1.35, value * 1.1, *[v * 1.1 for _, v in reference.get(name, [])])
        bounds = [0, *cut, right]
        for edge in cut:
            ax.axvline(edge, color="#c2c2c2", lw=0.8)
        for i in range(5):
            ax.text((bounds[i] + bounds[i + 1]) / 2, 0.88, "abcde"[i], ha="center", color="#666666", fontsize=10)
        for label, ref in reference.get(name, []):
            ax.plot([ref], [0.3], "D", color=GREY, ms=7)
            ax.annotate(label, (ref, 0.3), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8, color="#666666")
        ax.plot([value], [0.6], "o", color=ORANGE, ms=10)
        ax.set(title=f"{name}: {value:g} ({'abcde'[sum(value >= e for e in cut)]})", xlim=(0, right), ylim=(0, 1), yticks=[], xlabel=unit)
        ax.spines[["top", "right", "left"]].set_visible(False)
    plt.show()
