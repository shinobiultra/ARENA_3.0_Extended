"""Loading and plotting helpers for [12.8] Adversarial Images.

Nothing in here is part of the method you're learning: it reads the photos, loads CLIP, runs your functions in batches
and draws pictures. The attacks, the controls, the votes and the guarantee all live in the notebook.
"""

import copy
import http.client
import json
import textwrap
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

SECTION_DIR = Path(__file__).parent
DATA_DIR = SECTION_DIR.parent / "data"  # shared by the chapter's lessons (not committed)

# ---------------------------------------------------------------------------------------------------------------------
# The photos
# ---------------------------------------------------------------------------------------------------------------------

COCO_IMAGE_URL = "http://images.cocodataset.org/val2017/{}"
DOWNLOAD_TIMEOUT = 20  # seconds; without it, one dead connection would block the lesson forever
SHOWN_IDS = {113051, 104619, 29393, 64495, 249025, 183500}  # the photos in the lesson's pictures


def _fetch(name: str, folder: Path = DATA_DIR / "coco_val2017") -> Path:
    """The file of one COCO photo, downloaded once."""
    path = folder / name
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".gitignore").write_text("*\n")
    partial = path.with_suffix(".part")
    for attempt in range(4):
        try:
            partial.write_bytes(urllib.request.urlopen(COCO_IMAGE_URL.format(name), timeout=DOWNLOAD_TIMEOUT).read())
            partial.rename(path)
            return path
        except (OSError, http.client.HTTPException):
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
    than a third of its area; at most 6 photos per category. `photos.json` lists them. `every=3` keeps every third one,
    and always the six that the lesson's pictures show.
    """
    listing = json.loads((SECTION_DIR / "photos.json").read_text(encoding="utf-8"))
    rows, names = [row for i, row in enumerate(listing["photos"]) if i % every == 0 or row["id"] in SHOWN_IDS], listing["names"]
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


@t.no_grad()
def states_of(clip: ImageModel, images: t.Tensor, batch_size: int = 32) -> t.Tensor:
    """
    What CLIP's 50 tokens hold on their way through its 12 blocks, shape (13, n, 50, 768), on the CPU to save GPU memory.

    `states[0]` goes into the first block and `states[k]` comes out of block k. Token 0 is the class token, which becomes
    the image embedding at the end; tokens 1 to 49 are the patches of 32 x 32 pixels.
    """
    tower, parts = clip.model.vision_model, []
    for batch in images.split(batch_size):
        states = [tower.pre_layrnorm(tower.embeddings((batch - clip.mean) / clip.std))]
        for block in tower.encoder.layers:
            out = block(states[-1], attention_mask=None)
            states.append(out[0] if isinstance(out, tuple) else out)
        parts.append(t.stack(states).cpu())
    return t.cat(parts, 1)


@t.no_grad()
def scores_from(clip: ImageModel, states: t.Tensor, block: int, batch_size: int = 64) -> t.Tensor:
    """The scores for the 80 names when CLIP goes on from `states`, shape (n, 50, 768), as if they had come out of `block`."""
    tower, parts = clip.model.vision_model, []
    for h in states.split(batch_size):
        h = h.to(clip.text_emb.device)
        for layer in tower.encoder.layers[block:]:
            out = layer(h, attention_mask=None)
            h = out[0] if isinstance(out, tuple) else out
        embedding = clip.model.visual_projection(tower.post_layernorm(h[:, 0]))
        parts.append(clip.scale * F.normalize(embedding, dim=-1) @ clip.text_emb.T)
    return t.cat(parts)


def ratio_text(a: t.Tensor, b: t.Tensor, draws: int = 4000) -> str:
    """The geometric mean of a / b over photos, with a 95% interval, from drawing the photos again with replacement."""
    logs = np.log((a / b).cpu().double().numpy())
    again = logs[np.random.default_rng(0).integers(0, len(logs), (draws, len(logs)))].mean(1)
    low, high = np.exp(np.quantile(again, [0.025, 0.975]))
    return f"{np.exp(logs.mean()):.2f} [{low:.2f}, {high:.2f}]"


@contextmanager
def in_format(clip: ImageModel, dtype: t.dtype) -> Iterator[ImageModel]:
    """`with in_format(clip, t.bfloat16) as model:` gives a copy of the model that calculates in another number format."""
    model = copy.deepcopy(clip.model).to(dtype)
    # On many processors PyTorch's fast library (oneDNN) has no gradients in bfloat16. There we use the plain code, only inside the `with` block
    plain_code = dtype == t.bfloat16 and clip.text_emb.device.type == "cpu"
    before = t.backends.mkldnn.set_flags(False) if plain_code else ()  # all of oneDNN's settings, because this call changes more than one
    try:
        yield ImageModel(model, clip.text_emb.to(dtype), clip.scale, clip.mean.to(dtype), clip.std.to(dtype))
    finally:
        if plain_code:
            t.backends.mkldnn.set_flags(*before)


def in_batches(attack: Callable, scores_fn: Callable, images: t.Tensor, labels: t.Tensor, eps: float, batch_size: int = 32, **kwargs) -> t.Tensor:
    """`attack(scores_fn, images, labels, eps, **kwargs)`, a few photos at a time, so that it fits on a small GPU."""
    parts = []
    for i in range(0, len(images), batch_size):
        here = {k: v[i : i + batch_size] if isinstance(v, t.Tensor) else v for k, v in kwargs.items()}
        parts.append(attack(scores_fn, images[i : i + batch_size], labels[i : i + batch_size], eps, **here))
    return t.cat(parts)


def check_limit(photos: t.Tensor, eps: float, *attacked: t.Tensor):
    """Stops if one of the attacked copies isn't an image, or has a value more than `eps` away from its photo."""
    for copies in attacked:
        assert copies.shape == photos.shape and copies.min() >= 0 and copies.max() <= 1, "Every copy must have the photo's shape and values between 0 and 1"
        far = (copies - photos).abs().max().item()
        assert far <= eps + 1e-6, f"A value moved by {far * 255:.2f}/255, and only {eps * 255:.2f}/255 is allowed here"


@t.no_grad()
def scores_of(scores_fn: Callable, images: t.Tensor, batch_size: int = 64) -> t.Tensor:
    """`scores_fn(images)`, a few photos at a time and without gradients."""
    return t.cat([scores_fn(batch) for batch in images.split(batch_size)])


def check_f(scores_fn: Callable, images: t.Tensor, labels: t.Tensor, batch_size: int = 32) -> t.Tensor:
    """Check F of Part 2, one True or False per image: does the gradient of the cross-entropy say nothing at all there?"""
    says_nothing = []
    for x, y in zip(images.split(batch_size), labels.split(batch_size)):
        x = x.detach().clone().requires_grad_()
        (slope,) = t.autograd.grad(F.cross_entropy(scores_fn(x), y, reduction="sum"), x)
        says_nothing.append(slope.abs().amax((1, 2, 3)) == 0)
    return t.cat(says_nothing)


def margin_gradient(scores_fn: Callable, images: t.Tensor, labels: t.Tensor) -> t.Tensor:
    """The g of the straight-line formula: how fast the margin rises when each pixel value rises."""
    images = images.detach().clone().requires_grad_()
    scores = scores_fn(images)
    right = scores.gather(1, labels[:, None])[:, 0]
    best_other = scores.scatter(1, labels[:, None], -t.inf).amax(1)
    return t.autograd.grad((right - best_other).sum(), images)[0]


def gradient_similarity(scores_fn: Callable, images: t.Tensor, changed: t.Tensor, labels: t.Tensor, batch_size: int = 32) -> t.Tensor:
    """For each photo: the cosine between the margin's gradient at the photo and at its changed copy, shape (n,)."""
    rows = []
    for x, z, y in zip(images.split(batch_size), changed.split(batch_size), labels.split(batch_size)):
        before, after = margin_gradient(scores_fn, x, y).flatten(1), margin_gradient(scores_fn, z, y).flatten(1)
        rows.append(F.cosine_similarity(before, after))
    return t.cat(rows)


def still_right(scores_fn: Callable, images: t.Tensor, labels: t.Tensor, batch_size: int = 64) -> t.Tensor:
    """For each photo: is the highest score still the right name's? Boolean, shape (n,)."""
    return scores_of(scores_fn, images, batch_size).argmax(-1) == labels


def interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """The exact (Clopper-Pearson) two-sided interval for a share, when k of n photos had the property."""
    from scipy.stats import beta

    tail = (1 - level) / 2
    return (float(beta.ppf(tail, k, n - k + 1)) if k else 0.0, float(beta.ppf(1 - tail, k + 1, n - k)) if k < n else 1.0)


def count_text(right: t.Tensor, short: bool = False) -> str:
    """'56 of 92 (61%, interval 50% to 71%)', or in short '56 of 92 [50%, 71%]'; the intervals are at 95%."""
    k, n = int(right.sum()), len(right)
    low, high = interval(k, n)
    if short:
        return f"{k:>2} of {n} [{low:.0%}, {high:.0%}]"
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


def show_twice(photos: Photos, i: int, changed: t.Tensor):
    """One photo and its changed copy, side by side, without any answer."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), constrained_layout=True)
    _picture(axes[0], photos.pixels[i], "a photo")
    _picture(axes[1], changed, "every pixel moved by at most one step")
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
    ax.text(len(own), own[-1].item(), "  the line's\n  best step", va="center", color=INK, fontsize=9)
    ax.text(len(own), coin[-1].item(), "  signs from\n  coin flips", va="center", color=INK, fontsize=9)
    ax.text(0, lead, " CLIP's margin on this photo", va="bottom", color=INK, fontsize=9)
    ax.set(xlabel="pixel values added up so far", ylabel="predicted loss of margin (points of score)", title=title, xlim=(0, len(own) * 1.16))
    ax.set_xticks([0, 50_000, 100_000, len(own)], ["0", "50,000", "100,000", f"{len(own):,}"])
    _tidy(ax)
    plt.show()


def plot_size_curves(curves: dict[str, list[float]], sizes: list[float], n: int, title: str, styles: dict[str, dict] | None = None):
    """Share of photos still named right against the size of the change (in units of 1/255), one line per kind of change."""
    colours = iter([ORANGE, GREY, AQUA, VIOLET, BLUE])
    markers = iter([("o", 6), ("s", 11), ("^", 8), ("D", 5), ("v", 6)])  # sizes differ so that lines on top of each other stay visible
    fig, ax = plt.subplots(figsize=(8.0, 4.3), constrained_layout=True)
    for name, values in curves.items():
        marker, size = next(markers)
        style = {"color": next(colours), "marker": marker, "lw": 2, "ms": size, **(styles or {}).get(name, {})}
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
        ax.annotate(f"start: {abs(float(values[0])):.3g}", (0, values[0]), xytext=(10, 10), textcoords="offset points", fontsize=9, color=INK)
        ax.margins(y=0.13)
        _tidy(ax)
    axes[0].axhline(0, color=INK, lw=0.8)
    axes[0].set_ylabel("points of CLIP's score")
    axes[1].set_ylabel("cross-entropy")
    if crossing is not None:
        axes[0].text((1 + crossing) / 2, 0.97, "wrong\nname", ha="center", va="top", fontsize=9, color="#666666", transform=axes[0].get_xaxis_transform())
    plt.show()


def plot_grids(survive: dict[str, t.Tensor], silent: t.Tensor, margins: t.Tensor, scales: list[float], edge_band: Callable):
    """One bar per photo (as high as its margin) at each scale, once per attack; the predicted band is a curve in the first panel."""
    m, n, top = margins.numpy(), len(margins), 1.16 * margins.max().item()
    s = np.geomspace(scales[0] / 1.35, scales[-1] * 1.35, 400)
    half = 10 ** (0.4 * np.diff(np.log10(scales)).min())  # half the width of a bar, as a factor
    fig, axes = plt.subplots(1, len(survive), figsize=(5.7 * len(survive), 5.4), constrained_layout=True, sharey=True, squeeze=False)
    for column, (ax, (name, grid)) in enumerate(zip(axes[0], survive.items())):
        for j, scale in enumerate(scales):
            alive = grid[:, j].numpy()
            mute = alive & silent[:, j].numpy() if column == 0 else np.zeros(n, bool)
            for photos, colour in ((~alive, ORANGE), (alive & ~mute, PALE_BLUE), (mute, DEEP_BLUE)):
                ax.hlines(m[photos], scale / half, scale * half, color=colour, lw=2.6)
        if column == 0:
            low, high = np.array([edge_band(float(v)) for v in s]).T
            ax.fill_between(s, low, high, color="#d9d9d9", lw=0, zorder=0)
            rim = [patheffects.Stroke(linewidth=3, foreground="white"), patheffects.Normal()]  # to see the curve on every colour
            for edge in (low, high):
                ax.plot(s, edge, color="black", lw=1.3, zorder=4, path_effects=rim)
            y = 0.945 * top
            arrow = {"arrowstyle": "->", "color": INK, "lw": 1.2}
            ax.annotate("the edge you predicted", (np.interp(-y, -low, s), y), xytext=(-26, 0), textcoords="offset points", fontsize=10, color=INK, ha="right", va="center", arrowprops=arrow)
        ax.set_xscale("log")
        ax.set_xticks(scales, [f"x{v:g}" for v in scales])
        ax.minorticks_off()
        counts = grid.sum(0).tolist()
        span = f"{counts[0]} of {n} survive, at every scale" if len(set(counts)) == 1 else f"{min(counts)} to {max(counts)} of {n} survive"
        ax.set(xlim=(s[0], s[-1]), ylim=(0, top), xlabel="scale in front of the softmax", title=f"{name}: {span}")
        _tidy(ax)
        ax.grid(False)
        ax.tick_params(axis="x", length=0)
    axes[0, 0].set_ylabel("the photo's margin on plain CLIP (points)")
    colours = {"fooled": ORANGE, "survives": PALE_BLUE, "survives, and its gradient is exactly 0": DEEP_BLUE}
    handles = [Line2D([], [], color=colour, lw=4, label=label) for label, colour in colours.items()]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=9.5)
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
    y = [100 * (radii > r).sum().item() / n for r in x]
    fig, ax = plt.subplots(figsize=(8.0, 4.0), constrained_layout=True)
    ax.fill_between(x, y, color=PALE_BLUE, alpha=0.6, lw=0)
    ax.plot(x, y, color=BLUE, lw=2)
    for (name, length), side, height in zip(lengths.items(), ("left", "right", "left"), (92, 82, 92)):  # neighbours on lines of their own
        ax.axvline(length, color=ORANGE, lw=1.5, ls="--")
        ax.annotate(name, (length, height), xytext=(5 if side == "left" else -5, 0), textcoords="offset points", fontsize=9, color=INK, va="center", ha=side)
    ax.set(xlabel="length of the change (Euclidean)", ylabel=f"right answer, guaranteed (% of {n} photos)", ylim=(0, 100), xlim=(0, x[-1] * 1.12))
    ax.set_title("How far the promise reaches, and how long some changes are")
    _tidy(ax)
    plt.show()


def plot_promise(kept: dict[str, list[t.Tensor]], sizes: list[float], proven_up_to: float):
    """Share of answers that stay the same against the size of the change; the proven zone is shaded."""
    n = len(next(iter(kept.values()))[0])
    fig, ax = plt.subplots(figsize=(8.0, 4.2), constrained_layout=True)
    left, right = min(sizes[0], 0.1) / 1.35, sizes[-1] * 1.35
    ax.axvspan(left, proven_up_to, color=AQUA, alpha=0.14, lw=0)
    for (name, values), colour, marker in zip(kept.items(), (ORANGE, BLUE), ("o", "s")):
        shares = [100 * v.float().mean().item() for v in values]
        ax.plot(sizes, shares, color=colour, marker=marker, lw=2, ms=7, markeredgecolor="white", label=name)
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{s:g}" for s in sizes])
    ax.minorticks_off()
    ax.text(left * 1.06, 6, "proven for the true majority,\nwhatever the attack", fontsize=9, color=INK)
    ax.text(1.12 if 1 in sizes else proven_up_to * 1.06, 8, "no proof here,\nonly the attacks we ran", fontsize=9, color=INK)
    ax.set(xlim=(left, right), ylim=(-3, 104), xlabel="largest change per pixel value, in steps of 1/255", ylabel=f"answer unchanged (% of {n} photos)")
    ax.set_title("Attacking plain CLIP and the vote on the same photos")
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.0, 0.5))
    _tidy(ax)
    plt.show()


def plot_quiz_runs(
    values: dict[str, float], edges: dict[str, list[float]], reference: dict[str, list[tuple[str, float]]], ranking: dict[str, float], units: dict[str, str]
):
    """One panel per interval question (grey lines: edges, if there are any; orange dot: this run; diamonds: numbers from the lesson), and bars for the ranking."""
    fig, axes = plt.subplots(1, len(values) + 1, figsize=(3.1 * (len(values) + 1), 2.7), constrained_layout=True)
    for ax, (name, value) in zip(axes, values.items()):
        cut = edges.get(name, [])
        right = max(1, *[c * 1.25 for c in cut[-1:]], value * 1.1, *[v * 1.1 for _, v in reference.get(name, [])])
        bounds = [0, *cut, right]
        for edge in cut:
            ax.axvline(edge, color="#c2c2c2", lw=0.8)
        for i in range(5 if cut else 0):
            ax.text((bounds[i] + bounds[i + 1]) / 2, 0.88, "abcde"[i], ha="center", color="#666666", fontsize=10)
        for label, ref in reference.get(name, []):
            ax.plot([ref], [0.3], "D", color=GREY, ms=7, clip_on=False)
            side = "left" if ref < 0.2 * right else "right" if ref > 0.8 * right else "center"
            ax.annotate(label, (ref, 0.3), xytext=(0, -15), textcoords="offset points", ha=side, fontsize=8, color="#666666")
        ax.plot([value], [0.6], "o", color=ORANGE, ms=10, clip_on=False)
        answer = f" ({'abcde'[sum(value >= e for e in cut)]})" if cut else ""
        ax.set(title=f"{name}: {value:g}{answer}", xlim=(0, right), ylim=(0, 1), yticks=[], xlabel=units[name])
        ax.spines[["top", "right", "left"]].set_visible(False)
    ax = axes[-1]
    bars = ax.bar(list(ranking), list(ranking.values()), color=ORANGE, width=0.55)
    ax.bar_label(bars, fontsize=9, color=INK)
    ax.set(title="Q5", ylabel="photos with a gradient of 0")
    ax.tick_params(axis="x", labelsize=8)
    ax.margins(y=0.15)
    _tidy(ax)
    plt.show()

def plot_change_by_block(changes: dict[str, t.Tensor], title: str):
    """Size of the change in the patches after every block; each value has shape (13, n photos). Bands: 95%, photos drawn again."""
    fig, ax = plt.subplots(figsize=(8.0, 4.0), constrained_layout=True)
    colours, markers = {"own change": ORANGE, "another photo's change": VIOLET, "random signs": GREY}, iter("oDs")
    for name, values in changes.items():
        v = values.cpu().numpy()
        pick = np.random.default_rng(0).integers(0, v.shape[1], (2000, v.shape[1]))
        low, high = np.quantile(v[:, pick].mean(-1), [0.025, 0.975], axis=1)
        ax.fill_between(range(len(v)), low, high, color=colours[name], alpha=0.18, lw=0)
        ax.plot(v.mean(1), color=colours[name], marker=next(markers), lw=2, ms=6, markeredgecolor="white", label=name)
    ax.set_xticks(range(13), ["in", *map(str, range(1, 13))])
    ax.set(xlabel="after block", ylabel="size of the change in the patches\n(share of the clean state's length)", ylim=(0, None), title=title)
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.0, 0.5))
    _tidy(ax)
    plt.show()
