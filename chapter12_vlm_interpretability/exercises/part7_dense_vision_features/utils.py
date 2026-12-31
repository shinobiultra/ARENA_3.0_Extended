"""Loading and plotting helpers for [12.7] Dense Vision Features: DINO and SAM.

Nothing in here is part of the method you're learning. It downloads the COCO photos and the three checkpoints, turns
photos into tensors, runs SAM's prompt encoder and mask decoder on image embeddings you hand it, and draws pictures. The
patch features, the PCA, the matching, the warps, the outlier probes and the embedding replacement all live in the
notebook.
"""

import collections
import http.client
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from PIL import Image, ImageDraw

SECTION_DIR = Path(__file__).parent
DATA_DIR = SECTION_DIR.parent / "data"  # shared by the chapter's lessons (not committed)

DINO_SMALL = {"name": "facebook/dinov2-small", "revision": "ed25f3a31f01632728cabb09d1542f84ab7b0056"}
DINO_BASE = {"name": "facebook/dinov2-base", "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415"}
DINO_BASE_REG = {"name": "facebook/dinov2-with-registers-base", "revision": "a1d738ccfa7ae170945f210395d99dde8adb1805"}
SAM_BASE = {"name": "facebook/sam-vit-base", "revision": "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f"}

IMAGE_SIZE = 448  # the photos are stored at 448 x 448; DINOv2 reads them at 224 (a 16 x 16 grid of 14-pixel patches)
DINO_SIZE = 224
GRID = 16


def _data_dir(*parts: str) -> Path:
    """A folder inside DATA_DIR, which keeps itself out of git."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / ".gitignore").write_text("*\n")
    folder = DATA_DIR.joinpath(*parts)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# ---------------------------------------------------------------------------------------------------------------------
# The COCO photos (the chapter's shared subset), with the dominant object's mask
# ---------------------------------------------------------------------------------------------------------------------

# The same pinned annotation file and image server as [12.2]; the photos land in the same shared folder.
COCO_ANNOTATIONS = {
    "repo_id": "pcuenq/coco2017-instances",
    "filename": "instances_val2017.json",
    "revision": "0d2b1478a7c692d6227612841b28512da3def874",
}
COCO_IMAGE_URL = "http://images.cocodataset.org/val2017/{}"


@dataclass
class Coco:
    """
    The chapter's 1,000 COCO val2017 photos.

    - `images[i]`: photo i, squashed (not cropped) to 448 x 448;
    - `labels[i]`: the name of its dominant object (it covers at least 10% of the photo);
    - `masks[i]`: that object's mask, a boolean array of shape (448, 448);
    - `clean[i]`: a boolean 16 x 16 grid, true for the DINOv2 patches without a single pixel of any object of the photo's
      class (not only of the biggest one: a second aeroplane counts too);
    - `class_names`: all 80 COCO categories, and `class_ids[i]` indexes into them;
    - `splits`: "fit" (600 photos: where we fit PCA and probes), "test" (400: every number we report).
    """

    images: list[Image.Image]
    labels: list[str]
    masks: np.ndarray
    clean: np.ndarray
    class_names: list[str]
    class_ids: np.ndarray
    image_ids: list[int]
    splits: dict[str, np.ndarray] = field(default_factory=dict)

    def by_label(self, label: str, split: str = "test") -> list[int]:
        return [int(i) for i in self.splits[split] if self.labels[i] == label]


DOWNLOAD_TIMEOUT = 20  # seconds; without it, one dead connection would block the lesson forever


def _download(rows: list[dict], folder: Path) -> list[Path]:
    def fetch(row: dict) -> Path:
        path = folder / row["file_name"]
        for attempt in range(5):
            if path.exists():
                return path
            try:
                partial = path.with_suffix(".part")
                partial.write_bytes(urllib.request.urlopen(COCO_IMAGE_URL.format(row["file_name"]), timeout=DOWNLOAD_TIMEOUT).read())
                partial.rename(path)
            except (OSError, http.client.HTTPException):  # no answer, or broken off halfway
                time.sleep(2**attempt)
        if not path.exists():
            raise RuntimeError(f"Could not download {row['file_name']}")
        return path

    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(fetch, rows))


def _polygon_mask(polygons: list[list[float]], size: tuple[int, int], out: int) -> np.ndarray:
    """Rasterise COCO polygons (in a photo of `size` = (width, height)) onto an out x out grid."""
    canvas = Image.new("L", (out, out), 0)
    draw = ImageDraw.Draw(canvas)
    sx, sy = out / size[0], out / size[1]
    for poly in polygons:
        xy = [(x * sx, y * sy) for x, y in zip(poly[0::2], poly[1::2])]
        if len(xy) >= 3:
            draw.polygon(xy, fill=1)
    return np.asarray(canvas, dtype=bool)


def _outlines(ann: dict) -> list[list[float]]:
    """An annotation's polygons; COCO stores a crowd without them, so a crowd counts with its whole box."""
    if ann["iscrowd"]:
        x, y, w, h = ann["bbox"]
        return [[x, y, x + w, y, x + w, y + h, x, y + h]]
    return ann["segmentation"]


def load_coco(n: int = 1000, seed: int = 0) -> Coco:
    """
    Download (once, about 170 MB, shared with the rest of this chapter) and load the chapter's COCO photos.

    The photos are [12.2]'s rule: the largest annotated object is not a crowd, covers at least 10% of the photo and
    shares it with no other category's object larger than 5%; at most 40 photos per category; the first `n` in
    image-id order.
    """
    from huggingface_hub import hf_hub_download

    data = json.loads(Path(hf_hub_download(repo_type="dataset", **COCO_ANNOTATIONS)).read_text())
    names = {c["id"]: c["name"] for c in data["categories"]}
    info = {im["id"]: im for im in data["images"]}
    by_image = collections.defaultdict(list)
    for ann in data["annotations"]:
        by_image[ann["image_id"]].append(ann)

    rows, per_class = [], collections.Counter()
    for image_id in sorted(by_image):
        anns, im = by_image[image_id], info[image_id]
        area = im["width"] * im["height"]
        biggest = max(anns, key=lambda a: a["area"])
        if biggest["iscrowd"]:
            continue
        other = max([a["area"] for a in anns if a["category_id"] != biggest["category_id"]] or [0]) / area
        name = names[biggest["category_id"]]
        if biggest["area"] / area >= 0.1 and other < 0.05 and per_class[name] < 40:
            per_class[name] += 1
            rows.append({"image_id": image_id, "file_name": im["file_name"], "label": name,
                         "polygons": biggest["segmentation"], "size": (im["width"], im["height"]),
                         "same_class": [p for a in anns if a["category_id"] == biggest["category_id"] for p in _outlines(a)]})
    rows = rows[:n]
    paths = _download(rows, _data_dir("coco_val2017"))

    class_names = [names[k] for k in sorted(names)]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    cut = int(0.6 * len(rows))
    return Coco(
        images=[Image.open(p).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC) for p in paths],
        labels=[r["label"] for r in rows],
        masks=np.stack([_polygon_mask(r["polygons"], r["size"], IMAGE_SIZE) for r in rows]),
        clean=np.stack([~mask_to_grid(_polygon_mask(r["same_class"], r["size"], IMAGE_SIZE), GRID, 1e-9) for r in rows]),
        class_names=class_names,
        class_ids=np.array([class_names.index(r["label"]) for r in rows]),
        image_ids=[r["image_id"] for r in rows],
        splits={"fit": np.sort(order[:cut]), "test": np.sort(order[cut:])},
    )


# ---------------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------------

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_pixels(images: Sequence[Image.Image], size: int = DINO_SIZE) -> t.Tensor:
    """Photos -> a normalised (batch, 3, size, size) float tensor, the way DINOv2 reads them."""
    x = t.stack([t.from_numpy(np.asarray(im.resize((size, size), Image.BICUBIC))).permute(2, 0, 1) for im in images])
    mean = t.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = t.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x.float() / 255 - mean) / std


def to_picture(pixels: t.Tensor) -> np.ndarray:
    """A normalised (3, h, w) tensor -> a (448, 448, 3) picture with values from 0 to 1."""
    x = pixels.cpu() * t.tensor(IMAGENET_STD).view(3, 1, 1) + t.tensor(IMAGENET_MEAN).view(3, 1, 1)
    return F.interpolate(x[None], size=(IMAGE_SIZE, IMAGE_SIZE), mode="nearest")[0].clamp(0, 1).permute(1, 2, 0).numpy()


def load_dino(spec: dict, device, trained: bool = True):
    """A DINOv2 checkpoint (or, with `trained=False`, the same architecture at random initialisation)."""
    from transformers import AutoConfig, AutoModel

    kwargs = {"revision": spec["revision"]} if spec["revision"] else {}
    if trained:
        model = AutoModel.from_pretrained(spec["name"], **kwargs)
    else:
        t.manual_seed(0)
        model = AutoModel.from_config(AutoConfig.from_pretrained(spec["name"], **kwargs))
    return model.to(device).eval().requires_grad_(False)


class SAM:
    """
    SAM (ViT-B) split in two, so you can edit what lies between: `embed` runs the image encoder once per photo, and
    `decode` runs the prompt encoder and mask decoder on image embeddings you pass in.
    """

    def __init__(self, device):
        from transformers import SamModel, SamProcessor

        kwargs = {"revision": SAM_BASE["revision"]} if SAM_BASE["revision"] else {}
        self.model = SamModel.from_pretrained(SAM_BASE["name"], **kwargs).to(device).eval().requires_grad_(False)
        self.processor = SamProcessor.from_pretrained(SAM_BASE["name"], **kwargs)
        self.device = device

    @t.no_grad()
    def embed(self, images: Sequence[Image.Image], batch_size: int = 1) -> t.Tensor:
        """Image embeddings, (n, 256, 64, 64): SAM's image encoder output, one 256-vector per 16 x 16 pixel block."""
        out = []
        for i in range(0, len(images), batch_size):
            pixels = self.processor(images=list(images[i : i + batch_size]), return_tensors="pt")["pixel_values"]
            out.append(self.model.get_image_embeddings(pixels.to(self.device)).cpu())
        return t.cat(out)

    @t.no_grad()
    def decode(self, embeddings: t.Tensor, points: Sequence[tuple[float, float]], batch_size: int = 16):
        """
        Prompt each embedding with one foreground point (x, y), in the 448 x 448 photo's pixels. A single click is
        ambiguous (the part? the whole object?), so SAM returns three masks and its own score for each: mask logits
        (n, 3, 256, 256) at the decoder's own resolution, and scores (n, 3).
        """
        masks, scores = [], []
        scale = 1024 / IMAGE_SIZE
        for i in range(0, len(embeddings), batch_size):
            emb = embeddings[i : i + batch_size].to(self.device)
            pts = t.tensor([[[[x * scale, y * scale]]] for x, y in points[i : i + batch_size]], dtype=t.float32)
            labels = t.ones(len(emb), 1, 1, dtype=t.long)
            res = self.model(image_embeddings=emb, input_points=pts.to(self.device), input_labels=labels.to(self.device),
                             multimask_output=True)
            masks.append(res.pred_masks[:, 0].cpu())
            scores.append(res.iou_scores[:, 0].cpu())
        return t.cat(masks), t.cat(scores)


def mask_to_grid(mask: np.ndarray, grid: int = GRID, min_cover: float = 0.5) -> np.ndarray:
    """A pixel mask (H, W) -> a (grid, grid) boolean grid of the cells it covers by at least `min_cover`."""
    h, w = mask.shape
    cells = mask.reshape(grid, h // grid, grid, w // grid).mean((1, 3))
    return cells >= min_cover


# ---------------------------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------------------------


def show_grid(rows: Sequence[Sequence[np.ndarray]], titles: Sequence[str], row_labels: Sequence[str] | None = None,
              suptitle: str | None = None, scale: float = 2.0):
    """A table of images: one row per entry of `rows`, one column per title."""
    fig, axes = plt.subplots(len(rows), len(titles), figsize=(scale * len(titles), scale * len(rows) + 0.5),
                             squeeze=False)
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=9)
            if c == 0 and row_labels is not None:
                ax.set_ylabel(row_labels[r], fontsize=9)
    if suptitle:
        fig.suptitle(suptitle)
    plt.tight_layout()
    plt.show()


def pixel_patches(pixels: t.Tensor, patch: int = 14) -> t.Tensor:
    """A control that uses no model: each patch of the photo, flattened to 3 * patch * patch numbers, (b, grid, grid, 588)."""
    b, c, h, w = pixels.shape
    x = pixels.reshape(b, c, h // patch, patch, w // patch, patch)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(b, h // patch, w // patch, c * patch * patch)


def register_features(model, pixels: t.Tensor) -> t.Tensor:
    """The register tokens of a DINOv2-with-registers model, before its final norm: (batch, n_registers, d)."""
    n = model.config.num_register_tokens
    return model(pixel_values=pixels, output_hidden_states=True).hidden_states[-1][:, 1 : 1 + n]


def pca_rgb(proj: t.Tensor, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    """Stretch three PCA components, (..., 3), to the range 0..1 with one pair of percentile limits per component."""
    x = proj.reshape(-1, 3).float().numpy()
    lo, hi = np.percentile(x, low, axis=0), np.percentile(x, high, axis=0)
    return np.clip((proj.float().numpy() - lo) / (hi - lo + 1e-8), 0, 1)


def _upsampled(grid: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    return np.kron(grid, np.ones((size // grid.shape[0], size // grid.shape[1])))


def show_matches(img_a: Image.Image, img_b: Image.Image, src: t.Tensor, dst: t.Tensor, grid: int = GRID, max_lines: int = 40,
                 title: str = ""):
    """Two photos side by side, with a line from each matched cell of A to its partner in B."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.imshow(np.concatenate([np.asarray(img_a), np.asarray(img_b)], axis=1))
    cell = IMAGE_SIZE / grid
    order = np.random.default_rng(0).permutation(len(src))[:max_lines]
    for k in order:
        ra, ca = divmod(int(src[k]), grid)
        rb, cb = divmod(int(dst[k]), grid)
        ax.plot([(ca + 0.5) * cell, IMAGE_SIZE + (cb + 0.5) * cell], [(ra + 0.5) * cell, (rb + 0.5) * cell], lw=0.8,
                color=plt.cm.hsv(ra / grid), marker="o", ms=2)
    ax.set_title(title)
    ax.axis("off")
    plt.tight_layout()
    plt.show()


def show_query(img_a: Image.Image, img_b: Image.Image, cell: tuple[int, int], sims: t.Tensor, grid: int = GRID):
    """Photo A with one patch outlined, and photo B with the cosine similarity of every patch to it as a heat map."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    size = IMAGE_SIZE / grid
    axes[0].imshow(img_a)
    axes[0].add_patch(plt.Rectangle((cell[1] * size, cell[0] * size), size, size, fill=False, ec="red", lw=2))
    axes[0].set_title("query patch")
    axes[1].imshow(img_b)
    axes[1].imshow(_upsampled(sims.numpy()), alpha=0.55, cmap="magma", extent=(0, IMAGE_SIZE, IMAGE_SIZE, 0))
    best = int(sims.argmax())
    r, c = divmod(best, grid)
    axes[1].add_patch(plt.Rectangle((c * size, r * size), size, size, fill=False, ec="cyan", lw=2))
    axes[1].set_title("cosine similarity to the query")
    axes[2].imshow(img_b)
    axes[2].set_title("best match (cyan)")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def norm_ratio(tokens: t.Tensor) -> t.Tensor:
    """Each token's norm divided by the median norm of its photo, (b, grid, grid)."""
    norms = tokens.norm(dim=-1)
    return norms / norms.flatten(1).median(1).values.view(-1, 1, 1)


def show_norms(images, raw: dict, outliers: dict, grid_masks: t.Tensor, n_photos: int = 4) -> list[int]:
    """Norm maps (norm / the photo's median norm) for the photos with the most outliers, and a histogram of all of them. Returns those photos."""
    names = list(raw)
    ref = outliers[names[0]]
    order = ref.flatten(1).sum(1).argsort(descending=True)[:n_photos].tolist()
    fig = plt.figure(figsize=(13, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(3, n_photos + 2)
    image_axes = []
    for c, i in enumerate(order):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(images[i])
        ax.set_title(f"photo {i}", fontsize=9)
        ax.axis("off")
        for r, name in enumerate(names, start=1):
            ax = fig.add_subplot(gs[r, c])
            image_axes.append(ax)
            ratio = norm_ratio(raw[name][i : i + 1])[0].numpy()
            im = ax.imshow(ratio, cmap="viridis", vmin=0, vmax=5)
            ys, xs = np.nonzero(outliers[name][i].numpy())
            ax.scatter(xs, ys, s=70, facecolors="none", edgecolors="red", linewidths=1.5)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(name, fontsize=8)
    fig.colorbar(im, ax=image_axes, orientation="horizontal", fraction=0.05, pad=0.03, label="token norm / photo's median norm")
    ax = fig.add_subplot(gs[:, n_photos:])
    for name in names:
        ratio = norm_ratio(raw[name]).flatten().numpy()
        ax.hist(ratio, bins=np.linspace(0, 6, 121), alpha=0.6, label=name, log=True)
    ax.axvline(2.5, color="red", ls="--", label="outlier threshold (2.5)")
    ax.set(xlabel="token norm / photo's median norm", ylabel="number of tokens (log)", title="All 256,000 patch tokens")
    ax.legend(fontsize=8)
    plt.show()
    return order


def show_places(places: t.Tensor):
    """In how many photos each cell of the grid holds an outlier token."""
    fig, ax = plt.subplots(figsize=(5.4, 4.6), constrained_layout=True)
    im = ax.imshow(places.numpy(), cmap="magma")
    for r, c in places.nonzero().tolist():
        if places[r, c] >= 10:
            ax.text(c, r, int(places[r, c]), ha="center", va="center", fontsize=7, color="black" if places[r, c] > 0.6 * places.max() else "white")
    fig.colorbar(im, ax=ax, label="number of photos (of 1,000)")
    ax.set(xlabel="column of the grid", ylabel="row of the grid (0 = top)", title="Where the giants sit, over 1,000 photos",
           xticks=range(0, GRID, 3), yticks=range(0, GRID, 3))
    plt.show()


def plot_budget(twin: dict[int, tuple[float, float, float]], giant: tuple[float, float, float], n_giants: int, twin_small: tuple[float, float, float]):
    """How well the ordinary tokens' probe does with more and more training tokens, against the giants' probe with its few."""
    fig, ax = plt.subplots(figsize=(7.4, 4.4), constrained_layout=True)
    xs, ys = np.array(list(twin)), np.array(list(twin.values()))
    ax.fill_between(xs, ys[:, 1], ys[:, 2], color=TWIN_COLOUR, alpha=0.2, lw=0)
    ax.plot(xs, ys[:, 0], "o-", color=TWIN_COLOUR, label="twin, probe trained on many ordinary tokens\n(best penalty on the test photos)")
    ax.errorbar([n_giants], [twin_small[0]], yerr=[[twin_small[0] - twin_small[1]], [twin_small[2] - twin_small[0]]], fmt="s", color=TWIN_COLOUR, mec="black",
                capsize=3, label="twin, probe trained on twins")
    ax.errorbar([n_giants], [giant[0]], yerr=[[giant[0] - giant[1]], [giant[2] - giant[0]]], fmt="D", color=GIANT_COLOUR, mec="black", ms=8, capsize=3,
                label="giant, probe trained on giants")
    ax.axhline(giant[0], color=GIANT_COLOUR, ls="--", lw=1)
    ax.set(xscale="log", ylim=(0, 1), xlabel="number of training tokens (log scale)", ylabel="share of test photos whose class is named",
           title="Does the twin catch up when its probe gets more examples?")
    ax.legend(fontsize=8, loc="lower right")
    plt.show()


def show_swap(before, after, says: dict[str, tuple[tuple[int, int], str, str]]):
    """A photo before and after an object was pasted into it, with what the giant's and the twin's cell say each time."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.9), constrained_layout=True)
    for k, (ax, image, title) in enumerate(zip(axes, [before, after], ["original photo", "another photo's object pasted in"])):
        ax.imshow(image)
        for (name, (cell, *words)), colour in zip(says.items(), [GIANT_COLOUR, TWIN_COLOUR]):
            _outline(ax, cell, colour)
        ax.set_title(title)
        ax.set_xlabel("\n".join(f"{name}'s cell says: {words[k]}" for name, (_, *words) in says.items()), fontsize=11)
        ax.set(xticks=[], yticks=[])
    plt.show()


GIANT_COLOUR, TWIN_COLOUR = "#ff7f0e", "#17becf"


def _square(image, cell: tuple[int, int]) -> np.ndarray:
    """The pixels of one patch, cut out of a 448 x 448 photo."""
    size = IMAGE_SIZE // GRID
    r, c = cell
    return np.asarray(image)[r * size : (r + 1) * size, c * size : (c + 1) * size]


def _outline(ax, cell: tuple[int, int], colour: str, size: float = IMAGE_SIZE / GRID, offset: float = 0.0, lw: float = 2.5):
    ax.add_patch(plt.Rectangle((cell[1] * size + offset, cell[0] * size + offset), size, size, fill=False, ec=colour, lw=lw))


def show_two_squares(image, cells: dict[str, tuple[int, int]]):
    """A photo with two of its patches outlined, and the two patches cut out and enlarged."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), width_ratios=[1.5, 1, 1], constrained_layout=True)
    axes[0].imshow(image)
    for ax, (name, cell), colour in zip(axes[1:], cells.items(), [GIANT_COLOUR, TWIN_COLOUR]):
        _outline(axes[0], cell, colour)
        ax.imshow(_square(image, cell), interpolation="nearest")
        ax.set_title(name)
        for side in ax.spines.values():
            side.set(color=colour, linewidth=5)
    axes[0].set_title("the photo, and two of its 256 patches")
    for ax in axes:
        ax.set(xticks=[], yticks=[])
    plt.show()


def show_norm_map(image, norms: t.Tensor, cells: dict[str, tuple[int, int]]):
    """A photo next to the length of each patch's token, with the same patches outlined in both."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), constrained_layout=True)
    axes[0].imshow(image)
    im = axes[1].imshow(norms.numpy(), cmap="viridis", vmin=0)
    for (name, cell), colour in zip(cells.items(), [GIANT_COLOUR, TWIN_COLOUR]):
        _outline(axes[0], cell, colour)
        _outline(axes[1], cell, colour, size=1, offset=-0.5)
    axes[0].set_title("photo")
    axes[1].set_title("length (norm) of each patch's token")
    fig.colorbar(im, ax=axes[1])
    for ax in axes:
        ax.set(xticks=[], yticks=[])
    plt.show()


def plot_signature(columns: Sequence[dict], bars: dict[str, tuple[float, float, float]], n_photos: int):
    """
    Left: one column per photo, with its two squares cut out and the class that each square's token says. Each entry of
    `columns` has "image", "title", "truth", "giant" and "twin" (cells), "giant_says" and "twin_says" (class names).
    Right: how often each kind of token is right over all test pairs, as (accuracy, low, high).
    """
    n = len(columns)
    fig = plt.figure(figsize=(2.35 * n + 5.2, 5.9), constrained_layout=True)
    left, right = fig.subfigures(1, 2, width_ratios=[2.35 * n, 5.2])
    axes = left.subplots(3, n, squeeze=False, height_ratios=[1.6, 1, 1])
    for c, col in enumerate(columns):
        axes[0, c].imshow(col["image"])
        axes[0, c].set_title(col["title"], fontsize=9)
        for row, kind, colour in [(1, "giant", GIANT_COLOUR), (2, "twin", TWIN_COLOUR)]:
            _outline(axes[0, c], col[kind], colour)
            ax = axes[row, c]
            ax.imshow(_square(col["image"], col[kind]), interpolation="nearest")
            says = col[f"{kind}_says"]
            right_answer = says == col["truth"]
            ax.set_xlabel(f"says: {says} {'✓' if right_answer else '✗'}", fontsize=10, color="black" if right_answer else "#7f7f7f",
                          fontweight="bold" if right_answer else None)
            for side in ax.spines.values():
                side.set(color=colour, linewidth=4)
    for row, name in enumerate(["photo", "the giant token's square", "its twin's square"]):
        axes[row, 0].set_ylabel(name, fontsize=9)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    ax = right.subplots()
    names = list(bars)
    values = np.array([bars[k][0] for k in names])
    errors = np.array([[bars[k][0] - bars[k][1], bars[k][2] - bars[k][0]] for k in names]).T
    colours = [GIANT_COLOUR if k.startswith("giant") else TWIN_COLOUR if k.startswith("twin") else "#adb5bd" for k in names]
    ax.barh(range(len(names)), values, xerr=errors, color=colours, ecolor="black", capsize=3)
    for i, (v, e) in enumerate(zip(values, errors[1])):
        ax.text(v + e + 0.02, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(len(names)), names, fontsize=9)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="share of photos whose class the probe names", title=f"All {n_photos} test photos with a pair")
    plt.show()


def show_sam_edits(images, points, gt, masks_out: dict, show: list[int]):
    """One column per photo; rows: the COCO mask and click, then SAM's mask under each condition."""
    rows = ["COCO mask and click", *masks_out]
    fig, axes = plt.subplots(len(rows), len(show), figsize=(2.6 * len(show), 2.5 * len(rows)), squeeze=False)
    for c, k in enumerate(show):
        for r, name in enumerate(rows):
            ax = axes[r, c]
            ax.imshow(images[k])
            mask = gt[k] if r == 0 else masks_out[name][k]
            overlay = np.zeros((*mask.shape, 4))
            overlay[mask] = [1.0, 0.1, 0.1, 0.55] if r else [0.1, 0.4, 1.0, 0.5]
            ax.imshow(overlay)
            if r == 0:
                ax.plot(*points[k], "w*", ms=12, mec="k")
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(name, fontsize=7)
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(values: dict[str, float], edges: dict[str, list[float]], reference: dict[str, list[tuple[str, float]]],
                   ranking: dict[str, float] | None = None, ranking_name: str = "Q3", ranking_title: str = "Q3"):
    """One panel per interval question (red dot = this run, grey diamonds = numbers from the lesson), and the
    counts behind the one-word question as bars."""
    names = list(values) + ([ranking_name] if ranking else [])
    names = sorted(names)
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.0), constrained_layout=True)
    for ax, name in zip(axes, names):
        if name == ranking_name and ranking:
            ax.bar(list(ranking), list(ranking.values()), color="#c1121f")
            for i, v in enumerate(ranking.values()):
                ax.text(i, v, f"{v:.3f}" if isinstance(v, float) else str(v), ha="center", va="bottom", fontsize=9)
            top = max(max(ranking.values()), 0.0)
            ax.set_title(ranking_title, fontsize=9)
            ax.set(ylim=(min(0, min(ranking.values()) * 1.3), top * 1.3 + 0.02))
            ax.tick_params(axis="x", labelsize=9)
            continue
        value, cut = values[name], edges[name]
        right = max(cut[-1] * 1.4, value * 1.1, *[v * 1.1 for _, v in reference.get(name, [])])
        bounds = [0, *cut, right]
        for edge in cut:
            ax.axvline(edge, color="#adb5bd", lw=0.8)
        for i in range(5):
            ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
        for label, ref in reference.get(name, []):
            ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
            ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8,
                        color="#6c757d")
        ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
        letter = "abcde"[sum(value >= e for e in cut)]
        ax.set(title=f"{name}: {value:.3f} ({letter})", xlim=(0, right), ylim=(0, 1), yticks=[])
    plt.show()
