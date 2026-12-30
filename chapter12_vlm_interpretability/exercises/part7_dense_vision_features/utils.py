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
    - `class_names`: all 80 COCO categories, and `class_ids[i]` indexes into them;
    - `splits`: "fit" (600 photos: where we fit PCA and probes), "test" (400: every number we report).
    """

    images: list[Image.Image]
    labels: list[str]
    masks: np.ndarray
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
                         "polygons": biggest["segmentation"], "size": (im["width"], im["height"])})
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
    def embed(self, images: Sequence[Image.Image], batch_size: int = 4) -> t.Tensor:
        """Image embeddings, (n, 256, 64, 64): SAM's image encoder output, one 256-vector per 16 x 16 pixel block."""
        out = []
        for i in range(0, len(images), batch_size):
            pixels = self.processor(images=list(images[i : i + batch_size]), return_tensors="pt")["pixel_values"]
            out.append(self.model.get_image_embeddings(pixels.to(self.device)).cpu())
        return t.cat(out)

    @t.no_grad()
    def decode(self, embeddings: t.Tensor, points: Sequence[tuple[float, float]], batch_size: int = 32):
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


def _norm_ratio(tokens: t.Tensor) -> t.Tensor:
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
            ratio = _norm_ratio(raw[name][i : i + 1])[0].numpy()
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
        ratio = _norm_ratio(raw[name]).flatten().numpy()
        ax.hist(ratio, bins=np.linspace(0, 6, 121), alpha=0.6, label=name, log=True)
    ax.axvline(2.5, color="red", ls="--", label="outlier threshold (2.5)")
    ax.set(xlabel="token norm / photo's median norm", ylabel="number of tokens (log)", title="All 256,000 patch tokens")
    ax.legend(fontsize=8)
    plt.show()
    return order


def pick_signature_photos(outlier_mask: t.Tensor, test: np.ndarray, grid_masks: t.Tensor, k: int = 2) -> list[int]:
    """The k test photos with the most outlier tokens (ties: lowest index)."""
    counts = outlier_mask[t.from_numpy(test)].flatten(1).sum(1)
    order = sorted(range(len(test)), key=lambda j: (-int(counts[j]), j))[:k]
    return [int(test[j]) for j in order]


def plot_signature(images, ids, proj: dict, table, raw: dict, outliers: dict, warps: dict, test: np.ndarray):
    """Parts, partners and outliers: PCA maps, correspondence under warps, and norm maps without and with registers."""
    k = len(ids)
    maps = {name: pca_rgb(proj[name]) for name in ["DINOv2", "untrained ViT"]}
    fig = plt.figure(figsize=(15, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 3 * k, height_ratios=[1, 1.15])
    where = {int(i): j for j, i in enumerate(test)}
    for p, i in enumerate(ids):
        for c, (title, img) in enumerate(
            [("photo", np.asarray(images[i])), ("DINOv2 PCA", maps["DINOv2"][where[i]]), ("untrained ViT PCA", maps["untrained ViT"][where[i]])]
        ):
            ax = fig.add_subplot(gs[0, 3 * p + c])
            ax.imshow(img)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    ax = fig.add_subplot(gs[1, : k + 1])
    width = 0.2
    colors = ["tab:blue", "tab:orange", "tab:gray", "white"]
    for m, (name, color) in enumerate(zip(table.index, colors)):
        ax.bar(np.arange(len(table.columns)) + (m - 1.5) * width, table.loc[name].values, width, label=name, color=color,
               edgecolor="k" if color == "white" else None, hatch="//" if color == "white" else None)
    ax.set_xticks(np.arange(len(table.columns)), list(table.columns))
    ax.set(ylabel="correspondence accuracy (within one cell)", title="Same part, warped photo", ylim=(0, 1))
    ax.legend(fontsize=8)
    names = list(raw)
    for c, name in enumerate(names):
        ax = fig.add_subplot(gs[1, k + 1 + c])
        ratio = _norm_ratio(raw[name][ids[0] : ids[0] + 1])[0].numpy()
        ax.imshow(ratio, cmap="viridis", vmin=0, vmax=5)
        ys, xs = np.nonzero(outliers[name][ids[0]].numpy())
        ax.scatter(xs, ys, s=80, facecolors="none", edgecolors="red", linewidths=1.5)
        ax.set_title(f"{name.replace('dinov2-', '')}:\nnorm / median", fontsize=8)
        ax.axis("off")
    ax = fig.add_subplot(gs[1, k + 1 + len(names) :])
    shares = [100 * outliers[name].float().mean().item() for name in names]
    ax.bar(range(len(names)), shares, color=["tab:red", "tab:green"])
    ax.set_xticks(range(len(names)), ["no registers", "registers"], fontsize=8)
    ax.set(ylabel="% of tokens that are outliers", title="Outlier share")
    fig.suptitle("Parts, partners and outliers", fontsize=12)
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
                   ranking: dict[str, float] | None = None, ranking_name: str = "Q3"):
    """One panel per interval question (red dot = this run, grey diamonds = numbers from the lesson), and the
    ranking question's runs as bars."""
    names = list(values) + ([ranking_name] if ranking else [])
    names = sorted(names)
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.0), constrained_layout=True)
    for ax, name in zip(axes, names):
        if name == ranking_name and ranking:
            ax.bar(list(ranking), list(ranking.values()), color="#c1121f")
            for i, v in enumerate(ranking.values()):
                ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
            top = max(max(ranking.values()), 0.0)
            ax.set(title=f"{name}: ranking", ylim=(min(0, min(ranking.values()) * 1.3), top * 1.3 + 0.02))
            ax.tick_params(axis="x", labelsize=7)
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
