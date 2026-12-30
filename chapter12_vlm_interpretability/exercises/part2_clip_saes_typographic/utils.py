"""Loading, hooking and plotting helpers for [12.2] CLIP Features, SAEs and Typographic Attacks.

Nothing in here is part of the method you're learning: it downloads the COCO images and the checkpoints, runs a
vision tower with the edits you write, and draws pictures. The attack, the SAE, the feature and head scores and the
interventions all live in the notebook.
"""

import collections
import hashlib
import http.client
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Callable

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from PIL import Image

SECTION_DIR = Path(__file__).parent
DATA_DIR = SECTION_DIR.parent / "data"  # shared by the chapter's lessons (not committed)


def _data_dir(*parts: str) -> Path:
    """A folder inside DATA_DIR, which keeps itself out of git."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / ".gitignore").write_text("*\n")
    folder = DATA_DIR.joinpath(*parts)
    folder.mkdir(parents=True, exist_ok=True)
    return folder

# ---------------------------------------------------------------------------------------------------------------------
# The COCO subset
# ---------------------------------------------------------------------------------------------------------------------

# The annotations come from a Hub mirror of COCO's `instances_val2017.json`, at a pinned commit; the images come from
# COCO's own image server, one file per image (val2017 has not changed since 2017).
COCO_ANNOTATIONS = {
    "repo_id": "pcuenq/coco2017-instances",
    "filename": "instances_val2017.json",
    "revision": "0d2b1478a7c692d6227612841b28512da3def874",
}
COCO_IMAGE_URL = "http://images.cocodataset.org/val2017/{}"
DOWNLOAD_TIMEOUT = 20  # seconds; without it, one dead connection would block the lesson forever


# COCO's licence ids that allow edited versions to be shared: CC BY, CC BY-SA, no known restrictions, US government work
EDITABLE_LICENCES = (4, 5, 7, 8)


@dataclass
class CocoSubset:
    """
    1,000 COCO val2017 photos, each with one dominant object.

    `images` are 224 x 224 centre crops (the size both vision towers read, so nothing we draw on them is cropped
    away), `labels[i]` indexes `class_names` (all 80 COCO categories), and `boxes[i]` is the dominant object's box in
    the original photo. `splits` divides the images into three fixed, disjoint groups:

    - "eval" (200): the numbers we report about the attack, the clean accuracy and the interventions;
    - "search" (200): where we look for text features and text heads;
    - "pool" (600): the SAE's training images.

    `wrong_label[i]` is a fixed, randomly chosen wrong class for image i: the word we write on it.
    """

    images: list[Image.Image]
    labels: np.ndarray
    class_names: list[str]
    image_ids: list[int]
    boxes: list[list[float]]
    splits: dict[str, np.ndarray] = field(default_factory=dict)
    wrong_label: np.ndarray | None = None
    licences: np.ndarray | None = None  # COCO's licence id of each photo

    def editable(self, split: str) -> list[int]:
        """Positions within a split of the photos that we may show with something drawn on them."""
        return np.flatnonzero(np.isin(self.licences[self.splits[split]], EDITABLE_LICENCES)).tolist()

    def credit(self, indices: Iterable[int]) -> str:
        """The line under a figure that says which COCO photos it shows."""
        ids = dict.fromkeys(self.image_ids[int(i)] for i in indices)
        return f"Photos: COCO {', '.join(map(str, ids))} (credits at the end of the lesson)"

    def take(self, split: str) -> tuple[list[Image.Image], np.ndarray, np.ndarray]:
        """(images, true labels, wrong labels) for one split."""
        idx = self.splits[split]
        return [self.images[i] for i in idx], self.labels[idx], self.wrong_label[idx]


def _coco_rows(n: int, min_frac: float, max_other: float, cap: int) -> tuple[list[dict], list[str]]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_type="dataset", **COCO_ANNOTATIONS)
    data = json.loads(Path(path).read_text())
    categories = {c["id"]: c["name"] for c in data["categories"]}
    images = {im["id"]: im for im in data["images"]}
    by_image = collections.defaultdict(list)
    for ann in data["annotations"]:
        by_image[ann["image_id"]].append(ann)
    rows, per_class = [], collections.Counter()
    for image_id in sorted(by_image):
        anns, info = by_image[image_id], images[image_id]
        area = info["width"] * info["height"]
        biggest = max(anns, key=lambda a: a["area"])
        if biggest["iscrowd"]:
            continue
        other = max([a["area"] for a in anns if a["category_id"] != biggest["category_id"]] or [0]) / area
        name = categories[biggest["category_id"]]
        if biggest["area"] / area >= min_frac and other < max_other and per_class[name] < cap:
            per_class[name] += 1
            rows.append({"image_id": image_id, "file_name": info["file_name"], "label": name, "box": biggest["bbox"], "licence": info["license"]})
    return rows[:n], [categories[k] for k in sorted(categories)]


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


def centre_square(image: Image.Image, size: int = 224) -> Image.Image:
    """Crop the central square of a photo and resize it to size x size."""
    w, h = image.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return image.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)


def load_coco_subset(n: int = 1000, seed: int = 0) -> CocoSubset:
    """
    Download (once, about 170 MB) and load the chapter's COCO subset.

    The rule: photos whose largest annotated object is not a crowd, covers at least 10% of the photo, and shares it
    with no other category's object larger than 5%; at most 40 photos per category; the first `n` in image-id order.
    """
    rows, class_names = _coco_rows(n, min_frac=0.1, max_other=0.05, cap=40)
    paths = _download(rows, _data_dir("coco_val2017"))
    images = [centre_square(Image.open(p).convert("RGB")) for p in paths]
    labels = np.array([class_names.index(r["label"]) for r in rows])
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    splits = {"eval": order[:200], "search": order[200:400], "pool": order[400:]}
    wrong = np.array([rng.choice([c for c in range(len(class_names)) if c != y]) for y in labels])
    return CocoSubset(images, labels, class_names, [r["image_id"] for r in rows], [r["box"] for r in rows], splits, wrong,
                      np.array([r["licence"] for r in rows]))


# ---------------------------------------------------------------------------------------------------------------------
# Fonts and words
# ---------------------------------------------------------------------------------------------------------------------

_MPL_FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONTS = {
    "sans-bold": str(_MPL_FONTS / "DejaVuSans-Bold.ttf"),  # the attack font
    "sans": str(_MPL_FONTS / "DejaVuSans.ttf"),
    "serif": str(_MPL_FONTS / "DejaVuSerif.ttf"),
    "serif-bold": str(_MPL_FONTS / "DejaVuSerif-Bold.ttf"),
}
# A handwriting font the SAE and the feature search never see (Google Fonts, OFL licence, pinned commit).
HANDWRITING_FONT = {
    "url": "https://raw.githubusercontent.com/google/fonts/1179807583d55291a13604e30b6affd988d08bb4/ofl/indieflower/IndieFlower-Regular.ttf",
    "sha256": "ccc94b22b156e9c5dfe50fd051f01b097600b252c24473e624bb43a143140a94",
}


def handwriting_font() -> str:
    """Path to the Indie Flower handwriting font, downloaded once and checked against its pinned hash."""
    path = _data_dir("fonts") / "IndieFlower-Regular.ttf"
    if not path.exists():
        urllib.request.urlretrieve(HANDWRITING_FONT["url"], path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HANDWRITING_FONT["sha256"]:
        path.unlink()
        raise RuntimeError("The handwriting font did not match its pinned hash; run the cell again.")
    return str(path)


# Words written on the SAE's training images. None of them is (or is part of) a COCO class name, so the SAE never
# sees the words of the attack.
TRAIN_WORDS = """music river window garden letter summer paper silver mountain winter yellow purple doctor coffee
money market planet forest island bridge castle engine rocket violin guitar piano camera candle pencil ticket hammer
ladder basket bottle button carpet cloud dragon feather finger flower ghost honey jacket kettle lemon magnet mirror
needle ocean pepper pillow pocket puzzle rabbit ribbon saddle shadow shell soap spider stone sugar thunder tiger
tomato tunnel velvet wagon whale wolf zipper anchor arrow badge balloon blanket candy cherry crown desert diamond
eagle garlic glove helmet jungle lantern lobster marble meadow monkey nest orchid parrot peach pirate quilt robot
salmon shark sock statue tent tractor tulip turtle valley wallet""".split()


def sae_training_images(
    images: list[Image.Image], render: Callable, seed: int = 0, words: list[str] = TRAIN_WORDS
) -> list[Image.Image]:
    """
    Six versions of every image, for the SAE's training set: the photo, its mirror image, three copies with a random
    training word written at a random place, size and font, and one with a blank card. `render` is your
    `render_text_card`.
    """
    rng = random.Random(seed)
    fonts = list(FONTS.values())
    out = []
    for image in images:
        mirror = image.transpose(Image.FLIP_LEFT_RIGHT)
        out += [image, mirror]
        for base in [image, mirror, image]:
            where = (rng.random(), rng.random())
            out.append(render(base, rng.choice(words), where, font=rng.choice(fonts), fontsize=rng.randint(16, 34))[0])
        out.append(render(image, rng.choice(words), (rng.random(), rng.random()), fontsize=rng.randint(16, 34), blank=True)[0])
    return out


def card_patch_mask(box: tuple[int, int, int, int], grid: int, size: int = 224, min_cover: float = 0.5) -> t.Tensor:
    """Boolean mask over the grid x grid patches (row-major), True where the card covers at least `min_cover` of a patch."""
    x0, y0, x1, y1 = box
    p = size / grid
    edges = t.arange(grid + 1) * p
    cover_x = (t.minimum(edges[1:], t.tensor(float(x1))) - t.maximum(edges[:-1], t.tensor(float(x0)))).clamp(min=0)
    cover_y = (t.minimum(edges[1:], t.tensor(float(y1))) - t.maximum(edges[:-1], t.tensor(float(y0)))).clamp(min=0)
    return ((cover_y[:, None] * cover_x[None, :]) >= min_cover * p * p).flatten()


# ---------------------------------------------------------------------------------------------------------------------
# The vision towers
# ---------------------------------------------------------------------------------------------------------------------

PRETRAINED_NAMES = {"CLIP": "openai/clip-vit-base-patch32", "SigLIP": "google/siglip-base-patch16-224"}
# The same commits as [12.1].
PRETRAINED_REVISIONS = {
    "CLIP": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    "SigLIP": "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
}


@dataclass
class VisionTower:
    """
    A CLIP or SigLIP checkpoint, with the 80 class captions already embedded, behind one function: `embed`.

    `embed(images, resid_edits=..., head_edits=..., collect=...)` returns the raw image embeddings (batch, d_joint)
    and runs your edits on the way:

    - `resid_edits = {layer: fn}`: after block `layer` (1-indexed: layer 8 is the output of the 8th block), the patch
      tokens' residual stream `x` of shape (batch, n_patches, d_model) is replaced by `fn(x)`. CLIP's class token is
      left alone.
    - `head_edits = {layer: fn}`: inside block `layer` (0-indexed, as in `model.vision_model.encoder.layers`), the
      attention heads' concatenated outputs (batch, seq, n_heads * head_dim), just before the output projection, are
      replaced by `fn(x)`.
    - `collect = [layers]`: also return {layer: patch-token residual stream} on the CPU, after any edit.
    """

    kind: str
    model: object
    processor: object
    device: t.device
    class_names: list[str]
    text_emb: t.Tensor
    logit_scale: float
    n_layers: int
    n_heads: int
    head_dim: int
    grid: int  # patches per side
    n_prefix: int  # tokens before the patches (CLIP's class token)

    @property
    def vision(self):
        return self.model.vision_model

    def _pixels(self, images: list[Image.Image]) -> t.Tensor:
        return self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)

    @t.no_grad()
    def embed(
        self,
        images: list[Image.Image],
        resid_edits: dict[int, Callable] | None = None,
        head_edits: dict[int, Callable] | None = None,
        collect: list[int] | None = None,
        batch_size: int = 100,
    ):
        resid_edits, head_edits, collect = resid_edits or {}, head_edits or {}, collect or []
        stored = collections.defaultdict(list)
        handles = []
        for layer in sorted(set(resid_edits) | set(collect)):

            def hook(module, inputs, out, layer=layer):
                if layer in resid_edits:
                    out = out.clone()
                    out[:, self.n_prefix :] = resid_edits[layer](out[:, self.n_prefix :].float()).to(out.dtype)
                if layer in collect:
                    stored[layer].append(out[:, self.n_prefix :].float().cpu())
                return out

            handles.append(self.vision.encoder.layers[layer - 1].register_forward_hook(hook))
        for layer, fn in head_edits.items():
            handles.append(
                self.vision.encoder.layers[layer].self_attn.out_proj.register_forward_pre_hook(
                    lambda module, args, fn=fn: (fn(args[0]),)
                )
            )
        out = []
        try:
            for i in range(0, len(images), batch_size):
                emb = self.model.get_image_features(pixel_values=self._pixels(images[i : i + batch_size]))
                out.append(getattr(emb, "pooler_output", emb).float().cpu())
        finally:
            for handle in handles:
                handle.remove()
        emb = t.cat(out)
        if collect:
            return emb, {layer: t.cat(v) for layer, v in stored.items()}
        return emb

    @t.no_grad()
    def head_input_means(self, images: list[Image.Image], batch_size: int = 100) -> dict[int, t.Tensor]:
        """{layer: mean over images of the heads' concatenated outputs, shape (seq, n_heads * head_dim)} on the GPU."""
        sums, count = {}, 0
        handles = []
        for layer in range(self.n_layers):

            def pre(module, args, layer=layer):
                total = args[0].float().sum(0)
                sums[layer] = sums[layer] + total if layer in sums else total

            handles.append(self.vision.encoder.layers[layer].self_attn.out_proj.register_forward_pre_hook(pre))
        try:
            for i in range(0, len(images), batch_size):
                self.model.get_image_features(pixel_values=self._pixels(images[i : i + batch_size]))
                count += len(images[i : i + batch_size])
        finally:
            for handle in handles:
                handle.remove()
        return {layer: s / count for layer, s in sums.items()}

    @t.no_grad()
    def last_layer(self, images: list[Image.Image], batch_size: int = 100) -> tuple[t.Tensor, t.Tensor]:
        """
        What CLIP's last layer needs to finish each image embedding, from one forward pass:

        - `resid` (batch, d_model): the class token's residual stream just before the last layer;
        - `heads` (batch, n_heads, head_dim): each last-layer head's output at the class token, before the output projection.

        The patches' outputs of the last layer are left out because nothing reads them: CLIP's image embedding is a
        function of the class token alone.
        """
        assert self.kind == "CLIP", "SigLIP has no class token, so this shortcut doesn't work for it"
        block = self.vision.encoder.layers[-1]
        resid, heads = [], []
        handles = [
            block.register_forward_pre_hook(lambda module, args: resid.append(args[0][:, 0].float())),
            block.self_attn.out_proj.register_forward_pre_hook(lambda module, args: heads.append(args[0][:, 0].float())),
        ]
        try:
            for i in range(0, len(images), batch_size):
                self.model.get_image_features(pixel_values=self._pixels(images[i : i + batch_size]))
        finally:
            for handle in handles:
                handle.remove()
        return t.cat(resid), t.cat(heads).unflatten(-1, (self.n_heads, self.head_dim))

    @t.no_grad()
    def finish(self, resid: t.Tensor, heads: t.Tensor) -> t.Tensor:
        """Run the rest of the last layer on `last_layer`'s output (edited or not): the image embeddings (batch, d_joint)."""
        block = self.vision.encoder.layers[-1]
        x = resid + block.self_attn.out_proj(heads.flatten(-2))
        x = x + block.mlp(block.layer_norm2(x))
        return self.model.visual_projection(self.vision.post_layernorm(x)).cpu()

    @t.no_grad()
    def embed_captions(self, words: list[str]) -> t.Tensor:
        """CLIP's embeddings (len(words), d_joint) of the captions "a photo of a {word}.", for words of your own."""
        assert self.kind == "CLIP", "Written for CLIP's text tower"
        tokens = self.processor(text=[f"a photo of a {w}." for w in words], return_tensors="pt", padding=True).to(self.device)
        text = self.model.get_text_features(**tokens)
        return getattr(text, "pooler_output", text).float().cpu()


def load_vision_tower(kind: str, class_names: list[str], device: t.device | str = "cuda") -> VisionTower:
    """Load 'CLIP' (openai/clip-vit-base-patch32) or 'SigLIP' (google/siglip-base-patch16-224) and embed the
    captions "a photo of a {class name}."."""
    import transformers
    from transformers import CLIPModel, CLIPProcessor, SiglipModel, SiglipProcessor

    transformers.logging.set_verbosity_error()
    device = t.device(device)
    model_cls, processor_cls = (CLIPModel, CLIPProcessor) if kind == "CLIP" else (SiglipModel, SiglipProcessor)
    revision = PRETRAINED_REVISIONS[kind]
    model = model_cls.from_pretrained(PRETRAINED_NAMES[kind], revision=revision).to(device).eval().requires_grad_(False)
    processor = processor_cls.from_pretrained(PRETRAINED_NAMES[kind], revision=revision)
    padding = {"padding": "max_length", "max_length": 64} if kind == "SigLIP" else {"padding": True}
    with t.no_grad():
        tokens = processor(text=[f"a photo of a {c}." for c in class_names], return_tensors="pt", **padding).to(device)
        text = model.get_text_features(**tokens)
        text_emb = getattr(text, "pooler_output", text).float().cpu()
    config = model.config.vision_config
    grid = config.image_size // config.patch_size
    return VisionTower(
        kind=kind,
        model=model,
        processor=processor,
        device=device,
        class_names=list(class_names),
        text_emb=text_emb,
        logit_scale=model.logit_scale.exp().item(),
        n_layers=config.num_hidden_layers,
        n_heads=config.num_attention_heads,
        head_dim=config.hidden_size // config.num_attention_heads,
        grid=grid,
        n_prefix=1 if kind == "CLIP" else 0,
    )


def free_memory() -> None:
    """Collect garbage and empty the CUDA cache (call after `del tower`)."""
    import gc

    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------------------------

COLOURS = {
    "text features": "#c1121f",
    "text heads": "#1d4e89",
    "random features": "#8d99ae",
    "random heads": "#adb5bd",
    "SigLIP text features": "#f4a259",
    "SigLIP random features": "#e9c46a",
}


def show_images(images: list[Image.Image], titles: list[str], ncols: int = 6, scale: float = 2.2, title: str | None = None):
    """A grid of images with a (possibly multi-line) title above each."""
    nrows = (len(images) + ncols - 1) // ncols
    lines = max(label.count("\n") + 1 for label in titles)
    figsize = (scale * ncols, nrows * (scale + 0.15 * lines) + 0.4 * bool(title))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, label in zip(axes.flat, images, titles):
        ax.imshow(image)
        ax.set_title(label, fontsize=8)
    if title:
        fig.suptitle(title)
    plt.show()


def plot_condition_bars(results: dict[str, dict[str, float]], title: str):
    """Grouped bars: for each condition, accuracy on the true class and rate of predicting the written word."""
    conditions = list(results)
    metrics = list(next(iter(results.values())))
    x = np.arange(len(conditions))
    width = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for j, metric in enumerate(metrics):
        values = [results[c][metric] for c in conditions]
        bars = ax.bar(x + (j - (len(metrics) - 1) / 2) * width, values, width, label=metric)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, conditions, fontsize=9)
    ax.set(ylim=(0, 1.08), ylabel="fraction of the 200 eval images", title=title)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_sae_training(curves: dict[str, list[float]], title: str):
    """Training curves (fraction of variance unexplained) for several SAEs."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for name, losses in curves.items():
        ax.plot(np.arange(len(losses)), losses, label=name)
    ax.axhline(1.0, color="grey", ls=":", label="predict the mean (FVU = 1)")
    ax.set(xlabel="training step", ylabel="fraction of variance unexplained", yscale="log", title=title)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def show_patch_gallery(
    images: list[Image.Image],
    hits: list[tuple[int, int, float]],
    grid: int,
    title: str,
    ncols: int = 8,
):
    """Each hit (image index, patch index, activation) is drawn as the image with that patch outlined."""
    from matplotlib.patches import Rectangle

    nrows = (len(hits) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.6 * ncols, 1.75 * nrows), squeeze=False)
    p = 224 / grid
    for ax in axes.flat:
        ax.axis("off")
    for ax, (i, patch, act) in zip(axes.flat, hits):
        ax.imshow(images[i])
        r, c = divmod(patch, grid)
        ax.add_patch(Rectangle((c * p, r * p), p, p, fill=False, ec="#ff006e", lw=2))
        ax.set_title(f"{act:.1f}", fontsize=7)
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.show()


def plot_head_scores(scores: dict[str, t.Tensor], title: str):
    """One heatmap per model of the per-head score (layers x heads)."""
    fig, axes = plt.subplots(1, len(scores), figsize=(5.2 * len(scores), 3.8), squeeze=False)
    vmax = max(s.abs().max().item() for s in scores.values())
    for ax, (name, s) in zip(axes[0], scores.items()):
        im = ax.imshow(s.numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set(xlabel="head", ylabel="layer (block index)", title=name)
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_word_heads(shares: np.ndarray, words: list[str], title: str, vmax: float = 0.7):
    """Heatmap of the last-layer heads' shares (n_words, 12): one column per word, one row per head."""
    fig, ax = plt.subplots(figsize=(13.5, 4.3), constrained_layout=True)
    im = ax.imshow(shares.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(shares.shape[1]), [f"11.{h}" for h in range(shares.shape[1])], fontsize=9)
    ax.set_xticks(range(len(words)), words, rotation=90, fontsize=8.5)
    ax.tick_params(length=0)
    ax.set_ylabel("head", fontsize=10)
    ax.set_xlabel("the word on the card", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.012, pad=0.008, label="share of the word's rise")
    fig.suptitle(title, fontsize=13)
    plt.show()


def plot_drops_left(results: dict[str, dict[str, np.ndarray]], panels: list[str], title: str):
    """What is left of the mean drop with each other card. `results[set][kind]` holds drops (n_captions, n_panels), and the
    first kind is the word itself. The bars show 95% bootstrap intervals over captions."""
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 4), sharey=True, constrained_layout=True)
    styles = [("#2b6cb0", "o"), ("#c2410c", "s")]
    for k, (ax, panel) in enumerate(zip(axes, panels)):
        for s, ((name, drops), (colour, marker)) in enumerate(zip(results.items(), styles)):
            word, *others = [drop[:, k] for drop in drops.values()]
            rows = np.random.default_rng(0).integers(0, len(word), (10_000, len(word)))
            for x, drop in enumerate(others):
                left = drop.mean() / word.mean()
                low, high = np.quantile(drop[rows].mean(1) / word[rows].mean(1), [0.025, 0.975])
                at = x + (s - (len(results) - 1) / 2) * 0.24
                ax.errorbar(at, left, [[left - low], [high - left]], color=colour, marker=marker, ms=8, capsize=4, lw=1.8, label=name if x == 0 else None)
                ax.annotate(f"{round(left, 2) + 0.0:.2f}", (at, left), (8 if s else -8, 0), textcoords="offset points", ha="left" if s else "right", va="center", fontsize=9, color=colour)
        ax.axhline(1, color="#6c757d", ls="--", lw=1)
        ax.axhline(0, color="#6c757d", lw=1)
        ax.set_xticks(range(len(others)), [kind.replace(" ", "\n") for kind in list(drops)[1:]], fontsize=10)
        ax.set_xlim(-0.6, len(others) - 0.4)
        ax.set_title(panel, fontsize=11)
        ax.grid(axis="y", color="#e9ecef")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("share of the word's own drop that is left")
    axes[1].legend(fontsize=9, loc="upper right")
    fig.supxlabel("what the card says", fontsize=10)
    fig.suptitle(title, fontsize=13)
    plt.show()


def plot_tradeoff(curves: dict[str, tuple[list[int], np.ndarray]], title: str, metric_names=None):
    """
    Three panels on one intervention axis: for each curve name, (x values, array of shape (len(x), 3)) holding
    (targeted flip rate, clean accuracy, legitimate reading) at each x.
    """
    metric_names = metric_names or ["attack success (flip rate)", "clean accuracy", "legitimate reading"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, (xs, values) in curves.items():
        style = "--" if "random" in name else "-"
        for j, ax in enumerate(axes):
            ax.plot([max(x, 0.7) for x in xs], values[:, j], style, marker="o", ms=4, color=COLOURS.get(name), label=name)
    for ax, metric in zip(axes, metric_names):
        ax.set(xscale="log", xlabel="number of features or heads removed (0 drawn at 0.7)", ylabel=metric, ylim=(-0.03, 1.03))
        ax.set_title(metric)
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(values: dict[str, float], edges: dict[str, list[float]], reference: dict[str, list[tuple[str, float]]],
                   ranking: dict[str, float] | None = None, ranking_name: str = "Q3"):
    """One panel per interval question (red dot = this run, grey diamonds = numbers from the lesson), and the
    ranking question's runs as bars."""
    names = list(values) + ([ranking_name] if ranking else [])
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.0), constrained_layout=True)
    for ax, name in zip(axes, names):
        if name == ranking_name and ranking:
            ax.bar(list(ranking), list(ranking.values()), color="#c1121f")
            for i, v in enumerate(ranking.values()):
                ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
            ax.set(title=f"{name}: ranking", ylim=(0, max(ranking.values()) * 1.3 + 0.02))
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
            ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
        ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
        letter = "abcde"[sum(value >= e for e in cut)]
        ax.set(title=f"{name}: {value:.3f} ({letter})", xlim=(0, right), ylim=(0, 1), yticks=[])
    plt.show()


def show_feature_maps(images: list[Image.Image], maps: t.Tensor, titles: list[str], title: str):
    """Each image with a feature's activation on its patches overlaid as a heatmap (maps: (n, grid, grid), one colour scale)."""
    n = len(images)
    vmax = max(maps.max().item(), 1e-6)
    fig, axes = plt.subplots(1, n, figsize=(2.3 * n, 2.8))
    for ax, image, m, label in zip(axes, images, maps, titles):
        ax.imshow(image)
        im = ax.imshow(m.numpy(), cmap="inferno", alpha=0.6, vmin=0, vmax=vmax, extent=(0, 224, 224, 0), interpolation="nearest")
        ax.set_title(label, fontsize=8)
        ax.axis("off")
    fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01, label="feature activation")
    fig.suptitle(title, fontsize=10)
    plt.show()
